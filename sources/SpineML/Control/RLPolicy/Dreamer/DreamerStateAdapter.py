"""Reconstruct predicted factory states for the unchanged rule-based action generator.

This is deliberately CPU-side boundary code, not a learned candidate decoder.  Frozen
configuration and identity catalogues come from one real episode.  Predicted numeric
fields are discretised according to ObservationSchema and checked before any rule is
evaluated.  Invalid states never receive an invented candidate or a fallback mask.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math

import numpy as np

from ....GlobalEvaluation.GlobalSimulationEvaluation import (
    GlobalSimulationEvaluation, GlobalSimulationMetrics, GlobalSimulationWeights,
)
from ....SimulationInterface.InterfaceTypes import PolicyObservation
from ...ActionGeneration.ActionGenerator import SpineActionGenerator
from ..Shared.FieldEncoder import FieldEncoder, MISSING
from ..Shared.ObservationSchema import (
    ACTION_FIELDS, CONTEXT_FIELDS, CURRENT_JOB_FIELDS, JOB_SUMMARY_FIELDS,
    OBJECT_FIELDS, OBJECT_FIELDS_BY_TYPE, SELECTED_ACTION_FIELDS, STORE_FIELDS,
)
from ..Shared.RLObservationEncoder import RLObservationEncoder
from ..Shared.RLReward import RLReward


class InvalidImaginedState(ValueError):
    """The predicted state cannot safely be used by the real action generator."""


class DreamerStateAdapter:
    """Translate context/entities into generator inputs using episode-local identities."""

    FORMAT = "dreamer-state-adapter"
    VERSION = 1

    # Identity and installed topology are not random world-model predictions.  Store
    # observations inside these values are reattached to their canonical decoded row.
    _STATIC_OBJECT_FIELDS = frozenset((
        "object_id", "object_type", "job_id", "number", "layout_id", "scenario_id",
        "order_id", "start_store_id", "end_store_id", "target_product_type_id",
        "target_product_length", "target_product_width", "target_product_depth",
        "target_product_weight", "quantity", "earliest_start_time", "latest_end_time",
        "machine_name", "machine_type_id", "corridor_id", "robot_name", "direction",
        "machine_names", "corridor_storages", "machine_storages", "left",
        "store_in_id", "store_other_arm_input_id", "store_main_id", "start_storage",
        "end_storage", "input_storage", "output_storage", "sim_corridor_store_arm_input",
        "sim_corridor_store_other_arm_input", "sim_corridor_store_main",
    ))

    @classmethod
    def capture(cls, rl_encoder, request):
        """Capture immutable decoding metadata once after the first real observation."""
        if request is None or request.observation.current_object_id is None:
            raise ValueError("Dreamer state metadata requires a real decision request.")
        snapshot, rows = rl_encoder._source_rows(request)
        if not rl_encoder.fields.registries:
            raise ValueError("Dreamer state metadata requires initialized ID registries.")
        return {
            "format": cls.FORMAT,
            "version": cls.VERSION,
            "capacities": deepcopy(rl_encoder.capacities),
            "registries": deepcopy(rl_encoder.fields.registries),
            "snapshot": deepcopy(snapshot),
            "row_keys": {
                name: list(sorted(rows[name]))
                for name, table in rl_encoder.tables.items()
                if table["id_field"] is not None
            },
        }

    def __init__(self, metadata):
        if not isinstance(metadata, Mapping):
            raise ValueError("Missing Dreamer state-adapter metadata; collect new episodes.")
        if metadata.get("format") != self.FORMAT or metadata.get("version") != self.VERSION:
            raise ValueError("Unsupported Dreamer state-adapter metadata format.")
        self.metadata = deepcopy(dict(metadata))
        self._reward_model = None
        self._max_simulation_time = None
        try:
            self.encoder = RLObservationEncoder(**self.metadata["capacities"])
            self.encoder.fields.registries = deepcopy(self.metadata["registries"])
            self._key_schemas = {
                name: {"id_from": name} for name in self.encoder.fields.registries
            }
            self._template = self.metadata["snapshot"]
            self._row_keys = self.metadata["row_keys"]
            self._templates = self._template["simulation_object_states_by_id"]
            self.generator = SpineActionGenerator()
            stores = {}
            self.encoder._collect_stores(self._templates, stores)
            self._store_templates = stores
            if set(self._row_keys["objects"]) != set(self._templates):
                raise ValueError("Object identity metadata is inconsistent.")
            if set(self._row_keys["stores"]) != set(stores):
                raise ValueError("Store identity metadata is inconsistent.")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid Dreamer state-adapter metadata.") from error

    @property
    def observation_space(self):
        return self.encoder.observation_space()

    def _invalid(self, path, message):
        raise InvalidImaginedState(f"{path}: {message}")

    def _array(self, value, shape, path):
        result = np.asarray(value, dtype=np.float64)
        if result.shape != shape or not np.isfinite(result).all():
            self._invalid(path, "wrong shape or non-finite predicted values")
        return result

    def _reference(self, schema, values, start, path):
        special = schema.get("special_values", ())
        active = [index for index in range(len(special)) if values[start + 1 + index] > 0.5]
        if len(active) > 1:
            self._invalid(path, "conflicting special reference values")
        if active:
            if values[start] > 0.5 * min(self.encoder.fields.registries[schema["id_from"]].values(), default=1):
                self._invalid(path, "both a registry ID and a special value were predicted")
            return special[active[0]]
        registry = self.encoder.fields.registries.get(schema["id_from"], {})
        value = values[start]
        if not registry or not 0 < value < 1:
            self._invalid(path, "reference is outside the frozen episode catalogue")
        # Scalar reference encodings have a fixed, finite vocabulary.  Project onto
        # that vocabulary; do not produce arbitrary new names from real-valued IDs.
        return min(registry, key=lambda key: abs(registry[key] - value))

    def _read(self, descriptor, values, offset=0, path="state", *, allow_absent=False):
        schema, allow_none, allow_missing = FieldEncoder._unwrap(descriptor)
        end = offset + self.encoder.fields.width(descriptor)
        if values[offset] <= 0.5:
            if allow_missing or allow_absent:
                return MISSING, end
            self._invalid(path, "required field is absent")
        if values[offset + 1] <= 0.5:
            if allow_none:
                return None, end
            self._invalid(path, "required value is unknown")
        start = offset + 2
        if schema is float:
            positive, negative = values[start + 1] > 0.5, values[start + 2] > 0.5
            if positive and negative:
                self._invalid(path, "both infinity flags are set")
            if positive or negative:
                return (math.inf if positive else -math.inf), end
            number = float(values[start])
            if abs(number) >= 1:
                self._invalid(path, "finite scalar is outside the invertible encoding range")
            return number / (1 - abs(number)), end
        if schema is bool:
            return bool(values[start] > 0.5), end
        if isinstance(schema, tuple):
            scores = values[start:end]
            winner = int(np.argmax(scores))
            if scores[winner] <= 0.5 or np.count_nonzero(np.isclose(scores, scores[winner], atol=1e-8)) > 1:
                self._invalid(path, "categorical value has no unambiguous active class")
            return schema[winner], end
        if not isinstance(schema, Mapping):
            self._invalid(path, "unsupported field descriptor")
        if isinstance(schema.get("id_from"), str):
            return self._reference(schema, values, start, path), end
        if "items" in schema:
            result = []
            missing = False
            for index in range(self.encoder.capacities[schema["max_length"]]):
                value, start = self._read(
                    schema["items"], values, start, f"{path}[{index}]", allow_absent=True,
                )
                if value is MISSING:
                    missing = True
                elif missing:
                    self._invalid(path, "non-contiguous list entries")
                else:
                    result.append(value)
            return result, end
        if "keys_from" in schema:
            result = {}
            catalogue = list(self.encoder.fields.registries[schema["keys_from"]])
            value_width = self.encoder.fields.width(schema["values"])
            key_schema = self._key_schemas[schema["keys_from"]]
            for index in range(self.encoder.capacities[schema["max_length"]]):
                key, after_key = self._read(
                    key_schema, values, start, f"{path}.key[{index}]", allow_absent=True,
                )
                if key is not MISSING:
                    if index >= len(catalogue) or key != catalogue[index]:
                        self._invalid(path, "dictionary key does not match its fixed registry position")
                    result[key], _ = self._read(schema["values"], values, after_key, f"{path}[{key!r}]")
                start = after_key + value_width
            return result, end
        if "members_from" in schema:
            catalogue = list(self.encoder.fields.registries[schema["members_from"]])
            result = []
            for index in range(self.encoder.capacities[schema["max_length"]]):
                if values[start + index] > 0.5:
                    if index >= len(catalogue):
                        self._invalid(path, "member is outside the frozen catalogue")
                    result.append(catalogue[index])
            return result, end
        result = {}
        for name, child in schema.items():
            value, start = self._read(child, values, start, f"{path}.{name}")
            if value is not MISSING:
                result[name] = value
        return result, end

    def _column_offsets(self, schema):
        offset = 2
        for name, child in schema.items():
            yield name, child, offset
            offset += self.encoder.fields.width(child)

    def _table(self, entities, name, *, fixed=False):
        table = self.encoder.tables[name]
        capacity = table["capacity"]
        values = self._array(entities[name], (capacity, len(self.encoder.field_names[name])), name)
        mask = self._array(entities[name + "_mask"], (capacity,), name + "_mask") > 0.5
        count = len(self._row_keys[name]) if fixed else int(mask.sum())
        if not np.all(mask[:count]) or np.any(mask[count:]):
            self._invalid(name, "missing, additional, or non-contiguous table rows")
        if np.any(values[:count, :2] <= 0.5):
            self._invalid(name, "active row is absent or unknown")
        return values[:count]

    @staticmethod
    def _summary(job):
        aliases = {"order_name": "order_id", "target_product_type_name": "target_product_type_id"}
        return {name: deepcopy(job[aliases.get(name, name)]) for name in JOB_SUMMARY_FIELDS}

    def _objects(self, entities, time):
        rows = self._table(entities, "objects", fixed=True)
        result = {}
        derived = set(CURRENT_JOB_FIELDS) - {"current_job_id"}
        for key, row in zip(self._row_keys["objects"], rows):
            template = self._templates[key]
            fields = OBJECT_FIELDS_BY_TYPE[template["object_type"]]
            state = {}
            for name, descriptor, offset in self._column_offsets(OBJECT_FIELDS):
                if name not in fields:
                    continue
                if name in self._STATIC_OBJECT_FIELDS:
                    state[name] = deepcopy(template[name])
                elif name == "time":
                    state[name] = time
                elif name in derived:
                    continue
                else:
                    value, _ = self._read(fields[name], row, offset, f"objects[{key!r}].{name}")
                    if value is not MISSING:
                        state[name] = value
            result[key] = state
        jobs = {key: state for key, state in result.items() if state["object_type"] == "order_job"}
        for key, state in result.items():
            if state["object_type"] == "order_job":
                for name in ("defect_count", "rework_count", "scrap_count"):
                    value = state[name]
                    if value < -1e-5 or not math.isclose(value, round(value), abs_tol=1e-3):
                        self._invalid(f"objects[{key!r}].{name}", "invalid discrete job counter")
                    state[name] = float(round(value))
                continue
            job_id = state["current_job_id"]
            if job_id is not None and job_id not in jobs:
                self._invalid(f"objects[{key!r}]", "carried job is not an order job")
            job = jobs.get(job_id)
            loaded = job is not None
            for name, expected in (("is_loaded", loaded), ("is_empty", not loaded), ("has_current_job", loaded)):
                if name in state and state[name] != expected:
                    self._invalid(f"objects[{key!r}].{name}", "load flag conflicts with current_job_id")
            if "load_state" in state and state["load_state"] != ("loaded" if loaded else "empty"):
                self._invalid(f"objects[{key!r}].load_state", "load state conflicts with current_job_id")
            aliases = {
                "current_job_summary": None,
                "current_job_queue_priority": "queue_priority",
                "current_job_processing_state": "processing_state",
                "current_job_general_state": "general_state",
                "next_operation_id": "selected_operation_id", "next_machine_id": "selected_machine_id",
            }
            for name, source in aliases.items():
                state[name] = None if job is None else self._summary(job) if source is None else job[source]
            extra_aliases = {
                "current_job_defect_operation_id": "defect_operation_id",
                "current_job_defect_machine_id": "defect_machine_id",
                "current_job_selected_operation_id": "selected_operation_id",
                "current_job_selected_machine_id": "selected_machine_id",
            }
            for name, source in extra_aliases.items():
                if name in state:
                    state[name] = None if job is None else job[source]
        self.encoder._check_object_states(result)
        return result, jobs

    def _stores(self, entities, jobs):
        rows = self._table(entities, "stores", fixed=True)
        result = {}
        offset = next(offset for name, _, offset in self._column_offsets(STORE_FIELDS) if name == "job_ids")
        seen = set()
        for key, row in zip(self._row_keys["stores"], rows):
            job_ids, _ = self._read(STORE_FIELDS["job_ids"], row, offset, f"stores[{key!r}].job_ids")
            if len(set(job_ids)) != len(job_ids) or any(job_id in seen or job_id not in jobs for job_id in job_ids):
                self._invalid(f"stores[{key!r}]", "unknown or multiply located job")
            seen.update(job_ids)
            for job_id in job_ids:
                job = jobs[job_id]
                if job["location"] != key and not (
                    job["location"] == "start_storage" and key == job["start_store_id"]
                ):
                    self._invalid(f"stores[{key!r}]", "job location conflicts with store membership")
            capacity = float(self._store_templates[key]["capacity"])
            if capacity < 0 or len(job_ids) > capacity:
                self._invalid(f"stores[{key!r}]", "store capacity exceeded")
            summaries = [self._summary(jobs[job_id]) for job_id in job_ids]
            result[key] = {
                "store_id": key, "count": float(len(job_ids)), "capacity": capacity,
                "available_capacity": capacity - len(job_ids), "is_empty": not job_ids,
                "has_items": bool(job_ids), "has_capacity": len(job_ids) < capacity,
                "job_summaries": summaries, "job_ids": list(job_ids),
                "job_queue_priorities": [job["queue_priority"] for job in summaries],
                "job_processing_states": [job["processing_state"] for job in summaries],
                "job_general_states": [job["general_state"] for job in summaries],
                "job_due_states": [job["due_state"] for job in summaries],
            }
        return result, seen

    def _hydrate(self, value, stores):
        if isinstance(value, Mapping):
            if "store_id" in value:
                if value["store_id"] not in stores:
                    self._invalid("stores", "topology references an unknown store")
                return stores[value["store_id"]]
            return {key: self._hydrate(child, stores) for key, child in value.items()}
        if isinstance(value, list):
            return [self._hydrate(child, stores) for child in value]
        if isinstance(value, tuple):
            return tuple(self._hydrate(child, stores) for child in value)
        return value

    def _selected_actions(self, entities):
        result = []
        targets, picks = set(), set()
        for index, row in enumerate(self._table(entities, "selected_actions")):
            action, _ = self._read(SELECTED_ACTION_FIELDS, row, path=f"selected_actions[{index}]")
            self.encoder._check_action(action, f"selected_actions[{index}]", selected=True)
            target = action["target_id"]
            if target not in self._templates or target in targets:
                self._invalid("selected_actions", "unknown or duplicate target")
            targets.add(target)
            if action["action_type"].startswith("pick_"):
                job_id = action["payload"]["selected_job_id"]
                if job_id in picks:
                    self._invalid("selected_actions", "the same job was picked more than once")
                picks.add(job_id)
            result.append(action)
        return result, targets, picks

    def decode(self, state_observation, *, require_decision=True):
        """Return validated state data; reward evaluation also accepts final snapshots."""
        try:
            if not isinstance(state_observation, Mapping) or set(state_observation) != {"context", "entities"}:
                self._invalid("state", "expected only context and entities, never learned candidates")
            context_values = self._array(
                state_observation["context"], (self.encoder.context_size,), "context",
            )
            context, _ = self._read(CONTEXT_FIELDS, context_values, path="context")
            time = context["time"]
            if not math.isfinite(time) or time < 0:
                self._invalid("context.time", "simulation time must be finite and nonnegative")
            objects, jobs = self._objects(state_observation["entities"], time)
            stores, located = self._stores(state_observation["entities"], jobs)
            for key, state in objects.items():
                if state["object_type"] != "order_job" and state["current_job_id"] is not None:
                    job_id = state["current_job_id"]
                    if job_id in located:
                        self._invalid(f"objects[{key!r}]", "job is present in multiple stores/carriers")
                    located.add(job_id)
                    # Do not impose a new location invariant on the simulator:
                    # machine-output picks currently retain the previous store's
                    # location label even while current_job_id is on the robot.
                    # Catalogue validity and unique store/carrier ownership still
                    # hold; changing Salabim's observer semantics is out of scope.
            selected, targets, picks = self._selected_actions(state_observation["entities"])
            current = context["current_object_id"]
            waiting = [
                key for key in self._templates
                if objects[key]["is_waiting_for_action"] and key not in targets
            ]
            if require_decision and (not waiting or current != waiting[0]):
                self._invalid("context.current_object_id", "not the next unselected waiting object")
            if current is not None and current not in objects:
                self._invalid("context.current_object_id", "unknown requesting object")
            snapshot = {
                "time": time, "state_version": 0,
                "simulation_object_states_by_id": self._hydrate(objects, stores),
                "configuration_model": deepcopy(self._template["configuration_model"]),
                "policy_trigger_event_ids": [],
                "policy_trigger_sender_ids": context.get("policy_trigger_sender_ids", []),
            }
            if require_decision:
                self.generator.prepare_remaining_routes(snapshot)
            return PolicyObservation(snapshot, current), selected, picks
        except InvalidImaginedState:
            raise
        except (KeyError, TypeError, ValueError, OverflowError, IndexError, ZeroDivisionError) as error:
            raise InvalidImaginedState(f"Cannot reconstruct a valid imagined factory state: {error}") from error

    def _reward_configuration(self):
        """Load fixed real-environment scoring settings, never learned parameters."""
        if self._reward_model is not None:
            return self._reward_model, self._max_simulation_time
        context = self.metadata.get("reward_context")
        if not isinstance(context, Mapping):
            raise ValueError("Dreamer episodes need reward_context; collect new real episodes.")
        try:
            limit = context["max_simulation_time"]
            if isinstance(limit, (bool, np.bool_)):
                raise ValueError("A boolean is not a simulation-time limit.")
            limit = float(limit)
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError("The simulation-time limit must be finite and positive.")
            evaluation = GlobalSimulationEvaluation(
                GlobalSimulationWeights(**context["global_weights"]),
                baseline_reference_values=dict(context["reference_values"]),
            )
            reward_model = RLReward(evaluation)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError("Invalid fixed Dreamer reward_context.") from error
        self._reward_model = reward_model
        self._max_simulation_time = limit
        return reward_model, limit

    def evaluate_reward(self, state_observation, cumulative_times):
        """Use the real RLReward on decoded state; metrics are GlobalSimulationMetrics.

        The two raw-hour totals are predicted state quantities, not a learned
        scalar reward. Only a genuine final snapshot can earn an end reward.
        Neither a window boundary nor imagination_horizon ends an episode.
        """
        reward_model, time_limit = self._reward_configuration()
        times = self._array(cumulative_times, (2,), "reward_time_totals")
        if np.any(times < 0):
            self._invalid("reward_time_totals", "cumulative times must be nonnegative")
        observation, _, _ = self.decode(state_observation, require_decision=False)
        snapshot = observation.simulation_configuration_snapshot
        time = snapshot["time"]
        # Compare at the actual codec resolution. The real run cannot produce
        # states beyond its time limit; equal encoded values retain its exact
        # same-time completion-versus-truncation priority.
        normalized_time = np.float32(time / (1.0 + time))
        normalized_limit = np.float32(time_limit / (1.0 + time_limit))
        if normalized_time > normalized_limit:
            self._invalid("context.time", "predicted time exceeds the configured simulation-time limit")
        jobs = [state for state in snapshot["simulation_object_states_by_id"].values()
                if state["object_type"] == "order_job"]
        if not jobs:
            self._invalid("objects", "a reward evaluation requires at least one job")
        completed_times = []
        total_tardiness = 0.0
        unfinished_jobs = 0
        rework_job_count = 0
        scrap_job_count = 0
        downgraded_job_count = 0
        intact_jobs = 0
        total_defect_count = 0
        total_rework_count = 0
        process_finished = True
        for job in jobs:
            total_defect_count += int(job["defect_count"])
            total_rework_count += int(job["rework_count"])
            completed = job["completed_time"]
            if completed is None:
                unfinished_jobs += 1
                process_finished = False
                if job["due_state"] is not None:
                    self._invalid("jobs.due_state", "unfinished jobs cannot have a completion due-state")
                continue
            completed = float(completed)
            if not math.isfinite(completed) or completed < 0 or completed > time + 1e-5 * max(time, 1.0):
                self._invalid("jobs.completed_time", "completion time is negative, nonfinite, or in the future")
            completed_times.append(completed)
            # mark_finished records a completion before complete_job sets the
            # due-state and ends the job process. Do not finish that pending step.
            if job["due_state"] is None:
                process_finished = False
            final_state = job["general_state"]
            if final_state == "intact":
                if job["downgraded"]:
                    downgraded_job_count += 1
                else:
                    intact_jobs += 1
            elif final_state == "scrap":
                scrap_job_count += 1
            total_tardiness += max(0.0, completed - float(job["latest_end_time"]))
            if job["rework_count"] > 0:
                rework_job_count += 1
        production_start_time = min(float(job["earliest_start_time"]) for job in jobs)
        production_end_time = max(completed_times) if completed_times else time
        metrics = GlobalSimulationMetrics(
            makespan=max(0.0, production_end_time - production_start_time),
            total_tardiness=total_tardiness,
            total_transport_time=float(times[0]), tool_change_time=float(times[1]),
            rework_job_count=rework_job_count, scrap_job_count=scrap_job_count,
            unfinished_jobs=unfinished_jobs, total_jobs=len(jobs),
            completed_jobs=len(completed_times), intact_jobs=intact_jobs,
            total_defect_count=total_defect_count, total_rework_count=total_rework_count,
            downgraded_job_count=downgraded_job_count,
        )
        # A requester denotes an actual decision, which still receives reward 0.
        # Salabim's completion watcher can stop after the final job process ends.
        final_snapshot = observation.current_object_id is None
        terminated = bool(final_snapshot and process_finished)
        # Comparison in the encoder's float32 representation accounts for its
        # finite resolution at large time limits without inventing a new limit.
        truncated = bool(final_snapshot and not terminated and normalized_time >= normalized_limit)
        if terminated or truncated:
            reward, info = reward_model.evaluate(metrics, terminated=terminated, truncated=truncated)
        else:
            reward, info = 0.0, {"reward_reason": "ongoing"}
        return {
            "reward": reward, "terminated": terminated, "truncated": truncated,
            "continuation": 0.0 if terminated or truncated else 1.0,
            "metrics": metrics, "info": info,
        }

    def generate(self, state_observation):
        """Generate and encode exact rule-based candidates, or reject the prediction."""
        observation, selected, picks = self.decode(state_observation)
        try:
            actions = tuple(
                action for action in self.generator.generate_actions(observation)
                if not (
                    action["action_type"].startswith("pick_")
                    and str(action["payload"]["selected_job_id"]) in picks
                )
            )
            if not actions or len(actions) > self.encoder.max_actions:
                self._invalid("candidates", "no legal candidate or candidate capacity exceeded")
            features = np.zeros((self.encoder.max_actions, self.encoder.candidate_feature_size), np.float32)
            mask = np.zeros(self.encoder.max_actions, np.int8)
            for index, action in enumerate(actions):
                self.encoder._check_action(action, f"generated_actions[{index}]")
                features[index] = self.encoder.fields.encode(ACTION_FIELDS, action, "candidate")
                mask[index] = 1
            return {
                "features": features, "mask": mask, "actions": actions,
                "current_object_id": observation.current_object_id,
                "observation": observation, "selected_actions": selected,
            }
        except InvalidImaginedState:
            raise
        except (KeyError, TypeError, ValueError, OverflowError, IndexError, ZeroDivisionError) as error:
            raise InvalidImaginedState(f"Rule-based candidate generation failed: {error}") from error
