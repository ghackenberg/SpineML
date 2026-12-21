"""CPU-only controlled wait experiment checks: no CUDA, simulation or real training."""

from __future__ import annotations

import builtins
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_wait_penalty_experiment as experiment


def matching_report(*, historical=False, zero=False):
    initial = {"policy_sha256": "initial-weights", "rng_sha256": "initial-rng",
               "baseline_state": deepcopy(experiment.EMPTY_BASELINE),
               "start_probabilities": [{"seed": 41, "initial_observation_sha256": "obs41"},
                                       {"seed": 42, "initial_observation_sha256": "obs42"}]}
    records = []
    for collection in range(1, 7 if historical or not zero else 2):
        for worker in (0, 1):
            base, count = 0.5 + worker / 10, worker + 1
            episode = {"collection": collection, "worker_number": worker, "seed": collection + worker,
                       "decision_count": 4 + worker, "reward_reason": "completed",
                       "global_cost": 2.0 + worker, "reward": base, "action_sha256": f"acts-{collection}-{worker}"}
            if not historical:
                penalty = (0.0 if zero else experiment.RATE) * count
                episode.update({"base_terminal_reward": base, "training_return": base - penalty,
                                "reward": base - penalty, "voluntary_wait_count": count,
                                "episode_wait_penalty": penalty})
            records.append(episode)
    report = {"status": "finished", "arm": "no_baseline" if historical else (
                  "zero_penalty_check" if zero else "wait_penalty"),
              "gamma": 1.0, "baseline_mode": "none", "initial_state": initial,
              "collections": [{"collection": number, "policy_sha256": (
                  "first-update" if historical or zero else "shaped-update")}
                  for number in range(0 if historical else 1, 7 if historical or not zero else 2)],
              "training": {"episodes": len(records)}, "training_episodes": records,
              "development_sampling": [{"simulation_seed": seed, "policy_seed": 501, "mode": "sampling",
                                         "terminated": True, "truncated": False} for seed in (41, 42)],
              "start_prefixes": [{"seed": seed, "policy_seed": 501, "mode": mode, "decisions": 200}
                                 for seed in (41, 42) for mode in ("argmax", "sampling")]}
    return report


class WaitExperimentFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="wait-penalty-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.reference = self.root / "reference"
        self.control_dir = self.root / "historical" / "no_baseline"
        self.reference.mkdir()
        self.control_dir.mkdir(parents=True)
        self.output = self.root / "new-experiment"
        self.factory = self.root / "factory.py"
        self.factory.write_text("# fixture factory, never loaded\n", encoding="utf-8")
        (self.reference / "model.pt").write_bytes(b"not a model, must never be loaded")
        self.manifest = {
            "algorithm": "TianshouREINFORCE", "policy_class": "MonteCarloPolicy", "checkpoint_file": "model.pt",
            "train_seeds": [1, 2], "baseline": {"seeds": [31, 32]}, "evaluation_seeds": [91, 92],
            "hyperparameters": {"gamma": 1.0, "learning_rate": 0.0001, "batch_size": 64, "seed": 201},
            "artifact_context": {"schema_version": 6, "model_file": str(self.factory),
                                 "model_sha256": experiment.shared.sha256(self.factory),
                                 "global_weights": {"makespan": 1}, "baseline_reference_values": {"makespan": 1},
                                 "environment": {"max_simulation_time": 100, "response_timeout": 5, "max_actions": 4},
                                 "observation_schema": {"fixture": True}}}
        self.write(self.reference / "manifest.json", self.manifest)
        self.control = matching_report(historical=True)
        self.control_manifest = deepcopy(self.manifest)
        self.control_manifest.update({"workers": 2, "requested_workers": 2, "requested_episodes": 12,
                                      "evaluation_seeds": [41, 42]})
        self.control_manifest["hyperparameters"].update({"baseline_mode": "none", "episodes_per_update": 2})
        self.original_plan = experiment.shared.experiment_plan(self.arguments())
        self.original_plan.update({"status": "finished", "gamma": 1.0, "source_hashes": {"original.py": "old-hash"}})
        self.write_control()

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")

    def write_control(self):
        self.write(self.control_dir / "experiment_arm_report.json", self.control)
        self.write(self.control_dir / "manifest.json", self.control_manifest)
        self.write(self.control_dir.parent / "experiment.json", self.original_plan)

    def arguments(self, **overrides):
        values = {"reference_run": self.reference, "control_report": self.control_dir / "experiment_arm_report.json",
                  "model": self.factory, "output": self.output, "episodes": 12, "gamma": 1.0,
                  "baseline_mode": "none", "voluntary_wait_penalty": 0.0001,
                  "development_seeds": [41, 42], "trace_decisions": 200, "max_arm_seconds": 1800}
        values.update(overrides)
        return SimpleNamespace(**values)


class WaitExperimentPlanTests(WaitExperimentFixture):
    def test_parser_defaults_match_fixed_protocol(self):
        args = experiment.parser().parse_args(["--output", str(self.output)])
        self.assertEqual(args.episodes, 12)
        self.assertEqual(args.voluntary_wait_penalty, 0.0001)
        self.assertEqual(args.gamma, 1.0)
        self.assertEqual(args.baseline_mode, "none")
        self.assertEqual(args.development_seeds, [41, 42])
        self.assertEqual(args.trace_decisions, 200)
        self.assertEqual(args.max_arm_seconds, 1800)

    def test_preflight_is_read_only_runtime_free_and_records_historical_provenance(self):
        before = {str(path): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        original_import = builtins.__import__

        def standard_library_only(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "numpy", "tianshou", "SpineML", "gymnasium"}:
                raise AssertionError(f"Unexpected runtime import: {name}")
            return original_import(name, *args, **kwargs)

        with (patch("builtins.__import__", side_effect=standard_library_only),
              patch.object(experiment.subprocess, "Popen") as launch):
            plan = experiment.experiment_plan(self.arguments())
        launch.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.root.rglob("*") if path.is_file()})
        self.assertTrue(plan["control_reused"])
        self.assertEqual(plan["historical_source_hashes"], {"original.py": "old-hash"})
        self.assertEqual(plan["arms"], {"zero_penalty_check": {"rate": 0.0, "episodes": 2},
                                        "wait_penalty": {"rate": 0.0001, "episodes": 12}})
        self.assertEqual(plan["fresh_training_budget"], 14)
        self.assertTrue(plan["fresh_initialization"])
        self.assertFalse(plan["reference_weights_loaded_for_training"])
        experiment.verify_inputs(plan)

    def test_only_gamma_one_none_and_fixed_budget_and_rate_are_allowed(self):
        for name, value in (("episodes", 2), ("episodes", 14), ("episodes", True), ("gamma", 0.999),
                            ("gamma", True), ("baseline_mode", "past-episode-mean"),
                            ("voluntary_wait_penalty", 0.0), ("voluntary_wait_penalty", -0.1),
                            ("voluntary_wait_penalty", float("nan")), ("voluntary_wait_penalty", float("inf")),
                            ("voluntary_wait_penalty_mode", "progressive"), ("voluntary_wait_penalty_cap", 5),
                            ("trace_decisions", 100), ("max_arm_seconds", 900)):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(**{name: value}))
        self.assertFalse(self.output.exists())

    def test_historical_settings_and_factory_context_must_match(self):
        mutations = [lambda: self.original_plan.update(status="running"),
                     lambda: self.original_plan.update(network_seed=202),
                     lambda: self.original_plan.update(factory_sha256="different"),
                     lambda: self.original_plan.update(episodes_per_arm=4),
                     lambda: self.original_plan.update(reference_weights_loaded_for_training=True),
                     lambda: self.control_manifest["hyperparameters"].update(gamma=0.999),
                     lambda: self.control_manifest["hyperparameters"].update(baseline_mode="past-episode-mean"),
                     lambda: self.control_manifest["hyperparameters"].update(learning_rate=0.001),
                     lambda: self.control_manifest["artifact_context"]["environment"].update(response_timeout=6),
                     lambda: self.control_manifest["artifact_context"]["environment"].update(voluntary_wait_penalty=0.1),
                     lambda: self.control["training_episodes"].pop(),
                     lambda: self.control["collections"].pop(),
                     lambda: self.control["development_sampling"][0].update(policy_seed=42),
                     lambda: self.control["start_prefixes"][0].update(decisions=100)]
        original = deepcopy((self.original_plan, self.control_manifest, self.control))
        for mutate in mutations:
            self.original_plan, self.control_manifest, self.control = deepcopy(original)
            mutate()
            self.write_control()
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments())
        self.assertFalse(self.output.exists())

    def test_legacy_zero_field_and_metadata_path_difference_are_compatible(self):
        self.control_manifest["artifact_context"]["environment"]["voluntary_wait_penalty"] = 0.0
        self.control_manifest["artifact_context"]["model_file"] = "legacy/location/factory.py"
        self.write_control()
        self.assertTrue(experiment.experiment_plan(self.arguments())["control_reused"])

    def test_outputs_and_development_seeds_cannot_change_or_touch_originals(self):
        for output in (self.reference / "child", self.control_dir / "child", self.control_dir.parent / "child",
                       self.root / "trained_models" / "new", self.root / "new.pt"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(output=output))
        for seeds in ([1], [41], [42, 41], [41, 41], [True, 42], []):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(development_seeds=seeds))
        self.output.mkdir()
        with self.assertRaises(ValueError):
            experiment.experiment_plan(self.arguments())

    def test_every_immutable_input_is_guarded(self):
        plan = experiment.experiment_plan(self.arguments())
        for path in (self.reference / "model.pt", self.reference / "manifest.json", self.factory,
                     self.control_dir / "experiment_arm_report.json", self.control_dir / "manifest.json",
                     self.control_dir.parent / "experiment.json"):
            before = path.read_bytes()
            path.write_bytes(before + b" changed")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "changed"):
                experiment.verify_inputs(plan)
            path.write_bytes(before)


class RewardArithmeticTests(unittest.TestCase):
    def test_progressive_arithmetic_uses_observed_units_and_constant_legacy_falls_back_to_count(self):
        episode = {"base_terminal_reward": 0.6, "decision_count": 20, "voluntary_wait_count": 4,
                   "episode_wait_penalty_units": 10, "voluntary_wait_penalty_mode": "progressive",
                   "voluntary_wait_penalty_cap": 10, "episode_wait_penalty": 0.001, "training_return": 0.599}
        self.assertTrue(experiment.validate_episode_arithmetic(episode, 0.0001)["validated"])
        for field, value in (("episode_wait_penalty_units", 3), ("episode_wait_penalty_units", 41),
                             ("episode_wait_penalty_units", True), ("voluntary_wait_penalty_cap", 0),
                             ("voluntary_wait_penalty_mode", "constant")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                experiment.validate_episode_arithmetic({**episode, field: value}, 0.0001)
        del episode["episode_wait_penalty_units"]
        with self.assertRaisesRegex(ValueError, "requires observed penalty units"):
            experiment.validate_episode_arithmetic(episode, 0.0001)

    def test_actual_return_equals_base_minus_rate_times_real_wait_count(self):
        for base in (0.6, -1.0):
            for rate in (0.0, 0.0001):
                episode = {"base_terminal_reward": base, "decision_count": 1000, "voluntary_wait_count": 800,
                           "episode_wait_penalty": rate * 800, "training_return": base - rate * 800}
                self.assertTrue(experiment.validate_episode_arithmetic(episode, rate)["validated"])
        # A long wait prefix may legitimately make a positive base terminal reward negative.
        self.assertLess(experiment.validate_episode_arithmetic(
            {"base_terminal_reward": 0.05, "decision_count": 1000, "voluntary_wait_count": 800,
             "episode_wait_penalty": 0.08, "training_return": -0.03}, 0.0001)["expected_training_return"], 0)

    def test_bad_counts_components_nonfinite_and_fake_terminal_only_return_fail(self):
        episode = matching_report()["training_episodes"][0]
        for field, value in (("voluntary_wait_count", True), ("voluntary_wait_count", -1),
                             ("voluntary_wait_count", 5), ("voluntary_wait_count", 1.0),
                             ("episode_wait_penalty", -0.0001), ("episode_wait_penalty", 0.001),
                             ("training_return", episode["base_terminal_reward"]),
                             ("base_terminal_reward", float("nan")), ("training_return", float("inf"))):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                experiment.validate_episode_arithmetic({**episode, field: value}, 0.0001)
        with self.assertRaises(ValueError):
            experiment.validate_episode_arithmetic(episode, -0.0001)

    def test_reward_to_go_uses_actual_dense_penalties_not_total_return_at_every_transition(self):
        returns = experiment._reward_to_go([-0.1, 0.0, -0.1, 0.6])
        for observed, expected in zip(returns, (0.4, 0.5, 0.5, 0.6)):
            self.assertAlmostEqual(observed, expected)
        summary = experiment._statistics(returns)
        self.assertEqual(summary["count"], 4)
        self.assertAlmostEqual(summary["mean"], 0.5)
        self.assertEqual(summary["positive"], 4)


class HistoricalComparisonTests(unittest.TestCase):
    def test_zero_path_requires_identical_first_update_b_allows_changed_weights(self):
        control = matching_report(historical=True)
        zero = experiment.validate_match(control, matching_report(zero=True), zero_penalty=True)
        self.assertTrue(zero["first_update_weights_identical"])
        self.assertTrue(zero["first_update_weights_equality_required"])
        shaped = experiment.validate_match(control, matching_report(), zero_penalty=False)
        self.assertFalse(shaped["first_update_weights_identical"])
        self.assertFalse(shaped["first_update_weights_equality_required"])
        self.assertTrue(shaped["first_collection_augmented_return_differs"])

    def test_changed_initial_states_first_actions_cost_or_base_reward_fail(self):
        control = matching_report(historical=True)
        mutations = [lambda r: r["initial_state"].update(policy_sha256="other"),
                     lambda r: r["initial_state"].update(rng_sha256="other"),
                     lambda r: r["initial_state"].update(baseline_state={"episode_count": 1}),
                     lambda r: r["initial_state"]["start_probabilities"][0].update(initial_observation_sha256="other"),
                     lambda r: r["training_episodes"][0].update(action_sha256="other"),
                     lambda r: r["training_episodes"][0].update(global_cost=99),
                     lambda r: r["training_episodes"][0].update(base_terminal_reward=0.8),
                     lambda r: r["training_episodes"].pop(0)]
        for mutate in mutations:
            report = matching_report(zero=True)
            mutate(report)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                experiment.validate_match(control, report, zero_penalty=True)

    def test_zero_path_update_mismatch_fails_even_with_identical_trajectories(self):
        report = matching_report(zero=True)
        report["collections"][0]["policy_sha256"] = "different-update"
        with self.assertRaisesRegex(ValueError, "first-update"):
            experiment.validate_match(matching_report(historical=True), report, zero_penalty=True)

    def test_shaped_return_is_not_mistaken_for_base_reward_in_fairness_check(self):
        report = matching_report()
        self.assertNotEqual(report["training_episodes"][0]["reward"],
                            report["training_episodes"][0]["base_terminal_reward"])
        experiment.validate_match(matching_report(historical=True), report, zero_penalty=False)


class WaitOrchestrationTests(WaitExperimentFixture):
    def test_actual_arm_callback_accepts_initial_zero_boundary_then_first_collection(self):
        """Exercise run_arm's real closure with inert modules, never torch/CUDA/training."""
        plan = experiment.experiment_plan(self.arguments())
        self.output.mkdir()
        boundaries, checkpoints = [], []

        class FakeBatch:
            def __init__(self, worker):
                self.rew, self.act = [0.0, 0.6], [0, 1]
                info = {"training_worker_number": worker, "episode_seed": worker + 1,
                        "reward_reason": "completed", "global_cost": 2.0,
                        "base_reward": 0.6, "voluntary_wait_count": 1,
                        "episode_wait_penalty": 0.0, "episode_training_return": 0.6,
                        "simulation_time": 5.0}
                self.info = SimpleNamespace(episode_summary=["", json.dumps(info)])

            def __len__(self):
                return len(self.rew)

        class FakeModel:
            def __init__(self, *args, **kwargs):
                self.policy = SimpleNamespace(state_dict=lambda: {"weight": 1})
                self.baseline_state = deepcopy(experiment.EMPTY_BASELINE)
                self.baseline_mode = "none"
                self.algorithm = SimpleNamespace(discounted_return_computation=SimpleNamespace(gamma=1.0))
                self.collections_completed, self.episodes_collected, self.gradient_updates = 0, 0, 0
                self.last_loss = None

            def _record_episode(self, batch):
                self.episodes_collected += 1

            def save(self, path):
                pass

            def learn(self, budget, *, checkpoint_callback):
                if budget != 2:
                    raise AssertionError("Only the two-episode smoke budget is mocked.")
                boundaries.append(self.collections_completed)
                checkpoint_callback(self)  # Actual initial learn() boundary that previously failed.
                for worker in (0, 1):
                    self._record_episode(FakeBatch(worker))
                self.collections_completed, self.gradient_updates, self.last_loss = 1, 1, 0.01
                boundaries.append(self.collections_completed)
                checkpoint_callback(self)

        shape = SimpleNamespace(observation_space=None, action_space=None, close=lambda: None,
                                unwrapped=SimpleNamespace(encoder=SimpleNamespace(network_schema={})))
        modules = {
            "numpy": SimpleNamespace(random=SimpleNamespace(seed=lambda _: None), asarray=lambda values: values),
            "torch": SimpleNamespace(set_num_threads=lambda _: None),
            "SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel": SimpleNamespace(MonteCarloModel=FakeModel),
            "SpineML.Control.RLPolicy.Shared.SpineRLEnv": SimpleNamespace(SpineRLEnv=None),
            "SpineML.Control.RLPolicy.Shared.TrainingCheckpoint": SimpleNamespace(capture_random_state=lambda: {}),
            "SpineML.Control.RLPolicy.Shared.TrainingSetup": SimpleNamespace(
                EnvironmentCreator=lambda *args: lambda: shape,
                validate_training_context=lambda context, model: (model, None, context["environment"])),
            "tools.action_diagnostics": SimpleNamespace(trace_prefix=None),
            "tools.monte_carlo_reports": SimpleNamespace(write_manifest=lambda *args: ({}, {})),
            "tools.training_checkpoints": SimpleNamespace(checkpoint_callback=lambda *args:
                lambda model: checkpoints.append(model.collections_completed)),
        }
        with (patch.dict(sys.modules, modules), patch.object(experiment.random, "seed"),
              patch.object(experiment.shared, "prepare_probes", return_value=[]),
              patch.object(experiment.shared, "start_probabilities", return_value=[]),
              patch.object(experiment.shared, "state_digest", return_value="inert-digest"),
              patch.object(experiment.shared, "write_json", side_effect=self.write)):
            experiment.run_arm(plan, "zero_penalty_check")
        self.assertEqual(boundaries, [0, 1])
        self.assertEqual(checkpoints, [0, 1])
        report = json.loads((self.output / "zero_penalty_check" / "experiment_arm_report.json").read_text())
        initial, first = report["collections"]
        self.assertEqual(initial["collection"], 0)
        self.assertEqual(initial["new_training_episodes"], [])
        self.assertEqual(initial["voluntary_wait_count"], 0)
        self.assertIsNone(initial["base_episode_return"])
        self.assertIsNone(initial["augmented_episode_return"])
        self.assertEqual(initial["learning_signal"], {"base_reward_to_go": None, "augmented_reward_to_go": None})
        self.assertEqual(first["collection"], 1)
        self.assertEqual(len(first["new_training_episodes"]), 2)
        self.assertEqual(first["learning_signal"]["augmented_reward_to_go"]["count"], 4)
        self.assertAlmostEqual(first["augmented_episode_return"]["mean"], 0.6)

    def launches(self, *, mismatch=False, returncode=0):
        events = []

        def launch(command, **kwargs):
            arm = command[-1]
            events.append(("launch", arm))
            self.assertEqual(kwargs["cwd"], experiment.ROOT)
            destination = self.output / arm
            destination.mkdir()
            report = matching_report(zero=arm == "zero_penalty_check")
            if mismatch and arm == "zero_penalty_check":
                report["collections"][0]["policy_sha256"] = "bad-smoke-update"
            self.write(destination / "experiment_arm_report.json", report)

            def wait(**kwargs):
                events.append(("finished", arm))
                return returncode

            return SimpleNamespace(pid=123, wait=wait, poll=lambda: returncode)

        return events, launch

    def test_zero_two_then_b_twelve_are_sequential_and_a_is_never_retrained(self):
        before = {str(p): p.read_bytes() for p in self.control_dir.parent.rglob("*") if p.is_file()}
        events, launch = self.launches()
        with (patch.object(experiment.subprocess, "Popen", side_effect=launch),
              patch.object(experiment.shared, "write_json", side_effect=self.write),
              patch.object(experiment, "current_source_hashes", return_value={})):
            experiment.run_experiment(self.arguments())
        self.assertEqual(events, [("launch", "zero_penalty_check"), ("finished", "zero_penalty_check"),
                                  ("launch", "wait_penalty"), ("finished", "wait_penalty")])
        plan = json.loads((self.output / "experiment.json").read_text(encoding="utf-8"))
        summary = json.loads((self.output / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["status"], "finished")
        self.assertTrue(summary["control_reused"])
        self.assertEqual(summary["fresh_training_budget"], 14)
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.control_dir.parent.rglob("*") if p.is_file()})
        self.assertEqual((self.output / "historical_control_report.json").read_bytes(),
                         (self.control_dir / "experiment_arm_report.json").read_bytes())

    def test_failed_equivalence_smoke_prevents_b_and_leaves_no_comparison(self):
        events, launch = self.launches(mismatch=True)
        with (patch.object(experiment.subprocess, "Popen", side_effect=launch),
              patch.object(experiment.shared, "write_json", side_effect=self.write),
              patch.object(experiment, "current_source_hashes", return_value={}),
              self.assertRaisesRegex(ValueError, "first-update")):
            experiment.run_experiment(self.arguments())
        self.assertEqual(events, [("launch", "zero_penalty_check"), ("finished", "zero_penalty_check")])
        self.assertFalse((self.output / "comparison.json").exists())
        self.assertFalse((self.output / "wait_penalty").exists())
        self.assertEqual(json.loads((self.output / "experiment.json").read_text())["status"], "failed")

    def test_worker_failure_is_not_reported_as_an_experiment_result(self):
        events, launch = self.launches(returncode=1)
        with (patch.object(experiment.subprocess, "Popen", side_effect=launch),
              patch.object(experiment.shared, "write_json", side_effect=self.write),
              patch.object(experiment, "current_source_hashes", return_value={}), self.assertRaises(RuntimeError)):
            experiment.run_experiment(self.arguments())
        self.assertEqual(len(events), 2)
        self.assertFalse((self.output / "comparison.json").exists())

    def test_watchdog_stops_only_owned_process_and_never_launches_b(self):
        process = SimpleNamespace(pid=123, poll=lambda: None)
        process.wait = lambda **kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("owned", 10))
        with (patch.object(experiment.subprocess, "Popen", return_value=process) as launch,
              patch.object(experiment.shared, "stop_owned_process") as stop,
              patch.object(experiment.shared, "write_json", side_effect=self.write),
              patch.object(experiment, "current_source_hashes", return_value={}),
              patch.object(experiment, "monotonic", side_effect=[0, 1801]), self.assertRaises(TimeoutError)):
            experiment.run_experiment(self.arguments())
        launch.assert_called_once()
        stop.assert_called_with(process)
        self.assertFalse((self.output / "comparison.json").exists())
        self.assertFalse((self.output / "wait_penalty").exists())
        plan = json.loads((self.output / "experiment.json").read_text())
        self.assertEqual(plan["status"], "interrupted")


if __name__ == "__main__":
    unittest.main()
