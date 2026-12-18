"""CPU-only tests for predicted-state reconstruction and real action generation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import importlib.util
import math
from numbers import Real
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


class DreamerStateAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [name for name in ("gymnasium", "salabim") if importlib.util.find_spec(name) is None]
        if missing:
            raise unittest.SkipTest("Optional simulation dependencies missing: " + ", ".join(missing))
        from SpineML.Control.RLPolicy.Dreamer.DreamerStateAdapter import (
            DreamerStateAdapter, InvalidImaginedState,
        )
        from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv
        from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
            GlobalSimulationEvaluation, GlobalSimulationWeights,
        )
        cls.adapter_class = DreamerStateAdapter
        cls.invalid = InvalidImaginedState
        evaluation = GlobalSimulationEvaluation(
            GlobalSimulationWeights(
                makespan=1.0, total_tardiness=1.0, total_transport_time=1.0,
                tool_change_time=1.0, rework_job_penalty=1.0, scrap_job_penalty=1.0,
            ), baseline_reference_values={
                "makespan": 1.0, "total_tardiness": 1.0,
                "total_transport_time": 1.0, "tool_change_time": 1.0,
            },
        )
        model = Path(__file__).resolve().parents[1] / "sources/examples/normal/example-5.py"
        environment = SpineRLEnv(model, evaluation, response_timeout=30.0, include_debug_info=False)
        try:
            observation, _ = environment.reset(seed=17)
            cls.cases = []
            metadata = DreamerStateAdapter.capture(environment.encoder, environment._request)
            metadata["reward_context"] = {
                "global_weights": asdict(evaluation.weights),
                "reference_values": dict(evaluation.baseline_reference_values),
                "max_simulation_time": environment.max_simulation_time,
            }
            # Several requests share one snapshot and carry the already selected
            # actions; metadata must still be captured only once per episode.
            for _ in range(100):
                cls.cases.append((
                    deepcopy({key: observation[key] for key in ("context", "entities")}),
                    deepcopy(observation["candidates"]),
                    deepcopy(environment._request.candidates),
                ))
                observation, _, terminated, truncated, _ = environment.step(0)
                if terminated or truncated:
                    break
            cls.metadata = metadata
        finally:
            environment.close()

    def setUp(self):
        self.adapter = self.adapter_class(self.metadata)
        self.state = deepcopy(self.cases[0][0])

    def test_real_states_regenerate_real_candidates_without_candidate_input(self):
        for state, candidates, actions in self.cases:
            with self.subTest(current_context=state["context"].tolist()):
                generated = self.adapter.generate(state)
                self.assertEqual(len(generated["actions"]), len(actions))
                for predicted, actual in zip(generated["actions"], actions):
                    self.assertEqual(predicted["action_type"], actual["action_type"])
                    self.assertEqual(set(predicted["payload"]), set(actual["payload"]))
                    for key, value in actual["payload"].items():
                        if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
                            self.assertTrue(math.isclose(predicted["payload"][key], value, rel_tol=1e-3, abs_tol=1e-3))
                        else:
                            self.assertEqual(predicted["payload"][key], value)
                np.testing.assert_array_equal(generated["mask"], candidates["mask"])
                # The state encoder uses float32 x/(1+abs(x)); its inverse loses
                # precision at large times, which propagates to EDD priorities.
                np.testing.assert_allclose(generated["features"], candidates["features"], atol=1e-4)

    def test_metadata_is_detached_and_has_no_candidate_data(self):
        self.assertEqual(self.metadata["format"], self.adapter_class.FORMAT)
        self.assertNotIn("candidates", self.metadata)
        self.assertNotIn("candidates", self.metadata["snapshot"])
        self.adapter.metadata["snapshot"]["time"] = 999
        self.assertNotEqual(self.metadata["snapshot"]["time"], 999)

    def test_old_or_missing_metadata_is_rejected(self):
        for metadata in (None, {}, {"format": self.adapter_class.FORMAT, "version": -1}):
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                self.adapter_class(metadata)

    def test_learned_candidates_cannot_be_passed_to_adapter(self):
        self.state["candidates"] = deepcopy(self.cases[0][1])
        with self.assertRaises(self.invalid):
            self.adapter.generate(self.state)

    def test_nonfinite_or_wrong_shape_predictions_are_rejected(self):
        for value in (np.nan, np.inf):
            state = deepcopy(self.state)
            state["context"][0] = value
            with self.subTest(value=value), self.assertRaises(self.invalid):
                self.adapter.generate(state)
        self.state["context"] = self.state["context"][:-1]
        with self.assertRaises(self.invalid):
            self.adapter.generate(self.state)

    def test_time_cannot_be_negative(self):
        column = self.adapter.encoder.field_names["context"].index("time.value")
        self.state["context"][column] = -0.5
        with self.assertRaises(self.invalid):
            self.adapter.generate(self.state)

    def test_requester_must_be_the_next_waiting_object(self):
        column = self.adapter.encoder.field_names["context"].index("current_object_id.value")
        self.state["context"][column] = 0
        with self.assertRaises(self.invalid):
            self.adapter.generate(self.state)

    def test_no_candidate_is_not_replaced_by_fake_wait(self):
        with patch.object(self.adapter.generator, "generate_actions", return_value=[]):
            with self.assertRaises(self.invalid):
                self.adapter.generate(self.state)

    def test_static_configuration_and_identity_are_not_predicted(self):
        expected = deepcopy(self.metadata["snapshot"]["configuration_model"])
        self.state["entities"]["products"][:] = 0
        identity = self.adapter.encoder.field_names["objects"].index("object_id.value")
        self.state["entities"]["objects"][:, identity] = 0.99
        generated = self.adapter.generate(self.state)
        snapshot = generated["observation"].simulation_configuration_snapshot
        self.assertEqual(snapshot["configuration_model"], expected)
        self.assertEqual(
            set(snapshot["simulation_object_states_by_id"]),
            set(self.metadata["snapshot"]["simulation_object_states_by_id"]),
        )

    def test_field_decoder_roundtrips_number_boolean_none_and_special_reference(self):
        schemas_and_values = (
            (float, 2.0), (float, -3.0), (float, math.inf), (float, -math.inf),
            (bool, False), (bool, True),
            ({"value": float, "allow_none": True}, None),
            (("a", "b"), "b"),
            ({"id_from": "products", "special_values": ("unconfigured", "defect")}, "defect"),
        )
        for schema, value in schemas_and_values:
            encoded = self.adapter.encoder.fields.encode(schema, value)
            decoded, end = self.adapter._read(schema, encoded)
            with self.subTest(schema=schema, value=value):
                self.assertEqual(end, len(encoded))
                if isinstance(value, float) and math.isfinite(value):
                    self.assertAlmostEqual(decoded, value, places=5)
                else:
                    self.assertEqual(decoded, value)

    def test_missing_object_rows_are_rejected(self):
        self.state["entities"]["objects_mask"][0] = 0
        with self.assertRaises(self.invalid):
            self.adapter.generate(self.state)

    def test_inconsistent_robot_load_flag_is_rejected(self):
        keys = self.metadata["row_keys"]["objects"]
        templates = self.metadata["snapshot"]["simulation_object_states_by_id"]
        row = next(index for index, key in enumerate(keys) if templates[key]["object_type"] == "main_robot")
        column = self.adapter.encoder.field_names["objects"].index("is_loaded.value")
        self.state["entities"]["objects"][row, column] = 1
        with self.assertRaises(self.invalid):
            self.adapter.generate(self.state)

    def test_actual_generator_and_torchrl_imagination_are_connected(self):
        """Fixed real decoded state tests wiring, not learned prediction quality."""
        required = ("torch", "torchrl", "tensordict", "stable_baselines3")
        if any(importlib.util.find_spec(name) is None for name in required):
            self.skipTest("Optional Dreamer dependencies missing")
        import torch
        from gymnasium import spaces
        from SpineML.Control.RLPolicy.Dreamer.DreamerNetworks import DreamerPolicy

        torch.set_num_threads(1)
        torch.manual_seed(7)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = DreamerPolicy(
            self.adapter.observation_space, spaces.Discrete(self.adapter.encoder.max_actions),
            lambda _: 0.0003, hidden_dim=16, stochastic_variables=2,
            stochastic_classes=2, imagination_horizon=2,
            network_schema=self.adapter.encoder.network_schema,
        ).to(device)
        self.assertEqual(policy.device.type, device)
        observations = [
            {**deepcopy(state), "candidates": deepcopy(candidates)}
            for state, candidates, _ in self.cases[:3]
        ]
        flat = policy._flat_observation(observations[0]).detach()

        class FixedDecodedState(torch.nn.Module):
            def __init__(self, value):
                super().__init__()
                self.register_buffer("value", value)

            def forward(self, state, belief):
                return self.value.expand(*state.shape[:-1], self.value.numel())

        # Only the source view is fixed; the trainable world model remains intact
        # and must remain frozen during the actor/critic update.
        policy.candidate_source.decoder = FixedDecodedState(flat)
        policy.candidate_source.time_head = FixedDecodedState(flat.new_zeros(2))
        window = {
            "observations": observations, "actions": [0, 0], "rewards": [0.0, 0.0],
            "terminated": [False, False], "truncated": [False, False], "train_start": 0,
            "state_adapter_context": self.metadata,
            "reward_time_totals": [[0.0, 0.0]] * 3,
        }
        expected = self.adapter.generate(self.state)
        before_world = [parameter.detach().clone() for parameter in policy.model_loss.world_model.parameters()]
        before_actor = [parameter.detach().clone() for parameter in policy.actor_network.scorer.parameters()]
        before_critic = [parameter.detach().clone() for parameter in policy.value_loss.value_model_params.parameters()]
        original_generate = self.adapter_class.generate
        generated = []

        def record(adapter, observation):
            result = original_generate(adapter, observation)
            generated.append(result)
            return result

        with patch.object(self.adapter_class, "generate", autospec=True, side_effect=record):
            metrics = policy.train_imagination([window])
        self.assertTrue(generated)
        self.assertEqual(metrics["valid_imagination_windows"], 1)
        self.assertEqual(metrics["invalid_imagination_windows"], 0)
        self.assertTrue(np.isfinite(metrics["loss"]))
        for result in generated:
            self.assertEqual(result["actions"], expected["actions"])
            np.testing.assert_array_equal(result["mask"], expected["mask"])
            np.testing.assert_array_equal(result["features"], expected["features"])
        for before, parameter in zip(before_world, policy.model_loss.world_model.parameters()):
            torch.testing.assert_close(before, parameter, rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(before, parameter)
                            for before, parameter in zip(before_actor, policy.actor_network.scorer.parameters())))
        self.assertTrue(any(not torch.equal(before, parameter)
                            for before, parameter in zip(before_critic, policy.value_loss.value_model_params.parameters())))
        self.assertIsNone(policy.candidate_source.adapter)


if __name__ == "__main__":
    unittest.main()
