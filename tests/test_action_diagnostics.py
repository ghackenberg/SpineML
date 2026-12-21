"""CPU-only checks for faithful, JSON-safe action probability diagnostics."""

from __future__ import annotations

import builtins
from copy import deepcopy
import importlib
import importlib.util
from io import StringIO
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "sources" / "tools" / "action_diagnostics.py"
SPEC = importlib.util.spec_from_file_location("action_diagnostics", SCRIPT)
diagnostics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostics)


def request_fixture(candidates=None):
    if candidates is None:
        candidates = (
            {"action_type": "wait_machine", "payload": {"machine_id": "machine-1"}},
            {"action_type": "process_machine_job", "payload": {
                "machine_id": "machine-1", "job_id": "job-1",
                "route": {"operation_ids": ["operation-1", "operation-2"]},
            }},
            {"action_type": "pick_machine_job", "payload": {
                "machine_id": "machine-1", "job_id": "job-2",
            }},
        )
    snapshot = {
        "time": 12.5,
        "simulation_object_states_by_id": {"machine-1": {
            "object_type": "machine", "object_id": "machine-1", "state": "waiting",
        }},
    }
    return SimpleNamespace(
        observation=SimpleNamespace(
            simulation_configuration_snapshot=snapshot, current_object_id="machine-1",
        ),
        candidates=tuple(candidates),
        selected_actions=(),
    )


class DecisionRecordTests(unittest.TestCase):
    def record(self, request=None, **changes):
        values = {
            "mask": [True, True, True, False, False],
            "logits": [math.log(0.34), math.log(0.33), math.log(0.33), -math.inf, -math.inf],
            "probabilities": [0.34, 0.33, 0.33, 0.0, 0.0],
            "selected": 0, "step": 7, "mode": "argmax",
        }
        values.update(changes)
        return diagnostics.decision_record(request or request_fixture(), **values)

    def test_module_import_does_not_require_optional_or_simulation_dependencies(self):
        actual_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.split(".", 1)[0] in {"torch", "numpy", "gymnasium", "tianshou", "salabim", "SpineML"}:
                raise AssertionError(f"Unexpected eager dependency import: {name}")
            return actual_import(name, *args, **kwargs)

        spec = importlib.util.spec_from_file_location("action_diagnostics_import_fixture", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        with patch.object(builtins, "__import__", side_effect=guarded_import):
            spec.loader.exec_module(module)
        self.assertTrue(callable(module.decision_record))

    def test_wait_argmax_is_distinct_from_collective_non_wait_mass(self):
        record = self.record()
        self.assertEqual(record["selected_index"], 0)
        self.assertEqual(record["selected_action_type"], "wait_machine")
        self.assertTrue(record["selected_is_wait"])
        self.assertEqual(record["argmax_index"], 0)
        self.assertEqual(record["argmax_action_type"], "wait_machine")
        self.assertTrue(record["argmax_is_wait"])
        self.assertAlmostEqual(record["wait_probability"], 0.34)
        self.assertAlmostEqual(record["non_wait_probability"], 0.66)
        self.assertGreater(record["non_wait_probability"], record["wait_probability"])
        self.assertAlmostEqual(record["top_probability"], 0.34)
        self.assertAlmostEqual(record["top_logit_gap"], math.log(0.34) - math.log(0.33))
        self.assertEqual(record["exact_top_tie_count"], 1)

    def test_padding_is_omitted_and_record_is_strict_json(self):
        record = self.record()
        rows = record["candidates"]
        self.assertEqual([row["index"] for row in rows], [0, 1, 2])
        self.assertEqual([row["action_type"] for row in rows], [
            "wait_machine", "process_machine_job", "pick_machine_job",
        ])
        self.assertEqual([row["is_wait"] for row in rows], [True, False, False])
        self.assertEqual([row["probability"] for row in rows], [0.34, 0.33, 0.33])
        for row, expected in zip(rows, [0.34, 0.33, 0.33]):
            self.assertAlmostEqual(row["logit"], math.log(expected))
        self.assertEqual(json.loads(json.dumps(record, allow_nan=False)), record)

    def test_exact_tie_uses_first_candidate_not_selected_candidate(self):
        request = request_fixture(request_fixture().candidates[:2])
        record = self.record(
            request, mask=[True, True, False], logits=[2.0, 2.0, -math.inf],
            probabilities=[0.5, 0.5, 0.0], selected=1, mode="sampling",
        )
        self.assertEqual(record["selected_index"], 1)
        self.assertFalse(record["selected_is_wait"])
        self.assertEqual(record["argmax_index"], 0)
        self.assertTrue(record["argmax_is_wait"])
        self.assertEqual(record["exact_top_tie_count"], 2)
        self.assertEqual(record["top_logit_gap"], 0.0)

    def test_single_candidate_has_no_runner_up_gap(self):
        request = request_fixture(request_fixture().candidates[:1])
        record = self.record(
            request, mask=[True, False], logits=[-4.0, -math.inf],
            probabilities=[1.0, 0.0], selected=0,
        )
        self.assertEqual(record["wait_probability"], 1.0)
        self.assertEqual(record["non_wait_probability"], 0.0)
        self.assertEqual(record["exact_top_tie_count"], 1)
        self.assertIsNone(record["top_logit_gap"])
        json.dumps(record, allow_nan=False)

    def test_copied_payload_is_independent_and_source_request_is_not_mutated(self):
        request = request_fixture()
        before = deepcopy(request)
        record = self.record(request)
        self.assertEqual(request, before)
        payload = record["candidates"][1]["payload"]
        self.assertEqual(payload, request.candidates[1]["payload"])
        self.assertIsNot(payload, request.candidates[1]["payload"])
        payload["route"]["operation_ids"].append("diagnostic-only")
        self.assertEqual(request, before)
        request.candidates[1]["payload"]["route"]["operation_ids"].append("source-only")
        self.assertNotIn("source-only", payload["route"]["operation_ids"])

    def test_rejects_mask_that_does_not_match_raw_candidate_prefix(self):
        for mask in (
            [True, True], [True, True, False, False, False],
            [True, False, True, False, False], [True, True, True, True, False],
            [False, False, False, False, False], [True, True, True, 0.5, False],
        ):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                self.record(mask=mask)

    def test_rejects_invalid_selected_index(self):
        for selected in (-1, 3, 5, True, 1.5):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                self.record(selected=selected)

    def test_argmax_mode_rejects_a_selected_candidate_that_is_not_the_argmax(self):
        with self.assertRaises(ValueError):
            self.record(selected=1)

    def test_rejects_nonfinite_valid_values_and_invalid_probability_vectors(self):
        cases = [
            {"logits": [math.nan, 0.0, 0.0, -math.inf, -math.inf]},
            {"logits": [math.inf, 0.0, 0.0, -math.inf, -math.inf]},
            {"logits": [-math.inf, 0.0, 0.0, -math.inf, -math.inf]},
            {"logits": [0.0, 0.0]},
            {"probabilities": [math.nan, 0.33, 0.33, 0.0, 0.0]},
            {"probabilities": [math.inf, 0.33, 0.33, 0.0, 0.0]},
            {"probabilities": [-0.1, 0.55, 0.55, 0.0, 0.0]},
            {"probabilities": [1.01, 0.0, 0.0, 0.0, 0.0]},
            {"probabilities": [0.3, 0.3, 0.3, 0.0, 0.0]},
            {"probabilities": [0.34, 0.33, 0.33, 0.01, 0.0]},
            {"probabilities": [0.34, 0.33, 0.33]},
        ]
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.record(**changes)

    def test_summary_counts_actual_selections_separately_from_argmax(self):
        records = [self.record(), self.record(
            probabilities=[0.2, 0.7, 0.1, 0.0, 0.0],
            logits=[math.log(0.2), math.log(0.7), math.log(0.1), -math.inf, -math.inf],
            selected=2, step=8, mode="sampling",
        )]
        summary = diagnostics.summarize_trace(records)
        self.assertEqual(summary["decisions"], 2)
        self.assertEqual(summary["wait_selections"], 1)
        self.assertEqual(summary["non_wait_selections"], 1)
        self.assertEqual(summary["argmax_wait_decisions"], 1)
        self.assertEqual(summary["action_counts"], {"wait_machine": 1, "pick_machine_job": 1})
        self.assertAlmostEqual(summary["mean_wait_probability"], 0.27)
        self.assertAlmostEqual(summary["mean_top_probability"], 0.52)
        json.dumps(summary, allow_nan=False)


class DistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [name for name in ("torch", "numpy") if importlib.util.find_spec(name) is None]
        if missing:
            raise unittest.SkipTest("Optional inference dependencies missing: " + ", ".join(missing))
        cls.torch = importlib.import_module("torch")
        cls.np = importlib.import_module("numpy")

    def setUp(self):
        torch, np = self.torch, self.np
        initial = self.random_state()
        self.addCleanup(self.restore_random_state, initial)

        class ToyPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scorer = torch.nn.Sequential(
                    torch.nn.Linear(2, 3), torch.nn.Tanh(), torch.nn.Linear(3, 1),
                )
                with torch.no_grad():
                    self.scorer[0].weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]]))
                    self.scorer[0].bias.copy_(torch.tensor([0.1, -0.2, 0.3]))
                    self.scorer[2].weight.copy_(torch.tensor([[0.4, -0.7, 0.2]]))
                    self.scorer[2].bias.fill_(0.05)
                self.last_grad_enabled = None
                self.fail = False

            @property
            def device(self):
                return next(self.parameters()).device

            def logits(self, observation):
                # Extra forward passes must not advance any of these global streams.
                random.random()
                np.random.random()
                torch.rand(3, device=self.device)
                self.last_grad_enabled = torch.is_grad_enabled()
                if self.fail:
                    raise RuntimeError("fixture inference failure")
                features = torch.as_tensor(observation["candidates"]["features"], device=self.device)
                mask = torch.as_tensor(observation["candidates"]["mask"], device=self.device).bool()
                return self.scorer(features).squeeze(-1).masked_fill(~mask, -torch.inf).unsqueeze(0)

        self.network = SimpleNamespace(policy=ToyPolicy().eval())
        self.observation = {"candidates": {
            "features": np.array([[0.1, 0.2], [0.3, -0.4], [-0.2, 0.7], [9.0, 9.0], [8.0, 8.0]],
                                 dtype=np.float32),
            "mask": np.array([True, True, True, False, False]),
        }}

    def random_state(self):
        return random.getstate(), deepcopy(self.np.random.get_state()), self.torch.get_rng_state().clone()

    def restore_random_state(self, state):
        random.setstate(state[0])
        self.np.random.set_state(state[1])
        self.torch.set_rng_state(state[2])

    def assert_random_state_equal(self, expected, actual):
        self.assertEqual(expected[0], actual[0])
        self.assertEqual(expected[1][0], actual[1][0])
        self.np.testing.assert_array_equal(expected[1][1], actual[1][1])
        self.assertEqual(expected[1][2:], actual[1][2:])
        self.assertTrue(self.torch.equal(expected[2], actual[2]))

    def test_returns_masked_logits_and_normalized_softmax_without_training(self):
        torch = self.torch
        policy = self.network.policy
        weights = {name: value.clone() for name, value in policy.state_dict().items()}
        with torch.no_grad():
            features = torch.as_tensor(self.observation["candidates"]["features"])
            expected_logits = policy.scorer(features).squeeze(-1)
            expected_logits[3:] = -torch.inf
            expected_probabilities = torch.softmax(expected_logits, dim=-1)
        before = self.random_state()
        logits, probabilities = diagnostics.distribution(self.network, self.observation)
        self.assertIsInstance(logits, list)
        self.assertIsInstance(probabilities, list)
        self.np.testing.assert_allclose(logits, expected_logits.tolist(), rtol=1e-6)
        self.np.testing.assert_allclose(probabilities, expected_probabilities.tolist(), rtol=1e-6)
        self.assertEqual(logits[3:], [-math.inf, -math.inf])
        self.assertEqual(probabilities[3:], [0.0, 0.0])
        self.assertAlmostEqual(sum(probabilities), 1.0, places=6)
        self.assertFalse(policy.training)
        self.assertFalse(policy.last_grad_enabled)
        self.assertTrue(all(parameter.grad is None for parameter in policy.parameters()))
        for name, value in policy.state_dict().items():
            self.assertTrue(torch.equal(value, weights[name]), name)
        self.assert_random_state_equal(before, self.random_state())

    def test_extra_diagnostic_pass_does_not_change_subsequent_categorical_samples(self):
        torch = self.torch
        random.seed(197)
        self.np.random.seed(197)
        torch.random.default_generator.manual_seed(197)
        before = self.random_state()
        logits = self.network.policy.logits(self.observation)
        expected = torch.distributions.Categorical(logits=logits).sample((32,))
        expected_after = self.random_state()
        self.restore_random_state(before)
        diagnostics.distribution(self.network, self.observation)
        logits = self.network.policy.logits(self.observation)
        actual = torch.distributions.Categorical(logits=logits).sample((32,))
        self.assertTrue(torch.equal(expected, actual))
        self.assert_random_state_equal(expected_after, self.random_state())

    def test_failed_extra_pass_also_restores_all_rng_streams(self):
        self.network.policy.fail = True
        before = self.random_state()
        with self.assertRaisesRegex(RuntimeError, "fixture inference failure"):
            diagnostics.distribution(self.network, self.observation)
        self.assert_random_state_equal(before, self.random_state())
        self.assertFalse(self.network.policy.training)

    def prefix(self, *, policy_seed=None, deterministic=False, decisions=24):
        """CPU toy inference with an unchanged observation and isolated simulation RNG."""
        torch, np = self.torch, self.np
        observation = self.observation
        inference_draws = []

        def predict(observation, state=None, deterministic=True):
            inference_draws.append((random.random(), float(np.random.random()), float(torch.rand(()))))
            with torch.inference_mode():
                logits = self.network.policy.logits(observation)
                action = logits.argmax(dim=1) if deterministic else torch.distributions.Categorical(logits=logits).sample()
            return action.cpu().numpy(), state

        class FakeEnvironment:
            def __init__(self):
                self.unwrapped = self
                self._request = request_fixture()
                self.reset_seeds = []
                self.actions = []
                self.simulation_draws = []

            def reset(self, *, seed):
                self.reset_seeds.append(seed)
                random.seed(seed)
                return observation, {"simulation_time": 12.5}

            def step(self, action):
                self.actions.append(action)
                self.simulation_draws.append(random.random())
                self._request.observation.simulation_configuration_snapshot["time"] += 1
                return observation, 0.0, False, False, {"simulation_time": 12.5 + len(self.actions)}

        self.network.predict = predict
        environment = FakeEnvironment()
        output = StringIO()
        result = diagnostics.trace_prefix(self.network, environment, 91,
                                          policy_seed=policy_seed, deterministic=deterministic,
                                          trace_decisions=decisions, stream=output)
        return result, environment, inference_draws, [json.loads(line) for line in output.getvalue().splitlines()]

    def test_policy_seed_changes_policy_stream_but_not_reset_or_simulation_stream(self):
        first, env_first, draws_first, records = self.prefix(policy_seed=501)
        again, env_again, draws_again, _ = self.prefix(policy_seed=501)
        other, env_other, draws_other, _ = self.prefix(policy_seed=502)
        self.assertEqual(env_first.reset_seeds, [91])
        self.assertEqual(env_again.reset_seeds, [91])
        self.assertEqual(env_other.reset_seeds, [91])
        self.assertEqual(draws_first, draws_again)
        self.assertEqual(env_first.actions, env_again.actions)
        self.assertNotEqual(draws_first, draws_other)
        self.assertEqual(env_first.simulation_draws, env_other.simulation_draws)
        self.assertEqual(first["policy_seed"], 501)
        self.assertEqual(first["policy_seed_mode"], "independent")
        self.assertEqual(other["policy_seed"], 502)
        self.assertEqual(first["initial_observation_sha256"], other["initial_observation_sha256"])
        self.assertTrue(all(row["simulation_seed"] == 91 and row["policy_seed"] == 501 for row in records))

    def test_omitted_policy_seed_retains_original_seed_coupling(self):
        default, env_default, default_draws, records = self.prefix()
        explicit, env_explicit, explicit_draws, _ = self.prefix(policy_seed=91)
        self.assertEqual(default_draws, explicit_draws)
        self.assertEqual(env_default.actions, env_explicit.actions)
        self.assertEqual(default["policy_seed"], 91)
        self.assertEqual(default["policy_seed_mode"], "simulation_seed")
        self.assertEqual(explicit["policy_seed_mode"], "independent")
        self.assertTrue(all(row["policy_seed_mode"] == "simulation_seed" for row in records))

    def test_argmax_choices_do_not_depend_on_policy_seed(self):
        _, env_first, _, _ = self.prefix(policy_seed=501, deterministic=True)
        _, env_other, _, _ = self.prefix(policy_seed=502, deterministic=True)
        self.assertEqual(env_first.actions, env_other.actions)

    def test_invalid_policy_seed_is_rejected_before_reset_or_inference(self):
        for value in (True, False, -1, 2**64, 501.0, "501"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Policy-Seed"):
                diagnostics.trace_prefix(None, None, 91, deterministic=False,
                                          trace_decisions=1, stream=StringIO(), policy_seed=value)


if __name__ == "__main__":
    unittest.main()
