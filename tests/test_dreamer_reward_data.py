"""Exact Salabim reward inputs, opt-in terminal states and streamed Dreamer metadata."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
import importlib
import importlib.util
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from SpineML.Control.RLPolicy.Dreamer.EpisodeStorage import open_episode
from SpineML.Control.RLPolicy.Dreamer.EpisodeWindowSampling import episode_window, validate_episode


_PACKAGE = "SpineML.Control.RLPolicy"


def _evaluation():
    from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
        GlobalSimulationEvaluation, GlobalSimulationWeights,
    )

    return GlobalSimulationEvaluation(
        GlobalSimulationWeights(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        baseline_reference_values={name: 1.0 for name in (
            "makespan", "total_tardiness", "total_transport_time", "tool_change_time",
        )},
    )


class RealRewardDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if any(importlib.util.find_spec(name) is None for name in ("gymnasium", "salabim")):
            raise unittest.SkipTest("Optional simulation dependencies are unavailable.")
        from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv

        cls.environment_class = SpineRLEnv
        cls.model = Path(__file__).resolve().parents[1] / "sources/examples/normal/example-5.py"

    @staticmethod
    def _reward_adapter(environment):
        from SpineML.Control.RLPolicy.Dreamer.DreamerStateAdapter import DreamerStateAdapter

        metadata = DreamerStateAdapter.capture(environment.encoder, environment._request)
        evaluation = environment.reward_model._evaluation
        metadata["reward_context"] = {
            "global_weights": asdict(evaluation.weights),
            "reference_values": dict(evaluation.baseline_reference_values),
            "max_simulation_time": environment.max_simulation_time,
        }
        return DreamerStateAdapter(metadata)

    def _assert_reward_parity(self, adapter, observation, reward, terminated, truncated, info):
        fixed = adapter.evaluate_reward(
            {name: observation[name] for name in ("context", "entities")},
            [info["reward_time_totals"][name] for name in ("total_transport_time", "tool_change_time")],
        )
        self.assertEqual(fixed["terminated"], terminated)
        self.assertEqual(fixed["truncated"], truncated)
        self.assertEqual(fixed["continuation"], 0.0 if terminated or truncated else 1.0)
        self.assertAlmostEqual(fixed["reward"], reward, delta=2e-4 * max(abs(reward), 1e-3))
        if "metrics" in info:
            decoded_metrics = asdict(fixed["metrics"])
            self.assertEqual(set(decoded_metrics), set(info["metrics"]))
            for name, actual in info["metrics"].items():
                if isinstance(actual, int):
                    self.assertEqual(decoded_metrics[name], actual, name)
                else:
                    # State floats use float32 x/(1+abs(x)); reversing this
                    # encoding is approximate, unlike the stored monitor totals.
                    self.assertAlmostEqual(decoded_metrics[name], actual,
                                           delta=2e-4 * max(abs(actual), 1.0), msg=name)

    def _episode(self, include_reward_metrics):
        environment = self.environment_class(
            self.model, _evaluation(), max_simulation_time=500.0,
            response_timeout=30.0, include_debug_info=False,
            include_reward_metrics=include_reward_metrics,
        )
        # A real, complete Salabim run, but only one job for this integration test.
        _, scenario = environment._model
        scenario.orders[:] = scenario.orders[:1]
        scenario.orders[0].quantity = 1
        try:
            observation, info = environment.reset(seed=17)
            adapter = self._reward_adapter(environment) if include_reward_metrics else None
            if adapter is not None:
                self._assert_reward_parity(adapter, observation, 0.0, False, False, info)
            observations, infos = [observation], [info]
            for _ in range(100):
                observation, reward, terminated, truncated, info = environment.step(0)
                if adapter is not None:
                    self._assert_reward_parity(adapter, observation, reward, terminated, truncated, info)
                observations.append(observation)
                infos.append(info)
                if terminated or truncated:
                    return observations, infos, reward, terminated, truncated
            self.fail("The one-job integration episode did not finish in 100 decisions.")
        finally:
            environment.close()

    def test_exact_time_totals_and_final_snapshot_are_dreamer_only(self):
        baseline_observations, baseline_infos, baseline_reward, terminated, truncated = self._episode(False)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(all("reward_time_totals" not in info for info in baseline_infos))
        self.assertEqual(int(baseline_observations[-1]["entities"]["objects_mask"].sum()), 0)

        observations, infos, reward, terminated, truncated = self._episode(True)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(len(observations), len(baseline_observations))
        self.assertEqual(infos[-1]["metrics"], baseline_infos[-1]["metrics"])
        self.assertEqual(reward, baseline_reward)
        self.assertGreater(int(observations[-1]["entities"]["objects_mask"].sum()), 0)
        self.assertFalse(bool(observations[-1]["candidates"]["mask"].any()))
        self.assertEqual(set(observations[-1]), {"context", "entities", "candidates"})
        for name in ("total_transport_time", "tool_change_time"):
            totals = [info["reward_time_totals"][name] for info in infos]
            self.assertEqual(totals[0], 0.0)
            self.assertTrue(all(old <= new for old, new in zip(totals, totals[1:])))
            self.assertGreater(totals[-1], 0.0)
            self.assertEqual(totals[-1], infos[-1]["metrics"][name])

    def test_time_limit_retains_snapshot_and_actual_counters(self):
        environment = self.environment_class(
            self.model, _evaluation(), max_simulation_time=0.001,
            response_timeout=30.0, include_debug_info=False, include_reward_metrics=True,
        )
        try:
            observation, info = environment.reset(seed=17)
            adapter = self._reward_adapter(environment)
            self._assert_reward_parity(adapter, observation, 0.0, False, False, info)
            for _ in range(100):
                observation, reward, terminated, truncated, info = environment.step(0)
                self._assert_reward_parity(adapter, observation, reward, terminated, truncated, info)
                if terminated or truncated:
                    self.assertFalse(terminated)
                    self.assertTrue(truncated)
                    self.assertEqual(reward, -1.0)
                    self.assertEqual(info["truncation_reason"], "max_simulation_time")
                    self.assertGreater(int(observation["entities"]["objects_mask"].sum()), 0)
                    for name, value in info["reward_time_totals"].items():
                        self.assertEqual(value, info["metrics"][name])
                    break
            else:
                self.fail("The bounded integration episode did not reach its time limit.")
        finally:
            environment.close()

    def test_include_reward_metrics_requires_boolean(self):
        with self.assertRaisesRegex(ValueError, "include_reward_metrics"):
            self.environment_class(self.model, _evaluation(), include_reward_metrics=1)


class DreamerRewardMetadataTests(unittest.TestCase):
    def _run_worker(self, *, missing_totals=False):
        runner = importlib.import_module(f"{_PACKAGE}.Dreamer.DreamerEpisodeRunner")
        evaluation = _evaluation()
        unwrapped = SimpleNamespace(
            include_reward_metrics=False, encoder=object(), _request=object(),
            reward_model=SimpleNamespace(_evaluation=evaluation), max_simulation_time=123.0,
        )

        def observation():
            return {"candidates": {"mask": np.ones(1, dtype=np.int8)}}

        def info(index):
            values = {"episode_seed": 31}
            if not missing_totals:
                values["reward_time_totals"] = {
                    "total_transport_time": float(index * 2),
                    "tool_change_time": float(index),
                }
            return values

        environment = SimpleNamespace(unwrapped=unwrapped, close=Mock())
        environment.reset = Mock(side_effect=lambda seed: (observation(), info(0)))
        environment.step = Mock(side_effect=[
            (observation(), 0.0, False, False, info(1)),
            (observation(), 0.25, True, False, info(2)),
        ])
        policy = Mock()
        policy.to.return_value = policy
        policy.predict.return_value = (np.asarray(0), None)
        inference = ModuleType(f"{_PACKAGE}.Dreamer.DreamerInference")
        inference.DreamerInferencePolicy = Mock(return_value=policy)
        adapter = ModuleType(f"{_PACKAGE}.Dreamer.DreamerStateAdapter")
        adapter.DreamerStateAdapter = SimpleNamespace(capture=Mock(return_value={"format": "test"}))
        torch = ModuleType("torch")
        torch.set_num_threads = Mock()
        torch.manual_seed = Mock()
        torch.load = Mock(return_value={})
        remaining = SimpleNamespace(value=1, get_lock=lambda: nullcontext())
        abort = SimpleNamespace(is_set=lambda: False)
        messages = []
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict("sys.modules", {"torch": torch, inference.__name__: inference, adapter.__name__: adapter}),
            patch.object(runner, "_send_result", side_effect=lambda results, message, event: messages.append(message)),
        ):
            runner._run_dreamer_worker(
                0, lambda: environment, object(), SimpleNamespace(n=1), {},
                17, b"parameters", 3, Mock(), abort, remaining, 1, (31,), False, temporary,
            )
            paths = [Path(temporary) / message[2]["episode_file"] for message in messages if message[0] == "episode"]
            episode = dict(open_episode(paths[0])) if paths else None
        return environment, messages, episode

    def test_worker_stores_t_plus_one_times_and_static_evaluator(self):
        environment, messages, episode = self._run_worker()
        self.assertEqual([message[0] for message in messages], ["episode", "done"])
        self.assertTrue(environment.unwrapped.include_reward_metrics)
        self.assertTrue(environment.close.called)
        self.assertEqual(episode["reward_time_totals"], [[0.0, 0.0], [2.0, 1.0], [4.0, 2.0]])
        context = episode["state_adapter_context"]["reward_context"]
        self.assertEqual(context["max_simulation_time"], 123.0)
        self.assertEqual(context["global_weights"]["makespan"], 1.0)
        self.assertEqual(context["reference_values"]["total_transport_time"], 1.0)

    def test_worker_rejects_missing_actual_counters(self):
        environment, messages, episode = self._run_worker(missing_totals=True)
        self.assertIsNone(episode)
        self.assertEqual([message[0] for message in messages], ["error", "done"])
        self.assertIn("Reward-Zeiten", messages[0][2])
        self.assertFalse(environment.step.called)
        self.assertTrue(environment.close.called)

    @staticmethod
    def _episode(totals):
        return {
            "observations": [{}, {}, {}], "actions": [0, 0], "rewards": [0.0, 0.25],
            "terminals": [False, True], "truncations": [False, False],
            "reward_time_totals": totals,
        }

    def test_windows_keep_aligned_metric_pairs_including_terminal_state(self):
        episode = self._episode([[0.0, 0.0], [2.0, 1.0], [4.0, 2.0]])
        self.assertEqual(validate_episode(episode), 2)
        self.assertEqual(episode_window(episode, 0, 1)["reward_time_totals"], [[0.0, 0.0], [2.0, 1.0]])
        self.assertEqual(episode_window(episode, 1, 2)["reward_time_totals"], episode["reward_time_totals"])

    def test_bad_metric_pairs_are_rejected(self):
        for totals in (
            [[0, 0], [1, 1]], [[0, 0], [1], [2, 2]],
            [[0, 0], [float("nan"), 1], [2, 2]],
            [[0, 0], [-1, 1], [2, 2]], [[0, 0], [2, 1], [1, 2]],
            [[0, 0], [True, 1], [2, 2]],
        ):
            with self.subTest(totals=totals), self.assertRaises(ValueError):
                validate_episode(self._episode(totals))


if __name__ == "__main__":
    unittest.main()
