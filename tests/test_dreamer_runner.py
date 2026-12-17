"""Check episode/seed scheduling without starting CUDA or child processes."""

from __future__ import annotations

from contextlib import nullcontext
import importlib
from pathlib import Path
import pickle
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


_PACKAGE = "SpineML.Control.RLPolicy"


class _RemainingEpisodes:
    def __init__(self, value):
        self.value = value

    def get_lock(self):
        return nullcontext()


class _Environment:
    def __init__(self, *, wrong_seed=False, omit_seed=False):
        self.reset = Mock(side_effect=self._reset)
        self.closed = False
        self.wrong_seed = wrong_seed
        self.omit_seed = omit_seed

    def _reset(self, *, seed=None):
        self.seed = 99 if seed is None else seed
        self.steps = 0
        reported_seed = self.seed + int(self.wrong_seed)
        return self.observation(), {} if self.omit_seed else {"episode_seed": reported_seed}

    @staticmethod
    def observation():
        return {"candidates": {"mask": np.ones(1, dtype=np.int8)}}

    def step(self, action):
        self.steps += 1
        info = {} if self.omit_seed else {"episode_seed": self.seed}
        return self.observation(), 0.0, self.steps == 2, False, info

    def close(self):
        self.closed = True


class DreamerRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner_module = importlib.import_module(f"{_PACKAGE}.Dreamer.DreamerEpisodeRunner")

    def _run_worker(
        self, *, worker_id=0, remaining=2, total=2,
        seeds=(100, 101), deterministic=True, wrong_seed=False, omit_seed=False, step_error=False,
        cancel_after_first_step=False, state_adapter_context=None, missing_start_snapshot=False,
        capture_error=False,
    ):
        environment = _Environment(wrong_seed=wrong_seed, omit_seed=omit_seed)
        if state_adapter_context is not None or missing_start_snapshot:
            environment.unwrapped = SimpleNamespace(
                encoder=object(), _request=None if missing_start_snapshot else object(),
            )
        if step_error:
            environment.step = Mock(side_effect=RuntimeError("simulation failed"))
        temporary = tempfile.TemporaryDirectory(prefix="dreamer-stream-runner-test-")
        self.addCleanup(temporary.cleanup)
        self.episode_directory = Path(temporary.name)
        policy = Mock()
        policy.to.return_value = policy
        policy.predict.side_effect = lambda observation, state, deterministic: (np.asarray(0), ("memory",))
        inference_module = ModuleType(f"{_PACKAGE}.Dreamer.DreamerInference")
        inference_module.DreamerInferencePolicy = Mock(return_value=policy)
        adapter_module = ModuleType(f"{_PACKAGE}.Dreamer.DreamerStateAdapter")
        self.capture = Mock(return_value=state_adapter_context)
        if capture_error:
            self.capture.side_effect = ValueError("invalid state adapter context")
        adapter_module.DreamerStateAdapter = SimpleNamespace(capture=self.capture)
        torch_module = ModuleType("torch")
        torch_module.set_num_threads = Mock()
        torch_module.manual_seed = Mock()
        torch_module.load = Mock(return_value={})
        abort = Mock()
        abort.is_set.side_effect = lambda: cancel_after_first_step and getattr(environment, "steps", 0) >= 1
        sent = []
        with (
            patch.dict("sys.modules", {
                "torch": torch_module,
                inference_module.__name__: inference_module,
                adapter_module.__name__: adapter_module,
            }),
            patch.object(self.runner_module, "_send_result", side_effect=lambda results, message, event: sent.append(message)),
        ):
            self.runner_module._run_dreamer_worker(
                worker_id, lambda: environment, object(), SimpleNamespace(n=1), {},
                5, b"parameters", 9, Mock(), abort, _RemainingEpisodes(remaining),
                total, seeds, deterministic, temporary.name,
            )
        return environment, policy, torch_module, sent

    def _episodes(self, sent):
        return [self.runner_module.open_episode(self.episode_directory / message[2]["episode_file"])
                for message in sent if message[0] == "episode"]

    def test_worker_uses_ticket_seeds_and_resets_memory_between_episodes(self):
        environment, policy, torch_module, sent = self._run_worker(worker_id=7)
        self.assertEqual(environment.reset.call_args_list, [unittest.mock.call(seed=100), unittest.mock.call(seed=101)])
        calls = policy.predict.call_args_list
        self.assertEqual([call.kwargs["state"] for call in calls], [None, ("memory",), None, ("memory",)])
        self.assertTrue(all(call.kwargs["deterministic"] for call in calls))
        self.assertEqual([call.args[0] for call in torch_module.manual_seed.call_args_list][-2:], [5, 6])
        episodes = self._episodes(sent)
        self.assertEqual([episode["seed"] for episode in episodes], [100, 101])
        self.assertEqual([episode["collection_ticket"] for episode in episodes], [2, 1])
        self.assertTrue(environment.closed)
        self.assertEqual(sent[-1], ("done", 7, None))

    def test_ticket_not_worker_number_determines_seed_and_policy_randomness(self):
        for worker_id in (0, 3):
            with self.subTest(worker_id=worker_id):
                environment, _, torch_module, sent = self._run_worker(
                    worker_id=worker_id, remaining=1, total=3, seeds=(10, 20, 30),
                )
                environment.reset.assert_called_once_with(seed=30)
                self.assertEqual(torch_module.manual_seed.call_args.args, (7,))
                self.assertEqual(self._episodes(sent)[0]["seed"], 30)

    def test_no_seed_schedule_keeps_environment_reset_default(self):
        environment, policy, _, sent = self._run_worker(remaining=1, total=1, seeds=None, deterministic=False)
        environment.reset.assert_called_once_with()
        self.assertFalse(any(call.kwargs["deterministic"] for call in policy.predict.call_args_list))
        self.assertEqual(self._episodes(sent)[0]["seed"], 99)

    def test_wrong_reported_seed_is_an_error_and_closes_the_environment(self):
        environment, policy, _, sent = self._run_worker(wrong_seed=True)
        policy.predict.assert_not_called()
        self.assertEqual([message[0] for message in sent], ["error", "done"])
        self.assertIn("Episoden-Seed", sent[0][2])
        self.assertTrue(environment.closed)

    def test_seed_schedule_is_recorded_when_environment_has_no_seed_metadata(self):
        _, _, _, sent = self._run_worker(remaining=1, total=1, seeds=(123,), omit_seed=True)
        self.assertEqual(self._episodes(sent)[0]["seed"], 123)

    def test_worker_sends_only_a_small_descriptor_and_preserves_every_transition(self):
        _, _, _, sent = self._run_worker(remaining=1, total=1, seeds=(123,))
        message = next(message for message in sent if message[0] == "episode")
        self.assertEqual(set(message[2]), {"episode_file"})
        self.assertLess(len(pickle.dumps(message)), 200)
        episode = self._episodes(sent)[0]
        self.assertEqual(list(episode["actions"]), [0, 0])
        self.assertEqual(list(episode["rewards"]), [0.0, 0.0])
        self.assertEqual(list(episode["terminals"]), [False, True])
        self.assertEqual(len(episode["observations"]), 3)
        self.assertEqual(episode["policy_version"], 9)
        for observation in episode["observations"]:
            np.testing.assert_array_equal(observation["candidates"]["mask"], np.ones(1, dtype=np.int8))

    def test_worker_captures_static_state_metadata_once_per_episode(self):
        context = {"version": 2, "registry_ids": {"objects": ["job-1"]}}
        environment, _, _, sent = self._run_worker(state_adapter_context=context)
        self.assertEqual(self.capture.call_count, 2)
        self.capture.assert_called_with(environment.unwrapped.encoder, environment.unwrapped._request)
        episodes = self._episodes(sent)
        self.assertEqual(len(episodes), 2)
        for episode in episodes:
            self.assertEqual(episode["state_adapter_context"], context)

    def test_incomplete_real_start_snapshot_is_not_silently_ignored(self):
        environment, policy, _, sent = self._run_worker(missing_start_snapshot=True)
        self.assertEqual([message[0] for message in sent], ["error", "done"])
        self.assertIn("Start-Snapshot", sent[0][2])
        self.capture.assert_not_called()
        policy.predict.assert_not_called()
        self.assertEqual(list(self.episode_directory.iterdir()), [])
        self.assertTrue(environment.closed)

    def test_state_capture_failure_stops_worker_before_a_partial_file_is_created(self):
        environment, policy, _, sent = self._run_worker(
            state_adapter_context={"version": 2}, capture_error=True,
        )
        self.assertEqual([message[0] for message in sent], ["error", "done"])
        self.assertIn("invalid state adapter context", sent[0][2])
        policy.predict.assert_not_called()
        self.assertEqual(list(self.episode_directory.iterdir()), [])
        self.assertTrue(environment.closed)

    def test_failed_simulation_removes_its_incomplete_file(self):
        environment, _, _, sent = self._run_worker(step_error=True)
        self.assertEqual([message[0] for message in sent], ["error", "done"])
        self.assertIn("simulation failed", sent[0][2])
        self.assertEqual(list(self.episode_directory.iterdir()), [])
        self.assertTrue(environment.closed)

    def test_cancellation_removes_its_incomplete_file(self):
        environment, policy, _, sent = self._run_worker(cancel_after_first_step=True)
        policy.predict.assert_called_once()
        self.assertEqual([message[0] for message in sent], ["done"])
        self.assertEqual(list(self.episode_directory.iterdir()), [])
        self.assertTrue(environment.closed)

    def test_start_rejects_bad_seed_schedule_before_process_creation(self):
        for seeds in ((1,), (1, -2), (1, True), (1, 2**64), (1, 1.5)):
            with self.subTest(seeds=seeds):
                runner = self.runner_module.DreamerEpisodeRunner((Mock(),), object(), object(), {})
                context = Mock()
                runner._context = context
                with self.assertRaises(ValueError):
                    runner.start({}, total_episodes=2, episode_seeds=seeds)
                context.Process.assert_not_called()
                self.assertFalse(runner._started)

    def test_start_forwards_normalized_schedule_and_prediction_mode(self):
        runner = self.runner_module.DreamerEpisodeRunner((Mock(), Mock()), object(), object(), {})
        context = Mock()
        runner._context = context
        torch_module = ModuleType("torch")
        torch_module.save = Mock()
        temporary = tempfile.TemporaryDirectory(prefix="dreamer-runner-start-test-")
        self.addCleanup(temporary.cleanup)
        with patch.dict("sys.modules", {"torch": torch_module}):
            runner.start({}, total_episodes=2, episode_seeds=(np.int64(11), np.int64(12)), deterministic=True,
                         episode_directory=temporary.name)
        self.assertEqual(context.Process.call_count, 2)
        for call in context.Process.call_args_list:
            self.assertEqual(call.kwargs["args"][-4:], (2, (11, 12), True, str(Path(temporary.name).resolve())))
            self.assertTrue(all(type(seed) is int for seed in call.kwargs["args"][-3]))
        self.assertEqual(len(runner._processes), 2)

    def test_parent_rejects_non_descriptor_and_escaping_paths(self):
        with tempfile.TemporaryDirectory(prefix="dreamer-runner-descriptor-test-") as temporary:
            runner = self.runner_module.DreamerEpisodeRunner((Mock(),), object(), object(), {})
            runner._started = True
            runner._worker_count = 1
            runner._episode_directory = Path(temporary).resolve()
            runner._results = Mock()
            for descriptor in ({"observations": []}, {"episode_file": "../file.episode"},
                               {"episode_file": "C:\\file.episode"}, {"episode_file": 1},
                               {"episode_file": "rollout_" + "0" * 32 + ".episode", "extra": []}):
                runner._results.get.return_value = ("episode", 0, descriptor)
                with self.subTest(descriptor=descriptor), self.assertRaises(ValueError):
                    runner.get_completed()

    def test_parent_opens_the_published_file_lazily(self):
        _, _, _, sent = self._run_worker(remaining=1, total=1, seeds=(123,))
        runner = self.runner_module.DreamerEpisodeRunner((Mock(),), object(), object(), {})
        runner._started = True
        runner._worker_count = 1
        runner._episode_directory = self.episode_directory.resolve()
        runner._results = Mock()
        runner._results.get.return_value = next(message for message in sent if message[0] == "episode")
        episode = runner.get_completed()
        self.assertEqual(episode["seed"], 123)
        self.assertTrue(episode.path.is_file())
        self.assertNotIsInstance(episode["observations"], list)


class EpisodeSeedWrapperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.setup = importlib.import_module(f"{_PACKAGE}.Shared.TrainingSetup")
        import gymnasium as gym
        from gymnasium import spaces

        class FakeEnvironment(gym.Env):
            observation_space = spaces.Discrete(1)
            action_space = spaces.Discrete(1)

            def __init__(self):
                self.reset = Mock(return_value=(0, {}))

            def step(self, action):
                return 0, 0.0, True, False, {}

        cls.environment_class = FakeEnvironment

    def test_default_wrapper_keeps_monte_carlo_seed_sequence(self):
        environment = self.environment_class()
        wrapper = self.setup.EpisodeSeedWrapper(environment, (10, 20, 30), worker_number=1)
        wrapper.reset(seed=999)
        environment.reset.assert_called_with(seed=20, options=None)
        wrapper.step(0)
        wrapper.reset(seed=888)
        environment.reset.assert_called_with(seed=30, options=None)

    def test_dreamer_wrapper_uses_explicit_seed_and_keeps_default_without_one(self):
        environment = self.environment_class()
        wrapper = self.setup.EpisodeSeedWrapper(
            environment, (10, 20, 30), worker_number=1, use_supplied_seed=True,
        )
        wrapper.reset(seed=123)
        environment.reset.assert_called_with(seed=123, options=None)
        wrapper.step(0)
        wrapper.reset()
        environment.reset.assert_called_with(seed=30, options=None)
        with self.assertRaises(ValueError):
            wrapper.reset(seed=True)

    def test_creator_passes_explicit_seed_mode_to_its_wrapper(self):
        environment = self.environment_class()
        spine_module = importlib.import_module(f"{_PACKAGE}.Shared.SpineRLEnv")
        creator = self.setup.EnvironmentCreator("unused", {}, {}, use_supplied_seed=True)
        with (
            patch.object(self.setup, "validate_training_context", return_value=("unused", object(), {})),
            patch.object(spine_module, "SpineRLEnv", return_value=environment),
        ):
            wrapper = creator()
        self.assertTrue(wrapper.use_supplied_seed)
        wrapper.reset(seed=123)
        environment.reset.assert_called_with(seed=123, options=None)


if __name__ == "__main__":
    unittest.main()
