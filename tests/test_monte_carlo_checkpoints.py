"""CPU-Prüfungen für konsistente Monte-Carlo-Trainingssicherungen, ohne Salabim."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class _StoppedAtCheckpoint(Exception):
    pass


class MonteCarloCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [name for name in ("torch", "numpy", "gymnasium", "tianshou")
                   if importlib.util.find_spec(name) is None]
        if missing:
            raise unittest.SkipTest("Optional training dependencies missing: " + ", ".join(missing))
        cls.torch = importlib.import_module("torch")
        cls.np = importlib.import_module("numpy")
        cls.gym = importlib.import_module("gymnasium")
        cls.model_module = importlib.import_module("SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel")
        cls.training_module = importlib.import_module("SpineML.Control.RLPolicy.MonteCarlo.MonteCarloTraining")
        cls.model_class = cls.model_module.MonteCarloModel
        cls.torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.object(self.model_module, "_cuda_device", return_value=self.torch.device("cpu")).start()
        patch.object(self.torch.cuda, "is_available", return_value=False).start()

    def _model(self, worker_count=1):
        spaces, np = self.gym.spaces, self.np
        observation_space = spaces.Dict({
            "context": spaces.Box(-1, 1, (2,), np.float32),
            "entities": spaces.Dict({
                "objects": spaces.Box(-1, 1, (1, 3), np.float32),
                "objects_mask": spaces.MultiBinary(1),
            }),
            "candidates": spaces.Dict({
                "features": spaces.Box(-1, 1, (2, 2), np.float32),
                "mask": spaces.MultiBinary(2),
            }),
        })
        return self.model_class(
            observation_space, spaces.Discrete(2), environment_creators=(Mock(),) * worker_count,
            network_schema={"tables": {"objects": {"mask": "objects_mask"}},
                            "context_references": [], "candidate_references": []},
            embedding_dim=3, hidden_dim=4, episodes_per_update=2, batch_size=2, seed=17,
        )

    def _initialize_boundary(self, model):
        model.algorithm = self.training_module.create_algorithm(model)
        model.total_episodes = 4
        model._checkpoint_boundary = True

    def _optimizer_step(self, model, factor=1.0):
        loss = sum((parameter * factor).square().sum() for parameter in model.policy.parameters())
        model.algorithm.optim.step(loss)
        return float(loss.detach())

    def _record(self, model, worker=0, length=3):
        info = {
            "decision_count": length, "worker_pid": 123,
            "training_worker_number": worker,
            "next_episode_index": model.worker_episode_counts[worker] + 1,
            "reward_reason": "completed", "global_cost": 2.5,
        }

        class Episode:
            def __len__(self):
                return length

        episode = Episode()
        episode.info = SimpleNamespace(episode_summary=[json.dumps(info)])
        model._record_episode(episode)

    def test_roundtrip_restores_network_adam_statistics_rng_and_run_id(self):
        model = self._model()
        self._initialize_boundary(model)
        model.training_run_id = "test-run"
        model.training_signature = "a" * 64
        loss = self._optimizer_step(model)
        self._record(model)
        model.collections_completed = 1
        model.gradient_updates = 1
        model.last_loss = loss
        with tempfile.TemporaryDirectory(prefix="mc-checkpoint-") as temporary:
            path = Path(temporary) / "training.pt"
            model.save_training_checkpoint(path)
            expected_random = (random.random(), float(self.np.random.random()), float(self.torch.rand(())))
            loaded = self.model_class.load_training_checkpoint(path, environment_creators=(Mock(),))
            actual_random = (random.random(), float(self.np.random.random()), float(self.torch.rand(())))
            payload = self.torch.load(path, weights_only=True)
        self.assertEqual(expected_random, actual_random)
        self.assertEqual(loaded.training_run_id, "test-run")
        self.assertEqual(loaded.training_signature, "a" * 64)
        self.assertEqual(loaded.collections_completed, 1)
        self.assertEqual(loaded.total_episodes, 4)
        self.assertEqual(loaded.episodes_collected, 1)
        self.assertEqual(loaded.completed_episodes, 1)
        self.assertEqual(loaded.completed_global_cost_sum, 2.5)
        self.assertEqual(loaded.num_timesteps, 3)
        self.assertEqual(loaded.gradient_updates, 1)
        self.assertEqual(loaded.worker_episode_counts, [1])
        self.assertEqual(loaded.worker_pids, {123})
        self.assertEqual(loaded.last_loss, loss)
        for name, value in model.policy.state_dict().items():
            self.assertTrue(self.torch.equal(value, loaded.policy.state_dict()[name]), name)
        state = loaded.algorithm.optim.state_dict()["state"]
        self.assertTrue(state)
        self.assertEqual({int(value["step"].item()) for value in state.values()}, {1})
        self.assertNotIn("buffer", payload)
        self.assertNotIn("environment_creators", payload)

    def test_half_learned_collection_cannot_overwrite_a_checkpoint(self):
        model = self._model()
        self._initialize_boundary(model)
        model._checkpoint_boundary = False
        with tempfile.TemporaryDirectory(prefix="mc-unsafe-checkpoint-") as temporary:
            path = Path(temporary) / "training.pt"
            with self.assertRaisesRegex(RuntimeError, "vollständig"):
                model.save_training_checkpoint(path)
            self.assertFalse(path.exists())

    def test_inference_file_is_not_accepted_as_resumable_training(self):
        model = self._model()
        with tempfile.TemporaryDirectory(prefix="mc-inference-checkpoint-") as temporary:
            path = Path(temporary) / "model.pt"
            model.save(path)
            with self.assertRaisesRegex(ValueError, "vollständiger"):
                self.model_class.load_training_checkpoint(path)

    def test_changed_worker_count_is_rejected(self):
        model = self._model(worker_count=2)
        self._initialize_boundary(model)
        with tempfile.TemporaryDirectory(prefix="mc-workers-checkpoint-") as temporary:
            path = Path(temporary) / "training.pt"
            model.save_training_checkpoint(path)
            with self.assertRaisesRegex(ValueError, "Worker-Anzahl"):
                self.model_class.load_training_checkpoint(path, environment_creators=(Mock(),))

    def test_fresh_model_cannot_claim_to_resume(self):
        with self.assertRaisesRegex(ValueError, "Trainingscheckpoint"):
            self._model().learn(4, resume=True)

    def test_resumed_budget_cannot_be_smaller_than_original(self):
        model = self._model()
        model._loaded_training_checkpoint = True
        model.total_episodes = 4
        with self.assertRaisesRegex(ValueError, "verkleinert"):
            model.learn(3, resume=True)

    def _fake_training(self, model):
        collector = SimpleNamespace(close=Mock())
        owner = self

        class Trainer:
            def __init__(self):
                self.params = SimpleNamespace(collection_step_num_episodes=None)
                # Auch ein Wiederaufbau, der Zufall verbraucht, darf den gesicherten Stand nicht verschieben.
                random.random()
                owner.np.random.random()
                owner.torch.rand(())

            def execute_epoch(self):
                for _ in range(self.params.collection_step_num_episodes):
                    owner._record(model)
                factor = random.random() + float(owner.np.random.random()) + float(owner.torch.rand(()))
                loss = owner._optimizer_step(model, factor)
                return SimpleNamespace(training_stat=SimpleNamespace(loss=SimpleNamespace(mean=loss)))

        return collector, Trainer

    def test_restart_matches_uninterrupted_weights_adam_and_next_random_values(self):
        random.seed(123)
        uninterrupted = self._model()
        collector, trainer = self._fake_training(uninterrupted)
        with (patch.object(self.training_module, "create_collector", return_value=collector),
              patch.object(self.training_module, "create_trainer", side_effect=lambda *args: trainer())):
            uninterrupted.learn(4)
        expected_random = (random.random(), float(self.np.random.random()), float(self.torch.rand(())))

        random.seed(123)
        interrupted = self._model()
        collector, trainer = self._fake_training(interrupted)
        checkpoints = []
        with tempfile.TemporaryDirectory(prefix="mc-restart-") as temporary:
            path = Path(temporary) / "training.pt"

            def stop_after_first_collection(model):
                model.save_training_checkpoint(path)
                checkpoints.append((model.episodes_collected, model.collections_completed))
                if model.episodes_collected == 2:
                    raise _StoppedAtCheckpoint

            with (patch.object(self.training_module, "create_collector", return_value=collector),
                  patch.object(self.training_module, "create_trainer", side_effect=lambda *args: trainer())):
                with self.assertRaises(_StoppedAtCheckpoint):
                    interrupted.learn(4, checkpoint_callback=stop_after_first_collection)
            collector.close.assert_called_once_with()
            restarted = self.model_class.load_training_checkpoint(path, environment_creators=(Mock(),))
            collector, trainer = self._fake_training(restarted)
            with (patch.object(self.training_module, "create_collector", return_value=collector),
                  patch.object(self.training_module, "create_trainer", side_effect=lambda *args: trainer())):
                restarted.learn(4, resume=True)
        actual_random = (random.random(), float(self.np.random.random()), float(self.torch.rand(())))
        self.assertEqual(checkpoints, [(0, 0), (2, 1)])
        self.assertEqual(expected_random, actual_random)
        self.assertEqual(restarted.episodes_collected, 4)
        self.assertEqual(restarted.collections_completed, 2)
        self.assertEqual(restarted.gradient_updates, uninterrupted.gradient_updates)
        self.assertEqual(restarted.worker_episode_counts, [4])
        for name, value in uninterrupted.policy.state_dict().items():
            self.assertTrue(self.torch.equal(value, restarted.policy.state_dict()[name]), name)
        expected_optimizer = uninterrupted.algorithm.optim.state_dict()
        actual_optimizer = restarted.algorithm.optim.state_dict()
        self.assertEqual(expected_optimizer["param_groups"], actual_optimizer["param_groups"])
        for index, state in expected_optimizer["state"].items():
            for name, value in state.items():
                self.assertTrue(self.torch.equal(value, actual_optimizer["state"][index][name]), name)

    def test_failed_epoch_only_called_initial_checkpoint_and_blocks_unsafe_save(self):
        model = self._model()
        collector = SimpleNamespace(close=Mock())
        trainer = SimpleNamespace(params=SimpleNamespace(), execute_epoch=Mock(side_effect=RuntimeError("failure")))
        callback = Mock()
        with (patch.object(self.training_module, "create_collector", return_value=collector),
              patch.object(self.training_module, "create_trainer", return_value=trainer)):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                model.learn(4, checkpoint_callback=callback)
        callback.assert_called_once_with(model)
        collector.close.assert_called_once_with()
        self.assertFalse(model._checkpoint_boundary)

    def test_worker_starts_at_saved_seed_offset_and_reports_completed_episode_index(self):
        from SpineML.Control.RLPolicy.Shared.TrainingSetup import EpisodeSeedWrapper
        gym, np = self.gym, self.np

        class Environment(gym.Env):
            observation_space = gym.spaces.Box(-1, 1, (1,), np.float32)
            action_space = gym.spaces.Discrete(1)

            def reset(self, *, seed=None, options=None):
                self.last_seed = seed
                return np.zeros(1, np.float32), {}

            def step(self, action):
                return np.zeros(1, np.float32), 1.0, True, False, {"decision_count": 1}

        environment = Environment()
        wrapped = EpisodeSeedWrapper(environment, (10, 20, 30), worker_number=1)
        reported = self.training_module._EpisodeInfo(wrapped, worker_number=1, episode_offset=2)
        reported.reset()
        self.assertEqual(environment.last_seed, 10)
        _, _, _, _, info = reported.step(0)
        summary = json.loads(info["episode_summary"])
        self.assertEqual(summary["training_worker_number"], 1)
        self.assertEqual(summary["next_episode_index"], 3)
        reported.reset()
        self.assertEqual(environment.last_seed, 20)


if __name__ == "__main__":
    unittest.main()
