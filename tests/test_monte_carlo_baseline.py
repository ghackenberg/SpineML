"""CPU-Prüfungen der verzögerten REINFORCE-Episodenmittel-Baseline, ohne Simulation."""

from __future__ import annotations

from copy import deepcopy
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


class MonteCarloBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [name for name in ("torch", "numpy", "gymnasium", "tianshou")
                   if importlib.util.find_spec(name) is None]
        if missing:
            raise unittest.SkipTest("Optional training dependencies missing: " + ", ".join(missing))
        cls.torch = importlib.import_module("torch")
        cls.np = importlib.import_module("numpy")
        cls.gym = importlib.import_module("gymnasium")
        cls.data = importlib.import_module("tianshou.data")
        cls.reinforce_module = importlib.import_module("tianshou.algorithm.modelfree.reinforce")
        cls.optim_module = importlib.import_module("tianshou.algorithm.optim")
        cls.model_module = importlib.import_module("SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel")
        cls.training_module = importlib.import_module("SpineML.Control.RLPolicy.MonteCarlo.MonteCarloTraining")
        cls.model_class = cls.model_module.MonteCarloModel
        cls.torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.object(self.model_module, "_cuda_device", return_value=self.torch.device("cpu")).start()
        patch.object(self.torch.cuda, "is_available", return_value=False).start()

    def _model(self, **kwargs):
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
        options = dict(environment_creators=(Mock(),), embedding_dim=3, hidden_dim=4,
                       episodes_per_update=2, batch_size=2, seed=17)
        options.update(kwargs)
        return self.model_class(
            observation_space, spaces.Discrete(2),
            network_schema={"tables": {"objects": {"mask": "objects_mask"}},
                            "context_references": [], "candidate_references": []},
            **options,
        )

    def _record(self, model, reward, length=2, rewards=None):
        info = {
            "decision_count": length, "worker_pid": 123,
            "training_worker_number": 0,
            "next_episode_index": model.worker_episode_counts[0] + 1,
            "reward_reason": "truncated" if reward == -1 else "completed",
            "global_cost": 2.5,
        }

        class Episode:
            def __len__(self):
                return length

        episode = Episode()
        episode.rew = self.np.asarray([0.0] * (length - 1) + [reward]
                                      if rewards is None else rewards, dtype=self.np.float64)
        episode.info = SimpleNamespace(episode_summary=[json.dumps(info)])
        model._record_episode(episode)

    def _buffer(self, episodes):
        """Build real complete Tianshou episodes; -1 is terminal failure, not a bootstrap."""
        buffer = self.data.ReplayBuffer(sum(len(rewards) for rewards in episodes))
        for rewards in episodes:
            for step, reward in enumerate(rewards):
                last = step == len(rewards) - 1
                truncated = last and rewards[-1] == -1
                buffer.add(self.data.Batch(
                    obs=self.np.array([step], self.np.float32), act=0, rew=reward,
                    terminated=last and not truncated, truncated=truncated,
                    obs_next=self.np.array([step + 1], self.np.float32), info={},
                ))
        return buffer

    def _preprocess(self, algorithm, episodes):
        buffer = self._buffer(episodes)
        batch, indices = buffer.sample(0)
        return algorithm._preprocess_batch(batch, buffer, indices)

    def _boundary_model(self, *, mode="past-episode-mean", rewards=()):
        model = self._model(baseline_mode=mode)
        model.algorithm = self.training_module.create_algorithm(model)
        model.total_episodes = max(4, len(rewards))
        for reward in rewards:
            self._record(model, reward)
        if rewards:
            model._commit_baseline_collection()
            model.collections_completed = 1
        model._checkpoint_boundary = True
        return model

    def test_default_preserves_standard_reinforce_and_enabled_mode_is_explicit(self):
        model = self._model()
        algorithm = self.training_module.create_algorithm(model)
        self.assertEqual(model.baseline_mode, "none")
        self.assertIs(type(algorithm), self.reinforce_module.Reinforce)
        self.assertEqual(model.baseline_state, {"episode_count": 0, "return_sum": 0.0, "value": 0.0})
        self.assertEqual(model.return_baseline_value, 0.0)
        self.assertFalse(algorithm.discounted_return_computation.return_standardization)
        enabled = self._model(baseline_mode="past-episode-mean", gamma=1)
        self.assertIsInstance(self.training_module.create_algorithm(enabled),
                              self.training_module.PastEpisodeBaselineReinforce)
        self.assertEqual(self._model(baseline_mode="none", gamma=0.999).gamma, 0.999)

    def test_invalid_mode_and_discounted_baseline_are_rejected(self):
        for mode in (None, True, False, 0, "", "mean", "critic"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "baseline_mode"):
                self._model(baseline_mode=mode)
        for gamma in (0.999, 0.5):
            with self.subTest(gamma=gamma), self.assertRaisesRegex(ValueError, "gamma=1"):
                self._model(baseline_mode="past-episode-mean", gamma=gamma)

    def test_pending_returns_include_failure_and_only_commit_after_collection(self):
        model = self._model(baseline_mode="past-episode-mean")
        self._record(model, 0.75)
        self._record(model, -1.0, length=3)
        self.assertEqual(model._pending_episode_returns, [0.75, -1.0])
        self.assertEqual(model.baseline_state, {"episode_count": 0, "return_sum": 0.0, "value": 0.0})
        self.assertEqual(model.return_baseline_value, 0.0)
        self.assertEqual(model.episodes_collected, 2)
        self.assertEqual(model.completed_episodes, 1)
        model._commit_baseline_collection()
        self.assertEqual(model.baseline_state, {"episode_count": 2, "return_sum": -0.25, "value": -0.125})
        self.assertEqual(model._pending_episode_returns, [])
        self._record(model, 0.5)
        self.assertEqual(model.return_baseline_value, -0.125)
        model._commit_baseline_collection()
        self.assertEqual(model.baseline_episode_count, 3)
        self.assertAlmostEqual(model.return_baseline_value, 0.25 / 3)

    def test_total_return_uses_only_previous_collections_and_centers_reward_to_go(self):
        model = self._boundary_model(mode="past-total-return")
        self._record(model, .5, rewards=[-.25, .5])
        self.assertEqual(model.return_baseline_value, 0)
        model._commit_baseline_collection()
        self.assertEqual(model.return_baseline_value, .25)
        self._record(model, .75, rewards=[-.125, .75])
        batch = self._preprocess(model.algorithm, [[-.125, .75]])
        self.np.testing.assert_allclose(batch.raw_returns, [.625, .75])
        self.np.testing.assert_allclose(batch.returns, [.375, .5])
        model._commit_baseline_collection()
        self.assertEqual(model.return_baseline_value, .4375)

    def test_wait_mask_batched_training_and_forced_wait(self):
        model = self._model(mask_wait_columns=(1,), baseline_mode="past-total-return")
        np = self.np
        obs = dict(context=np.zeros((2, 2), np.float32),
                   entities=dict(objects=np.zeros((2, 1, 3), np.float32),
                                 objects_mask=np.ones((2, 1), bool)),
                   candidates=dict(features=np.array([[[0, 1], [1, 0]], [[0, 1], [0, 0]]], np.float32),
                                   mask=np.array([[1, 1], [1, 0]], bool)))
        logits = model.policy.logits(obs)
        probs = logits.softmax(1)
        self.torch.testing.assert_close(probs, self.torch.tensor([[0., 1.], [1., 0.]]))
        (-logits.log_softmax(1)[0, 1]).backward()
        self.assertTrue(all(self.torch.isfinite(p.grad).all() for p in model.policy.parameters()
                            if p.grad is not None))

    def test_disabled_mode_neither_queues_nor_updates_baseline(self):
        model = self._model()
        self._record(model, 0.75)
        self._record(model, -1.0)
        model._commit_baseline_collection()
        self.assertEqual(model._pending_episode_returns, [])
        self.assertEqual(model.baseline_state, {"episode_count": 0, "return_sum": 0.0, "value": 0.0})

    def test_nonterminal_or_invalid_rewards_cannot_enter_baseline(self):
        for rewards in ([0.1, 0.5], [0.0, float("nan")], [0.0, float("inf")],
                        [0.0, 1.1], [0.0, -1.1], [0.5]):
            with self.subTest(rewards=rewards):
                model = self._model(baseline_mode="past-episode-mean")
                with self.assertRaisesRegex(ValueError, "Endbelohnung"):
                    self._record(model, 0.5, rewards=rewards)
                self.assertEqual(model._pending_episode_returns, [])
                self.assertEqual(model.episodes_collected, 0)

    def test_actual_return_preprocessing_centers_once_without_reward_or_rms_changes(self):
        model = self._boundary_model(rewards=(0.5,))
        algorithm = model.algorithm
        rms = algorithm.discounted_return_computation.ret_rms
        previous_rms = deepcopy(vars(rms))
        buffer = self._buffer(([0.0, 0.75], [0.5], [0.0, -1.0]))
        batch, indices = buffer.sample(0)
        original_rewards = batch.rew.copy()
        result = algorithm._preprocess_batch(batch, buffer, indices)
        raw = self.np.array([0.75, 0.75, 0.5, -1.0, -1.0])
        self.np.testing.assert_array_equal(result.raw_returns, raw)
        self.np.testing.assert_array_equal(result.advantages, raw - 0.5)
        self.np.testing.assert_array_equal(result.returns, raw - 0.5)
        self.np.testing.assert_array_equal(result.rew, original_rewards)
        self.np.testing.assert_array_equal(buffer[indices].rew, original_rewards)
        self.assertEqual(set(vars(rms)), set(previous_rms))
        for name, value in previous_rms.items():
            self.np.testing.assert_equal(vars(rms)[name], value)
        self.assertFalse(algorithm.discounted_return_computation.return_standardization)
        self.assertEqual(model.last_learning_signal, {
            "baseline_used": 0.5, "transitions": 5,
            "raw_return_mean": float(raw.mean()), "raw_return_min": -1.0,
            "raw_return_max": 0.75, "raw_return_std": float(raw.std()),
            "advantage_mean": float((raw - 0.5).mean()),
            "advantage_min": -1.5, "advantage_max": 0.25,
            "advantage_std": float((raw - 0.5).std()),
            "positive": 2, "negative": 2, "zero": 1,
        })
        repeated = algorithm._preprocess_batch(result, buffer, indices)
        self.np.testing.assert_array_equal(repeated.raw_returns, raw)
        self.np.testing.assert_array_equal(repeated.returns, raw - 0.5)

    def test_active_collection_snapshot_is_used_by_preprocessing_and_cleared_on_commit(self):
        model = self._boundary_model(rewards=(0.5,))
        # A distinct sentinel catches an accidental read of the live history getter.
        model._active_collection_baseline = 0.25
        self._record(model, -1.0)
        self.assertEqual(model.baseline_state["value"], 0.5)
        self.assertEqual(model.return_baseline_value, 0.25)
        result = self._preprocess(model.algorithm, ([0.0, 0.75],))
        self.np.testing.assert_array_equal(result.returns, [0.5, 0.5])
        model._commit_baseline_collection()
        self.assertIsNone(model._active_collection_baseline)
        self.assertEqual(model.return_baseline_value, -0.25)

    def test_export_and_training_checkpoint_roundtrip_preserve_mode_and_full_state(self):
        model = self._boundary_model(rewards=(0.75, -1.0))
        self._preprocess(model.algorithm, ([0.0, 0.5],))
        with tempfile.TemporaryDirectory(prefix="mc-baseline-roundtrip-") as temporary:
            path = Path(temporary) / "training.pt"
            model.save_training_checkpoint(path)
            payload = self.torch.load(path, weights_only=True)
            loaded = self.model_class.load_training_checkpoint(path, environment_creators=(Mock(),))
            export = Path(temporary) / "model.pt"
            model.save(export)
            inference = self.model_class.load(export)
        self.assertEqual(payload["baseline_mode"], "past-episode-mean")
        self.assertEqual(payload["baseline_state"], model.baseline_state)
        self.assertEqual(loaded.baseline_mode, model.baseline_mode)
        self.assertEqual(loaded.baseline_state, model.baseline_state)
        self.assertEqual(loaded.last_learning_signal, model.last_learning_signal)
        self.assertEqual(loaded.return_baseline_value, -0.125)
        self.assertEqual(loaded._pending_episode_returns, [])
        self.assertIsNone(loaded._active_collection_baseline)
        self.assertEqual(inference.baseline_mode, "past-episode-mean")
        for name, value in model.policy.state_dict().items():
            self.assertTrue(self.torch.equal(value, loaded.policy.state_dict()[name]), name)
            self.assertTrue(self.torch.equal(value, inference.policy.state_dict()[name]), name)

    def test_legacy_exports_and_training_checkpoints_default_to_none(self):
        model = self._boundary_model(mode="none", rewards=(0.75, -1.0))
        with tempfile.TemporaryDirectory(prefix="mc-baseline-legacy-") as temporary:
            for training in (False, True):
                with self.subTest(training=training):
                    path = Path(temporary) / ("training.pt" if training else "model.pt")
                    (model.save_training_checkpoint if training else model.save)(path)
                    payload = self.torch.load(path, weights_only=True)
                    for field in ("baseline_mode", "baseline_state", "last_learning_signal"):
                        payload.pop(field, None)
                    self.torch.save(payload, path)
                    loaded = (self.model_class.load_training_checkpoint(path, environment_creators=(Mock(),))
                              if training else self.model_class.load(path))
                    self.assertEqual(loaded.baseline_mode, "none")
                    self.assertEqual(loaded.baseline_state,
                                     {"episode_count": 0, "return_sum": 0.0, "value": 0.0})
                    if training:
                        self.assertEqual(loaded.episodes_collected, 2)
                        self.assertIs(type(loaded.algorithm), self.reinforce_module.Reinforce)

    def test_malformed_training_baseline_state_is_rejected(self):
        model = self._boundary_model(rewards=(0.75, -1.0))
        invalid_states = (
            None, [], {},
            {"episode_count": True, "return_sum": 0.0},
            {"episode_count": -1, "return_sum": 0.0},
            {"episode_count": 2.0, "return_sum": -0.25},
            {"episode_count": 1, "return_sum": -0.25},
            {"episode_count": 2, "return_sum": True},
            {"episode_count": 2, "return_sum": float("nan")},
            {"episode_count": 2, "return_sum": float("inf")},
            {"episode_count": 2, "return_sum": 3.0},
            {"episode_count": 0, "return_sum": 0.1},
            {"episode_count": 2, "return_sum": -0.25, "value": 0.5},
            {"episode_count": 2, "return_sum": -0.25, "value": True},
            {"episode_count": 2, "return_sum": -0.25, "value": float("nan")},
        )
        with tempfile.TemporaryDirectory(prefix="mc-baseline-invalid-") as temporary:
            path = Path(temporary) / "training.pt"
            model.save_training_checkpoint(path)
            clean = self.torch.load(path, weights_only=True)
            for state in invalid_states:
                with self.subTest(state=state):
                    payload = deepcopy(clean)
                    payload["baseline_state"] = state
                    self.torch.save(payload, path)
                    with self.assertRaisesRegex(ValueError, "Baseline"):
                        self.model_class.load_training_checkpoint(path, environment_creators=(Mock(),))
            for field, value in (("baseline_mode", "critic"), ("baseline_mode", "none"),
                                 ("gamma", 0.999), ("last_learning_signal", []),
                                 ("last_learning_signal", {"baseline_used": float("inf")}),
                                 ("last_learning_signal", {"positive": True})):
                with self.subTest(field=field, value=value):
                    payload = deepcopy(clean)
                    payload[field] = value
                    self.torch.save(payload, path)
                    with self.assertRaises(ValueError):
                        self.model_class.load_training_checkpoint(path, environment_creators=(Mock(),))

    def test_checkpoint_rejects_pending_returns_or_active_collection(self):
        with tempfile.TemporaryDirectory(prefix="mc-baseline-unsafe-") as temporary:
            for pending in (False, True):
                with self.subTest(pending=pending):
                    model = self._boundary_model()
                    if pending:
                        self._record(model, 0.75)
                    else:
                        model._active_collection_baseline = 0.0
                    path = Path(temporary) / "training.pt"
                    with self.assertRaises(RuntimeError):
                        model.save_training_checkpoint(path)
                    self.assertFalse(path.exists())

    def test_failed_epoch_does_not_commit_current_episode_returns(self):
        for failed_statistics in (False, True):
            with self.subTest(failed_statistics=failed_statistics):
                model = self._model(baseline_mode="past-episode-mean")
                collector = SimpleNamespace(close=Mock())

                def execute_epoch():
                    self.assertEqual(model._active_collection_baseline, 0.0)
                    self._record(model, 0.75)
                    self._record(model, -1.0)
                    if not failed_statistics:
                        raise RuntimeError("failed minibatch")
                    return SimpleNamespace(training_stat=SimpleNamespace(loss=SimpleNamespace(mean=float("nan"))))

                trainer = SimpleNamespace(params=SimpleNamespace(), execute_epoch=execute_epoch)
                callback = Mock()
                with (patch.object(self.training_module, "create_collector", return_value=collector),
                      patch.object(self.training_module, "create_trainer", return_value=trainer),
                      patch.object(model, "_commit_baseline_collection", wraps=model._commit_baseline_collection) as commit):
                    with self.assertRaises(RuntimeError):
                        model.learn(4, checkpoint_callback=callback)
                commit.assert_not_called()
                callback.assert_called_once_with(model)
                collector.close.assert_called_once_with()
                self.assertEqual(model.baseline_state,
                                 {"episode_count": 0, "return_sum": 0.0, "value": 0.0})
                self.assertEqual(model._pending_episode_returns, [0.75, -1.0])
                self.assertFalse(model._checkpoint_boundary)

    def _fake_training(self, model, baselines):
        owner = self
        collector = SimpleNamespace(close=Mock())
        rewards = (0.75, -1.0, 0.25, 0.5, 0.9)

        class Trainer:
            def __init__(self):
                self.params = SimpleNamespace(collection_step_num_episodes=None)
                random.random()
                owner.np.random.random()
                owner.torch.rand(())

            def execute_epoch(self):
                baseline = model.return_baseline_value
                owner.assertEqual(model._active_collection_baseline, baseline)
                baselines.append(baseline)
                episodes = []
                for _ in range(self.params.collection_step_num_episodes):
                    reward = rewards[model.episodes_collected]
                    owner._record(model, reward)
                    episodes.append([0.0, reward])
                    owner.assertEqual(model.return_baseline_value, baseline)
                processed = owner._preprocess(model.algorithm, episodes)
                factor = (random.random() + float(owner.np.random.random())
                          + float(owner.torch.rand(())) + float(processed.returns.sum()))
                loss = sum((parameter * factor).square().sum() for parameter in model.policy.parameters())
                model.algorithm.optim.step(loss)
                return SimpleNamespace(training_stat=SimpleNamespace(loss=SimpleNamespace(mean=float(loss.detach()))))

        return collector, Trainer

    def _run_fake(self, model, baselines, **learn_options):
        collector, trainer = self._fake_training(model, baselines)
        with (patch.object(self.training_module, "create_collector", return_value=collector),
              patch.object(self.training_module, "create_trainer", side_effect=lambda *args: trainer())):
            model.learn(5, **learn_options)
        collector.close.assert_called_once_with()

    def test_restart_matches_uninterrupted_baselines_weights_optimizer_and_rng(self):
        random.seed(123)
        uninterrupted = self._model(baseline_mode="past-episode-mean")
        full_baselines = []
        self._run_fake(uninterrupted, full_baselines)
        expected_random = (random.random(), float(self.np.random.random()), float(self.torch.rand(())))
        random.seed(123)
        interrupted = self._model(baseline_mode="past-episode-mean")
        resumed_baselines = []
        with tempfile.TemporaryDirectory(prefix="mc-baseline-restart-") as temporary:
            path = Path(temporary) / "training.pt"

            def stop_after_first_collection(current):
                current.save_training_checkpoint(path)
                if current.collections_completed == 1:
                    raise _StoppedAtCheckpoint

            with self.assertRaises(_StoppedAtCheckpoint):
                self._run_fake(interrupted, resumed_baselines, checkpoint_callback=stop_after_first_collection)
            restarted = self.model_class.load_training_checkpoint(path, environment_creators=(Mock(),))
            self._run_fake(restarted, resumed_baselines, resume=True)
        actual_random = (random.random(), float(self.np.random.random()), float(self.torch.rand(())))
        self.assertEqual(full_baselines, [0.0, -0.125, 0.125])
        self.assertEqual(resumed_baselines, full_baselines)
        self.assertEqual(actual_random, expected_random)
        self.assertEqual(restarted.baseline_state, uninterrupted.baseline_state)
        self.assertEqual(restarted.last_learning_signal, uninterrupted.last_learning_signal)
        self.assertEqual(restarted._pending_episode_returns, [])
        self.assertIsNone(restarted._active_collection_baseline)
        self.assertEqual(restarted.collections_completed, 3)
        self.assertEqual(restarted.baseline_episode_count, 5)
        for name, value in uninterrupted.policy.state_dict().items():
            self.assertTrue(self.torch.equal(value, restarted.policy.state_dict()[name]), name)
        expected_optimizer = uninterrupted.algorithm.optim.state_dict()
        actual_optimizer = restarted.algorithm.optim.state_dict()
        self.assertEqual(expected_optimizer["param_groups"], actual_optimizer["param_groups"])
        for index, state in expected_optimizer["state"].items():
            for name, value in state.items():
                self.assertTrue(self.torch.equal(value, actual_optimizer["state"][index][name]), name)

    def _toy_algorithm(self, baseline):
        torch = self.torch

        class TwoActionActor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.zeros(2))

            def forward(self, obs, state=None, info=None):
                return self.logits.unsqueeze(0).expand(len(obs), -1), state

        actor = TwoActionActor()
        policy = self.reinforce_module.DiscreteActorPolicy(
            actor=actor, action_space=self.gym.spaces.Discrete(2),
            observation_space=self.gym.spaces.Box(-1, 1, (1,), self.np.float32),
        )
        options = dict(policy=policy, gamma=1.0, return_standardization=False,
                       optim=self.optim_module.AdamOptimizerFactory(lr=0.01))
        if baseline is None:
            algorithm = self.reinforce_module.Reinforce(**options)
        else:
            algorithm = self.training_module.PastEpisodeBaselineReinforce(
                baseline_value=lambda: baseline, report_signal=lambda signal: None, **options,
            )
        return actor, algorithm

    def test_actual_reinforce_step_increases_or_decreases_selected_action_by_advantage(self):
        for reward, direction in ((0.75, 1), (0.25, -1), (0.5, 0)):
            with self.subTest(reward=reward):
                actor, algorithm = self._toy_algorithm(0.5)
                processed = self._preprocess(algorithm, ([reward],))
                before = float(actor.logits.softmax(-1)[0].detach())
                algorithm._update_with_batch(processed, batch_size=None, repeat=1)
                after = float(actor.logits.softmax(-1)[0].detach())
                self.assertEqual((after > before) - (after < before), direction)

    def test_zero_initial_baseline_matches_standard_reinforce_loss_and_weights(self):
        standard_actor, standard = self._toy_algorithm(None)
        baseline_actor, baseline = self._toy_algorithm(0.0)
        episodes = ([0.0, 0.75], [0.0, -1.0])
        plain_batch = self._preprocess(standard, episodes)
        centered_batch = self._preprocess(baseline, episodes)
        self.np.testing.assert_array_equal(plain_batch.returns, centered_batch.returns)
        self.np.random.seed(29)
        self.torch.manual_seed(29)
        plain_stats = standard._update_with_batch(plain_batch, batch_size=2, repeat=1)
        self.np.random.seed(29)
        self.torch.manual_seed(29)
        baseline_stats = baseline._update_with_batch(centered_batch, batch_size=2, repeat=1)
        self.assertEqual(plain_stats.loss.mean, baseline_stats.loss.mean)
        self.assertTrue(self.torch.equal(standard_actor.logits, baseline_actor.logits))


if __name__ == "__main__":
    unittest.main()
