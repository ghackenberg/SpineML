"""CPU-Prüfungen für den konfigurierbaren Monte-Carlo-Diskontfaktor."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch


class MonteCarloGammaTests(unittest.TestCase):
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
        return self.model_class(
            observation_space, spaces.Discrete(2), environment_creators=(Mock(),),
            network_schema={"tables": {"objects": {"mask": "objects_mask"}},
                            "context_references": [], "candidate_references": []},
            embedding_dim=3, hidden_dim=4, episodes_per_update=2, batch_size=2, seed=17,
            **kwargs,
        )

    def _checkpoint_model(self, gamma):
        model = self._model(gamma=gamma)
        model.algorithm = self.training_module.create_algorithm(model)
        model.total_episodes = 2
        model._checkpoint_boundary = True
        return model

    def test_default_and_valid_gamma_reach_reinforce(self):
        self.assertEqual(self._model().gamma, 1.0)
        for value in (1, 1.0, 0.999, self.np.float32(0.9)):
            with self.subTest(gamma=value):
                model = self._model(gamma=value)
                algorithm = self.training_module.create_algorithm(model)
                self.assertEqual(model.gamma, float(value))
                self.assertEqual(algorithm.discounted_return_computation.gamma, float(value))

    def test_invalid_gamma_is_rejected(self):
        for value in (True, False, self.np.bool_(True), 0, -0.1, 1.001, 10**1000,
                      float("nan"), float("inf"), -float("inf"), "0.999", None, 1j):
            with self.subTest(gamma=value):
                with self.assertRaisesRegex(ValueError, "gamma"):
                    self._model(gamma=value)

    def test_export_roundtrip_preserves_gamma_and_network(self):
        model = self._model(gamma=0.999)
        with tempfile.TemporaryDirectory(prefix="mc-gamma-export-") as temporary:
            path = Path(temporary) / "model.pt"
            model.save(path)
            payload = self.torch.load(path, weights_only=True)
            loaded = self.model_class.load(path)
        self.assertEqual(payload["gamma"], 0.999)
        self.assertEqual(loaded.gamma, 0.999)
        for name, value in model.policy.state_dict().items():
            self.assertTrue(self.torch.equal(value, loaded.policy.state_dict()[name]), name)

    def test_training_checkpoint_roundtrip_preserves_gamma(self):
        model = self._checkpoint_model(0.999)
        with tempfile.TemporaryDirectory(prefix="mc-gamma-checkpoint-") as temporary:
            path = Path(temporary) / "training.pt"
            model.save_training_checkpoint(path)
            payload = self.torch.load(path, weights_only=True)
            loaded = self.model_class.load_training_checkpoint(path, environment_creators=(Mock(),))
        self.assertEqual(payload["gamma"], 0.999)
        self.assertEqual(loaded.gamma, 0.999)
        self.assertEqual(loaded.algorithm.discounted_return_computation.gamma, 0.999)

    def test_legacy_v6_exports_and_checkpoints_default_to_one(self):
        model = self._checkpoint_model(0.999)
        with tempfile.TemporaryDirectory(prefix="mc-gamma-legacy-") as temporary:
            for training in (False, True):
                with self.subTest(training=training):
                    path = Path(temporary) / ("training.pt" if training else "model.pt")
                    if training:
                        model.save_training_checkpoint(path)
                    else:
                        model.save(path)
                    payload = self.torch.load(path, weights_only=True)
                    del payload["gamma"]
                    self.torch.save(payload, path)
                    loaded = (self.model_class.load_training_checkpoint(path, environment_creators=(Mock(),))
                              if training else self.model_class.load(path))
                    self.assertEqual(loaded.gamma, 1.0)
                    if training:
                        self.assertEqual(loaded.algorithm.discounted_return_computation.gamma, 1.0)

    def test_invalid_persisted_gamma_is_rejected(self):
        model = self._checkpoint_model(1.0)
        with tempfile.TemporaryDirectory(prefix="mc-gamma-invalid-") as temporary:
            for training in (False, True):
                path = Path(temporary) / ("training.pt" if training else "model.pt")
                if training:
                    model.save_training_checkpoint(path)
                else:
                    model.save(path)
                payload = self.torch.load(path, weights_only=True)
                for value in (True, 0.0, 1.1, float("nan")):
                    with self.subTest(training=training, gamma=value):
                        payload["gamma"] = value
                        self.torch.save(payload, path)
                        with self.assertRaisesRegex(ValueError, "gamma"):
                            if training:
                                self.model_class.load_training_checkpoint(path, environment_creators=(Mock(),))
                            else:
                                self.model_class.load(path)

    def test_terminal_reward_is_discounted_by_number_of_transitions(self):
        np = self.np
        for gamma in (1.0, 0.999):
            with self.subTest(gamma=gamma):
                model = self._model(gamma=gamma)
                algorithm = self.training_module.create_algorithm(model)
                buffer = self.data.ReplayBuffer(3)
                for step in range(3):
                    buffer.add(self.data.Batch(
                        obs=np.array([step], np.float32), act=0,
                        rew=0.8 if step == 2 else 0.0,
                        terminated=step == 2, truncated=False,
                        obs_next=np.array([step + 1], np.float32), info={},
                    ))
                batch, indices = buffer.sample(0)
                result = algorithm._preprocess_batch(batch, buffer, indices)
                np.testing.assert_allclose(result.returns, [0.8 * gamma**2, 0.8 * gamma, 0.8])


if __name__ == "__main__":
    unittest.main()
