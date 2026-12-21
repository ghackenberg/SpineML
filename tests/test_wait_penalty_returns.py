"""CPU-only checks of intermediate wait costs, genuine Tianshou returns, and guards."""
import importlib
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class WaitPenaltyReturnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if any(importlib.util.find_spec(name) is None for name in ("torch", "numpy", "gymnasium", "tianshou")):
            raise unittest.SkipTest("Optional RL dependencies missing")
        cls.torch = importlib.import_module("torch")
        cls.np = importlib.import_module("numpy")
        cls.gym = importlib.import_module("gymnasium")
        cls.data = importlib.import_module("tianshou.data")
        cls.module = importlib.import_module("SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel")
        cls.training = importlib.import_module("SpineML.Control.RLPolicy.MonteCarlo.MonteCarloTraining")
        cls.torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.object(self.module, "_cuda_device", return_value=self.torch.device("cpu")).start()
        patch.object(self.torch.cuda, "is_available", return_value=False).start()

    def model(self, **options):
        spaces, np = self.gym.spaces, self.np
        observation_space = spaces.Dict({
            "context": spaces.Box(-1, 1, (2,), np.float32),
            "entities": spaces.Dict({"objects": spaces.Box(-1, 1, (1, 3), np.float32),
                                     "objects_mask": spaces.MultiBinary(1)}),
            "candidates": spaces.Dict({"features": spaces.Box(-1, 1, (2, 2), np.float32),
                                       "mask": spaces.MultiBinary(2)}),
        })
        config = {"environment_creators": (Mock(),), "gamma": 1., "seed": 201,
                  "embedding_dim": 3, "hidden_dim": 4, "episodes_per_update": 2, "batch_size": 2}
        config.update(options)
        return self.module.MonteCarloModel(observation_space, spaces.Discrete(2),
            network_schema={"tables": {"objects": {"mask": "objects_mask"}},
                            "context_references": [], "candidate_references": []}, **config)

    def returns(self, rewards):
        buffer = self.data.ReplayBuffer(len(rewards))
        for index, reward in enumerate(rewards):
            buffer.add(self.data.Batch(obs=self.np.array([index], self.np.float32), act=0,
                rew=reward, terminated=index == len(rewards)-1, truncated=False,
                obs_next=self.np.array([index+1], self.np.float32), info={}))
        batch, indices = buffer.sample(0)
        algorithm = self.training.create_algorithm(self.model())
        result = algorithm._preprocess_batch(batch, buffer, indices)
        return result.returns

    def test_wait_penalties_flow_into_return_to_go_not_only_terminal_reward(self):
        self.np.testing.assert_allclose(self.returns([-.0001, 0., -.0001, .06]),
                                        [.0598, .0599, .0599, .06], rtol=0, atol=1e-12)

    def test_progressive_penalties_reach_each_actual_return_to_go(self):
        self.np.testing.assert_allclose(self.returns([-.0001, -.0002, -.0003, .06]),
                                        [.0594, .0595, .0597, .06], rtol=0, atol=1e-12)

    def test_capped_progressive_return_does_not_keep_increasing_multiplier(self):
        # Cap 3: multipliers 1, 2, 3, 3, 3, 3; terminal action is non-wait.
        self.np.testing.assert_allclose(self.returns([-.0001, -.0002, -.0003, -.0003, -.0003, -.0003, .06]),
                                        [.0585, .0586, .0588, .0591, .0594, .0597, .06], rtol=0, atol=1e-12)

    def test_terminal_wait_deduction_and_timeout_are_not_clamped(self):
        self.np.testing.assert_allclose(self.returns([-.0001, 0., .0599]),
                                        [.0598, .0599, .0599], rtol=0, atol=1e-12)
        self.np.testing.assert_allclose(self.returns([-.0001, 0., -1.0001]),
                                        [-1.0002, -1.0001, -1.0001], rtol=0, atol=1e-12)

    def test_disabled_penalty_retains_original_terminal_returns(self):
        self.np.testing.assert_array_equal(self.returns([0., 0., .06]), [.06, .06, .06])

    def test_terminal_only_baseline_rejects_penalty_before_collector_creation(self):
        creator = SimpleNamespace(env_config={"voluntary_wait_penalty": .0001})
        model = self.model(baseline_mode="past-episode-mean", environment_creators=(creator,))
        with patch.object(self.training, "create_collector") as collector:
            with self.assertRaisesRegex(ValueError, "baseline_mode='none'"):
                model.learn(2)
            collector.assert_not_called()

    def test_zero_penalty_does_not_trigger_terminal_baseline_guard(self):
        creator = SimpleNamespace(env_config={"voluntary_wait_penalty": 0.})
        model = self.model(baseline_mode="past-episode-mean", environment_creators=(creator,))
        with patch.object(self.training, "create_collector", side_effect=RuntimeError("reached collector")):
            with self.assertRaisesRegex(RuntimeError, "reached collector"):
                model.learn(2)


if __name__ == "__main__":
    unittest.main()
