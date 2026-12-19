"""Independent policy RNG matrices, without CUDA, checkpoints or factory simulations."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics
from tools import evaluate_rl_policy as evaluator


class PolicySeedPlanningTests(unittest.TestCase):
    def test_seed_validation_rejects_wrong_types_ranges_empty_and_duplicates(self):
        for values in (None, (), [], [True], [False], [1.0], ["1"], [-1], [2**64], [3, 3]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                evaluator.validate_seeds(values, "Policy")
        self.assertEqual(evaluator.validate_seeds([0, 2**64 - 1]), [0, 2**64 - 1])

    def test_cli_requires_stochastic_for_explicit_policy_seed_matrix(self):
        base = ["--run-dir", "unused", "--policy-seeds", "501", "502"]
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            evaluator.parse_arguments(base)
        for flag in ("--stochastic", "--explore"):
            _, args = evaluator.parse_arguments([*base, flag])
            self.assertTrue(args.explore)
            self.assertEqual(args.policy_seeds, [501, 502])

    def test_cli_rejects_invalid_seed_lists_without_loading_runtime(self):
        for flag in ("--seeds", "--policy-seeds"):
            for values in (("-1",), (str(2**64),), ("9", "9"), ("1.5",)):
                with self.subTest(flag=flag, values=values), redirect_stderr(StringIO()), \
                        self.assertRaises(SystemExit):
                    evaluator.parse_arguments(["--run-dir", "unused", "--stochastic", flag, *values])

    def test_matrix_expands_only_nn_and_preserves_simulation_seed(self):
        seeds, policy_seeds = [83, 84, 85, 86, 87], [501, 502, 503]
        cases = evaluator.build_evaluation_cases(seeds, policy_seeds)
        nn = [item for item in cases if item["policy"] == evaluator.RL_POLICY]
        self.assertEqual(len(cases), 25)
        self.assertEqual(len(nn), 15)
        self.assertEqual([(item["seed"], item["policy_seed"]) for item in nn],
                         [(seed, policy_seed) for seed in seeds for policy_seed in policy_seeds])
        for name in evaluator.BASELINES:
            self.assertEqual([item for item in cases if item["policy"] == name],
                             [{"policy": name, "seed": seed, "policy_seed": seed} for seed in seeds])
        self.assertEqual(len(evaluator.build_evaluation_cases(seeds, policy_seeds, comparison_names=[])), 15)

    def test_omitting_policy_seeds_retains_legacy_coupling_and_order(self):
        cases = evaluator.build_evaluation_cases([83, 84])
        self.assertEqual([(item["policy"], item["seed"], item["policy_seed"]) for item in cases],
                         [(name, seed, seed) for name in (evaluator.RL_POLICY, *evaluator.BASELINES)
                          for seed in (83, 84)])


class EvaluationSummaryTests(unittest.TestCase):
    def setUp(self):
        self.cases = evaluator.build_evaluation_cases([83, 84], [501, 502], comparison_names=[])
        self.results = [dict(case, terminated=True, truncated=False, global_cost=float(index + 1),
                             metrics=asdict(GlobalSimulationMetrics(
                                 makespan=10, total_tardiness=2, total_jobs=5,
                                 completed_jobs=5, rework_job_count=1)))
                        for index, case in enumerate(self.cases)]

    def test_mean_covers_every_requested_pair(self):
        summary = evaluator.summarize_results(self.results, self.cases)[0]
        self.assertEqual(summary["expected_runs"], 4)
        self.assertEqual(summary["completed_runs"], 4)
        self.assertEqual(summary["mean_global_cost"], 2.5)
        self.assertEqual(summary["mean_metrics"]["rework_rate"], 0.2)
        self.assertTrue(summary["cost_statistics_valid"])

    def test_missing_truncated_failed_duplicate_and_unfinished_runs_have_no_mean(self):
        truncated = [dict(item) for item in self.results]
        truncated[-1].update(terminated=False, truncated=True)
        contradictory = [dict(item) for item in self.results]
        contradictory[-1]["truncated"] = True
        unfinished = [dict(item) for item in self.results]
        unfinished[-1]["metrics"] = dict(unfinished[-1]["metrics"], unfinished_jobs=1)
        duplicate = [*self.results[:-1], self.results[0]]
        unexpected = [*self.results[:-1], dict(self.results[-1], policy_seed=999)]
        for records, execution_ok in (([], True), (self.results[:-1], True), (truncated, True),
                                      (contradictory, True), (unfinished, True), (duplicate, True),
                                      (unexpected, True), (self.results, False)):
            with self.subTest(records=records, execution_ok=execution_ok):
                summary = evaluator.summarize_results(records, self.cases, execution_ok=execution_ok)[0]
                self.assertIsNone(summary["mean_global_cost"])
                self.assertIsNone(summary["mean_metrics"])
                self.assertFalse(summary["cost_statistics_valid"])
        empty = evaluator.summarize_results([], self.cases)[0]
        self.assertEqual(empty["expected_runs"], 4)
        self.assertEqual(empty["missing_runs"], 4)
        self.assertEqual(empty["completed_runs"], 0)


class _FakeTorch:
    """Only the evaluator's random-stream surface; never imports real Torch/CUDA."""
    def __init__(self):
        self.gpu = random.Random(7)
        self.cuda = SimpleNamespace(
            is_available=lambda: True, synchronize=lambda device: None, current_device=lambda: 0,
            set_rng_state=lambda state, index: self.gpu.setstate(state),
            get_rng_state=lambda index: self.gpu.getstate(),
        )
        self.random = SimpleNamespace(fork_rng=self.fork_rng)
        self.device = lambda name: name
        self.ones = lambda size, device: None
        self.set_num_threads = lambda count: None

    @contextmanager
    def fork_rng(self, devices):
        before = self.gpu.getstate()
        try:
            yield
        finally:
            self.gpu.setstate(before)

    def Generator(self, device):
        generator = random.Random()

        def seed(value):
            generator.seed(value)
            return SimpleNamespace(get_state=generator.getstate)

        return SimpleNamespace(manual_seed=seed)


class EvaluationMatrixRuntimeTests(unittest.TestCase):
    def _run(self, *flags, fail_on_step=None, fail_baseline=False):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name).resolve()
        output = directory / "evaluation.json"
        context = {"model_sha256": "unchanged-model", "environment": {"max_simulation_time": 100}}
        manifest = {"algorithm": "TianshouREINFORCE", "train_seeds": [1],
                    "baseline": {"seeds": [2]}, "validation_seeds": [3],
                    "evaluation_seeds": [83, 84], "artifact_context": context}
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (directory / "model.pt").write_bytes(b"not-loaded")
        torch = _FakeTorch()
        metrics = GlobalSimulationMetrics(makespan=10, total_tardiness=2, total_jobs=5, completed_jobs=5)
        resets, predictions, baseline_calls, reports = [], [], [], []

        class Policy:
            set_training_mode = Mock()

        class Environment:
            observation_space = "observations"
            action_space = "actions"
            encoder = SimpleNamespace(network_schema="schema")
            closed = False

            def __init__(self, *args, **kwargs):
                self.debug = kwargs["include_debug_info"]

            def reset(self, seed):
                resets.append(seed)
                # Simulation RNG use must not alter the independently seeded policy stream.
                random.seed(seed)
                np.random.seed(seed)
                random.random()
                np.random.random()
                return {"seed": seed}, {}

            def step(self, action):
                if fail_on_step == len(resets):
                    raise RuntimeError("synthetic simulation failure")
                return {}, 1.0, True, False, {
                    "global_cost": 2.0, "metrics": asdict(metrics), "decision_count": 1,
                }

            def close(self):
                self.closed = True

        environment = Environment(None, include_debug_info=False)

        def predict(observation, *, state, deterministic):
            predictions.append((observation["seed"], random.random(), float(np.random.random()),
                                torch.gpu.random(), deterministic))
            return 0, None

        network = SimpleNamespace(policy=Policy(), observation_space="observations", action_space="actions",
                                  network_schema="schema", predict=predict)

        def load(*args, **kwargs):
            # Loading must not shift RNG state or the first sampled action.
            random.random()
            np.random.random()
            torch.gpu.random()
            return network

        algorithm = SimpleNamespace(load=Mock(side_effect=load))

        class Runner:
            def __init__(self, *args, **kwargs):
                pass

            def run_policy(self, policy, seed):
                if not environment.closed:
                    raise AssertionError("NN simulation is still active")
                baseline_calls.append((policy, seed))
                if fail_baseline:
                    raise RuntimeError("synthetic baseline failure")
                return metrics

        modules = {
            "torch": torch,
            "SpineML.Control.RLPolicy.Shared.TrainedPolicy": SimpleNamespace(
                training_algorithm_classes=lambda manifest: (algorithm, Policy),
                training_checkpoint_path=lambda directory, manifest, checkpoint_file=None:
                    directory / (checkpoint_file or "model.pt")),
            "SpineML.Control.RLPolicy.Shared.SpineRLEnv": SimpleNamespace(
                SpineRLEnv=Mock(return_value=environment)),
            "SpineML.Control.RLPolicy.Shared.TrainingSetup": SimpleNamespace(
                validate_training_context=lambda context, model: (directory / "factory.py", SimpleNamespace(
                    calculate_weighted_sum_of_metrics_relative_to_baseline=lambda metrics: 3.0),
                    context["environment"])),
            "SpineML.Control.RandomPolicy.RandomPolicy": SimpleNamespace(
                RandomPolicy=lambda seed: ("Random", seed)),
            "SpineML.Control.HeuristicPolicy.HeuristicPolicyFactory": SimpleNamespace(
                HeuristicPolicyFactory=lambda: lambda seed: ("Heuristic (default)", seed)),
            "SpineML.Control.HeuristicPolicy.HeuristicWeights": SimpleNamespace(HeuristicWeights=object),
            "SpineML.SimulationExecution.ModelLoader": SimpleNamespace(
                load_layout_and_scenario=lambda model: (None, None)),
            "SpineML.SimulationExecution.SimulationRunner": SimpleNamespace(SimulationRunner=Runner),
        }
        original_write = Path.write_text

        def capture_write(path, data, *args, **kwargs):
            if path == output:
                reports.append(json.loads(data))
            return original_write(path, data, *args, **kwargs)

        with patch.dict("sys.modules", modules), patch.object(Path, "write_text", new=capture_write), \
                redirect_stdout(StringIO()):
            if fail_on_step or fail_baseline:
                with self.assertRaisesRegex(RuntimeError, "synthetic"):
                    evaluator.main(["--run-dir", str(directory), "--output", str(output), *flags])
            else:
                evaluator.main(["--run-dir", str(directory), "--output", str(output), *flags])
        self.assertTrue(environment.closed)
        algorithm.load.assert_called_once_with(directory / "model.pt", device="cuda", seed=None)
        return SimpleNamespace(report=json.loads(output.read_text(encoding="utf-8")), reports=reports,
                               resets=resets, predictions=predictions, baseline_calls=baseline_calls)

    def test_runtime_independent_policy_streams_and_single_baseline_pass(self):
        run = self._run("--stochastic", "--policy-seeds", "501", "502", "503")
        self.assertEqual(run.resets, [83, 83, 83, 84, 84, 84])
        self.assertEqual(len(run.report["runs"]), 10)
        self.assertEqual(run.baseline_calls, [((name, seed), seed) for name in evaluator.BASELINES
                                              for seed in (83, 84)])
        for index, sample in enumerate(run.predictions):
            policy_seed = (501, 502, 503)[index % 3]
            expected_numpy = np.random.RandomState(np.random.SeedSequence(policy_seed).generate_state(4))
            self.assertEqual(sample[1:4], (random.Random(policy_seed).random(), expected_numpy.random(),
                                          random.Random(policy_seed).random()))
            self.assertFalse(sample[4])
        self.assertEqual([item[1:4] for item in run.predictions[:3]],
                         [item[1:4] for item in run.predictions[3:]])
        self.assertEqual(run.report["test_seeds"], [83, 84])
        self.assertEqual(run.report["policy_seeds"], [501, 502, 503])
        self.assertEqual(run.report["policy_seed_mode"], "independent_matrix")
        self.assertEqual(run.report["run_mode"], "stochastic_policy_seed_matrix")
        self.assertEqual([item["expected_runs"] for item in run.report["summary"]], [6, 2, 2])
        for report in run.reports:
            self.assertEqual(report["policy_seeds"], [501, 502, 503])
            self.assertFalse(report["deterministic"])
        for report in run.reports[:-1]:
            self.assertTrue(all(item["mean_global_cost"] is None for item in report["summary"]))

    def test_omitted_flag_retains_legacy_deterministic_cases(self):
        run = self._run("--skip-comparisons")
        self.assertEqual(run.resets, [83, 84])
        self.assertEqual([(item["seed"], item["policy_seed"]) for item in run.report["runs"]],
                         [(83, 83), (84, 84)])
        self.assertTrue(all(item[4] for item in run.predictions))
        self.assertIsNone(run.report["policy_seeds"])
        self.assertEqual(run.report["run_mode"], "deterministic")
        self.assertEqual(run.baseline_calls, [])

    def test_runtime_failure_preserves_raw_pairs_without_partial_means(self):
        run = self._run("--stochastic", "--policy-seeds", "501", "502", "--skip-comparisons",
                        fail_on_step=3)
        self.assertEqual(run.report["status"], "failed")
        self.assertEqual(run.report["error"]["type"], "RuntimeError")
        self.assertEqual(len(run.report["runs"]), 2)
        self.assertEqual(run.report["summary"][0]["missing_runs"], 2)
        self.assertIsNone(run.report["summary"][0]["mean_global_cost"])

    def test_baseline_failure_also_withholds_mean_for_completed_nn_matrix(self):
        run = self._run("--stochastic", "--policy-seeds", "501", "502", fail_baseline=True)
        self.assertEqual(run.report["status"], "failed")
        self.assertEqual(len(run.report["runs"]), 4)
        self.assertTrue(all(item["mean_global_cost"] is None for item in run.report["summary"]))


if __name__ == "__main__":
    unittest.main()
