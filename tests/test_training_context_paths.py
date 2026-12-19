"""Portable published manifests still require the identical factory file."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from SpineML.Control.RLPolicy.Shared.RLObservationEncoder import CAPACITY_NAMES
from SpineML.Control.RLPolicy.Shared.TrainingSetup import build_training_context, validate_training_context
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationEvaluation, GlobalSimulationWeights


class TrainingContextPathTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.factory = Path(self.temporary.name) / "factory.py"
        self.factory.write_text("# Configuration fixture; never executed\n", encoding="utf-8")
        evaluation = GlobalSimulationEvaluation(
            GlobalSimulationWeights(5.0, 4.0, 1.0, 1.0, 3.0, 4.0, 3.0),
            baseline_reference_values={name: 1.0 for name in (
                "makespan", "total_tardiness", "total_transport_time", "tool_change_time",
            )},
        )
        config = {name: 0 for name in CAPACITY_NAMES}
        config["max_actions"] = 1
        self.context = build_training_context(self.factory, evaluation, config)

    def test_explicit_local_factory_supports_relative_published_path(self):
        self.context["model_file"] = "./sources/examples/normal/example-5.py"
        before = deepcopy(self.context)
        selected, evaluation, config = validate_training_context(self.context, self.factory)
        self.assertEqual(selected, self.factory.resolve())
        self.assertEqual(evaluation.weights.makespan, 5)
        self.assertEqual(config["max_actions"], 1)
        self.assertEqual(self.context, before)

    def test_relative_saved_path_without_explicit_factory_is_rejected(self):
        self.context["model_file"] = "./factory.py"
        with self.assertRaisesRegex(ValueError, "--model"):
            validate_training_context(self.context)

    def test_override_does_not_bypass_factory_hash_check(self):
        self.context["model_file"] = "./factory.py"
        self.factory.write_text("# Changed factory\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            validate_training_context(self.context, self.factory)

    def test_old_absolute_path_can_be_relocated_explicitly(self):
        self.context["model_file"] = str(Path(self.temporary.name) / "old-pc" / "factory.py")
        selected, _, _ = validate_training_context(self.context, self.factory)
        self.assertEqual(selected, self.factory.resolve())

    def test_invalid_saved_path_metadata_is_not_ignored(self):
        for value in (None, "", "  ", 42, "bad\x00path.py"):
            with self.subTest(value=value):
                self.context["model_file"] = value
                with self.assertRaisesRegex(ValueError, "Modellpfad"):
                    validate_training_context(self.context, self.factory)


if __name__ == "__main__":
    unittest.main()
