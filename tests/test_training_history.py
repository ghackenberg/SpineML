import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.training_history import TrainingHistory


class HistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(output=self.root, development_every=100)
        self.manifest = dict(training_run_id="new", training_checkpoint_file="training_checkpoint.pt",
                             artifact_context={"model_file": "example.py"})
        self.h = TrainingHistory(self.args, self.manifest, lambda _: None)
        self.h.path.write_bytes(b"frozen")

    def fake_eval(self, cmd, check):
        self.assertTrue(check)
        stochastic = "--stochastic" in cmd
        self.assertEqual(cmd[cmd.index("--seeds")+1:cmd.index("--seeds")+3], ["41", "42"])
        data = dict(status="finished", deterministic=not stochastic,
                    checkpoint=cmd[cmd.index("--checkpoint")+1],
                    runs=[dict(seed=s, policy_seed=501 if stochastic else s, truncated=False)
                          for s in (41, 42)])
        Path(cmd[cmd.index("--output")+1]).write_text(json.dumps(data))

    def test_resume_only_missing_mode(self):
        with patch("tools.training_history.subprocess.run", side_effect=self.fake_eval) as run:
            self.h.evaluate(100)
            self.h.evaluate(100)
            self.assertEqual(run.call_count, 2)
            (self.root/"development_0100_stochastic.json").unlink()
            self.h.evaluate(100)
            self.assertEqual(run.call_count, 3)
            self.assertIn("--stochastic", run.call_args.args[0])
            self.h.path.write_bytes(b"different")
            with self.assertRaises(ValueError):
                self.h.evaluate(100)
            self.assertEqual(self.h.archive(100).read_bytes(), b"frozen")

    def test_recover_ahead_and_reject_missing_history(self):
        (self.root/"episodes.jsonl").write_text('{"episode":1}\n{"episode":2}\n')
        self.assertEqual(len(self.h.history("episodes", 1)), 1)
        with self.assertRaises(ValueError):
            self.h.history("episodes", 3)
