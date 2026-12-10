from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import offline  # noqa: F401
from lumberchunker.cli import main


class CLITests(unittest.TestCase):
    def run_cli(self, args):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(args)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_validate_and_offline_run(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / "book.txt", Path(temp) / "out.json"
            source.write_text("alpha\n\nbeta")
            self.assertEqual(self.run_cli(["validate", str(source)])[0], 0)
            status, _, stderr = self.run_cli(["segment", str(source), "-o", str(target)])
            self.assertEqual(status, 0)
            self.assertIn("OFFLINE DEMO", stderr)
            self.assertTrue(json.loads(target.read_text())["demo"])

    def test_protect_source_output_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / "book.txt", Path(temp) / "out.json"
            source.write_text("alpha\n\nbeta")
            self.assertEqual(self.run_cli(["segment", str(source), "-o", str(source)])[0], 1)
            self.assertEqual(self.run_cli(["segment", str(source), "-o", str(target), "--checkpoint", str(target)])[0], 1)
            target.write_text("existing result")
            self.assertEqual(self.run_cli(["segment", str(source), "-o", str(target)])[0], 1)
            self.assertEqual(target.read_text(), "existing result")

    def test_failure_exits_nonzero_without_result(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / "book.txt", Path(temp) / "out.json"
            source.write_text("alpha\n\nbeta")
            status, _, _ = self.run_cli(["segment", str(source), "-o", str(target), "--threshold", "0"])
            self.assertEqual(status, 1)
            self.assertFalse(target.exists())

    def test_version_and_unknown_provider(self):
        from lumberchunker import __version__
        with self.assertRaises(SystemExit) as caught:
            self.run_cli(["--version"])
        self.assertEqual(caught.exception.code, 0)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "book.txt"
            source.write_text("alpha\n\nbeta")
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
                main(["segment", str(source), "-o", str(Path(temp) / "o.json"), "--provider", "unknown"])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("invalid choice", stderr.getvalue())
        self.assertTrue(__version__)


if __name__ == "__main__":
    unittest.main()
