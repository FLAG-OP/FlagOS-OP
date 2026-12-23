import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class NonlinearGoldenIndexTest(unittest.TestCase):
    def test_rejects_empty_index_before_device_initialization(self):
        for op in ("softmax", "layer_norm"):
            with self.subTest(op=op), tempfile.TemporaryDirectory() as folder:
                directory = Path(folder)
                (directory / "index.json").write_text(
                    json.dumps({"op": op, "device": "cpu", "files": []}),
                    encoding="utf-8",
                )
                result = subprocess.run(
                    [
                        sys.executable, str(ROOT / "ops" / op / "script/check_accuracy.py"),
                        "--golden-dir", folder, "--device", "invalid-device",
                    ],
                    capture_output=True, text=True, cwd=ROOT,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Golden index must contain at least one case", result.stderr)
                self.assertNotIn("PASS", result.stdout)
