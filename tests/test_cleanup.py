"""Check the cleanup command in an isolated copy of the project layout."""

import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CleanupTests(unittest.TestCase):
    def test_import_preview_and_apply(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = root / "tools" / "clear.py"
            script.parent.mkdir()
            shutil.copyfile(Path(__file__).resolve().parents[1] / "tools" / "clear.py", script)
            removed = ["runs/checkpoint.txt", "labels/frame.txt", "vit_data/frame.jpg", "data/train.cache"]
            retained = ["data/train/images/frame.jpg", ".git/keep.cache", "weights/model.pth"]
            for name in removed + retained:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            runpy.run_path(str(script))
            preview = subprocess.check_output([sys.executable, str(script)], text=True)
            self.assertIn("Preview only", preview)
            self.assertTrue(all((root / name).is_file() for name in removed + retained))
            subprocess.run([sys.executable, str(script), "--apply"], check=True, capture_output=True)
            self.assertTrue(all(not (root / name).exists() for name in removed))
            self.assertTrue(all((root / name).is_file() for name in retained))


if __name__ == "__main__":
    unittest.main()
