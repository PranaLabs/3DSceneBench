"""scripts/summarize.py prints a row per build and a mean over the graded scenes (each scene's builds averaged first); a
build with no reward is named."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize.py"


class Summarize(unittest.TestCase):
    def test_table_and_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            for name, r in (("3dscenebench-003-l0__a", (60, 80, 60, 40)), ("3dscenebench-019-l0__b", (40, 60, 40, 20))):
                d = job / name / "verifier"
                d.mkdir(parents=True)
                keys = ("reward", "reward_appearance", "reward_geometry", "reward_functionality")
                (d / "reward.json").write_text(json.dumps(dict(zip(keys, r))))
            (job / "3dscenebench-022-l0__c" / "verifier").mkdir(parents=True)  # the grader left no reward
            out = subprocess.run([sys.executable, str(SCRIPT), str(job)], capture_output=True, text=True, check=True)
        lines = out.stdout.splitlines()
        self.assertEqual(lines[1].split(), ["3dscenebench-003-l0", "60.0", "80.0", "60.0", "40.0"])
        self.assertIn("no scores", lines[3])
        self.assertEqual(lines[4].split()[:5], ["mean", "50.0", "70.0", "50.0", "30.0"])
        self.assertIn("(2 of 3 graded, 2 scenes)", lines[4])

    def test_builds_of_a_scene_are_averaged_first(self):
        """Three builds of one scene and one of another: the mean is over the two scenes, as in the paper."""
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            keys = ("reward", "reward_appearance", "reward_geometry", "reward_functionality")
            builds = (("003", "a", 30), ("003", "b", 40), ("003", "c", 50), ("019", "d", 80))
            for scene, tag, v in builds:
                d = job / f"3dscenebench-{scene}-l0__{tag}" / "verifier"
                d.mkdir(parents=True)
                (d / "reward.json").write_text(json.dumps(dict.fromkeys(keys, v)))
            out = subprocess.run([sys.executable, str(SCRIPT), str(job)], capture_output=True, text=True, check=True)
        last = out.stdout.splitlines()[-1]
        self.assertEqual(last.split()[:2], ["mean", "60.0"])  # (40 + 80) / 2, not (30 + 40 + 50 + 80) / 4 = 50
        self.assertIn("(4 of 4 graded, 2 scenes)", last)

    def test_refuses_a_missing_folder(self):
        out = subprocess.run([sys.executable, str(SCRIPT), "/no/such/job"], capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)


if __name__ == "__main__":
    unittest.main()
