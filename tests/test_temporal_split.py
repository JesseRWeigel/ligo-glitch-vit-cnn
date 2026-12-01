import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "06_temporal_split.py"


class TemporalSplitTests(unittest.TestCase):
    def run_splitter(self, near_boundaries):
        with tempfile.TemporaryDirectory() as directory:
            metadata = Path(directory) / "data" / "metadata"
            metadata.mkdir(parents=True)
            with (metadata / "gravity_spy_o3_filtered.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["gravityspy_id", "event_time", "ifo", "ml_label", "ml_confidence", "snr"])
                for i in range(20):
                    timestamp = 1_280_000_000 + 60 * i
                    if i in (14, 17):
                        timestamp -= near_boundaries
                    writer.writerow([f"toy-{i}", timestamp, "H1", "Blip", 0.99, 12])
            result = subprocess.run([sys.executable, str(SCRIPT)], cwd=directory, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            stats = json.loads((metadata / "split_statistics.json").read_text())
            ids = {}
            for split in ("train", "val", "test"):
                with (metadata / f"{split}_manifest.csv").open(newline="") as f:
                    ids[split] = [row["gravityspy_id"] for row in csv.DictReader(f)]
            return stats, ids

    def test_splitter_keeps_samples_exactly_at_the_minimum_gap(self):
        stats, ids = self.run_splitter(near_boundaries=0)
        self.assertEqual(ids["train"][-1], "toy-13")
        self.assertEqual(ids["val"], ["toy-14", "toy-15", "toy-16"])
        self.assertEqual(ids["test"], ["toy-17", "toy-18", "toy-19"])
        self.assertEqual(stats["samples_excluded_in_gaps"], 0)
        boundaries = stats["split_boundaries"]
        self.assertEqual(boundaries["val_start_gps"] - boundaries["train_end_gps"], 60)
        self.assertEqual(boundaries["test_start_gps"] - boundaries["val_end_gps"], 60)

    def test_splitter_still_excludes_samples_shorter_than_the_minimum_gap(self):
        stats, ids = self.run_splitter(near_boundaries=1)
        self.assertEqual(ids["val"], ["toy-15", "toy-16"])
        self.assertEqual(ids["test"], ["toy-18", "toy-19"])
        self.assertEqual(stats["samples_excluded_in_gaps"], 2)
