"""Validate downloaded spectrograms through the offline CLI."""

import csv
import importlib.util
import json
import logging
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "03_download_spectrograms.py"


class SpectrogramValidationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        script_dir = self.root / "scripts"
        script_dir.mkdir()
        self.script = script_dir / SCRIPT.name
        shutil.copyfile(SCRIPT, self.script)
        metadata = self.root / "data" / "metadata" / "gravity_spy_o3_filtered.csv"
        metadata.parent.mkdir(parents=True)
        with metadata.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["gravityspy_id", "ml_label"])
            writer.writerow(["fixture", "Blip"])
        self.images = self.root / "data" / "spectrograms" / "Blip"
        self.images.mkdir(parents=True)
        image = Image.frombytes("RGB", (224, 224), random.Random(42).randbytes(224 * 224 * 3))
        for duration in ("0.5", "1.0", "2.0", "4.0"):
            image.save(self.images / f"fixture_{duration}s.png", format="PNG")

    def validate(self):
        result = subprocess.run(
            [sys.executable, str(self.script), "--validate-only"],
            cwd=self.root, capture_output=True, text=True, check=False, timeout=20,
        )
        report = json.loads((self.images.parent / "validation_results.json").read_text())
        return result, report

    def test_complete_valid_images_pass(self):
        result, report = self.validate()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(report["sample_dim_ok"], 4)
        self.assertEqual(report["sample_dim_fail"], 0)

    def test_truncated_png_fails_even_with_complete_file_coverage(self):
        damaged = self.images / "fixture_1.0s.png"
        damaged.write_bytes(damaged.read_bytes()[:128])
        with Image.open(damaged) as image:
            self.assertEqual((image.format, image.size, image.mode), ("PNG", (224, 224), "RGB"))
        result, report = self.validate()
        self.assertEqual(report["coverage_pct"], 100.0)
        self.assertEqual(report["sample_dim_fail"], 1, result.stdout + result.stderr)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(damaged.name, report["dim_errors"][0])
        self.assertIn("validation failed", result.stdout.lower())

    def test_wrong_dimensions_fail_even_with_complete_file_coverage(self):
        Image.new("RGB", (32, 32)).save(self.images / "fixture_1.0s.png")
        result, report = self.validate()
        self.assertEqual(report["coverage_pct"], 100.0)
        self.assertEqual(report["sample_dim_fail"], 1)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def load_script(self):
        spec = importlib.util.spec_from_file_location("download_fixture", self.script)
        module = importlib.util.module_from_spec(spec)
        with patch("logging.FileHandler", return_value=logging.NullHandler()):
            spec.loader.exec_module(module)
        return module

    def test_failed_png_write_never_leaves_a_partial_download(self):
        module = self.load_script()
        png = (self.images / "fixture_1.0s.png").read_bytes()
        dest = self.images / "replacement.png"

        def fail_mid_write(_image, stream, **_kwargs):
            if not hasattr(stream, "write"):
                with open(stream, "wb") as file:
                    file.write(b"partial")
            else:
                stream.write(b"partial")
            raise OSError("fixture disk write failed")

        for previous in (None, png):
            with self.subTest(existing=previous is not None):
                if previous is not None:
                    dest.write_bytes(previous)
                with patch.object(Image.Image, "save", fail_mid_write):
                    with self.assertRaisesRegex(OSError, "fixture disk write failed"):
                        module._process_and_save(png, dest)
                if previous is None:
                    self.assertFalse(dest.exists())
                else:
                    self.assertEqual(dest.read_bytes(), previous)
                self.assertFalse(list(self.images.glob("*.tmp")))

        module._process_and_save(png, dest)
        with Image.open(dest) as image:
            image.load()
            self.assertEqual((image.format, image.size, image.mode), ("PNG", (224, 224), "RGB"))

    def test_interrupted_checkpoint_write_preserves_resume_state(self):
        module = self.load_script()
        previous = {"completed_ids": ["fixture"], "failed_ids": [], "stats": {}}
        next_progress = {"completed_ids": ["fixture", "next"], "failed_ids": [], "stats": {}}
        module.save_progress(previous)

        def fail_mid_write(_data, stream, **_kwargs):
            stream.write('{"completed_ids":')
            raise OSError("fixture checkpoint write failed")

        with patch.object(module.json, "dump", fail_mid_write):
            with self.assertRaisesRegex(OSError, "fixture checkpoint write failed"):
                module.save_progress(next_progress)

        self.assertEqual(module.load_progress(), previous)
        self.assertFalse(list(self.images.parent.glob("*.tmp")))
        module.save_progress(next_progress)
        self.assertEqual(module.load_progress(), next_progress)
