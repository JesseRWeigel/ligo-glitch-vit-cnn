"""Exercise the O4 pipeline's O3 gate using real CSV and synthetic inference."""

import ast
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "15_evaluate_o4.py"


class O3ReproductionGateTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.reference = Path(tmp.name) / "comparison_table.csv"
        manifest = Path(tmp.name) / "manifest.csv"
        manifest.write_text("ml_label,image_path_1.0s\nA,a.png\nB,b.png\n")
        self.inference = Mock(return_value=([0, 1], [0, 1]))
        self.metrics = {
            "per_class": {"A": {"f1": 0.75}, "B": {"f1": 0.25}},
        }
        # Run the actual gate without importing GPU/model dependencies. Only
        # image loading and model results are faked; pandas reads the real CSV.
        node = next(node for node in ast.parse(SCRIPT.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "verify_o3_reproduction")
        namespace = dict(
            pd=pd, np=np, sys=sys, log=logging.getLogger("o3-reproduction-test"),
            O3_COMPARISON=self.reference, O3_TEST_MANIFEST=manifest, O3_CLASSES=["A", "B"],
            BATCH_SIZE=2, NUM_WORKERS=0, eval_transforms=Mock(),
            SpectrogramDataset=Mock(), DataLoader=Mock(), run_inference=self.inference,
            compute_metrics=lambda *_: self.metrics,
        )
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SCRIPT), "exec"), namespace)
        self.verify = namespace["verify_o3_reproduction"]

    def write_reference(self, rows):
        self.reference.write_text("class,cnn_f1,vit_f1\n" + rows)

    def test_clean_reordered_complete_reference_reproduces(self):
        self.write_reference("B,0.25,0.25\nA,0.75,0.75\nMACRO_ALL,0.50,0.50\n")
        with self.assertLogs("o3-reproduction-test", level="INFO") as logs:
            self.assertEqual(self.verify(None, None, "cpu"), ([0, 1],) * 4)
        self.assertIn("O3 reproduction PASSED", "\n".join(logs.output))

    def test_incomplete_or_ambiguous_reference_fails_before_inference(self):
        for rows in (
            "A,0.75,0.75\n",
            "A,0.75,0.75\nB,0.25,0.25\nB,0.25,0.25\n",
            "A,0.75,0.75\nB,0.25,0.25\nunknown,0.25,0.25\n",
        ):
            with self.subTest(rows=rows):
                self.write_reference(rows)
                with self.assertRaisesRegex(ValueError, "reference class rows"):
                    self.verify(None, None, "cpu")
                self.inference.assert_not_called()

    def test_missing_or_invalid_reference_scores_fail_before_inference(self):
        for score in ("", "NaN", "inf", "1.5", "wrong"):
            with self.subTest(score=score):
                self.write_reference(f"A,{score},0.75\nB,0.25,0.25\n")
                with self.assertRaisesRegex(ValueError, "reference cnn_f1"):
                    self.verify(None, None, "cpu")
                self.inference.assert_not_called()

    def test_nonfinite_measured_score_cannot_report_pass(self):
        self.write_reference("A,0.75,0.75\nB,0.25,0.25\n")
        self.metrics["per_class"]["A"]["f1"] = float("nan")
        with self.assertRaisesRegex(ValueError, "measured F1"):
            self.verify(None, None, "cpu")

    def test_finite_mismatch_still_fails(self):
        self.write_reference("A,0.70,0.75\nB,0.25,0.25\n")
        with self.assertLogs("o3-reproduction-test", level="ERROR"):
            with self.assertRaises(SystemExit) as raised:
                self.verify(None, None, "cpu")
        self.assertEqual(raised.exception.code, 1)
