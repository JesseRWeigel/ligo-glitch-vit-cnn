import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "07_verify_split.py"


class SplitVerificationTests(unittest.TestCase):
    def run_verifier(self, defect=None):
        with tempfile.TemporaryDirectory() as directory:
            metadata = Path(directory) / "data" / "metadata"
            metadata.mkdir(parents=True)
            original = [
                [f"toy-{i}", 1_280_000_000 + i * 100, f"class-{i % 23}"]
                for i in range(102)
            ]

            duration_views = ("0.5", "1.0", "2.0", "4.0")

            def write_csv(name, rows):
                columns = ["gravityspy_id", "event_time", "ml_label"]
                is_manifest = name.endswith("_manifest.csv")
                if is_manifest:
                    columns += [f"image_path_{duration}s" for duration in duration_views]
                if defect == "missing_path_column" and name == "test_manifest.csv":
                    columns.remove("image_path_1.0s")
                with (metadata / name).open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(columns)
                    for index, row in enumerate(rows):
                        if not is_manifest:
                            writer.writerow(row)
                            continue
                        event_id, _, label = row
                        paths = [
                            f"data/spectrograms/{label}/{event_id}_{duration}s.png"
                            for duration in duration_views
                        ]
                        if name == "test_manifest.csv" and index == 0:
                            if defect == "train_image_in_test":
                                train_id, _, train_label = train[0]
                                paths[1] = f"data/spectrograms/{train_label}/{train_id}_1.0s.png"
                            elif defect == "wrong_duration":
                                paths[0] = paths[1]
                            elif defect == "blank_path":
                                paths[3] = ""
                        if defect == "missing_path_column" and name == "test_manifest.csv":
                            del paths[1]
                        writer.writerow(row + paths)

            train = [row.copy() for row in original[:62]]
            if defect == "foreign":
                train[1][0] = "not-in-source"
            elif defect == "duplicate":
                train[1][0] = train[0][0]
            elif defect == "missing":
                train[1][0] = ""
            elif defect == "source_duplicate":
                original[101][0] = original[100][0]
            elif defect == "swapped_labels":
                train[0][2], train[1][2] = train[1][2], train[0][2]
            elif defect == "missing_label":
                train[0][2] = ""
            elif defect == "swapped_source_times":
                train[0][1], train[1][1] = train[1][1], train[0][1]
            elif defect == "shifted_source_time":
                train[1][1] += 0.01
            elif defect == "small_serialization_difference":
                train[1][1] += 0.0000002
            original[100][1] = original[61][1] + 30
            original[101][1] = original[76][1] + 30
            if defect == "wrong_exclusion_same_count":
                original[100][1] = original[10][1] + 30
            if defect == "omission_beyond_buffer":
                original[100][1] = original[61][1] + 90
            elif defect == "omission_at_buffer_edge":
                original[100][1] = original[61][1] + 60
            if defect == "nonnumeric_gps":
                train[1][1] = "unknown"
            elif defect == "nonfinite_gps":
                train[1][1] = float("inf")
            elif defect == "empty_train":
                train.clear()
            write_csv("gravity_spy_o3_filtered.csv", list(reversed(original)))
            write_csv("train_manifest.csv", train)
            write_csv("val_manifest.csv", original[62:77])
            write_csv("test_manifest.csv", original[77:100])
            if defect == "missing_val_file":
                (metadata / "val_manifest.csv").unlink()
            elif defect == "missing_source_column":
                (metadata / "gravity_spy_o3_filtered.csv").write_text(
                    "gravityspy_id,event_time\ntoy-0,1280000000\n"
                )
            elif defect == "empty_test_file":
                (metadata / "test_manifest.csv").write_text("")
            elif defect in ("duplicate_path_header", "duplicate_source_label_header"):
                filename, column = (
                    ("test_manifest.csv", "image_path_1.0s") if defect == "duplicate_path_header"
                    else ("gravity_spy_o3_filtered.csv", "ml_label")
                )
                path = metadata / filename
                with path.open(newline="") as f:
                    rows = list(csv.reader(f))
                with path.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(rows[0] + [column])
                    writer.writerows(row + ["conflicting-value"] for row in rows[1:])
            stats = metadata / "split_statistics.json"
            stats.write_text(json.dumps({
                "samples_excluded_in_gaps": 3 if defect == "bad_count" else 2,
                "verification_results": {"no_time_range_overlap": "PASS"},
                "verification_details": {"no_time_range_overlap": {"status": "PASS"}},
            }))
            result = subprocess.run(
                [sys.executable, str(SCRIPT)], cwd=directory, capture_output=True, text=True
            )
            return result, json.loads(stats.read_text())

    def test_duplicate_required_headers_replace_stale_pass(self):
        for defect, manifest, column in (
            ("duplicate_path_header", "test", "image_path_1.0s"),
            ("duplicate_source_label_header", "source", "ml_label"),
        ):
            with self.subTest(defect=defect):
                result, stats = self.run_verifier(defect)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertEqual(stats["verification_results"], {"input_validation": "FAIL"})
                errors = stats["verification_details"]["input_validation"]["read_errors"]
                self.assertIn(f"duplicate required CSV headers: {column}", errors[manifest])

    def test_clean_split_reports_source_membership(self):
        result, stats = self.run_verifier()
        self.assertEqual(result.returncode, 0, result.stderr)
        detail = stats["verification_details"]["source_membership"]
        self.assertEqual(detail["source_only_ids"], 2)
        self.assertEqual(detail["assigned_label_mismatch_rows"], 0)
        self.assertEqual(detail["status"], "PASS")
        self.assertEqual(stats["verification_details"]["image_paths"], {
            "status": "PASS", "mismatch_rows": {},
        })

    def test_swapped_labels_fail_even_with_unchanged_ids_and_class_counts(self):
        result, stats = self.run_verifier("swapped_labels")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        detail = stats["verification_details"]["source_membership"]
        self.assertEqual(detail["assigned_label_mismatch_rows"], 2)
        self.assertFalse(detail["assigned_ids_absent_from_source"])
        self.assertEqual(stats["verification_results"]["class_coverage"], "PASS")

    def test_swapped_event_times_fail_despite_unchanged_split_gaps(self):
        result, stats = self.run_verifier("swapped_source_times")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(stats["verification_results"]["no_time_range_overlap"], "PASS")
        self.assertEqual(stats["verification_details"]["source_membership"]["assigned_time_mismatch_rows"], 2)

    def test_absolute_tolerance_does_not_grow_with_gps_time(self):
        result, stats = self.run_verifier("shifted_source_time")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(stats["verification_details"]["source_membership"]["assigned_time_mismatch_rows"], 1)

    def test_sub_microsecond_serialization_difference_passes(self):
        result, stats = self.run_verifier("small_serialization_difference")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(stats["verification_details"]["source_membership"]["assigned_time_mismatch_rows"], 0)

    def test_membership_errors_fail_even_if_all_other_checks_pass(self):
        for defect, metric in [
            ("foreign", "assigned_ids_absent_from_source"),
            ("duplicate", "duplicate_assignment_rows"),
            ("missing", "missing_assignment_id_rows"),
            ("source_duplicate", "duplicate_source_rows"),
            ("bad_count", "gap_count_mismatch"),
            ("missing_label", "assigned_label_mismatch_rows"),
        ]:
            with self.subTest(defect=defect):
                result, stats = self.run_verifier(defect)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                statuses = stats["verification_results"]
                self.assertEqual(statuses["source_membership"], "FAIL")
                self.assertTrue(
                    all(
                        status == "PASS" for key, status in statuses.items()
                        if key not in {"source_membership", "image_paths"}
                    )
                )
                self.assertTrue(stats["verification_details"]["source_membership"][metric])
                self.assertEqual(
                    statuses["image_paths"], "FAIL" if defect in {"missing", "missing_label"} else "PASS"
                )

    def test_omitted_event_inside_training_fails_even_with_matching_counts(self):
        result, stats = self.run_verifier("wrong_exclusion_same_count")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        detail = stats["verification_details"]["source_membership"]
        self.assertEqual(detail["source_only_ids"], 2)
        self.assertFalse(detail["gap_count_mismatch"])
        self.assertEqual(detail["source_only_rows_outside_gaps"], 1)

    def test_source_event_after_the_buffer_must_start_the_next_split(self):
        result, stats = self.run_verifier("omission_beyond_buffer")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        checks = stats["verification_results"]
        self.assertEqual(checks["no_time_range_overlap"], "PASS")
        detail = stats["verification_details"]["source_membership"]
        self.assertFalse(detail["gap_count_mismatch"])
        self.assertEqual(detail["source_only_rows_outside_gaps"], 1)

    def test_event_exactly_at_buffer_edge_can_be_excluded(self):
        result, stats = self.run_verifier("omission_at_buffer_edge")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        detail = stats["verification_details"]["source_membership"]
        self.assertEqual(detail["source_only_rows_outside_gaps"], 0)

    def test_invalid_inputs_replace_stale_pass_with_an_explicit_failure(self):
        for defect, empty, invalid in [
            ("nonnumeric_gps", [], {"train": 1}),
            ("nonfinite_gps", [], {"train": 1}),
            ("empty_train", ["train"], {}),
        ]:
            with self.subTest(defect=defect):
                result, stats = self.run_verifier(defect)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(stats["verification_results"], {"input_validation": "FAIL"})
                self.assertEqual(stats["verification_details"]["input_validation"], {
                    "status": "FAIL",
                    "empty_manifests": empty,
                    "invalid_gps_rows": invalid,
                })
                self.assertEqual(stats["samples_excluded_in_gaps"], 2)


    def test_unreadable_manifests_invalidate_previous_verification(self):
        for defect, manifest, reason in [
            ("missing_val_file", "val", "val_manifest.csv"),
            ("missing_source_column", "source", "ml_label"),
            ("empty_test_file", "test", "test_manifest.csv"),
        ]:
            with self.subTest(defect=defect):
                result, stats = self.run_verifier(defect)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(stats["verification_results"], {"input_validation": "FAIL"})
                detail = stats["verification_details"]["input_validation"]
                self.assertEqual(detail["status"], "FAIL")
                self.assertEqual(set(detail["read_errors"]), {manifest})
                self.assertIn(reason, detail["read_errors"][manifest])
                self.assertEqual(stats["samples_excluded_in_gaps"], 2)

    def test_path_mismatch_invalidates_verification_even_when_event_metadata_matches(self):
        for defect, duration in [
            ("train_image_in_test", "1.0"),
            ("wrong_duration", "0.5"),
            ("blank_path", "4.0"),
        ]:
            with self.subTest(defect=defect):
                result, stats = self.run_verifier(defect)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertEqual(stats["verification_results"]["source_membership"], "PASS")
                detail = stats["verification_details"]["image_paths"]
                self.assertEqual(detail["status"], "FAIL")
                self.assertEqual(detail["mismatch_rows"], {"test": {f"image_path_{duration}s": 1}})

    def test_missing_path_column_invalidates_previous_verification(self):
        result, stats = self.run_verifier("missing_path_column")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(stats["verification_results"], {"input_validation": "FAIL"})
        self.assertIn("image_path_1.0s", stats["verification_details"]["input_validation"]["read_errors"]["test"])
