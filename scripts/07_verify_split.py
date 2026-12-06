#!/usr/bin/env python3
"""
Programmatic verification of temporal train/val/test split.

After validating nonempty inputs and finite numeric GPS times, runs 8 mandatory checks:
1. Temporal gap: all test samples >= 60s from nearest train sample
2. Temporal gap: all val samples >= 60s from nearest train sample
3. No ID overlap across splits
4. No GPS time range overlap (with 60s gap)
5. Class coverage: all 23 classes have >= 1 test sample
6. Split ratio within acceptable bounds
7. Source ID, label and GPS time reconciliation, plus omitted-event location
8. Canonical spectrogram paths match each event, class and duration

Uses binary search (O(N log N)) for gap verification.

Convention: SI units, GPS time in seconds.
"""

import csv
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

GAP_SECONDS = 60
GPS_ROUNDTRIP_TOLERANCE_SECONDS = 1e-6
EXPECTED_CLASSES = 23
IMAGE_DURATIONS = ("0.5", "1.0", "2.0", "4.0")
IMAGE_PATH_COLUMNS = [f"image_path_{duration}s" for duration in IMAGE_DURATIONS]

TRAIN_RANGE = (0.60, 0.80)
VAL_RANGE = (0.08, 0.25)
TEST_RANGE = (0.08, 0.25)

MANIFEST_DIR = Path("data/metadata")
STATS_PATH = MANIFEST_DIR / "split_statistics.json"


def check_temporal_gap(times_a: np.ndarray, times_b: np.ndarray, label_a: str, label_b: str) -> dict:
    """
    Check that every sample in times_a is >= GAP_SECONDS from nearest sample in times_b.
    Uses sorted array + binary search for O(N log N).

    Returns dict with pass/fail, min_gap, n_violations.
    """
    sorted_b = np.sort(times_b)
    n = len(times_a)

    min_gaps = np.empty(n)
    for i, t in enumerate(times_a):
        idx = np.searchsorted(sorted_b, t)
        # Check neighbors
        candidates = []
        if idx > 0:
            candidates.append(abs(t - sorted_b[idx - 1]))
        if idx < len(sorted_b):
            candidates.append(abs(t - sorted_b[idx]))
        min_gaps[i] = min(candidates) if candidates else float("inf")

    violations = int(np.sum(min_gaps < GAP_SECONDS))
    min_gap = float(np.min(min_gaps)) if len(min_gaps) > 0 else float("inf")

    passed = violations == 0
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] Temporal gap ({label_a} vs {label_b}): "
          f"min_gap={min_gap:.2f}s, violations={violations}/{n}")

    return {
        "status": status,
        "min_gap_seconds": round(min_gap, 4),
        "violations": violations,
        "total_checked": n,
    }


def check_no_id_overlap(train_ids, val_ids, test_ids) -> dict:
    """Check that no gravityspy_id appears in more than one split."""
    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    tv = train_set & val_set
    tt = train_set & test_set
    vt = val_set & test_set

    n_overlap = len(tv) + len(tt) + len(vt)
    passed = n_overlap == 0
    status = "PASS" if passed else "FAIL"

    print(f"  [{status}] No ID overlap: "
          f"train-val={len(tv)}, train-test={len(tt)}, val-test={len(vt)}")

    return {
        "status": status,
        "train_val_overlap": len(tv),
        "train_test_overlap": len(tt),
        "val_test_overlap": len(vt),
    }


def check_no_time_range_overlap(train_times, val_times, test_times) -> dict:
    """Check that GPS time ranges don't overlap (with 60s gap)."""
    train_max = float(np.max(train_times))
    val_min = float(np.min(val_times))
    val_max = float(np.max(val_times))
    test_min = float(np.min(test_times))

    gap_train_val = val_min - train_max
    gap_val_test = test_min - val_max

    passed = (gap_train_val >= GAP_SECONDS) and (gap_val_test >= GAP_SECONDS)
    status = "PASS" if passed else "FAIL"

    print(f"  [{status}] No time range overlap: "
          f"train_max={train_max:.2f}, val_min={val_min:.2f} (gap={gap_train_val:.2f}s), "
          f"val_max={val_max:.2f}, test_min={test_min:.2f} (gap={gap_val_test:.2f}s)")

    return {
        "status": status,
        "train_max_gps": train_max,
        "val_min_gps": val_min,
        "gap_train_val_seconds": round(gap_train_val, 4),
        "val_max_gps": val_max,
        "test_min_gps": test_min,
        "gap_val_test_seconds": round(gap_val_test, 4),
    }


def check_class_coverage(train_df, val_df, test_df) -> dict:
    """Check that all 23 classes have >= 1 sample in each split."""
    train_classes = set(train_df["ml_label"].dropna().unique())
    val_classes = set(val_df["ml_label"].dropna().unique())
    test_classes = set(test_df["ml_label"].dropna().unique())
    all_classes = train_classes | val_classes | test_classes

    missing_test = sorted(all_classes - test_classes)
    missing_val = sorted(all_classes - val_classes)
    missing_train = sorted(all_classes - train_classes)

    n_test_classes = len(test_classes)
    passed = (n_test_classes >= EXPECTED_CLASSES) and len(missing_test) == 0
    status = "PASS" if passed else "FAIL"

    print(f"  [{status}] Class coverage: "
          f"train={len(train_classes)}, val={len(val_classes)}, test={n_test_classes} classes")
    if missing_test:
        print(f"    Missing from test: {missing_test}")
    if missing_val:
        print(f"    Missing from val: {missing_val}")
    if missing_train:
        print(f"    Missing from train: {missing_train}")

    return {
        "status": status,
        "n_train_classes": len(train_classes),
        "n_val_classes": len(val_classes),
        "n_test_classes": n_test_classes,
        "missing_from_test": missing_test,
        "missing_from_val": missing_val,
        "missing_from_train": missing_train,
    }


def check_split_ratios(n_train, n_val, n_test) -> dict:
    """Check split fractions are within acceptable bounds."""
    total = n_train + n_val + n_test
    fracs = {
        "train": n_train / total,
        "val": n_val / total,
        "test": n_test / total,
    }

    train_ok = TRAIN_RANGE[0] <= fracs["train"] <= TRAIN_RANGE[1]
    val_ok = VAL_RANGE[0] <= fracs["val"] <= VAL_RANGE[1]
    test_ok = TEST_RANGE[0] <= fracs["test"] <= TEST_RANGE[1]

    passed = train_ok and val_ok and test_ok
    status = "PASS" if passed else "FAIL"

    print(f"  [{status}] Split ratios: "
          f"train={fracs['train']:.3f} [{TRAIN_RANGE}], "
          f"val={fracs['val']:.3f} [{VAL_RANGE}], "
          f"test={fracs['test']:.3f} [{TEST_RANGE}]")

    return {
        "status": status,
        "fractions": {k: round(v, 6) for k, v in fracs.items()},
        "counts": {"train": n_train, "val": n_val, "test": n_test, "total_assigned": total},
    }



def check_source_membership(source_rows, assigned_rows, expected_excluded, gap_windows) -> dict:
    """Reconcile IDs, labels and GPS times against filtered metadata."""
    source_ids = source_rows["gravityspy_id"]
    assigned_ids = assigned_rows["gravityspy_id"]
    source_nonnull = source_ids.dropna()
    assigned_nonnull = assigned_ids.dropna()
    source = set(source_nonnull)
    assigned = set(assigned_nonnull)
    omitted_ids = source - assigned
    omitted = len(omitted_ids)

    # Equal counts alone can hide the loss of an event belonging to a split.
    # The builder starts the next split at its first event beyond the
    # 60-second buffer. A long interval with no assigned event does not allow
    # unrelated omissions outside that buffer.
    omitted_times = source_rows.loc[
        source_ids.isin(omitted_ids), "event_time"
    ].to_numpy(dtype=float)
    in_gap = np.zeros(len(omitted_times), dtype=bool)
    for left, right in gap_windows:
        if np.isfinite(left) and np.isfinite(right) and right - left >= GAP_SECONDS:
            in_gap |= (
                (left < omitted_times)
                & (omitted_times < right)
                & (omitted_times - left <= GAP_SECONDS + GPS_ROUNDTRIP_TOLERANCE_SECONDS)
            )
    in_gap &= np.isfinite(omitted_times)

    # Invalid ID rows already fail below. Compare event fields only where the source
    # ID is known and has an unambiguous source record.
    unique_source = source_rows.dropna(subset=["gravityspy_id"]).drop_duplicates(
        subset=["gravityspy_id"], keep=False
    ).set_index("gravityspy_id")
    matched_rows = assigned_rows.loc[assigned_ids.isin(unique_source.index)]
    expected_labels = matched_rows["gravityspy_id"].map(unique_source["ml_label"])
    labels_match = matched_rows["ml_label"].eq(expected_labels).fillna(False)

    expected_times = matched_rows["gravityspy_id"].map(unique_source["event_time"])
    observed_gps = matched_rows["event_time"].to_numpy(dtype=float)
    expected_gps = expected_times.to_numpy(dtype=float)
    # Allow only floating-point CSV round-trip noise at GPS-scale values.
    times_match = np.isfinite(observed_gps) & np.isfinite(expected_gps) & np.isclose(
        observed_gps, expected_gps, rtol=0, atol=GPS_ROUNDTRIP_TOLERANCE_SECONDS
    )

    details = {
        "missing_source_id_rows": int(source_ids.isna().sum()),
        "missing_assignment_id_rows": int(assigned_ids.isna().sum()),
        "duplicate_source_rows": len(source_nonnull) - len(source),
        "duplicate_assignment_rows": len(assigned_nonnull) - len(assigned),
        "assigned_ids_absent_from_source": len(assigned - source),
        "assigned_label_mismatch_rows": int((~labels_match).sum()),
        "assigned_time_mismatch_rows": int((~times_match).sum()),
        "source_only_rows_outside_gaps": int((~in_gap).sum()),
        "gap_count_mismatch": type(expected_excluded) is not int or omitted != expected_excluded,
    }
    status = "FAIL" if any(details.values()) else "PASS"
    print(f"  [{status}] Source membership: source-only IDs={omitted}, "
          f"expected gap exclusions={expected_excluded!r}")
    for name, value in details.items():
        if value:
            print(f"    {name}: {value}")
    return {"status": status, "source_only_ids": omitted, **details}


def check_image_paths(splits) -> dict:
    """Check pointers without requiring images to be downloaded."""
    mismatches = {}
    for name, manifest in splits.items():
        expected_prefix = "data/spectrograms/" + manifest["ml_label"] + "/" + manifest["gravityspy_id"]
        for duration, column in zip(IMAGE_DURATIONS, IMAGE_PATH_COLUMNS):
            expected_path = expected_prefix + f"_{duration}s.png"
            matches = manifest[column].eq(expected_path).fillna(False)
            count = int((~matches).sum())
            if count:
                mismatches.setdefault(name, {})[column] = count

    status = "FAIL" if mismatches else "PASS"
    print(f"  [{status}] Manifest spectrogram paths")
    for name, columns in mismatches.items():
        for column, count in columns.items():
            print(f"    {name} {column}: {count} mismatched or missing")
    return {"status": status, "mismatch_rows": mismatches}


def validate_input_times(manifests):
    empty = []
    invalid = {}
    for name, manifest in manifests.items():
        if manifest.empty:
            empty.append(name)
        times = pd.to_numeric(manifest["event_time"], errors="coerce").to_numpy(dtype=float)
        count = int(np.count_nonzero(~np.isfinite(times)))
        if count:
            invalid[name] = count
        manifest["event_time"] = times
    return empty, invalid


def write_verification(stats, results, details):
    stats["verification_results"] = results
    stats["verification_details"] = details
    # Do not leave half a JSON report if the write is interrupted.
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=STATS_PATH.parent, prefix=".verify-", delete=False
        ) as f:
            temp_path = Path(f.name)
            json.dump(stats, f, indent=2, allow_nan=False)
        temp_path.replace(STATS_PATH)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"\nUpdated {STATS_PATH} with verification results")


def read_manifest(path, required_columns, text_dtype):
    """Reject ambiguous required columns before pandas can suffix duplicate headers."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(
            (row for row in csv.reader(f) if row and (len(row) > 1 or row[0].strip())),
            [],
        )
        duplicates = sorted(name for name, count in Counter(header).items()
                            if count > 1 and name in required_columns)
        if duplicates:
            raise ValueError(f"duplicate required CSV headers: {', '.join(duplicates)}")
        f.seek(0)
        return pd.read_csv(f, usecols=required_columns, dtype=text_dtype)


def main():
    print("=" * 70)
    print("SPLIT VERIFICATION: Temporal Gap & Coverage Checks")
    print("=" * 70)

    # Load the report first so unreadable inputs can invalidate a previous pass.
    with STATS_PATH.open() as f:
        stats = json.load(f)
    source_columns = ["gravityspy_id", "ml_label", "event_time"]
    text_dtype = dict.fromkeys(["gravityspy_id", "ml_label"], "string")
    filenames = {
        "train": "train_manifest.csv",
        "val": "val_manifest.csv",
        "test": "test_manifest.csv",
        "source": "gravity_spy_o3_filtered.csv",
    }
    manifests = {}
    read_errors = {}
    for name, filename in filenames.items():
        image_columns = [] if name == "source" else IMAGE_PATH_COLUMNS
        try:
            manifests[name] = read_manifest(
                MANIFEST_DIR / filename,
                required_columns=source_columns + image_columns,
                text_dtype={**text_dtype, **dict.fromkeys(image_columns, "string")},
            )
        except (OSError, ValueError, csv.Error) as exc:
            read_errors[name] = f"{filename}: {exc}"
            print(f"[FAIL] {read_errors[name]}", file=sys.stderr)
    if read_errors:
        write_verification(stats, {"input_validation": "FAIL"}, {
            "input_validation": {"status": "FAIL", "read_errors": read_errors},
        })
        return 1

    train_df, val_df, test_df, source_rows = (
        manifests[name] for name in ("train", "val", "test", "source")
    )
    print(f"\nLoaded: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}")

    empty, invalid = validate_input_times(manifests)
    if empty or invalid:
        print(f"[FAIL] Input validation: empty manifests={empty}; invalid GPS rows={invalid}",
              file=sys.stderr)
        write_verification(stats, {"input_validation": "FAIL"}, {
            "input_validation": {
                "status": "FAIL", "empty_manifests": empty, "invalid_gps_rows": invalid,
            },
        })
        return 1

    train_times = train_df["event_time"].values
    val_times = val_df["event_time"].values
    test_times = test_df["event_time"].values

    # ------------------------------------------------------------------
    # Run all checks
    # ------------------------------------------------------------------
    print("\nRunning verification checks...\n")

    # Check 1: Temporal gap test vs train
    gap_test_train = check_temporal_gap(test_times, train_times, "test", "train")

    # Check 2: Temporal gap val vs train
    gap_val_train = check_temporal_gap(val_times, train_times, "val", "train")

    # Check 3: No ID overlap
    id_overlap = check_no_id_overlap(
        train_df["gravityspy_id"], val_df["gravityspy_id"], test_df["gravityspy_id"]
    )

    # Check 4: No time range overlap
    time_overlap = check_no_time_range_overlap(train_times, val_times, test_times)

    # Check 5: Class coverage
    class_cov = check_class_coverage(train_df, val_df, test_df)

    # Check 6: Split ratios
    ratio_check = check_split_ratios(len(train_df), len(val_df), len(test_df))

    # Check 7: Reconcile manifest IDs, labels and GPS times against the filtered source
    membership_check = check_source_membership(
        source_rows,
        pd.concat([split[source_columns] for split in (train_df, val_df, test_df)], ignore_index=True),
        stats.get("samples_excluded_in_gaps"),
        ((train_times.max(), val_times.min()), (val_times.max(), test_times.min())),
    )

    # Check 8: Prevent swapped image pointers from invalidating the split's independence.
    path_check = check_image_paths({"train": train_df, "val": val_df, "test": test_df})

    # ------------------------------------------------------------------
    # Aggregate results
    # ------------------------------------------------------------------
    verification_results = {
        "temporal_gap_test_vs_train": gap_test_train["status"],
        "temporal_gap_val_vs_train": gap_val_train["status"],
        "no_id_overlap": id_overlap["status"],
        "no_time_range_overlap": time_overlap["status"],
        "class_coverage": class_cov["status"],
        "split_ratio": ratio_check["status"],
        "source_membership": membership_check["status"],
        "image_paths": path_check["status"],
    }

    all_pass = all(v == "PASS" for v in verification_results.values())

    print(f"\n{'=' * 70}")
    print(f"OVERALL: {'ALL CHECKS PASSED' if all_pass else 'SOME CHECKS FAILED'}")
    for k, v in verification_results.items():
        print(f"  {k}: {v}")
    print(f"{'=' * 70}")

    # ------------------------------------------------------------------
    # Update split_statistics.json with verification results
    # ------------------------------------------------------------------
    write_verification(stats, verification_results, {
        "temporal_gap_test_vs_train": gap_test_train,
        "temporal_gap_val_vs_train": gap_val_train,
        "no_id_overlap": id_overlap,
        "no_time_range_overlap": time_overlap,
        "class_coverage": class_cov,
        "split_ratio": ratio_check,
        "source_membership": membership_check,
        "image_paths": path_check,
    })

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
