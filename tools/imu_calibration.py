
from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "calibration" / "imu"
OUTPUT_FILE = DATA_DIR / "accelerometer_calibration.json"

GRAVITY = 9.80665

# Fresh recordings collected on 2026-12-13.
# Format: filename, orientation, dominant axis, expected sign
RECORDINGS = [
    ("imu_20261213_121101.csv", "screen_up", "z", 1),
    ("imu_20261213_121355.csv", "screen_down", "z", -1),
    ("imu_20261213_121713.csv", "top_edge_up", "y", 1),
    ("imu_20261213_122001.csv", "bottom_edge_up", "y", -1),
    ("imu_20261213_122425.csv", "left_edge_up", "x", -1),
    ("imu_20261213_122803.csv", "right_edge_up", "x", 1),
]

AXES = ("x", "y", "z")

# Informational quality thresholds, not automatic proof of calibration validity.
MAX_ALIGNMENT_ANGLE_DEGREES = 5.0
MAX_SEQUENCE_GAPS = 0


def load_recording(filename: str) -> dict:
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing recording: {path}")

    samples = {"x": [], "y": [], "z": []}
    sequences = []
    timestamps = []
    accuracies = []

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        required = {
            "packet_sequence",
            "received_at_utc",
            "acc_x",
            "acc_y",
            "acc_z",
            "accelerometer_accuracy",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"{filename}: missing CSV columns: {sorted(missing)}"
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                for axis in AXES:
                    samples[axis].append(float(row[f"acc_{axis}"]))

                sequences.append(int(row["packet_sequence"]))

                timestamps.append(
                    datetime.fromisoformat(row["received_at_utc"])
                )

                accuracies.append(
                    int(row["accelerometer_accuracy"])
                )

            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(
                    f"{filename}: invalid data at CSV row {row_number}: "
                    f"{error}"
                ) from error

    if len(sequences) < 100:
        raise ValueError(f"{filename}: insufficient samples")

    if not (
        len(sequences)
        == len(timestamps)
        == len(accuracies)
        == len(samples["x"])
        == len(samples["y"])
        == len(samples["z"])
    ):
        raise ValueError(f"{filename}: inconsistent sample counts")

    duration = (timestamps[-1] - timestamps[0]).total_seconds()

    if duration <= 0:
        raise ValueError(f"{filename}: invalid recording duration")

    gaps = sum(
        max(0, current - previous - 1)
        for previous, current in zip(sequences, sequences[1:])
    )

    result = {
        "filename": filename,
        "samples": len(sequences),
        "duration_seconds": duration,
        "packet_rate_hz": (len(sequences) - 1) / duration,
        "sequence_gaps": gaps,
        "mean_accuracy": mean(accuracies),
        "axes": {},
    }

    vector_mean = []

    for axis in AXES:
        values = samples[axis]

        axis_mean = mean(values)
        axis_std = pstdev(values)

        result["axes"][axis] = {
            "mean_m_s2": axis_mean,
            "std_m_s2": axis_std,
        }

        vector_mean.append(axis_mean)

    magnitude = math.sqrt(sum(v * v for v in vector_mean))

    if magnitude == 0:
        raise ValueError(f"{filename}: zero mean acceleration magnitude")

    metadata = next(
        (label, axis, sign)
        for name, label, axis, sign in RECORDINGS
        if name == filename
    )

    orientation, dominant_axis, expected_sign = metadata

    dominant_value = result["axes"][dominant_axis]["mean_m_s2"]

    alignment_angle = math.degrees(
        math.acos(
            min(1.0, abs(dominant_value) / magnitude)
        )
    )

    result.update({
        "orientation": orientation,
        "mean_acceleration_magnitude_m_s2": magnitude,
        "dominant_axis": dominant_axis,
        "expected_sign": expected_sign,
        "observed_sign": 1 if dominant_value >= 0 else -1,
        "sign_matches": (dominant_value * expected_sign) > 0,
        "alignment_angle_degrees": alignment_angle,
        "quality_checks": {
            "polarity_pass": (dominant_value * expected_sign) > 0,
            "alignment_pass": (
                alignment_angle <= MAX_ALIGNMENT_ANGLE_DEGREES
            ),
            "sequence_gaps_pass": gaps <= MAX_SEQUENCE_GAPS,
        },
    })

    return result


def calculate_calibration(results: list[dict]) -> dict:
    lookup = {
        result["orientation"]: result
        for result in results
    }

    axis_pairs = {
        "x": ("right_edge_up", "left_edge_up"),
        "y": ("top_edge_up", "bottom_edge_up"),
        "z": ("screen_up", "screen_down"),
    }

    calibration = {}

    for axis, (positive_name, negative_name) in axis_pairs.items():

        positive = lookup[positive_name]["axes"][axis]["mean_m_s2"]
        negative = lookup[negative_name]["axes"][axis]["mean_m_s2"]

        bias = (positive + negative) / 2.0
        half_range = (positive - negative) / 2.0

        if half_range <= 0:
            raise ValueError(
                f"Unexpected polarity or invalid measurements on {axis}-axis"
            )

        scale = GRAVITY / half_range

        calibration[axis] = {
            "bias_m_s2": bias,
            "scale_factor": scale,
            "positive_mean_m_s2": positive,
            "negative_mean_m_s2": negative,
            "half_range_m_s2": half_range,
        }

    return calibration


def print_report(results: list[dict], calibration: dict) -> None:

    print("\n========== IMU ACCELEROMETER CALIBRATION ==========\n")

    for result in results:

        print(f"{result['orientation']} ({result['filename']})")

        print(f"  Samples: {result['samples']}")
        print(f"  Duration: {result['duration_seconds']:.2f} s")
        print(f"  Packet rate: {result['packet_rate_hz']:.2f} Hz")
        print(f"  Sequence gaps: {result['sequence_gaps']}")
        print(f"  Mean accuracy: {result['mean_accuracy']:.2f}")

        print(
            "  Mean acceleration magnitude: "
            f"{result['mean_acceleration_magnitude_m_s2']:.5f} m/s²"
        )

        print(
            "  Alignment angle: "
            f"{result['alignment_angle_degrees']:.2f} degrees"
        )

        for axis in AXES:
            values = result["axes"][axis]

            print(
                f"  {axis.upper()}: "
                f"mean={values['mean_m_s2']:+.6f}, "
                f"std={values['std_m_s2']:.6f} m/s²"
            )

        checks = result["quality_checks"]

        print("  Quality checks:")

        for name, passed in checks.items():
            print(f"    {name}: {'PASS' if passed else 'FAIL'}")

        print()

    print("--------------- CALIBRATION ESTIMATES ---------------")

    for axis in AXES:
        values = calibration[axis]

        print(
            f"{axis.upper()} axis: "
            f"bias={values['bias_m_s2']:+.6f} m/s², "
            f"scale={values['scale_factor']:.7f}"
        )

    print("\nCorrection formula:")
    print("corrected = (raw - bias) * scale")


def main() -> None:

    print("Reading six accelerometer recordings...")

    results = [
        load_recording(filename)
        for filename, _, _, _ in RECORDINGS
    ]

    # Verify all six recordings before calculating coefficients.
    failed_checks = []

    for result in results:
        for check, passed in result["quality_checks"].items():
            if not passed:
                failed_checks.append(
                    f"{result['orientation']}: {check}"
                )

    calibration = calculate_calibration(results)

    output = {
        "calibration_type": "six_position_accelerometer",
        "gravity_reference_m_s2": GRAVITY,
        "units": {
            "accelerometer": "m/s^2",
            "scale_factor": "dimensionless",
        },
        "recordings": results,
        "calibration": calibration,
        "quality_summary": {
            "all_checks_passed": len(failed_checks) == 0,
            "failed_checks": failed_checks,
        },
        "limitations": [
            "Assumes orientations are aligned with sensor axes.",
            "Does not estimate cross-axis misalignment.",
            "Does not estimate accelerometer nonlinearity.",
            "Calibration coefficients require independent validation.",
            "Six-position calibration assumes a stable gravity reference.",
        ],
    }

    OUTPUT_FILE.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8",
    )

    print_report(results, calibration)

    if failed_checks:
        print("\nWARNING: Some quality checks failed.")

        for failure in failed_checks:
            print(f"  - {failure}")

        print("\nDo not treat these coefficients as validated.")

    print(f"\nJSON saved to: {OUTPUT_FILE}")
    print("\nCalibration analysis completed.")


if __name__ == "__main__":
    main()
