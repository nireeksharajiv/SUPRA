
#!/usr/bin/env python3
"""Validate stationary gyroscope bias using calibration and held-out data."""

import csv
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

CALIBRATION_DIR = ROOT / "data" / "calibration" / "imu"
VALIDATION_FILE = (
    ROOT
    / "data"
    / "validation"
    / "imu"
    / "gyro_stationary_validation_20261213_231023.csv"
)
REPORT_FILE = (
    ROOT
    / "data"
    / "validation"
    / "imu"
    / "gyroscope_validation_report.json"
)

GYRO_COLUMNS = ("gyro_x", "gyro_y", "gyro_z")
REQUIRED_COLUMNS = (
    "packet_sequence",
    "received_at_utc",
    "gyroscope_timestamp_ns",
    "gyroscope_accuracy",
    *GYRO_COLUMNS,
)

CALIBRATION_FILES = (
    "imu_20261213_121101.csv",
    "imu_20261213_121355.csv",
    "imu_20261213_121713.csv",
    "imu_20261213_122001.csv",
    "imu_20261213_122425.csv",
    "imu_20261213_122803.csv",
)


def load_recording(path):
    """Load and validate the structure and numeric values of one CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"Recording not found: {path}")

    samples = []
    sequences = []
    timestamps = []
    accuracies = []

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {path.name}")

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in reader.fieldnames
        ]
        if missing:
            raise ValueError(
                f"{path.name}: missing columns: {missing}"
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                sequence = int(row["packet_sequence"])
                timestamp_ns = int(row["gyroscope_timestamp_ns"])
                accuracy = int(row["gyroscope_accuracy"])

                values = [
                    float(row[column])
                    for column in GYRO_COLUMNS
                ]

                received_at = datetime.fromisoformat(
                    row["received_at_utc"]
                )

            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(
                    f"{path.name}, row {row_number}: {error}"
                ) from error

            if not all(math.isfinite(value) for value in values):
                raise ValueError(
                    f"{path.name}, row {row_number}: "
                    "non-finite gyro value"
                )

            samples.append(values)
            sequences.append(sequence)
            timestamps.append(timestamp_ns)
            accuracies.append(accuracy)

    if len(samples) < 2:
        raise ValueError(f"{path.name}: insufficient samples")

    if any(b <= a for a, b in zip(sequences, sequences[1:])):
        raise ValueError(
            f"{path.name}: packet sequences are not strictly increasing"
        )

    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError(
            f"{path.name}: gyro timestamps are not strictly increasing"
        )

    gaps = sum(
        (b - a - 1)
        for a, b in zip(sequences, sequences[1:])
        if b - a > 1
    )

    duration_seconds = (
        timestamps[-1] - timestamps[0]
    ) / 1_000_000_000

    if duration_seconds <= 0:
        raise ValueError(f"{path.name}: invalid recording duration")

    axes = {
        axis: [sample[index] for sample in samples]
        for index, axis in enumerate(("x", "y", "z"))
    }

    axis_stats = {
        axis: {
            "mean_rad_s": statistics.fmean(values),
            "std_dev_rad_s": statistics.stdev(values),
            "min_rad_s": min(values),
            "max_rad_s": max(values),
        }
        for axis, values in axes.items()
    }

    return {
        "file": path.name,
        "sample_count": len(samples),
        "duration_seconds": duration_seconds,
        "sampling_rate_hz": (
            (len(samples) - 1) / duration_seconds
        ),
        "sequence_start": sequences[0],
        "sequence_end": sequences[-1],
        "sequence_gaps": gaps,
        "accuracy_values": sorted(set(accuracies)),
        "all_accuracy_3": all(value == 3 for value in accuracies),
        "axes": axes,
        "axis_statistics": axis_stats,
    }


def pooled_axis_values(recordings, axis):
    return [
        value
        for recording in recordings
        for value in recording["axes"][axis]
    ]


def summarize_pooled(recordings):
    result = {}

    for axis in ("x", "y", "z"):
        values = pooled_axis_values(recordings, axis)

        result[axis] = {
            "mean_rad_s": statistics.fmean(values),
            "std_dev_rad_s": statistics.stdev(values),
            "sample_count": len(values),
        }

    return result


def main():
    print("Gyroscope stationary-bias validation")
    print("=" * 48)

    calibration_recordings = [
        load_recording(CALIBRATION_DIR / filename)
        for filename in CALIBRATION_FILES
    ]

    validation_recording = load_recording(VALIDATION_FILE)

    calibration_summary = summarize_pooled(
        calibration_recordings
    )

    validation_summary = summarize_pooled(
        [validation_recording]
    )

    comparisons = {}

    for axis in ("x", "y", "z"):
        calibration_bias = calibration_summary[axis]["mean_rad_s"]
        validation_bias = validation_summary[axis]["mean_rad_s"]

        comparisons[axis] = {
            "calibration_bias_rad_s": calibration_bias,
            "independent_validation_bias_rad_s": validation_bias,
            "absolute_difference_rad_s": abs(
                calibration_bias - validation_bias
            ),
            "difference_rad_s": (
                validation_bias - calibration_bias
            ),
        }

    calibration_quality = all(
        recording["sequence_gaps"] == 0
        and recording["all_accuracy_3"]
        for recording in calibration_recordings
    )

    validation_quality = (
        validation_recording["sequence_gaps"] == 0
        and validation_recording["all_accuracy_3"]
    )

    report = {
        "report_type": "stationary_gyroscope_bias_validation",
        "units": "rad/s",
        "calibration_recordings": [
            {
                key: value
                for key, value in recording.items()
                if key != "axes"
            }
            for recording in calibration_recordings
        ],
        "independent_validation_recording": {
            key: value
            for key, value in validation_recording.items()
            if key != "axes"
        },
        "pooled_calibration_statistics": calibration_summary,
        "independent_validation_statistics": validation_summary,
        "bias_comparison": comparisons,
        "quality_checks": {
            "calibration_recordings_have_no_sequence_gaps": (
                all(
                    recording["sequence_gaps"] == 0
                    for recording in calibration_recordings
                )
            ),
            "calibration_recordings_all_accuracy_3": (
                all(
                    recording["all_accuracy_3"]
                    for recording in calibration_recordings
                )
            ),
            "validation_has_no_sequence_gaps": (
                validation_recording["sequence_gaps"] == 0
            ),
            "validation_all_accuracy_3": (
                validation_recording["all_accuracy_3"]
            ),
            "calibration_input_quality_pass": calibration_quality,
            "validation_input_quality_pass": validation_quality,
        },
        "interpretation": (
            "Statistical comparison only. Bias consistency must be "
            "reviewed before accepting calibration coefficients. "
            "No automatic acceptance threshold is applied."
        ),
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    REPORT_FILE.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nPooled calibration bias:")
    for axis, values in calibration_summary.items():
        print(
            f"  {axis.upper()}: "
            f"{values['mean_rad_s']:+.9f} rad/s"
        )

    print("\nIndependent validation bias:")
    for axis, values in validation_summary.items():
        print(
            f"  {axis.upper()}: "
            f"{values['mean_rad_s']:+.9f} rad/s"
        )

    print("\nAbsolute differences:")
    for axis, values in comparisons.items():
        print(
            f"  {axis.upper()}: "
            f"{values['absolute_difference_rad_s']:.9f} rad/s"
        )

    print("\nQuality checks:")
    for name, passed in report["quality_checks"].items():
        print(f"  {name}: {'PASS' if passed else 'FAIL'}")

    print(f"\nReport saved to: {REPORT_FILE}")

    if not calibration_quality or not validation_quality:
        print("\nWARNING: Input quality checks require investigation.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
