
import csv
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = ROOT / "data" / "calibration" / "imu"
VALIDATION_DIR = ROOT / "data" / "validation" / "imu"
CALIBRATION_FILE = CALIBRATION_DIR / "accelerometer_calibration.json"
REPORT_FILE = VALIDATION_DIR / "accelerometer_validation_report.json"

AXES = ("x", "y", "z")

RECORDINGS = [
    {
        "filename": "heldout_45deg_imu_20261213_195140.csv",
        "expected_angle_deg": 45.0,
    },
    {
        "filename": "heldout_30deg_imu_20261213_221010.csv",
        "expected_angle_deg": 30.0,
    },
    {
        "filename": "heldout_60deg_imu_20261213_222135.csv",
        "expected_angle_deg": 60.0,
    },
]

ANGLE_TOLERANCE_DEG = 3.0


def load_calibration():
    with CALIBRATION_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    coefficients = {}

    for axis in AXES:
        entry = data["calibration"][axis]
        bias = float(entry["bias_m_s2"])
        scale = float(entry["scale_factor"])

        if not math.isfinite(bias) or not math.isfinite(scale):
            raise ValueError(f"Invalid coefficient for {axis}")

        if scale <= 0:
            raise ValueError(f"Non-positive scale factor for {axis}")

        coefficients[axis] = {
            "bias": bias,
            "scale": scale,
        }

    gravity = float(data["gravity_reference_m_s2"])

    if not math.isfinite(gravity) or gravity <= 0:
        raise ValueError("Invalid gravity reference")

    return coefficients, gravity


def load_recording(path):
    required = {
        "packet_sequence",
        "acc_x",
        "acc_y",
        "acc_z",
    }

    samples = []

    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        reader = csv.DictReader(f)

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required columns in {path.name}")

        for row in reader:
            sample = {
                "sequence": int(row["packet_sequence"]),
                "x": float(row["acc_x"]),
                "y": float(row["acc_y"]),
                "z": float(row["acc_z"]),
            }

            if not all(math.isfinite(sample[a]) for a in AXES):
                raise ValueError(f"Non-finite sample in {path.name}")

            samples.append(sample)

    if len(samples) < 2:
        raise ValueError(f"Insufficient samples in {path.name}")

    return samples


def analyze_recording(recording, coefficients, gravity):
    filename = recording["filename"]
    path = VALIDATION_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    samples = load_recording(path)
    sequences = [s["sequence"] for s in samples]

    gaps = sum(
        b != a + 1
        for a, b in zip(sequences, sequences[1:])
    )

    duplicates_or_reversals = sum(
        b <= a
        for a, b in zip(sequences, sequences[1:])
    )

    corrected = []

    for sample in samples:
        values = {
            axis: (
                sample[axis] - coefficients[axis]["bias"]
            ) * coefficients[axis]["scale"]
            for axis in AXES
        }

        magnitude = math.sqrt(
            sum(values[axis] ** 2 for axis in AXES)
        )

        corrected.append({
            **values,
            "magnitude": magnitude,
        })

    means = {
        axis: statistics.mean(s[axis] for s in corrected)
        for axis in AXES
    }

    stds = {
        axis: statistics.stdev(s[axis] for s in corrected)
        for axis in AXES
    }

    mean_sample_magnitude = statistics.mean(
        s["magnitude"] for s in corrected
    )

    mean_vector_magnitude = math.sqrt(
        sum(means[axis] ** 2 for axis in AXES)
    )

    yz_angle = math.degrees(
        math.atan2(abs(means["y"]), abs(means["z"]))
    )

    expected_angle = recording["expected_angle_deg"]
    angle_error = yz_angle - expected_angle

    sequence_pass = (
        gaps == 0
        and duplicates_or_reversals == 0
    )

    angle_pass = abs(angle_error) <= ANGLE_TOLERANCE_DEG

    return {
        "filename": filename,
        "expected_angle_deg": expected_angle,
        "samples": len(samples),
        "sequence_start": sequences[0],
        "sequence_end": sequences[-1],
        "sequence_gaps": gaps,
        "duplicates_or_reversals": duplicates_or_reversals,
        "sequence_pass": sequence_pass,
        "corrected_mean_m_s2": means,
        "corrected_std_m_s2": stds,
        "mean_vector_magnitude_m_s2": mean_vector_magnitude,
        "mean_sample_magnitude_m_s2": mean_sample_magnitude,
        "magnitude_error_m_s2": mean_sample_magnitude - gravity,
        "measured_yz_angle_deg": yz_angle,
        "angle_error_deg": angle_error,
        "angle_pass": angle_pass,
        "overall_pass": sequence_pass and angle_pass,
    }


def main():
    print("CONSOLIDATED HELD-OUT ACCELEROMETER VALIDATION")
    print("=" * 60)

    coefficients, gravity = load_calibration()

    print(f"Gravity reference: {gravity:.6f} m/s^2")
    print("\nExisting calibration coefficients:")

    for axis in AXES:
        c = coefficients[axis]
        print(
            f"{axis.upper()}: bias={c['bias']:+.9f}, "
            f"scale={c['scale']:.9f}"
        )

    results = []

    for recording in RECORDINGS:
        result = analyze_recording(
            recording,
            coefficients,
            gravity,
        )

        results.append(result)

        print(f"\n--- {result['expected_angle_deg']:.0f} DEGREE TEST ---")
        print(f"File: {result['filename']}")
        print(f"Samples: {result['samples']}")
        print(f"Sequence gaps: {result['sequence_gaps']}")
        print(
            "Duplicates/reversals: "
            f"{result['duplicates_or_reversals']}"
        )

        for axis in AXES:
            print(
                f"{axis.upper()}: "
                f"{result['corrected_mean_m_s2'][axis]:+.6f} "
                f"m/s^2 "
                f"(std={result['corrected_std_m_s2'][axis]:.6f})"
            )

        print(
            "Mean sample magnitude: "
            f"{result['mean_sample_magnitude_m_s2']:.6f} m/s^2"
        )

        print(
            "Magnitude error: "
            f"{result['magnitude_error_m_s2']:+.6f} m/s^2"
        )

        print(
            f"Measured Y-Z angle: "
            f"{result['measured_yz_angle_deg']:.3f} degrees"
        )

        print(
            f"Angle deviation: "
            f"{result['angle_error_deg']:+.3f} degrees"
        )

        print(
            f"Sequence integrity: "
            f"{'PASS' if result['sequence_pass'] else 'FAIL'}"
        )

        print(
            f"Angle consistency: "
            f"{'PASS' if result['angle_pass'] else 'FAIL'}"
        )

    all_pass = all(r["overall_pass"] for r in results)

    report = {
        "report_type": "held_out_accelerometer_validation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_file": str(CALIBRATION_FILE.relative_to(ROOT)),
        "gravity_reference_m_s2": gravity,
        "calibration_coefficients": coefficients,
        "angle_tolerance_deg": ANGLE_TOLERANCE_DEG,
        "recordings": results,
        "all_recordings_pass": all_pass,
        "limitations": [
            "Only three held-out orientations were evaluated.",
            "Angle checks assume tilt occurs in the Y-Z plane.",
            "Physical angle uncertainty affects orientation conclusions.",
            "Gravity magnitude differences can include local gravity effects.",
            "This is engineering validation, not formal calibration certification.",
        ],
        "files_modified_by_validation": [],
    }

    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    with REPORT_FILE.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 60)
    print("CONSOLIDATED SUMMARY")
    print(f"Recordings: {len(results)}")
    print(
        "Passed: "
        f"{sum(r['overall_pass'] for r in results)}"
        f"/{len(results)}"
    )
    print(
        f"Overall result: {'PASS' if all_pass else 'REVIEW REQUIRED'}"
    )
    print(f"Saved report: {REPORT_FILE}")

    print("\nNo calibration coefficients or source recordings were modified.")


if __name__ == "__main__":
    main()
