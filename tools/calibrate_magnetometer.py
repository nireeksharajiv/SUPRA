#!/usr/bin/env python3
r"""Fit a 3-D hard/soft-iron magnetometer calibration from a rotation CSV.

Usage (from the SUPRA project root, PowerShell):
    python .\tools\calibrate_magnetometer.py
    python .\tools\calibrate_magnetometer.py --input .\data\calibration\imu\magnetometer_rotation.csv
    python .\tools\calibrate_magnetometer.py --output .\data\calibration\imu\test.json

Model and correction (all values in microtesla, uT):
    corrected = soft_iron_matrix @ (raw_mag - hard_iron_bias)

    hard_iron_bias    b  (3,)   centre of the fitted ellipsoid
    soft_iron_matrix  W  (3,3)  symmetric positive definite; maps the ellipsoid
                                onto a sphere

Method (v2):
  1. Linear least-squares sphere fit  |x|^2 = 2 b.x + d  -> starting centre.
  2. Geometric (magnitude-residual) ellipsoid fit with scipy least_squares:
         minimise  sum_i ( sqrt((x_i - b)^T M (x_i - b)) - 1 )^2
     over b and M = L L^T (L lower-triangular), so M is positive definite by
     construction.  The residual is the relative error of each corrected
     magnitude, which is the quantity a heading algorithm cares about.
  3. W = M^(1/2) (symmetric square root) maps the ellipsoid to the unit
     sphere.  Scale convention: W is then divided by det(W)^(1/3), so
     det(W) = 1.  The correction removes the ellipsoid's distortion but keeps
     its volume, so the corrected magnitude equals the geometric mean of the
     fitted semi-axes, in uT, instead of an arbitrary 1.

Why v1 was replaced: v1 fitted an unconstrained algebraic quadric
(x^T Q x + l^T x = 1).  It (a) normalised the result to a UNIT sphere, so the
corrected magnitude was ~1 "uT" by construction, and (b) minimised algebraic
rather than magnitude error; on this dataset it returned a hard-iron offset of
about 7.8 uT and a corrected spread (CV 10.95 %) worse than applying no
correction at all (CV 3.15 %).

No samples are filtered by value.  Rows whose magnetometer fields are missing,
unparseable or non-finite cannot be used and are counted and reported.

Acceptance checks are listed in CHECKS below; the calibration is marked
accepted only if every check passes.  The numeric limits are project
heuristics (stated as such in the JSON), not derived from a requirement.
An existing output file is copied to a timestamped backup before writing.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

SCRIPT_VERSION = "tools/calibrate_magnetometer.py v2"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "calibration" / "imu" / "magnetometer_rotation.csv"
DEFAULT_OUTPUT = ROOT / "data" / "calibration" / "imu" / "magnetometer_calibration.json"
AXES = ("mag_x", "mag_y", "mag_z")
GYRO = ("gyro_x", "gyro_y", "gyro_z")

MIN_SAMPLES = 500
CV_FOLDS = 5                     # contiguous time blocks for cross-validation
FIB_BINS = 100                   # near-equal-area direction bins on the sphere
FIB_MIN_SAMPLES = 5
STILL_GYRO_RAD_S = 0.3           # "slow rotation" samples used for the noise estimate

# Acceptance limits (project heuristics; see "basis" text written to the JSON)
CHECKS = {
    "min_valid_samples": MIN_SAMPLES,
    "octants_covered_min": 8,
    "direction_bins_covered_min": 90,
    "soft_iron_axis_ratio_max": 1.5,
    "corrected_cv_percent_max": 2.0,
    "corrected_p95_abs_residual_percent_max": 4.0,
    "residual_to_noise_ratio_max": 3.0,
    "cross_validation_bias_spread_uT_max": 1.0,
}


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------

def load_samples(path: Path):
    """Return (mag (N,3), gyro (N,3) or None, accuracy (N,) or None, report dict)."""
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {path}")
    mags, gyros, accs = [], [], []
    rejected = {"unparseable": 0, "non_finite": 0}
    rejected_lines = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing = [c for c in AXES if c not in fields]
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")
        has_gyro = all(c in fields for c in GYRO)
        has_acc = "magnetometer_accuracy" in fields
        total = 0
        for line_no, row in enumerate(reader, start=2):
            total += 1
            try:
                v = [float(row[c]) for c in AXES]
            except (TypeError, ValueError):
                rejected["unparseable"] += 1
                rejected_lines.append(line_no)
                continue
            if not all(math.isfinite(a) for a in v):
                rejected["non_finite"] += 1
                rejected_lines.append(line_no)
                continue
            mags.append(v)
            if has_gyro:
                try:
                    g = [float(row[c]) for c in GYRO]
                    gyros.append(g if all(math.isfinite(a) for a in g) else [math.nan] * 3)
                except (TypeError, ValueError):
                    gyros.append([math.nan] * 3)
            if has_acc:
                try:
                    accs.append(float(row["magnetometer_accuracy"]))
                except (TypeError, ValueError):
                    accs.append(math.nan)
    mag = np.asarray(mags, dtype=float).reshape(-1, 3)
    report = {
        "rows_read": total,
        "rows_used": int(len(mag)),
        "rows_rejected": rejected,
        "rejected_line_numbers_first_20": rejected_lines[:20],
        "filtering": "none by value; only rows with missing, unparseable or non-finite "
                     "mag_x/mag_y/mag_z are excluded",
    }
    if len(mag) < MIN_SAMPLES:
        raise ValueError(f"Only {len(mag)} valid magnetometer samples; need at least {MIN_SAMPLES}.")
    if np.any(np.std(mag, axis=0) < 1.0):
        raise ValueError("Less than 1 uT of variation on at least one axis: the phone was not "
                         "rotated through enough orientations.")
    gyro = np.asarray(gyros, dtype=float) if has_gyro else None
    acc = np.asarray(accs, dtype=float) if has_acc else None
    return mag, gyro, acc, report


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

def fit_sphere(x):
    """Linear least squares |x|^2 = 2 b.x + d.  Returns (centre, radius)."""
    D = np.column_stack((2.0 * x, np.ones(len(x))))
    sol, *_ = np.linalg.lstsq(D, np.einsum("ij,ij->i", x, x), rcond=None)
    b = sol[:3]
    r2 = sol[3] + b @ b
    if not np.isfinite(r2) or r2 <= 0:
        raise ValueError("Sphere fit failed (non-positive radius).")
    return b, float(np.sqrt(r2))


def _unpack(p):
    L = np.zeros((3, 3))
    L[np.tril_indices(3)] = p[3:]
    return p[:3], L @ L.T


def fit_ellipsoid(x):
    """Geometric ellipsoid fit.  Returns a dict with bias, W (det 1), M, diagnostics."""
    b0, r0 = fit_sphere(x)
    L0 = np.eye(3) / r0
    p0 = np.r_[b0, L0[np.tril_indices(3)]]

    def resid(p):
        b, M = _unpack(p)
        d = x - b
        q = np.einsum("ij,jk,ik->i", d, M, d)
        return np.sqrt(np.maximum(q, 0.0)) - 1.0

    sol = least_squares(resid, p0, method="lm", x_scale="jac")
    if not sol.success or not np.all(np.isfinite(sol.x)):
        raise ValueError(f"Ellipsoid fit did not converge: {sol.message}")
    b, M = _unpack(sol.x)
    M = 0.5 * (M + M.T)
    eig_M, V = np.linalg.eigh(M)
    if np.any(eig_M <= 0) or not np.all(np.isfinite(eig_M)):
        raise ValueError("Fitted quadratic form is not positive definite.")
    W_unit = (V * np.sqrt(eig_M)) @ V.T          # ellipsoid -> unit sphere
    W = W_unit / np.cbrt(np.linalg.det(W_unit))  # det(W) = 1: keep volume (uT scale)
    semi_axes = 1.0 / np.sqrt(eig_M)
    return {
        "bias": b, "W": W, "M": M, "eig_M": eig_M, "semi_axes_uT": semi_axes,
        "sphere_start": {"centre_uT": b0.tolist(), "radius_uT": r0},
        "optimizer": {"status": int(sol.status), "message": str(sol.message), "nfev": int(sol.nfev),
                      "cost": float(sol.cost)},
    }


def apply(x, bias, W):
    return (x - bias) @ W.T


def magnitude_stats(v):
    r = np.linalg.norm(v, axis=1)
    mean = float(r.mean())
    sd = float(r.std(ddof=1))
    return {"mean_uT": mean, "std_uT": sd, "cv_percent": 100.0 * sd / mean,
            "p95_abs_residual_percent": float(np.percentile(np.abs(r - mean) / mean * 100.0, 95)),
            "min_uT": float(r.min()), "max_uT": float(r.max())}


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------

def fibonacci_directions(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack((np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)))


def coverage(centred):
    u = centred / np.linalg.norm(centred, axis=1)[:, None]
    octants = {tuple(s) for s in (u >= 0).astype(int)}
    labels = np.argmax(u @ fibonacci_directions(FIB_BINS).T, axis=1)
    counts = np.bincount(labels, minlength=FIB_BINS)
    return {"octants_covered": len(octants), "octants_total": 8,
            "direction_bins_covered": int((counts >= FIB_MIN_SAMPLES).sum()),
            "direction_bins_total": FIB_BINS,
            "direction_bins_empty": int((counts == 0).sum()),
            "direction_bin_rule": f"{FIB_BINS} near-equal-area bins; covered = at least "
                                  f"{FIB_MIN_SAMPLES} samples"}


def noise_estimate(raw, gyro):
    """Sample-to-sample noise of |B| from consecutive samples while rotating slowly."""
    r = np.linalg.norm(raw, axis=1)
    if gyro is not None and np.isfinite(gyro).all():
        slow = np.linalg.norm(gyro, axis=1) < STILL_GYRO_RAD_S
        pair = slow[1:] & slow[:-1]
        basis = f"consecutive samples with |gyro| < {STILL_GYRO_RAD_S} rad/s"
    else:
        pair = np.ones(len(r) - 1, bool)
        basis = "all consecutive samples (no gyro columns; overestimates noise)"
    d = np.diff(r)[pair]
    if d.size < 30:
        return None, basis, int(d.size)
    return float(d.std(ddof=1) / np.sqrt(2.0)), basis, int(d.size)


def cross_validate(x, k=CV_FOLDS):
    """Fit on k-1 contiguous time blocks, evaluate on the held-out block."""
    blocks = np.array_split(np.arange(len(x)), k)
    folds = []
    for i, test in enumerate(blocks):
        train = np.concatenate([blocks[j] for j in range(k) if j != i])
        f = fit_ellipsoid(x[train])
        folds.append({"fold": i, "test_samples": int(len(test)),
                      "bias_uT": f["bias"].tolist(),
                      "test_cv_corrected_percent": magnitude_stats(apply(x[test], f["bias"], f["W"]))["cv_percent"],
                      "test_cv_uncorrected_percent": magnitude_stats(x[test])["cv_percent"]})
    biases = np.array([f["bias_uT"] for f in folds])
    return {"folds": folds,
            "bias_spread_uT": np.ptp(biases, axis=0).tolist(),
            "mean_test_cv_corrected_percent": float(np.mean([f["test_cv_corrected_percent"] for f in folds])),
            "mean_test_cv_uncorrected_percent": float(np.mean([f["test_cv_uncorrected_percent"] for f in folds]))}


def lag_autocorr(e, lag):
    return float(np.corrcoef(e[:-lag], e[lag:])[0, 1]) if len(e) > lag + 2 else None


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def _display_path(path: Path) -> str:
    """Path relative to the project root when inside it (portable across machines)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def run(input_path: Path):
    raw, gyro, acc, load_report = load_samples(input_path)
    fit = fit_ellipsoid(raw)
    b, W = fit["bias"], fit["W"]
    corrected = apply(raw, b, W)
    raw_stats = magnitude_stats(raw)               # no correction at all
    cor_stats = magnitude_stats(corrected)
    cov = coverage(raw - b)
    noise_sd, noise_basis, noise_pairs = noise_estimate(raw, gyro)
    r = np.linalg.norm(corrected, axis=1)
    e = r - r.mean()
    eig_W = np.linalg.eigvalsh(W)
    cv = cross_validate(raw)

    ratio = (cor_stats["std_uT"] / noise_sd) if noise_sd else None
    checks = [
        ("enough_valid_samples", load_report["rows_used"] >= CHECKS["min_valid_samples"],
         f"{load_report['rows_used']} >= {CHECKS['min_valid_samples']}"),
        ("quadratic_form_positive_definite", bool(np.all(fit["eig_M"] > 0)),
         "all eigenvalues of M > 0"),
        ("all_octants_covered", cov["octants_covered"] >= CHECKS["octants_covered_min"],
         f"{cov['octants_covered']}/8"),
        ("direction_bins_covered", cov["direction_bins_covered"] >= CHECKS["direction_bins_covered_min"],
         f"{cov['direction_bins_covered']}/{FIB_BINS} >= {CHECKS['direction_bins_covered_min']}"),
        ("soft_iron_axis_ratio", float(eig_W.max() / eig_W.min()) <= CHECKS["soft_iron_axis_ratio_max"],
         f"{eig_W.max() / eig_W.min():.4f} <= {CHECKS['soft_iron_axis_ratio_max']}"),
        ("correction_improves_spread", cor_stats["cv_percent"] < raw_stats["cv_percent"],
         f"corrected CV {cor_stats['cv_percent']:.2f}% < uncorrected {raw_stats['cv_percent']:.2f}%"),
        ("corrected_cv", cor_stats["cv_percent"] <= CHECKS["corrected_cv_percent_max"],
         f"{cor_stats['cv_percent']:.2f}% <= {CHECKS['corrected_cv_percent_max']}%"),
        ("corrected_p95_residual",
         cor_stats["p95_abs_residual_percent"] <= CHECKS["corrected_p95_abs_residual_percent_max"],
         f"{cor_stats['p95_abs_residual_percent']:.2f}% <= {CHECKS['corrected_p95_abs_residual_percent_max']}%"),
        ("residual_explained_by_sensor_noise",
         ratio is not None and ratio <= CHECKS["residual_to_noise_ratio_max"],
         f"residual sd / noise sd = {ratio:.2f} <= {CHECKS['residual_to_noise_ratio_max']}"
         if ratio is not None else "noise could not be estimated"),
        ("cross_validation_bias_stable",
         max(cv["bias_spread_uT"]) <= CHECKS["cross_validation_bias_spread_uT_max"],
         f"max spread {max(cv['bias_spread_uT']):.3f} uT <= {CHECKS['cross_validation_bias_spread_uT_max']}"),
        ("cross_validation_improves_held_out",
         cv["mean_test_cv_corrected_percent"] < cv["mean_test_cv_uncorrected_percent"],
         f"held-out CV {cv['mean_test_cv_corrected_percent']:.2f}% < "
         f"{cv['mean_test_cv_uncorrected_percent']:.2f}% uncorrected"),
    ]
    failed = [name for name, ok, _ in checks if not ok]
    accepted = not failed

    result = {
        "calibration_type": "magnetometer_hard_iron_and_soft_iron_ellipsoid",
        "script": SCRIPT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "units": {"input": "microtesla", "hard_iron_bias": "microtesla",
                  "soft_iron_matrix": "dimensionless", "corrected_field_magnitude": "microtesla"},
        "source_file": _display_path(input_path),
        "sample_count": load_report["rows_used"],
        "input_report": load_report,
        "magnetometer_accuracy_counts": (
            {str(int(k)) if np.isfinite(k) else "nan": int(v)
             for k, v in zip(*np.unique(acc, return_counts=True))} if acc is not None else None),
        "hard_iron_bias_uT": {"x": float(b[0]), "y": float(b[1]), "z": float(b[2])},
        "soft_iron_matrix": W.tolist(),
        "correction": "corrected = soft_iron_matrix @ (raw_mag - hard_iron_bias)",
        "method": "linear sphere fit for the start, then geometric magnitude-residual ellipsoid fit "
                  "(scipy.optimize.least_squares, method lm) with M = L L^T positive definite; "
                  "soft_iron_matrix = symmetric sqrt(M) scaled to det = 1",
        "scale_convention": "det(soft_iron_matrix) = 1: volume-preserving; corrected magnitude = "
                            "geometric mean of the fitted semi-axes. Not tied to a reference field.",
        "ellipsoid": {
            "quadratic_form_M_per_uT2": fit["M"].tolist(),
            "eigenvalues_M_per_uT2": fit["eig_M"].tolist(),
            "condition_number_M": float(fit["eig_M"].max() / fit["eig_M"].min()),
            "semi_axes_uT": fit["semi_axes_uT"].tolist(),
            "soft_iron_eigenvalues": eig_W.tolist(),
            "soft_iron_condition_number": float(eig_W.max() / eig_W.min()),
            "sphere_start": fit["sphere_start"],
            "optimizer": fit["optimizer"],
        },
        "fit_metrics": {
            "corrected_field_magnitude_mean_uT": cor_stats["mean_uT"],
            "corrected_field_magnitude_std_uT": cor_stats["std_uT"],
            "corrected_field_magnitude_cv_percent": cor_stats["cv_percent"],
            "absolute_residual_95th_percent": cor_stats["p95_abs_residual_percent"],
            "corrected_field_magnitude_min_uT": cor_stats["min_uT"],
            "corrected_field_magnitude_max_uT": cor_stats["max_uT"],
            "uncorrected_field_magnitude": raw_stats,
            "directional_octants_covered": cov["octants_covered"],
            "directional_octants_total": 8,
            "coverage": cov,
            "sample_noise_sd_uT": noise_sd,
            "sample_noise_basis": f"{noise_basis}; {noise_pairs} pairs",
            "residual_to_noise_ratio": ratio,
            "residual_autocorrelation": {"lag_1": lag_autocorr(e, 1), "lag_10": lag_autocorr(e, 10),
                                         "lag_50": lag_autocorr(e, 50)},
        },
        "cross_validation": cv,
        "acceptance_checks": [{"name": n, "pass": bool(ok), "detail": d} for n, ok, d in checks],
        "acceptance_limits": CHECKS,
        "acceptance_basis": "Limits are project heuristics, not derived from a requirement. "
                            "corrected_cv 2% ~ 0.8 uT at 40 uT; residual_to_noise compares the "
                            "remaining spread with the sensor's own sample-to-sample noise.",
        "failed_checks": failed,
        "quality_status": "PASS" if accepted else "FAIL",
        "status": "accepted_pending_independent_validation" if accepted else "not_accepted",
        "limitations": [
            "Fit quality on the calibration data is not independent validation.",
            "Calibration is specific to this phone, its case/mount and its magnetic environment.",
            "Scale is relative (det = 1); absolute field accuracy needs a reference field value.",
            "If the app records Android's calibrated TYPE_MAGNETIC_FIELD, the OS may already "
            "remove hard iron and may change its own calibration during a recording.",
        ],
    }
    return result


def write_output(result, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if output.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = output.with_name(f"{output.stem}.backup_{stamp}{output.suffix}")
        k = 1
        while backup.exists():
            backup = output.with_name(f"{output.stem}.backup_{stamp}_{k}{output.suffix}")
            k += 1
        shutil.copy2(output, backup)
    tmp = output.with_name(output.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(output)
    return backup


def main(argv=None):
    parser = argparse.ArgumentParser(description="Hard/soft-iron magnetometer calibration (v2).")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.input.resolve() == args.output.resolve():
        print("ERROR: --output must not be the input CSV")
        return 2
    try:
        result = run(args.input)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2
    backup = write_output(result, args.output)

    fm, el, cv = result["fit_metrics"], result["ellipsoid"], result["cross_validation"]
    b = result["hard_iron_bias_uT"]
    rep = result["input_report"]
    print(f"Input: {rep['rows_used']} of {rep['rows_read']} rows used; rejected {rep['rows_rejected']}")
    print(f"Hard-iron bias (uT): X={b['x']:+.4f}, Y={b['y']:+.4f}, Z={b['z']:+.4f}")
    print("Soft-iron correction matrix (det = 1):")
    for row in result["soft_iron_matrix"]:
        print("  [" + ", ".join(f"{v:+.6f}" for v in row) + "]")
    print("Ellipsoid eigenvalues of M (1/uT^2): " + ", ".join(f"{v:.6e}" for v in el["eigenvalues_M_per_uT2"]))
    print(f"  condition number of M {el['condition_number_M']:.4f}; semi-axes (uT) "
          + ", ".join(f"{v:.3f}" for v in el["semi_axes_uT"]))
    u = fm["uncorrected_field_magnitude"]
    print(f"Uncorrected |B|: mean={u['mean_uT']:.3f} uT, std={u['std_uT']:.3f} uT, CV={u['cv_percent']:.2f}%, "
          f"p95 residual={u['p95_abs_residual_percent']:.2f}%")
    print(f"Corrected   |B|: mean={fm['corrected_field_magnitude_mean_uT']:.3f} uT, "
          f"std={fm['corrected_field_magnitude_std_uT']:.3f} uT, "
          f"CV={fm['corrected_field_magnitude_cv_percent']:.2f}%, "
          f"p95 residual={fm['absolute_residual_95th_percent']:.2f}%")
    c = fm["coverage"]
    print(f"Coverage: octants {c['octants_covered']}/8, direction bins {c['direction_bins_covered']}/"
          f"{c['direction_bins_total']} (empty {c['direction_bins_empty']})")
    ns = fm["sample_noise_sd_uT"]
    print(f"Sample noise {ns:.3f} uT; residual/noise {fm['residual_to_noise_ratio']:.2f}; residual "
          f"autocorrelation lag 1/10/50 = " + ", ".join(
              f"{v:.2f}" for v in fm["residual_autocorrelation"].values()) if ns else
          "Sample noise could not be estimated")
    print(f"Cross-validation ({CV_FOLDS} time blocks): bias spread (uT) "
          + ", ".join(f"{v:.3f}" for v in cv["bias_spread_uT"])
          + f"; held-out CV {cv['mean_test_cv_corrected_percent']:.2f}% corrected vs "
            f"{cv['mean_test_cv_uncorrected_percent']:.2f}% uncorrected")
    print("Acceptance checks:")
    for ch in result["acceptance_checks"]:
        print(f"  {'PASS' if ch['pass'] else 'FAIL'}  {ch['name']}: {ch['detail']}")
    if backup:
        print(f"Previous output backed up to: {backup}")
    print(f"Saved: {args.output}")
    print(f"Quality status: {result['quality_status']} ({result['status']})")
    if result["failed_checks"]:
        print("Do NOT use these coefficients as a validated calibration.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
