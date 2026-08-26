#!/usr/bin/env python3
"""
validate_flexcloud_export.py — sanity-check C_LIO's FlexCloud export files
before spending time running the actual FlexCloud pipeline on them.

Checks:
  - poses_GLIM.txt / gnss_reference.txt exist and are non-empty
  - timestamps are monotonically increasing (both files)
  - no NaN/Inf values
  - quaternions in poses_GLIM.txt are (approximately) unit norm
  - time-range overlap between the trajectory and the GNSS reference

Also renders a quick-look PNG comparing the SLAM trajectory (local XY, as
exported) against the raw GNSS fixes (converted to a *rough* local ENU via a
simple equirectangular projection around the first fix — this is only for
eyeballing shape/scale, NOT the precision projection FlexCloud itself does
via GeographicLib).

Usage:
  ./validate_flexcloud_export.py <flexcloud_export_dir> [--out plot.png]

Exit code is non-zero if any fatal check fails (usable in scripts/CI).
"""
import argparse
import math
import os
import sys

FATAL = []
WARN = []


def fatal(msg):
    FATAL.append(msg)
    print(f"[FATAL] {msg}", file=sys.stderr)


def warn(msg):
    WARN.append(msg)
    print(f"[WARN]  {msg}", file=sys.stderr)


def load_poses(path):
    """poses_GLIM.txt: stamp x y z qx qy qz qw"""
    rows = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 8:
                fatal(f"{path}:{lineno}: expected 8 columns, got {len(parts)}")
                continue
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                fatal(f"{path}:{lineno}: non-numeric value")
                continue
            rows.append(vals)
    return rows


def load_gnss(path):
    """gnss_reference.txt: stamp lat lon alt x_stddev y_stddev z_stddev"""
    rows = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 7:
                fatal(f"{path}:{lineno}: expected 7 columns, got {len(parts)}")
                continue
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                fatal(f"{path}:{lineno}: non-numeric value")
                continue
            rows.append(vals)
    return rows


def check_monotonic_time(rows, label):
    stamps = [r[0] for r in rows]
    for i in range(1, len(stamps)):
        if stamps[i] < stamps[i - 1]:
            fatal(f"{label}: timestamp decreases at row {i} "
                  f"({stamps[i - 1]:.6f} -> {stamps[i]:.6f})")
            return
    if stamps and stamps[-1] == stamps[0]:
        warn(f"{label}: all timestamps identical — check units/precision")


def check_finite(rows, label):
    for i, r in enumerate(rows):
        for v in r:
            if math.isnan(v) or math.isinf(v):
                fatal(f"{label}: NaN/Inf at row {i}")
                return


def check_quaternion_norm(rows, label, tol=0.02):
    bad = 0
    for r in rows:
        qx, qy, qz, qw = r[4], r[5], r[6], r[7]
        n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if abs(n - 1.0) > tol:
            bad += 1
    if bad:
        frac = bad / max(len(rows), 1)
        (fatal if frac > 0.5 else warn)(
            f"{label}: {bad}/{len(rows)} quaternions not unit-norm (tol={tol})")


def report_stddev(gnss):
    if not gnss:
        return
    h = sorted(math.sqrt(r[4] ** 2 + r[5] ** 2) for r in gnss)
    n = len(h)
    median = h[n // 2]
    p90 = h[int(n * 0.9)]
    print(f"[INFO]  GNSS horizontal stddev: min={h[0]:.2f}m median={median:.2f}m "
          f"p90={p90:.2f}m max={h[-1]:.2f}m")
    if median > 0.25:
        print(f"[WARN]  FlexCloud's own default --stddev-threshold is 0.25m — most of your "
              f"points (median {median:.2f}m) would be dropped as control points unless you "
              f"pass a looser --stddev-threshold (e.g. >= {p90:.2f}m) to "
              f"flexcloud-keyframe-interpolation", file=sys.stderr)
        WARN.append("GNSS stddev exceeds FlexCloud's default drop threshold")


def check_time_overlap(poses, gnss):
    if not poses or not gnss:
        return
    p_lo, p_hi = poses[0][0], poses[-1][0]
    g_lo, g_hi = gnss[0][0], gnss[-1][0]
    lo = max(p_lo, g_lo)
    hi = min(p_hi, g_hi)
    overlap = max(0.0, hi - lo)
    p_span = max(p_hi - p_lo, 1e-9)
    frac = overlap / p_span
    print(f"[INFO]  trajectory span: {p_span:.1f}s, GNSS/trajectory time overlap: "
          f"{overlap:.1f}s ({100 * frac:.1f}%)")
    if frac < 0.5:
        warn(f"GNSS coverage is only {100 * frac:.1f}% of the trajectory duration — "
             f"georeferencing quality may suffer outside the covered span")


def rough_enu(lat, lon, alt, lat0, lon0, alt0):
    """Coarse equirectangular projection for a quick-look plot only."""
    R = 6378137.0
    x = math.radians(lon - lon0) * R * math.cos(math.radians(lat0))
    y = math.radians(lat - lat0) * R
    z = alt - alt0
    return x, y, z


def make_plot(poses, gnss, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        warn("matplotlib not available — skipping plot")
        return

    fig, ax = plt.subplots(figsize=(8, 8))

    if poses:
        px = [r[1] for r in poses]
        py = [r[2] for r in poses]
        ax.plot(px, py, "-", color="tab:blue", linewidth=1.5, label="SLAM trajectory (poses_GLIM.txt)")
        ax.plot(px[0], py[0], "o", color="tab:blue", markersize=6)

    if gnss:
        lat0, lon0, alt0 = gnss[0][1], gnss[0][2], gnss[0][3]
        gx, gy = [], []
        for r in gnss:
            x, y, _ = rough_enu(r[1], r[2], r[3], lat0, lon0, alt0)
            gx.append(x)
            gy.append(y)
        ax.plot(gx, gy, ".", color="tab:orange", markersize=3,
                label="GNSS fixes (rough local ENU, sanity-check only)")

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("SLAM trajectory vs. raw GNSS — quick-look sanity check\n"
                 "(NOT the precision alignment FlexCloud computes)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"[INFO]  wrote plot: {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export_dir", help="directory containing poses_GLIM.txt / gnss_reference.txt")
    ap.add_argument("--out", default=None, help="output PNG path (default: <export_dir>/validation_plot.png)")
    args = ap.parse_args()

    poses_path = os.path.join(args.export_dir, "poses_GLIM.txt")
    gnss_path = os.path.join(args.export_dir, "gnss_reference.txt")
    out_path = args.out or os.path.join(args.export_dir, "validation_plot.png")

    if not os.path.isfile(poses_path):
        fatal(f"missing {poses_path}")
        sys.exit(2)
    poses = load_poses(poses_path)
    if not poses:
        fatal(f"{poses_path} has no valid rows")

    gnss = []
    if not os.path.isfile(gnss_path):
        warn(f"missing {gnss_path} — georeferencing needs this file, "
             f"but trajectory-only checks will still run")
    else:
        gnss = load_gnss(gnss_path)
        if not gnss:
            fatal(f"{gnss_path} has no valid rows")

    if poses:
        check_finite(poses, "poses_GLIM.txt")
        check_monotonic_time(poses, "poses_GLIM.txt")
        check_quaternion_norm(poses, "poses_GLIM.txt")
    if gnss:
        check_finite(gnss, "gnss_reference.txt")
        check_monotonic_time(gnss, "gnss_reference.txt")
    if poses and gnss:
        check_time_overlap(poses, gnss)
    if gnss:
        report_stddev(gnss)

    make_plot(poses, gnss, out_path)

    print(f"\n[SUMMARY] poses={len(poses)} gnss={len(gnss)} "
          f"fatal={len(FATAL)} warnings={len(WARN)}")
    if FATAL:
        print("[RESULT] FAILED — fix the issues above before running FlexCloud", file=sys.stderr)
        sys.exit(1)
    print("[RESULT] OK — export looks consistent")
    sys.exit(0)


if __name__ == "__main__":
    main()
