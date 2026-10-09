#!/usr/bin/env python3
"""
sanitize_flexcloud_export.py — fix the two known data-quality issues in
C_LIO's FlexCloud export (see GEOREFERENCING.md) before handing it to
FlexCloud, so `keyframe_interpolation` doesn't hard-exit on them:

  1. NaN lat/lon/alt rows in gnss_reference.txt (GPS driver/bag glitches
     with a "valid" fix status but garbage coordinates).
  2. GPS-coverage gap: poses_GLIM.txt keyframes outside the time range
     actually bracketed by *surviving* GNSS points need trimming, or
     `keyframe_interpolation` exits with "Not enough Pos frames provided
     for smallest/before/after the LiDAR frame with timestamp ...".
     Critically, "surviving" here means points that pass FlexCloud's own
     --stddev-threshold filter (default 0.25m) — a point can look present
     in gnss_reference.txt but still get silently dropped by FlexCloud
     itself, so the coverage check must apply the same filter FlexCloud
     will apply, not just look at the raw file.

Idempotent: always re-derives poses_GLIM.txt / gnss_reference.txt from
untouched backups (poses_GLIM_raw_full.txt / gnss_reference_raw_with_nan.txt,
created on first run), so re-running with a different --stddev-threshold
or --margin doesn't cumulatively shrink the files.

Usage:
  ./sanitize_flexcloud_export.py <flexcloud_export_dir> [--stddev-threshold 0.25] [--margin 1.0]

Run this BEFORE keyframe_interpolation — with the SAME --stddev-threshold
you'll pass to it, so the coverage trim matches what FlexCloud will
actually use.
"""
import argparse
import math
import os
import sys


def load_lines(path):
    with open(path) as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def is_finite(x):
    return not (math.isnan(x) or math.isinf(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export_dir", help="dir with poses_GLIM.txt + gnss_reference.txt")
    ap.add_argument("--stddev-threshold", type=float, default=0.25,
                    help="must match what you'll pass to keyframe_interpolation "
                         "(FlexCloud's own default is 0.25m)")
    ap.add_argument("--margin", type=float, default=1.0,
                    help="seconds of extra margin to trim beyond the 2nd/2nd-to-last "
                         "surviving GNSS point (default 1.0s)")
    args = ap.parse_args()

    poses_path = os.path.join(args.export_dir, "poses_GLIM.txt")
    gnss_path = os.path.join(args.export_dir, "gnss_reference.txt")
    poses_backup = os.path.join(args.export_dir, "poses_GLIM_raw_full.txt")
    gnss_backup = os.path.join(args.export_dir, "gnss_reference_raw_with_nan.txt")

    if not os.path.isfile(poses_path):
        print(f"[ERROR] missing {poses_path}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(gnss_path) and not os.path.isfile(gnss_backup):
        print(f"[ERROR] missing {gnss_path}", file=sys.stderr)
        sys.exit(1)

    # Staleness check: C_LIO rewrites README_export.txt on every fresh
    # export (autosave/service/shutdown) and this script never touches it,
    # so its mtime marks "the export generation currently on disk". If a
    # backup predates that, it's from an OLDER export (e.g. a previous
    # mapping run) and must NOT be reused — re-derive it from the current
    # live file instead. Without this check, re-running against a NEW
    # export while an OLD backup still exists on disk would silently
    # overwrite today's real data with yesterday's stale backup.
    readme_path = os.path.join(args.export_dir, "README_export.txt")
    readme_mtime = os.path.getmtime(readme_path) if os.path.isfile(readme_path) else None

    def refresh_backup_if_stale(live_path, backup_path, label):
        if not os.path.isfile(backup_path):
            with open(live_path) as src, open(backup_path, "w") as dst:
                dst.write(src.read())
            print(f"[INFO] backed up {live_path} -> {backup_path}")
            return
        if readme_mtime is not None and os.path.getmtime(backup_path) < readme_mtime:
            print(f"[WARN] {backup_path} predates the current export "
                  f"(README_export.txt) — it's from an older run. "
                  f"Re-deriving it from the current {live_path} instead "
                  f"of reusing the stale backup.")
            with open(live_path) as src, open(backup_path, "w") as dst:
                dst.write(src.read())

    refresh_backup_if_stale(poses_path, poses_backup, "poses")
    refresh_backup_if_stale(gnss_path, gnss_backup, "gnss")

    poses_raw = load_lines(poses_backup)
    gnss_raw = load_lines(gnss_backup)

    # --- Step 1: drop NaN/Inf gnss rows ---
    gnss_clean = []
    n_nan = 0
    for line in gnss_raw:
        parts = line.split()
        if len(parts) != 7:
            continue
        vals = [float(p) for p in parts]
        if all(is_finite(v) for v in vals):
            gnss_clean.append(vals)
        else:
            n_nan += 1

    if n_nan:
        print(f"[INFO] dropped {n_nan} NaN/Inf row(s) from gnss_reference.txt")

    # --- Step 2: apply FlexCloud's own stddev filter to find SURVIVING points ---
    # (sqrt(x_stddev^2 + y_stddev^2) > threshold -> FlexCloud drops it itself)
    surviving = [v for v in gnss_clean
                if math.sqrt(v[4] ** 2 + v[5] ** 2) <= args.stddev_threshold]
    n_stddev_dropped = len(gnss_clean) - len(surviving)
    print(f"[INFO] gnss_reference.txt: {len(gnss_raw)} raw -> {len(gnss_clean)} finite "
          f"-> {len(surviving)} pass --stddev-threshold {args.stddev_threshold} "
          f"({n_stddev_dropped} would be dropped by FlexCloud itself)")

    if len(surviving) < 2:
        print(f"[ERROR] only {len(surviving)} GNSS point(s) survive "
              f"--stddev-threshold {args.stddev_threshold} — need at least 2. "
              f"Try a looser --stddev-threshold.", file=sys.stderr)
        sys.exit(1)

    surviving.sort(key=lambda v: v[0])

    # --- Step 3: compute the safe pose time range from the 2nd / 2nd-to-last
    #     SURVIVING point (matches keyframe_interpolation's own numFrames=2
    #     requirement on both ends) ---
    lo = surviving[1][0] + args.margin
    hi = surviving[-2][0] - args.margin
    if lo >= hi:
        print(f"[ERROR] not enough GNSS coverage span after margin: "
              f"[{lo:.3f}, {hi:.3f}]", file=sys.stderr)
        sys.exit(1)
    print(f"[INFO] keeping poses with timestamp in [{lo:.3f}, {hi:.3f}]")

    # --- Step 4: trim poses_GLIM.txt to that range ---
    poses_kept = []
    for line in poses_raw:
        parts = line.split()
        if len(parts) != 8:
            continue
        stamp = float(parts[0])
        if lo <= stamp <= hi:
            poses_kept.append(line)

    if len(poses_kept) < 2:
        print(f"[ERROR] only {len(poses_kept)} pose(s) left after trimming — "
              f"check that poses_GLIM.txt and gnss_reference.txt are from the "
              f"same run", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] poses_GLIM.txt: {len(poses_raw)} raw -> {len(poses_kept)} kept "
          f"({len(poses_raw) - len(poses_kept)} trimmed)")

    with open(poses_path, "w") as f:
        f.write("\n".join(poses_kept) + "\n")

    with open(gnss_path, "w") as f:
        for v in gnss_clean:
            f.write(f"{v[0]:.9f} {v[1]:.9f} {v[2]:.9f} {v[3]:.9f} "
                    f"{v[4]:.4f} {v[5]:.4f} {v[6]:.4f}\n")

    print(f"\n[RESULT] OK — poses_GLIM.txt and gnss_reference.txt sanitized in place.")
    print(f"         Originals preserved at {poses_backup} / {gnss_backup}")


if __name__ == "__main__":
    main()
