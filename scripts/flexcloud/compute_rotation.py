#!/usr/bin/env python3
"""
compute_rotation.py — extract the rotation-only component of FlexCloud's
Umeyama alignment (SLAM/map frame -> GNSS-aligned orientation), without
running the full georeferencing (translation + rubber-sheet) pipeline.

Reads the paired, time-matched files written by `keyframe_interpolation`:
  - poses_keyframes.txt        (SLAM keyframe positions, "target")
  - positions_interpolated.txt (GNSS ENU positions, "source")

Replicates FlexCloud's `Umeyama::calcTransform()` (include/flexcloud/umeyama.hpp)
exactly: Eigen::umeyama(src=GNSS, target=SLAM, scaling=false), then inverted,
so the resulting R maps SLAM/map-frame points -> the GNSS-aligned orientation
(same convention FlexCloud uses to transform the PCD map).

Usage:
  ./compute_rotation.py <georef_out_dir> [--out rotation_matrix.txt]

<georef_out_dir> is the output directory keyframe_interpolation wrote to
(e.g. ~/.ros/flexcloud/georef_out — the same dir run_georeferencing_test.sh
uses), containing poses_keyframes.txt and positions_interpolated.txt.
"""
import argparse
import os
import sys
import numpy as np


def kabsch(src, dst):
    """Eigen::umeyama(src, dst, false) equivalent: find R, t minimizing
    sum ||dst_i - (R @ src_i + t)||^2. No scaling."""
    src_c = src.mean(axis=0)
    dst_c = dst.mean(axis=0)
    src0 = src - src_c
    dst0 = dst - dst_c
    H = src0.T @ dst0
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = dst_c - R @ src_c
    return R, t


def quat_from_R(R):
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    else:
        i = np.argmax([R[0, 0], R[1, 1], R[2, 2]])
        if i == 0:
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            qw = (R[2, 1] - R[1, 2]) / S
            qx = 0.25 * S
            qy = (R[0, 1] + R[1, 0]) / S
            qz = (R[0, 2] + R[2, 0]) / S
        elif i == 1:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            qw = (R[0, 2] - R[2, 0]) / S
            qx = (R[0, 1] + R[1, 0]) / S
            qy = 0.25 * S
            qz = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            qw = (R[1, 0] - R[0, 1]) / S
            qx = (R[0, 2] + R[2, 0]) / S
            qy = (R[1, 2] + R[2, 1]) / S
            qz = 0.25 * S
    return qw, qx, qy, qz


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("georef_out_dir",
                    help="dir with poses_keyframes.txt + positions_interpolated.txt "
                         "(output of flexcloud keyframe_interpolation)")
    ap.add_argument("--out", default=None,
                    help="output path for the 3x3 rotation matrix (default: "
                         "<georef_out_dir>/rotation_only_matrix.txt)")
    args = ap.parse_args()

    poses_path = os.path.join(args.georef_out_dir, "poses_keyframes.txt")
    positions_path = os.path.join(args.georef_out_dir, "positions_interpolated.txt")
    out_path = args.out or os.path.join(args.georef_out_dir, "rotation_only_matrix.txt")

    if not os.path.isfile(poses_path) or not os.path.isfile(positions_path):
        print(f"[ERROR] expected both files in {args.georef_out_dir}:\n"
              f"  {poses_path}\n  {positions_path}\n"
              f"(run flexcloud keyframe_interpolation first)", file=sys.stderr)
        sys.exit(1)

    poses = np.loadtxt(poses_path)          # stamp x y z qx qy qz qw (SLAM)
    positions = np.loadtxt(positions_path)  # stamp x y z sx sy sz    (GNSS ENU)

    slam_xyz = poses[:, 1:4]
    gnss_xyz = positions[:, 1:4]
    if slam_xyz.shape != gnss_xyz.shape:
        print(f"[ERROR] point count mismatch: {slam_xyz.shape[0]} poses vs "
              f"{gnss_xyz.shape[0]} positions — files must come from the same "
              f"keyframe_interpolation run", file=sys.stderr)
        sys.exit(1)
    n = slam_xyz.shape[0]
    print(f"{n} paired points")

    # T: GNSS -> SLAM (matches FlexCloud's `trans = Eigen::umeyama(src=GNSS, target=SLAM, false)`)
    R, t = kabsch(gnss_xyz, slam_xyz)
    # trans_ = T.inverse(): SLAM -> GNSS-aligned (matches transform_pcd(), which
    # transforms the PCD — in SLAM/map frame — into the GNSS-aligned frame)
    R_inv = R.T
    t_inv = -R.T @ t

    # Sanity check: should match FlexCloud's own printed "Aligned" RMSE closely.
    aligned = (R_inv @ slam_xyz.T).T + t_inv
    resid = np.linalg.norm(aligned - gnss_xyz, axis=1)
    print(f"RMSE (full transform, cross-check vs FlexCloud's own 'Aligned' row): "
          f"{np.sqrt(np.mean(resid**2)):.4f} m")
    print(f"Mean: {resid.mean():.4f}  Median: {np.median(resid):.4f}  Max: {resid.max():.4f}")

    print("\n--- Rotation-only component: map frame -> GNSS-aligned orientation ---")
    print(R_inv)

    yaw = np.degrees(np.arctan2(R_inv[1, 0], R_inv[0, 0]))
    pitch = np.degrees(np.arctan2(-R_inv[2, 0], np.sqrt(R_inv[2, 1]**2 + R_inv[2, 2]**2)))
    roll = np.degrees(np.arctan2(R_inv[2, 1], R_inv[2, 2]))
    print(f"\nyaw={yaw:.3f} deg  pitch={pitch:.3f} deg  roll={roll:.3f} deg")

    qw, qx, qy, qz = quat_from_R(R_inv)
    print(f"quaternion (w,x,y,z) = {qw:.6f}, {qx:.6f}, {qy:.6f}, {qz:.6f}")

    rot_only = (R_inv @ slam_xyz.T).T
    resid_rot_only = np.linalg.norm(rot_only - gnss_xyz, axis=1)
    print(f"\nRMSE if translation is dropped (rotation-only about origin): "
          f"{np.sqrt(np.mean(resid_rot_only**2)):.4f} m")
    print("(a large number here is expected/fine — rotation-only intentionally keeps")
    print(" the map at its own local origin instead of moving it to GNSS coordinates)")

    if abs(pitch) > 5.0 or abs(roll) > 5.0:
        print(f"\n[WARN] pitch/roll are unexpectedly large ({pitch:.1f}/{roll:.1f} deg) "
              f"for a gravity-aligned LiDAR-inertial map — a properly IMU-aligned map "
              f"usually only needs a yaw correction. This may be noise from the Umeyama "
              f"fit (few points, local SLAM drift) rather than a real tilt. Consider using "
              f"a yaw-only rotation if this looks wrong for your setup.")

    np.savetxt(out_path, R_inv, fmt="%.10f")
    print(f"\nWrote rotation matrix to {out_path}")


if __name__ == "__main__":
    main()
