#!/usr/bin/env bash
#
# rotate_and_uncompress.sh — one-shot rotation-only alignment: compute the
# Umeyama rotation (map -> GNSS-aligned orientation) from a FlexCloud
# keyframe_interpolation run, apply it to an existing map (rotate about the
# origin, no translation/rubber-sheet), and also produce an uncompressed
# copy. Orchestrates compute_rotation.py + build_pcd_tools.sh + pcd_rotate +
# pcd_uncompress — see ROTATION_ALIGNMENT.md for what each step does and why.
#
# Usage:
#   ./rotate_and_uncompress.sh <georef_out_dir> <map.pcd> [--yaw-only] [--no-uncompressed]
#
# <georef_out_dir>  output dir of `keyframe_interpolation` — must already
#                    contain poses_keyframes.txt + positions_interpolated.txt
#                    (e.g. ~/.ros/flexcloud/georef_out, same dir
#                    run_georeferencing_test.sh uses)
# <map.pcd>          the EXISTING map to rotate (must be the same SLAM run
#                    the rotation was computed from — point count is
#                    printed so you can sanity-check it matches)
#
# --yaw-only          use only the yaw (heading) component of the computed
#                    rotation, not the full 3x3 matrix (pitch/roll dropped).
#                    Recommended if compute_rotation.py warned about large
#                    pitch/roll for a gravity-aligned map.
# --no-uncompressed   skip producing the extra uncompressed copy.
#
# Output, next to <map.pcd>:
#   <stem>_rotation_aligned.pcd                 (binary_compressed)
#   <stem>_rotation_aligned_uncompressed.pcd    (binary, unless --no-uncompressed)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 2 ]]; then
  grep '^#' "$0" | sed -e 's/^#//' -e '1d'
  exit 1
fi

GEOREF_OUT_DIR="$1"; shift
MAP_PATH="$1"; shift

YAW_ONLY=0
MAKE_UNCOMPRESSED=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --yaw-only) YAW_ONLY=1; shift ;;
    --no-uncompressed) MAKE_UNCOMPRESSED=0; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ ! -f "$GEOREF_OUT_DIR/poses_keyframes.txt" || ! -f "$GEOREF_OUT_DIR/positions_interpolated.txt" ]]; then
  echo "[ERROR] $GEOREF_OUT_DIR must contain poses_keyframes.txt + positions_interpolated.txt" >&2
  echo "        (run 'ros2 run flexcloud keyframe_interpolation ...' first — see ROTATION_ALIGNMENT.md)" >&2
  exit 1
fi
if [[ ! -f "$MAP_PATH" ]]; then
  echo "[ERROR] map not found: $MAP_PATH" >&2
  exit 1
fi

# --- Step 1: compute rotation ---
echo "==> [1/4] Computing rotation from Umeyama alignment..."
python3 "$SCRIPT_DIR/compute_rotation.py" "$GEOREF_OUT_DIR"

MATRIX_FILE="$GEOREF_OUT_DIR/rotation_only_matrix.txt"

if [[ "$YAW_ONLY" -eq 1 ]]; then
  echo "==> Reducing to yaw-only rotation (--yaw-only)"
  YAW_DEG="$(python3 -c "
import numpy as np
R = np.loadtxt('$MATRIX_FILE')
print(np.degrees(np.arctan2(R[1,0], R[0,0])))
")"
  MATRIX_FILE="$GEOREF_OUT_DIR/rotation_only_matrix_yaw_only.txt"
  python3 -c "
import numpy as np
yaw = np.radians($YAW_DEG)
R = np.array([
    [np.cos(yaw), -np.sin(yaw), 0],
    [np.sin(yaw),  np.cos(yaw), 0],
    [0,             0,          1],
])
np.savetxt('$MATRIX_FILE', R, fmt='%.10f')
"
  echo "    yaw=${YAW_DEG} deg -> $MATRIX_FILE"
fi

# --- Step 2: build the PCD tools (skip if already built and up to date) ---
if [[ ! -x "$SCRIPT_DIR/pcd_rotate" || ! -x "$SCRIPT_DIR/pcd_uncompress" \
      || "$SCRIPT_DIR/pcd_rotate.cpp" -nt "$SCRIPT_DIR/pcd_rotate" \
      || "$SCRIPT_DIR/pcd_uncompress.cpp" -nt "$SCRIPT_DIR/pcd_uncompress" ]]; then
  echo "==> [2/4] Building pcd_rotate / pcd_uncompress..."
  "$SCRIPT_DIR/build_pcd_tools.sh"
else
  echo "==> [2/4] pcd_rotate / pcd_uncompress already built, skipping"
fi

# --- Step 3: rotate the map ---
STEM="${MAP_PATH%.pcd}"
ROTATED="${STEM}_rotation_aligned.pcd"
echo "==> [3/4] Rotating $MAP_PATH -> $ROTATED"
"$SCRIPT_DIR/pcd_rotate" "$MAP_PATH" "$ROTATED" "$MATRIX_FILE"

# --- Step 4: uncompressed copy ---
if [[ "$MAKE_UNCOMPRESSED" -eq 1 ]]; then
  UNCOMPRESSED="${STEM}_rotation_aligned_uncompressed.pcd"
  echo "==> [4/4] Writing uncompressed copy -> $UNCOMPRESSED"
  "$SCRIPT_DIR/pcd_uncompress" "$ROTATED" "$UNCOMPRESSED"
else
  echo "==> [4/4] Skipping uncompressed copy (--no-uncompressed)"
fi

echo
echo "==> Done."
echo "    rotated (compressed):   $ROTATED"
if [[ "$MAKE_UNCOMPRESSED" -eq 1 ]]; then
  echo "    rotated (uncompressed): $UNCOMPRESSED"
fi
