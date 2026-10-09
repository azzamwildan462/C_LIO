#!/usr/bin/env bash
#
# run_georeferencing_test.sh — end-to-end test of C_LIO -> FlexCloud
# georeferencing, using the files C_LIO auto-exports next to its corrected
# map/kfdb (poses_GLIM.txt, gnss_reference.txt, README_export.txt).
#
# Usage:
#   ./run_georeferencing_test.sh <flexcloud_export_dir> \
#       [--pcd <path/to/map_corrected.pcd>] \
#       [--origin LAT LON ALT] \
#       [--out-dir <output_dir>] \
#       [--stddev-threshold METERS] \
#       [--skip-validate] [--skip-sanitize] [--skip-uncompress] [--margin SECONDS]
#
# --stddev-threshold: passed straight to flexcloud-keyframe-interpolation.
#   FlexCloud drops any GNSS point whose horizontal stddev exceeds this
#   (default inside FlexCloud itself is 0.25m — fine for RTK, but way too
#   tight for a consumer-grade GPS with several meters of noise, which would
#   silently end up with ZERO control points and a hard failure). Raise this
#   to match your GPS's real accuracy, e.g. --stddev-threshold 5.0.
#
# <flexcloud_export_dir> is the "flexcloud/" directory C_LIO writes next to
# its map (i.e. sibling of c_lio_map_corrected.pcd), containing
# poses_GLIM.txt / gnss_reference.txt / README_export.txt.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

EXPORT_DIR=""
PCD_PATH=""
ORIGIN=()
OUT_DIR=""
SKIP_VALIDATE=0
SKIP_SANITIZE=0
SKIP_UNCOMPRESS=0
STDDEV_THRESHOLD=""
MARGIN=""

usage() {
  grep '^#' "$0" | sed -e 's/^#//' -e '1d'
  exit 1
}

if [[ $# -lt 1 ]]; then
  usage
fi

EXPORT_DIR="$1"; shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pcd)
      PCD_PATH="$2"; shift 2 ;;
    --origin)
      ORIGIN=("$2" "$3" "$4"); shift 4 ;;
    --out-dir)
      OUT_DIR="$2"; shift 2 ;;
    --skip-validate)
      SKIP_VALIDATE=1; shift ;;
    --skip-sanitize)
      SKIP_SANITIZE=1; shift ;;
    --skip-uncompress)
      SKIP_UNCOMPRESS=1; shift ;;
    --stddev-threshold)
      STDDEV_THRESHOLD="$2"; shift 2 ;;
    --margin)
      MARGIN="$2"; shift 2 ;;
    -h|--help)
      usage ;;
    *)
      echo "Unknown argument: $1" >&2
      usage ;;
  esac
done

if [[ ! -d "$EXPORT_DIR" ]]; then
  echo "[ERROR] export dir not found: $EXPORT_DIR" >&2
  exit 1
fi

POSES_FILE="$EXPORT_DIR/poses_GLIM.txt"
GNSS_FILE="$EXPORT_DIR/gnss_reference.txt"
README_FILE="$EXPORT_DIR/README_export.txt"

for f in "$POSES_FILE" "$GNSS_FILE"; do
  if [[ ! -f "$f" ]]; then
    echo "[ERROR] required file missing: $f" >&2
    exit 1
  fi
done

OUT_DIR="${OUT_DIR:-$EXPORT_DIR/georef_out}"
mkdir -p "$OUT_DIR"

# --- Step 0: sanitize (drop NaN GNSS rows, trim poses to GNSS-covered time
# range) — fixes the two known data-quality issues that make
# keyframe_interpolation hard-exit. Uses the SAME --stddev-threshold that
# will be passed to keyframe_interpolation below, so the coverage trim
# matches what FlexCloud will actually use (defaults to FlexCloud's own
# default of 0.25m if not given). Idempotent — safe to re-run.
SANITIZE_STDDEV="${STDDEV_THRESHOLD:-0.25}"
if [[ "$SKIP_SANITIZE" -eq 0 ]]; then
  echo "==> [0/4] Sanitizing export (NaN rows, GPS-coverage trim)..."
  SANITIZE_ARGS=("$EXPORT_DIR" --stddev-threshold "$SANITIZE_STDDEV")
  if [[ -n "$MARGIN" ]]; then
    SANITIZE_ARGS+=(--margin "$MARGIN")
  fi
  python3 "$SCRIPT_DIR/sanitize_flexcloud_export.py" "${SANITIZE_ARGS[@]}"
else
  echo "==> [0/4] Skipping sanitize (--skip-sanitize)"
fi

# --- Step 1: validate ---
if [[ "$SKIP_VALIDATE" -eq 0 ]]; then
  echo "==> [1/4] Validating export files..."
  python3 "$SCRIPT_DIR/validate_flexcloud_export.py" "$EXPORT_DIR" --out "$OUT_DIR/validation_plot.png"
else
  echo "==> [1/4] Skipping validation (--skip-validate)"
fi

# --- Step 2: auto-fill --origin from README_export.txt if not given ---
if [[ ${#ORIGIN[@]} -eq 0 && -f "$README_FILE" ]]; then
  ORIGIN_LINE="$(grep -oP '(?<=--origin LAT LON ALT\): ).*' "$README_FILE" || true)"
  if [[ -n "$ORIGIN_LINE" ]]; then
    read -r -a ORIGIN <<< "$ORIGIN_LINE"
    echo "==> Auto-detected --origin from README_export.txt: ${ORIGIN[*]}"
  fi
fi

if [[ ${#ORIGIN[@]} -ne 3 ]]; then
  echo "[ERROR] no --origin given and could not auto-detect one from $README_FILE" >&2
  echo "        pass --origin LAT LON ALT explicitly" >&2
  exit 1
fi

# --- Step 3: FlexCloud pipeline ---
# The flexcloud-* dashed commands only exist when FlexCloud is pip-installed
# as a wheel. A colcon/ament_cmake build (this workspace) installs plain
# `keyframe_interpolation` / `georeferencing` executables under
# lib/flexcloud/, run via `ros2 run flexcloud <name>` instead.
if command -v flexcloud-keyframe-interpolation >/dev/null 2>&1; then
  KFI_CMD=(flexcloud-keyframe-interpolation)
  GEOREF_CMD=(flexcloud-georeferencing)
else
  KFI_CMD=(ros2 run flexcloud keyframe_interpolation)
  GEOREF_CMD=(ros2 run flexcloud georeferencing)
fi

KFI_ARGS=("$GNSS_FILE" "$POSES_FILE" "$OUT_DIR/" --origin "${ORIGIN[0]}" "${ORIGIN[1]}" "${ORIGIN[2]}")
if [[ -n "$STDDEV_THRESHOLD" ]]; then
  KFI_ARGS+=(--stddev-threshold "$STDDEV_THRESHOLD")
fi

echo "==> [2/4] Running keyframe_interpolation..."
"${KFI_CMD[@]}" "${KFI_ARGS[@]}"

# NOTE: no --origin here — positions_interpolated.txt (written by
# keyframe_interpolation above) is already projected to local Cartesian/ENU.
# Passing --origin again would re-interpret those meter values as lat/lon
# degrees and silently produce garbage.
GEOREF_ARGS=(
  "$OUT_DIR/positions_interpolated.txt"
  "$OUT_DIR/poses_keyframes.txt"
  --evaluation
)
if [[ -n "$PCD_PATH" ]]; then
  GEOREF_ARGS+=(--pcd "$PCD_PATH")
fi

echo "==> [3/4] Running georeferencing..."
"${GEOREF_CMD[@]}" "${GEOREF_ARGS[@]}" | tee "$OUT_DIR/georeferencing_log.txt"

# FlexCloud's georeferencing writes georef_<name>.pcd next to the INPUT
# --pcd path (see Georeferencing::save_map() in georeferencing.cpp), not
# into $OUT_DIR.
GEOREF_PCD=""
if [[ -n "$PCD_PATH" ]]; then
  PCD_DIR="$(cd "$(dirname "$PCD_PATH")" && pwd)"
  GEOREF_PCD="$PCD_DIR/georef_$(basename "$PCD_PATH")"
fi

# --- Step 4: uncompressed copy of the georeferenced map ---
GEOREF_PCD_UNCOMPRESSED=""
if [[ "$SKIP_UNCOMPRESS" -eq 0 && -n "$GEOREF_PCD" ]]; then
  if [[ -f "$GEOREF_PCD" ]]; then
    if [[ ! -x "$SCRIPT_DIR/pcd_uncompress" || "$SCRIPT_DIR/pcd_uncompress.cpp" -nt "$SCRIPT_DIR/pcd_uncompress" ]]; then
      echo "==> [4/4] Building pcd_uncompress..."
      "$SCRIPT_DIR/build_pcd_tools.sh"
    fi
    GEOREF_PCD_UNCOMPRESSED="${GEOREF_PCD%.pcd}_uncompressed.pcd"
    echo "==> [4/4] Writing uncompressed copy -> $GEOREF_PCD_UNCOMPRESSED"
    "$SCRIPT_DIR/pcd_uncompress" "$GEOREF_PCD" "$GEOREF_PCD_UNCOMPRESSED"
  else
    echo "==> [4/4] Skipping uncompress: $GEOREF_PCD not found (was --pcd given?)"
  fi
else
  echo "==> [4/4] Skipping uncompressed copy (--skip-uncompress or no --pcd)"
fi

echo
echo "==> Done. Output in: $OUT_DIR"
if [[ -n "$GEOREF_PCD" ]]; then
  echo "    georeferenced map:              $GEOREF_PCD"
fi
if [[ -n "$GEOREF_PCD_UNCOMPRESSED" ]]; then
  echo "    georeferenced map (uncompressed): $GEOREF_PCD_UNCOMPRESSED"
fi
if [[ -n "$PCD_PATH" ]]; then
  echo "    effective config:               $PCD_DIR/georeferencing.yaml"
fi
echo "    evaluation log:                 $OUT_DIR/georeferencing_log.txt"
