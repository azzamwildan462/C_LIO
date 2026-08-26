#!/usr/bin/env bash
# Compile the small PCL-based PCD helper tools (pcd_rotate, pcd_uncompress)
# used by the rotation-alignment workflow. One-time; outputs next to this
# script.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for name in pcd_rotate pcd_uncompress; do
  echo "==> building $name"
  g++ -O2 -std=c++17 "$SCRIPT_DIR/$name.cpp" -o "$SCRIPT_DIR/$name" \
    $(pkg-config --cflags --libs pcl_io-1.12)
done
echo "==> done: $SCRIPT_DIR/pcd_rotate, $SCRIPT_DIR/pcd_uncompress"
