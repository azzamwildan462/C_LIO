# Tutorial: Rotation-Only Alignment (Apply Just the Heading/Tilt Correction to an Existing Map)

Sometimes you don't want the full FlexCloud georeferencing pipeline (rigid
alignment + translation to GNSS coordinates + non-rigid rubber-sheet
correction) — you just want to fix your **existing** map's orientation so
it's rotationally aligned with true GNSS heading, while keeping the map in
its own local coordinate frame (no translation, no warping).

This works by reusing FlexCloud's Umeyama alignment step (the same rigid
fit `flexcloud-georeferencing` uses internally), extracting **just the
rotation matrix** from it, and applying that rotation — and only the
rotation — to your existing PCD map.

Prerequisite: you've already run through
[`GEOREFERENCING.md`](GEOREFERENCING.md) at least once for this
mapping run (mapping session done, C_LIO's FlexCloud export exists, FlexCloud
itself is built). This tutorial picks up right after step 4 there.

---

## Fast path: one script

Once you have `poses_keyframes.txt` + `positions_interpolated.txt` (step 1
below — i.e. `keyframe_interpolation` has been run at least once for this
export), steps 2-5 collapse into one command:

```bash
/home/ubuntu/c_lia/src/C_LIO/scripts/flexcloud/rotate_and_uncompress.sh \
  ~/.ros/flexcloud/georef_out \
  /path/to/your_map_corrected.pcd \
  [--yaw-only] [--no-uncompressed]
```

It computes the rotation, builds the PCD tools if needed, rotates the map,
and writes an uncompressed copy — producing
`<map>_rotation_aligned.pcd` and `<map>_rotation_aligned_uncompressed.pcd`
next to your input map. `--yaw-only` uses just the heading component
(recommended if `compute_rotation.py` warns about large pitch/roll — see
step 2 below). The manual step-by-step breakdown below is for when you want
to inspect/tweak an intermediate result (e.g. hand-edit the rotation matrix,
or reuse an already-computed one).

---

## 1. Get the paired trajectory/GNSS points

Run `keyframe_interpolation` (step 2 of the normal pipeline) if you haven't
already — this produces the exact point pairs the rotation is computed
from:

```bash
source /home/ubuntu/c_lia/install/setup.bash
ros2 run flexcloud keyframe_interpolation \
  ~/.ros/flexcloud/gnss_reference.txt \
  ~/.ros/flexcloud/poses_GLIM.txt \
  ~/.ros/flexcloud/georef_out/ \
  --origin <LAT> <LON> <ALT>   # from ~/.ros/flexcloud/README_export.txt
```

(If you already ran `./georeferencing.sh` / `run_georeferencing_test.sh`
successfully, this step is already done — `~/.ros/flexcloud/georef_out/`
already has `poses_keyframes.txt` and `positions_interpolated.txt`.)

---

## 2. Compute the rotation matrix

```bash
python3 /home/ubuntu/c_lia/src/C_LIO/scripts/flexcloud/compute_rotation.py \
  ~/.ros/flexcloud/georef_out
```

This replicates FlexCloud's `Eigen::umeyama(..., scaling=false)` alignment
in Python (numpy/Kabsch), using the same paired points FlexCloud itself
uses. It prints:

- An **RMSE cross-check** — should match FlexCloud's own printed "Aligned"
  RMSE (from `--evaluation`) almost exactly. If it doesn't, something's
  off (mismatched input files) — don't trust the rotation.
- The **3x3 rotation matrix** (map frame → GNSS-aligned orientation).
- **yaw / pitch / roll** in degrees, and the equivalent quaternion.
- A warning if pitch/roll look unexpectedly large (>5°) — a properly
  gravity-aligned LiDAR-inertial map usually only needs a **yaw**
  correction; large pitch/roll often means the Umeyama fit is noisy
  (few points, local SLAM drift on part of the route) rather than a real
  tilt in your map. Sanity-check against what you know about the run
  before trusting a big pitch/roll number.
- Writes the matrix (row-major, 9 numbers) to
  `~/.ros/flexcloud/georef_out/rotation_only_matrix.txt`.

### Only want the yaw (heading) correction, not pitch/roll?

Build a yaw-only rotation matrix from the printed yaw angle instead of
using the full 3x3 matrix:

```bash
python3 - << 'EOF'
import numpy as np
yaw_deg = -35.959   # from compute_rotation.py's output
yaw = np.radians(yaw_deg)
R = np.array([
    [np.cos(yaw), -np.sin(yaw), 0],
    [np.sin(yaw),  np.cos(yaw), 0],
    [0,             0,          1],
])
np.savetxt("/home/ubuntu/.ros/flexcloud/georef_out/rotation_only_matrix_yaw_only.txt", R, fmt="%.10f")
EOF
```
Then use that file in step 4 below instead of the full-rotation one.

---

## 3. Build the PCD rotation tool (one-time)

```bash
/home/ubuntu/c_lia/src/C_LIO/scripts/flexcloud/build_pcd_tools.sh
```

Compiles `pcd_rotate` and `pcd_uncompress` (plain PCL, no ROS/colcon
build needed) into `scripts/flexcloud/`.

- **`pcd_rotate`** loads a PCD generically (`pcl::PCLPointCloud2`, so
  every field is preserved — intensity, t, time, timestamp, whatever your
  map has), applies `p' = R * p` to the x/y/z fields **only**, about the
  **origin** `(0,0,0)` — i.e. rotate in place, no translation. Everything
  else in the file (other fields, point count, header) is untouched.
- **`pcd_uncompress`** just re-saves a `binary_compressed` PCD as plain
  `binary` (see step 5).

---

## 4. Apply the rotation to your existing map

```bash
/home/ubuntu/c_lia/src/C_LIO/scripts/flexcloud/pcd_rotate \
  /path/to/your_map_corrected.pcd \
  /path/to/your_map_corrected_rotation_aligned.pcd \
  ~/.ros/flexcloud/georef_out/rotation_only_matrix.txt
```

Output is `binary_compressed` PCD with all fields intact, same point
count as the input. The tool prints the rotation matrix it used and the
loaded point/field counts — check the point count matches your source
map exactly, as a basic sanity check that you rotated the map the
rotation was actually computed from (a mismatched map will still "work"
numerically but the rotation won't correspond to that map's actual
orientation).

**Important:** the rotation matrix is only valid for the SLAM run it was
computed from (same trajectory / same GPS data). Re-run steps 1–2 for
every new mapping session before rotating that session's map.

---

## 5. (Optional) Uncompressed PCD

```bash
/home/ubuntu/c_lia/src/C_LIO/scripts/flexcloud/pcd_uncompress \
  /path/to/your_map_corrected_rotation_aligned.pcd \
  /path/to/your_map_corrected_rotation_aligned_uncompressed.pcd
```

---

## Quick reference — full rotation-only workflow in one go

```bash
source /home/ubuntu/c_lia/install/setup.bash
S=/home/ubuntu/c_lia/src/C_LIO/scripts/flexcloud
MAP=/path/to/your_map_corrected.pcd   # your existing map

# 1-2. paired points + rotation (skip keyframe_interpolation if georef_out/
#      already has poses_keyframes.txt + positions_interpolated.txt)
ros2 run flexcloud keyframe_interpolation ~/.ros/flexcloud/gnss_reference.txt \
  ~/.ros/flexcloud/poses_GLIM.txt ~/.ros/flexcloud/georef_out/ --origin <LAT> <LON> <ALT>
python3 "$S/compute_rotation.py" ~/.ros/flexcloud/georef_out

# 3. build tools (one-time)
"$S/build_pcd_tools.sh"

# 4. rotate the existing map
"$S/pcd_rotate" "$MAP" "${MAP%.pcd}_rotation_aligned.pcd" \
  ~/.ros/flexcloud/georef_out/rotation_only_matrix.txt

# 5. uncompressed, if needed
"$S/pcd_uncompress" "${MAP%.pcd}_rotation_aligned.pcd" \
  "${MAP%.pcd}_rotation_aligned_uncompressed.pcd"
```
