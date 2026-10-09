# Tutorial: Georeferencing C_LIO Maps with FlexCloud

End-to-end guide: run a mapping session with GPS → C_LIO auto-exports
FlexCloud-compatible files → run FlexCloud → get a georeferenced PCD map.

---

## 0. One-time setup (build everything)

### 0.1 Build C_LIO (already has FlexCloud export support built in)

```bash
cd /home/ubuntu/c_lia
source /opt/ros/*/setup.bash
source install/setup.bash   # needed on top of an existing workspace, else CMake
                             # can't find sibling packages like ndt_omp_ros2
colcon build --packages-select c_lio --symlink-install
```

`--symlink-install` matters here: it makes the helper scripts under
`scripts/flexcloud/` symlinks into the install space, so editing them in
`src/C_LIO/scripts/flexcloud/` takes effect immediately without rebuilding.

### 0.2 Build FlexCloud (one-time; it needed a few local patches to build on
### this ROS 2 Humble + CMake setup)

```bash
cd /home/ubuntu/c_lia
source /opt/ros/*/setup.bash
colcon build --packages-select flexcloud --cmake-args -DCMAKE_POLICY_VERSION_MINIMUM=3.5
```

If this is the *first* build, it will clone `yaml-cpp` and `CLI11` from
GitHub (network required). Patches already applied in this repo to make the
build work (for reference — nothing you need to redo unless FlexCloud is
re-vendored from upstream):

- `src/FlexCloud/CMakeLists.txt` — guarded the `yaml-cpp` `FetchContent`
  behind `if(NOT TARGET yaml-cpp)`, because `rosbag2_storage` already
  provides a system `yaml-cpp` CMake target and vendoring a second one
  under the same name failed to configure.
- `src/FlexCloud/include/flexcloud/rosbag_reader.hpp` — used
  `send_timestamp`, a field that doesn't exist on ROS 2 Humble's
  `rosbag2_storage::SerializedBagMessage` (only `time_stamp` does; newer
  ROS 2 distros split it into send/receive). Switched to `time_stamp`.
- `src/FlexCloud/include/flexcloud/utility.hpp` — the ENU projection
  hardcoded the `egm2008-2_5` geoid model, which isn't installed on this
  machine and needs `geographiclib-get-geoids` (network). Switched to the
  `egm2008-1` model, which already ships at
  `/usr/share/GeographicLib/geoids/` via the system `libgeographic-dev`
  package (higher resolution, strictly more precise).

If you ever see build errors again after pulling upstream FlexCloud
changes, check whether these three issues resurfaced.

---

## 1. Run a mapping session

```bash
cd /home/ubuntu/c_lia
./run.sh
```

Currently `run.sh` runs:
```bash
ros2 launch c_lio c_lio.launch.py imu_topic:=/imu/data pointcloud_topic:=/top_lidar/lidar_points map_mode:=mapping rviz:=true
```

**If you're testing from a rosbag rather than a live sensor, two things
must both be true or GPS association will silently produce zero valid
fixes:**

1. **GPS topic must match what the launch actually subscribes to.**
   `c_lio.launch.py`'s `gps_topic` launch arg defaults to `gps_raw`. If your
   bag/driver publishes GPS on a different topic (e.g. `/gps/fix`), pass it
   explicitly:
   ```bash
   ros2 launch c_lio c_lio.launch.py imu_topic:=/imu/data pointcloud_topic:=/top_lidar/lidar_points gps_topic:=/gps/fix map_mode:=mapping rviz:=true
   ```
   Check with `ros2 topic info <topic> -v` that publisher and subscriber
   counts are both ≥1 and actually match up.

2. **If playing from a bag, it must publish `/clock`.** C_LIO runs with
   `use_sim_time:=true`. `ros2 bag play` does **not** publish `/clock` by
   default — you must pass `--clock`:
   ```bash
   ros2 bag play your_bag.db3 --clock
   ```
   Without it, `this->now()` inside C_LIO never advances in the bag's time
   domain, so GPS buffer timestamps never match LiDAR keyframe timestamps
   and every GPS-to-keyframe association silently fails (0 valid GPS fixes,
   with no error — just an empty `gnss_reference.txt` at the end). Confirm
   with `ros2 topic info /clock -v` that it has ≥1 publisher.

Let mapping run, then stop it (Ctrl+C on both the launch and, if used, the
bag player) when done.

---

## 2. What C_LIO exports automatically

Every time C_LIO saves its corrected map (autosave every
`map/auto_save_interval` seconds — default 30s — and on shutdown), it also
writes FlexCloud input files next to the map, in a `flexcloud/` subfolder:

```
<map dir>/flexcloud/
├── poses_GLIM.txt       # every keyframe: stamp x y z qx qy qz qw
├── gnss_reference.txt   # keyframes with a GPS fix: stamp lat lon alt stddev_x stddev_y stddev_z
└── README_export.txt    # summary + a ready-to-copy --origin value
```

Default map location is `$HOME/.ros/c_lio_map.pcd`, so the export dir is
`$HOME/.ros/flexcloud/`.

**Check `README_export.txt` first** — it tells you how many keyframes got a
valid GPS fix and gives you the `--origin` to use.

### Known data-quality issues — now fixed automatically

`sanitize_flexcloud_export.py` fixes both of the issues below in one shot,
and already runs automatically as step 0 inside `georeferencing.sh` /
`run_georeferencing_test.sh` (below) — you normally don't need to think
about this section at all. It's documented here for when you want to run
it standalone, or understand what it's doing.

```bash
python3 /home/ubuntu/c_lia/src/C_LIO/scripts/flexcloud/sanitize_flexcloud_export.py \
  ~/.ros/flexcloud --stddev-threshold 0.25
```

**Use the SAME `--stddev-threshold` here as you'll pass to
`keyframe_interpolation`/`georeferencing.sh`** — the coverage-trim below
depends on it (see why in the second bullet). Idempotent: safe to re-run,
including with a different threshold — it always re-derives from untouched
backups (`poses_GLIM_raw_full.txt` / `gnss_reference_raw_with_nan.txt`,
created next to the live files on first run), never from its own previous
output.

- **NaN GPS fixes.** Some GPS drivers/bags emit a "valid" fix status with
  NaN lat/lon (warmup glitches). C_LIO's export already filters these out
  at write time (see `flexcloud_export.cc`) — this is only relevant for an
  export written by an older binary. `sanitize_flexcloud_export.py` drops
  any remaining NaN/Inf rows from `gnss_reference.txt`.

- **GPS cold-start gap.** GPS often takes tens of seconds to get a fix
  after the run starts, while LiDAR/IMU keyframes start immediately.
  `keyframe_interpolation` needs at least 2 GNSS samples *before* the
  earliest keyframe (and after the latest) to interpolate — if not, it
  hard-exits with `Not enough Pos frames provided for smallest/before/after
  the LiDAR frame...`. The script trims `poses_GLIM.txt` to the time range
  actually bracketed by GNSS.

  **Gotcha that bit us once:** the coverage check must use GNSS points that
  *survive FlexCloud's own `--stddev-threshold` filter*, not just any line
  present in `gnss_reference.txt` — a point can be sitting right there in
  the file and still get silently dropped by FlexCloud itself (see next
  bullet), shrinking the real usable range further inward than a naive
  "2nd line in the file" trim would assume. Trimming against the raw file
  instead of the post-stddev-filter set reproduces the same hard-exit one
  layer in. This is why the threshold must match between the sanitize step
  and the real FlexCloud run.

- **GPS quality / stddev.** FlexCloud's own default drops any GNSS point
  with horizontal stddev > 0.25m (see `--stddev-threshold` below) — fine
  for RTK, but will silently drop *everything* for a consumer-grade GPS.
  The validation script (next step) warns you about this and suggests a
  threshold.

**Also be careful re-running against a *new* mapping session:** if an old
`poses_GLIM_raw_full.txt`/`gnss_reference_raw_with_nan.txt` backup from a
*previous* run is still sitting in the export dir, the script detects that
it predates the current `README_export.txt` (C_LIO rewrites that file on
every fresh export) and refreshes the backup from the live files instead of
reusing the stale one — but if you ever hand-edit files in the export dir
outside this script, prefer working from a copy.

---

## 3. Validate the export (sanity check before the real run)

```bash
python3 /home/ubuntu/c_lia/src/C_LIO/scripts/flexcloud/validate_flexcloud_export.py ~/.ros/flexcloud
```

Checks row counts, monotonic timestamps, NaN/Inf, quaternion normalization,
GNSS/trajectory time overlap, and GNSS stddev distribution. Writes
`validation_plot.png` — a quick-look (rough projection, not FlexCloud's
real alignment) overlay of the SLAM trajectory vs. raw GPS shape, useful to
eyeball whether they're even roughly the same path before spending time on
the real run. A big shape mismatch there can mean either real SLAM drift
(normal on repetitive/feature-poor scenes) or a data problem — the actual
FlexCloud RMSE evaluation (next step) is the authoritative check either way.

This step also runs automatically as step 1 inside `georeferencing.sh` /
`run_georeferencing_test.sh` below — running it manually first is optional,
just for visibility.

---

## 4. Run georeferencing

From the workspace root:

```bash
./georeferencing.sh
```

This assumes the default map path (`$HOME/.ros/c_lio_map.pcd`). Options:

```bash
./georeferencing.sh --map-path /path/to/other_map.pcd
./georeferencing.sh --origin 33.845 130.732 6.0        # override auto-detected origin
./georeferencing.sh --stddev-threshold 5.0              # for noisy/consumer-grade GPS
```

Under the hood this calls
`scripts/flexcloud/run_georeferencing_test.sh`, which:
0. Runs `sanitize_flexcloud_export.py` (NaN rows, GPS-coverage trim — see
   above; `--skip-sanitize` to disable).
1. Runs the validator (abort here if it fails; `--skip-validate` to disable).
2. Runs `keyframe_interpolation` (with `--origin`, converts
   lat/lon/alt → local ENU and interpolates a reference position per
   keyframe).
3. Runs `georeferencing` (Umeyama alignment + CGAL rubber-sheet
   correction), **without** `--origin` this time — the output of step 2 is
   already local Cartesian; passing `--origin` again would reinterpret
   those meter values as degrees and silently produce garbage.

Note: on this workspace, FlexCloud was built via `colcon`/`ament_cmake`,
so the executables are `keyframe_interpolation` / `georeferencing` run via
`ros2 run flexcloud <name>` — not the `flexcloud-keyframe-interpolation` /
`flexcloud-georeferencing` dashed commands (those only exist for a
pip-wheel install). The script auto-detects which is available.

### Output

```
<export dir>/georef_out/
├── validation_plot.png
├── positions_interpolated.txt
├── poses_keyframes.txt
└── georeferencing_log.txt      # full stdout, including the evaluation table
```

Plus, next to your original map:
```
<map dir>/georef_<map>_corrected.pcd   # the georeferenced point cloud
<map dir>/georeferencing.yaml          # effective config used (control points etc.)
```

### Reading the evaluation table

`--evaluation` prints something like:

```
=== Trajectory matching statistics (deviation from GNSS, m) ===
                 Aligned  Rubber-sheet
  RMSE            1.4253        1.8892
  Mean            0.8675        1.1372
  Median          0.5829        0.4725
  Stddev          1.1309        1.5087
  Min             0.0899        0.0000
  Max             9.2354        9.2876
```

"Aligned" = after the rigid Umeyama fit only. "Rubber-sheet" = after the
additional non-rigid CGAL correction. These numbers are the residual
distance between your SLAM trajectory and the real GPS fixes — i.e. roughly
how much the SLAM map has drifted. A few meters of RMSE over a several-
hundred-meter run is normal for LiDAR-only odometry on a GPS receiver with
~cm accuracy; a very high max relative to the median usually points at one
specific bad stretch (e.g. a feature-poor/repetitive scene) rather than
uniform drift.

**Known hang:** `--evaluation` also starts a `rerun` visualization server
that waits for a GUI viewer to connect. In a headless environment nothing
ever connects, so the process appears to hang after printing the table —
the output files are already written by that point. Kill it manually if
needed:
```bash
pkill -9 -f rerun
```

---

## 5. Uncompressed PCD (if you need it)

FlexCloud writes `georef_*.pcd` as `binary_compressed`. To get a plain
uncompressed binary PCD (all fields preserved), use PCL directly — a
`pcl_convert_pcd_ascii_binary` CLI tool isn't installed on this system, so
compile a tiny converter once:

```bash
cat > /tmp/pcd_uncompress.cpp << 'EOF'
#include <pcl/io/pcd_io.h>
#include <iostream>
int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: " << argv[0] << " <in.pcd> <out.pcd>\n"; return 1; }
  pcl::PCLPointCloud2 cloud;
  if (pcl::io::loadPCDFile(argv[1], cloud) < 0) { std::cerr << "load failed\n"; return 1; }
  pcl::PCDWriter writer;
  if (writer.writeBinary(argv[2], cloud) < 0) { std::cerr << "write failed\n"; return 1; }
  std::cerr << "wrote " << argv[2] << "\n";
}
EOF
g++ -O2 -std=c++17 /tmp/pcd_uncompress.cpp -o /tmp/pcd_uncompress $(pkg-config --cflags --libs pcl_io-1.12)
/tmp/pcd_uncompress ~/.ros/georef_c_lio_map_corrected.pcd ~/.ros/georef_c_lio_map_corrected_uncompressed.pcd
```

---

## Quick reference — full pipeline in one go

```bash
cd /home/ubuntu/c_lia

# terminal 1: play the bag with clock
ros2 bag play your_bag.db3 --clock

# terminal 2: mapping (adjust gps_topic to match your bag/sensor)
ros2 launch c_lio c_lio.launch.py imu_topic:=/imu/data pointcloud_topic:=/top_lidar/lidar_points gps_topic:=/gps/fix map_mode:=mapping rviz:=true
# ... let it run, Ctrl+C both when done ...

# terminal 1 (after mapping stops): check the export
cat ~/.ros/flexcloud/README_export.txt

# if it reports NaN rows or a GPS-coverage gap, see "Known data-quality
# issues" above and fix gnss_reference.txt / poses_GLIM.txt first

./georeferencing.sh
```

---

## Only want to fix the map's orientation, not the full georeferencing?

If you don't want translation/rubber-sheet warping — just rotate your
existing map so it's heading-aligned with GNSS, in place, in its own local
frame — see [`ROTATION_ALIGNMENT.md`](ROTATION_ALIGNMENT.md).
