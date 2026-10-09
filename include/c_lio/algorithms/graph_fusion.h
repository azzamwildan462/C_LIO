#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <boost/shared_ptr.hpp>
#include <deque>

#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/navigation/NavState.h>
#include <gtsam_unstable/nonlinear/IncrementalFixedLagSmoother.h>

namespace c_lio
{

  // Semi-tightly-coupled GTSAM sliding-window fusion (GLIM CPU-variant
  // pattern): scan-matching (GICP) already produces an independent, absolute
  // per-scan pose upstream (see OdomNode::getNextPose()/propagateGICP()) —
  // this class does NOT re-run registration. It injects that pose as a
  // PriorFactor alongside a real gtsam::ImuFactor into a bounded fixed-lag
  // window, so pose/velocity/bias are solved jointly instead of via a
  // hand-tuned KF/EKF gain. See temp_plan / graph_fusion design notes and
  // update()'s doc comment for why there is deliberately no BetweenFactor
  // built from c_lio's own raw-GICP trajectory alongside it.
  //
  // Windowing uses gtsam_unstable::IncrementalFixedLagSmoother (NOT plain
  // ISAM2::marginalizeLeaves() called directly — that was tried first and
  // reliably segfaults inside GTSAM once a real gtsam::ImuFactor is part of
  // the graph, reproduced in a standalone spike before this design was
  // adopted). The smoother handles marginalization internally from the
  // per-key timestamps supplied to update().
  struct GraphFusionParams
  {
    // --- Sliding window ---
    double smoother_lag = 3.0;           // odom/fusion/graph/smoother_lag (s)
    double relinearize_threshold = 0.1;  // odom/fusion/graph/relinearize_threshold
    int relinearize_skip = 1;            // odom/fusion/graph/relinearize_skip

    // --- Injected scan-matching factor precision (GLIM CPU variant: 1e3 for both) ---
    double prior_precision = 1e3;   // odom/fusion/graph/prior_precision
    // Currently UNUSED (kept so existing configs don't break declare_param):
    // an earlier version injected a BetweenFactor at this precision alongside
    // the PriorFactor below — removed, see update()'s doc comment.
    double between_precision = 1e3; // odom/fusion/graph/between_precision

    // --- ImuFactor process noise (continuous-time spectral densities) ---
    double sigma_accel = 0.1;        // odom/fusion/graph/sigma_accel (m/s^2/sqrt(Hz))
    double sigma_gyro = 0.01;        // odom/fusion/graph/sigma_gyro (rad/s/sqrt(Hz))
    double sigma_accel_bias_rw = 0.001;  // odom/fusion/graph/sigma_accel_bias_rw
    double sigma_gyro_bias_rw = 0.0001;  // odom/fusion/graph/sigma_gyro_bias_rw

    // Bias clamps (shared convention with geo/EKF: geo_abias_max_/geo_gbias_max_)
    double abias_max = 5.0;
    double gbias_max = 0.5;

    // Gate + fallback policy (consumed by OdomNode, not GraphFusion itself)
    bool apply_pose_gate_before_inject = true;   // odom/fusion/graph/apply_pose_gate_before_inject
    int max_consecutive_solver_failures = 5;     // odom/fusion/graph/max_consecutive_solver_failures

    // Prior precision used when (re-)anchoring the window from a known-good
    // external state (init() and the internal solver-failure reset path) —
    // looser than prior_precision/between_precision so ISAM2 can still
    // revise it, per plan Phase 8.
    double anchor_precision = 1e2;
  };

  class GraphFusion
  {
  public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    GraphFusion() = default;
    ~GraphFusion();
    GraphFusion(const GraphFusion &) = delete;
    GraphFusion &operator=(const GraphFusion &) = delete;

    // Seed the window with X(0)/V(0)/B(0) anchored at t0. Call once, before
    // the first update().
    void init(const GraphFusionParams &params, double t0,
              const Eigen::Vector3f &p0, const Eigen::Quaternionf &q0,
              const Eigen::Vector3f &v0,
              const Eigen::Vector3f &ab0, const Eigen::Vector3f &gb0);

    // Discard the current window and re-anchor from a known-good external
    // state. Used both by the internal solver-failure recovery path and
    // available for the caller to force a hard reset (e.g. after manual
    // relocalization). Does NOT touch `initialized_`.
    void resetWindow(double t0,
                      const Eigen::Vector3f &p, const Eigen::Quaternionf &q,
                      const Eigen::Vector3f &v,
                      const Eigen::Vector3f &ab, const Eigen::Vector3f &gb);

    // Called once per LiDAR scan (accepted or gate-rejected). `preint` must
    // hold everything integrated since the previous call (caller resets it
    // after this returns, regardless of success/failure, using the returned
    // bias as the new bias estimate on success, or the previous bias on
    // failure — GraphFusion does not own the accumulator).
    //
    // `lidar_pose` (GICP absolute world pose) is only consulted when
    // `gate_passed` is true; caller may pass anything (e.g. identity)
    // otherwise. Injected as ONLY a PriorFactor on X(curr) — NOT also as a
    // BetweenFactor(X(prev), X(curr), ...) derived from c_lio's own
    // independent raw-GICP trajectory. An earlier version added both (mirroring
    // GLIM's literal factor list), which is only self-consistent in GLIM
    // because GLIM derives that Between measurement from an inner solve
    // seeded from the graph's OWN X(prev) estimate each time. Here, X(prev)
    // is the graph's fused (IMU+GICP) estimate, which generically drifts
    // away from c_lio's separately-evolving raw-GICP absolute trajectory —
    // so a Between factor built from that raw trajectory fights the Prior
    // factor at the same (tight) precision, which was empirically observed
    // to cause solver oscillation / position "snapping" between scans
    // (reproduced and diagnosed against a real bag before this fix).
    //
    // Returns false on any solver failure (window has already been reset
    // internally in that case) or if not yet initialized. On success, fills
    // out_* with the newly solved node's pose/velocity/bias.
    bool update(const boost::shared_ptr<gtsam::PreintegratedImuMeasurements> &preint,
                double scan_stamp,
                const gtsam::Pose3 &lidar_pose,
                bool gate_passed,
                Eigen::Vector3f &out_p, Eigen::Quaternionf &out_q,
                Eigen::Vector3f &out_v,
                Eigen::Vector3f &out_abias, Eigen::Vector3f &out_gbias);

    bool isInitialized() const { return initialized_; }
    bool lastSolveOk() const { return last_solve_ok_; }
    int consecutiveFailures() const { return consecutive_failures_; }
    // Explicit reset of the failure counter, distinct from resetWindow()'s
    // own internal-failure re-anchoring (which intentionally does NOT clear
    // this, so repeated internal failures keep counting toward the caller's
    // max_consecutive_solver_failures trip). Call this after a deliberate
    // caller-level recovery (e.g. OdomNode falling back to KF for one scan
    // and re-anchoring the window) to give the window a clean restart.
    void clearFailures() { consecutive_failures_ = 0; }
    // Approximate: each live node contributes 3 tracked keys (X/V/B).
    int liveNodeCount() const { return smoother_ ? static_cast<int>(smoother_->timestamps().size() / 3) : 0; }

    // Eigen<->gtsam::Pose3 helpers (public: also used by the caller to build
    // T_rel/lidar_pose from OdomNode's Eigen-native lidarPose/prev_lidarPose_).
    static gtsam::Pose3 toPose3(const Eigen::Vector3f &p, const Eigen::Quaternionf &q);
    static void fromPose3(const gtsam::Pose3 &pose, Eigen::Vector3f &p, Eigen::Quaternionf &q);

  private:
    void seed(double t0, const Eigen::Vector3f &p, const Eigen::Quaternionf &q,
              const Eigen::Vector3f &v, const Eigen::Vector3f &ab, const Eigen::Vector3f &gb,
              double prior_precision);

    GraphFusionParams params_;
    gtsam::IncrementalFixedLagSmoother *smoother_ = nullptr;

    int current_index_ = 0;
    // Timestamp of node `current_index_`, kept for building the next node's
    // KeyTimestampMap entry without re-querying the smoother.
    double last_stamp_ = 0.0;

    bool initialized_ = false;
    bool last_solve_ok_ = true;
    int consecutive_failures_ = 0;
  };

} // namespace c_lio
