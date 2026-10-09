#include "c_lio/algorithms/graph_fusion.h"

#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

using gtsam::symbol_shorthand::B;
using gtsam::symbol_shorthand::V;
using gtsam::symbol_shorthand::X;

namespace c_lio
{

  GraphFusion::~GraphFusion()
  {
    delete smoother_;
  }

  gtsam::Pose3 GraphFusion::toPose3(const Eigen::Vector3f &p, const Eigen::Quaternionf &q)
  {
    Eigen::Quaterniond qd = q.cast<double>().normalized();
    return gtsam::Pose3(gtsam::Rot3(qd), gtsam::Point3(p.cast<double>()));
  }

  void GraphFusion::fromPose3(const gtsam::Pose3 &pose, Eigen::Vector3f &p, Eigen::Quaternionf &q)
  {
    p = pose.translation().cast<float>();
    Eigen::Quaterniond qd = pose.rotation().toQuaternion();
    q = qd.cast<float>().normalized();
  }

  void GraphFusion::seed(double t0, const Eigen::Vector3f &p, const Eigen::Quaternionf &q,
                          const Eigen::Vector3f &v, const Eigen::Vector3f &ab, const Eigen::Vector3f &gb,
                          double prior_precision)
  {
    delete smoother_;
    gtsam::ISAM2Params isam2_params;
    isam2_params.relinearizeThreshold = params_.relinearize_threshold;
    isam2_params.relinearizeSkip = params_.relinearize_skip;
    isam2_params.findUnusedFactorSlots = true;
    smoother_ = new gtsam::IncrementalFixedLagSmoother(params_.smoother_lag, isam2_params);

    current_index_ = 0;
    last_stamp_ = t0;

    gtsam::Pose3 pose0 = toPose3(p, q);
    gtsam::Vector3 vel0 = v.cast<double>();
    gtsam::imuBias::ConstantBias bias0(ab.cast<double>(), gb.cast<double>());

    gtsam::NonlinearFactorGraph graph;
    gtsam::Values values;
    values.insert(X(0), pose0);
    values.insert(V(0), vel0);
    values.insert(B(0), bias0);

    graph.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(
        X(0), pose0, gtsam::noiseModel::Isotropic::Precision(6, prior_precision));
    graph.emplace_shared<gtsam::PriorFactor<gtsam::Vector3>>(
        V(0), vel0, gtsam::noiseModel::Isotropic::Precision(3, prior_precision));
    graph.emplace_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(
        B(0), bias0, gtsam::noiseModel::Isotropic::Precision(6, prior_precision));

    gtsam::FixedLagSmoother::KeyTimestampMap stamps;
    stamps[X(0)] = t0;
    stamps[V(0)] = t0;
    stamps[B(0)] = t0;

    // A brand-new smoother accepting its very first update should never
    // throw, but stay defensive rather than letting an exception escape
    // init()/reset().
    try
    {
      smoother_->update(graph, values, stamps);
      last_solve_ok_ = true;
    }
    catch (const std::exception &)
    {
      last_solve_ok_ = false;
    }
  }

  void GraphFusion::init(const GraphFusionParams &params, double t0,
                          const Eigen::Vector3f &p0, const Eigen::Quaternionf &q0,
                          const Eigen::Vector3f &v0,
                          const Eigen::Vector3f &ab0, const Eigen::Vector3f &gb0)
  {
    params_ = params;
    consecutive_failures_ = 0;
    seed(t0, p0, q0, v0, ab0, gb0, params_.anchor_precision);
    initialized_ = true;
  }

  void GraphFusion::resetWindow(double t0,
                                 const Eigen::Vector3f &p, const Eigen::Quaternionf &q,
                                 const Eigen::Vector3f &v,
                                 const Eigen::Vector3f &ab, const Eigen::Vector3f &gb)
  {
    seed(t0, p, q, v, ab, gb, params_.anchor_precision);
  }

  bool GraphFusion::update(const boost::shared_ptr<gtsam::PreintegratedImuMeasurements> &preint,
                            double scan_stamp,
                            const gtsam::Pose3 &lidar_pose,
                            bool gate_passed,
                            Eigen::Vector3f &out_p, Eigen::Quaternionf &out_q,
                            Eigen::Vector3f &out_v,
                            Eigen::Vector3f &out_abias, Eigen::Vector3f &out_gbias)
  {
    if (!initialized_ || smoother_ == nullptr)
      return false;

    const int prev_idx = current_index_;
    const int curr_idx = current_index_ + 1;

    // Cheap single-key queries instead of a full calculateEstimate() sweep.
    gtsam::Pose3 prev_pose;
    gtsam::Vector3 prev_vel;
    gtsam::imuBias::ConstantBias prev_bias;
    try
    {
      prev_pose = smoother_->calculateEstimate<gtsam::Pose3>(X(prev_idx));
      prev_vel = smoother_->calculateEstimate<gtsam::Vector3>(V(prev_idx));
      prev_bias = smoother_->calculateEstimate<gtsam::imuBias::ConstantBias>(B(prev_idx));
    }
    catch (const std::exception &)
    {
      consecutive_failures_++;
      last_solve_ok_ = false;
      return false;
    }

    const bool have_imu = preint && preint->deltaTij() > 1e-6;
    gtsam::NavState predicted = have_imu
                                    ? preint->predict(gtsam::NavState(prev_pose, prev_vel), prev_bias)
                                    : gtsam::NavState(prev_pose, prev_vel);

    gtsam::NonlinearFactorGraph new_factors;
    gtsam::Values new_values;
    new_values.insert(X(curr_idx), predicted.pose());
    new_values.insert(V(curr_idx), predicted.velocity());
    new_values.insert(B(curr_idx), prev_bias);

    if (have_imu)
    {
      new_factors.emplace_shared<gtsam::ImuFactor>(
          X(prev_idx), V(prev_idx), X(curr_idx), V(curr_idx), B(prev_idx), *preint);
    }
    else
    {
      // No IMU samples integrated since the last scan (dropout): a
      // zero-dt ImuFactor would carry singular (zero) covariance. Fall back
      // to a weak zero-velocity-delta prior so X(curr)/V(curr) still have a
      // finite-information link instead of floating unconstrained.
      new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::Vector3>>(
          V(prev_idx), V(curr_idx), gtsam::Vector3::Zero(), gtsam::noiseModel::Isotropic::Sigma(3, 1.0));
    }

    auto bias_rw_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << Eigen::Vector3d::Constant(params_.sigma_accel_bias_rw),
         Eigen::Vector3d::Constant(params_.sigma_gyro_bias_rw))
            .finished());
    new_factors.emplace_shared<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(
        B(prev_idx), B(curr_idx), gtsam::imuBias::ConstantBias(), bias_rw_noise);

    if (gate_passed)
    {
      // ONLY a Prior on the absolute GICP pose — no BetweenFactor derived
      // from c_lio's own raw-GICP trajectory. See update()'s doc comment in
      // graph_fusion.h for why: X(prev_idx) here is the graph's fused
      // (IMU+GICP) estimate, which drifts from that raw trajectory, so a
      // same-precision Between factor built from it would fight this Prior
      // instead of reinforcing it.
      new_factors.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(
          X(curr_idx), lidar_pose,
          gtsam::noiseModel::Isotropic::Precision(6, params_.prior_precision));
    }

    gtsam::FixedLagSmoother::KeyTimestampMap stamps;
    stamps[X(curr_idx)] = scan_stamp;
    stamps[V(curr_idx)] = scan_stamp;
    stamps[B(curr_idx)] = scan_stamp;

    try
    {
      smoother_->update(new_factors, new_values, stamps);
    }
    catch (const std::exception &)
    {
      consecutive_failures_++;
      last_solve_ok_ = false;
      // Re-anchor from the last known-good (pre-failure) state rather than
      // propagating a corrupted window forward.
      Eigen::Vector3f rp;
      Eigen::Quaternionf rq;
      fromPose3(prev_pose, rp, rq);
      resetWindow(last_stamp_, rp, rq, prev_vel.cast<float>(),
                  prev_bias.accelerometer().cast<float>(), prev_bias.gyroscope().cast<float>());
      return false;
    }

    current_index_ = curr_idx;
    last_stamp_ = scan_stamp;

    gtsam::Pose3 curr_pose;
    gtsam::Vector3 curr_vel;
    gtsam::imuBias::ConstantBias curr_bias;
    try
    {
      curr_pose = smoother_->calculateEstimate<gtsam::Pose3>(X(current_index_));
      curr_vel = smoother_->calculateEstimate<gtsam::Vector3>(V(current_index_));
      curr_bias = smoother_->calculateEstimate<gtsam::imuBias::ConstantBias>(B(current_index_));
    }
    catch (const std::exception &)
    {
      consecutive_failures_++;
      last_solve_ok_ = false;
      Eigen::Vector3f rp;
      Eigen::Quaternionf rq;
      fromPose3(prev_pose, rp, rq);
      resetWindow(last_stamp_, rp, rq, prev_vel.cast<float>(),
                  prev_bias.accelerometer().cast<float>(), prev_bias.gyroscope().cast<float>());
      return false;
    }

    const bool finite = curr_pose.translation().allFinite() &&
                         curr_vel.allFinite() &&
                         curr_bias.accelerometer().allFinite() &&
                         curr_bias.gyroscope().allFinite();
    if (!finite)
    {
      consecutive_failures_++;
      last_solve_ok_ = false;
      Eigen::Vector3f rp;
      Eigen::Quaternionf rq;
      fromPose3(prev_pose, rp, rq);
      resetWindow(last_stamp_, rp, rq, prev_vel.cast<float>(),
                  prev_bias.accelerometer().cast<float>(), prev_bias.gyroscope().cast<float>());
      return false;
    }

    fromPose3(curr_pose, out_p, out_q);
    out_v = curr_vel.cast<float>();
    out_abias = curr_bias.accelerometer().cast<float>().array().min(params_.abias_max).max(-params_.abias_max);
    out_gbias = curr_bias.gyroscope().cast<float>().array().min(params_.gbias_max).max(-params_.gbias_max);

    consecutive_failures_ = 0;
    last_solve_ok_ = true;
    return true;
  }

} // namespace c_lio
