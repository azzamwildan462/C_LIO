/***********************************************************
 *                                                         *
 * Piecewise ground-plane constraint for lio_sam_opt        *
 *                                                         *
 * Based on AGPC-SLAM (Wen & Hsu, NAVIGATION 2022): RANSAC  *
 * ground detection per keyframe, used as a pose-graph      *
 * constraint. Unlike AGPC (one absolute plane z=0 for the  *
 * whole map) the ground is split into segments: keyframes  *
 * of a segment must see the same plane as the segment's    *
 * anchor keyframe (relative factor X(anchor) <-> X(i)); a  *
 * new segment starts on slope/height changes (ramps,       *
 * bridges). No world-frame plane variables: those are      *
 * badly conditioned far from the origin.                   *
 *                                                         *
 ***********************************************************/

#include "c_lio/mapping/lio_sam_map_optimization.h"

#include <pcl/ModelCoefficients.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/segmentation/sac_segmentation.h>

#include <algorithm>

using gtsam::symbol_shorthand::X; // Pose3 variables

namespace
{
// The plane measured at the anchor keyframe, predicted into keyframe i through the
// relative pose X(anchor)^-1 * X(i), must match the plane measured at keyframe i.
class RelativeGroundPlaneFactor : public gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Pose3>
{
public:
  RelativeGroundPlaneFactor(gtsam::Key anchor, gtsam::Key current, const gtsam::OrientedPlane3 &anchor_meas,
                            const gtsam::OrientedPlane3 &current_meas, const gtsam::SharedNoiseModel &noise)
      : NoiseModelFactorN(noise, anchor, current), anchor_meas_(anchor_meas), current_meas_(current_meas) {}

  gtsam::Vector evaluateError(const gtsam::Pose3 &x_a, const gtsam::Pose3 &x_i,
                              boost::optional<gtsam::Matrix &> H1 = boost::none,
                              boost::optional<gtsam::Matrix &> H2 = boost::none) const override
  {
    gtsam::Matrix66 H_rel_a, H_rel_i;
    const gtsam::Pose3 rel = x_a.between(x_i, H1 ? &H_rel_a : nullptr, H2 ? &H_rel_i : nullptr);
    gtsam::Matrix36 H_pred_rel;
    const gtsam::OrientedPlane3 pred = anchor_meas_.transform(rel, boost::none, (H1 || H2) ? &H_pred_rel : nullptr);
    gtsam::Matrix33 H_err_pred;
    const gtsam::Vector3 err = pred.errorVector(current_meas_, (H1 || H2) ? &H_err_pred : nullptr);
    if (H1)
      *H1 = H_err_pred * H_pred_rel * H_rel_a;
    if (H2)
      *H2 = H_err_pred * H_pred_rel * H_rel_i;
    return err;
  }

private:
  gtsam::OrientedPlane3 anchor_meas_;
  gtsam::OrientedPlane3 current_meas_;
};
} // namespace

// ============================================================
//  Detection (no lock needed: only reads the keyframe + params)
// ============================================================
bool c_lio::LioSamMapOptimizationNode::detectGroundPlane(const Keyframe &kf,
                                                         gtsam::OrientedPlane3 &plane_body,
                                                         int &num_inliers)
{
    num_inliers = 0;
    if (!kf.cloud_local || kf.cloud_local->empty())
        return false;

    // Search band in the gravity-aligned body frame (sensor at origin, ground at z = -h)
    double height = this->ground_sensor_height_;
    if (height <= 0.0 && !this->ground_height_samples_.empty() &&
        static_cast<int>(this->ground_height_samples_.size()) >= this->ground_height_init_count_)
    {
        std::vector<double> s = this->ground_height_samples_;
        std::nth_element(s.begin(), s.begin() + s.size() / 2, s.end());
        height = s[s.size() / 2];
        this->ground_sensor_height_ = height;
        RCLCPP_INFO(this->get_logger(), "[lio_sam_opt] Ground: estimated sensor height %.3f m", height);
    }
    const bool height_known = height > 0.0;
    const double z_lo = height_known ? -height - this->ground_z_window_ : this->ground_z_min_;
    const double z_hi = height_known ? -height + this->ground_z_window_ : this->ground_z_max_;

    // Rotate by the odom orientation: odom frame is gravity aligned (z up)
    const Eigen::Matrix3f R = kf.pose.linear().cast<float>();
    const float max_r2 = static_cast<float>(this->ground_max_range_ * this->ground_max_range_);
    // Optional footprint box (ground/box_x, ground/box_y > 0): only points within +-box_x along the
    // heading and +-box_y sideways (gravity-aligned, yaw removed), where the ground is almost surely
    // the walking surface (no walls/kerbs/cars at the side).
    const bool use_box = this->ground_box_x_ > 0.0 && this->ground_box_y_ > 0.0;
    const float yaw = std::atan2(R(1, 0), R(0, 0));
    const float cy = std::cos(yaw), sy = std::sin(yaw);

    auto candidates = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
    candidates->reserve(kf.cloud_local->size() / 4);
    for (const auto &pt : kf.cloud_local->points)
    {
        const Eigen::Vector3f v = R * Eigen::Vector3f(pt.x, pt.y, pt.z);
        if (v.z() < z_lo || v.z() > z_hi)
            continue;
        if (v.x() * v.x() + v.y() * v.y() > max_r2)
            continue;
        if (use_box)
        {
            const float hx = cy * v.x() + sy * v.y();   // along heading
            const float hy = -sy * v.x() + cy * v.y();  // sideways
            if (std::abs(hx) > this->ground_box_x_ || std::abs(hy) > this->ground_box_y_)
                continue;
        }
        candidates->emplace_back(v.x(), v.y(), v.z());
    }
    if (static_cast<int>(candidates->size()) < this->ground_min_inliers_)
        return false;

    pcl::SACSegmentation<pcl::PointXYZ> seg;
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PERPENDICULAR_PLANE);
    seg.setAxis(Eigen::Vector3f::UnitZ());
    seg.setEpsAngle(this->ground_max_tilt_deg_ * M_PI / 180.0);
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setDistanceThreshold(this->ground_ransac_dist_);
    seg.setMaxIterations(this->ground_ransac_iters_);
    seg.setInputCloud(candidates);

    pcl::PointIndices inliers;
    pcl::ModelCoefficients coeffs;
    seg.segment(inliers, coeffs);
    num_inliers = static_cast<int>(inliers.indices.size());
    if (num_inliers < this->ground_min_inliers_ || coeffs.values.size() != 4)
        return false;

    Eigen::Vector3d n(coeffs.values[0], coeffs.values[1], coeffs.values[2]);
    double d = coeffs.values[3];
    const double norm = n.norm();
    if (norm < 1e-6)
        return false;
    n /= norm;
    d /= norm;
    if (n.z() < 0.0) // normal points up -> d = sensor height above the plane
    {
        n = -n;
        d = -d;
    }
    if (std::acos(std::min(1.0, n.z())) > this->ground_max_tilt_deg_ * M_PI / 180.0 || d <= 0.0)
        return false;

    if (!height_known)
        this->ground_height_samples_.push_back(d);

    // Back to the body frame: n.(R p) + d = 0  ->  (R^T n).p + d = 0
    const Eigen::Vector3d n_body = kf.pose.linear().transpose() * n;
    plane_body = gtsam::OrientedPlane3(n_body.x(), n_body.y(), n_body.z(), d);
    return true;
}

// ============================================================
//  Association + factor (called with keyframes_mtx_ held)
// ============================================================
void c_lio::LioSamMapOptimizationNode::addGroundFactor(int idx, const Keyframe &kf,
                                                       const gtsam::OrientedPlane3 &plane_body)
{
    // Association uses the *odometry* geometry relative to the segment anchor, not the
    // graph estimate: graph poses are already pulled onto the plane by earlier ground
    // factors, so comparing against them always "agrees" and gentle slopes get
    // flattened. Odometry is locally accurate, so it tells whether the ground here is
    // really coplanar with the ground at the anchor.
    bool reuse = false;
    if (this->ground_active_ >= 0)
    {
        const GroundSegment &seg = this->ground_segments_[this->ground_active_];
        const Eigen::Isometry3d T_rel = seg.anchor_odom.inverse() * kf.pose; // current body -> anchor body
        const Eigen::Vector3d n_a = T_rel.linear() * plane_body.normal().unitVector();
        const double d_a = plane_body.distance() - n_a.dot(T_rel.translation());
        const Eigen::Vector3d n_ref = seg.anchor_meas.normal().unitVector();

        const double angle_deg = std::acos(std::clamp(n_ref.dot(n_a), -1.0, 1.0)) * 180.0 / M_PI;
        const double offset = std::abs(d_a - seg.anchor_meas.distance());
        const double extent = T_rel.translation().head<2>().norm();
        reuse = angle_deg < this->ground_assoc_angle_deg_ && offset < this->ground_assoc_dist_ &&
                extent < this->ground_max_extent_;
        if (reuse)
        {
            this->ground_offsets_.push_back(offset);
            this->ground_angles_.push_back(angle_deg);
        }
    }

    if (!reuse)
    {
        // ground/chain_max_dist: if the new anchor still sees the previous segment's plane (only the
        // segment extent was exceeded), link the two anchors so the height stays continuous along
        // flat ground instead of every segment floating independently in z.
        if (this->ground_chain_max_dist_ > 0.0 && this->ground_active_ >= 0)
        {
            const GroundSegment &prev = this->ground_segments_[this->ground_active_];
            const Eigen::Isometry3d T_rel = prev.anchor_odom.inverse() * kf.pose;
            const Eigen::Vector3d n_a = T_rel.linear() * plane_body.normal().unitVector();
            const double d_a = plane_body.distance() - n_a.dot(T_rel.translation());
            const double angle_deg =
                std::acos(std::clamp(prev.anchor_meas.normal().unitVector().dot(n_a), -1.0, 1.0)) * 180.0 / M_PI;
            const double offset = std::abs(d_a - prev.anchor_meas.distance());
            // 2x the association bounds: segments mostly split on small offset/angle jumps (helmet
            // motion), and the Huber kernel limits the pull of a link across a real kerb.
            if (angle_deg < 2.0 * this->ground_assoc_angle_deg_ && offset < 2.0 * this->ground_assoc_dist_ &&
                T_rel.translation().head<2>().norm() < this->ground_chain_max_dist_)
            {
                const double k = std::sqrt(2.0);
                gtsam::SharedNoiseModel noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(
                    k * this->ground_noise_normal_, k * this->ground_noise_normal_, k * this->ground_noise_dist_));
                if (this->ground_huber_k_ > 0.0)
                    noise = gtsam::noiseModel::Robust::Create(
                        gtsam::noiseModel::mEstimator::Huber::Create(this->ground_huber_k_), noise);
                this->addExtraFactor(boost::make_shared<RelativeGroundPlaneFactor>(
                    X(prev.anchor_idx), X(idx), prev.anchor_meas, plane_body, noise));
                this->ground_chain_count_++;
            }
        }
        // This keyframe becomes the anchor of a new segment (no factor for the anchor itself)
        GroundSegment seg;
        seg.id = static_cast<int>(this->ground_segments_.size());
        seg.anchor_idx = idx;
        seg.anchor_odom = kf.pose;
        seg.anchor_meas = plane_body;
        this->ground_segments_.push_back(seg);
        this->ground_active_ = seg.id;
        if (this->debug_)
            RCLCPP_INFO(this->get_logger(), "[lio_sam_opt] Ground: new segment %d at kf %d", seg.id, idx);
        return;
    }

    GroundSegment &seg = this->ground_segments_[this->ground_active_];
    seg.num_obs++;

    // Both planes are measurements -> sqrt(2) * single-measurement sigma
    const double k = std::sqrt(2.0);
    gtsam::SharedNoiseModel noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(
        k * this->ground_noise_normal_, k * this->ground_noise_normal_, k * this->ground_noise_dist_));
    if (this->ground_huber_k_ > 0.0)
        noise = gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::Huber::Create(this->ground_huber_k_), noise);
    this->addExtraFactor(boost::make_shared<RelativeGroundPlaneFactor>(
        X(seg.anchor_idx), X(idx), seg.anchor_meas, plane_body, noise));
}

// ============================================================
//  Visualization: one disc per segment, on the ground below its anchor
// ============================================================
void c_lio::LioSamMapOptimizationNode::publishGroundMarkers()
{
    if (!this->ground_enabled_ || !this->ground_marker_pub_ ||
        this->ground_marker_pub_->get_subscription_count() == 0)
        return;

    struct Disc
    {
        int id;
        gtsam::Pose3 anchor_pose;
        gtsam::OrientedPlane3 meas;
    };
    std::vector<Disc> discs;
    {
        std::lock_guard<std::mutex> lock(this->keyframes_mtx_);
        for (const auto &seg : this->ground_segments_)
        {
            if (seg.num_obs == 0)
                continue;
            gtsam::Pose3 pose = this->isometryToGtsamPose(seg.anchor_odom);
            if (seg.anchor_idx < static_cast<int>(this->optimized_poses_.size()))
                pose = this->optimized_poses_[seg.anchor_idx];
            discs.push_back({seg.id, pose, seg.anchor_meas});
        }
    }

    visualization_msgs::msg::MarkerArray arr;
    visualization_msgs::msg::Marker clear;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    arr.markers.push_back(clear);

    for (const auto &disc : discs)
    {
        // Anchor plane in the map frame, disc centred on the ground below the anchor
        const Eigen::Matrix3d R = disc.anchor_pose.rotation().matrix();
        const Eigen::Vector3d t = disc.anchor_pose.translation();
        const Eigen::Vector3d n = R * disc.meas.normal().unitVector();
        const Eigen::Vector3d p = t - disc.meas.distance() * n;
        const Eigen::Quaterniond q = Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitZ(), n);

        visualization_msgs::msg::Marker m;
        m.header.frame_id = this->map_frame_;
        m.header.stamp = this->now();
        m.ns = "ground_planes";
        m.id = disc.id;
        m.type = visualization_msgs::msg::Marker::CYLINDER;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = p.x();
        m.pose.position.y = p.y();
        m.pose.position.z = p.z();
        m.pose.orientation.w = q.w();
        m.pose.orientation.x = q.x();
        m.pose.orientation.y = q.y();
        m.pose.orientation.z = q.z();
        m.scale.x = m.scale.y = 4.0;
        m.scale.z = 0.02;
        // golden-ratio hue so neighbouring segments get distinct colors
        const double h = std::fmod(disc.id * 0.618033988749895, 1.0) * 6.0;
        const double x = 1.0 - std::abs(std::fmod(h, 2.0) - 1.0);
        double r = 0, g = 0, b = 0;
        switch (static_cast<int>(h))
        {
        case 0: r = 1; g = x; break;
        case 1: r = x; g = 1; break;
        case 2: g = 1; b = x; break;
        case 3: g = x; b = 1; break;
        case 4: r = x; b = 1; break;
        default: r = 1; b = x; break;
        }
        m.color.r = r;
        m.color.g = g;
        m.color.b = b;
        m.color.a = 0.6;
        arr.markers.push_back(m);
    }
    this->ground_marker_pub_->publish(arr);
}

void c_lio::LioSamMapOptimizationNode::logGroundStats()
{
    if (!this->ground_enabled_)
        return;
    std::lock_guard<std::mutex> lock(this->keyframes_mtx_);
    auto pct = [](std::vector<double> v, double q)
    {
        if (v.empty())
            return 0.0;
        std::sort(v.begin(), v.end());
        return v[std::min(v.size() - 1, static_cast<size_t>(q * v.size()))];
    };
    RCLCPP_INFO(this->get_logger(),
                "[lio_sam_opt] Ground: %zu factors in %zu segments (%d chained), %d keyframes without ground. "
                "Measurement vs odometry (relative to segment anchor): offset median %.3f / p90 %.3f m, "
                "angle median %.2f / p90 %.2f deg. The constraint only helps if odometry z drift over "
                "a segment is larger than this offset.",
                this->ground_offsets_.size(), this->ground_segments_.size(), this->ground_chain_count_, this->ground_fail_count_,
                pct(this->ground_offsets_, 0.5), pct(this->ground_offsets_, 0.9),
                pct(this->ground_angles_, 0.5), pct(this->ground_angles_, 0.9));
}

// ============================================================
//  Factor bookkeeping / iSAM2 rebuild
// ============================================================
void c_lio::LioSamMapOptimizationNode::addExtraFactor(const gtsam::NonlinearFactor::shared_ptr &factor)
{
    this->gtsam_graph_.add(factor);
    this->extra_factors_.add(factor);
}

bool c_lio::LioSamMapOptimizationNode::rebuildISAM(bool with_extra)
{
    gtsam::NonlinearFactorGraph clean_graph;
    gtsam::Values clean_values;
    const int num_kf = static_cast<int>(this->keyframes_.size());

    for (int i = 0; i < num_kf; ++i)
    {
        gtsam::Pose3 pose_i = this->isometryToGtsamPose(this->keyframes_[i].pose);
        clean_values.insert(X(i), pose_i);

        if (i == 0)
        {
            auto prior_noise = gtsam::noiseModel::Diagonal::Variances(
                this->first_prior_variances_);
            clean_graph.add(gtsam::PriorFactor<gtsam::Pose3>(X(0), pose_i, prior_noise));
        }
        else
        {
            gtsam::Pose3 pose_prev = this->isometryToGtsamPose(this->keyframes_[i - 1].pose);
            gtsam::Pose3 relative = pose_prev.between(pose_i);
            auto odom_noise = gtsam::noiseModel::Diagonal::Variances(
                (gtsam::Vector(6) << this->odom_noise_rot_, this->odom_noise_rot_, this->odom_noise_rot_,
                 this->odom_noise_trans_, this->odom_noise_trans_, this->odom_noise_trans_)
                    .finished());
            clean_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(X(i - 1), X(i), relative, odom_noise));
        }
    }

    if (with_extra)
    {
        for (const auto &f : this->extra_factors_)
        {
            if (!f)
                continue;
            bool ok = true;
            for (gtsam::Key k : f->keys())
                ok = ok && clean_values.exists(k);
            if (ok)
                clean_graph.add(f);
        }
    }

    gtsam::ISAM2Params isam_params;
    isam_params.relinearizeThreshold = this->isam_relinearize_threshold_;
    isam_params.relinearizeSkip = this->isam_relinearize_skip_;
    delete this->isam_;
    this->isam_ = new gtsam::ISAM2(isam_params);
    this->isam_->update(clean_graph, clean_values);
    this->isam_current_estimate_ = this->isam_->calculateEstimate();
    RCLCPP_INFO(this->get_logger(), "[lio_sam_opt] iSAM2 rebuilt with %d keyframes (%s)", num_kf,
                with_extra ? "odom + ground/loop/GPS factors" : "odom factors only");
    return true;
}
