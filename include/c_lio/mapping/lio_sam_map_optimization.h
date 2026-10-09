/***********************************************************
 *                                                         *
 * LIO-SAM-style Map Optimization for C_LIO                 *
 *                                                         *
 * GTSAM iSAM2-based incremental pose graph optimization   *
 * with loop closure detection and GPS factor integration.  *
 *                                                         *
 * Author: Azzam Wildan M                                  *
 *                                                         *
 ***********************************************************/

#ifndef C_LIO_LIO_SAM_MAP_OPTIMIZATION_H
#define C_LIO_LIO_SAM_MAP_OPTIMIZATION_H

#include "c_lio/c_lio.h"
#include "c_lio/engines/appearance_engine.h"
#include "c_lio/engines/registration_engine.h"

// ROS
#include "rclcpp/rclcpp.hpp"
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <c_lio/msg/keyframe_stamped.hpp>
#include <c_lio/srv/save_pcd.hpp>
#include <atomic>

// PCL
#include <pcl/common/centroid.h>
#include <pcl/console/print.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/icp.h>
#include <pcl_conversions/pcl_conversions.h>

// nano_gicp
#include "c_lio/algorithms/nano_gicp/nano_gicp.h"

// NDT-OMP
#include <pclomp/voxel_grid_covariance_omp.h>
#include <pclomp/voxel_grid_covariance_omp_impl.hpp>
#include <pclomp/ndt_omp.h>
#include <pclomp/ndt_omp_impl.hpp>

// GTSAM
#include <gtsam/geometry/Rot3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/navigation/GPSFactor.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <sensor_msgs/msg/imu.hpp>
#include <deque>
#include <gtsam/geometry/OrientedPlane3.h>
#include <gtsam/slam/OrientedPlane3Factor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/LevenbergMarquardtParams.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/linearExceptions.h>

// TF2
#include <tf2_ros/transform_broadcaster.h>

// GeographicLib
#include <GeographicLib/LocalCartesian.hpp>

#include <mutex>
#include <atomic>
#include <deque>

class c_lio::LioSamMapOptimizationNode : public rclcpp::Node
{

public:
  explicit LioSamMapOptimizationNode(const rclcpp::NodeOptions &options = rclcpp::NodeOptions());
  ~LioSamMapOptimizationNode();

  void saveOnShutdown();
  void debugPrint();

private:
  // --- Keyframe storage ---
  struct Keyframe
  {
    uint32_t id;
    rclcpp::Time timestamp;
    Eigen::Isometry3d pose;                      // original odom pose
    pcl::PointCloud<PointType>::Ptr cloud_local; // body-frame cloud
    pcl::PointCloud<PointType>::Ptr cloud_world; // world-frame cloud
    c_lio::AppearanceDescriptor appearance_desc;
    // GPS local coords
    float gps_x = 0.f, gps_y = 0.f, gps_z = 0.f;
    float gps_horizontal_accuracy = 0.f;
    int8_t gps_status = -1;
    bool gps_valid = false;
    // Fused pose (GPS + odom dead-reckoning, Eagleye-style)
    Eigen::Isometry3d fused_pose = Eigen::Isometry3d::Identity();
    float fused_covariance = 1000.0f;
    bool fused_valid = false;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };

  // --- Loop closure edge ---
  struct LoopConstraint
  {
    int from_idx;
    int to_idx;
    gtsam::Pose3 relative_pose;
    gtsam::SharedNoiseModel noise;
  };

  // --- Ground plane (piecewise, AGPC-style) ---
  // A segment is a stretch of coplanar ground. Its anchor keyframe's plane measurement
  // is predicted into every later keyframe of the segment (relative factor between
  // X(anchor) and X(i)), so no world-frame plane variable is needed.
  struct GroundSegment
  {
    int id;
    int anchor_idx;                    // keyframe index of the anchor
    Eigen::Isometry3d anchor_odom = Eigen::Isometry3d::Identity(); // odom pose of the anchor
    gtsam::OrientedPlane3 anchor_meas; // plane measured at the anchor (anchor body frame)
    int num_obs = 0;
  };
  // Detect a near-horizontal ground plane in the keyframe body cloud.
  // Returns false if no reliable plane was found. Plane is in body frame, normal pointing up.
  bool detectGroundPlane(const Keyframe &kf, gtsam::OrientedPlane3 &plane_body, int &num_inliers);
  // Associate the measurement to the active segment (or start one) and add the factor.
  // Must be called with keyframes_mtx_ held, after X(idx) has been inserted.
  void addGroundFactor(int idx, const Keyframe &kf, const gtsam::OrientedPlane3 &plane_body);
  void publishGroundMarkers();
  // Summary of the ground measurements' disagreement with odometry (printed on shutdown)
  void logGroundStats();
  // Add a non-odometry factor to the pending graph and remember it so an iSAM2
  // rebuild (after a GTSAM exception) does not silently drop it.
  void addExtraFactor(const gtsam::NonlinearFactor::shared_ptr &factor);

  // ---- Gravity (attitude) factor: roll/pitch of each keyframe from the IMU specific force ----
  void callbackImu(const sensor_msgs::msg::Imu::SharedPtr msg);
  void addGravityFactors(int new_idx, double new_t); // caller holds keyframes_mtx_
  bool gravity_enabled_ = false;
  std::string gravity_imu_topic_;
  double gravity_window_ = 1.0;       // s, +- around the keyframe
  double gravity_sigma_deg_ = 3.0;    // per-axis sigma of the up direction
  double gravity_huber_k_ = 1.345;
  double gravity_max_dev_ = 0.1;      // reject if |mean f| deviates more than this fraction from g
  Eigen::Matrix3d gravity_R_body_imu_ = Eigen::Matrix3d::Identity();
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::CallbackGroup::SharedPtr imu_cb_group_;
  std::mutex grav_mtx_;
  std::deque<std::pair<double, Eigen::Vector3d>> grav_imu_buf_;
  std::deque<std::pair<double, Eigen::Quaterniond>> grav_odom_buf_;
  std::deque<std::pair<int, double>> grav_pending_;
  double grav_norm_est_ = -1.0;
  int gravity_factor_count_ = 0;
  int gravity_reject_count_ = 0;
  // Rebuild iSAM2 from odometry factors (+ remembered extra factors if with_extra).
  bool rebuildISAM(bool with_extra);

  // --- Parameters ---
  void getParams();

  // --- Callbacks ---
  void callbackKeyframe(const c_lio::msg::KeyframeStamped::SharedPtr msg);
  void callbackDeskewed(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
  void callbackGPS(const sensor_msgs::msg::NavSatFix::SharedPtr msg);
  void callbackOdom(const nav_msgs::msg::Odometry::SharedPtr msg);

  // --- GPS helpers ---
  struct GPSMeasurement
  {
    double latitude, longitude, altitude, timestamp;
    float horizontal_accuracy;
    int8_t status = -1; // sensor_msgs::msg::NavSatStatus::status (-1=NO_FIX, 0=FIX, 1=SBAS, 2=GBAS)
  };
  bool getGPSAtTime(double timestamp, GPSMeasurement &out);
  bool gpsToLocal(double lat, double lon, double alt, float &x, float &y, float &z);

  // --- Core GTSAM pipeline (called per keyframe) ---
  void addKeyframeToGraph(const Keyframe &kf);
  void addOdomFactor(int idx, const gtsam::Pose3 &pose_from, const gtsam::Pose3 &pose_to);
  void addGPSFactor(int idx, const Keyframe &kf);
  void addLoopFactors();
  bool updateISAM();
  void batchOptimize();
  void correctPoses();

  // --- Loop closure (separate timer thread) ---
  void loopClosureThread();
  bool detectLoopClosureDistance(int &loop_cur, int &loop_pre);
  bool detectLoopClosureSC(int &loop_cur, int &loop_pre, int &sc_shift);
  bool detectLoopClosureGPS(int &loop_cur, int &loop_pre);
  void performLoopClosure();

  // --- Publishing ---
  struct PublishCorrectedData_PoseSnapshot
  {
    Eigen::Isometry3d pose;
    rclcpp::Time timestamp;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };
  void publishCorrectedData();
  void publishLoopClosureMarkers();
  void publishGlobalMap(const std::vector<PublishCorrectedData_PoseSnapshot> &pose_snap,
                        const std::vector<pcl::PointCloud<PointType>::Ptr> &cloud_snap);

  // --- Map save ---
  using IsometryVec = std::vector<Eigen::Isometry3d, Eigen::aligned_allocator<Eigen::Isometry3d>>;
  void saveGraphMaps(const std::string &save_dir, float leaf_size);
  void autoSave();
  void savePCD(std::shared_ptr<c_lio::srv::SavePCD::Request> req,
               std::shared_ptr<c_lio::srv::SavePCD::Response> res);

  // --- TF ---
  void publishMapToOdomTF();

  // --- Utility ---
  gtsam::Pose3 isometryToGtsamPose(const Eigen::Isometry3d &iso);
  Eigen::Isometry3d gtsamPoseToIsometry(const gtsam::Pose3 &pose);

  // ==================== GTSAM ====================
  gtsam::NonlinearFactorGraph gtsam_graph_;
  gtsam::Values initial_estimate_;
  gtsam::ISAM2 *isam_;
  gtsam::Values isam_current_estimate_;
  Eigen::MatrixXd pose_covariance_;

  // ==================== ROS ====================
  // Subscribers
  rclcpp::Subscription<c_lio::msg::KeyframeStamped>::SharedPtr keyframe_sub_;
  rclcpp::CallbackGroup::SharedPtr keyframe_cb_group_;

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr deskewed_sub_;
  rclcpp::CallbackGroup::SharedPtr deskewed_cb_group_;

  rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr gps_sub_;
  rclcpp::CallbackGroup::SharedPtr gps_cb_group_;

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::CallbackGroup::SharedPtr odom_cb_group_;

  // Runtime mode mirror (from OdomNode's latched c_lio/mode). When false
  // (localization) all graph growth / loop closure / saving is paused.
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr mode_sub_;
  std::atomic<bool> mapping_active_{true};

  // Publishers
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr corrected_path_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr corrected_map_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr corrected_kf_pose_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr loop_closure_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr corrected_fusion_path_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr corrected_fusion_odom_pub_;

  // Service
  rclcpp::Service<c_lio::srv::SavePCD>::SharedPtr save_pcd_srv_;
  rclcpp::CallbackGroup::SharedPtr save_pcd_cb_group_;

  // TF
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  Eigen::Isometry3d T_map_odom_cached_ = Eigen::Isometry3d::Identity();
  rclcpp::Time tf_stamp_cached_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
  std::mutex tf_map_odom_mtx_;

  // Timers
  rclcpp::TimerBase::SharedPtr loop_timer_;
  rclcpp::TimerBase::SharedPtr auto_save_timer_;
  rclcpp::TimerBase::SharedPtr vis_timer_;
  rclcpp::TimerBase::SharedPtr tf_timer_;

  // ==================== Data ====================
  // Keyframes
  std::vector<Keyframe> keyframes_;
  std::mutex keyframes_mtx_;

  // KD-tree for spatial loop closure search (3D poses)
  pcl::PointCloud<pcl::PointXYZ>::Ptr keyframe_poses_3d_;
  pcl::KdTreeFLANN<pcl::PointXYZ>::Ptr kdtree_history_keyposes_;

  // Optimized poses (updated after iSAM2)
  std::vector<gtsam::Pose3> optimized_poses_;

  // Corrected fusion pose (KF fusion: odom differential + PGO correction)
  Eigen::Vector3d fusion_pos_ = Eigen::Vector3d::Zero();
  Eigen::Quaterniond fusion_q_ = Eigen::Quaterniond::Identity();
  Eigen::Vector3d fusion_P_ = Eigen::Vector3d(1e4, 1e4, 1e4); // position covariance diagonal
  Eigen::Isometry3d prev_odom_pose_;
  bool prev_odom_valid_ = false;
  // Latest corrected pose from PGO (measurement for KF update)
  Eigen::Vector3d corrected_pos_ = Eigen::Vector3d::Zero();
  Eigen::Quaterniond corrected_q_ = Eigen::Quaterniond::Identity();
  bool corrected_pose_updated_ = false;
  std::mutex correction_mtx_;
  nav_msgs::msg::Path corrected_fusion_path_;
  float fusion_odom_noise_; // process noise per meter of odom movement
  float fusion_gps_noise_;  // measurement noise from corrected pose

  // Loop closure queues
  std::vector<LoopConstraint> loop_queue_;
  std::mutex loop_queue_mtx_;
  std::map<int, int> loop_index_container_; // prevents duplicate loop closures

  // Flags
  std::atomic<bool> a_loop_is_closed_{false};
  std::atomic<bool> shutdown_saved_{false};

  // Deskewed scan buffer
  struct DeskewedScan
  {
    rclcpp::Time timestamp;
    pcl::PointCloud<PointType>::Ptr cloud;
  };
  std::deque<DeskewedScan> deskewed_buffer_;
  std::mutex deskewed_buffer_mtx_;
  static constexpr size_t DESKEWED_BUFFER_MAX = 30;

  // GPS buffer
  std::deque<GPSMeasurement> gps_buffer_;
  std::mutex gps_buffer_mtx_;
  static constexpr size_t GPS_BUFFER_MAX = 50000;
  std::unique_ptr<GeographicLib::LocalCartesian> gps_converter_;
  bool gps_origin_set_ = false;
  double last_kf_stamp_ = 0.0;
  double avg_kf_dt_ = 0.1;
  float gps_buffer_margin_;

  // ==================== Parameters ====================
  bool debug_;
  bool debug_print_;
  int debug_print_counter_ = 0;
  int gps_factor_count_ = 0;
  int lc_found_count_ = 0;
  int lc_rejected_count_ = 0;
  int poses_corrected_count_ = 0;
  std::string odom_frame_;
  std::string map_frame_;

  // Map correction (loop closure + GPS)
  bool map_correction_enabled_;

  // Loop closure detection
  int loop_detection_period_ms_;
  double history_keyframe_search_radius_;
  double history_keyframe_search_time_diff_;
  int history_keyframe_search_num_;
  double history_keyframe_fitness_score_;
  int min_keyframe_gap_;

  // SC++ fallback
  bool sc_enabled_;
  float sc_max_range_;
  float sc_distance_threshold_;
  float sc_ground_height_threshold_;
  int sc_search_window_;
  c_lio::AppearanceEngine appearance_;

  // Registration (ICP / GICP / NDT for loop closure)
  std::string lc_registration_method_; // "icp", "gicp", or "ndt"
  int lc_max_iterations_;
  double lc_max_corr_dist_;
  double lc_transformation_ep_;
  double lc_rotation_ep_;
  int lc_gicp_k_correspondences_;
  double ndt_resolution_;
  int ndt_num_threads_;

  // Voxel filter
  double voxel_leaf_size_;

  // Noise model
  double odom_noise_rot_;
  double odom_noise_trans_;
  double odom_prior_noise_rot_;
  double odom_prior_noise_trans_;
  double loop_noise_multiplier_;
  gtsam::Vector6 first_prior_variances_; // prior on X(0): rot(r,p,y) then trans(x,y,z)
  double loop_noise_min_variance_;
  std::string loop_robust_kernel_; // "none", "huber", "cauchy"
  double loop_robust_param_;

  // Ground plane constraint
  bool ground_enabled_;
  double ground_z_min_, ground_z_max_;   // body-frame z search band before the height is known
  double ground_z_window_;               // +/- band around the estimated sensor height
  double ground_sensor_height_;          // <= 0: estimate from the first detections
  int ground_height_init_count_;
  double ground_max_range_;
  double ground_box_x_ = 0.0;   // m, >0: footprint box along heading (with box_y)
  double ground_box_y_ = 0.0;   // m, sideways
  double ground_ransac_dist_;
  int ground_ransac_iters_;
  int ground_min_inliers_;
  double ground_max_tilt_deg_;
  double ground_assoc_angle_deg_;
  double ground_assoc_dist_;
  double ground_max_extent_;
  double ground_noise_normal_;
  double ground_noise_dist_;
  std::vector<double> ground_height_samples_;
  double ground_huber_k_;
  std::vector<GroundSegment> ground_segments_;  // guarded by keyframes_mtx_
  int ground_active_ = -1;                       // index into ground_segments_
  int ground_fail_count_ = 0;
  int ground_chain_count_ = 0;   // segment-to-segment links (ground/chain_max_dist)
  std::vector<double> ground_offsets_, ground_angles_; // odom-frame residual vs segment anchor
  gtsam::NonlinearFactorGraph extra_factors_;     // ground + loop + GPS, for rebuilds
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr ground_marker_pub_;

  // GPS
  bool gps_enabled_;
  std::string gps_topic_;
  double gps_cov_threshold_;
  double pose_cov_threshold_;
  bool use_gps_elevation_;
  float gps_min_accuracy_;
  float gps_min_noise_floor_;
  // Non-RTK GPS robustness (defaults = original behaviour)
  double gps_warmup_s_ = 0.0;       // s, ignore fixes this long after (re)acquisition (cold start, tunnel exit)
  double gps_reacq_gap_s_ = 5.0;    // s, gap between valid fixes that counts as a reacquisition
  double gps_yaw_calib_dist_ = 5.0; // m, displacement used for the ENU->odom yaw calibration
  std::string gps_robust_kernel_ = "none";
  double gps_robust_param_ = 1.0;
  double gps_last_valid_t_ = -1.0;
  double gps_reacq_t_ = -1.0;
  int gps_warmup_dropped_ = 0;
  Eigen::Vector3f gps_extrinsic_t_; // baselink2gps translation
  Eigen::Matrix3f gps_extrinsic_R_; // baselink2gps rotation
  // (reserved for future GPS Z offset tracking)
  // ENU→odom yaw alignment (auto-estimated)
  bool enu_yaw_calibrated_ = false;
  Eigen::Matrix3f R_enu_to_odom_ = Eigen::Matrix3f::Identity();
  Eigen::Vector3f first_gps_enu_ = Eigen::Vector3f::Zero();
  Eigen::Vector3f first_odom_pos_ = Eigen::Vector3f::Zero();
  int enu_calib_kf_idx_ = -1;
  std::string gps_gating_mode_;
  float gps_lc_search_radius_;
  // Loop closure for long/large loops with non-RTK GPS (defaults = original behaviour)
  double gps_lc_min_time_gap_ = -1.0;   // s, GPS candidate must be at least this much older (<0: search_time_diff)
  bool gps_lc_fused_cloud_ = true;      // true: build LC clouds from GPS-fused poses (RTK); false: graph poses
  bool lc_distance_first_ = false;      // true: distance -> GPS -> SC++; false: GPS -> distance -> SC++
  double lc_coarse_max_corr_ = 0.0;     // m, >0: coarse registration stage (large basin) before the fine one
  double lc_coarse_voxel_ = 1.0;        // m, voxel of the coarse stage
  double lc_min_inlier_ratio_ = 0.0;    // >0: fraction of source points within lc_inlier_dist_ after alignment
  double lc_inlier_dist_ = 0.5;         // m
  double lc_max_correction_z_ = 0.0;   // m, >0: max_correction applies to xy only, z limited by this
  bool lc_search_2d_ = false;
  double lc_max_rot_correction_deg_ = 0.0; // deg, >0: reject loops that rotate the keyframe more than this           // distance candidates by horizontal distance (z drift tolerant)
  double gps_elevation_sigma_ = 0.0;    // m, >0: z sigma of GPS factors (weak altitude anchor)
  double ground_chain_max_dist_ = 0.0;  // m, >0: link consecutive coplanar ground segments
  double lc_max_correction_ = 0.0;      // m, >0: reject loop corrections larger than this
  bool lc_global_reg_ = false;          // FPFH + RANSAC initial guess for long loops
  double lc_global_min_dt_ = 120.0;     // s, time gap from which global registration is used
  double lc_fpfh_voxel_ = 0.5;
  double lc_fpfh_normal_r_ = 1.0;
  double lc_fpfh_feature_r_ = 2.5;
  double lc_ransac_max_corr_ = 1.5;
  double lc_ransac_inlier_frac_ = 0.25;
  int lc_ransac_iters_ = 50000;
  float fused_drift_rate_;

  // Fused pose state (Eagleye-style GPS+odom dead-reckoning)
  int last_gps_kf_idx_ = -1;
  Eigen::Isometry3d last_gps_fused_pose_ = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d last_gps_odom_pose_ = Eigen::Isometry3d::Identity();
  float last_gps_accuracy_ = 5.0f;

  // iSAM2 / Batch
  double isam_relinearize_threshold_;
  int isam_relinearize_skip_;
  bool batch_optimization_;
  int batch_optimization_interval_;

  // Map save / TF
  std::string map_mode_;
  std::string tf_map_odom_source_; // "odom" or "lio_sam_opt"
  std::string map_path_;
  double map_voxel_size_;
  double auto_save_interval_;
  double publish_interval_;
  double global_map_vis_radius_;
};

#endif // C_LIO_LIO_SAM_MAP_OPTIMIZATION_H
