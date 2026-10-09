/***********************************************************
 *                                                         *
 * Copyright (c)                                           *
 *                                                         *
 * The Verifiable & Control-Theoretic Robotics (VECTR) Lab *
 * University of California, Los Angeles                   *
 *                                                         *
 * Authors: Kenny J. Chen, Ryan Nemiroff, Brett T. Lopez   *
 *          Azzam Wildan M (SCLC extensions)               *
 * Contact: {kennyjchen, ryguyn, btlopez}@ucla.edu         *
 *                                                         *
 ***********************************************************/

#include "c_lio/odom/odom.h"
#include "c_lio/odom/utils.h"
#include "c_lio/odom/kfdb_io.h"

#include <queue>
#include <filesystem>

#include "rclcpp/qos.hpp"

// Global pointer for KFDB atexit handler
std::atomic<c_lio::OdomNode *> g_odom_node{nullptr};

c_lio::FusionMethod c_lio::parseFusionMethod(const std::string &s)
{
  if (s == "kf" || s == "KF")
    return c_lio::FusionMethod::KF;
  if (s == "ekf" || s == "EKF")
    return c_lio::FusionMethod::EKF;
  if (s == "graph" || s == "GRAPH")
    return c_lio::FusionMethod::GRAPH;
  return c_lio::FusionMethod::GEO;
}

c_lio::MotionModelType c_lio::parseMotionModelType(const std::string &s)
{
  if (s == "ackermann" || s == "ACKERMANN")
    return c_lio::MotionModelType::ACKERMANN;
  if (s == "diff_drive" || s == "DIFF_DRIVE")
    return c_lio::MotionModelType::DIFF_DRIVE;
  if (s == "holonomic" || s == "HOLONOMIC")
    return c_lio::MotionModelType::HOLONOMIC;
  return c_lio::MotionModelType::NONE;
}

static void odomAtexitSave()
{
  auto *node = g_odom_node.exchange(nullptr);
  if (node)
  {
    node->saveKeyframeDatabase();
    node->saveCorrectedKeyframeDatabase();
  }
}

c_lio::OdomNode::OdomNode(const rclcpp::NodeOptions &options)
    : Node("c_lio_odom_node", options)
{

  this->getParams();

  RCLCPP_INFO(this->get_logger(), "[odom] Constructor started, map_path='%s', relocalize=%d, map_mode='%s'",
              this->map_path_.c_str(), static_cast<int>(this->relocalize_), this->map_mode_.c_str());

  this->num_threads_ = omp_get_max_threads();

  this->c_lio_initialized = false;
  this->first_valid_scan = false;
  this->first_imu_received = false;
  if (this->imu_calibrate_)
  {
    this->imu_calibrated = false;
  }
  else
  {
    this->imu_calibrated = true;
  }
  this->deskew_status = false;
  this->deskew_size = 0;

  this->lidar_cb_group = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  auto lidar_sub_opt = rclcpp::SubscriptionOptions();
  lidar_sub_opt.callback_group = this->lidar_cb_group;
  this->lidar_sub = this->create_subscription<sensor_msgs::msg::PointCloud2>("pointcloud", rclcpp::SensorDataQoS(),
                                                                             std::bind(&c_lio::OdomNode::callbackPointCloud, this, std::placeholders::_1), lidar_sub_opt);

  this->imu_cb_group = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  auto imu_sub_opt = rclcpp::SubscriptionOptions();
  imu_sub_opt.callback_group = this->imu_cb_group;
  this->imu_sub = this->create_subscription<sensor_msgs::msg::Imu>("imu", rclcpp::SensorDataQoS(),
                                                                   std::bind(&c_lio::OdomNode::callbackImu, this, std::placeholders::_1), imu_sub_opt);

  this->odom_pub = this->create_publisher<nav_msgs::msg::Odometry>("odom", 1);
  if (this->publish_2d_odom_enabled_)
    this->odom_2d_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("odom_2d", 1);
  this->pose_pub = this->create_publisher<geometry_msgs::msg::PoseStamped>("pose", 1);
  this->scan_pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("scan_pose", 100);
  this->path_pub = this->create_publisher<nav_msgs::msg::Path>("path", 1);
  this->kf_pose_pub = this->create_publisher<geometry_msgs::msg::PoseArray>("kf_pose", 1);
  this->kf_cloud_pub = this->create_publisher<sensor_msgs::msg::PointCloud2>("kf_cloud", 10);
  this->deskewed_pub = this->create_publisher<sensor_msgs::msg::PointCloud2>("deskewed", 1);
  this->deskewed_raw_pub = this->create_publisher<sensor_msgs::msg::PointCloud2>("deskewed_raw", 1);
  this->kf_stamped_pub = this->create_publisher<c_lio::msg::KeyframeStamped>("kf_stamped", 10);
  this->imu_debug_markers_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("imu_debug_markers", 1);

  this->br = std::make_shared<tf2_ros::TransformBroadcaster>(*this);

  // Per-timer callback groups (see odom.h) so the heavy localization timers and
  // the 100Hz publish timer don't serialize in the default group.
  this->continuous_localize_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  this->submap_loc_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  this->fast_pub_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  this->aux_timer_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

  this->publish_timer = this->create_wall_timer(std::chrono::duration<double>(0.01),
                                                std::bind(&c_lio::OdomNode::publishPose, this),
                                                this->fast_pub_cb_group_);

  // Occupancy grid publisher + timer
  if (this->occupancy_grid_enabled_)
  {
    this->occupancy_grid_pub_ = this->create_publisher<nav_msgs::msg::OccupancyGrid>(
        "occupancy_grid", rclcpp::QoS(5));

    double og_rate = 5.0;
    c_lio::declare_param(this, "occupancy_grid/update_rate", og_rate, 5.0);

    this->occupancy_grid_timer_ = this->create_wall_timer(
        std::chrono::duration<double>(1.0 / og_rate),
        std::bind(&c_lio::OdomNode::publishOccupancyGrid, this),
        this->aux_timer_cb_group_);

    RCLCPP_INFO(this->get_logger(), "Occupancy grid enabled: rate=%.1fHz", og_rate);
  }

  // External odometry subscriber
  if (this->ext_odom_enabled_)
  {
    this->ext_odom_cb_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);
    auto odom_sub_opt = rclcpp::SubscriptionOptions();
    odom_sub_opt.callback_group = this->ext_odom_cb_group_;
    this->ext_odom_sub_ = this->create_subscription<geometry_msgs::msg::TwistWithCovarianceStamped>(
        this->ext_odom_topic_, rclcpp::SensorDataQoS(),
        std::bind(&c_lio::OdomNode::callbackExternalOdom, this, std::placeholders::_1),
        odom_sub_opt);
  }

  // Classic localization sub-mode: own timer (independent of the scan
  // callback) + optional unlocalized_odom subscriber (Case B; Case A reads
  // latest_scan_T_ instead — see odom_classic_mode.cc).
  if (this->submap_method_param_ == "classic")
  {
    this->classic_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    this->classic_localization_timer_ = this->create_wall_timer(
        std::chrono::duration<double>(1.0 / this->classic_routine_rate_hz_),
        std::bind(&c_lio::OdomNode::classic_localization_routine, this),
        this->classic_cb_group_);

    if (!this->classic_unlocalized_odom_topic_.empty())
    {
      this->unlocalized_odom_cb_group_ = this->create_callback_group(
          rclcpp::CallbackGroupType::MutuallyExclusive);
      auto unlocalized_odom_opt = rclcpp::SubscriptionOptions();
      unlocalized_odom_opt.callback_group = this->unlocalized_odom_cb_group_;
      this->unlocalized_odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
          this->classic_unlocalized_odom_topic_, rclcpp::SensorDataQoS(),
          std::bind(&c_lio::OdomNode::callbackUnlocalizedOdom, this, std::placeholders::_1),
          unlocalized_odom_opt);

      RCLCPP_INFO(this->get_logger(), "[classic] subscribing to unlocalized_odom on '%s'",
                  this->classic_unlocalized_odom_topic_.c_str());
    }

    RCLCPP_INFO(this->get_logger(), "[classic] routine timer started @ %.1f Hz",
                this->classic_routine_rate_hz_);
  }

  // GPS subscriber
  if (this->gps_enabled_)
  {
    this->gps_cb_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);
    auto gps_sub_opt = rclcpp::SubscriptionOptions();
    gps_sub_opt.callback_group = this->gps_cb_group_;
    this->gps_sub_ = this->create_subscription<sensor_msgs::msg::NavSatFix>(
        this->gps_topic_, rclcpp::SensorDataQoS(),
        std::bind(&c_lio::OdomNode::callbackGPS, this, std::placeholders::_1),
        gps_sub_opt);

    this->static_tf_broadcaster_ =
        std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);

    // If origin param is set, initialize converter immediately
    if (this->gps_origin_param_lat_ != 0.0 || this->gps_origin_param_lon_ != 0.0)
    {
      this->gps_origin_lat_ = this->gps_origin_param_lat_;
      this->gps_origin_lon_ = this->gps_origin_param_lon_;
      this->gps_origin_alt_ = this->gps_origin_param_alt_;
      this->gps_converter_ = std::make_unique<GeographicLib::LocalCartesian>(
          this->gps_origin_lat_, this->gps_origin_lon_, this->gps_origin_alt_);
      this->gps_origin_set_ = true;
    }

    RCLCPP_INFO(this->get_logger(), "GPS enabled: topic='%s', origin=[%.6f,%.6f,%.1f]%s",
                this->gps_topic_.c_str(), this->gps_origin_param_lat_,
                this->gps_origin_param_lon_, this->gps_origin_param_alt_,
                this->gps_origin_set_ ? " (from param)" : " (will use first fix)");
  }

  this->T = Eigen::Matrix4f::Identity();
  this->T_prior = Eigen::Matrix4f::Identity();
  this->T_corr = Eigen::Matrix4f::Identity();

  this->origin = Eigen::Vector3f(0., 0., 0.);
  this->state.p = Eigen::Vector3f(0., 0., 0.);
  this->state.q = Eigen::Quaternionf(1., 0., 0., 0.);
  this->state.v.lin.b = Eigen::Vector3f(0., 0., 0.);
  this->state.v.lin.w = Eigen::Vector3f(0., 0., 0.);
  this->state.v.ang.b = Eigen::Vector3f(0., 0., 0.);
  this->state.v.ang.w = Eigen::Vector3f(0., 0., 0.);

  this->lidarPose.p = Eigen::Vector3f(0., 0., 0.);
  this->lidarPose.q = Eigen::Quaternionf(1., 0., 0., 0.);
  this->prev_lidarPose_.p = Eigen::Vector3f(0., 0., 0.);
  this->prev_lidarPose_.q = Eigen::Quaternionf(1., 0., 0., 0.);

  this->imu_meas.stamp = 0.;
  this->imu_meas.ang_vel[0] = 0.;
  this->imu_meas.ang_vel[1] = 0.;
  this->imu_meas.ang_vel[2] = 0.;
  this->imu_meas.lin_accel[0] = 0.;
  this->imu_meas.lin_accel[1] = 0.;
  this->imu_meas.lin_accel[2] = 0.;

  this->imu_buffer.set_capacity(this->imu_buffer_size_);
  this->first_imu_stamp = 0.;
  this->prev_imu_stamp = 0.;

  this->original_scan = std::make_shared<const pcl::PointCloud<PointType>>();
  this->deskewed_scan = std::make_shared<const pcl::PointCloud<PointType>>();
  this->current_scan = std::make_shared<const pcl::PointCloud<PointType>>();
  this->submap_cloud = std::make_shared<const pcl::PointCloud<PointType>>();

  this->num_processed_keyframes = 0;

  this->submap_hasChanged = true;
  this->submap_kf_idx_prev.clear();
  this->new_submap_is_ready = false;
  this->main_loop_running = false;

  this->first_scan_stamp = 0.;
  this->elapsed_time = 0.;
  this->length_traversed;

  this->convex_hull.setDimension(3);
  this->concave_hull.setDimension(3);
  this->concave_hull.setAlpha(this->keyframe_thresh_dist_);
  this->concave_hull.setKeepInformation(true);

  // Initialize registration engine
  {
    double kernel_scale = 0.0;
    if (this->registration_method_ == "robust_icp" || this->registration_method_ == "robust_icp_cuda")
      c_lio::declare_param(this, "odom/robust_icp/kernel_scale", kernel_scale, 0.0);

    c_lio::RegistrationParams rp;
    rp.gicp_k_correspondences = this->gicp_k_correspondences_;
    rp.gicp_max_corr_dist = this->gicp_max_corr_dist_;
    rp.gicp_max_iter = this->gicp_max_iter_;
    rp.gicp_transformation_ep = this->gicp_transformation_ep_;
    rp.gicp_rotation_ep = this->gicp_rotation_ep_;
    rp.gicp_init_lambda_factor = this->gicp_init_lambda_factor_;
    rp.gicp_gpu_voxel_size = this->vf_res_ > 0.0 ? static_cast<float>(this->vf_res_) : 0.5f;
    rp.ndt_resolution = static_cast<float>(this->ndt_resolution_);
    rp.ndt_num_threads = this->ndt_num_threads_;
    rp.ndt_search_method = this->ndt_search_method_;
    rp.ndt_step_size = this->ndt_step_size_;
    rp.robust_icp_kernel_scale = kernel_scale;

    auto method = c_lio::parseRegistrationMethod(this->registration_method_);
    this->engine_.init(method, rp, this->get_logger());
    this->engine_temp_.init(method, rp, this->get_logger());

    RCLCPP_INFO(this->get_logger(), "[odom] Registration method: %s",
                c_lio::registrationMethodToString(method).c_str());
  }

  // Voxel hash map submap allocation (must follow engine_.init() so the
  // compat check sees the real engine, not default-constructed GICP).
  if (this->submap_method_ == "voxel_hash_map")
  {
    double vm_voxel_size = 1.0, vm_max_dist = 100.0;
    int vm_max_pts = 20;
    c_lio::declare_param(this, "odom/submap/voxel_hash_map/voxel_size", vm_voxel_size, 1.0);
    c_lio::declare_param(this, "odom/submap/voxel_hash_map/max_distance", vm_max_dist, 100.0);
    c_lio::declare_param(this, "odom/submap/voxel_hash_map/max_points_per_voxel", vm_max_pts, 20);

    if (this->engine_.needsCovariances())
    {
      RCLCPP_WARN(this->get_logger(),
                  "[odom] %s incompatible with voxel_hash_map (no covariances), falling back to keyframe submap",
                  this->registration_method_.c_str());
      this->submap_method_ = "keyframe";
    }
    else
    {
      this->voxel_map_ = std::make_unique<c_lio::VoxelHashMap>(vm_voxel_size, vm_max_dist, vm_max_pts);
      RCLCPP_INFO(this->get_logger(),
                  "[odom] Using voxel hash map submap (voxel=%.2fm, max_dist=%.0fm, max_pts=%d)",
                  vm_voxel_size, vm_max_dist, vm_max_pts);
    }
  }

  this->geo.first_opt_done = false;
  this->geo.prev_vel = Eigen::Vector3f(0., 0., 0.);

  // Initialize KF covariance. Also done for GRAPH mode: propagateStateKF()
  // runs unconditionally alongside graph fusion (see propagateState()) so
  // updateStateGraph() can fall back to a warm, never-cold-started
  // updateStateKF() after repeated graph-solver failures — see Phase 5/6
  // design notes in graph_fusion.h.
  if (this->fusion_method_ == c_lio::FusionMethod::KF || this->fusion_method_ == c_lio::FusionMethod::GRAPH)
  {
    this->kf_P_.setZero();
    float p_pos = 1.0f, p_vel = 1.0f, p_rot = 0.01f, p_ba = 0.25f, p_bg = 0.01f;
    this->kf_P_.diagonal() << p_pos, p_pos, p_pos,
        p_vel, p_vel, p_vel,
        p_rot, p_rot, p_rot,
        p_ba, p_ba, p_ba,
        p_bg, p_bg, p_bg;
    this->kf_initialized_ = true;
    RCLCPP_INFO(this->get_logger(), "[odom] KF covariance initialized (15x15)");
  }

  // Initialize EKF
  if (this->fusion_method_ == c_lio::FusionMethod::EKF)
  {
    this->ekf_.init(this->ekf_params_);
    RCLCPP_INFO(this->get_logger(), "[odom] Error-State EKF initialized (15-state)");
  }

  // Initialize GTSAM IMU preintegration (only when gtsam mode)
  if (this->imu_preintegration_mode_ == "gtsam")
  {
    // Always use full gravity for GTSAM — if IMU is gravity-removed,
    // callbackImu() already adds +g back, so GTSAM needs to subtract it
    double gravity_for_gtsam = this->gravity_;
    auto params = boost::make_shared<gtsam::PreintegrationParams>(gtsam::Vector3(0, 0, -gravity_for_gtsam));
    this->gtsam_imu_params_ = params;

    // Use KF/EKF sigma params for noise (or geo defaults)
    double sa = (this->fusion_method_ == c_lio::FusionMethod::KF) ? this->kf_sigma_accel_ : 0.1;
    double sg = (this->fusion_method_ == c_lio::FusionMethod::KF) ? this->kf_sigma_gyro_ : 0.01;
    params->accelerometerCovariance = sa * sa * gtsam::I_3x3;
    params->gyroscopeCovariance = sg * sg * gtsam::I_3x3;
    params->integrationCovariance = 1e-8 * gtsam::I_3x3;

    this->gtsam_bias_ = gtsam::imuBias::ConstantBias();
    this->imu_preintegration_ = boost::make_shared<gtsam::PreintegratedImuMeasurements>(
        params, this->gtsam_bias_);
    this->gtsam_nav_state_ = gtsam::NavState();
    this->gtsam_imu_initialized_ = false;

    RCLCPP_INFO(this->get_logger(), "[odom] GTSAM IMU preintegration initialized (gravity=%.2f for GTSAM)", gravity_for_gtsam);
  }

  // Initialize graph-fusion's OWN raw-IMU preintegration accumulator. Built
  // whenever fusion_method_==GRAPH regardless of odom/imu/preintegration —
  // that param only controls the OTHER (state.b-corrected) accumulator above,
  // used by GEO/KF/EKF. See ImuMeas::lin_accel_raw/ang_vel_raw in odom.h.
  if (this->fusion_method_ == c_lio::FusionMethod::GRAPH)
  {
    auto gparams = boost::make_shared<gtsam::PreintegrationParams>(gtsam::Vector3(0, 0, -this->gravity_));
    gparams->accelerometerCovariance =
        this->graph_fusion_params_.sigma_accel * this->graph_fusion_params_.sigma_accel * gtsam::I_3x3;
    gparams->gyroscopeCovariance =
        this->graph_fusion_params_.sigma_gyro * this->graph_fusion_params_.sigma_gyro * gtsam::I_3x3;
    gparams->integrationCovariance = 1e-8 * gtsam::I_3x3;
    this->graph_imu_params_ = gparams;
    this->graph_bias_estimate_ = gtsam::imuBias::ConstantBias();
    this->graph_imu_preintegration_ = boost::make_shared<gtsam::PreintegratedImuMeasurements>(
        gparams, this->graph_bias_estimate_);
    RCLCPP_INFO(this->get_logger(), "[odom] Graph-fusion IMU preintegration initialized (gravity=%.2f)", this->gravity_);
  }

  pcl::console::setVerbosityLevel(pcl::console::L_ERROR);

  this->crop.setNegative(true);
  this->crop.setMin(Eigen::Vector4f(-this->crop_size_, -this->crop_size_, -this->crop_size_, 1.0));
  this->crop.setMax(Eigen::Vector4f(this->crop_size_, this->crop_size_, this->crop_size_, 1.0));

  this->voxel.setLeafSize(this->vf_res_, this->vf_res_, this->vf_res_);
  // Dedicated instance for classic mode — see classic_voxel_'s comment in
  // odom.h for why this can't share `voxel` with preprocessPoints().
  this->classic_voxel_.setLeafSize(this->vf_res_, this->vf_res_, this->vf_res_);

  // Reserve capacity for grow-only vectors to prevent reallocation during concurrent access
  // (these are pushed from callbacks and read from other threads)
  this->comp_times.reserve(100000);
  this->lidar_rates.reserve(100000);
  this->imu_rates.reserve(500000);
  this->cpu_percents.reserve(100000);
  this->metrics.spaciousness.reserve(100000);
  this->metrics.density.reserve(100000);
  this->trajectory.reserve(100000);
  this->path_ros.poses.reserve(100000);
  this->kf_pose_ros.poses.reserve(100000);

  this->metrics.spaciousness.push_back(0.);
  this->metrics.density.push_back(this->gicp_max_corr_dist_);

  // CPU Specs
  char CPUBrandString[0x40];
  memset(CPUBrandString, 0, sizeof(CPUBrandString));

  this->cpu_type = "";

#ifdef HAS_CPUID
  unsigned int CPUInfo[4] = {0, 0, 0, 0};
  __cpuid(0x80000000, CPUInfo[0], CPUInfo[1], CPUInfo[2], CPUInfo[3]);
  unsigned int nExIds = CPUInfo[0];
  for (unsigned int i = 0x80000000; i <= nExIds; ++i)
  {
    __cpuid(i, CPUInfo[0], CPUInfo[1], CPUInfo[2], CPUInfo[3]);
    if (i == 0x80000002)
      memcpy(CPUBrandString, CPUInfo, sizeof(CPUInfo));
    else if (i == 0x80000003)
      memcpy(CPUBrandString + 16, CPUInfo, sizeof(CPUInfo));
    else if (i == 0x80000004)
      memcpy(CPUBrandString + 32, CPUInfo, sizeof(CPUInfo));
  }
  this->cpu_type = CPUBrandString;
  boost::trim(this->cpu_type);
#endif

  FILE *file;
  struct tms timeSample;
  char line[128];

  this->lastCPU = times(&timeSample);
  this->lastSysCPU = timeSample.tms_stime;
  this->lastUserCPU = timeSample.tms_utime;

  file = fopen("/proc/cpuinfo", "r");
  this->numProcessors = 0;
  while (fgets(line, 128, file) != nullptr)
  {
    if (strncmp(line, "processor", 9) == 0)
      this->numProcessors++;
  }
  fclose(file);

  // Runtime control services
  this->service_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  this->set_mode_srv_ = this->create_service<c_lio::srv::SetMode>(
      "c_lio_odom/set_mode",
      std::bind(&c_lio::OdomNode::srvSetMode, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, this->service_cb_group_);
  this->relocalize_srv_ = this->create_service<c_lio::srv::Relocalize>(
      "c_lio_odom/relocalize",
      std::bind(&c_lio::OdomNode::srvRelocalize, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, this->service_cb_group_);
  this->set_pose_srv_ = this->create_service<c_lio::srv::SetPose>(
      "c_lio_odom/set_pose",
      std::bind(&c_lio::OdomNode::srvSetPose, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, this->service_cb_group_);
  this->get_state_srv_ = this->create_service<c_lio::srv::GetState>(
      "c_lio_odom/get_state",
      std::bind(&c_lio::OdomNode::srvGetState, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, this->service_cb_group_);
  this->new_map_srv_ = this->create_service<c_lio::srv::NewMap>(
      "c_lio_odom/new_map",
      std::bind(&c_lio::OdomNode::srvNewMap, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, this->service_cb_group_);
  this->new_map_w_zero_srv_ = this->create_service<c_lio::srv::NewMapWZero>(
      "c_lio_odom/new_map_w_zero",
      std::bind(&c_lio::OdomNode::srvNewMapWZero, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, this->service_cb_group_);

  // SavePCD clients (calls MapNode + GraphSlam save services)
  this->save_pcd_client_ = this->create_client<c_lio::srv::SavePCD>(
      "save_pcd_map", rmw_qos_profile_services_default, this->service_cb_group_);
  this->save_corrected_pcd_client_ = this->create_client<c_lio::srv::SavePCD>(
      "save_corrected_pcd", rmw_qos_profile_services_default, this->service_cb_group_);

  // Subscribe to corrected keyframe poses from lio_sam_opt
  this->corrected_kf_poses_sub_ = this->create_subscription<geometry_msgs::msg::PoseArray>(
      "corrected_kf_poses", 10,
      [this](const geometry_msgs::msg::PoseArray::SharedPtr msg)
      {
        std::lock_guard<std::mutex> lock(this->corrected_kf_poses_mutex_);
        this->corrected_kf_poses_ = msg->poses;
      });

  // RViz "2D Pose Estimate" → relocalization guess (refined against prior map).
  // Always subscribed; the handler ignores it outside localization mode.
  // Dedicated callback group so heavy localization timers (continuous/submap
  // localize, sharing the default group) can't starve it — otherwise only the
  // first click gets serviced and later clicks are silently dropped.
  this->initialpose_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  rclcpp::SubscriptionOptions initialpose_opt;
  initialpose_opt.callback_group = this->initialpose_cb_group_;
  this->initialpose_sub_ = this->create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/initialpose", 10,
      std::bind(&c_lio::OdomNode::callbackInitialPose, this, std::placeholders::_1),
      initialpose_opt);

  // Mode broadcast so lio_sam_opt mirrors mapping/localization at runtime.
  // Must be volatile: this container uses intra-process comms (transient_local
  // is rejected there). Initial mode is synced via the map/mode param on both
  // nodes; this topic only carries runtime SetMode changes (both nodes already up).
  this->mode_pub_ = this->create_publisher<std_msgs::msg::String>(
      "c_lio/mode", rclcpp::QoS(10));

  // Debug publisher for the loaded frozen map (RViz visualization).
  this->prior_map_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
      "c_lio/prior_map", rclcpp::QoS(1));

  // scan↔prior-map match score (mean residual in m at the current pose; lower =
  // better). Published from continuousLocalize(); tells if the pose is correct
  // relative to the map (unlike odometry fitness, which only checks self-submap).
  this->scan_match_pub_ = this->create_publisher<std_msgs::msg::Float32>(
      "c_lio/odom_node/scan_match_score", rclcpp::QoS(10));

  // Map load
  this->prior_map_pose_set_ = false;
  this->num_prior_keyframes_ = 0;
  this->use_prior_map_ = false;
  this->relocalized_ = false;
  this->sc_attempt_count_ = 0;
  this->last_reloc_fitness_ = -1.0;

  if (!this->map_path_.empty())
  {
    // A usable map exists if the raw .pcd is present, OR (when use_corrected)
    // the _corrected.pcd is present. loadPriorMap() resolves which one to load.
    bool map_exists = std::ifstream(this->map_path_).good();
    if (!map_exists && this->use_corrected_)
    {
      size_t dot = this->map_path_.rfind(".pcd");
      std::string corrected = (dot != std::string::npos)
                                  ? this->map_path_.substr(0, dot) + "_corrected.pcd"
                                  : this->map_path_ + "_corrected.pcd";
      map_exists = std::ifstream(corrected).good();
    }

    if (map_exists)
    {
      this->use_prior_map_ = true;
      this->loadPriorMap();
    }
    else
    {
      RCLCPP_INFO(this->get_logger(), "No existing map at '%s' (or _corrected), starting fresh",
                  this->map_path_.c_str());
    }
  }

  // Debug: periodically publish the loaded frozen map for RViz (2D Pose Estimate).
  if (this->use_prior_map_ && this->prior_map_pub_interval_ms_ > 0 &&
      this->prior_map_cloud_ && !this->prior_map_cloud_->empty())
  {
    // Downsample ONCE to a coarse cache so each publish (and RViz) stays light.
    this->prior_map_debug_cloud_ = std::make_shared<pcl::PointCloud<PointType>>();
    if (this->prior_map_pub_leaf_ > this->map_voxel_size_)
    {
      pcl::VoxelGrid<PointType> vg;
      float lf = static_cast<float>(this->prior_map_pub_leaf_);
      vg.setLeafSize(lf, lf, lf);
      vg.setInputCloud(this->prior_map_cloud_);
      vg.filter(*this->prior_map_debug_cloud_);
    }
    else
    {
      *this->prior_map_debug_cloud_ = *this->prior_map_cloud_;
    }
    RCLCPP_INFO(this->get_logger(),
                "[odom] Prior-map debug cloud: %zu -> %zu pts (leaf=%.2fm), publishing on "
                "'c_lio/prior_map' every %d ms",
                this->prior_map_cloud_->size(), this->prior_map_debug_cloud_->size(),
                this->prior_map_pub_leaf_, this->prior_map_pub_interval_ms_);

    this->prior_map_pub_timer_ = this->create_wall_timer(
        std::chrono::milliseconds(this->prior_map_pub_interval_ms_),
        std::bind(&c_lio::OdomNode::publishPriorMap, this),
        this->aux_timer_cb_group_);
  }

  // Continuous localization init (Bayesian)
  this->T_map_odom_ = Eigen::Matrix4f::Identity();
  this->latest_scan_T_ = Eigen::Matrix4f::Identity();
  this->latest_scan_state_p_ = Eigen::Vector3f::Zero();
  this->latest_scan_state_q_ = Eigen::Quaternionf::Identity();
  this->latest_scan_time_ = 0.0;
  this->bayes_consecutive_accepts_ = 0;
  this->bayes_posterior_.clear();

  RCLCPP_INFO(this->get_logger(), "[c_lio_odom] map/tf_source='%s', map_mode='%s'",
              this->tf_map_odom_source_.c_str(), this->map_mode_.c_str());

  // Classic mode handles its own frozen-map correction (calc_scan_score()) —
  // don't also run the old continuous-localize feature while in localization
  // mode with classic configured (mapping-mode continuous-localize is
  // unrelated to classic, which is localization-only, so left unguarded).
  bool cl_enabled = this->continuous_localize_ && this->use_prior_map_ &&
                    ((this->map_mode_ == "localization" && this->submap_method_param_ != "classic") ||
                     (this->map_mode_ == "mapping" && this->continuous_localize_on_mapping_));
  if (cl_enabled)
  {
    // In mapping mode with prior map, mark position as known so continuousLocalize() runs
    if (this->map_mode_ == "mapping")
      this->relocalized_ = true;

    this->continuous_localize_timer_ = this->create_wall_timer(
        std::chrono::duration<double>(this->continuous_localize_interval_),
        std::bind(&c_lio::OdomNode::continuousLocalize, this),
        this->continuous_localize_cb_group_);

    // Publish confidence every tick so other nodes know alignment quality
    this->confidence_pub_ = this->create_publisher<std_msgs::msg::Float32>("localization_confidence", 10);

    // Subscriber to enable/disable global (Stage 2) correction
    this->global_correction_sub_ = this->create_subscription<std_msgs::msg::Bool>(
        "enable_global_correction", 10,
        [this](const std_msgs::msg::Bool::SharedPtr msg)
        {
          bool prev = this->enable_global_correction_.load();
          this->enable_global_correction_.store(msg->data);
          if (prev != msg->data)
          {
            RCLCPP_INFO(this->get_logger(), "[bayes] global correction %s",
                        msg->data ? "ENABLED" : "DISABLED (drift-only mode)");
            if (!msg->data)
            {
              // Reset consecutive when disabling — prevent stale reloc state
              this->bayes_consecutive_accepts_ = 0;
            }
          }
        });

    bool enable_global_default = true;
    c_lio::declare_param(this, "map/continuous_localize/enable_global_correction",
                        enable_global_default, true);
    this->enable_global_correction_.store(enable_global_default);

    RCLCPP_INFO(this->get_logger(), "Continuous localization enabled (%s mode): interval=%.1fs, fitness_thresh=%.2f, global_corr=%s",
                this->map_mode_.c_str(),
                this->continuous_localize_interval_, this->continuous_localize_fitness_thresh_,
                enable_global_default ? "on" : "off");
  }

  // Submap-based relocalization (GPS-denied alternative)
  this->submap_loc_state_ = SubmapLocState::IDLE;
  if (this->submap_loc_enabled_ && this->use_prior_map_ && this->map_mode_ == "localization")
  {
    this->initSubmapLocalization();
    this->submap_loc_timer_ = this->create_wall_timer(
        std::chrono::duration<double>(this->submap_loc_interval_),
        std::bind(&c_lio::OdomNode::submapLocalizeTick, this),
        this->submap_loc_cb_group_);
    if (!this->confidence_pub_)
      this->confidence_pub_ = this->create_publisher<std_msgs::msg::Float32>("localization_confidence", 10);
    RCLCPP_INFO(this->get_logger(), "Submap relocalization enabled: interval=%.1fs, group_size=%d, search_radius=%.1fm",
                this->submap_loc_interval_, this->submap_loc_group_size_, this->submap_loc_search_radius_);
  }

  // Register atexit handler for KFDB saving (mapping mode)
  if (this->map_mode_ == "mapping" && !this->map_path_.empty())
  {
    g_odom_node.store(this);
    std::atexit(odomAtexitSave);

    // Periodic KFDB auto-save: don't rely on a clean Ctrl+C. A hard kill now
    // loses at most one interval of keyframes instead of the whole session.
    if (this->kfdb_auto_save_interval_ > 0.)
    {
      this->kfdb_autosave_timer_ = this->create_wall_timer(
          std::chrono::duration<double>(this->kfdb_auto_save_interval_),
          [this]()
          {
            this->saveKeyframeDatabase();
            this->saveCorrectedKeyframeDatabase();
          },
          this->aux_timer_cb_group_);
      RCLCPP_INFO(this->get_logger(), "[odom] KFDB auto-save enabled: every %.1fs",
                  this->kfdb_auto_save_interval_);
    }
  }

  // Broadcast the startup mode (latched) so lio_sam_opt mirrors it.
  this->publishMode();
}

c_lio::OdomNode::~OdomNode()
{
  // Stop periodic auto-save and detach from the atexit handler before we run
  // the final save, so neither fires against a half-destroyed node.
  if (this->kfdb_autosave_timer_)
    this->kfdb_autosave_timer_->cancel();
  g_odom_node.store(nullptr);

  if (this->map_mode_ == "mapping" && !this->map_path_.empty())
  {
    this->saveKeyframeDatabase();
    this->saveCorrectedKeyframeDatabase();
  }
}

void c_lio::OdomNode::getParams()
{

  // Debug
  c_lio::declare_param(this, "debug/odom", this->debug_, false);
  c_lio::declare_param(this, "debug/print_odom", this->debug_print_, false);
  c_lio::declare_param(this, "deep_debug/odom", this->deep_debug_, false);
  c_lio::declare_param(this, "odom/use_2d_imu", this->use_2d_imu_, false);
  c_lio::declare_param(this, "odom/use_imu", this->use_imu_, true);

  // Version
  c_lio::declare_param(this, "version", this->version_, "0.0.0");

  // Frames
  c_lio::declare_param(this, "frames/odom", this->odom_frame, "odom");
  c_lio::declare_param(this, "frames/baselink", this->baselink_frame, "base_link");
  c_lio::declare_param(this, "frames/lidar", this->lidar_frame, "lidar");
  c_lio::declare_param(this, "frames/imu", this->imu_frame, "imu");

  // Deskew Flag
  c_lio::declare_param(this, "pointcloud/deskew", this->deskew_, true);

  // Gravity
  c_lio::declare_param(this, "odom/gravity", this->gravity_, 9.80665);

  // Compute time offset between lidar and imu
  c_lio::declare_param(this, "odom/computeTimeOffset", this->time_offset_, false);

  // IMU gravity removed: set true if IMU driver already removes gravity from accel
  // (accel Z ≈ 0 at rest instead of ≈ 9.8). C_LIO will add gravity back using IMU orientation.
  c_lio::declare_param(this, "odom/imu/gravityRemoved", this->imu_gravity_removed_, false);
  if (this->imu_gravity_removed_)
    RCLCPP_INFO(this->get_logger(), "[odom] IMU gravity-removed mode: will reconstruct raw accel from orientation");

  // IMU accel in g units: set true if IMU publishes linear_acceleration in g (1g = 9.80665 m/s^2)
  // instead of m/s^2. C_LIO will scale accel by gravity_ before any further processing.
  c_lio::declare_param(this, "odom/imu/accelInG", this->imu_accel_in_g_, false);
  if (this->imu_accel_in_g_)
    RCLCPP_INFO(this->get_logger(), "[odom] IMU accel-in-g mode: will scale linear_acceleration from g to m/s^2");

  // Keyframe Threshold
  c_lio::declare_param(this, "odom/keyframe/threshD", this->keyframe_thresh_dist_, 0.1);
  c_lio::declare_param(this, "odom/keyframe/threshR", this->keyframe_thresh_rot_, 1.0);
  // Warm-up grace period: skip keyframe capture for this long after the
  // first valid scan. Root-caused during a jitter investigation
  // (2026-09-02): on at least one real bag, the very first scans had ~3x
  // fewer points than steady-state (LiDAR still spinning up / stabilizing),
  // so the initial keyframe/submap was built from an unrepresentative sparse
  // cloud — once density normalized, GICP could never match the new dense
  // scans against that stale sparse submap again (no other symptom pointed
  // to this; only comparing first-scan vs steady-state point counts did).
  c_lio::declare_param(this, "odom/keyframe/warmup_sec", this->keyframe_warmup_sec_, 3.0);

  // Submap
  c_lio::declare_param(this, "odom/submap/method", this->submap_method_, std::string("keyframe"));
  c_lio::declare_param(this, "odom/submap/keyframe/knn", this->submap_knn_, 10);
  c_lio::declare_param(this, "odom/submap/keyframe/kcv", this->submap_kcv_, 10);
  c_lio::declare_param(this, "odom/submap/keyframe/kcc", this->submap_kcc_, 10);
  c_lio::declare_param(this, "odom/submap/recent/n", this->submap_recent_n_, 10);
  // Remember the configured method; in localization the effective method is
  // forced to "prior_map" (scan→frozen-map ROI) and restored on switch back.
  this->submap_method_param_ = this->submap_method_;

  // Classic localization sub-mode (odom/submap/method == "classic") params.
  // unlocalized_odom_topic left "" = no external odometry hardware wired up
  // yet — Case A reads the local keyframe pipeline's own this->T instead.
  c_lio::declare_param(this, "odom/classic/unlocalized_odom_topic", this->classic_unlocalized_odom_topic_, std::string(""));
  c_lio::declare_param(this, "odom/classic/unlocalized_odom_scale", this->classic_unlocalized_odom_scale_, 1.0);
  c_lio::declare_param(this, "odom/classic/routine_rate_hz", this->classic_routine_rate_hz_, 10.0);
  c_lio::declare_param(this, "odom/classic/max_corr_scan_score_threshold", this->classic_max_corr_scan_score_threshold_, 1.0);
  c_lio::declare_param(this, "odom/classic/max_corr_translation", this->classic_max_corr_translation_, 5.0);
  c_lio::declare_param(this, "odom/classic/max_corr_rotation_deg", this->classic_max_corr_rotation_deg_, 45.0);
  // Complementary filter blend weight (0..1) applied each fuse_odom() call —
  // 0 = never trust the registration measurement, 1 = snap fully to it.
  c_lio::declare_param(this, "odom/classic/kf/comp_alpha_pos", this->classic_kf_params_.comp_alpha_pos, 0.05);
  c_lio::declare_param(this, "odom/classic/kf/comp_alpha_rot", this->classic_kf_params_.comp_alpha_rot, 0.05);

  // Localization prior-map ROI submap parameters
  c_lio::declare_param(this, "odom/localization/roi_radius", this->loc_roi_radius_, 60.0);
  c_lio::declare_param(this, "odom/localization/roi_refresh_dist", this->loc_roi_refresh_dist_, 5.0);
  // Localization memory bound: # of recent live keyframes to keep clouds for
  // (older ones are freed). <=0 = unbounded.
  c_lio::declare_param(this, "odom/localization/keyframe_window", this->loc_keyframe_window_, 100);

  // NOTE: voxel_hash_map allocation + engine compat check is done in the
  // constructor AFTER engine_.init() (see OdomNode::OdomNode), so that the
  // check evaluates the real engine state instead of the default (GICP).

  // Dense map resolution
  c_lio::declare_param(this, "map/dense/filtered", this->densemap_filtered_, true);

  // Wait until movement to publish map
  c_lio::declare_param(this, "map/waitUntilMove", this->wait_until_move_, false);

  // Crop Box Filter
  c_lio::declare_param(this, "odom/preprocessing/cropBoxFilter/size", this->crop_size_, 1.0);

  // Voxel Grid Filter
  c_lio::declare_param(this, "pointcloud/voxelize", this->vf_use_, true);
  c_lio::declare_param(this, "odom/preprocessing/voxelFilter/res", this->vf_res_, 0.05);

  // GPU preprocessing (deskewing + voxel filter)
  c_lio::declare_param(this, "odom/preprocessing/gpu", this->gpu_preprocess_, false);
#if !C_LIO_HAS_CUDA
  if (this->gpu_preprocess_)
  {
    RCLCPP_WARN(this->get_logger(), "GPU preprocessing requested but CUDA not available, falling back to CPU");
    this->gpu_preprocess_ = false;
  }
#endif
  if (this->gpu_preprocess_)
    RCLCPP_INFO(this->get_logger(), "[odom] GPU preprocessing enabled (deskew + voxel filter)");

  // Prefilter (noise removal)
  {
    std::string prefilter_method;
    c_lio::declare_param(this, "odom/prefilter/method", prefilter_method, std::string("none"));
    c_lio::PrefilterParams pf_params;
    c_lio::declare_param(this, "odom/prefilter/mean_k", pf_params.mean_k, 10);
    c_lio::declare_param(this, "odom/prefilter/stddev_mul", pf_params.stddev_mul, 1.0);
    c_lio::declare_param(this, "odom/prefilter/radius", pf_params.radius, 0.5);
    c_lio::declare_param(this, "odom/prefilter/min_neighbors", pf_params.min_neighbors, 3);
    c_lio::declare_param(this, "odom/prefilter/dror_min_radius", pf_params.dror_min_radius, 0.1);
    c_lio::declare_param(this, "odom/prefilter/dror_max_radius", pf_params.dror_max_radius, 2.0);
    c_lio::declare_param(this, "odom/prefilter/dror_range_scale", pf_params.dror_range_scale, 0.01);
    c_lio::declare_param(this, "odom/prefilter/dror_min_neighbors", pf_params.dror_min_neighbors, 3);
    this->prefilter_.init(c_lio::parsePrefilterMethod(prefilter_method), pf_params);
    if (this->prefilter_.isEnabled())
      RCLCPP_INFO(this->get_logger(), "[odom] Prefilter: %s", prefilter_method.c_str());
  }

  // Adaptive Parameters
  c_lio::declare_param(this, "adaptive", this->adaptive_params_, true);

  // Extrinsics
  std::vector<double> t_default{0., 0., 0.};
  std::vector<double> R_default{1., 0., 0., 0., 1., 0., 0., 0., 1.};
  std::vector<double> rpy_default{0., 0., 0.};

  // Helper: RPY (degrees) → rotation matrix
  auto rpyToRotation = [](double roll_deg, double pitch_deg, double yaw_deg) -> Eigen::Matrix3f
  {
    float r = roll_deg * M_PI / 180.0;
    float p = pitch_deg * M_PI / 180.0;
    float y = yaw_deg * M_PI / 180.0;
    Eigen::Matrix3f R;
    R = Eigen::AngleAxisf(y, Eigen::Vector3f::UnitZ()) * Eigen::AngleAxisf(p, Eigen::Vector3f::UnitY()) * Eigen::AngleAxisf(r, Eigen::Vector3f::UnitX());
    return R;
  };

  // center of gravity to imu
  std::vector<double> baselink2imu_t, baselink2imu_R, baselink2imu_rpy;
  c_lio::declare_param(this, "extrinsics/baselink2imu/t", baselink2imu_t, t_default);
  c_lio::declare_param(this, "extrinsics/baselink2imu/rpy", baselink2imu_rpy, rpy_default);
  c_lio::declare_param(this, "extrinsics/baselink2imu/R", baselink2imu_R, R_default);
  this->extrinsics.baselink2imu.t =
      Eigen::Vector3f(baselink2imu_t[0], baselink2imu_t[1], baselink2imu_t[2]);
  if (baselink2imu_rpy != rpy_default)
  {
    // Use RPY (degrees) if specified
    this->extrinsics.baselink2imu.R = rpyToRotation(baselink2imu_rpy[0], baselink2imu_rpy[1], baselink2imu_rpy[2]);
    RCLCPP_INFO(this->get_logger(), "[odom] baselink2imu: rpy=[%.1f, %.1f, %.1f] deg",
                baselink2imu_rpy[0], baselink2imu_rpy[1], baselink2imu_rpy[2]);
  }
  else
  {
    // Fallback to rotation matrix
    this->extrinsics.baselink2imu.R =
        Eigen::Map<const Eigen::Matrix<float, -1, -1, Eigen::RowMajor>>(std::vector<float>(baselink2imu_R.begin(), baselink2imu_R.end()).data(), 3, 3);
  }
  this->extrinsics.baselink2imu_T = Eigen::Matrix4f::Identity();
  this->extrinsics.baselink2imu_T.block(0, 3, 3, 1) = this->extrinsics.baselink2imu.t;
  this->extrinsics.baselink2imu_T.block(0, 0, 3, 3) = this->extrinsics.baselink2imu.R;

  // center of gravity to lidar
  std::vector<double> baselink2lidar_t, baselink2lidar_R, baselink2lidar_rpy;
  c_lio::declare_param(this, "extrinsics/baselink2lidar/t", baselink2lidar_t, t_default);
  c_lio::declare_param(this, "extrinsics/baselink2lidar/rpy", baselink2lidar_rpy, rpy_default);
  c_lio::declare_param(this, "extrinsics/baselink2lidar/R", baselink2lidar_R, R_default);

  this->extrinsics.baselink2lidar.t =
      Eigen::Vector3f(baselink2lidar_t[0], baselink2lidar_t[1], baselink2lidar_t[2]);
  if (baselink2lidar_rpy != rpy_default)
  {
    // Use RPY (degrees) if specified
    this->extrinsics.baselink2lidar.R = rpyToRotation(baselink2lidar_rpy[0], baselink2lidar_rpy[1], baselink2lidar_rpy[2]);
    RCLCPP_INFO(this->get_logger(), "[odom] baselink2lidar: rpy=[%.1f, %.1f, %.1f] deg",
                baselink2lidar_rpy[0], baselink2lidar_rpy[1], baselink2lidar_rpy[2]);
  }
  else
  {
    // Fallback to rotation matrix
    this->extrinsics.baselink2lidar.R =
        Eigen::Map<const Eigen::Matrix<float, -1, -1, Eigen::RowMajor>>(std::vector<float>(baselink2lidar_R.begin(), baselink2lidar_R.end()).data(), 3, 3);
  }

  this->extrinsics.baselink2lidar_T = Eigen::Matrix4f::Identity();
  this->extrinsics.baselink2lidar_T.block(0, 3, 3, 1) = this->extrinsics.baselink2lidar.t;
  this->extrinsics.baselink2lidar_T.block(0, 0, 3, 3) = this->extrinsics.baselink2lidar.R;

  // IMU
  c_lio::declare_param(this, "odom/imu/calibration/accel", this->calibrate_accel_, true);
  c_lio::declare_param(this, "odom/imu/calibration/gyro", this->calibrate_gyro_, true);
  c_lio::declare_param(this, "odom/imu/calibration/time", this->imu_calib_time_, 3.0);
  c_lio::declare_param(this, "odom/imu/bufferSize", this->imu_buffer_size_, 2000);
  c_lio::declare_param(this, "odom/imu/differential_orientation", this->imu_differential_orientation_, false);
  c_lio::declare_param(this, "odom/imu/preintegration", this->imu_preintegration_mode_, std::string("simple"));

  std::vector<double> accel_default{0., 0., 0.};
  std::vector<double> prior_accel_bias;
  std::vector<double> gyro_default{0., 0., 0.};
  std::vector<double> prior_gyro_bias;

  c_lio::declare_param(this, "odom/imu/approximateGravity", this->gravity_align_, true);
  c_lio::declare_param(this, "imu/calibration", this->imu_calibrate_, true);
  c_lio::declare_param(this, "imu/intrinsics/accel/bias", prior_accel_bias, accel_default);
  c_lio::declare_param(this, "imu/intrinsics/gyro/bias", prior_gyro_bias, gyro_default);

  // scale-misalignment matrix
  std::vector<double> imu_sm_default{1., 0., 0., 0., 1., 0., 0., 0., 1.};
  std::vector<double> imu_sm;

  c_lio::declare_param(this, "imu/intrinsics/accel/sm", imu_sm, imu_sm_default);

  if (!this->imu_calibrate_)
  {
    this->state.b.accel[0] = prior_accel_bias[0];
    this->state.b.accel[1] = prior_accel_bias[1];
    this->state.b.accel[2] = prior_accel_bias[2];
    this->state.b.gyro[0] = prior_gyro_bias[0];
    this->state.b.gyro[1] = prior_gyro_bias[1];
    this->state.b.gyro[2] = prior_gyro_bias[2];
    this->imu_accel_sm_ = Eigen::Map<const Eigen::Matrix<float, -1, -1, Eigen::RowMajor>>(std::vector<float>(imu_sm.begin(), imu_sm.end()).data(), 3, 3);
  }
  else
  {
    this->state.b.accel = Eigen::Vector3f(0., 0., 0.);
    this->state.b.gyro = Eigen::Vector3f(0., 0., 0.);
    this->imu_accel_sm_ = Eigen::Matrix3f::Identity();
  }

  // Force off IMU-dependent features when use_imu=false
  if (!this->use_imu_)
  {
    this->deskew_ = false;
    this->imu_calibrate_ = false;
    this->gravity_align_ = false;
    this->calibrate_accel_ = false;
    this->calibrate_gyro_ = false;
    this->adaptive_params_ = false;
    RCLCPP_INFO(this->get_logger(), "[odom] use_imu=false: deskew/calibration/gravity/adaptive forced off");
  }

  // Registration method
  c_lio::declare_param(this, "odom/registration_method", this->registration_method_, std::string("gicp"));

  // NDT params
  c_lio::declare_param(this, "odom/ndt/resolution", this->ndt_resolution_, 2.0);
  c_lio::declare_param(this, "odom/ndt/num_threads", this->ndt_num_threads_, 4);
  c_lio::declare_param(this, "odom/ndt/search_method", this->ndt_search_method_, std::string("DIRECT7"));
  c_lio::declare_param(this, "odom/ndt/step_size", this->ndt_step_size_, 0.1);

  // GICP
  c_lio::declare_param(this, "odom/gicp/minNumPoints", this->gicp_min_num_points_, 100);
  c_lio::declare_param(this, "odom/gicp/kCorrespondences", this->gicp_k_correspondences_, 20);
  c_lio::declare_param(this, "odom/gicp/maxCorrespondenceDistance", this->gicp_max_corr_dist_,
                      std::sqrt(std::numeric_limits<double>::max()));
  c_lio::declare_param(this, "odom/gicp/maxIterations", this->gicp_max_iter_, 64);
  c_lio::declare_param(this, "odom/gicp/transformationEpsilon", this->gicp_transformation_ep_, 0.0005);
  c_lio::declare_param(this, "odom/gicp/rotationEpsilon", this->gicp_rotation_ep_, 0.0005);
  c_lio::declare_param(this, "odom/gicp/initLambdaFactor", this->gicp_init_lambda_factor_, 1e-9);

  // Geometric Observer
  c_lio::declare_param(this, "odom/geo/Kp", this->geo_Kp_, 1.0);
  c_lio::declare_param(this, "odom/geo/Kv", this->geo_Kv_, 1.0);
  c_lio::declare_param(this, "odom/geo/Kq", this->geo_Kq_, 1.0);
  c_lio::declare_param(this, "odom/geo/Kab", this->geo_Kab_, 1.0);
  c_lio::declare_param(this, "odom/geo/Kgb", this->geo_Kgb_, 1.0);
  c_lio::declare_param(this, "odom/geo/abias_max", this->geo_abias_max_, 1.0);
  c_lio::declare_param(this, "odom/geo/gbias_max", this->geo_gbias_max_, 1.0);

  // Fusion strategy: "geo", "kf", "ekf"
  {
    std::string fusion_method_str;
    c_lio::declare_param(this, "odom/fusion/method", fusion_method_str, std::string("geo"));
    this->fusion_method_ = c_lio::parseFusionMethod(fusion_method_str);
    RCLCPP_INFO(this->get_logger(), "[odom] Fusion method: %s", fusion_method_str.c_str());
  }


  // Pose safety gate
  c_lio::declare_param(this, "odom/fusion/gate/enabled", this->gate_enabled_, false);
  c_lio::declare_param(this, "odom/fusion/gate/fitness_threshold", this->gate_fitness_threshold_, 1.0);
  c_lio::declare_param(this, "odom/fusion/gate/min_spaciousness", this->gate_min_spaciousness_, 0.5);
  c_lio::declare_param(this, "odom/fusion/gate/max_translation", this->gate_max_translation_, 5.0);
  c_lio::declare_param(this, "odom/fusion/gate/max_rotation_deg", this->gate_max_rotation_deg_, 45.0);
  c_lio::declare_param(this, "odom/fusion/gate/max_consecutive_rejects", this->gate_max_consecutive_rejects_, 10);
  // ABG LiDAR pose tracker (prediction-based gate)
  {
    double ap, bp, gp, aq, bq, gq, mpr, mrr;
    c_lio::declare_param(this, "odom/fusion/gate/tracker/alpha_p", ap, 0.5);
    c_lio::declare_param(this, "odom/fusion/gate/tracker/beta_p", bp, 0.4);
    c_lio::declare_param(this, "odom/fusion/gate/tracker/gamma_p", gp, 0.1);
    c_lio::declare_param(this, "odom/fusion/gate/tracker/alpha_q", aq, 0.5);
    c_lio::declare_param(this, "odom/fusion/gate/tracker/beta_q", bq, 0.3);
    c_lio::declare_param(this, "odom/fusion/gate/tracker/gamma_q", gq, 0.05);
    c_lio::declare_param(this, "odom/fusion/gate/tracker/max_pos_residual", mpr, 2.0);
    c_lio::declare_param(this, "odom/fusion/gate/tracker/max_rot_residual_deg", mrr, 30.0);
    this->lidar_tracker_.alpha_p = ap;
    this->lidar_tracker_.beta_p = bp;
    this->lidar_tracker_.gamma_p = gp;
    this->lidar_tracker_.alpha_q = aq;
    this->lidar_tracker_.beta_q = bq;
    this->lidar_tracker_.gamma_q = gq;
    this->lidar_tracker_.max_pos_residual = mpr;
    this->lidar_tracker_.max_rot_residual_deg = mrr;
  }

  if (this->gate_enabled_)
  {
    RCLCPP_INFO(this->get_logger(),
                "[odom] Gate enabled: fitness<%.2f, spaciousness>%.2f, max_trans=%.1fm, max_rot=%.1fdeg, "
                "ABG tracker: max_pos_res=%.1fm, max_rot_res=%.1fdeg",
                this->gate_fitness_threshold_, this->gate_min_spaciousness_,
                this->gate_max_translation_, this->gate_max_rotation_deg_,
                this->lidar_tracker_.max_pos_residual, this->lidar_tracker_.max_rot_residual_deg);
  }

  // KF parameters
  c_lio::declare_param(this, "odom/fusion/kf/sigma_accel", this->kf_sigma_accel_, 0.1);
  c_lio::declare_param(this, "odom/fusion/kf/sigma_gyro", this->kf_sigma_gyro_, 0.01);
  c_lio::declare_param(this, "odom/fusion/kf/sigma_accel_bias", this->kf_sigma_accel_bias_, 0.001);
  c_lio::declare_param(this, "odom/fusion/kf/sigma_gyro_bias", this->kf_sigma_gyro_bias_, 0.0001);
  c_lio::declare_param(this, "odom/fusion/kf/sigma_pos_meas", this->kf_sigma_pos_meas_, 0.1);
  c_lio::declare_param(this, "odom/fusion/kf/sigma_rot_meas", this->kf_sigma_rot_meas_, 0.02);

  // EKF parameters
  c_lio::declare_param(this, "odom/fusion/ekf/sigma_accel", this->ekf_params_.sigma_accel, 0.1);
  c_lio::declare_param(this, "odom/fusion/ekf/sigma_gyro", this->ekf_params_.sigma_gyro, 0.01);
  c_lio::declare_param(this, "odom/fusion/ekf/sigma_accel_bias", this->ekf_params_.sigma_accel_bias, 0.001);
  c_lio::declare_param(this, "odom/fusion/ekf/sigma_gyro_bias", this->ekf_params_.sigma_gyro_bias, 0.0001);
  c_lio::declare_param(this, "odom/fusion/ekf/sigma_pos_base", this->ekf_params_.sigma_pos_base, 0.1);
  c_lio::declare_param(this, "odom/fusion/ekf/sigma_rot_base", this->ekf_params_.sigma_rot_base, 0.02);
  c_lio::declare_param(this, "odom/fusion/ekf/fitness_weight", this->ekf_params_.fitness_weight, 10.0);
  c_lio::declare_param(this, "odom/fusion/ekf/space_weight", this->ekf_params_.space_weight, 0.5);
  c_lio::declare_param(this, "odom/fusion/ekf/degeneracy_weight", this->ekf_params_.degeneracy_weight, 5.0);
  c_lio::declare_param(this, "odom/fusion/ekf/gate_threshold", this->ekf_params_.gate_threshold, 22.46);
  c_lio::declare_param(this, "odom/fusion/ekf/max_fitness", this->ekf_params_.max_fitness, 5.0);
  {
    int max_rej = 5;
    c_lio::declare_param(this, "odom/fusion/ekf/max_consecutive_rejects", max_rej, 5);
    this->ekf_params_.max_consecutive_rejects = max_rej;
  }
  this->ekf_params_.abias_max = this->geo_abias_max_;
  this->ekf_params_.gbias_max = this->geo_gbias_max_;

  // Graph-based fusion (odom/fusion/method:"graph")
  c_lio::declare_param(this, "odom/fusion/graph/smoother_lag", this->graph_fusion_params_.smoother_lag, 3.0);
  c_lio::declare_param(this, "odom/fusion/graph/relinearize_threshold", this->graph_fusion_params_.relinearize_threshold, 0.1);
  c_lio::declare_param(this, "odom/fusion/graph/relinearize_skip", this->graph_fusion_params_.relinearize_skip, 1);
  c_lio::declare_param(this, "odom/fusion/graph/prior_precision", this->graph_fusion_params_.prior_precision, 1e3);
  c_lio::declare_param(this, "odom/fusion/graph/between_precision", this->graph_fusion_params_.between_precision, 1e3);
  c_lio::declare_param(this, "odom/fusion/graph/sigma_accel", this->graph_fusion_params_.sigma_accel, 0.1);
  c_lio::declare_param(this, "odom/fusion/graph/sigma_gyro", this->graph_fusion_params_.sigma_gyro, 0.01);
  c_lio::declare_param(this, "odom/fusion/graph/sigma_accel_bias_rw", this->graph_fusion_params_.sigma_accel_bias_rw, 0.001);
  c_lio::declare_param(this, "odom/fusion/graph/sigma_gyro_bias_rw", this->graph_fusion_params_.sigma_gyro_bias_rw, 0.0001);
  c_lio::declare_param(this, "odom/fusion/graph/apply_pose_gate_before_inject", this->graph_fusion_params_.apply_pose_gate_before_inject, true);
  c_lio::declare_param(this, "odom/fusion/graph/max_consecutive_solver_failures", this->graph_fusion_params_.max_consecutive_solver_failures, 5);
  this->graph_fusion_params_.abias_max = this->geo_abias_max_;
  this->graph_fusion_params_.gbias_max = this->geo_gbias_max_;

  // Motion model constraint
  {
    std::string mm_type_str;
    c_lio::declare_param(this, "motion_model/type", mm_type_str, std::string("none"));
    this->motion_model_type_ = c_lio::parseMotionModelType(mm_type_str);

    auto &m = this->mm_params_;

    // Ackermann
    {
      double v;
      c_lio::declare_param(this, "motion_model/ackermann/max_forward_vel", v, 30.0);
      m.ack_max_fwd_vel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/ackermann/max_reverse_vel", v, 5.0);
      m.ack_max_rev_vel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/ackermann/max_lateral_vel", v, 0.5);
      m.ack_max_lat_vel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/ackermann/max_vertical_vel", v, 1.0);
      m.ack_max_vert_vel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/ackermann/max_forward_accel", v, 8.0);
      m.ack_max_fwd_accel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/ackermann/max_lateral_accel", v, 3.0);
      m.ack_max_lat_accel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/ackermann/max_yaw_rate", v, 1.5);
      m.ack_max_yaw_rate = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/ackermann/max_roll_rate", v, 0.3);
      m.ack_max_roll_rate = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/ackermann/max_pitch_rate", v, 0.3);
      m.ack_max_pitch_rate = v;
    }

    // Diff drive
    {
      double v;
      c_lio::declare_param(this, "motion_model/diff_drive/max_forward_vel", v, 5.0);
      m.dd_max_fwd_vel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/diff_drive/max_reverse_vel", v, 2.0);
      m.dd_max_rev_vel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/diff_drive/max_lateral_vel", v, 0.1);
      m.dd_max_lat_vel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/diff_drive/max_vertical_vel", v, 0.5);
      m.dd_max_vert_vel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/diff_drive/max_forward_accel", v, 5.0);
      m.dd_max_fwd_accel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/diff_drive/max_lateral_accel", v, 1.0);
      m.dd_max_lat_accel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/diff_drive/max_yaw_rate", v, 3.0);
      m.dd_max_yaw_rate = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/diff_drive/max_roll_rate", v, 0.2);
      m.dd_max_roll_rate = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/diff_drive/max_pitch_rate", v, 0.2);
      m.dd_max_pitch_rate = v;
    }

    // Holonomic
    {
      double v;
      c_lio::declare_param(this, "motion_model/holonomic/max_horizontal_vel", v, 5.0);
      m.holo_max_horiz_vel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/holonomic/max_vertical_vel", v, 0.5);
      m.holo_max_vert_vel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/holonomic/max_horizontal_accel", v, 5.0);
      m.holo_max_horiz_accel = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/holonomic/max_yaw_rate", v, 3.0);
      m.holo_max_yaw_rate = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/holonomic/max_roll_rate", v, 0.2);
      m.holo_max_roll_rate = v;
    }
    {
      double v;
      c_lio::declare_param(this, "motion_model/holonomic/max_pitch_rate", v, 0.2);
      m.holo_max_pitch_rate = v;
    }

    if (this->motion_model_type_ != c_lio::MotionModelType::NONE)
    {
      RCLCPP_INFO(this->get_logger(), "[odom] Motion model: %s", mm_type_str.c_str());
    }
  }

  // Localization registration helper (continuous loc, submap loc, SC reloc)
  {
    std::string loc_reg_method;
    c_lio::declare_param(this, "odom/localization/registration_method", loc_reg_method, std::string("gicp"));

    auto setupEngine = [&](c_lio::RegistrationEngine &eng, const std::string &method, double corr_dist)
    {
      c_lio::RegistrationParams rp;
      rp.gicp_k_correspondences = this->gicp_k_correspondences_;
      rp.gicp_max_corr_dist = corr_dist;
      rp.gicp_max_iter = this->gicp_max_iter_;
      rp.gicp_transformation_ep = this->gicp_transformation_ep_;
      rp.gicp_rotation_ep = this->gicp_rotation_ep_;
      rp.gicp_init_lambda_factor = this->gicp_init_lambda_factor_;
      rp.gicp_gpu_voxel_size = this->vf_res_ > 0.0 ? static_cast<float>(this->vf_res_) : 0.5f;
      rp.ndt_resolution = static_cast<float>(this->ndt_resolution_);
      rp.ndt_num_threads = this->ndt_num_threads_;
      rp.ndt_search_method = this->ndt_search_method_;
      rp.ndt_step_size = this->ndt_step_size_;
      eng.init(c_lio::parseRegistrationMethod(method), rp, this->get_logger());
    };

    setupEngine(this->loc_registration_, loc_reg_method, this->gicp_max_corr_dist_);
    setupEngine(this->reloc_registration_, loc_reg_method, 5.0); // wider for relocalization
    // Classic mode's OWN frozen-map registration (kept separate from
    // engine_/engine_temp_ — see classic_engine_'s declaration in odom.h).
    setupEngine(this->classic_engine_, loc_reg_method, this->gicp_max_corr_dist_);

    RCLCPP_INFO(this->get_logger(), "[odom] Localization registration: %s", loc_reg_method.c_str());
  }

  // Map load/save
  c_lio::declare_param(this, "map/mode", this->map_mode_, std::string("localization"));

  // Localization uses keyframe-growth (keyframing ON), like the original
  // algorithm: the robot builds its OWN submap so odometry stays smooth and is
  // immune to "flying" even before it is aligned to the map (the prior-map ROI
  // approach floats when the initial pose is far/unaligned — scan can't match).
  // Relocalization (/initialpose) + SC++ continuous-localize then snap it onto
  // the prior map. Trade-off: keyframes accumulate (memory grows on long runs).
  // The "prior_map" ROI method is still available via odom/submap/method.
  this->keyframing_enabled_ = true;
  // "classic" is a localization-only sub-mode (see odom_classic_mode.cc);
  // mapping mode has no meaning for it, so sanitize at startup too.
  this->submap_method_ = (this->map_mode_ == "mapping" && this->submap_method_param_ == "classic")
                             ? std::string("keyframe")
                             : this->submap_method_param_;

  c_lio::declare_param(this, "map/tf_source", this->tf_map_odom_source_, std::string("odom"));
  c_lio::declare_param(this, "map/path", this->map_path_, std::string(""));
  if (this->map_path_.empty())
  {
    const char *home = std::getenv("HOME");
    if (home)
    {
      this->map_path_ = std::string(home) + "/.ros/c_lio_map.pcd";
      RCLCPP_INFO(this->get_logger(), "map/path not set, defaulting to: %s", this->map_path_.c_str());
    }
  }
  c_lio::declare_param(this, "map/use_corrected", this->use_corrected_, true);
  c_lio::declare_param(this, "map/auto_save_interval", this->kfdb_auto_save_interval_, 30.0);
  c_lio::declare_param(this, "map/voxel_size", this->map_voxel_size_, 0.25);
  c_lio::declare_param(this, "map/chunk_size", this->map_chunk_size_, 20.0);
  // Debug publish of the loaded frozen map (ms). -1 = disabled. Lets RViz show
  // the map so you can drop a "2D Pose Estimate" (/initialpose) on it.
  c_lio::declare_param(this, "map/publish_debug_interval_ms", this->prior_map_pub_interval_ms_, -1);
  // Downsample resolution for the debug map publish (m). Coarser = lighter RViz.
  c_lio::declare_param(this, "map/publish_debug_leaf", this->prior_map_pub_leaf_, 1.0);

  double init_x = 0., init_y = 0., init_z = 0., init_yaw = 0.;
  c_lio::declare_param(this, "map/initial_pose/x", init_x, 0.0);
  c_lio::declare_param(this, "map/initial_pose/y", init_y, 0.0);
  c_lio::declare_param(this, "map/initial_pose/z", init_z, 0.0);
  c_lio::declare_param(this, "map/initial_pose/yaw", init_yaw, 0.0);
  this->initial_position_ = Eigen::Vector3f(init_x, init_y, init_z);
  this->initial_yaw_ = init_yaw * M_PI / 180.0;
  // Default classic-mode seed pose — starts equal to initial_position_/yaw
  // but is a SEPARATE variable from here on: callbackInitialPose() only ever
  // overwrites classic_seed_p_/classic_seed_q_ when classic mode is active,
  // never initial_position_/state.q, so an /initialpose click can't perturb
  // the old keyframe pipeline's own state (see classic_seed_p_'s comment in
  // odom.h).
  this->classic_seed_p_ = this->initial_position_;
  this->classic_seed_q_ = Eigen::Quaternionf(Eigen::AngleAxisf(this->initial_yaw_, Eigen::Vector3f::UnitZ()));

  // Scan Context Relocalization
  c_lio::declare_param(this, "map/relocalize", this->relocalize_, false);
  double sc_max_range_d = 40.0;
  c_lio::declare_param(this, "map/relocalize/sc_max_range", sc_max_range_d, 40.0);
  this->sc_max_range_ = static_cast<float>(sc_max_range_d);
  c_lio::declare_param(this, "map/relocalize/sc_num_candidates", this->sc_num_candidates_, 10);
  c_lio::declare_param(this, "map/relocalize/sc_distance_threshold", this->sc_distance_threshold_, 0.3);
  c_lio::declare_param(this, "map/relocalize/sc_max_attempts", this->sc_max_attempts_, 10);
  double sc_ground_ht = 0.3;
  c_lio::declare_param(this, "map/relocalize/sc_ground_height_threshold", sc_ground_ht, 0.3);
  this->sc_ground_height_threshold_ = static_cast<float>(sc_ground_ht);
  c_lio::declare_param(this, "map/relocalize/sc_search_window", this->sc_search_window_, 7);

  // Appearance engine (loop closure descriptor)
  {
    std::string appearance_method;
    c_lio::declare_param(this, "map/appearance_method", appearance_method, std::string("sc++"));
    c_lio::AppearanceParams ap;
    ap.max_range = this->sc_max_range_;
    ap.ground_height_threshold = this->sc_ground_height_threshold_;
    ap.search_window = this->sc_search_window_;
    this->appearance_.init(c_lio::parseAppearanceMethod(appearance_method), ap, this->get_logger());
  }

  // Continuous localization (Bayesian)
  c_lio::declare_param(this, "map/continuous_localize", this->continuous_localize_, true);
  c_lio::declare_param(this, "map/continuous_localize/on_mapping", this->continuous_localize_on_mapping_, false);
  c_lio::declare_param(this, "map/continuous_localize/interval", this->continuous_localize_interval_, 2.0);
  c_lio::declare_param(this, "map/continuous_localize/fitness_threshold", this->continuous_localize_fitness_thresh_, 0.15);
  c_lio::declare_param(this, "map/continuous_localize/max_correction", this->continuous_localize_max_correction_, 2.0);
  double vp_prior = 0.9;
  c_lio::declare_param(this, "map/continuous_localize/virtual_place_prior", vp_prior, 0.9);
  this->bayes_virtual_place_prior_ = static_cast<float>(vp_prior);
  double loop_thr = 0.5;
  c_lio::declare_param(this, "map/continuous_localize/loop_threshold", loop_thr, 0.5);
  this->bayes_loop_threshold_ = static_cast<float>(loop_thr);
  c_lio::declare_param(this, "map/continuous_localize/min_consecutive", this->bayes_min_consecutive_, 2);
  double sc_dist_thr = 0.4;
  c_lio::declare_param(this, "map/continuous_localize/sc_distance_threshold", sc_dist_thr, 0.4);
  this->bayes_sc_dist_threshold_ = static_cast<float>(sc_dist_thr);
  c_lio::declare_param(this, "map/continuous_localize/sc_top_k", this->bayes_sc_top_k_, 5);
  c_lio::declare_param(this, "map/continuous_localize/g2o_verification", this->g2o_verification_enabled_, true);
  c_lio::declare_param(this, "map/continuous_localize/g2o_chi2_threshold", this->g2o_chi2_threshold_, 50.0);
  c_lio::declare_param(this, "map/continuous_localize/g2o_iterations", this->g2o_iterations_, 10);

  c_lio::declare_param(this, "frames/map", this->map_frame_, std::string("map"));

  // Submap-based relocalization (GPS-denied)
  c_lio::declare_param(this, "map/submap_localize", this->submap_loc_enabled_, false);
  c_lio::declare_param(this, "map/submap_localize/interval", this->submap_loc_interval_, 2.0);
  c_lio::declare_param(this, "map/submap_localize/group_size", this->submap_loc_group_size_, 10);
  c_lio::declare_param(this, "map/submap_localize/search_radius", this->submap_loc_search_radius_, 50.0);
  c_lio::declare_param(this, "map/submap_localize/fitness_threshold", this->submap_loc_fitness_thresh_, 0.15);
  c_lio::declare_param(this, "map/submap_localize/prob_threshold", this->submap_loc_prob_threshold_, 0.6);
  c_lio::declare_param(this, "map/submap_localize/motion_error_threshold", this->submap_loc_motion_error_thresh_, 1.0);
  c_lio::declare_param(this, "map/submap_localize/motion_rot_threshold", this->submap_loc_motion_rot_thresh_, 5.0);
  c_lio::declare_param(this, "map/submap_localize/min_motion_validations", this->submap_loc_min_motion_valid_, 3);
  c_lio::declare_param(this, "map/submap_localize/prob_drop_threshold", this->submap_loc_prob_drop_thresh_, 0.3);
  c_lio::declare_param(this, "map/submap_localize/max_correction", this->submap_loc_max_correction_, 5.0);
  {
    double sc_thresh = 0.5;
    c_lio::declare_param(this, "map/submap_localize/sc_distance_threshold", sc_thresh, 0.5);
    this->submap_loc_sc_dist_thresh_ = static_cast<float>(sc_thresh);
  }
  c_lio::declare_param(this, "map/submap_localize/sc_accum_scans", this->submap_loc_sc_accum_scans_, 5);

  // External odometry (wheel encoder / visual odom)
  c_lio::declare_param(this, "odom/external_odom/enabled", this->ext_odom_enabled_, false);
  c_lio::declare_param(this, "odom/external_odom/topic", this->ext_odom_topic_, std::string("/odom"));
  {
    std::vector<double> scale_default{1.0, 1.0, 1.0};
    std::vector<double> scale_vec;
    c_lio::declare_param(this, "odom/external_odom/odom2meter", scale_vec, scale_default);
    this->ext_odom_scale_ = Eigen::Vector3f(scale_vec[0], scale_vec[1], scale_vec[2]);

    std::vector<double> t_default{0.0, 0.0, 0.0};
    std::vector<double> rpy_default{0.0, 0.0, 0.0};
    std::vector<double> odom_t, odom_rpy;
    c_lio::declare_param(this, "extrinsics/baselink2odom/t", odom_t, t_default);
    c_lio::declare_param(this, "extrinsics/baselink2odom/rpy", odom_rpy, rpy_default);
    this->ext_baselink2odom_.t = Eigen::Vector3f(odom_t[0], odom_t[1], odom_t[2]);
    if (odom_rpy != rpy_default)
    {
      float r = odom_rpy[0] * M_PI / 180.0f;
      float p = odom_rpy[1] * M_PI / 180.0f;
      float y = odom_rpy[2] * M_PI / 180.0f;
      this->ext_baselink2odom_.R = (Eigen::AngleAxisf(y, Eigen::Vector3f::UnitZ()) *
                                    Eigen::AngleAxisf(p, Eigen::Vector3f::UnitY()) *
                                    Eigen::AngleAxisf(r, Eigen::Vector3f::UnitX()))
                                       .toRotationMatrix();
    }
  }
  if (this->ext_odom_enabled_)
    RCLCPP_INFO(this->get_logger(), "[odom] External velocity enabled: topic=%s (TwistWithCovarianceStamped)",
                this->ext_odom_topic_.c_str());

  // GPS
  c_lio::declare_param(this, "gps/enabled", this->gps_enabled_, false);
  c_lio::declare_param(this, "gps/topic", this->gps_topic_, std::string("fix"));
  c_lio::declare_param(this, "gps/origin/latitude", this->gps_origin_param_lat_, 0.0);
  c_lio::declare_param(this, "gps/origin/longitude", this->gps_origin_param_lon_, 0.0);
  c_lio::declare_param(this, "gps/origin/altitude", this->gps_origin_param_alt_, 0.0);
  double gps_sr = 30.0;
  c_lio::declare_param(this, "gps/search_radius", gps_sr, 30.0);
  this->gps_search_radius_ = static_cast<float>(gps_sr);
  double gps_ma = 5.0;
  c_lio::declare_param(this, "gps/min_accuracy", gps_ma, 5.0);
  this->gps_min_accuracy_ = static_cast<float>(gps_ma);
  c_lio::declare_param(this, "gps/publish_earth_tf", this->gps_publish_earth_tf_, true);
  c_lio::declare_param(this, "gps/trust_all", this->gps_trust_all_, false);

  // 2D Odometry publish
  c_lio::declare_param(this, "odom/publish_2d_odom", this->publish_2d_odom_enabled_, false);
  if (this->publish_2d_odom_enabled_)
  {
    c_lio::declare_param(this, "odom/odom_2d/pose_cov_xy",   this->odom_2d_pose_cov_xy_,   1e-2);
    c_lio::declare_param(this, "odom/odom_2d/pose_cov_yaw",  this->odom_2d_pose_cov_yaw_,  1e-2);
    c_lio::declare_param(this, "odom/odom_2d/twist_cov_lin", this->odom_2d_twist_cov_lin_, 1e-2);
    c_lio::declare_param(this, "odom/odom_2d/twist_cov_ang", this->odom_2d_twist_cov_ang_, 1e-2);
  }

  // Occupancy Grid
  c_lio::declare_param(this, "occupancy_grid/enabled", this->occupancy_grid_enabled_, false);
  if (this->occupancy_grid_enabled_)
  {
    c_lio::OccupancyGridGenerator::Params ogp;
    c_lio::declare_param(this, "occupancy_grid/grid_size_x", ogp.grid_size_x, 100.0);
    c_lio::declare_param(this, "occupancy_grid/grid_size_y", ogp.grid_size_y, 100.0);
    c_lio::declare_param(this, "occupancy_grid/resolution", ogp.resolution, 0.2);
    c_lio::declare_param(this, "occupancy_grid/ground_threshold", ogp.ground_threshold, -0.3);
    c_lio::declare_param(this, "occupancy_grid/obstacle_min_height", ogp.obstacle_min_height, 0.1);
    c_lio::declare_param(this, "occupancy_grid/obstacle_max_height", ogp.obstacle_max_height, 3.0);
    c_lio::declare_param(this, "occupancy_grid/p_occupied", ogp.p_occupied, 0.7);
    c_lio::declare_param(this, "occupancy_grid/p_free", ogp.p_free, 0.3);
    c_lio::declare_param(this, "occupancy_grid/p_prior", ogp.p_prior, 0.5);
    c_lio::declare_param(this, "occupancy_grid/lo_clamped_min", ogp.lo_clamped_min, -4.0);
    c_lio::declare_param(this, "occupancy_grid/lo_clamped_max", ogp.lo_clamped_max, 4.0);
    c_lio::declare_param(this, "occupancy_grid/decay_rate", ogp.decay_rate, 0.0);
    c_lio::declare_param(this, "occupancy_grid/obstacle_margin", ogp.obstacle_margin, 0.3);
    c_lio::declare_param(this, "occupancy_grid/height_offset", ogp.height_offset, 0.0);
    c_lio::declare_param(this, "occupancy_grid/adaptive_ground", ogp.adaptive_ground, false);
    c_lio::declare_param(this, "occupancy_grid/ground_slope_threshold", ogp.ground_slope_threshold, 10.0);
    c_lio::declare_param(this, "occupancy_grid/scan_angle_target", ogp.scan_angle_target, 0.0);
    c_lio::declare_param(this, "occupancy_grid/scan_angle_tolerance", ogp.scan_angle_tolerance, 180.0);
    ogp.frame_id = this->map_frame_;
    this->occupancy_grid_gen_ = std::make_unique<c_lio::OccupancyGridGenerator>(ogp);
  }
}

void c_lio::OdomNode::callbackGPS(const sensor_msgs::msg::NavSatFix::SharedPtr msg)
{
  float h_acc = 0.0f;

  if (!this->gps_trust_all_)
  {
    // Reject invalid fix
    if (msg->status.status < sensor_msgs::msg::NavSatStatus::STATUS_FIX)
      return;

    // Extract horizontal accuracy from covariance (position_covariance[0] = east variance)
    h_acc = std::sqrt(static_cast<float>(msg->position_covariance[0]));

    // Reject poor accuracy
    if (h_acc > this->gps_min_accuracy_ && msg->position_covariance_type != 0)
      return;
  }

  // Initialize origin from first fix if not set from params
  if (!this->gps_origin_set_)
  {
    this->gps_origin_lat_ = msg->latitude;
    this->gps_origin_lon_ = msg->longitude;
    this->gps_origin_alt_ = msg->altitude;
    this->gps_converter_ = std::make_unique<GeographicLib::LocalCartesian>(
        this->gps_origin_lat_, this->gps_origin_lon_, this->gps_origin_alt_);
    this->gps_origin_set_ = true;
    RCLCPP_INFO(this->get_logger(),
                "[GPS] Origin set: lat=%.8f lon=%.8f alt=%.2f",
                this->gps_origin_lat_, this->gps_origin_lon_, this->gps_origin_alt_);
  }

  // Publish earth→map static TF (once)
  if (this->gps_publish_earth_tf_ && !this->earth_tf_published_)
  {
    this->publishEarthToMapTF();
    this->earth_tf_published_ = true;
  }

  // Buffer GPS measurement — always use node clock (sim or wall) for consistency
  // with latest_scan_time_ which also uses this->now().seconds()
  double ts = this->now().seconds();

  {
    std::lock_guard<std::mutex> lock(this->gps_buffer_mtx_);
    if (this->gps_buffer_.size() >= GPS_BUFFER_MAX)
      this->gps_buffer_.pop_front();
    this->gps_buffer_.push_back({msg->latitude, msg->longitude, msg->altitude,
                                 ts, h_acc, static_cast<uint8_t>(msg->status.status)});
  }

  // GPS yaw alignment is handled by lio_sam_opt via GPS factors + ENU->odom yaw calibration.
  // Runtime yaw correction in odom is not feasible without rotating all keyframes/submaps.
}

bool c_lio::OdomNode::getGPSAtTime(double timestamp, GPSMeasurement &out)
{
  std::lock_guard<std::mutex> lock(this->gps_buffer_mtx_);
  if (this->gps_buffer_.empty())
    return false;

  double best_dt = 1e9;
  int best_idx = -1;
  for (int i = 0; i < static_cast<int>(this->gps_buffer_.size()); i++)
  {
    double dt = std::abs(this->gps_buffer_[i].timestamp - timestamp);
    if (dt < best_dt)
    {
      best_dt = dt;
      best_idx = i;
    }
  }
  if (best_idx < 0 || best_dt > 1.0)
    return false; // max 1s age
  out = this->gps_buffer_[best_idx];
  return true;
}

bool c_lio::OdomNode::gpsToLocal(double lat, double lon, double alt,
                                float &x, float &y, float &z)
{
  if (!this->gps_origin_set_ || !this->gps_converter_)
    return false;
  double dx, dy, dz;
  this->gps_converter_->Forward(lat, lon, alt, dx, dy, dz);
  x = static_cast<float>(dx);
  y = static_cast<float>(dy);
  z = static_cast<float>(dz);
  return true;
}

void c_lio::OdomNode::start()
{

  printf("\033[2J\033[1;1H");
  std::cout << std::endl
            << "+-------------------------------------------------------------------+" << std::endl;
  std::cout << "|               Compact LiDAR-Inertial Odometry v" << this->version_ << "               |"
            << std::endl;
  std::cout << "+-------------------------------------------------------------------+" << std::endl;
}

#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(c_lio::OdomNode)
