/***********************************************************
 *                                                         *
 * BIEVR-LIO -> lio_sam_opt keyframe adapter                *
 *                                                         *
 * Pairs BIEVR-LIO odometry (/bievr_lio/odom) with its      *
 * registered cloud (/bievr_lio/points/registered, world    *
 * frame, same stamp), selects keyframes by distance /      *
 * rotation and publishes c_lio/msg/KeyframeStamped, the    *
 * input contract of LioSamMapOptimizationNode (pose +      *
 * cloud already in the odom frame).                        *
 *                                                         *
 ***********************************************************/

#include "c_lio/c_lio.h"
#include "c_lio/odom/utils.h"

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <c_lio/msg/keyframe_stamped.hpp>

#include <pcl/filters/voxel_grid.h>
#include <pcl_conversions/pcl_conversions.h>

#include <deque>

namespace c_lio
{

class BievrKeyframeAdapter : public rclcpp::Node
{
public:
  explicit BievrKeyframeAdapter(const rclcpp::NodeOptions &options = rclcpp::NodeOptions())
      : rclcpp::Node("bievr_keyframe_adapter", options)
  {
    c_lio::declare_param(this, "adapter/thresh_dist", this->thresh_dist_, 1.0);
    c_lio::declare_param(this, "adapter/thresh_rot_deg", this->thresh_rot_deg_, 1.0);
    c_lio::declare_param(this, "adapter/voxel", this->voxel_, 0.1);
    c_lio::declare_param(this, "adapter/odom_frame", this->odom_frame_, std::string("odom"));

    // BIEVR publishers are reliable + transient_local, depth 1
    auto qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable();
    this->odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "odom", qos, std::bind(&BievrKeyframeAdapter::callbackOdom, this, std::placeholders::_1));
    this->cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        "cloud", qos, std::bind(&BievrKeyframeAdapter::callbackCloud, this, std::placeholders::_1));
    this->kf_pub_ = this->create_publisher<c_lio::msg::KeyframeStamped>("keyframe_stamped", 10);

    RCLCPP_INFO(this->get_logger(), "[bievr_adapter] keyframe every %.2f m / %.2f deg, voxel %.2f m",
                this->thresh_dist_, this->thresh_rot_deg_, this->voxel_);
  }

private:
  static int64_t stampNs(const builtin_interfaces::msg::Time &t)
  {
    return static_cast<int64_t>(t.sec) * 1000000000LL + t.nanosec;
  }

  void callbackOdom(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    this->odom_buf_.push_back(msg);
    while (this->odom_buf_.size() > kBufferSize)
      this->odom_buf_.pop_front();
    this->match();
  }

  void callbackCloud(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    this->cloud_buf_.push_back(msg);
    while (this->cloud_buf_.size() > kBufferSize)
      this->cloud_buf_.pop_front();
    this->match();
  }

  // Both topics carry the scan end stamp, so pair them by exact stamp.
  void match()
  {
    while (!this->cloud_buf_.empty())
    {
      const int64_t t_cloud = stampNs(this->cloud_buf_.front()->header.stamp);
      auto it = std::find_if(this->odom_buf_.begin(), this->odom_buf_.end(),
                             [&](const auto &o) { return stampNs(o->header.stamp) == t_cloud; });
      if (it == this->odom_buf_.end())
      {
        // Odometry may still arrive; give up only if all buffered odometry is newer
        if (!this->odom_buf_.empty() && stampNs(this->odom_buf_.front()->header.stamp) > t_cloud)
        {
          this->cloud_buf_.pop_front();
          continue;
        }
        return;
      }
      auto odom = *it;
      auto cloud = this->cloud_buf_.front();
      this->cloud_buf_.pop_front();
      this->odom_buf_.erase(this->odom_buf_.begin(), it + 1);
      this->process(odom, cloud);
    }
  }

  void process(const nav_msgs::msg::Odometry::SharedPtr &odom,
               const sensor_msgs::msg::PointCloud2::SharedPtr &cloud)
  {
    const auto &p = odom->pose.pose;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = Eigen::Quaterniond(p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)
                        .normalized()
                        .toRotationMatrix();
    pose.translation() = Eigen::Vector3d(p.position.x, p.position.y, p.position.z);

    if (this->has_last_)
    {
      const Eigen::Isometry3d delta = this->last_kf_pose_.inverse() * pose;
      const double dist = delta.translation().norm();
      const double rot_deg = Eigen::AngleAxisd(delta.linear()).angle() * 180.0 / M_PI;
      if (dist < this->thresh_dist_ && rot_deg < this->thresh_rot_deg_)
        return;
    }

    // Registered cloud is in the odom frame; convert to C_LIO's point type so the
    // back-end's fromROSMsg finds every field.
    pcl::PointCloud<pcl::PointXYZI> in;
    pcl::fromROSMsg(*cloud, in);
    auto world = std::make_shared<pcl::PointCloud<PointType>>();
    world->reserve(in.size());
    for (const auto &q : in.points)
    {
      PointType pt;
      pt.x = q.x;
      pt.y = q.y;
      pt.z = q.z;
      pt.intensity = q.intensity;
      pt.timestamp = 0.0;
      world->push_back(pt);
    }
    if (this->voxel_ > 0.0)
    {
      pcl::VoxelGrid<PointType> vg;
      vg.setLeafSize(this->voxel_, this->voxel_, this->voxel_);
      vg.setInputCloud(world);
      auto filtered = std::make_shared<pcl::PointCloud<PointType>>();
      vg.filter(*filtered);
      world = filtered;
    }

    c_lio::msg::KeyframeStamped kf;
    kf.header.stamp = odom->header.stamp;
    kf.header.frame_id = this->odom_frame_;
    kf.id = this->next_id_++;
    kf.pose = p;
    pcl::toROSMsg(*world, kf.cloud);
    kf.cloud.header = kf.header;
    this->kf_pub_->publish(kf);

    this->last_kf_pose_ = pose;
    this->has_last_ = true;
  }

  static constexpr size_t kBufferSize = 50;

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Publisher<c_lio::msg::KeyframeStamped>::SharedPtr kf_pub_;
  std::deque<nav_msgs::msg::Odometry::SharedPtr> odom_buf_;
  std::deque<sensor_msgs::msg::PointCloud2::SharedPtr> cloud_buf_;

  double thresh_dist_;
  double thresh_rot_deg_;
  double voxel_;
  std::string odom_frame_;

  Eigen::Isometry3d last_kf_pose_ = Eigen::Isometry3d::Identity();
  bool has_last_ = false;
  uint32_t next_id_ = 0;
};

} // namespace c_lio

RCLCPP_COMPONENTS_REGISTER_NODE(c_lio::BievrKeyframeAdapter)
