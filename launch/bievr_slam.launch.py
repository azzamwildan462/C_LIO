#
#   BIEVR-LIO (front-end) + C_LIO lio_sam_opt (back-end: loop closure, GPS,
#   piecewise ground-plane constraint).
#
#   bievr_lio_ros2/process_topics -> /bievr_lio/odom + /bievr_lio/points/registered
#     -> c_lio::BievrKeyframeAdapter -> KeyframeStamped
#     -> c_lio::LioSamMapOptimizationNode -> map->odom TF, corrected path/map, <map>_corrected.pcd
#
#   Play the bag in another terminal with: ros2 bag play <bag> --clock
#
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.substitutions import FindPackageShare


def resolve_bievr_config(value, subdir):
    """Same rule as bievr_lio_ros2 launch files: absolute path verbatim, else a name."""
    if value.startswith('/'):
        return value
    share = get_package_share_directory('bievr_lio_ros2')
    return os.path.join(share, 'config', subdir, value + '.yaml')


def str2bool(v):
    return str(v).lower() in ('1', 'true', 'yes', 'on')


def launch_setup(context, *args, **kwargs):
    c_lio_share = FindPackageShare('c_lio')
    sensor_config = LaunchConfiguration('sensor_config').perform(context)
    params = LaunchConfiguration('params').perform(context)
    map_path = LaunchConfiguration('map_path').perform(context)
    gps_topic = LaunchConfiguration('gps_topic').perform(context)
    ground = str2bool(LaunchConfiguration('ground').perform(context))
    loop = str2bool(LaunchConfiguration('loop').perform(context))

    c_lio_yaml = PathJoinSubstitution([c_lio_share, 'cfg', 'c_lio.yaml'])
    map_yaml = PathJoinSubstitution([c_lio_share, 'cfg', 'map.yaml'])
    lio_sam_yaml = PathJoinSubstitution([c_lio_share, 'cfg', 'lio_sam_map_optimization.yaml'])
    bievr_slam_yaml = PathJoinSubstitution([c_lio_share, 'cfg', 'bievr_slam.yaml'])

    bievr_node = Node(
        package='bievr_lio_ros2',
        executable='process_topics',
        name='bievr_lio_node',
        output='screen',
        arguments=[
            '--sensor_config_file', resolve_bievr_config(sensor_config, 'sensor_configs'),
            '--params_file', resolve_bievr_config(params, ''),
        ],
        parameters=[{'use_sim_time': True}],
    )

    backend_overrides = {
        'use_sim_time': True,
        'map/mode': 'mapping',
        'map/path': map_path,
        'map/tf_source': 'lio_sam_opt',
        'gps/topic': gps_topic,
        'ground/enabled': ground,
        'map_correction': loop,
    }

    backend = ComposableNodeContainer(
        name='bievr_slam_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        prefix='nice -n 10',
        composable_node_descriptions=[
            ComposableNode(
                package='c_lio',
                plugin='c_lio::BievrKeyframeAdapter',
                name='bievr_keyframe_adapter',
                parameters=[bievr_slam_yaml, {'use_sim_time': True}],
                remappings=[
                    ('odom', '/bievr_lio/odom'),
                    ('cloud', '/bievr_lio/points/registered'),
                    ('keyframe_stamped', 'bievr_slam/keyframe_stamped'),
                ],
            ),
            ComposableNode(
                package='c_lio',
                plugin='c_lio::LioSamMapOptimizationNode',
                name='c_lio_lio_sam_map_opt',
                # bievr_slam.yaml last: overrides C_LIO's tuning where BIEVR needs different values
                parameters=[c_lio_yaml, map_yaml, lio_sam_yaml, bievr_slam_yaml, backend_overrides],
                remappings=[
                    ('keyframe_stamped', 'bievr_slam/keyframe_stamped'),
                    ('odom', '/bievr_lio/odom'),
                    ('corrected_path', 'bievr_slam/corrected_path'),
                    ('corrected_map', 'bievr_slam/corrected_map'),
                    ('corrected_kf_poses', 'bievr_slam/corrected_kf_poses'),
                    ('loop_closures', 'bievr_slam/loop_closures'),
                    ('ground_planes', 'bievr_slam/ground_planes'),
                    ('save_corrected_pcd', 'bievr_slam/save_corrected_pcd'),
                    ('corrected_fusion_path', 'bievr_slam/corrected_fusion_path'),
                    ('corrected_fusion_odom', 'bievr_slam/corrected_fusion_odom'),
                ],
            ),
        ],
        output='screen',
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='bievr_slam_rviz',
        arguments=['-d', PathJoinSubstitution([c_lio_share, 'launch', 'bievr_slam.rviz'])],
        parameters=[{'use_sim_time': True}],
        output='screen',
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    return [bievr_node, backend, rviz]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('sensor_config', default_value='ee_lidar_1',
                              description='BIEVR sensor config name (config/sensor_configs/) or absolute path'),
        DeclareLaunchArgument('params', default_value='params',
                              description='BIEVR algorithm params name (config/) or absolute path'),
        DeclareLaunchArgument('map_path', default_value='',
                              description='Output map path (.pcd); empty = $HOME/.ros/c_lio_map.pcd'),
        DeclareLaunchArgument('gps_topic', default_value='/gps/fix'),
        DeclareLaunchArgument('ground', default_value='false', description='Piecewise ground-plane factor (A/B test first, see docs/BIEVR_SLAM.md)'),
        DeclareLaunchArgument('loop', default_value='true', description='Loop closure + GPS (map_correction)'),
        DeclareLaunchArgument('rviz', default_value='false'),
        OpaqueFunction(function=launch_setup),
    ])
