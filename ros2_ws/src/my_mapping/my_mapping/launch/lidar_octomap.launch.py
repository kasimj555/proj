from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        # === Gazebo to ROS 2 Bridge ===
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='gz_bridge',
            output='screen',
            arguments=[
                '/world/default/model/x500_lidar_2d_0/link/link/sensor/lidar_2d_v2/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            ],
            remappings=[
                ('/world/default/model/x500_lidar_2d_0/link/link/sensor/lidar_2d_v2/scan', '/lidar/scan'),
            ]
        ),

        # === OctoMap Server ===
        Node(
            package='octomap_server',
            executable='octomap_server_node',
            name='octomap_server',
            output='screen',
            parameters=[
                {'resolution': 0.08},
                {'frame_id': 'map'},
                {'base_frame_id': 'base_link'},
                {'sensor_model/max_range': 15.0},
                {'transform_tolerance': 0.3},
            ],
            remappings=[
                ('cloud_in', '/lidar/scan'),        # используем LaserScan
            ]
        ),
    ])
