import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("uav_vision_tracker")
    default_params = os.path.join(pkg_share, "config", "params.yaml")

    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file",
            default_value=default_params,
            description="Path to uav_vision_tracker YAML parameters file",
        ),
        DeclareLaunchArgument(
            "show_window",
            default_value="true",
            description="Enable OpenCV preview window",
        ),
        Node(
            package="uav_vision_tracker",
            executable="uav_vision_tracker",
            name="uav_vision_tracker",
            output="screen",
            parameters=[
                LaunchConfiguration("params_file"),
                {"show_window": LaunchConfiguration("show_window")},
            ],
        ),
    ])
