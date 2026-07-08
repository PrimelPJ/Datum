"""Bring up the Datum stack: masking + localization.

    ros2 launch datum_ros datum.launch.py tile_dir:=/opt/datum/tiles

Set tile_backend:=s3 with s3_bucket and ddb_table to pull the map
from AWS instead of local files. The node graph is identical either
way, which is the point.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("tile_dir", default_value="/opt/datum/tiles"),
        DeclareLaunchArgument("tile_backend", default_value="local"),
        DeclareLaunchArgument("s3_bucket", default_value=""),
        DeclareLaunchArgument("ddb_table", default_value=""),
        DeclareLaunchArgument("model_path", default_value="/opt/datum/models/masker.onnx"),
        Node(
            package="datum_ros",
            executable="masking_node",
            parameters=[{"model_path": LaunchConfiguration("model_path")}],
        ),
        Node(
            package="datum_ros",
            executable="localization_node",
            parameters=[{
                "tile_dir": LaunchConfiguration("tile_dir"),
                "tile_backend": LaunchConfiguration("tile_backend"),
                "s3_bucket": LaunchConfiguration("s3_bucket"),
                "ddb_table": LaunchConfiguration("ddb_table"),
            }],
        ),
    ])
