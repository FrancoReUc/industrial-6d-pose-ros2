"""Start the synthetic scene publisher and the pose estimation node.

Run after sourcing scripts/env.sh, which the GPU providers and EGL rendering
need. The nodes run with the interpreter given by the python argument, which
defaults to POSE6D_PYTHON.
"""
import os
from typing import List

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

PYTHON = os.environ.get("POSE6D_PYTHON",
                        os.path.expanduser("~/miniforge3/envs/pose6d_ros2/bin/python"))

# name: (default, type, description)
PUBLISHER = {
    "seeds": ("[20000, 20001, 20002, 20003, 20004]", List[int], "scene seeds"),
    "period": ("8.0", float, "seconds between scenes"),
    "loop": ("true", bool, "start over after the last seed"),
}
ESTIMATOR = {
    "onnx_path": ("", str, "detector model; empty for outputs/onnx/detector.onnx"),
    "score_threshold": ("0.46", float, "detector operating threshold"),
    "provider": ("", str, "tensorrt, cuda or cpu; empty tries them in this order"),
    "deterministic": ("true", bool, "repeatable single-thread registration"),
}


def generate_launch_description():
    arguments = [DeclareLaunchArgument(name, default_value=default, description=text)
                 for name, (default, _, text) in {**PUBLISHER, **ESTIMATOR}.items()]
    arguments.append(DeclareLaunchArgument("python", default_value=PYTHON,
                                           description="interpreter of the nodes"))
    nodes = [
        Node(package="pose6d_ros2", executable=executable, output="screen", emulate_tty=True,
             prefix=[LaunchConfiguration("python")],
             parameters=[{name: ParameterValue(LaunchConfiguration(name), value_type=kind)
                          for name, (_, kind, _) in table.items()}])
        for executable, table in (("scene_publisher_node", PUBLISHER),
                                  ("pose6d_node", ESTIMATOR))
    ]
    return LaunchDescription(arguments + nodes)
