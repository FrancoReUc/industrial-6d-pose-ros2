from setuptools import setup

NAME = "pose6d_ros2"

setup(
    name=NAME,
    version="1.0.0",
    packages=[NAME],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + NAME]),
        ("share/" + NAME, ["package.xml"]),
        ("share/" + NAME + "/launch", ["launch/pose6d_demo.launch.py"]),
        ("share/" + NAME + "/hook", ["hook/pose6d_src.dsv"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="pose6d maintainer",
    maintainer_email="maintainer@example.com",
    description="ROS 2 nodes for 6D pose estimation of industrial parts.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "scene_publisher_node = pose6d_ros2.scene_publisher_node:main",
            "pose6d_node = pose6d_ros2.pose6d_node:main",
        ],
    },
)
