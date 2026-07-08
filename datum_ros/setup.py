from setuptools import setup

package_name = "datum_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["../launch/datum.launch.py"]),
    ],
    install_requires=["setuptools", "datum-core"],
    zip_safe=True,
    description="ROS2 nodes for Datum",
    license="MIT",
    entry_points={
        "console_scripts": [
            "localization_node = datum_ros.localization_node:main",
            "masking_node = datum_ros.masking_node:main",
        ],
    },
)
