from setuptools import setup

setup(
    name='spindle_lidar_ros',
    version='1.1.0',
    packages=['spindle_lidar_ros'],
    data_files=[('share/ament_index/resource_index/packages', ['resource/spindle_lidar_ros']),
                ('share/spindle_lidar_ros', ['package.xml'])],
    install_requires=['setuptools'],
    entry_points={'console_scripts': ['encoder = spindle_lidar_ros.nodes:encoder',
                                      'decoder = spindle_lidar_ros.nodes:decoder']},
)
