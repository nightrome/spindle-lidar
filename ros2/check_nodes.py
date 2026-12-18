# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Check the ROS 2 nodes of Spindle end to end: fit a configuration on synthetic clouds, start the encoder and the decoder
(ros2 run), publish clouds on 'points' and compare the clouds that come back on 'points_decoded' with the originals.
Needs a ROS 2 installation with the package spindle_lidar_ros built and sourced; ros2/ci.sh sets this up in a container.

    python3 ros2/check_nodes.py
"""

import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests'))
from test_ros import BOUND, FIELDS, RECORD, fit_config, points  # noqa: E402

CLOUDS = 3                 # The number of different clouds that must come back.
TIMEOUT = 900              # Seconds. The nodes compile the codec on their first cloud, which takes a minute or more.


def message(a: np.ndarray, stamp: int) -> PointCloud2:
    """ A PointCloud2 with the points of a, stamped with stamp seconds. """
    cloud = PointCloud2(height=1, width=len(a), point_step=a.dtype.itemsize, row_step=a.nbytes, is_bigendian=False,
                        is_dense=True)
    cloud.header.stamp.sec = stamp
    cloud.header.frame_id = 'lidar'
    cloud.fields = [PointField(name=n, offset=o, datatype=d, count=1) for n, o, d in FIELDS]
    cloud.data = a.tobytes()
    return cloud


def check(original: np.ndarray, decoded: PointCloud2) -> None:
    """ The promises of pointcloud2.py: the points within the bound, ring and ambient exact, the time within its
    rounding, the layout of the original. """
    assert (decoded.width, decoded.height, decoded.point_step) == (len(original), 1, original.dtype.itemsize)
    assert [(f.name, f.offset, f.datatype) for f in decoded.fields] == FIELDS
    out = np.frombuffer(bytes(decoded.data), original.dtype)
    error = np.sqrt(sum((out[n].astype(np.float64) - original[n]) ** 2 for n in 'xyz'))
    assert error.max() <= BOUND, 'a point is {:.4f} m off'.format(error.max())
    for name in ('ring', 'ambient'):
        np.testing.assert_array_equal(out[name], original[name])
    np.testing.assert_allclose(out['time'], original['time'], rtol=0, atol=2e-8)


class Checker(Node):
    """ Publishes the clouds and collects the decoded ones by their stamp. """

    def __init__(self, clouds: list) -> None:
        super().__init__('spindle_check')
        self.clouds, self.decoded = clouds, {}
        self.publisher = self.create_publisher(PointCloud2, 'points', 10)
        self.create_subscription(PointCloud2, 'points_decoded', self.receive, 10)

    def receive(self, cloud: PointCloud2) -> None:
        self.decoded.setdefault(cloud.header.stamp.sec, cloud)

    def publish(self, k: int) -> None:
        self.publisher.publish(message(self.clouds[k % len(self.clouds)], k % len(self.clouds)))


def main() -> None:
    folder = pathlib.Path(tempfile.mkdtemp())
    config = fit_config(folder, 'lidar', [points(seed) for seed in range(4)])
    path = str(folder / (config.name + '.json'))
    clouds = [points(10 + k) for k in range(CLOUDS)]
    nodes = [subprocess.Popen(['ros2', 'run', 'spindle_lidar_ros', 'encoder', '--ros-args', '-p', 'config:=' + path]),
             subprocess.Popen(['ros2', 'run', 'spindle_lidar_ros', 'decoder', '--ros-args', '-r',
                               'points:=points_decoded'])]
    rclpy.init()
    checker = Checker(clouds)
    try:
        start, k = time.time(), 0
        while len(checker.decoded) < CLOUDS:
            if time.time() - start > TIMEOUT:
                sys.exit('Only {} of {} clouds came back in {} s'.format(len(checker.decoded), CLOUDS, TIMEOUT))
            if any(n.poll() is not None for n in nodes):
                sys.exit('A node stopped')
            checker.publish(k)
            k += 1
            end = time.time() + 1.0
            while time.time() < end:
                rclpy.spin_once(checker, timeout_sec=0.1)
        for stamp, cloud in sorted(checker.decoded.items()):
            check(clouds[stamp], cloud)
        print('The nodes coded and decoded {} clouds as promised ({} published, {:.0f} s)'.format(
            CLOUDS, k, time.time() - start))
    finally:
        checker.destroy_node()
        rclpy.try_shutdown()
        for n in nodes:
            n.terminate()
            n.wait(timeout=10)


if __name__ == '__main__':
    main()
