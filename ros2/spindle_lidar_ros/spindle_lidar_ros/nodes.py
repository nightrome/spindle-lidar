# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The ROS 2 nodes of Spindle.

encoder: sensor_msgs/PointCloud2 on 'points' to point_cloud_interfaces/CompressedPointCloud2 on 'points/spindle', and
the configuration of the lidar, latched, on 'points/spindle/config'. Parameters: config (a configuration file made by
'spindle bag fit' or 'spindle fit', required), bound (the largest error of every point in meters, 0.02) and fast
(spindle-fast: a few times faster, slightly larger clouds, false).

decoder: 'points/spindle' back to PointCloud2 on 'points'. It takes the configuration from 'points/spindle/config', or
from the parameter config.

Both subscribe reliably, as a large cloud sent best effort is often lost, and best effort if the publisher offers no
more (many lidar drivers).
"""

import array
import json

import rclpy
from point_cloud_interfaces.msg import CompressedPointCloud2
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

from spindle_lidar import api, codec, pointcloud2

try:
    from rclpy.event_handler import SubscriptionEventCallbacks      # ROS 2 Iron and later.
except ImportError:
    from rclpy.qos_event import SubscriptionEventCallbacks

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
LAYOUT = ('header', 'height', 'width', 'fields', 'is_bigendian', 'point_step', 'row_step', 'is_dense')


def subscribe(node: Node, message_type, topic: str, callback) -> None:
    """ Subscribe reliably, and again best effort if the publisher of the topic is not reliable. """
    reliable = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
    best_effort = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    subscriptions = []

    def fall_back(event) -> None:
        if len(subscriptions) == 1:
            node.get_logger().info('{} is published best effort: subscribing best effort'.format(topic))
            node.destroy_subscription(subscriptions[0])
            subscriptions.append(node.create_subscription(message_type, topic, callback, best_effort))

    events = SubscriptionEventCallbacks(incompatible_qos=fall_back)
    subscriptions.append(node.create_subscription(message_type, topic, callback, reliable, event_callbacks=events))


class Encoder(Node):
    """ Codes every cloud it gets. Coding takes longer than decoding: clouds that arrive meanwhile are dropped. """

    def __init__(self) -> None:
        super().__init__('spindle_encoder')
        path = self.declare_parameter('config', '').value
        self.bound = float(self.declare_parameter('bound', 0.02).value)
        self.fast = bool(self.declare_parameter('fast', False).value)
        if not path:
            raise ValueError('Give the parameter config: the configuration of the lidar (spindle bag fit)')
        if not self.bound > 0:
            raise ValueError('The bound must be positive')
        self.config = api.load_config(path)
        pointcloud2.check_config(self.config)
        self.publisher = self.create_publisher(CompressedPointCloud2, 'points/spindle', 10)
        self.config_publisher = self.create_publisher(String, 'points/spindle/config', LATCHED)
        self.config_publisher.publish(String(data=json.dumps(self.config.data)))
        subscribe(self, PointCloud2, 'points', self.encode)
        self.get_logger().info('Ready. The first cloud takes about a minute while the codec compiles.')

    def encode(self, cloud: PointCloud2) -> None:
        try:
            blob = pointcloud2.encode_cloud(cloud, self.config, self.bound, self.fast)
        except Exception as e:      # A cloud that cannot be coded must not stop the node.
            self.get_logger().error('A cloud is not coded: {}'.format(e), throttle_duration_sec=5.0)
            return
        message = CompressedPointCloud2(format=pointcloud2.FORMAT, **{n: getattr(cloud, n) for n in LAYOUT})
        message.compressed_data = array.array('B', blob)
        self.publisher.publish(message)


class Decoder(Node):
    """ Decodes every coded cloud it gets. """

    def __init__(self) -> None:
        super().__init__('spindle_decoder')
        path = self.declare_parameter('config', '').value
        self.configs = {}
        if path:
            self.add_config(api.load_config(path))
        self.publisher = self.create_publisher(PointCloud2, 'points', 10)
        self.create_subscription(String, 'points/spindle/config', self.receive_config, LATCHED)
        subscribe(self, CompressedPointCloud2, 'points/spindle', self.decode)

    def add_config(self, config: codec.LidarConfig) -> None:
        self.configs[pointcloud2.config_hash(config)] = config

    def receive_config(self, message: String) -> None:
        self.add_config(codec.LidarConfig(json.loads(message.data)))

    def decode(self, message: CompressedPointCloud2) -> None:
        try:
            if message.format != pointcloud2.FORMAT:
                raise ValueError('The format of the cloud is {}, not spindle'.format(message.format))
            blob = bytes(message.compressed_data)
            config = self.configs.get(pointcloud2.unpack(blob)[0]['sha256'])
            if config is None:
                raise ValueError('No configuration for this cloud yet (topic points/spindle/config or parameter '
                                 'config)')
            data = pointcloud2.decode_cloud(message, blob, config)
        except Exception as e:      # A damaged message must not stop the node.
            self.get_logger().error('A cloud is not decoded: {}'.format(e), throttle_duration_sec=5.0)
            return
        cloud = PointCloud2(**{n: getattr(message, n) for n in LAYOUT})
        cloud.data = array.array('B', data)
        self.publisher.publish(cloud)


def _run(node_class) -> None:
    rclpy.init()
    try:
        rclpy.spin(node_class())
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()


def encoder() -> None:
    _run(Encoder)


def decoder() -> None:
    _run(Decoder)
