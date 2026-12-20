# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Compress the lidar topic of ROS 1 and ROS 2 bags, without a ROS installation (needs the package rosbags).

    spindle bag fit <bags> --topic /points --name my_lidar       # Writes my_lidar.json from sweeps of the bags.
    spindle bag compress <bag> <out> --topic /points --config my_lidar.json [--fast]
    spindle bag decompress <compressed bag> <out>

compress replaces the topic <topic> (sensor_msgs/PointCloud2) by <topic>/spindle
(point_cloud_interfaces/CompressedPointCloud2 with the format 'spindle', see pointcloud2.py) and adds the
configuration on <topic>/spindle/config (std_msgs/String, latched), so the bag decodes on its own. Every other message
is copied byte for byte with its time. A cloud that cannot be coded stays as it is on <topic>. The bag written is of
the kind of the bag read (ROS 1 without chunk compression, or ROS 2 with the same storage).
"""

import argparse
import collections
import concurrent.futures
import contextlib
import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path
from typing import Optional

import numpy as np

from . import api
from . import codec as spindle
from . import pointcloud2

CLOUD = 'sensor_msgs/msg/PointCloud2'
COMPRESSED = 'point_cloud_interfaces/msg/CompressedPointCloud2'
STRING = 'std_msgs/msg/String'
# The message of the package point_cloud_interfaces (point_cloud_transport_plugins).
COMPRESSED_MSG = """std_msgs/Header header
uint32 height
uint32 width
sensor_msgs/PointField[] fields
bool is_bigendian
uint32 point_step
uint32 row_step
uint8[] compressed_data
bool is_dense
string format
"""


def _rosbags():
    """ The package rosbags, with a hint if it is missing. """
    try:
        import rosbags.highlevel
        import rosbags.typesys
    except ImportError:
        raise ImportError('"spindle bag" needs the package rosbags: pip install "spindle-lidar[rosbag]"') from None
    return rosbags


@contextlib.contextmanager
def _open(paths: list):
    """
    A reader of bags, and the standard message types of its ROS version with the compressed cloud. A bag holds only the
    definitions of its own types, so the messages that are new in the output come from the second one.
    """
    _rosbags()
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore
    paths = [Path(p) for p in paths]
    # A ROS 1 bag is a file *.bag, a ROS 2 bag a folder. Before Iron, ROS 2 bags hold no message definitions.
    is2 = paths[0].suffix != '.bag'
    store = get_typestore(Stores.ROS2_HUMBLE if is2 else Stores.ROS1_NOETIC)
    with AnyReader(paths, default_typestore=store) as reader:
        store.register(get_types_from_msg(COMPRESSED_MSG, COMPRESSED))
        yield reader, store


def _connections(reader, topic: str, msgtype: str) -> list:
    """ The connections of a topic, which must have the given type. """
    found = [c for c in reader.connections if c.topic == topic]
    if not found:
        topics = sorted(c.topic for c in reader.connections if c.msgtype == msgtype)
        raise ValueError('The bag has no topic {}. Its topics of type {}: {}'.format(
            topic, msgtype, ', '.join(topics) or 'none'))
    if any(c.msgtype != msgtype for c in found):
        raise ValueError('The topic {} is of type {}, not {}'.format(topic, found[0].msgtype, msgtype))
    return found


def fit_bags(paths: list, topic: str, name: str, out_dir: str = '.', count: int = 20) -> list:
    """
    Make the configuration of the lidar of a topic (fit.setup() on sweeps taken from the bags).
    :param paths: The bags.
    :param topic: The PointCloud2 topic.
    :param name: The name of the configuration.
    :param out_dir: The folder to write it to.
    :param count: The number of sweeps, spread over the bags.
    :return: The paths written.
    """
    from . import fit
    from .sweeps import spread
    with _open(paths) as (reader, _), tempfile.TemporaryDirectory() as folder:
        connections = _connections(reader, topic, CLOUD)
        total = sum(c.msgcount for c in connections)
        if total == 0:
            raise ValueError('The topic {} has no messages'.format(topic))
        picked = set(spread(list(range(total)), min(count, total)))
        sweeps = os.path.join(folder, name)
        os.mkdir(sweeps)
        for i, (connection, _, raw) in enumerate(reader.messages(connections=connections)):
            if i in picked:
                points = pointcloud2.points_of(reader.deserialize(raw, connection.msgtype))
                packed = np.empty(len(points), dtype=[(n, points[n].dtype.newbyteorder('='))
                                                      for n in points.dtype.names])
                for n in points.dtype.names:
                    packed[n] = points[n]
                np.save(os.path.join(sweeps, '{:06d}.npy'.format(i)), packed)
        written = fit.setup([sweeps], name, out_dir)
    for path in written:
        # The folder of the sweeps was temporary: leave its paths out.
        with open(path) as f:
            data = json.load(f)
        data.get('fit', {}).pop('table_sweeps', None)
        if 'reader' in data:
            data['reader']['root'] = ''
        spindle.LidarConfig(data).save(path)
    return written


def _add(writer, is2: bool, store, connection=None, topic: str = '', msgtype: str = '', latch: bool = False):
    """
    Add a connection to the bag being written: a copy of a connection read, or a new one.
    :param connection: The connection to copy, or the one whose QoS or caller a new topic takes over.
    :param topic: The topic of a new connection ('' copies the connection).
    """
    if is2:
        qos = connection.ext.offered_qos_profiles if connection else []
        if latch:
            from rosbags.convert.converter import LATCH
            qos = LATCH
        if topic:
            return writer.add_connection(topic, msgtype, typestore=store, offered_qos_profiles=qos)
        msgdef, digest = connection.msgdef.data, connection.digest
        if not msgdef or not digest:
            if connection.msgtype in store.fielddefs:
                msgdef = store.generate_msgdef(connection.msgtype, ros_version=2)[0]
                digest = store.hash_rihs01(connection.msgtype)
            else:
                # An own type in a bag without definitions: ROS 2 finds the type by its name.
                msgdef, digest = '', digest or 'RIHS01_' + '0' * 64
        return writer.add_connection(connection.topic, connection.msgtype, msgdef=msgdef, rihs01=digest,
                                     serialization_format=connection.ext.serialization_format,
                                     offered_qos_profiles=qos)
    if topic:
        return writer.add_connection(topic, msgtype, typestore=store, latching=1 if latch else None,
                                     callerid=connection.ext.callerid if connection and not latch else None)
    return writer.add_connection(connection.topic, connection.msgtype, msgdef=connection.msgdef.data,
                                 md5sum=connection.digest, callerid=connection.ext.callerid,
                                 latching=connection.ext.latching)


class _Output:
    """ The bag being written: in a temporary folder, moved into place when it is complete. """

    def __init__(self, reader, store, source: str, out: str) -> None:
        self.is2, self.store, self.out = reader.is2, store, Path(out)
        if self.out.exists():
            raise ValueError('{} exists already'.format(out))
        # The bag keeps its name there: ROS 2 names the files of a bag after its folder.
        self.folder = Path(tempfile.mkdtemp(prefix=self.out.name + '.', suffix='.partial', dir=self.out.parent))
        self.temporary = self.folder / self.out.name
        self.connections = {}
        if self.is2:
            from rosbags.rosbag2 import StoragePlugin, Writer
            files = os.listdir(source) if os.path.isdir(source) else [source]
            mcap = any(f.endswith('.mcap') for f in files)
            self.writer = Writer(self.temporary, version=8,
                                 storage_plugin=StoragePlugin.MCAP if mcap else StoragePlugin.SQLITE3)
        else:
            from rosbags.rosbag1 import Writer
            # Without compression: ROS 1 cannot read the LZ4 chunks of rosbags. The cloud is compressed already, and
            # "rosbag compress" can compress the rest.
            self.writer = Writer(self.temporary)

    def __enter__(self):
        self.writer.open()
        return self

    def __exit__(self, kind, value, traceback) -> None:
        try:
            self.writer.close()
            if kind is None:
                os.rename(self.temporary, self.out)
        finally:
            shutil.rmtree(self.folder)

    def write(self, timestamp: int, data, connection=None, topic: str = '', msgtype: str = '', latch=False) -> None:
        """ Write one message on a copy of a connection or on a new topic (see _add()). """
        if topic:
            key = (topic,)
        else:
            key = (connection.topic, connection.msgtype, connection.digest, str(connection.ext))
        if key not in self.connections:
            self.connections[key] = _add(self.writer, self.is2, self.store, connection, topic, msgtype, latch)
        self.writer.write(self.connections[key], timestamp, data)

    def serialize(self, message, msgtype: str):
        """ The bytes of a message in the format of the bag. """
        if self.is2:
            return self.store.serialize_cdr(message, msgtype)
        return self.store.serialize_ros1(message, msgtype)


_WORKER_CONFIG = None


def _start_worker(config: dict) -> None:
    global _WORKER_CONFIG
    _WORKER_CONFIG = spindle.LidarConfig(config)


def _encode_in_worker(cloud: dict, bound: float, fast: bool = False) -> tuple:
    """ (the blob, '') or (None, why the cloud cannot be coded). """
    try:
        return pointcloud2.encode_cloud(types.SimpleNamespace(**cloud), _WORKER_CONFIG, bound, fast), ''
    except Exception as e:         # A cloud that fails is kept as it is, and reported.
        return None, '{}: {}'.format(type(e).__name__, e) if not isinstance(e, ValueError) else str(e)


def _plain(message) -> dict:
    """ What the codec needs of a message, to send it to a worker. """
    return dict(fields=[types.SimpleNamespace(name=f.name, offset=f.offset, datatype=f.datatype, count=f.count)
                        for f in message.fields],
                data=bytes(message.data), width=message.width, height=message.height, point_step=message.point_step,
                row_step=message.row_step, is_bigendian=bool(message.is_bigendian))


def compress(source: str, out: str, topic: str, config: str, bound: float = 0.02, workers: int = 1,
             fast: bool = False) -> dict:
    """
    Compress a PointCloud2 topic of a bag.
    :param source: The bag.
    :param out: The bag to write.
    :param topic: The PointCloud2 topic.
    :param config: The configuration file of the lidar (fit_bags()), or the name of a shipped one.
    :param bound: The largest error of every point in meters.
    :param workers: The number of processes that code.
    :param fast: spindle-fast (see api.encode()).
    :return: {'coded': clouds, 'raw': clouds kept as they were, 'reason': of the first, 'bytes_in', 'bytes_out'}.
    """
    if not bound > 0:
        raise ValueError('The bound must be positive, not {}'.format(bound))
    config = api.load_config(config)
    pointcloud2.check_config(config)
    compressed_topic = topic.rstrip('/') + '/spindle'
    stats = {'coded': 0, 'raw': 0, 'reason': '', 'bytes_in': 0, 'bytes_out': 0}
    with _open([source]) as (reader, store):
        lidar = {c.id for c in _connections(reader, topic, CLOUD)}
        if any(c.topic == compressed_topic for c in reader.connections):
            raise ValueError('The bag already has the topic {}'.format(compressed_topic))
        compressed_type = store.types[COMPRESSED]
        pool = concurrent.futures.ProcessPoolExecutor(
            max(workers, 1), mp_context=multiprocessing.get_context('spawn'), initializer=_start_worker,
            initargs=(config.data,))
        with pool, _Output(reader, store, source, out) as output:
            # The messages in the order of the bag; a cloud waits for its worker.
            queue = collections.deque()
            announced = []
            pending = [0]                      # The clouds in the queue that wait for their worker.

            def write_next() -> None:
                connection, timestamp, raw, message, job = queue.popleft()
                if job is None:
                    output.write(timestamp, raw, connection)
                    return
                pending[0] -= 1
                blob, reason = job.result()
                if blob is None:
                    stats['raw'] += 1
                    stats['reason'] = stats['reason'] or reason
                    output.write(timestamp, raw, connection)
                    return
                if not announced:
                    announced.append(True)
                    text = store.types[STRING](data=json.dumps(config.data))
                    output.write(timestamp, output.serialize(text, STRING), connection,
                                 topic=compressed_topic + '/config', msgtype=STRING, latch=True)
                small = compressed_type(
                    header=message.header, height=message.height, width=message.width, fields=message.fields,
                    is_bigendian=message.is_bigendian, point_step=message.point_step, row_step=message.row_step,
                    compressed_data=np.frombuffer(blob, dtype=np.uint8), is_dense=message.is_dense,
                    format=pointcloud2.FORMAT)
                data = output.serialize(small, COMPRESSED)
                stats['coded'] += 1
                stats['bytes_in'] += len(raw)
                stats['bytes_out'] += len(data)
                output.write(timestamp, data, connection, topic=compressed_topic, msgtype=COMPRESSED)

            for connection, timestamp, raw in reader.messages():
                if connection.id in lidar:
                    message = reader.deserialize(raw, connection.msgtype)
                    job = pool.submit(_encode_in_worker, _plain(message), bound, fast)
                    queue.append((connection, timestamp, raw, message, job))
                    pending[0] += 1
                else:
                    queue.append((connection, timestamp, raw, None, None))
                while queue and (queue[0][4] is None or queue[0][4].done()):
                    write_next()
                # At most 4 clouds per worker wait. Other messages in between do not count: a bag has many.
                while pending[0] > 4 * max(workers, 1):
                    write_next()
            while queue:
                write_next()
            if stats['raw'] and not stats['coded']:
                raise ValueError('No cloud of {} could be coded. The first: {}'.format(topic, stats['reason']))
    return stats


def decompress(source: str, out: str, topic: str = '', config: Optional[str] = None) -> int:
    """
    Turn a compressed bag back into a bag with PointCloud2 messages.
    :param source: The compressed bag.
    :param out: The bag to write.
    :param topic: The compressed topic, if the bag has several.
    :param config: A configuration file to use instead of the one in the bag.
    :return: The number of clouds decoded.
    """
    with _open([source]) as (reader, store):
        if not topic:
            found = sorted({c.topic for c in reader.connections if c.msgtype == COMPRESSED})
            if len(found) != 1:
                raise ValueError('Give --topic: the bag has {} compressed topics ({})'.format(
                    len(found), ', '.join(found)))
            topic = found[0]
        if not topic.endswith('/spindle'):
            raise ValueError('The topic {} does not end in /spindle'.format(topic))
        cloud_topic, config_topic = topic[:-len('/spindle')], topic + '/config'
        coded = {c.id for c in _connections(reader, topic, COMPRESSED)}
        configs = {}
        stored = [c for c in reader.connections if c.topic == config_topic]
        if config:
            loaded = api.load_config(config)
            configs[pointcloud2.config_hash(loaded)] = loaded
        elif stored:
            for connection, _, raw in reader.messages(connections=stored):
                loaded = spindle.LidarConfig(json.loads(reader.deserialize(raw, connection.msgtype).data))
                configs[pointcloud2.config_hash(loaded)] = loaded
        if not configs:
            raise ValueError('The bag holds no configuration: give --config')
        cloud_type = store.types[CLOUD]
        # Clouds that were not coded are on the original topic: the decoded ones join their connection.
        kept = next((c for c in reader.connections if c.topic == cloud_topic and c.msgtype == CLOUD), None)
        count = 0
        with _Output(reader, store, source, out) as output:
            for connection, timestamp, raw in reader.messages():
                if connection.topic == config_topic:
                    continue
                if connection.id not in coded:
                    output.write(timestamp, raw, connection)
                    continue
                message = reader.deserialize(raw, connection.msgtype)
                if message.format != pointcloud2.FORMAT:
                    raise ValueError('The format of a cloud on {} is {}, not spindle'.format(topic, message.format))
                blob = bytes(message.compressed_data)
                key = pointcloud2.unpack(blob)[0]['sha256']
                used = configs.get(key) or next(iter(configs.values()))
                data = pointcloud2.decode_cloud(message, blob, used)
                cloud = cloud_type(
                    header=message.header, height=message.height, width=message.width, fields=message.fields,
                    is_bigendian=message.is_bigendian, point_step=message.point_step, row_step=message.row_step,
                    data=np.frombuffer(data, dtype=np.uint8), is_dense=message.is_dense)
                if kept:
                    output.write(timestamp, output.serialize(cloud, CLOUD), kept)
                else:
                    output.write(timestamp, output.serialize(cloud, CLOUD), connection, topic=cloud_topic,
                                 msgtype=CLOUD)
                count += 1
    return count


def main(argv: Optional[list] = None) -> None:
    """ Run "spindle bag" (see the module docstring). """
    parser = argparse.ArgumentParser(prog='spindle bag', description='Compress the lidar topic of ROS bags.')
    commands = parser.add_subparsers(dest='command', required=True)
    sub = commands.add_parser('fit', help='Make the configuration of the lidar of a topic.')
    sub.add_argument('bags', nargs='+', help='ROS 1 bags or folders of ROS 2 bags.')
    sub.add_argument('--topic', required=True, help='The PointCloud2 topic.')
    sub.add_argument('--name', required=True, help='The name of the configuration.')
    sub.add_argument('--sweeps', type=int, default=20, help='The number of sweeps to fit on.')
    sub.add_argument('--out', default='.', help='The folder to write the configuration to.')
    sub = commands.add_parser('compress', help='Compress the PointCloud2 topic of a bag.')
    sub.add_argument('bag', help='A ROS 1 bag or the folder of a ROS 2 bag.')
    sub.add_argument('out', help='The bag to write.')
    sub.add_argument('--topic', required=True, help='The PointCloud2 topic.')
    sub.add_argument('--config', required=True, help='The configuration of the lidar (spindle bag fit).')
    sub.add_argument('--bound', type=float, default=0.02, help='The largest error of every point in meters.')
    sub.add_argument('--fast', action='store_true', help='spindle-fast: a few times faster, slightly larger.')
    sub.add_argument('--workers', type=int, default=max((os.cpu_count() or 2) // 2, 1), help='Processes that code.')
    sub = commands.add_parser('decompress', help='Turn a compressed bag back into a bag with PointCloud2.')
    sub.add_argument('bag', help='The compressed bag.')
    sub.add_argument('out', help='The bag to write.')
    sub.add_argument('--topic', default='', help='The compressed topic, if the bag has several.')
    sub.add_argument('--config', default=None, help='A configuration file instead of the one in the bag.')
    args = parser.parse_args(argv)
    try:
        if args.command == 'fit':
            for path in fit_bags(args.bags, args.topic, args.name, args.out, args.sweeps):
                print('Wrote {} ({} bytes)'.format(path, os.path.getsize(path)))
        elif args.command == 'compress':
            s = compress(args.bag, args.out, args.topic, args.config, args.bound, args.workers, args.fast)
            print('Wrote {}: {} clouds coded, {:.1f} times smaller'.format(
                args.out, s['coded'], s['bytes_in'] / max(s['bytes_out'], 1)))
            if s['raw']:
                print('{} clouds are kept as they were. The first: {}'.format(s['raw'], s['reason']))
        else:
            count = decompress(args.bag, args.out, args.topic, args.config)
            print('Wrote {}: {} clouds decoded'.format(args.out, count))
    except (ValueError, FileNotFoundError, ImportError) as e:
        sys.exit('Error: {}'.format(e))
