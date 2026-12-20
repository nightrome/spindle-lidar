# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The simple interface of Spindle: read a sweep of a dataset, encode it into a Spindle file and decode it again.

    from spindle_lidar import api
    config = api.load_config('kitti_hdl64e')
    sweep = api.read_sweep(config, '/data/kitti/dataset/sequences/00/velodyne/000000.bin')
    data = api.encode(config, sweep, bound=0.02)          # bytes: a small header and the payload
    decoded = api.decode(data)                             # {'points': <N, 5>, 'extra': {...}, ...}

A Spindle file holds a header and the payload of SpindleCodec:
- 4 bytes 'SPDL', 1 byte the version of the file (1);
- 1 byte the length of the name of the configuration, then the name (ASCII);
- 8 bytes the bound in meters (float64);
- 1 byte the number of lidar poses, then 12 float64 per pose (rotation row by row, translation), for files whose
  configuration takes the poses of the lidars from the dataset (Argoverse 2, see poses_in_header()), else 0;
- the payload.
The decoder finds the configuration by its name among the shipped ones, or takes the one it is given.
"""

import os
import struct
from typing import List, Optional, Union

import numpy as np

from . import codec as spindle
from . import readers

MAGIC = b'SPDL'
VERSION = 1


def lidars() -> List[str]:
    """
    The lidars that Spindle ships a tested configuration for.
    :return: The names of the configurations.
    """
    return sorted(f[:-5] for f in os.listdir(spindle.CONFIG_DIR) if f.endswith('.json'))


def check_name(name: str) -> None:
    """
    The name of a configuration is written into every Spindle file (one length byte, then ASCII) and into the name of
    the configuration file.
    :param name: The name.
    :raises ValueError: If it is empty, longer than 255 characters, not ASCII, or has a path separator.
    """
    if not name or len(name) > 255 or not name.isascii() or '/' in name or '\\' in name:
        raise ValueError('The name of a configuration must be 1 to 255 ASCII characters without / or \\, not '
                         '{!r}'.format(name if len(name) <= 40 else name[:40] + '...'))


def load_config(name: str) -> spindle.LidarConfig:
    """
    Load a configuration.
    :param name: The name of a shipped configuration (see lidars()) or the path of a configuration file.
    :return: The configuration.
    """
    if not os.path.isfile(name) and name not in lidars() and not os.environ.get('SPINDLE_CONFIG_' + name.upper()):
        raise ValueError('{} is neither a configuration file nor a shipped configuration ({})'.format(
            name, ', '.join(lidars())))
    return spindle.LidarConfig.load(name)


def num_laser_indices(config: spindle.LidarConfig) -> int:
    """
    The number of laser indices of a sweep of a configuration (all lidars and all parts of the file).
    :param config: The configuration.
    :return: The number of laser indices, or None for a configuration without lasers (a lidar that does not spin, stored
             on the grid).
    """
    if 'lasers' not in config.data and 'parts' not in config.data:
        return None
    if 'parts' in config.data:
        return max(int(p['lasers'][1]) for p in config['parts'])
    return len(config['lasers']['ring_of_row']) * int(config.get('lidars', 1))


def list_sweeps(config: spindle.LidarConfig, root: str) -> List[str]:
    """
    The sweeps of a dataset that the reader of a configuration can read.
    :param config: The configuration.
    :param root: The folder of the dataset (see the entry layout of the reader of the configuration).
    :return: The sweeps, sorted.
    """
    return readers.list_sweeps(dict(config['reader'], root=root))


def read_sweep(config: spindle.LidarConfig, path: str, root: Optional[str] = None) -> Optional[dict]:
    """
    Read one sweep of a dataset, in the order that Spindle keeps.
    :param config: The configuration of the lidar.
    :param path: The sweep: a file, or what list_sweeps() returns (Waymo: '<segment>#<frame>').
    :param root: The folder of the dataset, for a reader that needs it (the shipped readers read a sweep from its path).
    :return: The sweep: 'points' <np.float32: N, 5> (x, y, z, intensity, laser), and if the file has them 'column',
             'extra' (the other channels) and 'lidars' (the poses of the lidars). None if the file is missing.
    """
    reader = dict(config['reader'], root=root) if root else config['reader']
    sweep = readers.read(reader, path, num_laser_indices(config))
    return None if sweep is None else readers.apply_order_rule(sweep, config)


def poses_in_header(config: spindle.LidarConfig) -> bool:
    """
    Whether a Spindle file of a configuration stores the poses of its lidars in its header: only if the configuration
    takes them from the dataset (Argoverse 2). Poses that the reader fits (ZOD) are stored in the payload.
    :param config: The configuration.
    :return: Whether the header holds the poses.
    """
    return ('parts' not in config.data and int(config.get('lidars', 1)) > 1
            and config.get('lidar_poses') != 'payload')


_FAST_TABLES = {}    # spindle-fast: the choices learned from the first sweep of a configuration without them.


def encode(config: spindle.LidarConfig, sweep: dict, bound: float = 0.02, threads: Optional[int] = None,
           fast: bool = False) -> bytes:
    """
    Encode a sweep into a Spindle file. The encoder decodes its own payload and checks every rule (order, laser,
    bound, intensity ranks, extra channels) before it returns. With fast=True (spindle-fast) it is a few times faster:
    every choice is fixed per lidar and the slow steps are skipped, also the full decode (see SpindleCodec). The file is
    a little larger, and any Spindle decoder reads it.
    :param config: The configuration of the lidar.
    :param sweep: A sweep of read_sweep().
    :param bound: The largest error of every point in meters.
    :param threads: The number of threads of the encoder. None: all available cores, 1: everything in the calling
                    thread. The file is the same for every number of threads.
    :param fast: spindle-fast.
    :return: The file, as bytes.
    """
    if not 0 < bound < float('inf'):
        raise ValueError('The bound must be a positive, finite number of meters, not {}'.format(bound))
    if sweep.get('config', config.name) != config.name:
        # KITScenes: one folder holds sweeps of two lidars, and the reader tells them apart.
        raise ValueError('{} is a sweep of the lidar of {}, not of {}'.format(sweep.get('name', 'This'),
                                                                          sweep['config'], config.name))
    check_name(config.name)
    shape = np.shape(sweep['points'])
    if len(shape) != 2 or shape[1] < 5:
        raise ValueError('The points of a sweep are an array with a row per point and the columns x, y, z, intensity '
                         'and laser, not an array of shape {}'.format(shape))
    if 'part_shifts' in sweep:
        raise ValueError('A Spindle file does not store the moves of the parts of a sweep (reader option run_shift); '
                         'the 123D adapter does')
    poses = sweep.get('lidars')
    # Points in another frame than that of the lidar (PandaSet: the world) are coded in the frame of the lidar, a bit
    # inside the bound for the rounding of the points to float32 there.
    tol = bound * FRAME_SHARE if 'frame_pose' in sweep else bound
    codec = spindle.SpindleCodec(config, tol, poses, threads=threads, fast=fast)
    if fast and codec.fast_table is None:
        codec.fast_table = _FAST_TABLES.get((config.name, config.size_bytes()))
    payload = codec.encode(sweep['points'], sweep.get('column'), sweep.get('extra'))
    if fast:
        _FAST_TABLES[(config.name, config.size_bytes())] = codec.fast_table
    name = config.name.encode('ascii')
    header = MAGIC + struct.pack('<BB', VERSION, len(name)) + name + struct.pack('<d', bound)
    if 'frame_pose' in sweep:
        poses = [sweep['frame_pose']]     # The pose of the lidar in the frame of the file.
    elif not poses_in_header(config):
        poses = None                 # Fitted by the reader and stored in the payload (ZOD).
    header += struct.pack('<B', len(poses or []))
    for rot, trans in poses or []:
        header += np.concatenate([np.asarray(rot, np.float64).ravel(), np.asarray(trans, np.float64)]).tobytes()
    return header + payload


FRAME_SHARE = 0.995     # The share of the bound for points coded in the frame of their lidar (see encode()).


def decode(data: bytes, config: Optional[Union[str, spindle.LidarConfig]] = None) -> dict:
    """
    Decode a Spindle file.
    :param data: The file, as bytes.
    :param config: The configuration, if it is not a shipped one (a LidarConfig or a path).
    :return: {'points': <np.float32: N, 5> x, y, z, intensity, laser in the order of read_sweep() (the order of the
             original file, except that Argoverse 2 and ZOD sort the points of the same time by lidar and laser;
             float64 in the frame of the file if that is not the frame of the lidar, PandaSet: the world),
             'extra': the other channels, 'lidar': the name of the configuration, 'bound': the bound in meters}.
    """
    if data[:4] == b'SP3D':
        raise ValueError('A blob of the 123D adapter: decode it with py123d_codec.load_sweep()')
    if data[:4] != MAGIC:
        raise ValueError('Not a Spindle file')
    if len(data) < 6:
        raise ValueError('The Spindle file is cut off')
    version, size = struct.unpack('<BB', data[4:6])
    if version != VERSION:
        raise ValueError('Spindle file version {} is not supported'.format(version))
    name = data[6:6 + size].decode('ascii')
    i = 6 + size
    if len(data) < i + 9:
        raise ValueError('The Spindle file is cut off')
    bound = struct.unpack('<d', data[i:i + 8])[0]
    count = data[i + 8]
    i += 9
    if len(data) < i + 96 * count:
        raise ValueError('The Spindle file is cut off')
    poses = []
    for _ in range(count):
        values = np.frombuffer(data[i:i + 96], dtype=np.float64)
        poses.append((values[:9].reshape(3, 3).copy(), values[9:].copy()))
        i += 96
    if config is None:
        config = load_config(name)
    elif isinstance(config, str):
        config = load_config(config)
    frame = 'frame_pose' in config['reader'] and len(poses) == 1
    codec = spindle.SpindleCodec(config, bound, None if frame else poses or None)
    try:
        points = codec.decode(data[i:])
    except (IndexError, struct.error) as e:
        raise ValueError('The Spindle file is cut off or damaged ({}: {})'.format(type(e).__name__, e)) from None
    if config.get('grid', {}).get('source') == 'placeholders':
        points = spindle.from_grid(points)       # nuScenes: drop the placeholders of the grid.
    if frame:
        # Back to the frame of the file (PandaSet: the world), in float64.
        rot, trans = poses[0]
        points = points.astype(np.float64)
        points[:, :3] = points[:, :3] @ rot.T + trans
    return {'points': points, 'extra': codec.last_extra, 'lidar': name, 'bound': bound}
