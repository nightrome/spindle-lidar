# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Code a sensor_msgs/PointCloud2 with Spindle. The functions take any object with the attributes of the message, from
rclpy, rospy or rosbags, so this module needs no ROS. The main functions are encode_cloud() and decode_cloud().

The cloud is read like the files that 'spindle fit' reads (readers.read_generic()): its fields are described by the
section 'reader' of the configuration, so the configuration of a lidar in ROS is one that fit made. The decoded cloud
has the layout of the original one (fields, point_step, row_step, width, height). x, y, z are within the bound, the
intensity keeps the ranking of the returns, the time is within the bound of its channel (or the rounding of its
stored float), and every other field is exactly as it was. Points that the codec cannot take (x, y or z not finite)
and fields that Spindle would not give back as promised are stored losslessly next to the payload. The bytes between
the fields (padding) become zero.

The coded cloud is one blob:
- 4 bytes 'SPPC', 1 byte the version (1), 4 bytes the length of the header (uint32, little-endian);
- the header, JSON: {'config': name, 'sha256': config_hash(), 'points': N, 'sections': [[name, bytes], ...]};
- the sections: 'spindle' (a Spindle file, api.encode(), of the kept points), and compressed with Zstandard 'dropped'
  (the uint32 positions of the points that are not kept), 'records' (their bytes), 'order' (uint32, the position among
  the kept points of every decoded point, if the codec changed the order) and 'field:<name>' (a field as it was).
"""

import hashlib
import json
import struct
from typing import Dict, Optional

import numpy as np

from . import api
from . import codec as spindle
from . import packing
from . import readers

MAGIC = b'SPPC'
VERSION = 1
# The format string of the message point_cloud_interfaces/CompressedPointCloud2.
FORMAT = 'spindle'
# The numpy type of every datatype of sensor_msgs/PointField.
DATATYPES = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}


def config_hash(config: spindle.LidarConfig) -> str:
    """
    A hash of the content of a configuration: a cloud decodes only with the very tables that coded it, and fitting
    again under the same name gives other tables.
    :param config: The LidarConfig.
    :return: The SHA-256 of its JSON (without the section 'fast', which only the encoder reads).
    """
    return hashlib.sha256(json.dumps(config.decoder_data(), sort_keys=True).encode()).hexdigest()


def record_type(cloud) -> np.dtype:
    """
    The type of one point of a cloud, with the padding between the fields.
    :param cloud: A PointCloud2 or CompressedPointCloud2 message.
    :return: A structured dtype of point_step bytes. A field with count k > 1 gives the fields <name>0 to <name>k-1.
    """
    order = '>' if cloud.is_bigendian else '<'
    names, formats, offsets = [], [], []
    for f in cloud.fields:
        if f.datatype not in DATATYPES:
            raise ValueError('The field {} has the unknown datatype {}'.format(f.name, f.datatype))
        dt = np.dtype(order + DATATYPES[f.datatype])
        for k in range(max(int(f.count), 1)):
            names.append(f.name if f.count <= 1 else '{}{}'.format(f.name, k))
            formats.append(dt)
            offsets.append(int(f.offset) + k * dt.itemsize)
    return np.dtype({'names': names, 'formats': formats, 'offsets': offsets, 'itemsize': int(cloud.point_step)})


def points_of(cloud) -> np.ndarray:
    """
    The points of a cloud, row by row, without the padding at the end of a row.
    :param cloud: A PointCloud2 message.
    :return: <record_type(): width * height>. The points.
    """
    width, height, step = int(cloud.width), int(cloud.height), int(cloud.point_step)
    data = np.frombuffer(bytes(cloud.data), dtype=np.uint8)
    row = int(cloud.row_step) if height > 1 else width * step
    if row < width * step or len(data) < row * (height - 1) + width * step:
        raise ValueError('The data of the cloud is shorter than its width, height and steps say')
    if row != width * step:
        data = np.concatenate([data[i * row:i * row + width * step] for i in range(height)])
    return np.frombuffer(data[:width * height * step].tobytes(), dtype=record_type(cloud))


def check_config(config: spindle.LidarConfig) -> None:
    """
    Fail early if a configuration cannot read a PointCloud2: it must describe named fields, as fit writes them.
    :param config: The LidarConfig.
    """
    if 'parts' in config.data:
        raise ValueError('The configuration {} is of lidars of several models, which is not supported for point '
                         'clouds: code the topic of every lidar on its own'.format(config.name))
    reader = config['reader'] if 'reader' in config.data else {}
    if reader.get('format') not in readers.GENERIC or 'fields' not in reader:
        raise ValueError('The configuration {} does not describe the fields of a point cloud. Make one for your lidar '
                         'with "spindle bag fit" or "spindle fit"'.format(config.name))
    if 'intensity_map' in reader or isinstance(reader.get('lidar_poses'), dict) and 'table' in reader['lidar_poses']:
        raise ValueError('The configuration {} is not supported for point clouds'.format(config.name))


def _read_sweep(config: spindle.LidarConfig, points: np.ndarray) -> dict:
    """ readers.read() and the order rule for the points of a cloud. """
    fields = {name: points[name].astype(points[name].dtype.newbyteorder('=')) for name in points.dtype.names}
    sweep = readers.read_generic(config['reader'], fields)
    if config['reader'].get('laser_index') in ('turns', 'elevation_rank'):
        sweep['points'][:, 4] = readers.limit_lasers(sweep['points'][:, :3], sweep['points'][:, 4],
                                                     api.num_laser_indices(config))
    return readers.apply_order_rule(sweep, config)


def _restore(config: spindle.LidarConfig, decoded: dict, out: np.ndarray,
             where: np.ndarray) -> Dict[str, Optional[float]]:
    """
    Write the fields that Spindle codes into the points of a cloud, the inverse of readers.read_generic().
    :param config: The LidarConfig.
    :param decoded: api.decode() of the kept points.
    :param out: <record_type(): N>. The points of the cloud, written in place.
    :param where: <np.int64: M>. The position in out of every decoded point.
    :return: {field: None if the field must be exact, else the error that the channel allows in the stored unit}.
             Only the fields in this dict were written.
    """
    reader, names = config['reader'], config['reader']['fields']
    points, extra = decoded['points'].astype(np.float64), decoded['extra']
    values, allowed = {}, {}
    for i, axis in enumerate('xyz'):
        values[names[axis]] = points[:, i] / float(reader.get('xyz_scale', 1.0))
    if names.get('intensity') is not None:
        if 'intensity_values' in reader:
            table = np.array(reader['intensity_values'], dtype=np.float64)
            values[names['intensity']] = table[np.clip(points[:, 3].astype(np.int64), 0, len(table) - 1)]
        else:
            values[names['intensity']] = points[:, 3] / float(reader.get('intensity_scale', 1.0))
    if names.get('laser') is not None and reader.get('laser_index', 'stored') == 'stored':
        values[names['laser']] = points[:, 4] - reader.get('laser_offset', 0)
    if names.get('time') is not None and 'time' in extra:
        step = float(reader.get('time_ticks', 1.0))
        ticks = np.asarray(extra['time'])
        values[names['time']] = ticks if step == 1.0 and out[names['time']].dtype.kind in 'iu' else ticks / step
        spec = config['extra']['time']
        allowed[names['time']] = spec['bound'] / spec['unit'] / step
    for name in reader.get('extra_fields', []):
        if name in extra:
            values[name] = np.asarray(extra[name])
    for name, v in values.items():
        if out[name].dtype.kind in 'iu' and v.dtype.kind == 'f':
            info = np.iinfo(out[name].dtype)
            v = np.clip(np.round(v), info.min, info.max)
        out[name][where] = v
        allowed.setdefault(name, None)
    return allowed


def _as_promised(original: np.ndarray, restored: np.ndarray, allowed: Optional[float]) -> bool:
    """ Whether a restored field is the original one: exactly, or for the time up to the error of its channel. """
    if original.dtype.kind in 'iu':
        if allowed is None:
            return np.array_equal(original, restored)
        return bool(np.all(np.abs(original.astype(np.int64) - restored.astype(np.int64)) <= allowed))
    a, b = original.astype(np.float64), restored.astype(np.float64)
    if allowed is not None:
        # A float time also may be off by its rounding, as when the reader takes its ticks (readers.time_ticks()).
        slack = np.maximum(allowed, 2 * np.spacing(np.abs(original)).astype(np.float64))
    elif original.dtype.itemsize == 8:
        slack = 2.0 ** -42 * np.nanmax(np.abs(a), initial=0.0)     # The promise for float64 extra fields.
    else:
        slack = 0.0
    return bool(np.all((np.abs(a - b) <= slack) | (np.isnan(a) & np.isnan(b))))


def _pack(config: spindle.LidarConfig, count: int, sections: list) -> bytes:
    """ The blob of the module docstring. """
    header = json.dumps({'config': config.name, 'sha256': config_hash(config), 'points': count,
                         'sections': [[name, len(data)] for name, data in sections]}).encode()
    return MAGIC + struct.pack('<BI', VERSION, len(header)) + header + b''.join(data for _, data in sections)


def unpack(blob: bytes) -> tuple:
    """
    The parts of a coded cloud.
    :param blob: The compressed_data of the message.
    :return: (the header, {section: bytes}).
    """
    if blob[:4] != MAGIC or len(blob) < 9:
        raise ValueError('Not a point cloud coded with Spindle')
    version, size = struct.unpack('<BI', blob[4:9])
    if version != VERSION:
        raise ValueError('Coded point cloud version {} is not supported'.format(version))
    header = json.loads(blob[9:9 + size].decode())
    sections, i = {}, 9 + size
    for name, length in header['sections']:
        sections[name] = blob[i:i + length]
        i += length
    if i != len(blob):
        raise ValueError('The coded point cloud is cut off or has extra bytes')
    return header, sections


def encode_cloud(cloud, config: spindle.LidarConfig, bound: float = 0.02, fast: bool = False) -> bytes:
    """
    Code a PointCloud2.
    :param cloud: The sensor_msgs/PointCloud2 message.
    :param config: The configuration of the lidar (api.load_config()).
    :param bound: The largest error of every point in meters.
    :param fast: spindle-fast (see api.encode()).
    :return: The compressed_data of a CompressedPointCloud2 whose other attributes are those of the cloud.
    :raises ValueError: If the cloud cannot be coded with this configuration (other fields, for example).
    """
    check_config(config)
    original = points_of(cloud)
    names = config['reader']['fields']
    missing = {names[c] for c in 'xyz'} - set(original.dtype.names or ())
    if missing:
        raise ValueError('The cloud has no fields {}'.format(sorted(missing)))
    sweep = _read_sweep(config, original) if len(original) else None
    if sweep is None or len(sweep['points']) == 0:
        return _pack(config, len(original), [
            ('dropped', packing.zstd_compress(np.arange(len(original), dtype='<u4').tobytes(), 10)),
            ('records', packing.zstd_compress(original.tobytes(), 10))])
    # Decoded point k is the point where[k] of the cloud.
    order = sweep.get('order', np.arange(len(sweep['index'])))
    where = sweep['index'][order]
    if config.get('grid', {}).get('source') == 'placeholders':
        # A grid with placeholders (nuScenes): the decoder leaves out the cells without a return, so these points are
        # kept as they were, like the points that the codec does not take.
        if config.get('extra'):
            raise ValueError('A configuration with placeholders and extra channels is not supported for point clouds')
        where = where[spindle.real_cells(np.asarray(sweep['points'], dtype=np.float32))]
    kept = np.sort(where)
    dropped = np.setdiff1d(np.arange(len(original)), kept)
    data = api.encode(config, sweep, bound, fast=fast)
    sections = [('spindle', data)]
    if len(dropped):
        sections += [('dropped', packing.zstd_compress(dropped.astype('<u4').tobytes(), 10)),
                     ('records', packing.zstd_compress(original[dropped].tobytes(), 10))]
    if not np.array_equal(where, kept):
        sections.append(('order', packing.zstd_compress(np.searchsorted(kept, where).astype('<u4').tobytes(), 10)))

    # Check what a receiver will get, in the type of the cloud.
    restored = np.zeros(len(original), dtype=original.dtype)
    allowed = _restore(config, api.decode(data, config), restored, where)
    xyz = [names[c] for c in 'xyz']
    scale = float(config['reader'].get('xyz_scale', 1.0))
    error = np.sqrt(sum((restored[n][kept].astype(np.float64) - original[n][kept]) ** 2 for n in xyz)) * scale
    if error.max() > bound:
        raise ValueError('A point is {:.4f} m off in the type of the cloud, more than the bound'.format(error.max()))
    intensity = names.get('intensity')
    for name in original.dtype.names:
        if name in xyz:
            continue
        if name == intensity and 'intensity_values' not in config['reader']:
            # Lossy by design, but only for values in the range that the configuration scales to 0 to 255.
            v = original[name][kept].astype(np.float64) * float(config['reader'].get('intensity_scale', 1.0))
            ok = name in allowed and bool(np.all((v >= -0.5) & (v <= 255.5)))
        elif name == intensity:
            ok = name in allowed
        else:
            ok = name in allowed and _as_promised(original[name][kept], restored[name][kept], allowed[name])
        if not ok:
            sections.append(('field:' + name, packing.zstd_compress(original[name].tobytes(), 10)))
    return _pack(config, len(original), sections)


def decode_cloud(message, blob: bytes, config: spindle.LidarConfig) -> bytes:
    """
    Decode a coded cloud.
    :param message: The CompressedPointCloud2 message, or any object with its fields, point_step, row_step, width,
                    height and is_bigendian.
    :param blob: Its compressed_data.
    :param config: The configuration that coded it.
    :return: The data of the PointCloud2 with the attributes of the message.
    """
    header, sections = unpack(bytes(blob))
    if header['config'] != config.name or header['sha256'] != config_hash(config):
        raise ValueError('The cloud was coded with the configuration {} ({}), not with this {} ({})'.format(
            header['config'], header['sha256'][:8], config.name, config_hash(config)[:8]))
    width, height, step = int(message.width), int(message.height), int(message.point_step)
    if header['points'] != width * height:
        raise ValueError('The coded cloud has {} points, the message says {}'.format(header['points'], width * height))
    try:
        return _decode(message, sections, config, width, height, step)
    except (KeyError, IndexError, packing.ZstdError, struct.error) as e:
        raise ValueError('The coded point cloud is damaged ({}: {})'.format(type(e).__name__, e)) from None


def _decode(message, sections: dict, config: spindle.LidarConfig, width: int, height: int, step: int) -> bytes:
    """ decode_cloud() for the sections of a blob. """
    dtype = record_type(message)
    out = np.zeros(width * height, dtype=dtype)
    dropped = np.frombuffer(packing.zstd_decompress(sections['dropped']), dtype='<u4') if 'dropped' in sections else []
    keep = np.ones(len(out), dtype=bool)
    keep[dropped] = False
    kept = np.flatnonzero(keep)
    if 'spindle' in sections:
        where = kept
        if 'order' in sections:
            where = kept[np.frombuffer(packing.zstd_decompress(sections['order']), dtype='<u4')]
        _restore(config, api.decode(sections['spindle'], config), out, where)
    for name, data in sections.items():
        if name.startswith('field:'):
            field = name[len('field:'):]
            out[field] = np.frombuffer(packing.zstd_decompress(data), dtype=dtype[field])
    raw = out.view(np.uint8).reshape(len(out), step)
    if 'records' in sections:
        # Byte for byte, with their padding.
        raw[dropped] = np.frombuffer(packing.zstd_decompress(sections['records']), dtype=np.uint8).reshape(-1, step)
    row = int(message.row_step) if height > 1 else width * step
    if row == width * step:
        return raw.tobytes()
    rows = np.zeros((height, row), dtype=np.uint8)
    rows[:, :width * step] = raw.reshape(height, width * step)
    return rows.tobytes()
