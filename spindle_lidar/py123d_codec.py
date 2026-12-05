# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Spindle as a lidar codec of 123D (py123d 0.7.0), without changing 123D.

    from spindle_lidar import py123d_codec
    py123d_codec.install()                                  # Once, before 123D writes or reads a log.
    config = py123d_codec.log_writer_config(bound=0.02)     # Pass it where 123D takes its LogWriterConfig.

123D has no registry for lidar codecs. Its writer (ArrowLidarWriter._prepare_lidar_data) picks the codec by name, and
its reader (_decode_lidar_binary in arrow_lidar.py) finds the codec from the first bytes of the blob. install() plugs
Spindle into both places: the writer class of ArrowLogWriter becomes SpindleArrowLidarWriter, which codes a sweep with
Spindle if the codec is 'spindle', and the decoder of the reader decodes a blob that starts with MAGIC with Spindle and
every other blob as before.

The adapter codes the tested lidars of four datasets of 123D with their configuration (DATASET_CONFIGS): nuScenes,
KITTI-360, Argoverse 2 and the top lidar of Waymo. The decoder gives every row of 123D, with every feature:
- The points are within the bound, in the order of 123D (Argoverse 2: up to equal times, as its configuration keeps
  them), and the intensity keeps its ranks.
- What Spindle does not code is stored next to the payload: the other lidars of a sweep (the four short-range lidars
  of Waymo) on a grid within the bound, the rare point that misses the bound in the frame of the car, and the features
  of 123D that the payload does not give within their tolerance (TOLERANCES), e.g. the labels of Waymo.
- Waymo: Spindle codes the top lidar from the original TFRecord file with every field of its range images, and the
  decoder computes the points of 123D from it as the Waymo devkit does (waymo_from_spindle()). The ranks of the
  intensity are kept on the scale of the configuration, 255 tanh(intensity). 123D stores 255 times the intensity as
  uint8, which wraps for the brightest returns, so against the intensity of 123D the rank correlation can be slightly
  below 0.98.

The datasets other than nuScenes use blobs of version 2 (encode_sweep(), load_sweep()): magic, version, then three
sections with a length each: a JSON header (dataset, configuration, bound, poses, features), the Spindle payload and
the side data (pack_features()).

nuScenes uses blobs of version 1. A blob holds, in order: a header (magic, version, flags, bound, name of the
configuration, a constant lidar id, the pose of the lidar in the ego frame), then sections with a length each: the
Spindle payload of the firing x laser grid, the points close to the sensor, the mask of these points if it cannot be
found from the decoded grid, and the other features of 123D. 123D gives the points in the ego frame. Spindle works in the lidar frame, so the points are moved back with the pose of
the lidar (lidar_to_imu_se3). The decoder of 123D gets only the blob, so the pose is stored in it (96 bytes). The points
with |x| < 1 m and |y| < 1 m in the lidar frame (the car itself and the missing returns, removed by the nuScenes devkit)
are placeholders in the grid. With near = 'keep' they are stored on their own (on a grid of the bound, intensity exact;
a missing return at the sensor position costs one bit), so the decoded sweep has every row of the file, in the order of
the file. With near = 'drop' they are dropped, as the devkit does.
"""

import json
import lzma
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Tuple, Union

import numpy as np

from py123d.api.scene.arrow.modalities import arrow_lidar
from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarWriter
from py123d.common.io.lidar.path_lidar_io import load_point_cloud_data_from_path
from py123d.common.io.lidar.point_cloud_codec_config import PointCloudCodecConfig
from py123d.datatypes.sensors.lidar import Lidar, LidarFeature, LidarID, LidarMergedMetadata
from py123d.parser.base_dataset_parser import ParsedLidar

from . import readers
from .api import num_laser_indices
from .codec import LidarConfig, SpindleCodec
from .direction import fit_origins, origins
from .readers import nuscenes_grid

MAGIC = b'SP3D'     # Not the magic of a Spindle file (api.MAGIC), so that the two are never mixed up.
OLD_MAGIC = b'SPDL'  # The magic of blobs written before 1.0.0, still read.
VERSION = 1
NEAR_KEPT = 1       # Flag: the near points are stored.
MASK_STORED = 2     # Flag: the mask of the near points is stored (it could not be found from the decoded grid).
NUM_RINGS = 32
NEAR_RADIUS = 1.0   # The rule of the nuScenes devkit.
PLACEHOLDER_DISTANCE = 0.01

INTENSITY = LidarFeature.INTENSITY.serialize()
CHANNEL = LidarFeature.CHANNEL.serialize()
IDS = LidarFeature.IDS.serialize()
TIMESTAMPS = LidarFeature.TIMESTAMPS.serialize()
TOP, DOWN = int(LidarID.LIDAR_TOP), int(LidarID.LIDAR_DOWN)

# The datasets of 123D with a tested configuration of Spindle.
DATASET_CONFIGS = {'nuscenes': 'nuscenes_hdl32e', 'kitti360': 'kitti360_hdl64e', 'av2-sensor': 'av2_vlp32c',
                   'wod-perception': 'waymo_top'}


@lru_cache(maxsize=None)
def lidar_config(name: str) -> LidarConfig:
    """ The Spindle configuration of a lidar, read once. """
    return LidarConfig.load(name)


@dataclass(frozen=True)
class SpindleCodecConfig(PointCloudCodecConfig):
    """ The settings of Spindle, passed where 123D passes its codec settings (lidar_codec_config). """
    spindle_tol: float = 0.02                  # The bound: the largest error of every point, in meters.
    spindle_config: str = ''                   # The Spindle configuration ('': the one of the dataset).
    spindle_near: str = 'keep'                 # 'keep' or 'drop' the points close to the sensor.


def placeholder_mask(grid: np.ndarray) -> np.ndarray:
    """
    The placeholders of a decoded grid: points at the sensor position of their firing (see readers.nuscenes_grid()).
    :param grid: <np.float32: N, 5>. The decoded grid, 32 points per firing.
    :return: <bool: N>. True for the placeholders.
    """
    num_firings = len(grid) // NUM_RINGS
    xyz = grid[:, :3].reshape(num_firings, NUM_RINGS, 3).astype(np.float32)
    sensor = origins(fit_origins(xyz), num_firings)
    distance = np.linalg.norm(xyz.astype(np.float64) - sensor[:, None, :], axis=2).ravel()
    return distance < PLACEHOLDER_DISTANCE


def pack_sections(sections) -> bytes:
    """ Join byte strings, each after its length (uint32). """
    return b''.join(struct.pack('<I', len(s)) + s for s in sections)


def unpack_sections(blob: bytes, count: int) -> list:
    """ The inverse of pack_sections(). """
    sections, pos = [], 0
    for _ in range(count):
        (n,), pos = struct.unpack_from('<I', blob, pos), pos + 4
        sections.append(blob[pos:pos + n])
        pos += n
    return sections


def pack_features(features: Dict[str, np.ndarray]) -> bytes:
    """ The other features of 123D (for example SEMANTIC and INSTANCE), lossless. """
    parts = []
    for key, value in features.items():
        value = np.ascontiguousarray(value)
        parts += [key.encode(), value.dtype.str.encode(), value.tobytes()]
    return lzma.compress(pack_sections([struct.pack('<I', len(features))] + parts), preset=9)


def unpack_features(blob: bytes) -> Dict[str, np.ndarray]:
    """ The inverse of pack_features(). """
    raw = lzma.decompress(blob)
    (count,) = struct.unpack_from('<I', raw, 4)
    parts = unpack_sections(raw, 1 + 3 * count)[1:]
    return {parts[3 * i].decode(): np.frombuffer(parts[3 * i + 2], dtype=np.dtype(parts[3 * i + 1].decode())).copy()
            for i in range(count)}


def encode_point_cloud_as_spindle_binary(point_cloud_3d: np.ndarray, point_cloud_features: Dict[str, np.ndarray],
                                        ego_from_lidar: np.ndarray, config: SpindleCodecConfig) -> bytes:
    """
    Code a sweep as 123D hands it over.
    :param point_cloud_3d: <np.float32: N, 3>. The points in the ego frame, in the order of the file.
    :param point_cloud_features: The features of 123D: intensity and channel (the laser) are needed.
    :param ego_from_lidar: <np.float64: 4, 4>. The pose of the lidar in the ego frame (lidar_to_imu_se3).
    :param config: The Spindle settings.
    :return: The blob.
    """
    config_name = config.spindle_config or DATASET_CONFIGS['nuscenes']
    lidar = lidar_config(config_name)
    if lidar.get('grid', {}).get('source') != 'placeholders':
        raise ValueError('{} is not a configuration of the nuScenes lidar'.format(config_name))
    tol = float(config.spindle_tol)
    rotation, translation = ego_from_lidar[:3, :3], ego_from_lidar[:3, 3]
    xyz = (point_cloud_3d.astype(np.float64) - translation) @ rotation
    points = np.column_stack([xyz, point_cloud_features[INTENSITY], point_cloud_features[CHANNEL]]).astype(np.float32)
    if len(points) % NUM_RINGS != 0:
        raise ValueError('A nuScenes sweep has 32 points per firing')
    near = (np.abs(points[:, 0]) < NEAR_RADIUS) & (np.abs(points[:, 1]) < NEAR_RADIUS)

    # The grid: the near points are placeholders at the sensor position of their firing.
    codec = SpindleCodec(lidar, tol)
    grid_payload = codec.encode(nuscenes_grid(points)[0])

    # The decoder finds the near rows as the placeholders of the decoded grid. Store the mask if that fails.
    decoded = codec.decode(grid_payload)
    flags, mask_blob = 0, b''
    if not np.array_equal(placeholder_mask(decoded), near):
        flags |= MASK_STORED
        mask_blob = lzma.compress(np.packbits(near).tobytes(), preset=9)

    # The near points. About half of them are missing returns, which nuScenes stores at the sensor position: within the
    # bound of the decoded placeholder, they cost one bit. The others (the car itself) are stored on a grid of the bound,
    # relative to the placeholder. The intensity of every near point is exact.
    keep = config.spindle_near == 'keep'
    near_blob = b''
    if keep:
        flags |= NEAR_KEPT
        offset = points[near, :3].astype(np.float64) - decoded[near, :3]
        # The header stores the bound as a float32: the grid of the near points uses that value, as the decoder does.
        # A point counts as at the sensor a little inside the bound, to leave room for the roundings of the decoder.
        step = float(np.float32(tol))
        at_sensor = np.linalg.norm(offset, axis=1) <= 0.999 * tol
        cells = np.round(offset[~at_sensor] / step).astype(np.int16)
        near_blob = lzma.compress(np.packbits(at_sensor).tobytes() + cells.T.tobytes()
                                  + points[near, 3].astype(np.uint8).tobytes(), preset=9)

    # The lidar id: one byte if it is constant, else a feature like the others.
    features = {k: v for k, v in point_cloud_features.items() if k not in (INTENSITY, CHANNEL)}
    lidar_id = 255
    if IDS in features and len(features[IDS]) and np.all(features[IDS] == features[IDS][0]) and features[IDS][0] < 255:
        lidar_id = int(features.pop(IDS)[0])
    if not keep:
        features = {k: v[~near] for k, v in features.items()}
    feature_blob = pack_features(features) if features else b''

    name = config_name.encode()
    header = MAGIC + struct.pack('<BBfBB', VERSION, flags, tol, lidar_id, len(name)) + name
    header += ego_from_lidar[:3, :4].astype(np.float64).tobytes()
    return header + pack_sections([grid_payload, near_blob, mask_blob, feature_blob])


def is_spindle_binary(blob: bytes) -> bool:
    """ Whether a blob of 123D was coded by Spindle. """
    return blob[:4] in (MAGIC, OLD_MAGIC)


def load_point_cloud_from_spindle_binary(blob: bytes) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    The inverse of encode_point_cloud_as_spindle_binary().
    :param blob: The blob.
    :return: <np.float32: N, 3> the points in the ego frame, and the features (intensity, channel, ids and the others).
    """
    version, flags, tol, lidar_id, name_len = struct.unpack_from('<BBfBB', blob, 4)
    if version != VERSION:
        raise ValueError('Spindle blob version {} is not supported'.format(version))
    pos = 4 + struct.calcsize('<BBfBB')
    name = blob[pos:pos + name_len].decode()
    pos += name_len
    pose = np.frombuffer(blob[pos:pos + 96], dtype=np.float64).reshape(3, 4)
    grid_payload, near_blob, mask_blob, feature_blob = unpack_sections(blob[pos + 96:], 4)

    grid = SpindleCodec(lidar_config(name), tol).decode(grid_payload)
    if flags & MASK_STORED:
        near = np.unpackbits(np.frombuffer(lzma.decompress(mask_blob), dtype=np.uint8))[:len(grid)].astype(bool)
    else:
        near = placeholder_mask(grid)
    if flags & NEAR_KEPT:
        raw = lzma.decompress(near_blob)
        count = int(near.sum())
        nbits = (count + 7) // 8
        at_sensor = np.unpackbits(np.frombuffer(raw[:nbits], dtype=np.uint8))[:count].astype(bool)
        moved = count - int(at_sensor.sum())
        cells = np.frombuffer(raw[nbits:nbits + 6 * moved], dtype=np.int16).reshape(3, moved).T
        xyz = grid[near, :3].astype(np.float64)
        xyz[~at_sensor] += cells * np.float64(tol)
        grid = grid.copy()
        grid[near, :3] = xyz
        grid[near, 3] = np.frombuffer(raw[nbits + 6 * moved:], dtype=np.uint8)
    else:
        grid = grid[~near]

    xyz = (grid[:, :3].astype(np.float64) @ pose[:, :3].T + pose[:, 3]).astype(np.float32)
    features = {INTENSITY: np.clip(np.round(grid[:, 3]), 0, 255).astype(np.uint8),
                CHANNEL: grid[:, 4].astype(np.uint8)}
    if lidar_id != 255:
        features[IDS] = np.full(len(grid), lidar_id, dtype=np.uint8)
    if feature_blob:
        features.update(unpack_features(feature_blob))
    return xyz, features


# ---------------------------------------------------------------------------------------------------------------------
# The other datasets. A blob of version 2 holds the Spindle payload of the sweep as the reader of the dataset gives it,
# and on its own what the payload does not hold, so that the decoder gives every row of 123D.
# ---------------------------------------------------------------------------------------------------------------------

VERSION_SWEEP = 2


def _pose(poses: dict, lidar_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """ The rotation and translation of a lidar in the ego frame. """
    if lidar_id not in poses:
        raise ValueError('123D gives no pose of the lidar {}'.format(LidarID(lidar_id).name))
    pose = np.asarray(poses[lidar_id], dtype=np.float64)
    return pose[:3, :3], pose[:3, 3]


def _matrix(values: list) -> np.ndarray:
    """ A pose as a 4 x 4 matrix from its 12 values (rotation and translation, row by row). """
    pose = np.eye(4)
    pose[:3, :4] = np.array(values, dtype=np.float64).reshape(3, 4)
    return pose


def _values(pose: np.ndarray) -> list:
    """ The 12 values of a pose, see _matrix(). """
    return np.asarray(pose, dtype=np.float64)[:3, :4].ravel().tolist()


def _uint8(value: np.ndarray) -> np.ndarray:
    return np.clip(np.round(value), 0, 255).astype(np.uint8)


def kitti360_to_spindle(xyz: np.ndarray, features: Dict[str, np.ndarray], poses: dict, lidar: LidarConfig,
                        source: Optional[tuple]) -> tuple:
    """
    KITTI-360: 123D gives the points of the file in the ego frame, with the reflectance times 255 as intensity. The
    laser index is recovered from the points, as the reader of the configuration does.
    :return: The sweep for Spindle, the rows of 123D it holds (a mask), and what the decoder needs besides (a dict).
    """
    rotation, translation = _pose(poses, TOP)
    local = ((xyz.astype(np.float64) - translation) @ rotation).astype(np.float32)
    coded = np.isfinite(local).all(axis=1) & (features[IDS] == TOP)
    local = local[coded]
    ring = readers.limit_lasers(local, readers._laser_index(lidar['reader'], local), num_laser_indices(lidar))
    points = np.column_stack([local, features[INTENSITY][coded], ring]).astype(np.float32)
    return {'points': points, 'extra': {}}, coded, {'ego_from_lidar': _values(poses[TOP])}


def kitti360_from_spindle(points: np.ndarray, extra: dict, meta: dict) -> tuple:
    """ The inverse of kitti360_to_spindle(): the points in the ego frame and the features of 123D. """
    pose = _matrix(meta['ego_from_lidar'])
    xyz = points[:, :3].astype(np.float64) @ pose[:3, :3].T + pose[:3, 3]
    return xyz, {INTENSITY: _uint8(points[:, 3]), IDS: np.full(len(points), TOP, dtype=np.uint8)}


def av2_to_spindle(xyz: np.ndarray, features: Dict[str, np.ndarray], poses: dict, lidar: LidarConfig,
                   source: Optional[tuple]) -> tuple:
    """
    Argoverse 2: 123D gives the points of the file (both lidars, in the ego frame), the laser of each lidar (0 to 31),
    the lidar and the time of every point in microseconds. Spindle codes the laser number of the file (0 to 63) and the
    time from the first point of the sweep, in nanoseconds.
    :return: The sweep for Spindle, the rows of 123D it holds (a mask), and what the decoder needs besides (a dict).
    """
    ids = features[IDS]
    coded = np.isfinite(xyz).all(axis=1) & ((ids == TOP) | (ids == DOWN))
    laser = features[CHANNEL][coded].astype(np.int64) + 32 * (ids[coded] == DOWN)
    times = features[TIMESTAMPS][coded].astype(np.int64)
    start = int(times.min()) if len(times) else 0
    time = (times - start) * 1000
    points = np.column_stack([xyz[coded].astype(np.float64), features[INTENSITY][coded], laser]).astype(np.float32)
    sweep = {'points': points, 'time': time, 'extra': {'time': time}, 'lidars': [_pose(poses, TOP), _pose(poses, DOWN)]}
    return sweep, coded, {'start_us': start, 'lidar_poses': [_values(poses[TOP]), _values(poses[DOWN])]}


def av2_from_spindle(points: np.ndarray, extra: dict, meta: dict) -> tuple:
    """ The inverse of av2_to_spindle(). The time is within 1 microsecond (the bound of the time channel). """
    laser = points[:, 4].astype(np.int64)
    features = {INTENSITY: _uint8(points[:, 3]), CHANNEL: (laser % 32).astype(np.uint8),
                IDS: np.where(laser < 32, TOP, DOWN).astype(np.uint8),
                TIMESTAMPS: meta['start_us'] + np.round(np.asarray(extra['time']) / 1000).astype(np.int64)}
    return points[:, :3].astype(np.float64), features


def waymo_to_spindle(xyz: np.ndarray, features: Dict[str, np.ndarray], poses: dict, lidar: LidarConfig,
                     source: Optional[tuple]) -> tuple:
    """
    Waymo: 123D gives the first return of the five lidars of a frame, in the frame of the car, with the motion of the
    car during the sweep of the top lidar removed. Spindle codes the top lidar from the original frame, with every field
    of its range images (the reader of the configuration), and the decoder computes the points of 123D from it as the
    Waymo devkit does (waymo_from_spindle()). The other four lidars are stored on their own.
    :param source: The TFRecord file and the index of the frame (123D passes them to the writer).
    :return: The sweep for Spindle, the rows of 123D it holds (a mask), and what the decoder needs besides (a dict).
    """
    if source is None:
        raise ValueError('Spindle codes a Waymo sweep from its TFRecord file: 123D must pass the file and the frame')
    from . import waymo
    path, index = source
    sweep = readers.read_waymo_top(waymo, str(path), int(index), str(path))
    top = waymo.read_top(str(path), int(index))
    coded = features[IDS] == TOP
    if sweep is None or coded.sum() != len(sweep['points']):
        raise ValueError('123D and the reader of Spindle give a different top lidar of {} frame {}'.format(path, index))
    return sweep, coded, {'extrinsic': _values(top['extrinsic']), 'frame_pose': _values(waymo_frame_pose(path, index))}


def waymo_frame_pose(path: str, index: int) -> np.ndarray:
    """ The pose of the car at the frame (Frame.pose), <np.float64: 4, 4>. """
    from .waymo import packed_doubles, proto_fields, tfrecord
    for num, wire, value in proto_fields(memoryview(tfrecord(str(path), int(index)))):
        if num == 3:                                    # Frame.pose (Transform.transform, 16 doubles, row major).
            values = []
            for n2, w2, v2 in proto_fields(value):
                values += packed_doubles(w2, v2)
            return np.array(values).reshape(4, 4)
    raise ValueError('{} frame {} has no pose'.format(path, index))


def _rotation_rpy(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """ The rotation matrices of the Waymo devkit for roll, pitch and yaw (Rz(yaw) Ry(pitch) Rx(roll)), <N, 3, 3>. """
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.stack([np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
                     np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
                     np.stack([-sp, cp * sr, cp * cr], -1)], -2)


def waymo_from_spindle(points: np.ndarray, extra: dict, meta: dict) -> tuple:
    """
    The points and features of 123D from the decoded top lidar, as the Waymo devkit computes them: the point in the
    frame of the lidar, moved to the car at the time of its firing (the extrinsic), to the world (the pose of the car
    at the firing, the channel 'pose') and back to the car at the time of the frame.
    """
    from .readers import ELONGATION_MAX
    extrinsic, frame = _matrix(meta['extrinsic']), _matrix(meta['frame_pose'])
    local = points[:, :3].astype(np.float64)
    car = local @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    pose = np.asarray(extra['pose'], dtype=np.float64)
    world = np.einsum('nij,nj->ni', _rotation_rpy(pose[:, 0], pose[:, 1], pose[:, 2]), car) + pose[:, 3:6]
    xyz = (world - frame[:3, 3]) @ frame[:3, :3]
    # 123D stores 255 times the intensity of the range image as uint8, Spindle 255 tanh(intensity) (its ranks kept).
    level = np.clip(points[:, 3].astype(np.float64), 0, 254.5) / 255
    step = float(np.float32(ELONGATION_MAX)) / 255
    features = {LidarFeature.RANGE.serialize(): np.linalg.norm(local, axis=1).astype(np.float32),
                INTENSITY: (np.arctanh(level).astype(np.float32) * 255).astype(np.uint8),
                LidarFeature.ELONGATION.serialize(): (np.asarray(extra['elongation']) * step).astype(np.float32),
                IDS: np.full(len(points), TOP, dtype=np.uint8)}
    return xyz, features


DATASETS = {'kitti360': (kitti360_to_spindle, kitti360_from_spindle), 'av2-sensor': (av2_to_spindle, av2_from_spindle),
            'wod-perception': (waymo_to_spindle, waymo_from_spindle)}

# How far a feature that the payload gives may be from the one of 123D: the time of Argoverse 2 (microseconds) within
# the bound of the time channel of its configuration (1 microsecond), the range of Waymo within the bound of the points,
# the elongation of Waymo within the rounding of its 8-bit grid. A value further away is stored on its own.
TOLERANCES = {TIMESTAMPS: 1, LidarFeature.ELONGATION.serialize(): 1e-6}
RANGE = LidarFeature.RANGE.serialize()


def _grid_step(bound: float) -> float:
    """ The step of the grid of the points that Spindle does not code: every point within the bound. """
    return 2 * 0.999 * bound / np.sqrt(3)


def _codec_bound(meta: dict, lidar: LidarConfig, bound: float) -> float:
    """
    The bound that Spindle codes with. Where the decoder moves the points with poses that Spindle codes within a bound
    of their own (Waymo: the pose of the car at every firing), the bound of the points is smaller by the largest error
    that this adds at the largest range of the lidar (75 m), so that the points of 123D are within the bound.
    """
    if 'frame_pose' not in meta:
        return bound
    spec = lidar['extra']['pose']
    return bound - spec['bound'] - 75.0 * spec['bound_angle'] - 1e-4


def _prepare(point_cloud_3d: np.ndarray, point_cloud_features: Dict[str, np.ndarray], poses: dict, dataset: str,
             lidar: LidarConfig, source: Optional[tuple] = None) -> tuple:
    """
    The sweep for Spindle and where its points are in the decoded sweep.
    :return: The sweep, the rows of the decoded sweep that the payload holds (in the order of the codec), the order of
             the decoded sweep (the row of 123D of every row), and what the decoder needs besides.
    """
    sweep, coded, meta = DATASETS[dataset][0](point_cloud_3d, point_cloud_features, poses, lidar, source)
    sweep = readers.apply_order_rule(sweep, lidar)
    rows = np.flatnonzero(coded)
    order = np.arange(len(point_cloud_3d))
    if 'order' in sweep:
        # The order rule of the configuration sorts the points of a time (Argoverse 2): the decoded sweep has them in
        # that order, in the rows of these points.
        order[rows] = rows[sweep['order']]
    return sweep, rows, order, meta


def spindle_order(point_cloud_3d: np.ndarray, point_cloud_features: Dict[str, np.ndarray], poses: dict, dataset: str,
                  config: Optional[SpindleCodecConfig] = None, source: Optional[tuple] = None) -> np.ndarray:
    """
    The order of the rows of a decoded sweep: the row of 123D of every decoded row. It is the order of 123D, except
    where the configuration keeps the order only up to equal times (Argoverse 2: the points of a time come sorted by
    lidar and laser).
    :return: <np.int64: N>. The row of 123D of every decoded row.
    """
    if dataset not in DATASETS:
        return np.arange(len(point_cloud_3d))
    name = (config.spindle_config if config else '') or DATASET_CONFIGS[dataset]
    return _prepare(point_cloud_3d, point_cloud_features, poses, dataset, lidar_config(name), source)[2]


def _decode_sweep(payload: bytes, meta: dict, rows: np.ndarray) -> tuple:
    """
    Decode the Spindle payload of a blob of version 2 into the arrays of 123D, without what is stored on its own.
    :return: <np.float32: N, 3> the points, and the features that the payload gives.
    """
    lidar = lidar_config(meta['config'])
    lidars = [(p[:3, :3], p[:3, 3]) for p in map(_matrix, meta.get('lidar_poses', []))] or None
    codec = SpindleCodec(lidar, meta['codec_bound'], lidars)
    points = codec.decode(payload)
    xyz_part, feature_part = DATASETS[meta['dataset']][1](points, codec.last_extra, meta)
    n = meta['rows']
    xyz = np.zeros((n, 3), dtype=np.float32)
    xyz[rows] = xyz_part
    features = {}
    for key, value in feature_part.items():
        features[key] = np.zeros(n, dtype=value.dtype)
        features[key][rows] = value
    return xyz, features


def encode_sweep(point_cloud_3d: np.ndarray, point_cloud_features: Dict[str, np.ndarray], poses: dict, dataset: str,
                 config: SpindleCodecConfig, source: Optional[tuple] = None) -> bytes:
    """
    Code a sweep as 123D hands it over.
    :param point_cloud_3d: <N, 3>. The points in the ego frame, in the order of the file.
    :param point_cloud_features: The features of 123D.
    :param poses: The pose of every lidar in the ego frame, {lidar id: <np.float64: 4, 4>} (lidar_to_imu_se3).
    :param dataset: The name of the dataset in 123D.
    :param config: The Spindle settings.
    :param source: The original file and the index of the sweep in it, if the reader of Spindle reads the sweep from
                   the original file (Waymo).
    :return: The blob.
    """
    if dataset == 'nuscenes':
        if len(poses) != 1:
            raise ValueError('nuScenes has one lidar')
        return encode_point_cloud_as_spindle_binary(point_cloud_3d, point_cloud_features, next(iter(poses.values())),
                                                    config)
    if dataset not in DATASETS:
        raise ValueError('Spindle has no tested configuration for the lidars of {} (the tested datasets of 123D: {})'
                         .format(dataset, ', '.join(sorted(DATASET_CONFIGS))))
    name = config.spindle_config or DATASET_CONFIGS[dataset]
    lidar = lidar_config(name)
    bound = float(config.spindle_tol)
    n = len(point_cloud_3d)
    sweep, rows, order, meta = _prepare(point_cloud_3d, point_cloud_features, poses, dataset, lidar, source)
    meta.update(dataset=dataset, config=name, bound=bound, codec_bound=_codec_bound(meta, lidar, bound), rows=n,
                features=[[k, np.asarray(v).dtype.str] for k, v in point_cloud_features.items()])
    lidars = [(p[:3, :3], p[:3, 3]) for p in map(_matrix, meta.get('lidar_poses', []))] or None
    payload = SpindleCodec(lidar, meta['codec_bound'], lidars).encode(sweep['points'], sweep.get('column'),
                                                                       sweep.get('extra'))

    # What the decoder will give, and what is stored besides: the rows that Spindle does not hold, the points that are
    # outside the bound in the ego frame (rare), and the feature values that the payload does not give within their
    # tolerance. The intensity is the one of Spindle: its ranks are kept.
    xyz, features = _decode_sweep(payload, meta, rows)
    target = np.asarray(point_cloud_3d, dtype=np.float32)[order]
    other = np.setdiff1d(np.arange(n), rows)
    error = np.linalg.norm(xyz[rows].astype(np.float64) - target[rows], axis=1)
    patch = np.sort(rows[~(error <= bound)])
    # The points of the other rows on a grid within the bound (step 2 bound / sqrt(3)), as the difference to the row
    # before. A point that is not finite or that misses the bound in float32 is stored as it is, like the patches.
    step = _grid_step(bound)
    grid = other[np.isfinite(target[other]).all(axis=1)]
    cells = np.round(target[grid].astype(np.float64) / step).astype(np.int64)
    grid = grid[np.linalg.norm((cells * step).astype(np.float32) - target[grid].astype(np.float64), axis=1) <= bound]
    cells = np.round(target[grid].astype(np.float64) / step).astype(np.int64)
    exact = np.sort(np.r_[np.setdiff1d(other, grid), patch]).astype(np.int64)
    side = {'other_rows': other.astype(np.int32), 'grid_rows': grid.astype(np.int32),
            'grid_cells': np.diff(cells, axis=0, prepend=0).astype(np.int32), 'exact_rows': exact.astype(np.int32),
            'exact_xyz': target[exact]}
    for key, value in point_cloud_features.items():
        value = np.asarray(value)[order]
        if key not in features:
            side['all:' + key] = value
            continue
        tolerance = bound if key == RANGE else TOLERANCES.get(key, 0)
        quantized = None
        if tolerance > 0 and not np.issubdtype(value.dtype, np.integer):
            # A measurement of the other rows on a grid within its tolerance, if every value meets it.
            quantized = np.round(value[other].astype(np.float64) / (2 * 0.999 * tolerance))
            if not np.all(np.abs((quantized * 2 * 0.999 * tolerance).astype(value.dtype) - value[other]) <= tolerance):
                quantized = None
        if quantized is None:
            side['other:' + key] = value[other]
        else:
            side['other_grid:' + key] = quantized.astype(np.int32)
        if key == INTENSITY:
            continue
        far = rows[~(np.abs(value[rows].astype(np.float64) - features[key][rows].astype(np.float64)) <= tolerance)]
        if len(far):
            side['fix_rows:' + key], side['fix:' + key] = far.astype(np.int32), value[far]
    meta_blob = json.dumps(meta, separators=(',', ':')).encode()
    return MAGIC + struct.pack('<B', VERSION_SWEEP) + pack_sections([meta_blob, payload, pack_features(side)])


def load_sweep(blob: bytes) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    The inverse of encode_sweep() for a blob of version 2.
    :param blob: The blob.
    :return: <np.float32: N, 3> the points in the ego frame, and the features of 123D.
    """
    meta_blob, payload, side_blob = unpack_sections(blob[5:], 3)
    meta = json.loads(meta_blob.decode())
    side = unpack_features(side_blob)
    other = side['other_rows'].astype(np.int64)
    rows = np.setdiff1d(np.arange(meta['rows']), other)
    xyz, features = _decode_sweep(payload, meta, rows)
    step = _grid_step(meta['bound'])
    cells = np.cumsum(side['grid_cells'].reshape(-1, 3).astype(np.int64), axis=0)
    xyz[side['grid_rows'].astype(np.int64)] = (cells * step).astype(np.float32)
    xyz[side['exact_rows'].astype(np.int64)] = side['exact_xyz'].reshape(-1, 3)
    out = {}
    for key, dtype in meta['features']:
        if 'all:' + key in side:
            out[key] = side['all:' + key]
            continue
        value = features[key].astype(np.dtype(dtype))
        if 'other_grid:' + key in side:
            tolerance = meta['bound'] if key == RANGE else TOLERANCES[key]
            value[other] = (side['other_grid:' + key].astype(np.float64) * 2 * 0.999 * tolerance).astype(value.dtype)
        else:
            value[other] = side['other:' + key]
        if 'fix:' + key in side:
            value[side['fix_rows:' + key].astype(np.int64)] = side['fix:' + key]
        out[key] = value
    return xyz, out


class SpindleArrowLidarWriter(ArrowLidarWriter):
    """ The lidar writer of 123D, with Spindle as one more codec. """

    def _prepare_lidar_data(self, modality: Union[ParsedLidar, Lidar]) -> Optional[bytes]:
        config = self._lidar_codec_config
        if self._lidar_codec != 'spindle' and not isinstance(config, SpindleCodecConfig):
            return super()._prepare_lidar_data(modality)
        if not isinstance(config, SpindleCodecConfig):
            config = SpindleCodecConfig()

        # Load the sweep as the parent class does (the same loader of 123D).
        source = None
        if isinstance(modality, Lidar):
            point_cloud_3d, point_cloud_features = modality.point_cloud_3d, modality.point_cloud_features
        else:
            from pathlib import Path
            from py123d.common.runtime import get_dataset_paths
            root = modality._dataset_root or get_dataset_paths().get_sensor_root(self._log_metadata.dataset)
            source = (Path(root) / modality._relative_path, modality._iteration)
            merged = isinstance(self._modality_metadata, LidarMergedMetadata)
            point_cloud_3d, point_cloud_features = load_point_cloud_data_from_path(
                modality._relative_path, self._log_metadata.dataset, modality._iteration, modality._dataset_root,
                lidar_metadatas=dict(self._modality_metadata) if merged else None, load_kwargs=modality._load_kwargs)
        if point_cloud_3d is None:
            return None

        # The poses of the lidars, from the metadata of 123D.
        metadatas = dict(self._modality_metadata) if isinstance(self._modality_metadata, LidarMergedMetadata) \
            else {self._modality_metadata.lidar_id: self._modality_metadata}
        poses = {int(k): m.lidar_to_imu_se3.transformation_matrix for k, m in metadatas.items()}
        return encode_sweep(point_cloud_3d, point_cloud_features, poses, self._log_metadata.dataset, config, source)


_original_decode = arrow_lidar._decode_lidar_binary


def _decode_lidar_binary(blob: bytes):
    """ The decoder of the reader of 123D, with Spindle first. """
    if is_spindle_binary(blob):
        return load_sweep(blob) if blob[4] == VERSION_SWEEP else load_point_cloud_from_spindle_binary(blob)
    return _original_decode(blob)


def install() -> None:
    """ Plug Spindle into 123D: the writer of ArrowLogWriter and the decoder of ArrowLidarReader. """
    from py123d.api.scene.arrow import arrow_log_writer
    arrow_lidar._decode_lidar_binary = _decode_lidar_binary
    arrow_log_writer.ArrowLidarWriter = SpindleArrowLidarWriter


def log_writer_config(bound: float = 0.02, near: str = 'keep', **kwargs):
    """
    A LogWriterConfig of 123D that stores lidar sweeps with Spindle. Its check accepts only the codecs of 123D, so the
    name is set after the check.
    :param bound: The largest error of every point, in meters.
    :param near: 'keep' or 'drop' the points close to the sensor.
    :param kwargs: The other settings of LogWriterConfig.
    :return: The LogWriterConfig.
    """
    from py123d.api.scene.arrow.utils.log_writer_config import LogWriterConfig
    config = LogWriterConfig(lidar_store_option='binary', lidar_codec='laz',
                             lidar_codec_config=SpindleCodecConfig(spindle_tol=bound, spindle_near=near), **kwargs)
    config.lidar_codec = 'spindle'
    return config
