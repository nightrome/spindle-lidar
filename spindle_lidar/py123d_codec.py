# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Spindle as a lidar codec of 123D (py123d 0.7.0 and 0.8.0), without changing 123D.

    from spindle_lidar import py123d_codec
    py123d_codec.install()                                  # Once, before 123D writes or reads a log.
    config = py123d_codec.log_writer_config(bound=0.02)     # Pass it where 123D takes its LogWriterConfig.

A version of 123D that has Spindle in its codec registry (lidar_codec 'spindle') calls encode_point_cloud() and
decode_point_cloud() of this module and needs no install().

Without that, 123D has no place for Spindle. Its writer (ArrowLidarWriter._prepare_lidar_data) picks the codec by name, and
its reader (_decode_lidar_binary in arrow_lidar.py) finds the codec from the first bytes of the blob. install() plugs
Spindle into both places: the writer class of ArrowLogWriter becomes SpindleArrowLidarWriter, which codes a sweep with
Spindle if the codec is 'spindle', and the decoder of the reader decodes a blob that starts with MAGIC with Spindle and
every other blob as before.

The adapter codes the tested lidars of five datasets of 123D with their configuration (DATASET_CONFIGS): nuScenes,
KITTI-360, Argoverse 2, the top lidar of KITScenes (OT128 or VLS-128 AP) and the top lidar of Waymo. The decoder
gives every row of 123D, with every feature:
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

Every other dataset of 123D (and Waymo through the codec registry, which does not pass the TFRecord file) takes the
general path (encode_lidars(), load_lidars(), blobs of version 3). The points of every lidar id are moved into the frame
of that lidar and coded on their own, with the features of 123D as fields (general_fields()): intensity, laser
(CHANNEL), time (microseconds from the first point) and every other feature. The configuration is the one fitted on the
sweeps of 123D (configs_123d()), else one that `spindle fit` fits on the first sweep of the lidar in this process and that
the blob carries (2 to 4 KB). A lidar that Spindle cannot code is stored on the grid of the bound. The decoded sweep is in
the order of 123D, and every feature but the intensity (its ranks) is exact.

The datasets with a path of their own (nuScenes aside) use blobs of version 2 (encode_sweep(), load_sweep()): magic, version, then three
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

Every blob that names a shipped configuration also stores a short hash of it (config_hash()): a fifth section in blobs
of version 1, 'config_hash' in the header of blobs of version 2 and in every lidar of blobs of version 3. The decoder
raises an error if the installed configuration has another hash, instead of decoding wrong points. Blobs without a hash
(written before 1.1.1) decode as before.
"""

import hashlib
import json
import lzma
import os
import struct
import threading
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from numba import njit

from py123d.api.scene.arrow.modalities import arrow_lidar
from py123d.api.scene.arrow.modalities.arrow_lidar import ArrowLidarWriter
from py123d.common.io.lidar.path_lidar_io import load_point_cloud_data_from_path
from py123d.common.io.lidar.point_cloud_codec_config import PointCloudCodecConfig
from py123d.datatypes.sensors.lidar import Lidar, LidarFeature, LidarID, LidarMergedMetadata
from py123d.parser.base_dataset_parser import ParsedLidar

from . import readers
from .api import num_laser_indices
from .codec import PLAIN, LidarConfig, SpindleCodec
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
COLUMN = 'column'   # LidarFeature.COLUMN of newer versions of 123D: the column (firing) of a point.
TOP, DOWN = int(LidarID.LIDAR_TOP), int(LidarID.LIDAR_DOWN)

# The datasets of 123D with a tested configuration of Spindle.
DATASET_CONFIGS = {'nuscenes': 'nuscenes_hdl32e', 'kitti360': 'kitti360_hdl64e', 'av2-sensor': 'av2_vlp32c',
                   'wod-perception': 'waymo_top', 'kitscenes': 'kitscenes_ot128 or kitscenes_vls128'}


MAX_RANGE = 10000.0  # Rows farther from the origin of the ego frame (in meters) are stored next to the payload.
MIN_RANK = 0.98     # The smallest rank correlation of the decoded intensity with the one of 123D, per lidar and sweep.


def _config_file(name: str) -> str:
    """
    The file of a configuration: the shipped one if there is one (never a file of that name in the current folder, nor
    one that SPINDLE_CONFIG_<NAME> points to), else the name as LidarConfig.load() finds it.
    """
    from .codec import CONFIG_DIR
    path = os.path.join(CONFIG_DIR, name + '.json')
    return path if os.path.isfile(path) else name


@lru_cache(maxsize=None)
def lidar_config(name: str) -> LidarConfig:
    """ The Spindle configuration of a lidar, read once (the shipped one, see _config_file()). """
    return LidarConfig.load(_config_file(name))


@lru_cache(maxsize=None)
def config_hash(name: str) -> str:
    """
    A short hash of a configuration: the first 16 hex digits of the SHA-256 of its canonical JSON (sorted keys, no
    spaces), read from its file.
    :param name: The name of the configuration.
    :return: The hash.
    """
    data = LidarConfig.load(_config_file(name)).data
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:16]


def _check_config(name: str, stored: Optional[str]) -> None:
    """
    Raise an error if a blob was written with another version of a configuration than the installed one.
    :param name: The name of the configuration.
    :param stored: The hash that the blob stores, or None (a blob written before 1.1.1: not checked).
    """
    if stored is not None and stored != config_hash(name):
        raise ValueError('This blob was coded with another version of the Spindle configuration {} (hash {}, the '
                         'installed one has {}): decode it with the version of spindle-lidar that wrote it'.format(
                             name, stored, config_hash(name)))


def _codable(xyz: np.ndarray) -> np.ndarray:
    """ The rows that Spindle may code: finite and at most MAX_RANGE from the origin. Others go to the side data. """
    xyz = np.asarray(xyz, dtype=np.float64)
    finite = np.isfinite(xyz).all(axis=1)
    with np.errstate(invalid='ignore', over='ignore'):
        return finite & (np.einsum('ij,ij->i', np.where(finite[:, None], xyz, 0.0),
                                   np.where(finite[:, None], xyz, 0.0)) <= MAX_RANGE ** 2)


def _ranks_kept(original: np.ndarray, decoded: np.ndarray) -> bool:
    """
    Whether a decoded intensity keeps the ranks of the original: equal, or a rank correlation of at least MIN_RANK.
    :param original: <N>. The intensity of 123D.
    :param decoded: <N>. The decoded intensity.
    :return: True if it does.
    """
    original, decoded = np.asarray(original, dtype=np.float64), np.asarray(decoded, dtype=np.float64)
    if np.array_equal(original, decoded):
        return True
    if len(original) < 2:
        return False
    from scipy.stats import spearmanr
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')     # A constant intensity has no rank correlation (NaN): stored exactly.
        rank = spearmanr(original, decoded)[0]
    return bool(rank >= MIN_RANK)


def _intensity_fixes(original: np.ndarray, decoded: np.ndarray, coded: np.ndarray) -> np.ndarray:
    """
    The rows whose intensity is stored exactly, so that the decoded intensity of a lidar keeps its ranks (MIN_RANK):
    none if it does, else the coded rows whose rank moved most, as few as needed (1/256 of the rows, twice as many, and
    so on, at most all of them).
    :param original: <N>. The intensity of 123D of one lidar.
    :param decoded: <N>. Its decoded intensity (the rows that are not coded have the original one).
    :param coded: <bool: N>. The rows that the payloads hold (only these may be fixed).
    :return: The indices of the rows to fix, sorted.
    """
    original, decoded = np.asarray(original, dtype=np.float64), np.asarray(decoded, dtype=np.float64)
    if _ranks_kept(original, decoded):
        return np.zeros(0, dtype=np.int64)
    from scipy.stats import rankdata
    moved = np.abs(rankdata(original) - rankdata(decoded))
    moved[~coded] = -1.0
    by_move = np.argsort(-moved, kind='stable')[:int(np.count_nonzero(coded))]
    k = max(1, len(original) // 256)
    while k < len(by_move):
        trial = decoded.copy()
        trial[by_move[:k]] = original[by_move[:k]]
        if _ranks_kept(original, trial):
            return np.sort(by_move[:k])
        k *= 2
    return np.sort(by_move)


def _exact_intensity(original: np.ndarray, decoded: np.ndarray, coded: np.ndarray,
                     ids: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    The rows of a decoded sweep whose intensity is stored exactly (see _intensity_fixes()), per lidar.
    :param original: <N>. The intensity of 123D, in the decoded order.
    :param decoded: <N>. The decoded intensity (the rows that are not coded have the original one).
    :param coded: The rows that the payloads hold.
    :param ids: <N>. The lidar id of every row, or None (one lidar).
    :return: The rows, or None if there are none.
    """
    n = len(original)
    mask = np.zeros(n, dtype=bool)
    mask[coded] = True
    groups = [np.arange(n)] if ids is None else [np.flatnonzero(ids == i) for i in np.unique(ids)]
    fixed = [group[_intensity_fixes(original[group], decoded[group], mask[group])] for group in groups
             if mask[group].any()]
    fixed = np.sort(np.concatenate(fixed)) if fixed else np.zeros(0, dtype=np.int64)
    return fixed if len(fixed) else None


@dataclass(frozen=True)
class SpindleCodecConfig(PointCloudCodecConfig):
    """ The settings of Spindle, passed where 123D passes its codec settings (lidar_codec_config). """
    spindle_tol: float = 0.02                  # The bound: the largest error of every point, in meters.
    spindle_config: str = ''                   # The Spindle configuration ('': the one of the dataset).
    spindle_near: str = 'keep'                 # 'keep' or 'drop' the points close to the sensor.
    spindle_grid_lidars: tuple = ()            # Lidar ids stored on the grid of the bound without a fit (see below).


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


@njit(cache=True)
def lehmer_encode(perm: np.ndarray) -> np.ndarray:
    """
    The Lehmer code of a permutation: for every position, the number of values not used before it that are smaller
    than its value. A permutation that only moves points within small groups (the points of one time, which the order
    rule sorts) has small digits, which lzma codes in about log2(k!) / k bits per point for groups of k.
    :param perm: <np.int64: N> a permutation of 0 to N - 1.
    :return: <np.int64: N> the digits.
    """
    n = len(perm)
    tree = np.zeros(n + 1, dtype=np.int64)          # A Fenwick tree of the used values.
    out = np.empty(n, dtype=np.int64)
    for j in range(n):
        v = perm[j]
        used, i = 0, v
        while i > 0:
            used += tree[i]
            i -= i & -i
        out[j] = v - used
        i = v + 1
        while i <= n:
            tree[i] += 1
            i += i & -i
    return out


@njit(cache=True)
def lehmer_decode(digits: np.ndarray) -> np.ndarray:
    """ The inverse of lehmer_encode(): the permutation of its digits. """
    n = len(digits)
    tree = np.zeros(n + 1, dtype=np.int64)          # A Fenwick tree of the values not used yet.
    for i in range(1, n + 1):
        tree[i] += 1
        k = i + (i & -i)
        if k <= n:
            tree[k] += tree[i]
    step = 1
    while step * 2 <= n:
        step *= 2
    out = np.empty(n, dtype=np.int64)
    for j in range(n):
        rest, pos, s = digits[j], 0, step
        while s > 0:                                # The (rest + 1)-th unused value.
            if pos + s <= n and tree[pos + s] <= rest:
                pos += s
                rest -= tree[pos]
            s //= 2
        out[j] = pos
        i = pos + 1
        while i <= n:
            tree[i] -= 1
            i += i & -i
    return out


def small_ints(values: np.ndarray) -> np.ndarray:
    """ Non-negative integers in the smallest unsigned type that holds them. """
    top = int(values.max()) if len(values) else 0
    return values.astype(np.uint8 if top < 256 else np.uint16 if top < 65536 else np.uint32)


def pack_features(features: Dict[str, np.ndarray]) -> bytes:
    """
    The other features of 123D (for example SEMANTIC and INSTANCE), lossless. The type of an array of more than one
    dimension is followed by '#' and the trailing shape (e.g. '<i2#2'); a one-dimensional array has its type only.
    """
    parts = []
    for key, value in features.items():
        value = np.ascontiguousarray(value)
        dtype = value.dtype.str + ('#' + ','.join(str(s) for s in value.shape[1:]) if value.ndim > 1 else '')
        parts += [key.encode(), dtype.encode(), value.tobytes()]
    return lzma.compress(pack_sections([struct.pack('<I', len(features))] + parts), preset=9)


def unpack_features(blob: bytes) -> Dict[str, np.ndarray]:
    """ The inverse of pack_features(). """
    raw = lzma.decompress(blob)
    (count,) = struct.unpack_from('<I', raw, 4)
    parts = unpack_sections(raw, 1 + 3 * count)[1:]
    out = {}
    for i in range(count):
        dtype, _, tail = parts[3 * i + 1].decode().partition('#')
        value = np.frombuffer(parts[3 * i + 2], dtype=np.dtype(dtype)).copy()
        if tail:
            value = value.reshape((-1,) + tuple(int(s) for s in tail.split(',')))
        out[parts[3 * i].decode()] = value
    return out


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
    # The intensity keeps its ranks (MIN_RANK), else it is stored exactly with the other features (the decoder takes it
    # from there).
    decoded_intensity = np.clip(np.round(decoded[:, 3]), 0, 255)
    if keep:
        decoded_intensity[near] = points[near, 3].astype(np.uint8)
    original = np.asarray(point_cloud_features[INTENSITY])
    rows = slice(None) if keep else ~near
    if not _ranks_kept(original[rows], decoded_intensity[rows]):
        features[INTENSITY] = original
    if not keep:
        features = {k: v[~near] for k, v in features.items()}
    feature_blob = pack_features(features) if features else b''

    name = config_name.encode()
    header = MAGIC + struct.pack('<BBfBB', VERSION, flags, tol, lidar_id, len(name)) + name
    header += ego_from_lidar[:3, :4].astype(np.float64).tobytes()
    # The fifth section: the hash of the configuration (decoders before 1.1.1 read four sections and ignore it).
    return header + pack_sections([grid_payload, near_blob, mask_blob, feature_blob, config_hash(config_name).encode()])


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
    body = blob[pos + 96:]
    grid_payload, near_blob, mask_blob, feature_blob = unpack_sections(body, 4)
    used = 16 + len(grid_payload) + len(near_blob) + len(mask_blob) + len(feature_blob)
    if len(body) > used:
        _check_config(name, bytes(unpack_sections(body[used:], 1)[0]).decode())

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
    coded = np.isfinite(local).all(axis=1) & _codable(xyz) & (features[IDS] == TOP if IDS in features else True)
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
    coded = _codable(xyz) & ((ids == TOP) | (ids == DOWN))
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


TICKS_PER_US = 2.0 ** 22 / 1e6   # The time ticks of the KITScenes configurations (2^-22 s) per microsecond.


def kitscenes_config(features: Dict[str, np.ndarray]) -> str:
    """
    The configuration of the top lidar of a KITScenes sweep of 123D: the OT128 is stored firing by firing (the laser
    changes from one point to the next), the VLS-128 AP laser by laser (see readers.KITSCENES_CONFIGS).
    """
    ring = features[CHANNEL][features[IDS] == TOP] if IDS in features else features[CHANNEL]
    return readers.KITSCENES_CONFIGS[bool(len(ring) > 1 and np.mean(ring[1:] != ring[:-1]) > 0.5)]


def kitscenes_to_spindle(xyz: np.ndarray, features: Dict[str, np.ndarray], poses: dict, lidar: LidarConfig,
                         source: Optional[tuple]) -> tuple:
    """
    KITScenes: 123D gives the valid points of the file in the ego frame (the lidars of a log may be merged), the
    reflectivity clipped to 0 to 1 times 255 as intensity, the ring and the time in microseconds. It leaves out the
    column of a point (the firing of the OT128), the sensor id and the sensor-specific data. The firing of an OT128 point
    is found from the order of the file: every firing holds the lasers 0 to 127 in this order, so a firing starts where
    the ring does not grow. The VLS-128 AP finds its firings from the azimuth, and its column is not needed. The time is
    coded on the tick of the configuration (2^-22 s) from the first point of the sweep.
    :return: The sweep for Spindle, the rows of 123D it holds (a mask), and what the decoder needs besides (a dict).
    """
    rotation, translation = _pose(poses, TOP)
    coded = _codable(xyz) & (features[IDS] == TOP if IDS in features else True)
    local = ((xyz[coded].astype(np.float64) - translation) @ rotation).astype(np.float32)
    ring = features[CHANNEL][coded].astype(np.int64)
    if lidar['reader'].get('by_firing'):
        column = np.cumsum(np.r_[True, ring[1:] <= ring[:-1]]) - 1 if len(ring) else ring
    else:
        column = np.zeros(len(ring), dtype=np.int64)
    # Newer versions of 123D keep the column of the organized cloud (COLUMN). The VLS-128 AP codes it in its channel
    # 'column' (as on its own files). The OT128 codes the firing there: its COLUMN is given back from it if equal.
    given = np.asarray(features[COLUMN])[coded].astype(np.int64) if COLUMN in features else None
    if given is not None and not lidar['reader'].get('by_firing'):
        column = given
    column_feature = given is not None and np.array_equal(given, column)
    times = features[TIMESTAMPS][coded].astype(np.int64)
    start = int(times.min()) if len(times) else 0
    time = np.round((times - start) * TICKS_PER_US).astype(np.int64)
    scale = float(lidar['reader']['intensity_scale'])
    intensity = np.round(features[INTENSITY][coded].astype(np.float64) * scale / 255.0)
    zero = np.zeros(len(ring), dtype=np.int64)
    points = np.column_stack([local, intensity, ring]).astype(np.float32)
    sweep = {'points': points, 'column': column, 'time': time,
             'extra': {'time': time, 'column': column, 'sensor_id': zero, 'sensor_specific_data': zero}}
    meta = {'ego_from_lidar': _values(poses[TOP]), 'start_us': start, 'intensity_scale': scale}
    if column_feature:
        meta['column'] = True
    return sweep, coded, meta


def kitscenes_from_spindle(points: np.ndarray, extra: dict, meta: dict) -> tuple:
    """ The inverse of kitscenes_to_spindle(). The time is within 1 microsecond (the bound of the time channel). """
    pose = _matrix(meta['ego_from_lidar'])
    xyz = points[:, :3].astype(np.float64) @ pose[:3, :3].T + pose[:3, 3]
    time = meta['start_us'] + np.round(np.asarray(extra['time'], dtype=np.float64) / TICKS_PER_US).astype(np.int64)
    features = {INTENSITY: _uint8(points[:, 3] * 255.0 / meta['intensity_scale']),
                CHANNEL: points[:, 4].astype(np.uint8), TIMESTAMPS: time,
                IDS: np.full(len(points), TOP, dtype=np.uint8)}
    if meta.get('column'):
        features[COLUMN] = np.asarray(extra['column']).astype(np.uint16)
    return xyz, features


DATASETS = {'kitti360': (kitti360_to_spindle, kitti360_from_spindle), 'av2-sensor': (av2_to_spindle, av2_from_spindle),
            'wod-perception': (waymo_to_spindle, waymo_from_spindle),
            'kitscenes': (kitscenes_to_spindle, kitscenes_from_spindle)}
# The datasets whose configuration depends on the sweep: a function of the features of 123D.
CONFIG_OF_SWEEP = {'kitscenes': kitscenes_config}
NEEDS_SOURCE = {'wod-perception'}   # The reader of Spindle reads the sweep from the original file.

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


def config_name(dataset: str, point_cloud_features: Dict[str, np.ndarray],
                config: Optional[SpindleCodecConfig] = None) -> str:
    """ The Spindle configuration of a sweep of 123D: the one of the settings, else the tested one of the dataset. """
    if config is not None and config.spindle_config:
        return config.spindle_config
    if dataset in CONFIG_OF_SWEEP:
        return CONFIG_OF_SWEEP[dataset](point_cloud_features)
    return DATASET_CONFIGS[dataset]


def spindle_order(point_cloud_3d: np.ndarray, point_cloud_features: Dict[str, np.ndarray], poses: dict, dataset: str,
                  config: Optional[SpindleCodecConfig] = None, source: Optional[tuple] = None) -> np.ndarray:
    """
    The order of the rows of a decoded sweep: the row of 123D of every decoded row. It is the order of 123D, except
    where the configuration keeps the order only up to equal times (Argoverse 2: the points of a time come sorted by
    lidar and laser) and for the datasets of ORDER_FREE (PhysicalAI-AV: sorted by lidar, time and laser).
    :return: <np.int64: N>. The row of 123D of every decoded row.
    """
    if dataset in ORDER_FREE:
        return order_free_rows(point_cloud_features, len(point_cloud_3d))
    if _sweep_path(point_cloud_3d, point_cloud_features, poses, dataset, config, source) != 'dataset':
        return np.arange(len(point_cloud_3d))     # The general path (encode_lidars()) keeps the order of 123D.
    name = config_name(dataset, point_cloud_features, config)
    return _prepare(point_cloud_3d, point_cloud_features, poses, dataset, lidar_config(name), source)[2]


# The features of 123D that the path of a dataset needs.
NEEDED_FEATURES = {'kitti360': (INTENSITY,), 'av2-sensor': (IDS, INTENSITY, CHANNEL, TIMESTAMPS),
                   'wod-perception': (IDS,), 'kitscenes': (INTENSITY, CHANNEL, TIMESTAMPS)}


def _sweep_path(point_cloud_3d: np.ndarray, point_cloud_features: Dict[str, np.ndarray], poses: dict, dataset: str,
                config=None, source: Optional[tuple] = None) -> str:
    """
    How a sweep of 123D is coded: 'nuscenes' (blobs of version 1), 'dataset' (the path of its dataset, blobs of version
    2) or 'general' (encode_lidars(), blobs of version 3). A sweep that the path of its dataset cannot take goes the
    general path: a nuScenes sweep that is not whole firings of 32 points (or has rows that Spindle may not code), an
    Argoverse 2 sweep without both lidars or without their points, a sweep without the features the path needs.
    """
    xyz = np.asarray(point_cloud_3d)
    if dataset == 'nuscenes':
        whole = len(poses) == 1 and len(xyz) % NUM_RINGS == 0 and INTENSITY in point_cloud_features and \
            CHANNEL in point_cloud_features and bool(np.all(_codable(xyz.reshape(-1, 3))))
        return 'nuscenes' if whole else 'general'
    spindle_config = getattr(config, 'spindle_config', '') if config is not None else ''
    if dataset not in DATASETS or int(TOP) not in poses or \
            (dataset in NEEDS_SOURCE and source is None and not spindle_config) or \
            not all(k in point_cloud_features for k in NEEDED_FEATURES.get(dataset, ())):
        # Every other dataset, the other lidars of a dataset (KITScenes: the six around the car, each a modality of
        # 123D), and Waymo through the codec registry (which does not pass the TFRecord file).
        return 'general'
    if dataset == 'av2-sensor':
        ids = np.asarray(point_cloud_features[IDS])
        if int(DOWN) not in poses or not np.any(_codable(xyz.reshape(-1, 3)) & ((ids == TOP) | (ids == DOWN))):
            return 'general'
    return 'dataset'


def _decode_sweep(payload: bytes, meta: dict, rows: np.ndarray) -> tuple:
    """
    Decode the Spindle payload of a blob of version 2 into the arrays of 123D, without what is stored on its own.
    :return: <np.float32: N, 3> the points, and the features that the payload gives.
    """
    _check_config(meta['config'], meta.get('config_hash'))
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
    path = _sweep_path(point_cloud_3d, point_cloud_features, poses, dataset, config, source)
    if path == 'nuscenes':
        return encode_point_cloud_as_spindle_binary(point_cloud_3d, point_cloud_features, next(iter(poses.values())),
                                                    config)
    if path == 'general':
        return encode_lidars(point_cloud_3d, point_cloud_features, poses, dataset, float(config.spindle_tol),
                             tuple(getattr(config, 'spindle_grid_lidars', ())))
    name = config_name(dataset, point_cloud_features, config)
    lidar = lidar_config(name)
    bound = float(config.spindle_tol)
    n = len(point_cloud_3d)
    sweep, rows, order, meta = _prepare(point_cloud_3d, point_cloud_features, poses, dataset, lidar, source)
    meta.update(dataset=dataset, config=name, bound=bound, codec_bound=_codec_bound(meta, lidar, bound), rows=n,
                features=[[k, np.asarray(v).dtype.str] for k, v in point_cloud_features.items()],
                config_hash=config_hash(name))
    lidars = [(p[:3, :3], p[:3, 3]) for p in map(_matrix, meta.get('lidar_poses', []))] or None
    payload = SpindleCodec(lidar, meta['codec_bound'], lidars).encode(sweep['points'], sweep.get('column'),
                                                                       sweep.get('extra'))
    xyz, features = _decode_sweep(payload, meta, rows)
    # The intensity of every lidar keeps its ranks (MIN_RANK), else the rows that need it store it exactly.
    exact_intensity = None
    if INTENSITY in features and INTENSITY in point_cloud_features:
        original = np.asarray(point_cloud_features[INTENSITY])[order]
        decoded = original.astype(np.float64)
        decoded[rows] = features[INTENSITY][rows]
        ids = np.asarray(point_cloud_features[IDS])[order] if IDS in point_cloud_features else None
        exact_intensity = _exact_intensity(original, decoded, rows, ids)
    side = _side_data(point_cloud_3d, point_cloud_features, order, rows, xyz, features, bound, exact_intensity)
    meta_blob = json.dumps(meta, separators=(',', ':')).encode()
    return MAGIC + struct.pack('<B', VERSION_SWEEP) + pack_sections([meta_blob, payload, pack_features(side)])


def _side_data(point_cloud_3d: np.ndarray, point_cloud_features: Dict[str, np.ndarray], order: np.ndarray,
               rows: np.ndarray, xyz: np.ndarray, features: Dict[str, np.ndarray], bound: float,
               exact_intensity: Optional[np.ndarray] = None) -> dict:
    """
    What is stored besides the payloads: the rows that Spindle does not hold, the points that are outside the bound in
    the ego frame (rare), and the feature values that the payloads do not give within their tolerance. The intensity is
    the one of Spindle (its ranks are kept), except in the rows of exact_intensity.
    :param point_cloud_3d: <N, 3>. The points of 123D.
    :param point_cloud_features: The features of 123D.
    :param order: <N>. The row of 123D of every decoded row.
    :param rows: The decoded rows that the payloads hold.
    :param xyz: <np.float32: N, 3>. The points that the payloads give (in their rows).
    :param features: The features that the payloads give (in their rows).
    :param bound: The largest error of every point in meters.
    :param exact_intensity: The decoded rows whose intensity is stored exactly (where Spindle does not keep its ranks).
    :return: The side data, see _apply_side().
    """
    n = len(point_cloud_3d)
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
    # The cells and the exact points flat (the decoder reshapes them), as before the shapes were stored.
    side = {'other_rows': other.astype(np.int32), 'grid_rows': grid.astype(np.int32),
            'grid_cells': np.diff(cells, axis=0, prepend=0).astype(np.int32).ravel(),
            'exact_rows': exact.astype(np.int32), 'exact_xyz': target[exact].ravel()}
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
            if exact_intensity is not None and len(exact_intensity):
                fixed = np.sort(np.asarray(exact_intensity, dtype=np.int64))
                side['fix_rows:' + key], side['fix:' + key] = fixed.astype(np.int32), value[fixed]
            continue
        far = rows[~(np.abs(value[rows].astype(np.float64) - features[key][rows].astype(np.float64)) <= tolerance)]
        if len(far):
            side['fix_rows:' + key], side['fix:' + key] = far.astype(np.int32), value[far]
    return side


def load_sweep(blob: bytes) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    The inverse of encode_sweep() for a blob of version 2.
    :param blob: The blob.
    :return: <np.float32: N, 3> the points in the ego frame, and the features of 123D.
    """
    meta_blob, payload, side_blob = unpack_sections(blob[5:], 3)
    meta = json.loads(meta_blob.decode())
    side = unpack_features(side_blob)
    rows = np.setdiff1d(np.arange(meta['rows']), side['other_rows'].astype(np.int64))
    xyz, features = _decode_sweep(payload, meta, rows)
    return _apply_side(meta, side, xyz, features)


def _apply_side(meta: dict, side: dict, xyz: np.ndarray, features: Dict[str, np.ndarray]) -> tuple:
    """
    The inverse of _side_data().
    :param meta: The meta data of the blob ('rows', 'bound', 'features').
    :param side: The side data.
    :param xyz: <np.float32: N, 3>. The points that the payloads give (in their rows).
    :param features: The features that the payloads give (in their rows).
    :return: <np.float32: N, 3> the points in the ego frame, and the features of 123D.
    """
    other = side['other_rows'].astype(np.int64)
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


# Every other lidar of 123D. The points of every lidar id of a sweep are coded on their own, in the frame of that lidar,
# with a configuration fitted on the sweeps of 123D (configs_123d()), else with one that `spindle fit` fits on the first
# sweep of the lidar in this process and that the blob carries (2 to 4 KB). A lidar that Spindle cannot code (too few
# points, not a spinning lidar) is stored on the grid of the bound, like the points outside the tested lidars.

VERSION_LIDARS = 3
# Datasets whose order of the points carries no information: PhysicalAI-AV and NCore, whose point clouds come in the
# order of their Draco coder (which sorts the points in space). Their sweeps are coded sorted by lidar, time and laser
# (as far as 123D has them; a decision of the supervisor, Dec. 11 and 12, 2026): the decoded sweep has every point with
# all its features, in the order of spindle_order().
ORDER_FREE = {'physical-ai-av', 'ncore'}


def order_free_rows(point_cloud_features: Dict[str, np.ndarray], n: int) -> np.ndarray:
    """
    The order of a sweep of a dataset of ORDER_FREE: by lidar, time and laser (as far as 123D has them), the order of
    123D within equal values.
    :param point_cloud_features: The features of 123D.
    :param n: The number of points.
    :return: <np.int64: n>. The row of 123D of every decoded row.
    """
    keys = [np.asarray(point_cloud_features[k]) for k in (CHANNEL, TIMESTAMPS, IDS) if k in point_cloud_features]
    return np.lexsort([np.arange(n)] + keys) if keys else np.arange(n)


MIN_POINTS = 2000       # A lidar with fewer points in a sweep is stored on the grid of the bound.
FEATURE_PREFIX = 'f_'   # The field of every other feature of 123D (range, elongation, ...) in a fitted configuration.
# Features that are no fields of a lidar: the lidar id, and the labels, which only some sweeps have (the keyframes of
# Waymo). They are stored next to the payloads.
NOT_FIELDS = {IDS, LidarFeature.SEMANTIC.serialize(), LidarFeature.INSTANCE.serialize()}

@lru_cache(maxsize=None)
def configs_123d() -> Dict[Tuple[str, int], str]:
    """
    The configurations fitted on the sweeps of 123D (the fields of general_fields(), release/tools/fit_123d_configs.py),
    per dataset and lidar id: the shipped configurations named <dataset>_123d_<lidar>, of the dataset in 'datasets'. A
    configuration of several lidars of one model (ZOD: the two VLP-16) lists their ids in 'lidar_ids' (lidar k has the
    lasers k * n to k * n + n - 1, n the lasers per lidar), and every one of them maps to it. A configuration with
    'py123d_frame': 'ego' codes the points in the ego frame of 123D, not in the frame of the lidar (no shipped
    configuration uses it any more: Griffin's files hold the points in the frame of the lidar, and 123D now moves them
    into the ego frame). A configuration with 'py123d_pose'
    (the 7 values x, y, z, qw, qx, qy, qz) codes the points in that pose of the lidar, fitted to its points, not in the
    pose that 123D gives (CARLA: the lidar of LEAD is 1.6 m ahead of and 0.4 m below the pose of 123D). A
    configuration with 'py123d_pose_fit' fits the rotation of the lidar to the points of every sweep (fitted_pose();
    nuPlan: 123D gives the identity as the pose of all five lidars).
    """
    out = {}
    for name, data in _configs_123d_files():
        datasets = data.get('datasets') or []
        lidars = data.get('lidar_ids') or [name.split('_123d_', 1)[1].upper()]
        if datasets and all(lidar in LidarID.__members__ for lidar in lidars):
            for lidar in lidars:
                out[(datasets[0], int(LidarID[lidar].value))] = name
    return out


def _configs_123d_files() -> List[Tuple[str, dict]]:
    """ The shipped configurations fitted on the sweeps of 123D (named <dataset>_123d_<lidar>), with their data. """
    import glob
    import os
    from .codec import CONFIG_DIR
    out = []
    for path in sorted(glob.glob(os.path.join(CONFIG_DIR, '*_123d_*.json'))):
        with open(path) as f:
            out.append((os.path.basename(path)[:-len('.json')], json.load(f)))
    return out


def fitted_pose(spec: dict, local: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """
    The pose of a lidar in the frame of 123D, fitted to the points of a sweep: its position is the one of the
    configuration, its rotation the one for which every point has the elevation of its laser (as the readers of the
    original files of nuPlan do, readers.fit_lidar_poses() with 'fit': 'rotation'). nuPlan's database gives the identity
    as the pose of every lidar, and the mounting of a lidar differs a little from sweep to sweep of the merged cloud.
    The pose is stored in the part of the lidar, so the decoder needs no fit.
    :param spec: The section 'py123d_pose_fit' of the configuration: 'rotvec' and 'translation' (the pose fitted once,
                 in the frame of 123D) and 'elevations_deg' (of every laser, null for a laser the fit did not see).
    :param local: <M, 3>. The points of the lidar in the frame of 123D.
    :param ring: <M>. Their laser (CHANNEL of 123D).
    :return: <np.float64: 4, 4>. The pose, rounded to 1e-9 (every value).
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    elevations = np.radians(np.array([np.nan if e is None else e for e in spec['elevations_deg']], dtype=np.float64))
    ring = np.asarray(ring, dtype=np.int64)
    known = np.flatnonzero((ring >= 0) & (ring < len(elevations)))
    known = known[np.isfinite(elevations[ring[known]])]
    known = known[::max(1, len(known) // 5000)]
    translation = np.asarray(spec['translation'], dtype=np.float64)
    p, el = np.asarray(local, dtype=np.float64)[known] - translation, elevations[ring[known]]

    def residual(x):
        q = p @ Rotation.from_rotvec(x).as_matrix()
        return np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])) - el
    rotvec = np.asarray(spec['rotvec'], dtype=np.float64)
    if len(known) >= 100:
        rotvec = least_squares(residual, rotvec, loss='soft_l1', f_scale=1e-3).x
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    pose[:3, 3] = translation
    return np.round(pose, 9)


def group_ids(lidar: LidarConfig) -> List[int]:
    """ The lidar ids of 123D that a configuration codes together (one id unless it lists 'lidar_ids'). """
    return [int(LidarID[lidar].value) for lidar in lidar.get('lidar_ids', [])]

# The configurations fitted in this process, per dataset and lidar id: [the configuration, its JSON compressed, the
# sweeps it coded].
_FITTED: Dict[Tuple[str, int], list] = {}
# The fits per dataset and lidar id in this process since the last one that coded USEFUL_SWEEPS sweeps: after
# MAX_FIT_TRIES, a sweep that the fitted configuration does not code is stored on the grid without a new fit (a fit
# takes seconds, and on some lidars every fit codes only its own sweep).
_FITS: Dict[Tuple[str, int], int] = {}
MAX_FIT_TRIES = 3
USEFUL_SWEEPS = 5


def general_fields(local: np.ndarray, features: Dict[str, np.ndarray], rows: np.ndarray,
                   start: int) -> Dict[str, np.ndarray]:
    """
    The fields of the points of one lidar as Spindle reads them: x, y, z in the frame of the lidar, intensity, ring
    (the laser: CHANNEL of 123D), time (microseconds from the first point) and every other feature of 123D but the lidar
    id. A field is only there if 123D has the feature.
    :param local: <np.float32: M, 3>. The points of the lidar in its frame.
    :param features: The features of 123D.
    :param rows: <M>. The rows of the points in the sweep of 123D.
    :param start: The time of the first point in microseconds.
    :return: {field: <M> values}.
    """
    fields = {'x': local[:, 0], 'y': local[:, 1], 'z': local[:, 2]}
    for key, value in features.items():
        value = np.asarray(value)
        if key in NOT_FIELDS or value.ndim != 1 or value.dtype.kind not in 'iuf':
            continue
        value = value[rows]
        if key == INTENSITY:
            fields['intensity'] = value
        elif key == CHANNEL:
            if len(value) and np.any(value != value[0]):
                fields['ring'] = value     # A constant laser (KITScenes: four of its lidars) tells nothing.
        elif key == TIMESTAMPS:
            fields['time'] = value.astype(np.int64) - start
        else:
            fields[FEATURE_PREFIX + key] = value
    return fields


def _cast(value: np.ndarray, dtype: str) -> np.ndarray:
    """ Values in the type of a feature of 123D (integers rounded and clipped to the type). """
    dtype = np.dtype(dtype)
    if dtype.kind in 'iu':
        info = np.iinfo(dtype)
        return np.clip(np.round(np.asarray(value, dtype=np.float64)), info.min, info.max).astype(dtype)
    return np.asarray(value).astype(dtype)


def general_features(lidar: LidarConfig, points: np.ndarray, extra: dict, dtypes: Dict[str, str],
                     start: int) -> Dict[str, np.ndarray]:
    """
    The inverse of general_fields() for the decoded points: the features of 123D that the payload gives.
    :param lidar: The configuration.
    :param points: <np.float32: M, 5>. The decoded points (x, y, z, intensity, laser).
    :param extra: The decoded extra channels.
    :param dtypes: The type of every feature of 123D.
    :param start: The time of the first point in microseconds.
    :return: {feature: <M> values}.
    """
    reader = lidar['reader']
    names = reader['fields']
    out = {}
    if names.get('intensity') is not None and INTENSITY in dtypes:
        code = points[:, 3].astype(np.float64)
        if 'intensity_values' in reader:
            table = np.array(reader['intensity_values'], dtype=np.float64)
            value = table[np.clip(code.astype(np.int64), 0, len(table) - 1)]
        else:
            value = code / float(reader.get('intensity_scale', 1.0))
            if reader.get('intensity_map') == 'tanh':
                value = np.arctanh(np.clip(value, 0.0, 1.0 - 1e-7))
        out[INTENSITY] = _cast(value, dtypes[INTENSITY])
    if names.get('laser') is not None and reader.get('laser_index', 'stored') == 'stored' and CHANNEL in dtypes:
        out[CHANNEL] = _cast(points[:, 4].astype(np.float64) - reader.get('laser_offset', 0), dtypes[CHANNEL])
    if names.get('time') is not None and TIMESTAMPS in dtypes:
        ticks = extra['time'].astype(np.float64) / float(reader.get('time_ticks', 1.0))
        out[TIMESTAMPS] = (start + np.round(ticks).astype(np.int64)).astype(dtypes[TIMESTAMPS])
    for field in reader.get('extra_fields', []):
        key = field[len(FEATURE_PREFIX):]
        if field.startswith(FEATURE_PREFIX) and key in dtypes:
            out[key] = _cast(extra[field], dtypes[key])
    field = reader.get('column_field')
    if field and field.startswith(FEATURE_PREFIX) and field[len(FEATURE_PREFIX):] in dtypes and 'column' in extra:
        out[field[len(FEATURE_PREFIX):]] = _cast(extra['column'], dtypes[field[len(FEATURE_PREFIX):]])
    return out


def lossless_time(config: LidarConfig) -> LidarConfig:
    """
    Make the time channel of a configuration fitted on the sweeps of 123D lossless. The time of 123D (TIMESTAMPS) is an
    integer that the decoder gives back exactly (TOLERANCES), but `spindle fit` keeps a time of a tick finer than a
    microsecond only within 1 us. TruckDrive stores nanoseconds there, so every point needed a fix in the side data
    (5.5 bits per point of its Aeva cloud, 11.1 instead of 5.4 on its front Ouster). The integers of 123D are always
    on the tick, so the bound 0 costs little.
    :param config: The configuration, changed in place.
    :return: The configuration.
    """
    spec = config.data.get('extra', {}).get('time')
    if spec is not None and spec.get('coder') == 'time' and spec.get('bound', 0) > 0 and \
            not config.data['reader'].get('time_round'):
        spec['bound'] = 0.0
    return config


def range_within_bound(config: LidarConfig, bound: float) -> LidarConfig:
    """
    Code the range of 123D (RANGE, Waymo) within the bound, predicted from the decoded point, instead of exactly. The
    adapter gives the range back within the bound (TOLERANCES), but `spindle fit` codes a float field exactly: on
    Waymo's short-range lidars the range took 22 of 32 bits per point. The range of a point is its distance from the
    lidar, so coded as its difference to the distance of the decoded point (FloatCoder, predict 'range') on a grid of
    almost twice the bound, it costs about a bit (Waymo's top lidar more: 123D moved its points for the motion of the
    car, up to 0.3 m).
    :param config: The configuration, changed in place.
    :param bound: The bound of the points in meters (the tolerance of the range).
    :return: The configuration.
    """
    field = FEATURE_PREFIX + RANGE
    spec = config.data.get('extra', {}).get(field)
    if spec is not None and spec.get('coder') == 'float' and field in config.data['reader'].get('extra_fields', []):
        new = {'coder': 'float', 'step': 2 * 0.999 * bound, 'bound': bound, 'predict': 'range'}
        new.update({k: spec[k] for k in ('dtype', 'nan') if k in spec})
        config.data['extra'][field] = new
    return config


def column_as_firing(config: LidarConfig) -> LidarConfig:
    """
    Use the column of 123D (COLUMN: the column of the range image of Waymo, the firing of NCore) as the firing of every
    point, as the readers of the original files do: the grid of the codec follows it, and its channel 'column' costs
    nothing where the column is the firing plus a constant (channels.py, mode COLUMN). `spindle fit` codes it as any
    other integer field, and finds the firings from the azimuth instead.
    :param config: The configuration fitted with the column as an extra field. It is changed in place.
    :return: The configuration.
    """
    field = FEATURE_PREFIX + COLUMN
    reader, extra = config.data['reader'], config.data.get('extra', {})
    if field not in reader.get('extra_fields', []) or extra.get(field, {}).get('coder') != 'int':
        return config
    reader['extra_fields'] = [f for f in reader['extra_fields'] if f != field]
    reader['column_field'] = field
    reader.pop('firing_split', None)
    extra['column'] = extra.pop(field)
    if 'channels' in config.data:
        config.data['channels'] = ['column' if c == field else c for c in config.data['channels']]
    config.data['grid'] = dict(config.data['grid'], source='column')
    return config


def value_grid(values: np.ndarray, tolerance: float) -> Optional[float]:
    """
    The step of a uniform grid that holds every value within the tolerance (Waymo's elongation: 256 levels of 1.49 /
    255), or None. `spindle fit` codes such a float field on the finest binary grid that holds it exactly (2^-31 for the
    elongation of Waymo's top lidar, 15 bits per point); on its own grid it costs about a bit.
    :param values: <N> the values of a float field.
    :param tolerance: How far a decoded value may be from the original.
    :return: The step, or None if the values are not on such a grid (or have more than 65,536 levels).
    """
    v = np.unique(np.asarray(values, dtype=np.float64))
    v = v[np.isfinite(v)]
    if len(v) < 2 or len(v) > 65536 or tolerance <= 0:
        return None
    gap, span = float(np.min(np.diff(v))), float(v[-1] - v[0])
    # The smallest gap can be several steps (Waymo's short-range lidars use a few of the 256 levels). The step is
    # taken from the span of the values, as the smallest gap is off by the rounding of the values (float32).
    for k in range(1, 65):
        if gap / k <= 2 * tolerance or round(span * k / gap) > 65536:
            return None
        step = span / round(span * k / gap)
        back = (np.round(v / step) * step).astype(np.float32).astype(np.float64)
        if np.all(np.abs(back - v) <= 0.5 * tolerance):
            return step
    return None


def features_on_grid(config: LidarConfig, fields: Dict[str, np.ndarray]) -> LidarConfig:
    """
    Code a float feature of 123D with a tolerance (TOLERANCES, Waymo's elongation) on its own grid within the tolerance,
    if its values lie on one (value_grid()), instead of exactly.
    :param config: The configuration, changed in place.
    :param fields: The fields of the sweeps of the fit ({field: <N> values}).
    :return: The configuration.
    """
    for key, tolerance in TOLERANCES.items():
        field = FEATURE_PREFIX + key
        spec = config.data.get('extra', {}).get(field)
        if spec is None or spec.get('coder') != 'float' or field not in fields or \
                np.asarray(fields[field]).dtype.kind != 'f':
            continue
        step = value_grid(fields[field], tolerance)
        if step is not None:
            new = {'coder': 'float', 'step': step, 'bound': tolerance}
            new.update({k: spec[k] for k in ('dtype', 'nan') if k in spec})
            config.data['extra'][field] = new
    return config


def fit_lidar(fields: Dict[str, np.ndarray], name: str, bound: float = 0.02) -> Tuple[Optional[LidarConfig], str]:
    """
    Fit a configuration on one sweep of a lidar with `spindle fit` (fit.setup()).
    :param fields: The fields of general_fields().
    :param name: The name of the configuration.
    :param bound: The bound of the points in meters.
    :return: (the configuration, or None if the fit fails or finds more than one lidar; why it failed).
    """
    import os
    import tempfile
    from . import fit
    nan = nan_fields(fields)
    arr = np.zeros(len(fields['x']), dtype=[(k, np.asarray(v).dtype.str) for k, v in fields.items() if k not in nan])
    for key in arr.dtype.names:
        arr[key] = fields[key]
    with tempfile.TemporaryDirectory() as folder:
        os.makedirs(os.path.join(folder, 'sweeps'))
        np.save(os.path.join(folder, 'sweeps', 'sweep.npy'), arr)
        try:
            written = fit.setup([os.path.join(folder, 'sweeps')], name, folder, one_lidar=True)
        except Exception as e:  # noqa: BLE001 (any failure of the fit: the lidar is stored on the grid)
            return None, 'the fit failed: {}'.format(str(e)[:200])
        if len(written) != 1:
            return None, 'the fit found {} lidars'.format(len(written) - 1)
        config = LidarConfig.load(written[0])
    config.data['reader'].pop('root', None)
    config.path = None
    config = add_nan_fields(lossless_time(config), {k: np.asarray(fields[k]).dtype for k in nan})
    return column_choice(features_on_grid(range_within_bound(config, bound), fields), fields, bound), ''


def nan_fields(fields: Dict[str, np.ndarray]) -> List[str]:
    """
    The float fields that are NaN at every point (nuReasoning: the range, which only its top lidar has). `spindle fit`
    cannot fit them, so they are left out of the fit and added after it (add_nan_fields()).
    :param fields: {field: <N> values}.
    :return: The names of the fields.
    """
    return [k for k, v in fields.items() if np.asarray(v).dtype.kind == 'f' and len(v) and np.isnan(v).all()]


def add_nan_fields(config: LidarConfig, dtypes: Dict[str, np.dtype]) -> LidarConfig:
    """
    Add float fields that are NaN at every point to a configuration: a float channel with NaN flags, which cost
    nothing where every value is NaN. Without them the side data would store every value.
    :param config: The configuration, changed in place.
    :param dtypes: {field: its type}.
    :return: The configuration.
    """
    reader, extra = config.data['reader'], config.data.setdefault('extra', {})
    for field, dtype in dtypes.items():
        if field in reader.get('extra_fields', []):
            continue
        reader['extra_fields'] = reader.get('extra_fields', []) + [field]
        reader['nan_fields'] = reader.get('nan_fields', []) + [field]      # A NaN there does not drop the point.
        extra[field] = {'coder': 'float', 'step': 1.0, 'nan': True, 'dtype': np.dtype(dtype).name}
        if 'channels' in config.data:
            config.data['channels'] = config.data['channels'] + [field]
    return config


def column_choice(config: LidarConfig, fields: Dict[str, np.ndarray], bound: float) -> LidarConfig:
    """
    The configuration with the column of 123D as the firing (column_as_firing()), if it codes the sweep smaller (Waymo
    in 123D: 12.1 instead of 12.4 bits per point).
    :param config: The configuration that `spindle fit` found.
    :param fields: The fields of the sweep (general_fields()).
    :param bound: The bound of the points in meters.
    :return: The configuration to keep.
    """
    import copy
    if FEATURE_PREFIX + COLUMN not in config['reader'].get('extra_fields', []):
        return config
    column = column_as_firing(LidarConfig(copy.deepcopy(config.data)))
    sizes = []
    for candidate in (config, column):
        try:
            sizes.append(len(_code_lidar(candidate, fields, bound)[1]))
        except Exception:  # noqa: BLE001 (a candidate that does not code the sweep is not kept)
            sizes.append(float('inf'))
    return column if sizes[1] < sizes[0] else config


def _code_lidar(lidar: LidarConfig, fields: Dict[str, np.ndarray], bound: float) -> tuple:
    """
    The sweep of a lidar as Spindle reads it from the fields, and its payload. Raises an error if it fails. A field that
    the configuration does not know is left out: the side data stores its feature (_side_data()).
    """
    names = lidar['reader']['fields']
    known = {names[c] for c in 'xyz'} | {names.get(k) for k in ('intensity', 'laser', 'time')} | \
        set(lidar['reader'].get('extra_fields', [])) | set(lidar['reader'].get('ignore_fields', [])) | \
        {lidar['reader'].get('column_field')}
    fields = {k: v for k, v in fields.items() if k in known}
    sweep = readers.read_generic(lidar['reader'], fields)
    sweep = readers.apply_order_rule(sweep, lidar)
    if sweep.get('lidars') and lidar.get('lidar_poses') != 'payload':
        raise ValueError('A configuration of several lidars')
    # Lidars whose poses the reader fits (ZOD's VLP-16): the payload stores them.
    payload = SpindleCodec(lidar, bound, sweep.get('lidars')).encode(sweep['points'], sweep.get('column'),
                                                                      sweep.get('extra'))
    if payload[1] == PLAIN:
        raise ValueError('The configuration does not fit the sweep (the codec stores it as it is)')
    return sweep, payload


def _encode_lidar(dataset: str, lidar_id: int, fields: Dict[str, np.ndarray], bound: float) -> Optional[tuple]:
    """
    Code the points of one lidar: with the configuration fitted on the sweeps of 123D, else with the one fitted in this
    process, else with one fitted on this sweep now.
    :return: (the configuration, its name or None, the configuration compressed or None, the sweep, the payload), or
             None if Spindle cannot code the lidar.
    """
    key = (dataset, int(lidar_id))
    shipped = configs_123d()
    if key in shipped and not lidar_config(shipped[key]).get('lidar_ids'):
        try:
            lidar = lidar_config(shipped[key])
            return (lidar, shipped[key], None) + _code_lidar(lidar, fields, bound)
        except Exception:  # noqa: BLE001 (a sweep that the configuration does not fit: fitted below)
            pass
    # The fitted configuration is shared by the threads that encode sweeps (encode_threads of 123D). They code with it
    # at the same time, but only one fits at a time, and a thread that waited for a fit codes with it first.
    lock = _key_lock(key)
    with lock:
        fitted = _FITTED.get(key)
    if fitted is not None:
        got = _code_fitted(key, fitted, fields, bound)
        if got is not None:
            return got
    with lock:
        if _FITTED.get(key) is not None and _FITTED.get(key) is not fitted:
            got = _code_fitted(key, _FITTED[key], fields, bound)     # Fitted by another thread meanwhile.
            if got is not None:
                return got
        if _FITS.get(key, 0) >= MAX_FIT_TRIES:
            return None
        return _fit_and_code(key, dataset, lidar_id, fields, bound)


_FIT_LOCK = threading.Lock()
_KEY_LOCKS: Dict[Tuple[str, int], 'threading.RLock'] = {}


def _key_lock(key: Tuple[str, int]):
    """ The (reentrant) lock of the fit state (_FITTED, _FITS) of one dataset and lidar id. """
    with _FIT_LOCK:
        return _KEY_LOCKS.setdefault(key, threading.RLock())


def _code_fitted(key: Tuple[str, int], fitted: list, fields: Dict[str, np.ndarray], bound: float) -> Optional[tuple]:
    """ Code the points of a lidar with the configuration fitted in this process (see _encode_lidar()), or None. """
    try:
        got = (fitted[0], None, fitted[1]) + _code_lidar(fitted[0], fields, bound)
    except Exception:  # noqa: BLE001
        return None
    with _key_lock(key):
        fitted[2] += 1
        if fitted[2] >= USEFUL_SWEEPS and _FITTED.get(key) is fitted:
            _FITS[key] = 0          # The fit paid off: a sweep that it does not fit may be fitted again.
    return got


def _fit_and_code(key: Tuple[str, int], dataset: str, lidar_id: int, fields: Dict[str, np.ndarray],
                  bound: float) -> Optional[tuple]:
    """ Fit a configuration on this sweep and code it (see _encode_lidar()). The caller holds the lock of the key. """
    _FITS[key] = _FITS.get(key, 0) + 1
    name = 'fit_{}_{}'.format(''.join(c if c.isalnum() else '_' for c in dataset), int(lidar_id))
    warnings.warn('Spindle fits a configuration for lidar {} of {} on this sweep (no fitted one)'.format(lidar_id,
                                                                                                       dataset))
    lidar, why = fit_lidar(fields, name, bound)
    if lidar is not None:
        try:
            got = _code_lidar(lidar, fields, bound)
            _FITTED[key] = [lidar, lzma.compress(json.dumps(lidar.data, separators=(',', ':')).encode(), preset=9), 1]
            return (lidar, None, _FITTED[key][1]) + got
        except Exception as e:  # noqa: BLE001
            why = 'the fitted configuration does not code the sweep: {}'.format(str(e)[:200])
    warnings.warn('Spindle cannot code lidar {} of {}: its points are stored on the grid of the bound ({}){}'.format(
        lidar_id, dataset, why, ' (no more fits in this process)' if _FITS[key] >= MAX_FIT_TRIES else ''))
    return None


@lru_cache(maxsize=16)
def _embedded_config(blob: bytes) -> LidarConfig:
    """ A configuration that a blob carries. """
    return LidarConfig(json.loads(lzma.decompress(blob).decode()))


def _decode_lidar(lidar: LidarConfig, payload: bytes, part: dict, bound: float, dtypes: Dict[str, str]) -> tuple:
    """
    Decode the payload of one lidar into the ego frame and the features of 123D.
    :return: <np.float32: M, 3> the points, and the features that the payload gives.
    """
    codec = SpindleCodec(lidar, bound)
    points = codec.decode(payload)
    pose = _matrix(part['pose'])
    local = points[:, :3].astype(np.float64)
    if 'shifts' in part:
        # Every part of the sweep back to its place (the reader moved it to the origin, see readers.read_generic()).
        per_part = len(lidar['reader']['run_elevations_deg'])
        local += np.asarray(part['shifts'], dtype=np.float64)[points[:, 4].astype(np.int64) // per_part]
    xyz = (local @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)
    features = general_features(lidar, points, codec.last_extra, dtypes, part['start_us'])
    if 'ids' in part:
        # Several lidars in one payload: lidar k has the lasers k * n to k * n + n - 1.
        n = int(lidar['reader']['lidar_poses']['lasers_per_lidar'])
        laser = points[:, 4].astype(np.int64)
        if CHANNEL in features:
            features[CHANNEL] = _cast(laser % n, dtypes[CHANNEL])
        if IDS in dtypes:
            features[IDS] = np.array(part['ids'], dtype=np.int64)[laser // n].astype(dtypes[IDS])
    elif IDS in dtypes:
        features[IDS] = np.full(len(points), part['id'], dtype=dtypes[IDS])
    return xyz, features


def _grid_bytes(xyz: np.ndarray, features: Dict[str, np.ndarray], rows: np.ndarray, bound: float) -> int:
    """
    About the bytes of points stored on the grid of the bound with their features (see _side_data()), to compare with
    their Spindle payload.
    :param xyz: <np.float64: M, 3>. The points in the ego frame.
    :param features: The features of 123D.
    :param rows: <M>. Their rows.
    :param bound: The largest error of every point in meters.
    :return: The bytes.
    """
    cells = np.round(xyz / _grid_step(bound)).astype(np.int64)
    parts = [np.diff(cells, axis=0, prepend=0).astype(np.int32).tobytes()]
    parts += [np.ascontiguousarray(np.asarray(v)[rows]).tobytes() for k, v in features.items() if k != IDS]
    return len(lzma.compress(b''.join(parts), preset=6))


def encode_lidars(point_cloud_3d: np.ndarray, point_cloud_features: Dict[str, np.ndarray], poses: dict, dataset: str,
                  bound: float, grid_lidars: tuple = ()) -> bytes:
    """
    Code a sweep of any dataset of 123D: every lidar id on its own (see configs_123d() and _encode_lidar()).
    :param point_cloud_3d: <N, 3>. The points in the ego frame.
    :param point_cloud_features: The features of 123D.
    :param poses: The pose of every lidar in the ego frame, {lidar id: <np.float64: 4, 4>}. A lidar without a pose is
                  coded in the ego frame.
    :param dataset: The name of the dataset in 123D.
    :param bound: The largest error of every point in meters.
    :param grid_lidars: The lidar ids that do not spin (from the lidar model of 123D): stored on the grid of the bound
                        without a fit, unless a configuration is shipped for them. A fit on such a lidar takes seconds
                        per sweep and loses to the grid.
    :return: The blob.
    """
    n = len(point_cloud_3d)
    if dataset in ORDER_FREE:
        perm = order_free_rows(point_cloud_features, n)
        point_cloud_3d = np.asarray(point_cloud_3d)[perm]
        point_cloud_features = {k: np.asarray(v)[perm] for k, v in point_cloud_features.items()}
    xyz = np.asarray(point_cloud_3d, dtype=np.float64)
    dtypes = {k: np.asarray(v).dtype.str for k, v in point_cloud_features.items()}
    ids = np.asarray(point_cloud_features[IDS]) if IDS in point_cloud_features else None
    finite = _codable(xyz)       # Rows that are not finite or farther than MAX_RANGE are stored in the side data.
    if ids is not None:
        lidar_ids = [int(i) for i in np.unique(ids)]
    else:
        lidar_ids = [int(next(iter(poses))) if len(poses) == 1 else int(LidarID.LIDAR_TOP)]
    order = np.arange(n)                     # The decoded sweep is in the order of 123D.
    decoded_xyz = np.zeros((n, 3), dtype=np.float32)
    decoded = {}
    parts, sections, side_rows, held_all = [], [], {}, []
    shipped = configs_123d()
    done = set()
    for lidar_id in lidar_ids:
        if lidar_id in done:
            continue
        if lidar_id in grid_lidars and (dataset, lidar_id) not in shipped:
            continue    # A lidar that does not spin: on the grid of the bound (in the side data).
        group = group_ids(lidar_config(shipped[(dataset, lidar_id)])) if (dataset, lidar_id) in shipped else []
        group = [i for i in group if i in lidar_ids] if ids is not None else []
        got = None
        if len(group) > 1:
            # Several lidars of one configuration (ZOD's two VLP-16): coded together in the frame of the first, lidar k
            # with the lasers k * n to k * n + n - 1. If the configuration does not fit, every lidar is coded alone.
            rows = np.flatnonzero(finite & np.isin(ids, group))
            pose = poses.get(group[0], np.eye(4))
            local = ((xyz[rows] - pose[:3, 3]) @ pose[:3, :3]).astype(np.float32)
            start = int(np.min(point_cloud_features[TIMESTAMPS][rows])) if TIMESTAMPS in point_cloud_features else 0
            fields = general_fields(local, point_cloud_features, rows, start)
            lidar = lidar_config(shipped[(dataset, lidar_id)])
            if CHANNEL in point_cloud_features and len(rows) >= MIN_POINTS:
                per = int(lidar['reader']['lidar_poses']['lasers_per_lidar'])   # Not n, the points of the sweep.
                k = np.zeros(len(rows), dtype=np.int64)     # The place of the lidar in the group (in any order).
                for j, i in enumerate(group):
                    k[ids[rows] == i] = j
                fields['ring'] = np.asarray(point_cloud_features[CHANNEL])[rows].astype(np.int64) + per * k
                try:
                    got = (lidar, shipped[(dataset, lidar_id)], None) + _code_lidar(lidar, fields, bound)
                except Exception:  # noqa: BLE001 (the lidars are coded alone)
                    got = None
        if got is not None:
            done.update(group)
        else:
            group = []
            rows = np.flatnonzero(finite & (ids == lidar_id if ids is not None else True))
            if len(rows) < MIN_POINTS:
                continue
            pose = poses.get(lidar_id, np.eye(4))
            if (dataset, lidar_id) in shipped and lidar_config(shipped[(dataset, lidar_id)]).get('py123d_frame') == 'ego':
                pose = np.eye(4)    # A configuration of the ego frame (Griffin: its files hold the points in it).
            elif (dataset, lidar_id) in shipped and lidar_config(shipped[(dataset, lidar_id)]).get('py123d_pose'):
                # The pose of the lidar fitted to its points, where the pose of 123D is off (CARLA, see configs_123d()).
                pose = pose_matrix(lidar_config(shipped[(dataset, lidar_id)])['py123d_pose'])
            elif (dataset, lidar_id) in shipped and lidar_config(shipped[(dataset, lidar_id)]).get('py123d_pose_fit') \
                    and CHANNEL in point_cloud_features:
                # The rotation of the lidar fitted to the points of this sweep (nuPlan, see fitted_pose()).
                pose = pose @ fitted_pose(lidar_config(shipped[(dataset, lidar_id)])['py123d_pose_fit'],
                                          (xyz[rows] - pose[:3, 3]) @ pose[:3, :3], point_cloud_features[CHANNEL][rows])
            local = ((xyz[rows] - pose[:3, 3]) @ pose[:3, :3]).astype(np.float32)
            start = int(np.min(point_cloud_features[TIMESTAMPS][rows])) if TIMESTAMPS in point_cloud_features else 0
            fields = general_fields(local, point_cloud_features, rows, start)
            got = _encode_lidar(dataset, lidar_id, fields, bound)
        if got is None:
            continue
        lidar, name, config_blob, sweep, payload = got
        if len(payload) + len(config_blob or b'') > _grid_bytes(xyz[rows], point_cloud_features, rows, bound):
            # Spindle does not pay off for this lidar (one that does not spin, or whose lasers 123D does not give):
            # its points are stored on the grid of the bound.
            continue
        part = {'id': lidar_id, 'pose': _values(pose), 'start_us': start, 'payload': len(sections)}
        if group:
            part['ids'] = group
        if 'part_shifts' in sweep:
            # The reader moved every part of the sweep to the origin of the lidar (reader option run_shift, CARLA).
            part['shifts'] = np.asarray(sweep['part_shifts'], dtype=np.float64).tolist()
        sections.append(payload)
        if name is not None:
            part['config'] = name
            part['config_hash'] = config_hash(name)
        else:
            part['config_section'] = len(sections)
            sections.append(config_blob)
        held = rows[sweep['index']]
        side_rows['rows:{}'.format(len(parts))] = np.diff(held, prepend=-1).astype(np.int32)
        if 'order' in sweep and np.any(sweep['order'] != np.arange(len(held))):
            # The order rule of the configuration sorts the points of a time: the decoder puts them back (the order of
            # the points of one time in ZOD follows no rule, about 1.75 bits per point in its Lehmer code).
            side_rows['lehmer:{}'.format(len(parts))] = small_ints(lehmer_encode(sweep['order'].astype(np.int64)))
            held = held[sweep['order']]
        part_xyz, part_features = _decode_lidar(lidar, payload, part, bound, dtypes)
        decoded_xyz[held] = part_xyz
        for key, value in part_features.items():
            decoded.setdefault(key, np.zeros(n, dtype=value.dtype))[held] = value
        held_all.append(held)
        parts.append(part)
    coded = np.sort(np.concatenate(held_all)) if held_all else np.zeros(0, dtype=np.int64)
    exact_intensity = None
    if INTENSITY in decoded and INTENSITY in point_cloud_features and len(coded):
        # The decoded intensity of every lidar keeps its ranks (MIN_RANK), else the rows that need it store it exactly.
        original = np.asarray(point_cloud_features[INTENSITY])
        whole = original.astype(np.float64)
        whole[coded] = decoded[INTENSITY][coded]
        exact_intensity = _exact_intensity(original, whole, coded, ids)
    side = _side_data(point_cloud_3d, point_cloud_features, order, coded, decoded_xyz, decoded, bound,
                      exact_intensity)
    side.update(side_rows)
    meta = {'dataset': dataset, 'rows': n, 'bound': bound, 'lidars': parts, 'sections': len(sections),
            'features': [[k, v] for k, v in dtypes.items()]}
    meta_blob = json.dumps(meta, separators=(',', ':')).encode()
    return MAGIC + struct.pack('<B', VERSION_LIDARS) + pack_sections([meta_blob, pack_features(side)] + sections)


def load_lidars(blob: bytes) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    The inverse of encode_lidars().
    :param blob: The blob.
    :return: <np.float32: N, 3> the points in the ego frame, and the features of 123D.
    """
    (meta_blob,) = unpack_sections(blob[5:], 1)
    meta = json.loads(meta_blob.decode())
    sections = unpack_sections(blob[5:], 2 + meta['sections'])
    side = unpack_features(sections[1])
    sections = sections[2:]
    dtypes = dict(meta['features'])
    n = meta['rows']
    xyz = np.zeros((n, 3), dtype=np.float32)
    features = {}
    for k, part in enumerate(meta['lidars']):
        if 'config' in part:
            _check_config(part['config'], part.get('config_hash'))
        lidar = (lidar_config(part['config']) if 'config' in part
                 else _embedded_config(bytes(sections[part['config_section']])))
        held = np.cumsum(side['rows:{}'.format(k)].astype(np.int64)) - 1
        if 'lehmer:{}'.format(k) in side:
            held = held[lehmer_decode(side['lehmer:{}'.format(k)].astype(np.int64))]
        part_xyz, part_features = _decode_lidar(lidar, sections[part['payload']], part, meta['bound'], dtypes)
        xyz[held] = part_xyz
        for key, value in part_features.items():
            features.setdefault(key, np.zeros(n, dtype=value.dtype))[held] = value
    return _apply_side(meta, side, xyz, features)


def pose_matrix(pose) -> np.ndarray:
    """
    A pose of 123D as a 4 x 4 matrix.
    :param pose: A 4 x 4 matrix, or the 7 values (x, y, z, qw, qx, qy, qz) of PoseSE3 that the codec registry of 123D
                 passes (sensor_poses).
    :return: <np.float64: 4, 4>.
    """
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape == (4, 4):
        return pose
    x, y, z, w, i, j, k = pose.reshape(7)
    n = np.sqrt(w * w + i * i + j * j + k * k)
    w, i, j, k = w / n, i / n, j / n, k / n
    out = np.eye(4)
    out[:3, :3] = [[1 - 2 * (j * j + k * k), 2 * (i * j - k * w), 2 * (i * k + j * w)],
                   [2 * (i * j + k * w), 1 - 2 * (i * i + k * k), 2 * (j * k - i * w)],
                   [2 * (i * k - j * w), 2 * (j * k + i * w), 1 - 2 * (i * i + j * j)]]
    out[:3, 3] = [x, y, z]
    return out


def encode_point_cloud(point_cloud_3d: np.ndarray, point_cloud_features: Optional[Dict[str, np.ndarray]] = None,
                       config=None, sensor_poses=None) -> bytes:
    """
    The encoder of the codec registry of 123D (py123d.common.io.lidar.point_cloud_codec_registry, 123D 0.8.0 and
    later). The settings come from the codec config of 123D: spindle_dataset (the name of the dataset in 123D, which the
    lidar writer sets), spindle_bound_m (the largest error of every point, in meters), and, where the config has them,
    spindle_near and spindle_config (see SpindleCodecConfig). Waymo needs its TFRecord file and is coded only through
    install().
    123D picks the codec per lidar (LogWriterConfig.lidar_codec_spinning): the lidar writer of 123D hands over only the
    points of the lidars that use Spindle, with the poses of these lidars. Every lidar is coded as when it comes with
    the others (see shipped_configs()), and the decoded sweep has the rows in the order they were handed over. 123D
    also hands over a lidar that does not spin, to keep the smaller of Spindle and kedec; its id is in
    spindle_grid_lidars of the config, and Spindle stores it on the grid of the bound without a fit.
    :param point_cloud_3d: <N, 3>. The points in the ego frame, in the order of the file.
    :param point_cloud_features: The features of 123D.
    :param config: The codec config of 123D.
    :param sensor_poses: The pose of every lidar in the ego frame, {lidar id: pose} (see pose_matrix()).
    :return: The blob.
    """
    dataset = getattr(config, 'spindle_dataset', '') or ''
    if not dataset:
        raise ValueError('Spindle needs the dataset of the log (spindle_dataset of the codec config, set by the lidar '
                         'writer of 123D)')
    settings = SpindleCodecConfig(spindle_tol=float(getattr(config, 'spindle_bound_m',
                                                            getattr(config, 'spindle_tol', 0.02))),
                                  spindle_config=getattr(config, 'spindle_config', '') or '',
                                  spindle_near=getattr(config, 'spindle_near', 'keep'),
                                  spindle_grid_lidars=tuple(int(i) for i in getattr(config, 'spindle_grid_lidars', ())))
    poses = {int(k): pose_matrix(v) for k, v in (sensor_poses or {}).items()}
    return encode_sweep(point_cloud_3d, dict(point_cloud_features or {}), poses, dataset, settings)


def shipped_configs(dataset: str) -> Dict[int, str]:
    """
    The lidars of a dataset of 123D that Spindle codes with a shipped configuration; every other lidar gets one fitted
    on its first sweep (see _encode_lidar()).
    :param dataset: The name of the dataset in 123D.
    :return: {lidar id: name of the configuration}. The top lidar of a dataset with a path of its own (DATASET_CONFIGS)
             maps to the name given there.
    """
    out = {lidar_id: name for (name_of_dataset, lidar_id), name in configs_123d().items() if name_of_dataset == dataset}
    if dataset in DATASET_CONFIGS and dataset not in NEEDS_SOURCE:
        # The path of the dataset (Waymo's needs the TFRecord file, which the codec registry does not pass: its top
        # lidar takes the general path, with its configuration of 123D).
        out[TOP] = DATASET_CONFIGS[dataset]
    return out


def decode_point_cloud(blob: bytes) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    The decoder of the codec registry of 123D: any blob of Spindle.
    :param blob: The blob.
    :return: <np.float32: N, 3> the points in the ego frame, and the features of 123D.
    """
    if blob[4] == VERSION_LIDARS:
        return load_lidars(blob)
    return load_sweep(blob) if blob[4] == VERSION_SWEEP else load_point_cloud_from_spindle_binary(blob)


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
        return decode_point_cloud(blob)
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
