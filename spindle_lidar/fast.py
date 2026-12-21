# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
spindle-fast: a much faster core for x, y, z, intensity and laser, in C (fast_core.c), with the same rules as Spindle.
Every point stays within the bound, in the order of the file, with its exact laser index, and the rank correlation of
the intensity of a sweep is at least RULE_RHO. The files are larger than those of Spindle.

The core of Spindle fits a model of the sensor to every sweep, puts the points on a grid and searches the best of
several ways to code each stream. spindle-fast does none of this. It takes the lasers from the configuration and goes
once over the points in the order of the file: every point gets its firing (from its azimuth, or from the order of the
lasers in a file stored firing by firing), and its range and two small offsets in the frame of its laser are predicted
from the previous point of the same laser and coded with rANS. See fast_core.c.

spindle-fast replaces only the core of a payload (codec.py). Everything else is that of Spindle: the extra channels,
files with several lidars and the parts of a file. A payload with the fast core has the format version FAST_VERSION. A
sweep that the fast core cannot code (a point outside the bound, which only very far points can be) gets the core of
Spindle, so every sweep is coded.

Usage:
    from spindle_lidar import api
    payload = api.encode(points, 'kitti_hdl64e', bound=0.02, fast=True)     # api.decode() reads it like any payload.
"""

import ctypes
import glob
import os
import threading
from typing import List, Optional

import numpy as np

from . import codec as spindle
from . import packing
from .laser_blocks import Threads

FAST_VERSION = 6              # The format version of a payload with the fast core (codec.FORMAT_VERSION + 1).
RADIAL_SHARE = 0.85           # The share of the bound along the ray: the step of the range is 2 * this * bound.
CHUNK_POINTS = 32768          # About this many points per chunk (the threads code and decode the chunks side by side),
MAX_CHUNKS = 16               # at most this many. The number depends only on the number of points, so the payload is
                              # the same for every number of threads.
PLACEHOLDER_LASERS = 32       # A grid with placeholders has this many lasers per firing (as codec.real_cells()).
RULE_RHO = 0.98               # The rule of Spindle on the intensity (codec.RULE_RHO, RULE_RHO in fast_core.c).
MULTI_MARGIN = 0.99           # Several lidars in a file: the bound of the core in the frame of a lidar, as a share.
RANGE_IMAGE = {'kitscenes_vls128', 'truckscenes_pandar64', 'truckscenes_top_front', 'waymo_top'}
                              # The tested lidars whose range is better predicted from the range image (option 1).

_LIB = None
_LOCK = threading.Lock()
_TABLES = {}

F64, F32, U8, I32 = (np.ctypeslib.ndpointer(t, flags='C_CONTIGUOUS') for t in (np.float64, np.float32, np.uint8,
                                                                                 np.int32))
U16 = np.ctypeslib.ndpointer(np.uint16, flags='C_CONTIGUOUS')
ERRORS = {-1: 'bad arguments', -2: 'out of memory', -3: 'a laser index outside the configuration',
          -4: 'a coordinate beyond 100 km', -6: 'an intensity quantizer the configuration does not have',
          -7: 'a point outside the bound', -8: 'a damaged payload'}


class FastError(ValueError):
    """ The fast core cannot code a sweep (the caller then takes the core of Spindle) or decode a payload. """


def library() -> ctypes.CDLL:
    """
    The compiled core (the extension spindle_lidar._fast_core, built with the package), loaded once.
    :return: The library.
    """
    global _LIB
    with _LOCK:
        if _LIB is None:
            path = os.environ.get('SPINDLE_FAST_LIB')
            if not path:
                here = os.path.dirname(os.path.abspath(__file__))
                found = sorted(glob.glob(os.path.join(here, '_fast_core*.so')) +
                               glob.glob(os.path.join(here, '_fast_core*.pyd')))
                if not found:
                    raise ImportError('spindle-fast needs the compiled core spindle_lidar/_fast_core, which this '
                                      'installation does not have (install a wheel, or build the package with a C '
                                      'compiler)')
                path = found[0]
            lib = ctypes.CDLL(path)
            lib.sf_encode.restype = ctypes.c_int64
            lib.sf_encode.argtypes = [F32, ctypes.c_int64, ctypes.c_int32, F64, F64, F64, F64, I32, U16, I32, I32,
                                      ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
                                      ctypes.c_int32, ctypes.c_int32, I32, U8, ctypes.c_int64, ctypes.c_void_p]
            lib.sf_count.restype = ctypes.c_int64
            lib.sf_count.argtypes = [ctypes.c_char_p, ctypes.c_int64]
            lib.sf_decode.restype = ctypes.c_int64
            lib.sf_decode.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_int32, F64, F64, F64, F64, I32, F32,
                                      I32, I32, ctypes.c_int32, ctypes.c_int32, F32, I32, ctypes.c_void_p]
            _LIB = lib
    return _LIB


def available() -> bool:
    """ Whether this installation has the compiled core of spindle-fast. """
    try:
        library()
        return True
    except (ImportError, OSError):
        return False


class Tables:
    """ What the fast core needs from the configuration of a lidar, per laser index (ring): the elevation, the azimuth
    offset, the origin, the elevation wave, the lasers below and above, and the intensity quantizers. """

    def __init__(self, setup, exact_from: Optional[int] = None):
        """
        :param setup: The lidar (scan.SensorSetup).
        :param exact_from: The intensity from which every value is decoded exactly (the configuration's
                           intensity.exact_from), or None.
        """
        rows = setup.num_lasers
        table = np.median(setup.laser_tables, axis=0) if len(setup.laser_tables) else np.zeros(2 * rows)
        size = int(np.max(setup.ring_of_row)) + 1
        self.num = size
        self.placeholders = int(bool(setup.placeholders))
        self.elev = np.zeros(size)
        self.offset = np.zeros(size)
        origin = np.zeros((size, 3))
        wave = np.zeros((size, 4))
        res = spindle.direction.ANGLE_RES
        waves = setup.wave_table()
        for row, ring in enumerate(setup.ring_of_row):
            self.elev[ring] = table[row] * res
            self.offset[ring] = table[rows + row] * res
            origin[ring, 2] = setup.vertical_offset[row]
            wave[ring] = waves[row]
        self.origin = np.ascontiguousarray(origin.ravel())
        self.wave = np.ascontiguousarray(wave.ravel())
        # The lasers below and above every laser in elevation (the rows are sorted by elevation).
        nb = -np.ones((size, 2), dtype=np.int32)
        rings = setup.ring_of_row
        for row, ring in enumerate(rings):
            nb[ring, 0] = rings[row - 1] if row > 0 else -1
            nb[ring, 1] = rings[row + 1] if row + 1 < rows else -1
        self.nb = np.ascontiguousarray(nb.ravel())
        # The quantizers: the levels of the configuration, doubled up to one level per value. The encoder takes the
        # fewest that keep the rule on the intensity, per sweep.
        levels = [int(setup.intensity_levels)]
        while levels[-1] < spindle.MAX_LEVELS:
            levels.append(min(2 * levels[-1], spindle.MAX_LEVELS))
        maps = [exact_above(spindle.quantizer_of(setup, k), k, exact_from) for k in levels]
        self.levels_all = np.array([len(value) for _, value, _ in maps], dtype=np.int32)
        self.ctx_levels = np.array([below for _, _, below in maps], dtype=np.int32)
        self.level_of = np.ascontiguousarray(np.concatenate([index for index, _, _ in maps]).astype(np.uint16))
        self.level_value = np.ascontiguousarray(np.concatenate([value for _, value, _ in maps]).astype(np.float32))
        self.options = 1 if setup.name in RANGE_IMAGE else 0


def exact_above(quantizer, levels: int, exact_from: Optional[int]) -> tuple:
    """
    A quantizer of the intensity whose values from exact_from on keep their exact value (Spindle's rule on the bright
    returns): every such value gets a level of its own, after the levels of the smaller values.
    :param quantizer: The quantizer (scan.HistogramQuantizer).
    :param levels: Its number of levels.
    :param exact_from: The smallest exact value, or None.
    :return: (<np.int64: 256> the level of every value, <np.float64: K> the value of every level, the number of levels
              below exact_from).
    """
    index = np.asarray(quantizer.index_of_value[:256], dtype=np.int64)
    value = np.asarray(quantizer.value_of_index[:levels], dtype=np.float64)
    if exact_from is None or exact_from >= 256:
        return index, value, len(value)
    e = max(0, int(exact_from))
    base = int(index[:e].max()) + 1 if e > 0 else 0
    index = np.r_[index[:e], base + np.arange(256 - e)]
    # The levels below keep their values, at most e - 1, so that the values still rise with the levels.
    value = np.r_[np.minimum(value[:base], e - 1), np.arange(e, 256)]
    return index, value, base


def tables_of(setup, exact_from: Optional[int] = None) -> Tables:
    """ The tables of a lidar, made once per setup. """
    key = (id(setup), exact_from)
    entry = _TABLES.get(key)
    if entry is None or entry[0] is not setup:
        entry = (setup, Tables(setup, exact_from))
        _TABLES[key] = entry
    return entry[1]


def encode_one(points: np.ndarray, tables: Tables, tol: float, threads: int, quant: Optional[int] = None) -> tuple:
    """
    The fast core of the points of one lidar.
    :param points: <np.float32: N, 5>. The points in the frame of the lidar: x, y, z, intensity, laser.
    :param tables: The tables of the lidar.
    :param tol: The bound in meters.
    :param threads: The number of threads.
    :param quant: The index of the quantizer of the intensity, or None to let the core pick the fewest levels that keep
                  the rank correlation.
    :return: (the payload, <np.int64: N> the firing of every point, the same as the decoder finds).
    """
    lib = library()
    pts = np.ascontiguousarray(points[:, :5], dtype=np.float32)
    n = len(pts)
    chunks = int(min(MAX_CHUNKS, max(1, round(n / CHUNK_POINTS))))
    out = np.empty(48 * n + 65536, dtype=np.uint8)
    firing = np.empty(n, dtype=np.int32)
    size = lib.sf_encode(pts, n, tables.num, tables.elev, tables.offset, tables.origin, tables.wave, tables.nb,
                         tables.level_of, tables.levels_all, tables.ctx_levels, len(tables.levels_all), tol, RADIAL_SHARE, chunks,
                         threads, tables.placeholders,
                         tables.options if quant is None else tables.options | 2 | (int(quant) << 8),
                         firing, out, len(out), None)
    if size < 0:
        raise FastError('spindle-fast: {}'.format(ERRORS.get(int(size), int(size))))
    return out[:size].tobytes(), firing.astype(np.int64)


def quantizer_for(intensity: np.ndarray, tables: Tables) -> int:
    """
    The quantizer of the intensity for a whole sweep, as the core picks it for one lidar (rank_correlation() in
    fast_core.c): the fewest levels whose rank correlation with the intensity is at least the rule of Spindle.
    :param intensity: <np.float32: N>. The intensity of all points of the sweep.
    :param tables: The tables of the lidar.
    :return: The index of the quantizer.
    """
    hist = np.bincount(np.clip(np.rint(intensity), 0, 255).astype(np.int64), minlength=256)[:256].astype(np.float64)
    n = hist.sum()
    if n < 2:
        return 0
    rank_value = np.cumsum(hist) - hist + (hist + 1) / 2
    middle = (n + 1) / 2
    start = 0
    for t, levels in enumerate(tables.levels_all):
        level_of = tables.level_of[256 * t:256 * t + 256].astype(np.int64)
        count = np.bincount(level_of, weights=hist, minlength=int(levels))
        rank_level = (np.cumsum(count) - count + (count + 1) / 2)[level_of]
        x, y = rank_value - middle, rank_level - middle
        sxx, syy = (hist * x * x).sum(), (hist * y * y).sum()
        rho = (hist * x * y).sum() / np.sqrt(sxx * syy) if sxx > 0 and syy > 0 else 1.0
        if rho >= RULE_RHO:
            return t
    return len(tables.levels_all) - 1


def decode_one(blob: bytes, tables: Tables, threads: int) -> tuple:
    """
    The inverse of encode_one().
    :return: (<np.float32: N, 5> the points, <np.int64: N> their firings).
    """
    lib = library()
    n = lib.sf_count(blob, len(blob))
    # A point takes at least a few bits: a larger count is a damaged payload (not a reason to allocate the memory).
    if n < 0 or n > 64 * len(blob) + 1024:
        raise FastError('spindle-fast: not a payload of the fast core')
    pts = np.empty((n, 5), dtype=np.float32)
    firing = np.empty(n, dtype=np.int32)
    got = lib.sf_decode(blob, len(blob), tables.num, tables.elev, tables.offset, tables.origin, tables.wave, tables.nb,
                        tables.level_value, tables.levels_all, tables.ctx_levels, len(tables.levels_all), threads, pts, firing, None)
    if got != n:
        raise FastError('spindle-fast: {}'.format(ERRORS.get(int(got), int(got))))
    return pts, firing.astype(np.int64)


def _from_zero(firing: np.ndarray) -> np.ndarray:
    """ The firings counted from 0 (the extra channels index arrays by them). """
    return firing - firing.min() if len(firing) else firing


class FastCoder:
    """
    The fast core of a sweep, for codec.SpindleCodec: one lidar, or several lidars of one model (the laser index of
    lidar k is k * L + the laser), each coded in its own frame.
    Payload of one lidar: the stream of fast_core.c. With placeholders (a nuScenes grid) the trajectory of the sensor
    and the distance of the placeholders come first (10 float64, see _placeholders()). Of several lidars: pack() of pack(the bound as float64, the lidar of
    every run of points in the order of the file, the length of every run) and one stream per lidar. The runs are
    integers of packing.encode_ints().
    """

    def __init__(self, setup, tol: float, lidar_poses: Optional[List[tuple]] = None,
                 threads: Optional[Threads] = None, exact_from: Optional[int] = None):
        """
        :param setup: The lidar (scan.SensorSetup).
        :param tol: The bound in meters.
        :param lidar_poses: For several lidars: the pose of every lidar in the frame of the file, else None.
        :param threads: The threads.
        :param exact_from: The intensity from which every value is exact (the configuration), or None.
        """
        self.setup = setup
        self.tables = tables_of(setup, exact_from)
        self.tol = tol
        self.lidar_poses = lidar_poses
        self.threads = threads or Threads(1)
        self.last_tol = tol
        self.last_firing: Optional[np.ndarray] = None
        self.last_sizes = {}
        self.last_flags: List[int] = []

    def encode(self, points: np.ndarray) -> bytes:
        """
        :param points: <np.float32: N, 5>. The sweep in the order of the file.
        :return: The core payload. Raises FastError where the fast core cannot code the sweep.
        """
        count = self.threads.count
        if not self.lidar_poses or len(self.lidar_poses) < 2:
            head = self._placeholders(points) if self.tables.placeholders else b''
            blob, firing = encode_one(points, self.tables, self.tol, count)
            self.last_firing = _from_zero(firing)
            self.last_sizes = {'fast_core': len(blob) + len(head)}
            self.last_flags = [0]
            return head + blob
        num = self.tables.num
        lidar = points[:, 4].astype(np.int64) // num
        if lidar.min(initial=0) < 0 or lidar.max(initial=0) >= len(self.lidar_poses):
            raise FastError('spindle-fast: a laser index outside the lidars of the file')
        start = np.flatnonzero(np.r_[True, lidar[1:] != lidar[:-1]]) if len(lidar) else np.zeros(0, dtype=np.int64)
        runs = packing.pack([np.float64(self.tol).tobytes(), _ints(lidar[start]),
                             _ints(np.diff(np.r_[start, len(lidar)]))])
        blobs, firing = [runs], np.zeros(len(points), dtype=np.int64)
        # One quantizer of the intensity for all lidars: the rule holds for the sweep, not only for every lidar.
        quant = quantizer_for(points[:, 3], self.tables)
        for k, (rot, trans) in enumerate(self.lidar_poses):
            mask = lidar == k
            local = points[mask].astype(np.float64)
            local[:, :3] = (local[:, :3] - np.asarray(trans, dtype=np.float64)) @ np.asarray(rot, dtype=np.float64)
            local[:, 4] -= k * num
            local = local.astype(np.float32)
            # The points in the frame of the lidar are rounded to float32, and the decoder rotates them back and rounds
            # them again: a slightly smaller bound covers both roundings (MULTI_MARGIN).
            blob, f = encode_one(local, self.tables, self.tol * MULTI_MARGIN, count, quant)
            blobs.append(blob)
            firing[mask] = _from_zero(f)
        self.last_firing = firing
        self.last_sizes = {'fast_core': sum(len(b) for b in blobs[1:]), 'fast_runs': len(runs)}
        self.last_flags = [0] * len(self.lidar_poses)
        return packing.pack(blobs)

    def decode(self, core: bytes) -> np.ndarray:
        """
        :param core: The core payload of encode().
        :return: <np.float32: N, 5>. The points in the order of the file. Their firings are in self.last_firing.
        """
        count = self.threads.count
        if not self.lidar_poses or len(self.lidar_poses) < 2:
            coef = None
            if self.tables.placeholders:
                if len(core) < 80:
                    raise FastError('spindle-fast: a damaged payload')
                head = np.frombuffer(core[:80], dtype=np.float64)
                coef, near_from, core = head[:9].reshape(3, 3), head[9], core[80:]
            points, firing = decode_one(core, self.tables, count)
            if coef is not None:
                near = self._distance(points) < near_from
                firing_index = np.flatnonzero(near) // PLACEHOLDER_LASERS
                sensor = spindle.direction.origins(coef, len(points) // PLACEHOLDER_LASERS + 1)
                points[near, :3] = sensor[firing_index].astype(np.float32)
            self.last_tol = self._tol_of(core)
            self.last_firing = _from_zero(firing)
            self.last_flags = [0]
            return points
        _, blobs = packing.unpack(core)
        if len(blobs) != len(self.lidar_poses) + 1:
            raise FastError('spindle-fast: a damaged payload')
        _, runs = packing.unpack(blobs[0])
        if len(runs) != 3 or len(runs[0]) != 8:
            raise FastError('spindle-fast: a damaged payload')
        self.last_tol = float(np.frombuffer(runs[0], dtype=np.float64)[0])
        ids, lengths = packing.decode_ints(runs[1]), packing.decode_ints(runs[2])
        if len(ids) != len(lengths) or (len(ids) and (ids.min() < 0 or ids.max() >= len(self.lidar_poses)
                                                      or lengths.min() < 0)):
            raise FastError('spindle-fast: a damaged payload')
        seq = np.repeat(ids, lengths)
        num = self.tables.num
        points = np.empty((len(seq), 5), dtype=np.float32)
        firing = np.zeros(len(seq), dtype=np.int64)
        for k, (rot, trans) in enumerate(self.lidar_poses):
            p, f = decode_one(blobs[k + 1], self.tables, count)
            mask = seq == k
            if len(p) != int(mask.sum()):
                raise FastError('spindle-fast: a damaged payload')
            points[mask, :3] = p[:, :3].astype(np.float64) @ np.asarray(rot, dtype=np.float64).T + np.asarray(trans)
            points[mask, 3] = p[:, 3]
            points[mask, 4] = p[:, 4] + k * num
            firing[mask] = _from_zero(f)
        self.last_firing = firing
        self.last_flags = [0] * len(self.lidar_poses)
        return points

    def _distance(self, points: np.ndarray) -> np.ndarray:
        """ <np.float64: N>. The distance of every point to the origin of its laser. """
        origin = self.tables.origin.reshape(-1, 3)[points[:, 4].astype(np.int64)]
        return np.linalg.norm(points[:, :3].astype(np.float64) - origin, axis=1)

    def _placeholders(self, points: np.ndarray) -> bytes:
        """
        A grid with placeholders (nuScenes: a missing return is a point at the sensor position of its firing). The
        core codes them as points near the sensor. The decoder moves every point nearer to the origin of its laser than
        a distance halfway between the farthest placeholder and the nearest real point to the trajectory of the sensor
        that codec.real_cells() fits to the grid. So the placeholders of the decoded grid are those of the sweep, and
        api.decode() removes them as it does for Spindle.
        :param points: <np.float32: N, 5>. The grid.
        :return: The coefficients of the trajectory and that distance (10 float64). Raises FastError where the
                 placeholders are not clearly nearer than all real points.
        """
        placeholder = ~spindle.real_cells(points)
        coef = np.zeros(9)
        if not placeholder.any():
            return np.r_[coef, 0.0].tobytes()
        dist = self._distance(points)
        far = float(dist[placeholder].max())
        near = float(dist[~placeholder].min()) if (~placeholder).any() else far + 1.0
        # Every decoded point is within the bound of its original, so its distance changes by at most the bound.
        if near - far <= 2 * self.tol + 2e-3:
            raise FastError('spindle-fast: a point too close to the sensor to tell from a placeholder')
        if len(points) % PLACEHOLDER_LASERS == 0:
            from .kernels_encode import fit_origins
            grid = np.ascontiguousarray(points[:, :3], dtype=np.float32).reshape(-1, PLACEHOLDER_LASERS, 3)
            coef = np.asarray(fit_origins(grid), dtype=np.float64).ravel()
        return np.r_[coef, (far + near) / 2].tobytes()

    @staticmethod
    def _tol_of(blob: bytes) -> float:
        """ The bound of a stream of the fast core (its header). """
        return float(np.frombuffer(blob, dtype=np.float64, count=1, offset=20)[0])


def _ints(values: np.ndarray) -> bytes:
    """ packing.encode_ints() with a faster level of Zstandard (the same format, packing.decode_ints() reads it). """
    dtype = packing.smallest_int_type(values)
    return bytes([dtype.itemsize]) + packing.zstd_compress(values.astype(dtype).tobytes(), level=3)
