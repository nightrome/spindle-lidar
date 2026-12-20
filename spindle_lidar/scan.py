# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The codec of a sweep of a spinning lidar (ScanCoder), and of a car with several lidars of the same model
(MultiLidarCoder).

The pipeline, step by step:
1. The points of a sweep form a grid of firings x lasers. Cells without a point have no return.
2. The sensor position of every firing, see below.
3. The range of every point is quantized with a step of 2 b_r, so that it moves the point by at most b_r.
4. The direction model: the elevation and azimuth offset of every laser (the laser table), the azimuth of every firing
   on a grid of 0.01 degrees, and the tilt of the spin axis. The laser table is stored as the nearest of the tables of
   the dataset plus differences, the firing azimuths with the speed of the motor.
5. The corrections of the elevation and the azimuth, quantized with steps that move the point by at most b_t.
6. The points that are still too far off are stored on a Cartesian grid.
7. The range and the mask of the grid (previous return of the same laser as prediction, activity of the neighbours as
   context), the corrections (size of the range as context) and the levels of the intensity (two mixed models) are
   coded with an adaptive binary arithmetic coder (entropy.py).

A lidar and its dataset are described by a SensorSetup:
- The number of lasers L. The contexts that depend on the laser (the laser group of the mask, the laser of the
  intensity model) are scaled to L, so that they fit their tables.
- The laser tables, the order of the lasers by elevation (the rows of the grid) and the histogram of the intensity.
  These fixed per-dataset tables come from a few other sweeps of the same dataset.
- A vertical offset per laser, where the lasers do not share one origin (the HDL-64E of KITTI is about 0.2 m above the
  origin of its frame).
- The grid. nuScenes stores it (32 points per firing, a missing return at the sensor position). Other datasets only
  store the points. The firing of a point is then found from its azimuth, see build_grid(), or taken from the
  organized cloud (KITScenes).
- The sensor position. nuScenes stores it in the missing returns, and a quadratic trajectory is fitted to them, see
  fit_origins(). Where a dataset compensates the motion of the car, the trajectory is fitted to the points, see
  fit_motion(). Otherwise the position is 0 (the origin of the frame of the lidar).
- The order of the points. The decoder writes the points in a canonical order of the file layout: firing by firing
  (a fixed order of the lasers within a firing), in the order of the firing times, laser by laser, or by the decoded
  azimuth. Where the file does not follow it, the true order is coded as exceptions, see code_order(). The bits of the
  order are reported separately.
- The intensity: 8 levels, but the encoder checks the rank correlation on the sweep and uses 16 levels where 8 give
  less than MIN_RHO (the number of levels is one byte of the payload).
"""

import struct
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit

from .packing import pack
from .entropy import (INT_SIZE, MAX_EXP, PROB_INIT, dec_bit, dec_init, dec_int, decode_ints_ctx, enc_bit,
                                          enc_finish, enc_init, enc_int, encode_ints_ctx)
from .packing import decode_ints, encode_ints
from .direction import (ANGLE_RES, FIRING_RES, MARGIN, DirectionModel, angle_steps, fit_origins,
                                         origins, range_contexts, split_budget, wrap)
NO_TABLE = 65535  # A firing without a laser table.
from . import choices
from . import mixing
from . import kernels_decode as kernels
from .kernels_encode import average_ranks, direction_fit


MASK_CONTEXTS = 16
RANGE_CONTEXTS = 256
INTENSITY_CONTEXTS = 512
LEARNING_SHIFT = 9
RADIAL_SHARE = 0.85          # The share of the range in the error budget, see split_budget().
LASER_LAYOUT_KEY = 1e7       # The order key of a laser in the laser by laser layout: rank x this + firing.
MIN_RHO = 0.985              # The encoder uses 16 intensity levels where 8 give a smaller rank correlation.


def check_range_steps(qr: np.ndarray, step: float) -> None:
    """
    The integer coder of the ranges has contexts for numbers of up to MAX_EXP bits (entropy.py). A bound that is tiny
    against the range makes the quantized ranges, and the residuals between them, larger: the compiled coder would then
    write beyond its tables (and end the process) instead of failing.
    :param qr: <np.int64: ...>. The quantized ranges.
    :param step: The quantization step of the range in meters (2 * b_r).
    :raises ValueError: If a residual of ranges can need more than MAX_EXP bits.
    """
    if qr.size and 2 * int(qr.max()) >= 1 << MAX_EXP:
        raise ValueError('The bound is too small for the range of the sweep: a range of {:.1f} m has {} steps of '
                         '{:.2g} m, more than the {} that the range coder takes'.format(
                             float(qr.max()) * step, int(qr.max()), step, (1 << MAX_EXP) // 2))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """
    The Spearman rank correlation of two arrays. The ranks are those of scipy.stats.rankdata() (ties get their average
    rank), counted instead of sorted (kernels_encode.average_ranks()).
    :param a: <np.ndarray: N>. The first values.
    :param b: <np.ndarray: N>. The second values.
    :return: The rank correlation.
    """
    ra, rb = average_ranks(a), average_ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 1.0 if np.array_equal(ra, rb) else 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


@dataclass
class SensorSetup:
    """
    What the codec needs to know about a lidar and its files, besides the payload: the fixed per-dataset tables.
    All per-laser arrays are indexed by the row of the grid (the lasers sorted by elevation).
    """
    name: str
    ring_of_row: np.ndarray                  # <np.int64: L>. The laser index (ring) stored in the file of every row.
    laser_tables: np.ndarray                 # <np.int64: T, 2 L>. Laser tables (elevations, then azimuth offsets).
    order_key: np.ndarray                    # <np.float64: L>. Order key of every laser, see canonical_order().
    histogram: np.ndarray                    # <np.float64: 256>. Histogram of the intensity.
    vertical_offset: np.ndarray              # <np.float64: L>. Height of every laser above the origin, in meters.
    intensity_levels: int = 8
    placeholders: bool = False               # nuScenes: the grid is stored, missing returns at the sensor position.
    grid_divisor: int = 1                    # Firings per median step between the points of a laser, see build_grid().
    sort_azimuth: bool = False               # Whether the file order of a laser can go against the turn.
    order_mode: str = 'key'                  # 'key', 'azimuth' or 'sequence', see canonical_order() and build_grid().
    fit_motion: bool = False                 # Fit the sensor position of every firing to the points, see fit_motion().
    elevation_wave: Optional[np.ndarray] = None  # <L, 4>. Elevation of every laser over the azimuth, see wave().
    extra: Dict = field(default_factory=dict)

    @property
    def num_lasers(self) -> int:
        return len(self.ring_of_row)

    def save(self, path: str) -> None:
        """ Store the tables as a compressed npz file. """
        np.savez_compressed(path, ring_of_row=self.ring_of_row, laser_tables=self.laser_tables.astype(np.int32),
                            order_key=self.order_key, histogram=self.histogram.astype(np.int64),
                            vertical_offset=self.vertical_offset.astype(np.float32),
                            intensity_levels=self.intensity_levels, placeholders=self.placeholders,
                            grid_divisor=self.grid_divisor, sort_azimuth=self.sort_azimuth, order_mode=self.order_mode,
                            fit_motion=self.fit_motion, elevation_wave=self.wave_table())

    def wave_table(self) -> np.ndarray:
        """ The elevation wave of every laser, zeros if there is none. """
        return self.elevation_wave if self.elevation_wave is not None else np.zeros((self.num_lasers, 4))


class HistogramQuantizer:
    """
    A rank preserving quantization of the intensity: a monotone map from the intensity (0 to 255) to levels of (almost)
    equal probability under the histogram of the dataset.
    """
    def __init__(self, histogram: np.ndarray, levels: int):
        """
        :param histogram: <np.float64: 256>. The histogram of the intensity of the dataset.
        :param levels: The number of levels.
        """
        total = histogram.sum()
        middle = (np.cumsum(histogram) - histogram / 2) / total
        self.index_of_value = np.minimum((middle * levels).astype(np.int64), levels - 1)
        self.value_of_index = np.zeros(levels, dtype=np.float32)
        values = np.arange(256)
        for level in range(levels):
            mass = histogram * (self.index_of_value == level)
            self.value_of_index[level] = np.round((mass * values).sum() / mass.sum()) if mass.sum() > 0 \
                else (self.value_of_index[level - 1] if level > 0 else 0)

    def indices(self, intensity: np.ndarray) -> np.ndarray:
        return self.index_of_value[np.clip(np.round(intensity), 0, 255).astype(np.int64)]

    def values(self, indices: np.ndarray) -> np.ndarray:
        return self.value_of_index[indices]


# ---------------------------------------------------------------------------------------------------------------------
# Step 1: the grid.
# ---------------------------------------------------------------------------------------------------------------------

def _by_row(rows: np.ndarray) -> tuple:
    """
    The points by row: np.argsort(rows, kind='stable'), the rows present and where each starts in that order (as
    np.unique(rows[order], return_index=True)). Counted instead of sorted, as the rows are small integers. The arrays
    are the same.
    :param rows: <np.int64: N>. The row of every point.
    :return: (<np.int64: N> the order, <np.int64: R> the rows present, increasing, <np.int64: R> the start of each).
    """
    if len(rows) == 0 or rows.dtype.kind not in 'iu' or rows.min() < 0 or rows.max() >= (1 << 20):
        order = np.argsort(rows, kind='stable')
        present, starts = np.unique(rows[order], return_index=True)
        return order, present, starts
    from .kernels_encode import stable_order
    counts = np.bincount(rows)
    order = stable_order(np.ascontiguousarray(rows, dtype=np.int64), len(counts))
    present = np.flatnonzero(counts)
    return order, present, (np.cumsum(counts) - counts)[present]


def scan_angle(xyz: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """
    The angle of every point along the turn of the sensor, unwrapped along the points of each laser in the order of the
    file, in radians. The turns of all lasers are aligned: the first point of every laser lies within half a turn of the
    median of the first points.
    :param xyz: <np.float64: N, 3>. The points in the order of the file.
    :param rows: <np.int64: N>. The row (laser) of every point.
    :return: <np.float64: N>. The angle, increasing in the direction of the turn.
    """
    az = np.arctan2(xyz[:, 1], xyz[:, 0])
    u = np.zeros(len(xyz))
    # The points of every laser in the order of the file, np.flatnonzero(rows == j) for every laser j in increasing
    # order, by counting.
    by_row, _, starts = _by_row(rows)
    members = np.split(by_row, starts[1:]) if len(rows) else []
    if len(rows):
        # np.unwrap(az[m]) into u[m] for every laser, compiled with the same arithmetic.
        from .kernels_encode import unwrap_groups
        unwrap_groups(np.ascontiguousarray(az), by_row, np.r_[starts, len(rows)].astype(np.int64), u)
    # Without two points of one laser the direction of the turn is unknown: counted as positive.
    steps = [np.diff(u[m]) for m in members if len(m) > 1]
    direction = 1.0 if not steps or np.median(np.concatenate(steps)) >= 0 else -1.0
    u *= direction
    firsts = np.array([u[m[0]] for m in members])
    ref = np.arctan2(np.median(np.sin(firsts)), np.median(np.cos(firsts)))
    for m, first in zip(members, firsts):
        u[m] -= 2 * np.pi * np.round((first - ref) / (2 * np.pi))
    return u


@njit(cache=True, nogil=True)
def sequence_firings(rows, keys, num_rows):
    """
    The firings of a file that is stored firing by firing in the firing sequence of the sensor: a new firing starts
    where the position in the firing sequence goes back, or where a laser comes a second time.
    :param rows: <np.int64: N>. The row of every point, in the order of the file.
    :param keys: <np.float64: N>. The position of the laser of every point in the firing sequence (0 to 1).
    :param num_rows: The number of rows.
    :return: <np.int64: N>. The firing of every point, counting from 0 without gaps.
    """
    firing = np.zeros(len(rows), dtype=np.int64)
    seen = np.full(num_rows, -1, dtype=np.int64)
    f = 0
    for i in range(len(rows)):
        if i > 0 and (keys[i] < keys[i - 1] or seen[rows[i]] == f):
            f += 1
        seen[rows[i]] = f
        firing[i] = f
    return firing


def _group_medians(values: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """
    kernels.group_medians(), with a selection instead of a sort in every group where that gives the same medians:
    without NaN and zeros (the sign of a zero in the middle would depend on the order of the sort).
    :param values: <np.float64: N>. The values, group after group.
    :param bounds: <np.int64: G + 1>. Where every group starts, and the end.
    :return: <np.float64: G>. The medians.
    """
    values = np.ascontiguousarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or (values == 0).any():
        return kernels.group_medians(values, bounds)
    from .kernels_encode import group_medians
    return group_medians(values, np.ascontiguousarray(bounds, dtype=np.int64))


def firing_gaps(firing: np.ndarray, u: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """
    Firings without any point leave no trace in the order of the file. They are found from the azimuth: the azimuth of
    every firing is the median of the azimuths of its points minus the offset of their lasers, and where the azimuth
    runs ahead of the count of the firings by n usual steps (as a running median over 51 firings), n firings are
    missing.
    :param firing: <np.int64: N>. The firing of every point, without gaps.
    :param u: <np.float64: N>. The angle of every point along the turn, see scan_angle().
    :param rows: <np.int64: N>. The row of every point.
    :return: <np.int64: N>. The firing of every point, with the gaps.
    """
    num = int(firing.max()) + 1
    order = np.argsort(firing, kind='stable')
    bounds = np.searchsorted(firing[order], np.arange(num + 1))
    offset = np.zeros(int(rows.max()) + 1)
    # np.argsort(rows, kind='stable') and the start of every row in it, by counting.
    by_row, _, _ = _by_row(rows)
    row_bounds = np.r_[0, np.cumsum(np.bincount(rows, minlength=len(offset)))].astype(np.int64)
    angle = np.zeros(num)
    for _ in range(2):
        v = u - offset[rows]
        angle = _group_medians(v[order], bounds)
        rel = u - angle[firing]
        offset = np.nan_to_num(_group_medians(rel[by_row], row_bounds), nan=0.0)
    step = np.diff(angle)
    usual = np.median(step[step > 0])
    # The azimuth of a single firing is noisy (few points, motion compensation), so the number of empty firings before
    # every firing is the running median of how far the azimuth is ahead of the count, never decreasing.
    ahead = (angle - angle[0]) / usual - np.arange(num)
    window = 51
    padded = np.pad(ahead, window // 2, mode='edge')
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
    gaps = np.maximum.accumulate(np.round(smooth))
    gaps = np.maximum(gaps - gaps[0], 0).astype(np.int64)
    return (np.arange(num) + gaps)[firing]


def check_grid(num_firings: int, num_lasers: int, num_points: int) -> None:
    """
    Stop before a firing grid far larger than the sweep is allocated: the laser index or the order of the points does
    not fit the configuration (e.g. a sweep stored firing by firing for a lidar stored laser by laser). The sweep is
    then stored as it is (SpindleCodec.encode()).
    :param num_firings: The firings of the grid.
    :param num_lasers: The lasers of the grid.
    :param num_points: The points of the sweep.
    """
    if num_firings * num_lasers > 64 * num_points + (1 << 22):
        raise ValueError('{} firings x {} lasers for {} points: the sweep does not fit the configuration'
                         .format(num_firings, num_lasers, num_points))


def build_grid(xyz: np.ndarray, rows: np.ndarray, column: Optional[np.ndarray] = None,
               divisor: int = 1, sort_azimuth: bool = False,
               sequence_key: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
    """
    The firing of every point. An organized cloud stores it (the column). Otherwise it is found from the azimuth: the
    firing step is the median step between neighbouring points of a laser, every laser gets its own phase on that grid
    (the lasers of a firing do not all fire at the same azimuth), and the firings of the points of a laser are made
    strictly increasing (in the order of the file, or of the turn), so that no two points share a cell. Where this is
    off, the azimuth correction of step 5 absorbs it. That costs bits, but never breaks the error bound.
    :param xyz: <np.float64: N, 3>. The points in the order of the file.
    :param rows: <np.int64: N>. The row (laser) of every point.
    :param column: <np.int64: N>. The column of every point in an organized cloud, or None.
    :param divisor: The firing step is the median step divided by this (KITTI: 2, as a laser of its HDL-64E puts about
                    one point in seven half a step after the previous one).
    :param sort_azimuth: Whether the firings of a laser increase in the order of the turn (for files whose order of
                         the points of a laser sometimes goes against the turn, ZOD), or in the order of the file.
    :param sequence_key: <np.float64: L>. The position of every row in the firing sequence of the sensor, for files
                         stored in that sequence (ZOD, Argoverse 2): the firings are then read from the order of the
                         file, see sequence_firings() and firing_gaps().
    :return: (<np.int64: N> the firing of every point, the number of firings K).
    """
    if column is not None:
        k = column.astype(np.int64)
    elif sequence_key is not None:
        k = sequence_firings(rows, sequence_key[rows], len(sequence_key))
        k = firing_gaps(k, scan_angle(xyz, rows), rows)
    else:
        u = scan_angle(xyz, rows)
        # The points of every laser in the order of the file: np.flatnonzero(rows == j), by counting.
        by_row, lasers, starts = _by_row(rows)
        of_laser = dict(zip(lasers.tolist(), np.split(by_row, starts[1:])))
        steps = np.concatenate([np.diff(u[of_laser[j]]) for j in lasers.tolist() if len(of_laser[j]) > 1])
        step = np.median(steps[steps > 0]) / divisor
        k = np.zeros(len(xyz), dtype=np.int64)
        u0 = u.min()
        for j in lasers.tolist():
            m = of_laser[j]
            if sort_azimuth:
                m = m[np.argsort(u[m], kind='stable')]
            frac = 2 * np.pi * ((u[m] - u0) / step % 1.0)
            phase = (np.arctan2(np.sin(frac).mean(), np.cos(frac).mean()) / (2 * np.pi)) % 1.0
            kj = np.round((u[m] - u0) / step - phase).astype(np.int64)
            i = np.arange(len(m))
            k[m] = i + np.maximum.accumulate(kj - i)     # Strictly increasing.
    k -= k.min()
    return k, int(k.max()) + 1


def canonical_order(firing: np.ndarray, rows: np.ndarray, order_key: np.ndarray) -> np.ndarray:
    """
    The order in which the decoder writes the points: by firing + key of the laser, then by row. A key between 0 and 1
    by the position of a laser within a firing gives the layout firing by firing, a key in firings the order of the
    firing times (lasers that fire later than the next firing start), and a key of rank x LASER_LAYOUT_KEY the layout
    laser by laser.
    :param firing: <np.int64: M>. The firing of every point.
    :param rows: <np.int64: M>. The row of every point.
    :param order_key: <np.float64: L>. The key of every row.
    :return: <np.int64: M>. The indices of the points in the canonical order.
    """
    return np.lexsort((rows, firing + order_key[rows]))


@njit(cache=True, nogil=True)
def code_order_groups(positions, group, decode, state, buf):
    """
    Code the order of the points as exceptions to the canonical order, like code_order(), for the order of the firing
    sequence. Points of the canonical order that fire at the same time (the same firing and slot) form a group. The
    file stores a group in any order. The context of a value is the number of points of its group that are not written
    yet (for a group of k points in random order this costs about log2(k!) bits).
    :param positions: <np.int64: N>. The position in the canonical order of every point of the file. Filled in when
                      decoding.
    :param group: <np.int64: N>. The group of every position of the canonical order (0, 1, ...).
    :param decode: Whether we decode.
    :param state: The state of the range coder.
    :param buf: The output buffer (encoding) or the input bytes (decoding).
    """
    n = len(positions)
    tree = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        tree[i] = i & (-i)
    left = np.zeros(group[-1] + 2 if n > 0 else 1, dtype=np.int64)
    for i in range(n):
        left[group[i]] += 1
    top = 1
    while top * 2 <= n:
        top *= 2
    probs = np.full((17, INT_SIZE), PROB_INIT, dtype=np.uint16)
    for i in range(n):
        # The first unwritten point of the canonical order and what is left of its group.
        first, rest, step = 0, 1, top
        while step > 0:
            if first + step <= n and tree[first + step] < rest:
                first += step
                rest -= tree[first]
            step //= 2
        ctx = min(left[group[first]], 17) - 1
        if decode:
            skip = dec_int(state, buf, probs, ctx, False)
            pos, rest, step = 0, skip + 1, top
            while step > 0:
                if pos + step <= n and tree[pos + step] < rest:
                    pos += step
                    rest -= tree[pos]
                step //= 2
            positions[i] = pos
        else:
            pos = positions[i]
            skip = 0
            x = pos
            while x > 0:
                skip += tree[x]
                x -= x & (-x)
            enc_int(state, buf, probs, ctx, skip, False)
        x = pos + 1
        while x <= n:
            tree[x] -= 1
            x += x & (-x)
        left[group[pos]] -= 1


def tie_groups(sorted_keys: np.ndarray) -> np.ndarray:
    """ The group of every position of a sorted array: equal keys form a group. """
    return np.r_[0, np.cumsum(np.diff(sorted_keys) != 0)].astype(np.int64)


def encode_positions(canon: np.ndarray, groups: Optional[np.ndarray]) -> bytes:
    """
    The order of the file as exceptions to a canonical order: one byte if they agree.
    :param canon: <np.int64: N>. The indices of the points of the file in the canonical order.
    :param groups: <np.int64: N>. The tie group of every canonical position (code_order_groups), or None (code_order).
    :return: The bytes.
    """
    if np.array_equal(canon, np.arange(len(canon))):
        return b'\x00'
    positions = np.empty(len(canon), dtype=np.int64)
    positions[canon] = np.arange(len(canon))
    state, out = enc_init(64 + 8 * len(canon))
    kernels.order_skips(positions, groups if groups is not None else np.zeros(1, dtype=np.int64), groups is not None,
                     False, state, out)
    return b'\x01' + enc_finish(state, out).tobytes()


def decode_positions(blob: bytes, n: int, groups: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """ Invert encode_positions(): the canonical position of every point of the file, or None if they agree. """
    if blob[:1] == b'\x00':
        return None
    data = np.frombuffer(blob[1:], dtype=np.uint8).copy()
    positions = np.zeros(n, dtype=np.int64)
    kernels.order_skips(positions, groups if groups is not None else np.zeros(1, dtype=np.int64), groups is not None,
                     True, dec_init(data), data)
    return positions


# One turn in steps of ANGLE_RES, for the key of azimuth_order().
AZIMUTH_TURN = int(round(2 * np.pi / ANGLE_RES))


def azimuth_key(firing: np.ndarray, rows: np.ndarray, model: DirectionModel) -> np.ndarray:
    """
    The coded azimuth of the direction of every point, in steps of ANGLE_RES: the azimuth of its firing plus the azimuth
    offset of its laser. It is computed from the integers of the direction model and its float32 firing offset only,
    with exact float64 operations (no sine or arctangent), so the encoder and the decoder get the very same integers.
    :param firing: <np.int64: M>. The firing of every point.
    :param rows: <np.int64: M>. The row of every point.
    :param model: The direction model as the decoder reads it (model_from_bytes()).
    :return: <np.int64: M>. The key of every point.
    """
    offset = np.float64(np.float32(model.firing_offset))
    q_firing = np.asarray(model.q_firing, dtype=np.int64)[firing]
    firing_steps = np.round((q_firing + offset) * (FIRING_RES / ANGLE_RES)).astype(np.int64)
    return firing_steps + np.asarray(model.q_offset, dtype=np.int64)[rows]


def azimuth_order(firing: np.ndarray, rows: np.ndarray, model: DirectionModel, direction: int,
                  start: int) -> np.ndarray:
    """
    The order by the coded azimuth, in the direction of the turn from the start angle, for files that store the points
    sorted by their azimuth (Argoverse 2). Ties by row, then firing.
    The key is the coded azimuth of the direction (azimuth_key()), not the azimuth of the decoded points. The decoded
    points of the encoder (float64) and of the one-pass decoder (float32, computed on the way) differ by a few um, and
    many points share an azimuth up to that (the lasers of a firing of nuScenes). A key from the decoded points would
    put them in another order in the decoder, and the coded exceptions would move the wrong points. Where the file
    follows the true azimuth of the points, the difference is coded as exceptions.
    :param firing: <np.int64: M>. The firing of every point.
    :param rows: <np.int64: M>. The row of every point.
    :param model: The direction model as the decoder reads it (model_from_bytes()).
    :param direction: 1 if the azimuth grows along the file, else -1.
    :param start: The key at which the file starts, in the direction of the turn, see azimuth_key().
    :return: <np.int64: M>. The indices of the points in the canonical order.
    """
    key = (direction * azimuth_key(firing, rows, model) - int(start)) % AZIMUTH_TURN
    return np.lexsort((firing, rows, key))


@njit(cache=True, nogil=True)
def bit_length(x):
    n = 0
    while x > 0:
        n += 1
        x >>= 1
    return n


@njit(cache=True, nogil=True)
def code_order(positions, decode, state, buf):
    """
    Code the order of the points as exceptions to the canonical order. For every point of the file, in turn, the
    decoder expects the first point of the canonical order that has not been written yet. The coded value is how many
    unwritten points of the canonical order it skips (0 where the file follows the canonical order), with the size of
    the previous value as context. A Fenwick tree counts the unwritten points, so a value costs log N steps.
    :param positions: <np.int64: N>. The position in the canonical order of every point of the file. Filled in when
                      decoding.
    :param decode: Whether we decode.
    :param state: The state of the range coder.
    :param buf: The output buffer (encoding) or the input bytes (decoding).
    """
    n = len(positions)
    tree = np.zeros(n + 1, dtype=np.int64)     # Fenwick tree of the unwritten points (1-based).
    for i in range(1, n + 1):
        tree[i] = i & (-i)
    top = 1
    while top * 2 <= n:
        top *= 2
    probs = np.full((8, INT_SIZE), PROB_INIT, dtype=np.uint16)
    ctx = 0
    for i in range(n):
        if decode:
            skip = dec_int(state, buf, probs, ctx, False)
            pos, rest, step = 0, skip + 1, top    # Find the (skip + 1)-th unwritten point.
            while step > 0:
                if pos + step <= n and tree[pos + step] < rest:
                    pos += step
                    rest -= tree[pos]
                step //= 2
            positions[i] = pos
        else:
            pos = positions[i]
            skip = 0                              # The unwritten points before pos.
            x = pos
            while x > 0:
                skip += tree[x]
                x -= x & (-x)
            enc_int(state, buf, probs, ctx, skip, False)
        x = pos + 1
        while x <= n:
            tree[x] -= 1
            x += x & (-x)
        ctx = min(bit_length(skip), 7)


# ---------------------------------------------------------------------------------------------------------------------
# Steps 4 and 7: the direction model and the coders, for L lasers.
# ---------------------------------------------------------------------------------------------------------------------

# spindle-fast: a laser table replaces the fitted lasers where it is within this many steps of ANGLE_RES of each.
SNAP = 50


def fit_direction_model(az: np.ndarray, el: np.ndarray, valid: np.ndarray) -> DirectionModel:
    """
    DirectionModel.fit() for L lasers instead of 32. The loop over the medians is compiled
    (kernels_encode.direction_fit(), the same values as direction_fit_numpy()).
    :param az: <np.float64: K, L>. The azimuth of every cell.
    :param el: <np.float64: K, L>. The elevation of every cell (minus the elevation wave).
    :param valid: <np.bool: K, L>. The cells with a point.
    :return: The model.
    """
    elev, offset, firing = direction_fit(np.ascontiguousarray(az, dtype=np.float64),
                                         np.ascontiguousarray(el, dtype=np.float64),
                                         np.ascontiguousarray(valid, dtype=np.bool_))
    return direction_model_of(az, el, valid, elev, offset, firing)


def fast_direction_model(az: np.ndarray, el: np.ndarray, valid: np.ndarray, tables: np.ndarray,
                         firings: int = 256, sample: int = 20000) -> DirectionModel:
    """
    The direction model of spindle-fast. The elevation and the azimuth offset of every laser are fitted as in
    fit_direction_model(), but on a few evenly spaced firings only, then replaced by the nearest laser table of the
    configuration where that is within SNAP of every laser (its delta to the table then costs nothing). The azimuth of
    every firing follows in one pass (kernels_encode.firing_azimuths()), the tilt of the spin axis from a sample of the
    points. The decoder reads the model as any other (model_to_bytes()).
    :param az: <np.float64: K, L>. The azimuth of every cell.
    :param el: <np.float64: K, L>. The elevation of every cell (minus the elevation wave).
    :param valid: <np.bool: K, L>. The cells with a point.
    :param tables: <np.int64: T, 2 L>. The laser tables of the configuration.
    :param firings: The most firings of the fit of the lasers.
    :param sample: The most points of the fit of the tilt.
    :return: The model.
    """
    num_firings, num_lasers = az.shape
    pick = np.unique(np.linspace(0, num_firings - 1, min(firings, num_firings)).astype(np.int64))
    elev, offset, _ = direction_fit(np.ascontiguousarray(az[pick], dtype=np.float64),
                                    np.ascontiguousarray(el[pick], dtype=np.float64),
                                    np.ascontiguousarray(valid[pick], dtype=np.bool_))
    table = np.concatenate([np.round(elev / ANGLE_RES), np.round(offset / ANGLE_RES)]).astype(np.int64)
    if len(tables):
        near = tables[int(np.argmin(np.abs(tables - table).sum(axis=1)))]
        if np.abs(near - table).max() <= SNAP:
            table = near
    from .kernels_encode import firing_azimuths
    offset = table[num_lasers:] * ANGLE_RES
    firing = firing_azimuths(np.ascontiguousarray(az, dtype=np.float64), np.ascontiguousarray(valid, dtype=np.bool_),
                             np.ascontiguousarray(offset, dtype=np.float64))
    has = np.isfinite(firing)
    if has.any():
        k = np.arange(num_firings)
        firing = np.interp(k, k[has], np.unwrap(firing[has]))
    frac = 2 * np.pi * ((firing / FIRING_RES) % 1.0)
    firing_offset = float(np.float32((np.arctan2(np.sin(frac).mean(), np.cos(frac).mean()) / (2 * np.pi)) % 1.0))
    q_firing = np.round(firing / FIRING_RES - firing_offset).astype(np.int64)
    model = DirectionModel(np.asarray(table[:num_lasers], dtype=np.int64),
                           np.asarray(table[num_lasers:], dtype=np.int64), q_firing, firing_offset,
                           np.zeros(2, dtype=np.float32))
    vk, vj = np.nonzero(valid)
    if len(vk) > sample:
        pick = np.linspace(0, len(vk) - 1, sample).astype(np.int64)
        vk, vj = vk[pick], vj[pick]
    az_pred, el_pred = predict_at(model, vk, vj)
    design = np.stack([np.cos(az_pred), np.sin(az_pred)], axis=1)
    if len(design) >= 2:
        coef, *_ = np.linalg.lstsq(design, el[vk, vj] - el_pred, rcond=None)
        model.tilt = coef.astype(np.float32)
    return model


def direction_fit_numpy(az: np.ndarray, el: np.ndarray, valid: np.ndarray) -> tuple:
    """
    The loop of fit_direction_model() in numpy, a reference for the tests of kernels_encode.direction_fit().
    :param az: <np.float64: K, L>. The azimuth of every cell.
    :param el: <np.float64: K, L>. The elevation of every cell.
    :param valid: <np.bool: K, L>. The cells with a point.
    :return: (<L> elevations, <L> azimuth offsets, <K> firing azimuths).
    """
    num_firings, num_lasers = az.shape
    elev = np.array([np.median(el[valid[:, j], j]) if valid[:, j].any() else 0.0 for j in range(num_lasers)])
    offset = np.zeros(num_lasers)
    firing = np.zeros(num_firings)
    for _ in range(3):
        diff = np.where(valid, wrap(az - offset[None]), np.nan)
        anchor_col = np.argmax(valid, axis=1)
        anchor = diff[np.arange(num_firings), anchor_col]
        rel = wrap(diff - anchor[:, None])
        with np.errstate(all='ignore'):
            firing = wrap(anchor + np.nan_to_num(np.nanmedian(np.where(valid, rel, np.nan), axis=1)))
        rel_laser = np.where(valid, wrap(az - firing[:, None]), np.nan)
        offset = np.array([np.nanmedian(rel_laser[:, j]) if valid[:, j].any() else 0.0 for j in range(num_lasers)])
    return elev, offset, firing


def direction_model_of(az: np.ndarray, el: np.ndarray, valid: np.ndarray, elev: np.ndarray, offset: np.ndarray,
                       firing: np.ndarray) -> DirectionModel:
    """
    The rest of fit_direction_model(): the firings without a point, the quantized model and the tilt of the spin axis.
    :param az: <np.float64: K, L>. The azimuth of every cell.
    :param el: <np.float64: K, L>. The elevation of every cell (minus the elevation wave).
    :param valid: <np.bool: K, L>. The cells with a point.
    :param elev: <L>. The elevation of every laser.
    :param offset: <L>. The azimuth offset of every laser.
    :param firing: <K>. The azimuth of every firing (NaN without a point).
    :return: The model.
    """
    num_firings = az.shape[0]
    has = valid.any(axis=1)
    if has.any():
        k = np.arange(num_firings)
        firing = np.interp(k, k[has], np.unwrap(firing[has]))
    frac = 2 * np.pi * ((firing / FIRING_RES) % 1.0)
    firing_offset = float(np.float32((np.arctan2(np.sin(frac).mean(), np.cos(frac).mean()) / (2 * np.pi)) % 1.0))
    q_firing = np.round(firing / FIRING_RES - firing_offset).astype(np.int64)
    model = DirectionModel(np.round(elev / ANGLE_RES).astype(np.int64), np.round(offset / ANGLE_RES).astype(np.int64),
                           q_firing, firing_offset, np.zeros(2, dtype=np.float32))
    # The prediction only at the cells with a point (the same values as model.predict() there).
    vk, vj = np.nonzero(valid)
    az_pred, el_pred = predict_at(model, vk, vj)
    design = np.stack([np.cos(az_pred), np.sin(az_pred)], axis=1)
    if len(design) >= 2:
        coef, *_ = np.linalg.lstsq(design, el[vk, vj] - el_pred, rcond=None)
        model.tilt = coef.astype(np.float32)
    return model


def predict_at(model: DirectionModel, k: np.ndarray, j: np.ndarray) -> tuple:
    """
    DirectionModel.predict() at some cells only, with the same arithmetic (every value is computed on its own, so the
    values are those of the whole grid).
    :param model: The model.
    :param k: <np.int64: M>. The firing of every cell.
    :param j: <np.int64: M>. The row of every cell.
    :return: (<np.float64: M> predicted azimuth, <np.float64: M> predicted elevation).
    """
    firing = (model.q_firing + model.firing_offset) * FIRING_RES
    az = wrap(firing[k] + (model.q_offset * ANGLE_RES)[j])
    el = (model.q_elev * ANGLE_RES)[j] + 0.0
    if model.tilt.any():
        el = el + float(model.tilt[0]) * np.cos(az) + float(model.tilt[1]) * np.sin(az)
    return az, el


def fit_direction_model_numpy(az: np.ndarray, el: np.ndarray, valid: np.ndarray) -> DirectionModel:
    """ fit_direction_model() all in numpy on the whole grid, a reference for the tests. """
    elev, offset, firing = direction_fit_numpy(az, el, valid)
    num_firings = az.shape[0]
    has = valid.any(axis=1)
    if has.any():
        k = np.arange(num_firings)
        firing = np.interp(k, k[has], np.unwrap(firing[has]))
    frac = 2 * np.pi * ((firing / FIRING_RES) % 1.0)
    firing_offset = float(np.float32((np.arctan2(np.sin(frac).mean(), np.cos(frac).mean()) / (2 * np.pi)) % 1.0))
    q_firing = np.round(firing / FIRING_RES - firing_offset).astype(np.int64)
    model = DirectionModel(np.round(elev / ANGLE_RES).astype(np.int64), np.round(offset / ANGLE_RES).astype(np.int64),
                           q_firing, firing_offset, np.zeros(2, dtype=np.float32))
    az_pred, el_pred = model.predict()
    design = np.stack([np.cos(az_pred[valid]), np.sin(az_pred[valid])], axis=1)
    if len(design) >= 2:
        coef, *_ = np.linalg.lstsq(design, (el - el_pred)[valid], rcond=None)
        model.tilt = coef.astype(np.float32)
    return model


def fit_motion(grid: np.ndarray, present: np.ndarray, offsets: np.ndarray, iterations: int = 4,
               sample: int = 30000) -> np.ndarray:
    """
    The sensor position of every firing, o_k = c0 + c1 k + c2 k^2 as in fit_origins(), fitted to the points instead of
    to the missing returns (which only nuScenes stores). Where a dataset compensates the motion of the car, the points
    of a firing are seen from where the sensor was at that firing, not from the origin, and their directions only follow
    the laser table from there. We alternate between the direction model and a Gauss-Newton step of the 9 coefficients
    that makes the corrections of the elevation and the azimuth (in meters) small, with robust (Huber) weights.
    The angles are computed at the cells with a point only, and the direction model is evaluated at the sampled points
    only. This is the same arithmetic as fit_motion_numpy() on fewer values, so the coefficients are the same.
    :param grid: <np.float32: K, L, 3>. The points of the grid.
    :param present: <bool: K, L>. The cells with a point.
    :param offsets: <np.float64: L, 3>. The offset of every laser.
    :param iterations: The number of Gauss-Newton steps.
    :param sample: The number of points of a step.
    :return: <np.float64: 3, 3>. The coefficients c0, c1, c2 (rows) for x, y, z (columns).
    """
    num_firings = grid.shape[0]
    pk, pj = np.nonzero(present)
    pick = np.random.default_rng(0).permutation(len(pk))[:sample]
    kk, jj = pk[pick], pj[pick]
    t = kk / max(num_firings - 1, 1)
    from .kernels_encode import polar_parts
    grid32 = np.ascontiguousarray(grid, dtype=np.float32)
    az, el = np.zeros(present.shape), np.zeros(present.shape)
    valid = np.zeros(present.shape, dtype=bool)
    scaled = np.zeros((3, 3))                 # The coefficients for t = k / (K - 1), better conditioned.
    for _ in range(iterations):
        coef = scaled / np.array([1.0, max(num_firings - 1, 1), max(num_firings - 1, 1) ** 2])[:, None]
        # The vectors and their lengths in one compiled pass, the values of
        # grid[pk, pj].astype(np.float64) - (origins(coef)[pk] + offsets[pj]) and of np.linalg.norm().
        v, v_xy, v_len = polar_parts(grid32, pk, pj, origins(coef, num_firings),
                                     np.ascontiguousarray(offsets, dtype=np.float64))
        az_p = np.arctan2(v[:, 1], v[:, 0])
        el_p = np.arctan2(v[:, 2], v_xy)
        az[pk, pj], el[pk, pj] = az_p, el_p
        valid[pk, pj] = v_len > 0.5
        az_pred, el_pred = predict_at(fit_direction_model(az, el, valid), kk, jj)
        w = v[pick]
        rho = np.hypot(w[:, 0], w[:, 1])
        r = v_len[pick]
        res = np.r_[(el_p[pick] - el_pred) * r, wrap(az_p[pick] - az_pred) * rho]
        # Derivatives of the residuals by the sensor position (minus those by the point).
        d_el = -np.stack([-w[:, 2] * w[:, 0] / (r * rho), -w[:, 2] * w[:, 1] / (r * rho), rho / r], axis=1)
        d_az = -np.stack([-w[:, 1] / rho, w[:, 0] / rho, np.zeros(len(w))], axis=1)
        basis = np.stack([np.ones_like(t), t, t * t], axis=1)
        jac = np.r_[(d_el[:, None, :] * basis[:, :, None]).reshape(len(w), 9),
                    (d_az[:, None, :] * basis[:, :, None]).reshape(len(w), 9)]
        weight = np.minimum(1.0, 0.05 / np.maximum(np.abs(res), 1e-9))
        lhs = jac.T @ (jac * weight[:, None]) + 1e-6 * np.eye(9)
        step = np.linalg.solve(lhs, -jac.T @ (weight * res))
        scaled = scaled + step.reshape(3, 3)
    return scaled / np.array([1.0, max(num_firings - 1, 1), max(num_firings - 1, 1) ** 2])[:, None]


def fit_motion_numpy(grid: np.ndarray, present: np.ndarray, offsets: np.ndarray, iterations: int = 4,
                     sample: int = 30000) -> np.ndarray:
    """
    fit_motion() all in numpy on the whole grid, a reference for the tests.
    :param grid: <np.float32: K, L, 3>. The points of the grid.
    :param present: <bool: K, L>. The cells with a point.
    :param offsets: <np.float64: L, 3>. The offset of every laser.
    :param iterations: The number of Gauss-Newton steps.
    :param sample: The number of points of a step.
    :return: <np.float64: 3, 3>. The coefficients c0, c1, c2 (rows) for x, y, z (columns).
    """
    num_firings = grid.shape[0]
    kk, jj = np.nonzero(present)
    pick = np.random.default_rng(0).permutation(len(kk))[:sample]
    kk, jj = kk[pick], jj[pick]
    t = kk / max(num_firings - 1, 1)
    scaled = np.zeros((3, 3))                 # The coefficients for t = k / (K - 1), better conditioned.
    for _ in range(iterations):
        coef = scaled / np.array([1.0, max(num_firings - 1, 1), max(num_firings - 1, 1) ** 2])[:, None]
        o = origins(coef, num_firings)[:, None, :] + offsets[None]
        v = grid.astype(np.float64) - o
        az = np.arctan2(v[..., 1], v[..., 0])
        el = np.arctan2(v[..., 2], np.linalg.norm(v[..., :2], axis=2))
        valid = present & (np.linalg.norm(v, axis=2) > 0.5)
        az_pred, el_pred = fit_direction_model_numpy(az, el, valid).predict()
        w = v[kk, jj]
        rho = np.hypot(w[:, 0], w[:, 1])
        r = np.linalg.norm(w, axis=1)
        res = np.r_[(el[kk, jj] - el_pred[kk, jj]) * r, wrap(az[kk, jj] - az_pred[kk, jj]) * rho]
        # Derivatives of the residuals by the sensor position (minus those by the point).
        d_el = -np.stack([-w[:, 2] * w[:, 0] / (r * rho), -w[:, 2] * w[:, 1] / (r * rho), rho / r], axis=1)
        d_az = -np.stack([-w[:, 1] / rho, w[:, 0] / rho, np.zeros(len(w))], axis=1)
        basis = np.stack([np.ones_like(t), t, t * t], axis=1)
        jac = np.r_[(d_el[:, None, :] * basis[:, :, None]).reshape(len(w), 9),
                    (d_az[:, None, :] * basis[:, :, None]).reshape(len(w), 9)]
        weight = np.minimum(1.0, 0.05 / np.maximum(np.abs(res), 1e-9))
        lhs = jac.T @ (jac * weight[:, None]) + 1e-6 * np.eye(9)
        step = np.linalg.solve(lhs, -jac.T @ (weight * res))
        scaled = scaled + step.reshape(3, 3)
    return scaled / np.array([1.0, max(num_firings - 1, 1), max(num_firings - 1, 1) ** 2])[:, None]


def model_to_bytes(model: DirectionModel, tables: np.ndarray) -> List[bytes]:
    """
    Serialize the direction model in three blobs: the laser table as the index of the nearest table of the dataset plus
    differences, then the firing offset, the tilt and the first two firing azimuths, then the residuals of the other
    firing azimuths, predicted from the speed of the motor (kernels.firing_residuals()).
    :param model: The direction model.
    :param tables: <np.int64: T, 2 L>. The laser tables of the dataset.
    :return: The three blobs.
    """
    table = np.concatenate([model.q_elev, model.q_offset]).astype(np.int64)
    index = int(np.argmin(np.abs(tables - table).sum(axis=1))) if len(tables) else NO_TABLE
    delta = table - (tables[index] if index != NO_TABLE else 0)
    q = model.q_firing.astype(np.int64)
    first = [int(q[0])] + ([int(q[1] - q[0])] if len(q) > 1 else [])
    residuals = kernels.firing_residuals(q)
    return [struct.pack('<H', index) + encode_ints(delta),
            struct.pack('<3f', model.firing_offset, *model.tilt)
            + struct.pack('<qi', *(first + [0] * (2 - len(first)))),
            encode_ints_ctx(residuals, np.zeros(len(residuals), dtype=np.int64), 1)]


def model_from_bytes(blobs: List[bytes], num_firings: int, tables: np.ndarray) -> DirectionModel:
    """ Invert model_to_bytes(). """
    (index,) = struct.unpack('<H', blobs[0][:2])
    table = decode_ints(blobs[0][2:]) + (tables[index] if index != NO_TABLE else 0)
    firing_offset, tilt_cos, tilt_sin = struct.unpack('<3f', blobs[1][:12])
    q0, d1 = struct.unpack('<qi', blobs[1][12:24])
    residuals = decode_ints_ctx(blobs[2], np.zeros(max(num_firings - 2, 0), dtype=np.int64), 1)
    q = kernels.firings_from_residuals(q0, d1, residuals, num_firings)
    num_lasers = len(table) // 2
    return DirectionModel(table[:num_lasers], table[num_lasers:], q, float(firing_offset),
                          np.array([tilt_cos, tilt_sin], dtype=np.float32))


@njit(cache=True, nogil=True)
def code_range_grid(qr, decode, state, buf):
    """
    Code the mask and the quantized ranges of the grid, firing by firing. The context of the mask is whether the same
    laser in the previous firing and the previous laser in this firing have a return, and the laser group j * 4 // L.
    A range is predicted by the previous return of the same laser, with the activity of the neighbours and the size of
    the prediction as context.
    :param qr: <np.int64: K, L>. The quantized ranges, 0 without a return. Filled in when decoding.
    :param decode: Whether we decode.
    :param state: The state of the range coder.
    :param buf: The output buffer (encoding) or the input bytes (decoding).
    """
    num_firings, num_lasers = qr.shape
    probs_mask = np.full((MASK_CONTEXTS, 1), PROB_INIT, dtype=np.uint16)
    probs_range = np.full((RANGE_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    last = np.zeros(num_lasers + 1, dtype=np.int64)
    last2 = np.zeros(num_lasers + 1, dtype=np.int64)
    valid_up = np.zeros(num_lasers, dtype=np.int64)
    for k in range(num_firings):
        valid_left = 0
        for j in range(num_lasers):
            raw_a = last[j]
            raw_b = qr[k, j - 1] if j >= 1 else 0
            raw_c = last[j - 1] if j >= 1 else 0
            raw_d = last2[j]
            a = raw_a if raw_a > 0 else raw_b
            b = raw_b if raw_b > 0 else a
            c = raw_c if raw_c > 0 else a
            d = raw_d if raw_d > 0 else a
            ctx_mask = (valid_up[j] * 2 + valid_left) * 4 + (j * 4) // num_lasers
            if decode:
                has_return = 1 - dec_bit(state, buf, probs_mask, ctx_mask, 0)
            else:
                has_return = 1 if qr[k, j] > 0 else 0
                enc_bit(state, buf, probs_mask, ctx_mask, 0, 1 - has_return)
            if has_return:
                activity = min(bit_length(abs(a - d) + abs(b - c)), 15)
                ctx = activity * 16 + min(bit_length(a), 15)
                if decode:
                    qr[k, j] = a + dec_int(state, buf, probs_range, ctx, True)
                else:
                    enc_int(state, buf, probs_range, ctx, qr[k, j] - a, True)
            valid_left = has_return
            valid_up[j] = has_return
        for j in range(num_lasers):
            if qr[k, j] > 0:
                last2[j] = last[j]
                last[j] = qr[k, j]


@njit(cache=True, nogil=True)
def code_intensity_grid(levels, qr, num_bits, decode, state, buf):
    """
    Code the intensity levels of the grid with two mixed models (mixing.py). The context of the first model is the
    level of the same laser in the previous firing and the laser j * 32 // L, that of the second model the same level
    and the number of bits of the range. kernels.intensity_grid() is the same, written out for speed.
    :param levels: <np.int64: K, L>. The intensity levels. Filled in when decoding.
    :param qr: <np.int64: K, L>. The quantized ranges.
    :param num_bits: The number of bits of a level.
    :param decode: Whether we decode.
    :param state: The state of the range coder.
    :param buf: The output buffer (encoding) or the input bytes (decoding).
    """
    num_firings, num_lasers = levels.shape
    p16, w = mixing.new_models(2, INTENSITY_CONTEXTS, 1 << num_bits)
    ctx = np.zeros(2, dtype=np.int64)
    st = np.zeros(2, dtype=np.int64)
    for k in range(num_firings):
        for j in range(num_lasers):
            up = levels[k - 1, j] if k >= 1 else 0
            bucket = up if num_bits <= 4 else mixing.LOG16[up]
            ctx[0] = bucket * 32 + (j * 32) // num_lasers
            ctx[1] = bucket * 16 + min(bit_length(qr[k, j]), 15)
            node = 1
            value = 0 if decode else levels[k, j]
            for shift in range(num_bits - 1, -1, -1):
                bit = mixing.mix_and_code(state, buf, decode, p16, w, st, ctx, node, (value >> shift) & 1,
                                          LEARNING_SHIFT)
                node = (node << 1) | bit
            if decode:
                levels[k, j] = node - (1 << num_bits)


# ---------------------------------------------------------------------------------------------------------------------
# The codec.
# ---------------------------------------------------------------------------------------------------------------------

class ScanCoder:
    """ The codec of a sweep of a spinning lidar described by a SensorSetup, see the module docstring. """

    def __init__(self, setup: SensorSetup, tol: float):
        """
        :param setup: The lidar and its fixed tables.
        :param tol: The maximum error of every point, in meters.
        """
        self.setup = setup
        self.tol = tol
        self._set_levels(setup.intensity_levels)
        self.row_of_ring = {int(r): j for j, r in enumerate(setup.ring_of_row)}
        self.last_sizes: Dict[str, int] = {}
        self.times: Optional[Dict[str, float]] = None     # Set to {} to measure the time of every stage of decode().
        self._clock = 0.0

    def _lap(self, stage: str) -> None:
        """ Add the time since the last lap to a stage, if the times are measured. """
        if self.times is not None:
            now = time.perf_counter()
            self.times[stage] = self.times.get(stage, 0.0) + now - self._clock
            self._clock = now

    def _set_levels(self, levels: int) -> None:
        self.levels = levels
        self.quantizer = HistogramQuantizer(self.setup.histogram, levels)
        self.num_bits = int(np.ceil(np.log2(levels)))

    def _offsets(self) -> np.ndarray:
        off = np.zeros((self.setup.num_lasers, 3))
        off[:, 2] = self.setup.vertical_offset
        return off

    def encode(self, points: np.ndarray, column: Optional[np.ndarray] = None, order: bool = True) -> bytes:
        """
        Encode a sweep.
        :param points: <np.float32: N, 5>. The original sweep in the order of the file: x, y, z, intensity, laser index.
                       With placeholders (nuScenes): the full grid, 32 points per firing.
        :param column: <np.int64: N>. The firing of every point in an organized cloud, or None.
        :param order: Whether to code the order (not for a lidar of MultiLidarCoder, which codes the order of the file).
        :return: The payload.
        """
        setup, tol = self.setup, self.tol
        num_lasers = setup.num_lasers
        b_r, b_t = split_budget(tol, float(np.float32(RADIAL_SHARE)))
        xyz_in = points[:, :3].astype(np.float64)
        rows = self._rows(points[:, 4])

        # Step 1: the grid.
        if setup.placeholders:
            num_firings = len(points) // num_lasers
            firing = np.repeat(np.arange(num_firings), num_lasers)
        else:
            firing, num_firings = build_grid(xyz_in, rows, column, setup.grid_divisor, setup.sort_azimuth,
                                             setup.order_key if setup.order_mode == 'sequence' else None)
            check_grid(num_firings, num_lasers, len(points))
        self.last_firing, self.last_rows = firing, rows
        cell = firing * num_lasers + rows
        present = np.zeros(num_firings * num_lasers, dtype=bool)
        present[cell] = True
        present = present.reshape(num_firings, num_lasers)
        grid = np.zeros((num_firings * num_lasers, 3), dtype=np.float32)
        grid[cell] = points[:, :3]
        grid = grid.reshape(num_firings, num_lasers, 3)

        # Step 2: the sensor position of every firing, plus the offset of every laser.
        if setup.placeholders:
            coef = fit_origins(grid).astype(np.float32)
        elif setup.fit_motion:
            coef = fit_motion(grid, present, self._offsets(), choices.setting('motion_steps', 4),
                              choices.setting('motion_sample', 30000)).astype(np.float32)
        else:
            coef = np.zeros((3, 3), dtype=np.float32)
        o = origins(coef.astype(np.float64), num_firings)[:, None, :] + self._offsets()[None]
        v = grid.astype(np.float64) - o
        r = np.linalg.norm(v, axis=2)
        az = np.arctan2(v[..., 1], v[..., 0])
        el = np.arctan2(v[..., 2], np.linalg.norm(v[..., :2], axis=2))

        # Step 3: the range. Without placeholders every point keeps a range of at least one step.
        qr = np.round(r / (2 * b_r)).astype(np.int64)
        if not setup.placeholders:
            qr = np.where(present, np.maximum(qr, 1), 0)
        check_range_steps(qr, 2 * b_r)
        valid = qr > 0
        r_hat = qr * 2 * b_r

        # Steps 4 to 6: the direction model, the corrections and the points that are too far off.
        self.last_model = fit_direction_model(az, el - self._wave(az), valid)
        model_bytes = model_to_bytes(self.last_model, setup.laser_tables)
        model = model_from_bytes(model_bytes, num_firings, setup.laser_tables)
        self.coded_model = model          # For the order by the coded azimuth.
        az_pred, el_pred = model.predict()
        el_pred = el_pred + self._wave(az_pred)
        self.last_angles = (az, el, az_pred, el_pred, valid)
        step_az, step_el = angle_steps(r_hat, el_pred, b_t)
        qel = np.where(valid, np.round((el - el_pred) / step_el), 0).astype(np.int64)
        qaz = np.where(valid, np.round(wrap(az - az_pred) / step_az), 0).astype(np.int64)
        cells = np.arange(num_firings * num_lasers) if setup.placeholders else np.flatnonzero(present.ravel())
        xyz_hat = self._cells_xyz(coef.astype(np.float64), num_firings, qr, qel, qaz, model, b_r, b_t, cells,
                                  np.zeros).reshape(num_firings, num_lasers, 3)
        err = np.where(present, np.linalg.norm(xyz_hat - grid, axis=2), 0).ravel()
        idx = np.nonzero(err > tol * MARGIN)[0]
        fallback = np.round(grid.reshape(-1, 3)[idx].astype(np.float64) / tol).astype(np.int64)

        # Step 7: the values.
        levels = np.zeros(num_firings * num_lasers, dtype=np.int64)
        if not setup.placeholders:
            # The rule of the intensity, checked on the sweep: 16 levels where 8 do not keep the ranking.
            self._set_levels(setup.intensity_levels)
            quantized = self.quantizer.values(self.quantizer.indices(points[:, 3]))
            if self.levels < 16 and spearman(points[:, 3], quantized) < MIN_RHO:
                self._set_levels(16)
        levels[cell] = self.quantizer.indices(points[:, 3])
        levels = levels.reshape(num_firings, num_lasers)
        state, out = enc_init(64 + 8 * qr.size)
        code_range_grid(np.ascontiguousarray(qr), False, state, out)
        range_bytes = enc_finish(state, out).tobytes()
        state, out = enc_init(64 + 8 * qr.size)
        kernels.intensity_grid(np.ascontiguousarray(levels), qr, self.num_bits, False, state, out, LEARNING_SHIFT)
        intensity_bytes = enc_finish(state, out).tobytes()
        ctx = range_contexts(qr[valid])
        value_bytes = [range_bytes, encode_ints_ctx(qel[valid], ctx, 16), encode_ints_ctx(qaz[valid], ctx, 16),
                       intensity_bytes]

        # The order of the points.
        xyz_dec = xyz_hat.reshape(-1, 3).copy()
        if len(idx) > 0:
            xyz_dec[idx] = fallback * tol
        order_bytes = self._encode_order(firing, rows, xyz_dec[cell]) if order else b''
        blobs = [coef.tobytes()] + model_bytes + value_bytes + [encode_ints(idx), encode_ints(fallback.ravel()),
                                                                order_bytes]
        payload = pack(blobs, struct.pack('<dIfB', tol, num_firings, np.float32(RADIAL_SHARE), self.levels))
        self.last_sizes = {'model': 36 + sum(len(b) for b in model_bytes), 'range_mask': len(range_bytes),
                           'angles': len(value_bytes[1]) + len(value_bytes[2]), 'intensity': len(intensity_bytes),
                           'fallback': len(blobs[-3]) + len(blobs[-2]), 'fallback_points': int(len(idx)),
                           'order': len(order_bytes), 'container': len(payload) - sum(len(b) for b in blobs)}
        return payload

    def _encode_order(self, firing: np.ndarray, rows: np.ndarray, xyz_dec: Optional[np.ndarray] = None) -> bytes:
        """
        The order of the points: a header, then one byte if the file follows the canonical order, else the exceptions.
        :param firing: <np.int64: N>. The firing of every point, in the order of the file.
        :param rows: <np.int64: N>. The row of every point, in the order of the file.
        :param xyz_dec: <np.float64: N, 3>. The decoded points, in the order of the file (for the order by azimuth).
        :return: The bytes of the order.
        """
        header = b''
        if self.setup.order_mode == 'azimuth':
            az = np.unwrap(np.arctan2(xyz_dec[:, 1], xyz_dec[:, 0]))
            direction = 1 if np.median(np.diff(az)) >= 0 else -1
            start = int(direction * azimuth_key(firing[:1], rows[:1], self.coded_model)[0])
            header = struct.pack('<bq', direction, start)
            canon = azimuth_order(firing, rows, self.coded_model, direction, start)
        else:
            canon = canonical_order(firing, rows, self.setup.order_key)
            if self.setup.order_mode == 'sequence':
                return encode_positions(canon, tie_groups((firing + self.setup.order_key[rows])[canon]))
        if np.array_equal(canon, np.arange(len(rows))):
            return header + b'\x00'
        positions = np.empty(len(rows), dtype=np.int64)
        positions[canon] = np.arange(len(rows))
        state, out = enc_init(64 + 8 * len(rows))
        kernels.order_skips(positions, np.zeros(1, dtype=np.int64), False, False, state, out)
        return header + b'\x01' + enc_finish(state, out).tobytes()

    def _canonical(self, valid: np.ndarray, firing: np.ndarray, rows: np.ndarray) -> tuple:
        """
        The canonical order of the decoder and its tie groups: by walking the grid (kernels.canonical_cells()) where the
        order keys give the layout firing by firing or laser by laser, else by sorting (canonical_order()). Both give
        the same order.
        :return: (<np.int64: M> the positions of the points in the canonical order, <np.int64: M> the tie groups).
        """
        key = self.setup.order_key
        row_order = np.lexsort((np.arange(len(key)), key))
        if np.all((key >= 0) & (key < 1)):
            return kernels.canonical_cells(valid, row_order, key, False)
        if np.all(key == np.round(key / LASER_LAYOUT_KEY) * LASER_LAYOUT_KEY) and len(np.unique(key)) == len(key) \
                and valid.shape[0] < LASER_LAYOUT_KEY:
            return kernels.canonical_cells(valid, row_order, key, True)
        canon = canonical_order(firing, rows, key)
        return canon, tie_groups((firing + key[rows])[canon])

    def _rows(self, ring: np.ndarray) -> np.ndarray:
        """
        The row of every point from its laser index (ring). A laser index that the tables of the dataset do not have
        (e.g. a laser recovered wrongly from the file) raises an error instead of being mapped to another laser.
        :param ring: <np.float32: N>. The laser index of every point.
        :return: <np.int64: N>. The row of every point.
        """
        lut = self._row_lut()
        index = ring.astype(np.int64)
        bad = (index < 0) | (index >= len(lut)) | (index != ring)
        if not bad.any():
            bad = lut[index] < 0
        if bad.any():
            raise ValueError('Laser index {} is not in the tables of {} (lasers {})'.format(
                ring[np.argmax(bad)], self.setup.name, self.setup.ring_of_row.tolist()))
        return lut[index]

    def _row_lut(self) -> np.ndarray:
        """ The row of every laser index (ring) of the file, as a table. """
        lut = np.full(int(self.setup.ring_of_row.max()) + 1, -1, dtype=np.int64)
        lut[self.setup.ring_of_row] = np.arange(self.setup.num_lasers)
        return lut

    def _cells_xyz(self, coef: np.ndarray, num_firings: int, qr: np.ndarray, qel: np.ndarray, qaz: np.ndarray,
                   model: DirectionModel, b_r: float, b_t: float, cells: np.ndarray, alloc) -> np.ndarray:
        """
        The decoded points of the given cells (kernels.reconstruct_cells()), in an array of all cells.
        :param alloc: np.zeros or np.empty, for the cells that are not computed.
        :return: <np.float64: K L, 3>. The points.
        """
        num_lasers = self.setup.num_lasers
        wave = np.ascontiguousarray(self.setup.wave_table(), dtype=np.float64)
        xyz = alloc((num_firings * num_lasers, 3))
        xyz[cells] = kernels.reconstruct_cells(
            cells, num_lasers, model.q_firing.astype(np.int64), float(model.firing_offset),
            model.q_offset.astype(np.int64), model.q_elev.astype(np.int64), float(model.tilt[0]),
            float(model.tilt[1]), bool(model.tilt.any()), wave, bool(wave.any()), origins(coef, num_firings),
            np.ascontiguousarray(self._offsets()), qr.ravel(), qel.ravel(), qaz.ravel(), b_r, b_t)
        return xyz

    def _wave(self, az: np.ndarray) -> np.ndarray:
        """
        The elevation of every laser as a function of the azimuth, a fixed table of the dataset: the direction model
        has one tilt of the spin axis per sweep for all lasers (2 numbers). On KITTI every laser has its own (a first
        and a second harmonic of the azimuth, 4 numbers per laser).
        :param az: <np.float64: K, L>. The azimuth of every cell.
        :return: <np.float64: K, L>. What is added to the elevation of the laser table.
        """
        w = self.setup.wave_table()
        if not w.any():
            return np.zeros_like(az)
        return (w[None, :, 0] * np.cos(az) + w[None, :, 1] * np.sin(az) + w[None, :, 2] * np.cos(2 * az)
                + w[None, :, 3] * np.sin(2 * az))


class MultiLidarCoder:
    """
    The whole file of a car with several lidars of the same model (Argoverse 2: two VLP-32C), stored in the order of the
    firing times of all lidars together. Every lidar is coded by ScanCoder in its own frame (the calibration is free
    meta data) without its order. The decoder merges the points of the lidars by their firing time: the count f of the
    firing among the firings of its lidar that have points, plus the position of the laser in the firing sequence, plus
    for every lidar but the first a phase (4 bytes) and the number of firings of the first lidar that it is ahead, g(f),
    which changes where one of the lidars has firings without any point (coded as differences, mostly 0). Where the file
    differs from this merge, the order is coded as exceptions with the tie groups (code_order_groups).
    """
    def __init__(self, setup: SensorSetup, tol: float, lidars: List[tuple]):
        """
        :param setup: The setup of the lidar model (order mode 'sequence').
        :param tol: The maximum error of every point, in meters.
        :param lidars: The pose of every lidar in the frame of the file, as (rotation, translation). Lidar i has the
                       lasers i L to (i + 1) L - 1 of the file.
        """
        self.setup, self.tol, self.lidars = setup, tol, lidars
        self.last_sizes: Dict[str, int] = {}
        self.times: Optional[Dict[str, float]] = None     # Set to {} to measure the time of every stage of decode().

    def _times(self, counts: List[np.ndarray], rows: List[np.ndarray], phases: np.ndarray,
               ahead: List[np.ndarray]) -> List[np.ndarray]:
        """ The firing time of every point of every lidar, in firings of the first lidar. """
        return [f + g[f] + self.setup.order_key[r] + p for f, r, p, g in zip(counts, rows, phases, ahead)]

    def _merge(self, counts: List[np.ndarray], rows: List[np.ndarray], phases: np.ndarray, ahead: List[np.ndarray],
               orders: Optional[List[np.ndarray]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        The canonical order of the points of all lidars (concatenated), and its tie groups: by (time, lidar, row).
        For two lidars whose firings ahead g never decrease, the points of every lidar are sorted by (count, key, row),
        which is their order by (time, row), else they are sorted by (time, row) (_lidar_order()), and the two lidars
        are merged (kernels.merge_two()). More lidars: all points are sorted. All give the same order.
        :param orders: The order of the points of every lidar by (count, key, row), if known.
        """
        times = self._times(counts, rows, phases, ahead)
        if len(times) == 2:
            orders = [o if o is not None and np.all(np.diff(g) >= 0) else self._lidar_order(c, g, r)
                      for o, c, g, r in zip(orders or [None] * 2, counts, ahead, rows)]
            merged, groups = kernels.merge_two(times[0][orders[0]], times[1][orders[1]])
            return np.concatenate([orders[0], orders[1] + len(times[0])])[merged], groups
        time = np.concatenate(times)
        lidar = np.concatenate([np.full(len(t), i) for i, t in enumerate(times)])
        row = np.concatenate(rows)
        canon = np.lexsort((row, lidar, time))
        change = (np.diff(time[canon]) != 0) | (np.diff(lidar[canon]) != 0)
        return canon, np.r_[0, np.cumsum(change)].astype(np.int64)

    def _lidar_order(self, counts: np.ndarray, ahead: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """
        The order of the points of one lidar by (time, row), with one integer key per point: the firing time
        count + g(count), then the slot of the laser (its rank among the keys), then the row. The same as sorting by
        (time, row), as the keys of the lasers lie in [0, 1) and differ by far more than the rounding of the times.
        """
        key = self.setup.order_key
        num_lasers = len(key)
        slot = np.unique(key, return_inverse=True)[1].astype(np.int64)
        firing_time = counts + ahead[counts]
        firing_time = firing_time - firing_time.min()
        return np.argsort((firing_time * num_lasers + slot[rows]) * num_lasers + rows, kind='stable')

    def encode(self, points: np.ndarray) -> bytes:
        """
        Encode the points of all lidars.
        :param points: <np.float32: N, 5>. The file: x, y, z in its frame, intensity, laser index (0 to 2 L - 1).
        :return: The payload.
        """
        num_lasers = self.setup.num_lasers
        lidar_of = points[:, 4].astype(np.int64) // num_lasers
        payloads, counts, rows, index = [], [], [], []
        self.last_sizes = {}
        # The lidars are coded side by side on the threads (if the coder has them), each by its own coder, made in the
        # order of the lidars.
        coders = [ScanCoder(self.setup, self.tol) for _ in self.lidars]
        threads = getattr(self, 'threads', None)
        saved = choices.current()

        def one(i: int) -> tuple:
            rot, trans = self.lidars[i]
            m = np.flatnonzero(lidar_of == i)
            local = points[m].copy()
            local[:, :3] = ((points[m, :3].astype(np.float64) - trans) @ rot).astype(np.float32)
            local[:, 4] = points[m, 4] - i * num_lasers
            with choices.inherit(saved):        # The scope of the choices of the calling thread (choices.py).
                return m, coders[i].encode(local, order=False)
        lidars = range(len(self.lidars))
        done = [one(i) for i in lidars] if threads is None else threads.map(one, list(lidars))
        for codec, (m, payload) in zip(coders, done):
            payloads.append(payload)
            counts.append(np.unique(codec.last_firing, return_inverse=True)[1].astype(np.int64))
            rows.append(codec.last_rows)
            index.append(m)
            for k, v in codec.last_sizes.items():
                self.last_sizes[k] = self.last_sizes.get(k, 0) + v
        phases, ahead = self._fit_times(counts, rows, index)
        canon, groups = self._merge(counts, rows, phases, ahead)
        file_index = np.concatenate(index)[canon]      # The index in the file of every point of the canonical order.
        side = struct.pack('<{}f'.format(len(phases) - 1), *phases[1:])
        side += b''.join(struct.pack('<I', len(b)) + b for b in
                         [encode_ints_ctx(np.diff(g), np.zeros(len(g) - 1, dtype=np.int64), 1) for g in ahead[1:]])
        blob = side + encode_positions(file_index, groups)
        payload = pack(payloads + [blob])
        self.last_sizes['order'] = len(blob)
        self.last_sizes['container'] = len(payload) - sum(len(p) for p in payloads) - len(blob)
        return payload

    def _fit_times(self, counts: List[np.ndarray], rows: List[np.ndarray], index: List[np.ndarray]) -> tuple:
        """
        The phase and the firings ahead g(f) of every lidar against the first one. A point of lidar i comes in the file
        between two points of the first lidar, whose times are known: their mean, minus the count and the key of the
        point, is the phase plus g(f) of its firing. Per firing the median of this, split into the phase (the
        fractional part) and g (a running median, rounded), then the phase refined on a fine grid by the order.
        """
        key = self.setup.order_key
        orders = [np.lexsort((r, c + key[r])) for c, r in zip(counts, rows)]
        time0 = counts[0] + key[rows[0]]
        pos0 = index[0]
        phases = [np.float32(0.0)]
        ahead = [np.zeros(int(counts[0].max()) + 1, dtype=np.int64)]
        for i in range(1, len(index)):
            after = np.clip(np.searchsorted(pos0, index[i]), 1, len(pos0) - 1)
            middle = (time0[after - 1] + time0[after]) / 2
            lag = middle - counts[i] - key[rows[i]]
            num = int(counts[i].max()) + 1
            order = np.argsort(counts[i], kind='stable')
            bounds = np.searchsorted(counts[i][order], np.arange(num + 1))
            per_firing = kernels.group_medians(lag[order], bounds)
            frac = np.angle(np.mean(np.exp(2j * np.pi * per_firing))) / (2 * np.pi)
            window = 25
            padded = np.pad(per_firing - frac, window // 2, mode='edge')
            g = np.round(np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)).astype(np.int64)
            base = frac + g[0]
            g = g - g[0]
            def cost_of(phase: np.float32) -> int:
                canon, _ = self._merge(counts[:i + 1], rows[:i + 1], np.array(phases + [phase], dtype=np.float32),
                                       ahead + [g], orders[:i + 1])
                return int(np.sum(np.diff(np.concatenate(index[:i + 1])[canon]) < 0))
            # The phases on the fine grid side by side on the threads (if the coder has them), the first best kept.
            tried = [np.float32(base + delta) for delta in np.linspace(-0.25, 0.25, 51)]
            threads = getattr(self, 'threads', None)
            costs = [cost_of(phase) for phase in tried] if threads is None else threads.map(cost_of, tried)
            best = None
            for phase, cost in zip(tried, costs):
                if best is None or cost < best[0]:
                    best = (cost, phase)
            phases.append(best[1])
            ahead.append(g)
        return np.array(phases, dtype=np.float32), ahead
