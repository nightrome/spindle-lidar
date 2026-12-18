# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Helpers of the readers: the laser index recovered from the points (rings_by_turns(), runs_of_lasers() and
lasers_of_runs(), rings_by_elevation()), sweeps spread over a dataset (spread()), finite points and the rotation of a
quaternion.
"""

import numpy as np


def spread(items: list, k: int, offset: float = 0.5) -> list:
    """
    k items spread evenly over a sorted list.
    :param items: The sorted list.
    :param k: The number of items.
    :param offset: Where in each of the k parts to pick, between 0 and 1. A different offset gives different sweeps.
    :return: The picked items.
    """
    return [items[min(int((i + offset) * len(items) / k), len(items) - 1)] for i in range(k)]


def finite(points: np.ndarray) -> np.ndarray:
    """
    Only the rows without NaN or infinity.
    :param points: <np.float32: N, C>. The points.
    :return: <np.float32: M, C>. The finite points.
    """
    return points[np.isfinite(points).all(axis=1)]


def rings_by_turns(xyz: np.ndarray, jump: float = 0.1) -> np.ndarray:
    """
    The laser of every point for files that store the lasers one after the other, each a full turn: the number of full
    turns of the azimuth since the first point. A new laser starts where the turn of the laser began, not where the
    azimuth crosses 180 degrees, so every laser is one physical laser (KITTI starts its turns at about 7 degrees, and a
    split at 180 degrees would give 65 rings, each joining the end of one laser with the start of the next).
    In some scans of KITTI the first lasers cover only about half a turn each, and the next laser starts half a turn
    back. Such a jump back (more than `jump` turns) also starts a new laser, and the turns are counted from there. A
    point a little behind the start of its laser stays in that laser.
    :param xyz: <np.float32: N, 3>. The points in the order of the file.
    :param jump: The smallest jump back of the azimuth, in turns, that starts a new laser.
    :return: <np.float32: N>. The laser index.
    """
    if len(xyz) == 0:
        return np.zeros(0, dtype=np.float32)
    az = np.unwrap(np.arctan2(xyz[:, 1].astype(np.float64), xyz[:, 0]))
    turn = np.sign(np.median(np.diff(az))) * (az - az[0]) / (2 * np.pi)
    starts = np.r_[0, np.flatnonzero(np.diff(turn) < -jump) + 1]
    ring = np.empty(len(turn), dtype=np.int64)
    first = 0
    for a, b in zip(starts, np.r_[starts[1:], len(turn)]):
        local = np.floor(turn[a:b] - turn[a] + 1e-3).astype(np.int64)
        local = np.maximum.accumulate(np.maximum(local, 0))
        ring[a:b] = first + local
        first += int(local[-1]) + 1
    return ring.astype(np.float32)


def runs_of_lasers(xyz: np.ndarray, jump: float = 0.1, jump_deg: float = 20.0) -> np.ndarray:
    """
    The run of every point for files that store the lasers one after the other, each a part of a turn (CARLA's
    ray-cast lidar gives a part of its turn per frame, laser by laser). A new run starts where the azimuth jumps back by
    more than `jump` turns or ahead by more than a quarter turn (a laser of half a turn that starts where the last one
    started, seen from a point off the lidar), or where the elevation jumps up by more than `jump_deg` degrees (the
    first laser of the next part, which may start where the last laser of a part ended). A laser may give several runs
    where it sees nothing for more than a quarter turn (lasers_of_runs() joins them).
    :param xyz: <np.float: N, 3>. The points in the order of the file.
    :param jump: The smallest jump back of the azimuth, in turns, that starts a new run.
    :param jump_deg: The smallest jump up of the elevation, in degrees, that starts a new run.
    :return: <np.int64: N>. The run of every point, from 0.
    """
    xyz = xyz.astype(np.float64)
    turn = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0])) / (2 * np.pi)
    turn *= np.sign(np.median(np.diff(turn))) if len(turn) > 1 else 1.0
    el = np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    step = np.diff(turn)
    start = (step < -jump) | (step > 0.25) | (np.diff(el) > jump_deg)
    return np.cumsum(np.r_[0, start]).astype(np.int64)


def lasers_of_runs(xyz: np.ndarray, run: np.ndarray, elevations_deg: np.ndarray, positions: bool = False):
    """
    The laser of every run of runs_of_lasers(). The lasers of a part come in the order of `elevations_deg` (the
    elevation of every laser of one part), a laser may be missing (one that saw only the sky), and a laser may be split
    into several runs. Every run gets the laser whose elevation is nearest to the median elevation of the run, such
    that the lasers of a part never go back in the order of the file; a new part (laser index + the lasers of a part)
    starts where that fits better. The elevations of a part are taken from its own position (part_position()), as
    the parts may come from different places. This is a shortest path over the runs: the cost of a run is the distance
    of its elevation to that of its laser (at most four steps between lasers), a run of the same laser as the run before
    costs half a step more, and a new part costs two steps.
    :param xyz: <np.float: N, 3>. The points in the frame of the lidar.
    :param run: <np.int64: N>. The run of every point, from 0, in the order of the file.
    :param elevations_deg: <L>. The elevation of every laser of a part, in degrees.
    :param positions: Whether to return the position of every part too.
    :return: <np.int64: N>. The laser of every point: part times L plus the laser in the part. With positions also
             <np.float64: P, 3>, the position of every part (part_position() of its points).
    """
    levels = np.asarray(elevations_deg, dtype=np.float64)
    num = len(levels)
    step = float(np.median(np.abs(np.diff(levels)))) if num > 1 else 1.0
    xyz = xyz.astype(np.float64)
    count = int(run.max()) + 1 if len(run) else 0
    order = np.argsort(run, kind='stable')
    bounds = np.searchsorted(run[order], np.arange(count + 1))

    def medians(el: np.ndarray) -> np.ndarray:
        return np.array([np.median(el[order[bounds[r]:bounds[r + 1]]]) for r in range(count)])
    el = np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    median = medians(el)
    if count > 1:
        # The parts of a sweep may come from different places (CARLA in LEAD: the parts of the frame before are moved
        # by the motion of the car). The position of every part (a new part where the elevation rises by more than a
        # quarter of the elevations of the lasers) is fitted so that every run of it has one elevation.
        part = np.r_[0, np.cumsum(np.diff(median) > 0.25 * (levels.max() - levels.min()))][run]
        for p in range(int(part.max()) + 1):
            rows = np.flatnonzero(part == p)
            moved = part_position(xyz[rows], run[rows])
            el[rows] = np.degrees(np.arctan2(xyz[rows, 2] - moved[2], np.hypot(xyz[rows, 0] - moved[0],
                                                                                 xyz[rows, 1] - moved[1])))
        median = medians(el)
    cost = np.minimum(np.abs(median[:, None] - levels[None, :]), 4 * step)
    cost[np.isnan(cost)] = 0.0
    new_part, stay = 2 * step, 0.5 * step
    total = np.zeros((count, num))
    came = np.zeros((count, num), dtype=np.int64)     # The laser of the previous run, or -1 - laser for a new part.
    if count:
        total[0] = cost[0]
    for r in range(1, count):
        prev = total[r - 1]
        # The best previous laser up to every laser (same part), and the best of all (new part).
        # The same laser again costs half a step (a laser split into runs), a later one nothing.
        best_upto = np.minimum(np.r_[np.inf, np.minimum.accumulate(prev)[:-1]], prev + stay)
        arg_upto = np.zeros(num, dtype=np.int64)
        below = 0
        for c in range(num):
            arg_upto[c] = c if c == 0 or prev[c] + stay <= prev[below] else below
            if c and prev[c] < prev[below]:
                below = c
        best_any = int(np.argmin(prev))
        same = best_upto <= prev[best_any] + new_part
        total[r] = cost[r] + np.where(same, best_upto, prev[best_any] + new_part)
        came[r] = np.where(same, arg_upto, -1 - best_any)
    laser_of_run = np.zeros(count, dtype=np.int64)
    new_of_run = np.zeros(count, dtype=np.int64)
    if count:
        c = int(np.argmin(total[-1]))
        for r in range(count - 1, -1, -1):
            laser_of_run[r] = c
            if r:
                c_prev = int(came[r, c])
                new_of_run[r] = c_prev < 0       # A new part starts at run r.
                c = -1 - c_prev if c_prev < 0 else c_prev
    laser = (np.cumsum(new_of_run) * num + laser_of_run)[run]
    if not positions:
        return laser
    part = laser // num
    return laser, np.array([part_position(xyz[part == p], run[part == p]) for p in range(int(part.max()) + 1 if
                                                                                        len(part) else 0)])


def part_position(xyz: np.ndarray, run: np.ndarray) -> np.ndarray:
    """
    The position of a lidar for which every run of its points has one elevation (least squares, robust to outliers),
    starting at the origin.
    :param xyz: <np.float64: N, 3>. The points.
    :param run: <np.int64: N>. The run of every point.
    :return: <3>. The position.
    """
    from scipy.optimize import least_squares
    keep = np.arange(len(xyz))[::max(1, len(xyz) // 5000)]
    p, (_, r) = xyz[keep], np.unique(run[keep], return_inverse=True)
    if len(p) < 50 or r.max() < 2:
        return np.zeros(3)
    sizes = np.bincount(r)

    def residual(x):
        el = np.arctan2(p[:, 2] - x[2], np.hypot(p[:, 0] - x[0], p[:, 1] - x[1]))
        return el - (np.bincount(r, el) / sizes)[r]
    return least_squares(residual, np.zeros(3), loss='soft_l1', f_scale=1e-3).x


def quaternion_matrix(w: float, x: float, y: float, z: float) -> np.ndarray:
    """
    The rotation matrix of a quaternion. A quaternion whose norm is off by more than 1e-6 is normalized first: the
    calibration of some Argoverse 2 logs stores quaternions whose norm is off by 0.2 %, and their matrix would scale the
    points (0.6 m at 300 m). A unit quaternion is used as it is, so that its matrix (and the payload) stays the same.
    :param w: The real part.
    :param x: The first imaginary part.
    :param y: The second imaginary part.
    :param z: The third imaginary part.
    :return: <np.float64: 3, 3>. The rotation matrix.
    """
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    if abs(norm - 1.0) > 1e-6:
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rings_by_elevation(xyz: np.ndarray, width: float = 0.05) -> np.ndarray:
    """
    The laser of every point as the nearest peak of the histogram of the elevation.
    :param xyz: <np.float32: N, 3>. The points.
    :param width: The width of a bin of the histogram, in degrees.
    :return: <np.float32: N>. The laser index (the rank of the peak, from the lowest elevation up).
    """
    if len(xyz) == 0:
        return np.zeros(0, dtype=np.float32)
    el = np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    edges = np.arange(el.min() - width, el.max() + 2 * width, width)
    h = np.convolve(np.histogram(el, bins=edges)[0], np.ones(3) / 3, mode='same')
    peaks = np.flatnonzero((h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:]) & (h[1:-1] > 0.002 * len(el))) + 1
    if len(peaks) == 0:                  # Too few points for a histogram with a peak: one laser.
        return np.zeros(len(el), dtype=np.float32)
    centres = (edges[peaks] + edges[peaks + 1]) / 2
    return np.argmin(np.abs(el[:, None] - centres[None, :]), axis=1).astype(np.float32)
