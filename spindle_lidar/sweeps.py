# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Helpers of the readers: the laser index recovered from the points (rings_by_turns(), rings_by_elevation()), sweeps
spread over a dataset (spread()), finite points and the rotation of a quaternion.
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


def quaternion_matrix(w: float, x: float, y: float, z: float) -> np.ndarray:
    """
    The rotation matrix of a unit quaternion.
    :param w: The real part.
    :param x: The first imaginary part.
    :param y: The second imaginary part.
    :param z: The third imaginary part.
    :return: <np.float64: 3, 3>. The rotation matrix.
    """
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
    el = np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    edges = np.arange(el.min() - width, el.max() + 2 * width, width)
    h = np.convolve(np.histogram(el, bins=edges)[0], np.ones(3) / 3, mode='same')
    peaks = np.flatnonzero((h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:]) & (h[1:-1] > 0.002 * len(el))) + 1
    centres = (edges[peaks] + edges[peaks + 1]) / 2
    return np.argmin(np.abs(el[:, None] - centres[None, :]), axis=1).astype(np.float32)
