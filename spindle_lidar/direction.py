# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The direction model of a spinning lidar, explained here for the Velodyne HDL-32E of nuScenes.

Every nuScenes sweep is a complete grid of K firings x 32 lasers (K is about 1086), stored firing by firing.
Hence a point is identified by its firing k and laser j, and its direction is almost known in advance:
- Each laser j has a fixed elevation E_j (from -30.67 to +10.67 degrees) and a small azimuth offset D_j.
- The sensor turns by about 0.33 degrees per firing, so firing k has an azimuth A_k.
- The points are motion compensated: the points of firing k are seen from the position o_k of the sensor at the time of
  the firing, which drifts smoothly (quadratically) through the sweep. Lasers without a return are stored exactly at o_k.
We therefore only need to store the range of each point, plus a small correction of its direction.

The main parts are DirectionModel (the predicted direction of every cell), fit_origins() (the trajectory of the
sensor) and split_budget() and angle_steps() (how the allowed error is split over the range and the angles). scan.py
fits the same model for any number of lasers.
"""

import math
import struct
import numpy as np
from typing import List, Tuple

from .packing import decode_ints, encode_ints
NUM_RINGS = 32  # The number of lasers of the HDL-32E.

# Safety margin for the float32 rounding of the decoded coordinates.
MARGIN = 1 - 1e-3

# Resolution in radians of the stored laser angles.
ANGLE_RES = 1e-5

# The HDL-32E reports the azimuth of each firing in steps of 0.01 degrees. After motion compensation all firing
# azimuths of a sweep still lie on this grid, up to a common offset. A full turn has 36000 steps.
FIRING_RES = np.radians(0.01)
FULL_TURN = 36000


def find_origins(grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Find the firings that contain lasers without a return. These are stored as several identical points at the
    position of the sensor at the time of the firing.
    :param grid: <np.float32: K, 32, 3>. The points of a sweep as a grid of firings x lasers.
    :return: (<np.int64: M> indices of the firings with a duplicate point, <np.float64: M, 3> duplicate points).
    """
    bits = grid.view(np.uint32).astype(np.uint64)
    h = bits[..., 0] * np.uint64(73856093) ^ bits[..., 1] * np.uint64(19349663) ^ bits[..., 2] * np.uint64(83492791)
    order = np.argsort(h, axis=1)
    hs = np.take_along_axis(h, order, axis=1)
    dup = hs[:, 1:] == hs[:, :-1]
    firings = np.nonzero(dup.any(axis=1))[0]
    first = np.argmax(dup[firings], axis=1)
    points = grid[firings, order[firings, first]].astype(np.float64)
    return firings, points


def fit_origins(grid: np.ndarray) -> np.ndarray:
    """
    Fit a quadratic trajectory o_k = c0 + c1 k + c2 k^2 to the sensor positions of the firings.
    :param grid: <np.float32: K, 32, 3>. The points of a sweep as a grid of firings x lasers.
    :return: <np.float64: 3, 3>. The coefficients c0, c1, c2 (rows) for x, y, z (columns).
    """
    firings, points = find_origins(grid)
    if len(firings) < 3:
        return np.zeros((3, 3))
    k = firings.astype(np.float64)
    design = np.stack([np.ones_like(k), k, k ** 2], axis=1)
    coef, *_ = np.linalg.lstsq(design, points, rcond=None)

    # Refit without outliers, e.g. real points that happen to be duplicates.
    res = np.linalg.norm(design @ coef - points, axis=1)
    inliers = res < max(1e-3, 3 * np.median(res))
    if inliers.sum() >= 3:
        coef, *_ = np.linalg.lstsq(design[inliers], points[inliers], rcond=None)
    return coef


def origins(coef: np.ndarray, num_firings: int) -> np.ndarray:
    """
    Evaluate the sensor trajectory.
    :param coef: <np.float64: 3, 3>. The coefficients of fit_origins().
    :param num_firings: Number of firings K.
    :return: <np.float64: K, 3>. The sensor position of each firing.
    """
    k = np.arange(num_firings, dtype=np.float64)
    return np.stack([np.ones_like(k), k, k ** 2], axis=1) @ coef


def wrap(angle: np.ndarray) -> np.ndarray:
    """ Wrap angles to [-pi, pi). """
    return (angle + np.pi) % (2 * np.pi) - np.pi


class DirectionModel:
    """
    The predicted direction of each laser in each firing: elevation E_j and azimuth A_k + D_j.
    The laser angles E_j and D_j are stored with a resolution of ANGLE_RES.
    The firing azimuths A_k are stored as integer steps of 0.01 degrees plus a common offset (a fraction of a step).
    The axis the sensor spins around is tilted by about 0.03 degrees w.r.t. the lidar frame, which makes the elevation
    of every laser vary with the azimuth. Two more parameters per sweep describe this tilt.
    """
    def __init__(self, q_elev: np.ndarray, q_offset: np.ndarray, q_firing: np.ndarray, firing_offset: float,
                 tilt: np.ndarray):
        """
        :param q_elev: <np.int64: 32>. Quantized elevation of each laser.
        :param q_offset: <np.int64: 32>. Quantized azimuth offset of each laser.
        :param q_firing: <np.int64: K>. Azimuth of each firing in steps of 0.01 degrees.
        :param firing_offset: Common offset of the firing azimuths as a fraction of a step.
        :param tilt: <np.float32: 2>. Tilt of the spin axis, as the cosine and sine component over the azimuth.
        """
        self.q_elev, self.q_offset, self.q_firing = q_elev, q_offset, q_firing
        self.firing_offset = firing_offset
        self.tilt = np.asarray(tilt, dtype=np.float32)

    @classmethod
    def fit(cls, az: np.ndarray, el: np.ndarray, valid: np.ndarray) -> 'DirectionModel':
        """
        Fit the model to the measured directions.
        :param az: <np.float64: K, 32>. Azimuth of each point.
        :param el: <np.float64: K, 32>. Elevation of each point.
        :param valid: <np.bool: K, 32>. Points with a return.
        :return: The fitted model.
        """
        num_firings = az.shape[0]
        elev = np.array([np.median(el[valid[:, j], j]) if valid[:, j].any() else 0.0 for j in range(NUM_RINGS)])

        # Alternate between the firing azimuths and the laser offsets. Differences are wrapped to [-pi, pi).
        offset = np.zeros(NUM_RINGS)
        firing = np.zeros(num_firings)
        for _ in range(3):
            diff = np.where(valid, wrap(az - offset[None]), np.nan)
            # Circular median via the median of the differences to the first valid laser of each firing.
            anchor_col = np.argmax(valid, axis=1)
            anchor = diff[np.arange(num_firings), anchor_col]
            rel = wrap(diff - anchor[:, None])
            firing = wrap(anchor + np.nan_to_num(np.nanmedian(np.where(valid, rel, np.nan), axis=1)))
            rel_laser = np.where(valid, wrap(az - firing[:, None]), np.nan)
            offset = np.array([np.nanmedian(rel_laser[:, j]) if valid[:, j].any() else 0.0 for j in range(NUM_RINGS)])

        # Firings without any return get interpolated azimuths. Only the firings with a return are unwrapped: the
        # azimuth of a firing without a return is NaN here, and unwrapping it would spread the NaN to all later firings.
        has = valid.any(axis=1)
        if has.any():
            k = np.arange(num_firings)
            firing = np.interp(k, k[has], np.unwrap(firing[has]))

        # Put the firing azimuths on the grid of 0.01 degrees. The offset is the circular mean of the fractions.
        frac = 2 * np.pi * ((firing / FIRING_RES) % 1.0)
        firing_offset = float(np.float32((np.arctan2(np.sin(frac).mean(), np.cos(frac).mean()) / (2 * np.pi)) % 1.0))
        q_firing = np.round(firing / FIRING_RES - firing_offset).astype(np.int64)
        model = cls(np.round(elev / ANGLE_RES).astype(np.int64), np.round(offset / ANGLE_RES).astype(np.int64),
                    q_firing, firing_offset, np.zeros(2, dtype=np.float32))

        # Fit the tilt of the spin axis on the elevations that are left over.
        az_pred, el_pred = model.predict()
        design = np.stack([np.cos(az_pred[valid]), np.sin(az_pred[valid])], axis=1)
        if len(design) >= 2:
            coef, *_ = np.linalg.lstsq(design, (el - el_pred)[valid], rcond=None)
            model.tilt = coef.astype(np.float32)
        return model

    def predict(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict the direction of every cell of the grid.
        :return: (<np.float64: K, 32> predicted azimuth, <np.float64: K, 32> predicted elevation).
        """
        firing = (self.q_firing + self.firing_offset) * FIRING_RES
        az = wrap(firing[:, None] + self.q_offset[None, :] * ANGLE_RES)
        el = self.q_elev[None, :] * ANGLE_RES + np.zeros_like(az)
        if self.tilt.any():
            el = el + float(self.tilt[0]) * np.cos(az) + float(self.tilt[1]) * np.sin(az)
        return az, el

    def to_bytes(self) -> List[bytes]:
        """
        Serialize the model. The firing azimuths are stored as differences of differences, as the sensor turns at an
        almost constant speed of about 33 steps per firing. The differences are wrapped to a full turn, so the decoded
        azimuths may differ by a multiple of a full turn, which does not matter.
        :return: The three blobs: elevations, azimuth offsets, and the firing offset, tilt and firing azimuths.
        """
        d = np.diff(self.q_firing)
        d = (d + FULL_TURN // 2) % FULL_TURN - FULL_TURN // 2
        packed = np.concatenate([self.q_firing[:1], d[:1], np.diff(d)])
        return [encode_ints(self.q_elev), encode_ints(self.q_offset),
                struct.pack('<3f', self.firing_offset, *self.tilt) + encode_ints(packed)]

    @classmethod
    def from_bytes(cls, blobs: List[bytes]) -> 'DirectionModel':
        """ Invert to_bytes(). """
        q_elev, q_offset = decode_ints(blobs[0]), decode_ints(blobs[1])
        firing_offset, tilt_cos, tilt_sin = struct.unpack('<3f', blobs[2][:12])
        packed = decode_ints(blobs[2][12:])
        d = np.cumsum(packed[1:])
        q_firing = np.concatenate([packed[:1], packed[0] + np.cumsum(d)])
        return cls(q_elev, q_offset, q_firing, float(firing_offset), np.array([tilt_cos, tilt_sin], np.float32))


def split_budget(tol: float, radial_share: float) -> Tuple[float, float]:
    """
    Split the allowed error over the range and the two angles, such that the total error is at most tol.
    The range is the most expensive value to store, so it may get a larger share of the error.
    :param tol: The maximum error in meters.
    :param radial_share: The maximum range error as a fraction of tol.
    :return: (maximum range error, maximum error due to each angle) in meters.
    """
    return tol * radial_share * MARGIN, tol * math.sqrt((1 - radial_share ** 2) / 2) * MARGIN


def angle_steps(r_hat: np.ndarray, el_pred: np.ndarray, budget: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Step sizes of the direction corrections, such that each moves the point by at most budget.
    :param r_hat: Quantized range.
    :param el_pred: Predicted elevation.
    :param budget: Allowed error of each angle in meters.
    :return: (azimuth step, elevation step) in radians.
    """
    step_el = 2 * budget / np.maximum(r_hat, 1e-9)
    step_az = step_el / np.maximum(np.cos(el_pred), 1e-3)
    return step_az, step_el


def range_contexts(qr: np.ndarray) -> np.ndarray:
    """ Contexts of the direction corrections: the number of bits of the quantized range. """
    return np.minimum(np.ceil(np.log2(np.maximum(qr, 1) + 1)), 15).astype(np.int64)
