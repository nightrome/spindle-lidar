# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
StreamCoder: the codec of scan.py (ScanCoder) with better predictors and a choice of streams per sweep.

StreamCoder inherits from ScanCoder and changes how the corrections of the angles and the values are coded (steps 5
and 7 of ScanCoder.encode()), and with them the reconstruction. Every point, the order of the file, the laser index and
the rule of the intensity are those of ScanCoder. The four additions:
1. The elevation correction is predicted from the decoded correction of the previous point of the same laser along
   the scan. The residual is rounded with the same step as without the prediction, so every point keeps the same bound.
2. The same for the azimuth correction.
3. The mask (which cells of the grid have a point) is coded as the gaps between the points of each laser, before the
   range. The range coder then knows the mask.
4. The range is predicted by the best of 7 predictors (along the scan, the laser above, the laser below, planar, MED,
   median of three, linear), chosen per laser by the past errors, which the decoder knows as well. This is the
   "best-of" predictor.

Each addition is a flag of the sweep (one byte in the header). The encoder tries both settings of every flag and keeps
the smaller stream, so an addition is only used where it helps. With all flags off, the payload holds the same streams
as that of ScanCoder.

The main functions are angle_pass() (the corrections and the decoded points), code_gaps() (the gap mask) and
code_range_grid2() (the mask and the range).
"""

import os
import struct
from typing import Optional

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

from . import scan
from . import kernels_decode as kernels
from .scan import (LEARNING_SHIFT, MARGIN, MASK_CONTEXTS, RADIAL_SHARE, RANGE_CONTEXTS, MIN_RHO, bit_length, build_grid,
                   check_grid, fit_direction_model, fit_motion, model_from_bytes, model_to_bytes, spearman)
from .packing import pack
from .entropy import INT_SIZE, PROB_INIT, dec_bit, dec_int, enc_bit, enc_finish, enc_init, enc_int
from .packing import encode_ints
from .direction import FIRING_RES, ANGLE_RES, origins, range_contexts, split_budget

PREDICT_EL = 1                # The flags of a sweep.
PREDICT_AZ = 2
GAP_MASK = 4
BEST_OF = 8
GAP_CONTEXTS = 32
NUM_CANDIDATES = 7            # The predictors of the best-of range predictor.
SCORE_DECAY = 0.7             # The decay of the past error of a predictor.
SCORE_CAP = 64                # The past error of a single point is capped at this.
PI = np.pi
TWO_PI = 2 * np.pi


from .kernels_encode import polar_parts  # noqa: E402
from . import choices as choices  # noqa: E402  (the choices of the encoder, fixed per lidar if asked)

RANGE_TRIES = {(False, False): 'plain', (False, True): 'best_of', (True, False): 'gaps', (True, True): 'gaps+best_of'}

# ---------------------------------------------------------------------------------------------------------------------
# The angles.
# ---------------------------------------------------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _wrap(x):
    return (x + PI) % TWO_PI - PI


def sector_of_firings(num_firings: int, sectors: int) -> tuple:
    """
    The sectors of a sweep (laser_blocks.py): about equal runs of consecutive firings.
    :param num_firings: The number of firings K.
    :param sectors: The number of sectors S (at most K).
    :return: (<np.int64: S + 1> the first firing of every sector and K, <np.int64: K> the sector of every firing).
    """
    sectors = max(1, min(int(sectors), num_firings))
    bounds = (np.arange(sectors + 1) * num_firings) // sectors
    return bounds.astype(np.int64), (np.searchsorted(bounds, np.arange(num_firings), 'right') - 1).astype(np.int64)


@njit(cache=True, nogil=True)
def angle_pass(cells, num_lasers, q_firing, firing_offset, q_offset, q_elev, tilt0, tilt1, has_tilt, wave, has_wave,
               origin, offsets, qr, qel, qaz, az_true, el_true, predict_el, predict_az, decode, b_r, b_t, sector=None):
    """
    The corrections of the angles and the decoded points, in one pass over the cells in the order of the grid (the
    order of the angle streams). The predicted direction is that of kernels.reconstruct_cells() (same arithmetic). With a
    flag on, the correction of a point is predicted by the decoded correction (in radians) of the previous point of the
    same laser, and only the residual is quantized, with the same step as without the prediction: the decoded angle is
    still within half a step of the true angle, so the bound holds. With both flags off this is
    kernels.reconstruct_cells().
    :param cells: <np.int64: M>. The cells (firing x L + row), increasing.
    :param qr: <np.int64: K L>. The quantized ranges of all cells.
    :param qel: <np.int64: K L>. The elevation residuals, filled in when encoding.
    :param qaz: <np.int64: K L>. The azimuth residuals, filled in when encoding.
    :param az_true: <np.float64: K L>. The true azimuth of every cell (encoding only).
    :param el_true: <np.float64: K L>. The true elevation of every cell (encoding only).
    :param predict_el: Whether the elevation correction is predicted along the scan.
    :param predict_az: Whether the azimuth correction is predicted along the scan.
    :param decode: Whether we decode (the residuals are given) or encode (they are computed).
    :param sector: <np.int64: K>. The sector of every firing (the chunks of laser_blocks.py), or None. The prediction
                   along the scan starts again at the first cell of every sector.
    The other parameters are those of kernels.reconstruct_cells().
    :return: <np.float64: M, 3>. The decoded points.
    """
    out = np.empty((len(cells), 3))
    last_el = np.zeros(num_lasers)
    last_az = np.zeros(num_lasers)
    two_bt = 2 * b_t
    current = -1
    for i in range(len(cells)):
        c = cells[i]
        k = c // num_lasers
        j = c - k * num_lasers
        if sector is not None and sector[k] != current:
            current = sector[k]
            last_el[:] = 0.0
            last_az[:] = 0.0
        firing = (q_firing[k] + firing_offset) * FIRING_RES
        az = _wrap(firing + q_offset[j] * ANGLE_RES)
        el = q_elev[j] * ANGLE_RES + 0.0
        if has_tilt:
            el = el + tilt0 * np.cos(az) + tilt1 * np.sin(az)
        if has_wave:
            el = el + (wave[j, 0] * np.cos(az) + wave[j, 1] * np.sin(az) + wave[j, 2] * np.cos(2 * az)
                       + wave[j, 3] * np.sin(2 * az))
        else:
            el = el + 0.0
        r_hat = qr[c] * 2 * b_r
        step_el = two_bt / max(r_hat, 1e-9)
        step_az = step_el / max(np.cos(el), 1e-3)
        if qr[c] > 0:
            p_el = last_el[j] if predict_el else 0.0
            p_az = last_az[j] if predict_az else 0.0
            if not decode:
                qel[c] = int(np.round((el_true[c] - el - p_el) / step_el))
                qaz[c] = int(np.round(_wrap(az_true[c] - az - p_az) / step_az))
            if predict_el:
                e_el = p_el + qel[c] * step_el
                last_el[j] = e_el
            else:
                e_el = qel[c] * step_el
            if predict_az:
                e_az = p_az + qaz[c] * step_az
                last_az[j] = e_az
            else:
                e_az = qaz[c] * step_az
        else:
            e_el = qel[c] * step_el
            e_az = qaz[c] * step_az
        el_hat = el + e_el
        az_hat = az + e_az
        ce = np.cos(el_hat)
        for d in range(3):
            o = origin[k, d] + offsets[j, d]
            if d == 0:
                v = ce * np.cos(az_hat)
            elif d == 1:
                v = ce * np.sin(az_hat)
            else:
                v = np.sin(el_hat)
            out[i, d] = o + r_hat * v
    return out


@njit(cache=True, nogil=True)
def angle_pass_both(cells, num_lasers, q_firing, firing_offset, q_offset, q_elev, tilt0, tilt1, has_tilt, wave, has_wave,
                    origin, offsets, qr, qel0, qaz0, qel1, qaz1, az_true, el_true, b_r, b_t, sector=None):
    """
    The two passes of the encoder in one loop: angle_pass() without the prediction along the scan (residuals in qel0,
    qaz0) and with it for both angles (qel1, qaz1). The predicted direction of a cell is computed once, and the decoded
    point of an empty cell (no residual, the same in both passes) too. Every value is that of angle_pass(), with the
    same arithmetic.
    :param qel0: <np.int64: K L>. The elevation residuals without the prediction, zeros, filled in.
    :param qaz0: <np.int64: K L>. The azimuth residuals without the prediction, zeros, filled in.
    :param qel1: <np.int64: K L>. The elevation residuals with the prediction, zeros, filled in.
    :param qaz1: <np.int64: K L>. The azimuth residuals with the prediction, zeros, filled in.
    The other parameters are those of angle_pass().
    :return: (<np.float64: 2, M, 3> the decoded points without and with the prediction, <np.float64: 2, M, 4> the
             cosine and sine of the decoded elevation, then of the decoded azimuth, of every cell in both passes, for
             angle_mix()).
    """
    m = len(cells)
    out = np.empty((2, m, 3))
    trig = np.empty((2, m, 4))
    last_el = np.zeros(num_lasers)
    last_az = np.zeros(num_lasers)
    two_bt = 2 * b_t
    current = -1
    for i in range(m):
        c = cells[i]
        k = c // num_lasers
        j = c - k * num_lasers
        if sector is not None and sector[k] != current:
            current = sector[k]
            last_el[:] = 0.0
            last_az[:] = 0.0
        firing = (q_firing[k] + firing_offset) * FIRING_RES
        az = _wrap(firing + q_offset[j] * ANGLE_RES)
        el = q_elev[j] * ANGLE_RES + 0.0
        if has_tilt:
            el = el + tilt0 * np.cos(az) + tilt1 * np.sin(az)
        if has_wave:
            el = el + (wave[j, 0] * np.cos(az) + wave[j, 1] * np.sin(az) + wave[j, 2] * np.cos(2 * az)
                       + wave[j, 3] * np.sin(2 * az))
        else:
            el = el + 0.0
        r_hat = qr[c] * 2 * b_r
        step_el = two_bt / max(r_hat, 1e-9)
        step_az = step_el / max(np.cos(el), 1e-3)
        for p in range(2):
            if qr[c] > 0:
                if p == 0:
                    qel0[c] = int(np.round((el_true[c] - el - 0.0) / step_el))
                    qaz0[c] = int(np.round(_wrap(az_true[c] - az - 0.0) / step_az))
                    e_el = qel0[c] * step_el
                    e_az = qaz0[c] * step_az
                else:
                    p_el = last_el[j]
                    p_az = last_az[j]
                    qel1[c] = int(np.round((el_true[c] - el - p_el) / step_el))
                    qaz1[c] = int(np.round(_wrap(az_true[c] - az - p_az) / step_az))
                    e_el = p_el + qel1[c] * step_el
                    last_el[j] = e_el
                    e_az = p_az + qaz1[c] * step_az
                    last_az[j] = e_az
            elif p == 0:
                e_el = qel0[c] * step_el
                e_az = qaz0[c] * step_az
            else:
                # An empty cell has no residual in either pass: the decoded point of the first pass.
                for d in range(3):
                    out[1, i, d] = out[0, i, d]
                for d in range(4):
                    trig[1, i, d] = trig[0, i, d]
                continue
            el_hat = el + e_el
            az_hat = az + e_az
            ce = np.cos(el_hat)
            se = np.sin(el_hat)
            ca = np.cos(az_hat)
            sa = np.sin(az_hat)
            trig[p, i, 0] = ce
            trig[p, i, 1] = se
            trig[p, i, 2] = ca
            trig[p, i, 3] = sa
            for d in range(3):
                o = origin[k, d] + offsets[j, d]
                if d == 0:
                    v = ce * ca
                elif d == 1:
                    v = ce * sa
                else:
                    v = se
                out[p, i, d] = o + r_hat * v
    return out, trig


@njit(cache=True, nogil=True)
def angle_mix(cells, num_lasers, origin, offsets, qr, b_r, trig_el, trig_az):
    """
    The decoded points of angle_pass() with the prediction along the scan for one angle only: the elevation
    chain of a pass depends only on its elevation flag, the azimuth chain only on its azimuth flag, so the decoded
    angles are those of the two passes of angle_pass_both(), and only the points are put together (same arithmetic).
    :param trig_el: <np.float64: M, 4>. The trig of the pass with the elevation flag of the result.
    :param trig_az: <np.float64: M, 4>. The trig of the pass with the azimuth flag of the result.
    The other parameters are those of angle_pass().
    :return: <np.float64: M, 3>. The decoded points.
    """
    out = np.empty((len(cells), 3))
    for i in range(len(cells)):
        c = cells[i]
        k = c // num_lasers
        j = c - k * num_lasers
        r_hat = qr[c] * 2 * b_r
        ce = trig_el[i, 0]
        for d in range(3):
            o = origin[k, d] + offsets[j, d]
            if d == 0:
                v = ce * trig_az[i, 2]
            elif d == 1:
                v = ce * trig_az[i, 3]
            else:
                v = trig_el[i, 1]
            out[i, d] = o + r_hat * v
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The mask and the range.
# ---------------------------------------------------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def code_gaps(mask, decode, state, buf, row0=0, rows_total=0):
    """
    The mask as the gaps between the points of each laser, laser by laser. Every gap (the empty cells before a point) is
    coded with the previous gap of the laser and the laser group as context. After the last point of a laser, the gap
    to the end of the grid ends the laser.
    :param mask: <np.int64: K, L>. 1 where there is a point, filled in when decoding (zeros then).
    :param decode: Whether we decode.
    :param state: The state of the range coder.
    :param buf: The output buffer (encoding) or the input bytes (decoding).
    :param row0: For a block of lasers (laser_blocks.py): its first row in the lidar (the laser group of the context
                 is that of the row in the lidar).
    :param rows_total: The lasers of the lidar (0: all of mask).
    """
    num_firings, num_lasers = mask.shape
    total = rows_total if rows_total > 0 else num_lasers
    probs = np.full((GAP_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    for j in range(num_lasers):
        prev = 0
        last = -1
        while True:
            ctx = min(prev, 7) * 4 + ((j + row0) * 4) // total
            if decode:
                gap = dec_int(state, buf, probs, ctx, False)
                k = last + 1 + gap
            else:
                k = last + 1
                while k < num_firings and mask[k, j] == 0:
                    k += 1
                enc_int(state, buf, probs, ctx, k - last - 1, False)
            if k >= num_firings:
                break
            mask[k, j] = 1
            prev = k - last
            last = k


@njit(cache=True, nogil=True)
def code_range_grid2(qr, mask, known, best_of, decode, state, buf):
    """
    scan.code_range_grid() with two options. With known, the mask is coded in its own stream (code_gaps()) and not
    again here. With best_of, the range is predicted by the best of 7 predictors, chosen per laser by their decayed past
    errors (on this laser and half of those on the laser above). With both off this is scan.code_range_grid() (same
    stream).
    :param qr: <np.int64: K, L>. The quantized ranges (0: no point), filled in when decoding (zeros then).
    :param mask: <np.int64: K, L>. The mask, if known.
    :param known: Whether the mask is known.
    :param best_of: Whether to use the best-of predictor.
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
    score = np.zeros((num_lasers, NUM_CANDIDATES))
    cand = np.zeros(NUM_CANDIDATES, dtype=np.int64)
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
            if known:
                has_return = mask[k, j]
            else:
                ctx_mask = (valid_up[j] * 2 + valid_left) * 4 + (j * 4) // num_lasers
                if decode:
                    has_return = 1 - dec_bit(state, buf, probs_mask, ctx_mask, 0)
                else:
                    has_return = 1 if qr[k, j] > 0 else 0
                    enc_bit(state, buf, probs_mask, ctx_mask, 0, 1 - has_return)
            if has_return:
                activity = min(bit_length(abs(a - d) + abs(b - c)), 15)
                pred = a
                if best_of:
                    # The candidates. b2 and c2: the latest and the one but latest return of the laser above.
                    if j >= 1 and raw_b > 0:
                        b2 = raw_b
                        c2 = raw_c if raw_c > 0 else raw_b
                    elif j >= 1 and last[j - 1] > 0:
                        b2 = last[j - 1]
                        c2 = last2[j - 1] if last2[j - 1] > 0 else b2
                    else:
                        b2 = a
                        c2 = a
                    aa = a if a > 0 else b2
                    planar = aa + b2 - c2
                    if planar <= 0:
                        planar = aa
                    lo, hi = min(aa, b2), max(aa, b2)
                    med = lo if planar < lo else (hi if planar > hi else planar)
                    low = last[j + 1] if (j + 1 < num_lasers and last[j + 1] > 0) else aa
                    m3 = max(min(aa, b2), min(max(aa, b2), low))
                    lin = 2 * aa - (d if d > 0 else aa)
                    if lin <= 0:
                        lin = aa
                    cand[0] = aa
                    cand[1] = b2
                    cand[2] = planar
                    cand[3] = med
                    cand[4] = low
                    cand[5] = m3
                    cand[6] = lin
                    best = 0
                    best_score = score[j, 0] + (0.5 * score[j - 1, 0] if j >= 1 else 0.0)
                    for m in range(1, NUM_CANDIDATES):
                        s = score[j, m] + (0.5 * score[j - 1, m] if j >= 1 else 0.0)
                        if s < best_score:
                            best = m
                            best_score = s
                    pred = cand[best]
                ctx = activity * 16 + min(bit_length(pred), 15)
                if decode:
                    qr[k, j] = pred + dec_int(state, buf, probs_range, ctx, True)
                else:
                    enc_int(state, buf, probs_range, ctx, qr[k, j] - pred, True)
                if best_of:
                    v = qr[k, j]
                    for m in range(NUM_CANDIDATES):
                        score[j, m] = SCORE_DECAY * score[j, m] + min(abs(v - cand[m]), SCORE_CAP)
            valid_left = has_return
            valid_up[j] = has_return
        for j in range(num_lasers):
            if qr[k, j] > 0:
                last2[j] = last[j]
                last[j] = qr[k, j]


# ---------------------------------------------------------------------------------------------------------------------
# The coders of the mask, the range and the intensity.
# ---------------------------------------------------------------------------------------------------------------------

class ContextCoders:
    """ The context coders of the mask, the range and the intensity (one_pass.FastCoders codes the fast streams). """
    best_of = True                      # Whether the range coder has the best-of predictor.

    def code_range(self, qr: np.ndarray, mask: np.ndarray, known: bool, best_of: bool, decode: bool, state,
                   buf) -> None:
        code_range_grid2(qr, mask, known, best_of, decode, state, buf)

    def code_intensity(self, levels: np.ndarray, qr: np.ndarray, num_bits: int, decode: bool, state, buf) -> None:
        kernels.intensity_grid(levels, qr, num_bits, decode, state, buf, LEARNING_SHIFT)


# ---------------------------------------------------------------------------------------------------------------------
# The codec.
# ---------------------------------------------------------------------------------------------------------------------

def run_parts(threads, parts: list) -> list:
    """
    Run the parts of an encode that do not depend on each other: side by side on the threads, or one after the other.
    :param threads: The threads (laser_blocks.Threads), or None: one after the other in the calling thread.
    :param parts: The parts (functions without arguments).
    :return: Their results, in order. An error of a part is raised again, that of the first part in the list first.
    """
    if threads is None or threads.count == 1:
        return [part() for part in parts]

    saved = choices.current()

    def call(part):
        try:
            with choices.inherit(saved):      # The scope of the choices of the calling thread (choices.py).
                return True, part()
        except Exception as e:  # noqa: BLE001  (raised again below, in the order of the parts)
            return False, e
    results = threads.together([lambda part=part: call(part) for part in parts])
    for ok, value in results:
        if not ok:
            raise value
    return [value for _, value in results]


class StreamCoder(scan.ScanCoder):
    """ ScanCoder with the angle prediction along the scan, the gap mask and the best-of range predictor. """

    def __init__(self, setup: scan.SensorSetup, tol: float, coders: Optional[ContextCoders] = None,
                 allowed: int = PREDICT_EL | PREDICT_AZ | GAP_MASK | BEST_OF):
        """
        :param setup: The lidar and its fixed tables.
        :param tol: The maximum error of every point, in meters.
        :param coders: The coders of the range and the intensity (default: ContextCoders).
        :param allowed: The flags the encoder may use (0: the streams of ScanCoder).
        """
        super().__init__(setup, tol)
        self.coders = coders or ContextCoders()
        self.allowed = allowed if self.coders.best_of else allowed & ~BEST_OF
        self.last_flags = 0
        self.sectors = 1              # Spindle: the sectors of the sweep, where the prediction along the scan restarts.

    def _angle_args(self, model, coef: np.ndarray, num_firings: int) -> tuple:
        """ The arguments of angle_pass() that describe the direction model and the sensor position. """
        wave = np.ascontiguousarray(self.setup.wave_table(), dtype=np.float64)
        return (self.setup.num_lasers, model.q_firing.astype(np.int64), float(model.firing_offset),
                model.q_offset.astype(np.int64), model.q_elev.astype(np.int64), float(model.tilt[0]),
                float(model.tilt[1]), bool(model.tilt.any()), wave, bool(wave.any()), origins(coef, num_firings),
                np.ascontiguousarray(self._offsets()))

    def encode(self, points: np.ndarray, column: Optional[np.ndarray] = None, order: bool = True) -> bytes:
        """
        Encode a sweep.
        :param points: <np.float32: N, 5>. The original sweep in the order of the file: x, y, z, intensity, laser index.
                       With placeholders (nuScenes): the full grid, 32 points per firing.
        :param column: <np.int64: N>. The firing of every point in an organized cloud, or None.
        :param order: Whether to code the order.
        :return: The payload.
        """
        setup, tol = self.setup, self.tol
        num_lasers = setup.num_lasers
        b_r, b_t = split_budget(tol, float(np.float32(RADIAL_SHARE)))
        xyz_in = points[:, :3].astype(np.float64)
        rows = self._rows(points[:, 4])

        # Steps 1 to 4 as in ScanCoder.encode().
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
        if setup.placeholders:
            # The compiled fit of the sensor positions: the coefficients of direction.fit_origins().
            from . import kernels_encode
            coef = kernels_encode.fit_origins(grid).astype(np.float32)
        elif setup.fit_motion:
            coef = fit_motion(grid, present, self._offsets(), choices.setting('motion_steps', 4),
                              choices.setting('motion_sample', 30000)).astype(np.float32)
        else:
            coef = np.zeros((3, 3), dtype=np.float32)
        sensor = origins(coef.astype(np.float64), num_firings)
        if setup.placeholders:
            # The vectors from the sensor and their lengths in one compiled pass (polar_parts(), the values of
            # grid - (origin + offset) and np.linalg.norm()), then the angles with numpy.
            v, rxy, r = polar_parts(grid, np.repeat(np.arange(num_firings), num_lasers),
                                    np.tile(np.arange(num_lasers), num_firings), sensor, self._offsets())
            v = v.reshape(num_firings, num_lasers, 3)
            az = np.arctan2(v[..., 1], v[..., 0])
            el = np.arctan2(v[..., 2], rxy.reshape(num_firings, num_lasers))
            qr = np.round(r.reshape(num_firings, num_lasers) / (2 * b_r)).astype(np.int64)
            present_k = present_j = None
        else:
            # The range and the angles of the cells with a point only (a small part of the grid of a sparse lidar).
            # Every value is that of the computation on the whole grid (the same operations per element), and the
            # values of the empty cells are never read: fit_direction_model() and angle_pass() take the valid cells.
            present_k, present_j = np.nonzero(present)
            v, rxy, r = polar_parts(grid, present_k, present_j, sensor, self._offsets())
            az = np.zeros(present.shape)
            el = np.zeros(present.shape)
            az[present_k, present_j] = np.arctan2(v[:, 1], v[:, 0])
            el[present_k, present_j] = np.arctan2(v[:, 2], rxy)
            qr = np.zeros(present.shape, dtype=np.int64)
            qr[present_k, present_j] = np.maximum(np.round(r / (2 * b_r)).astype(np.int64), 1)
        scan.check_range_steps(qr, 2 * b_r)
        valid = qr > 0
        # The rest is three parts that only read the grids above: the angles (steps 4 to 6 and the order), the range and
        # the intensity (step 7). They run side by side on the threads of the encoder, or one after the other with one
        # thread. Each part computes the same values either way, so the payload does not depend on the threads. The
        # choices are recorded afterwards in the calling thread, in the order of the steps.
        fix_el, fix_az = choices.fixed('elevation', 'off'), choices.fixed('azimuth', 'off')
        fix_range = choices.fixed('range', 'plain')
        # spindle-fast: the encoder codes the streams in chunks only (SweepCoder._in_blocks()), not also here.
        skip = bool(choices.setting('chunks_only', False)) and fix_el is not None and fix_range is not None
        threads = getattr(self, 'threads', None)
        # The order needs the decoded points only in the order by the coded azimuth: else it is a part of its own.
        order_apart = order and setup.order_mode != 'azimuth'

        def each(fn, items: list) -> list:
            # fn of every item, side by side on the threads.
            return [fn(item) for item in items] if threads is None else threads.map(fn, items)

        def angles() -> tuple:
            """ Steps 4 to 6 and the order: the model, the angle corrections, the fallback points, the order. """
            if choices.setting('fast_model', False):
                # spindle-fast: the lasers fitted on a few firings (or a table of the configuration).
                self.last_model = scan.fast_direction_model(az, el - self._wave(az), valid, setup.laser_tables)
            else:
                self.last_model = fit_direction_model(az, el - self._wave(az), valid)
            model_bytes = model_to_bytes(self.last_model, setup.laser_tables)
            model = model_from_bytes(model_bytes, num_firings, setup.laser_tables)
            self.coded_model = model          # For the order by the coded azimuth (scan.azimuth_order()).

            # Step 5: the corrections, with and without the prediction along the scan. The smaller stream wins.
            cells = np.arange(num_firings * num_lasers) if setup.placeholders else np.flatnonzero(present.ravel())
            args = self._angle_args(model, coef.astype(np.float64), num_firings)
            sector = sector_of_firings(num_firings, self.sectors)[1] if self.sectors > 1 else None
            qr_flat = np.ascontiguousarray(qr.ravel())
            ctx = None if skip else range_contexts(qr[valid])
            flags = 0
            streams = {}
            decoded = {}           # The decoded points of every try, reused below.
            records = []
            from . import encode_streams
            if fix_el is not None:
                # The flags fixed per lidar (choices.py): one pass with them, the values of that try of the search.
                use_el = bool(self.allowed & PREDICT_EL) and fix_el == 'on'
                use_az = bool(self.allowed & PREDICT_AZ) and fix_az == 'on'
                qel, qaz = np.zeros(qr.size, dtype=np.int64), np.zeros(qr.size, dtype=np.int64)
                hat = angle_pass(cells, *args, qr_flat, qel, qaz, az.ravel(), el.ravel(), use_el, use_az, False, b_r,
                                 b_t, sector)
                if skip:
                    el_bytes = az_bytes = b''
                    xyz_hat = None              # spindle-fast: the decoded points of the cells only (hat), below.
                else:
                    xyz_hat = np.zeros((num_firings * num_lasers, 3))
                    xyz_hat[cells] = hat
                    el_bytes = encode_streams.ints_stream(qel[valid.ravel()], ctx, 16)
                    az_bytes = encode_streams.ints_stream(qaz[valid.ravel()], ctx, 16)
                flags |= (PREDICT_EL if use_el else 0) | (PREDICT_AZ if use_az else 0)
                records.append(('elevation', 'on' if use_el else 'off'))
                records.append(('azimuth', 'on' if use_az else 'off'))
                use_el = use_az = None
            else:
                # Both passes in one loop: the values of angle_pass() with both flags off and with both on.
                q = [np.zeros(qr.size, dtype=np.int64) for _ in range(4)]
                both, trig = angle_pass_both(cells, *args, qr_flat, *q, az.ravel(), el.ravel(), b_r, b_t, sector)
                coded = each(lambda values: encode_streams.ints_stream(values[valid.ravel()], ctx, 16), q)
                for predict in (False, True):
                    decoded[predict] = both[int(predict)]
                    streams[predict] = (q[2 * predict], q[2 * predict + 1], coded[2 * predict], coded[2 * predict + 1])
                use_el = bool(self.allowed & PREDICT_EL) and len(streams[True][2]) < len(streams[False][2])
                use_az = bool(self.allowed & PREDICT_AZ) and len(streams[True][3]) < len(streams[False][3])
                records.append(('elevation', 'on' if use_el else 'off',
                                {'off': len(streams[False][2]), 'on': len(streams[True][2])}))
                records.append(('azimuth', 'on' if use_az else 'off',
                                {'off': len(streams[False][3]), 'on': len(streams[True][3])}))
                flags |= (PREDICT_EL if use_el else 0) | (PREDICT_AZ if use_az else 0)
                qel, el_bytes = streams[use_el][0], streams[use_el][2]
                qaz, az_bytes = streams[use_az][1], streams[use_az][3]
                xyz_hat = np.zeros((num_firings * num_lasers, 3))
            if use_el is None:
                pass
            elif use_el == use_az:
                # Decoding with the corrections of one try gives the points that try computed (the same arithmetic).
                xyz_hat[cells] = decoded[use_el]
            else:
                # Decoding with the elevation of one try and the azimuth of the other gives the angles of those tries
                # (angle_mix() puts the points together, the values of angle_pass() in decode mode).
                xyz_hat[cells] = angle_mix(cells, num_lasers, args[10], args[11], qr_flat, b_r, trig[int(use_el)],
                                           trig[int(use_az)])
            if xyz_hat is None:
                # spindle-fast: step 6 and the order from the decoded points of the cells (the same values).
                if present_k is None:
                    err = np.linalg.norm(hat - grid.reshape(-1, 3)[cells], axis=1)
                else:
                    err = np.linalg.norm(hat - grid[present_k, present_j], axis=1)
                idx = cells[err > tol * MARGIN]
                fallback = np.round(grid.reshape(-1, 3)[idx].astype(np.float64) / tol).astype(np.int64)
                order_bytes = b''
                if order and not order_apart:
                    xyz_dec = np.zeros((num_firings * num_lasers, 3))
                    xyz_dec[cells] = hat
                    if len(idx) > 0:
                        xyz_dec[idx] = fallback * tol
                    order_bytes = self._encode_order(firing, rows, xyz_dec[cell])
                return model_bytes, flags, qel, qaz, el_bytes, az_bytes, idx, fallback, order_bytes, records
            xyz_hat = xyz_hat.reshape(num_firings, num_lasers, 3)

            # Step 6: the points that are still too far off.
            if present_k is None:
                err = np.where(present, np.linalg.norm(xyz_hat - grid, axis=2), 0).ravel()
                idx = np.nonzero(err > tol * MARGIN)[0]
            else:
                # The cells with a point only (as above): the same errors, in the same order.
                err = np.linalg.norm(xyz_hat[present_k, present_j] - grid[present_k, present_j], axis=1)
                idx = cells[err > tol * MARGIN]
            fallback = np.round(grid.reshape(-1, 3)[idx].astype(np.float64) / tol).astype(np.int64)

            # The order of the points, as in ScanCoder.
            xyz_dec = xyz_hat.reshape(-1, 3).copy()
            if len(idx) > 0:
                xyz_dec[idx] = fallback * tol
            order_bytes = self._encode_order(firing, rows, xyz_dec[cell]) if order and not order_apart else b''
            return model_bytes, flags, qel, qaz, el_bytes, az_bytes, idx, fallback, order_bytes, records

        def ranges() -> tuple:
            """ Step 7: the mask and the range (every allowed combination, the smallest wins). """
            from . import encode_streams
            mask = valid.astype(np.int64)
            best = None
            # The coders of the fast streams code all choices in one pass (the same streams, see one_pass.FastCoders).
            tries = [(gap, best_of) for gap in (False, True) if not gap or self.allowed & GAP_MASK
                     for best_of in (False, True) if not best_of or self.allowed & BEST_OF]
            if fix_range is not None:
                # Fixed per lidar (choices.py): only that combination (the plain range if it is not allowed).
                tries = [t for t in tries if RANGE_TRIES[t] == fix_range] or tries[:1]
                if skip:
                    # The chunks code the streams (laser_blocks.py): only the choice is needed here.
                    gap, best_of = tries[0]
                    return mask, gap, best_of, b'', b'', ('range', RANGE_TRIES[tries[0]], None)
            at_once = getattr(self.coders, 'code_range_tries', None)
            tried = at_once(qr, mask, tries) if at_once is not None else None
            gap_bytes = None
            sizes = {}
            for gap, best_of in tries:
                if gap and gap_bytes is None:
                    gap_bytes = encode_streams.gap_stream(mask, 0, 0).tobytes()
                mask_bytes = gap_bytes if gap else b''
                if tried is not None:
                    range_bytes = tried[(gap, best_of)]
                else:
                    state, out = enc_init(64 + 8 * qr.size)
                    self.coders.code_range(np.ascontiguousarray(qr), mask, gap, best_of, False, state, out)
                    range_bytes = enc_finish(state, out).tobytes()
                size = len(mask_bytes) + len(range_bytes)
                sizes[RANGE_TRIES[(gap, best_of)]] = size
                if best is None or size < best[0]:
                    best = (size, gap, best_of, mask_bytes, range_bytes)
            _, gap, best_of, mask_bytes, range_bytes = best
            record = ('range', RANGE_TRIES[(gap, best_of)], sizes if fix_range is None else None)
            return mask, gap, best_of, mask_bytes, range_bytes, record

        def intensity() -> tuple:
            """ Step 7: the intensity levels and their stream. """
            levels = np.zeros(num_firings * num_lasers, dtype=np.int64)
            if not setup.placeholders:
                self._set_levels(setup.intensity_levels)
                quantized = self.quantizer.values(self.quantizer.indices(points[:, 3]))
                if self.levels < 16 and spearman(points[:, 3], quantized) < MIN_RHO:
                    self._set_levels(16)
            levels[cell] = self.quantizer.indices(points[:, 3])
            levels = levels.reshape(num_firings, num_lasers)
            stream_of = getattr(self.coders, 'intensity_bytes', None)
            if skip:
                # The chunks code the stream: only the levels are needed here (moved by the intensity RDO, if on).
                rdo = getattr(self.coders, '_rdo', None)
                if rdo is not None:
                    rdo(levels, qr, self.num_bits)
                intensity_bytes = b''
            elif stream_of is not None:
                # The faster coder: the same bytes as code_intensity(). It may change the levels in place (RDO).
                intensity_bytes = stream_of(levels, qr, self.num_bits)
            else:
                state, out = enc_init(64 + 8 * qr.size)
                self.coders.code_intensity(np.ascontiguousarray(levels), qr, self.num_bits, False, state, out)
                intensity_bytes = enc_finish(state, out).tobytes()
            return levels, intensity_bytes

        def order_part() -> bytes:
            """ The order of the points, as in ScanCoder. """
            return self._encode_order(firing, rows, None)

        parts = run_parts(threads, [angles, ranges, intensity] + ([order_part] if order_apart else []))
        model_bytes, flags, qel, qaz, el_bytes, az_bytes, idx, fallback, order_bytes, records = parts[0]
        if order_apart:
            order_bytes = parts[3]
        mask, gap, best_of, mask_bytes, range_bytes, range_record = parts[1]
        levels, intensity_bytes = parts[2]
        for record in records + [range_record]:
            choices.record(*record)
        flags |= (GAP_MASK if gap else 0) | (BEST_OF if best_of else 0)
        value_bytes = [mask_bytes, range_bytes, el_bytes, az_bytes, intensity_bytes]
        # The grids behind the streams, for an encoder that codes them in another layout (in chunks, laser_blocks.py).
        self.last_grids = {'qr': qr, 'mask': mask, 'qel': qel.reshape(num_firings, num_lasers),
                           'qaz': qaz.reshape(num_firings, num_lasers), 'levels': levels, 'gap': gap,
                           'best_of': best_of}
        blobs = [coef.tobytes()] + model_bytes + value_bytes + [encode_ints(idx), encode_ints(fallback.ravel()),
                                                                order_bytes]
        payload = pack(blobs, struct.pack('<dIfBB', tol, num_firings, np.float32(RADIAL_SHARE), self.levels & 255, flags))
        self.last_flags = flags
        self.last_sizes = {'model': 36 + sum(len(b) for b in model_bytes), 'mask': len(mask_bytes),
                           'range_mask': len(mask_bytes) + len(range_bytes), 'elevation': len(el_bytes),
                           'azimuth': len(az_bytes), 'angles': len(el_bytes) + len(az_bytes),
                           'intensity': len(intensity_bytes), 'fallback': len(blobs[-3]) + len(blobs[-2]),
                           'fallback_points': int(len(idx)), 'order': len(order_bytes),
                           'container': len(payload) - sum(len(b) for b in blobs)}
        return payload
