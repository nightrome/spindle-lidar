# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
A fast decoder for the payload of StreamCoder (coding.py), and the fast streams of the encoder.

decode_pass() decodes all streams of a sweep in one pass over the cells, firing by firing (the order of all streams but
the gap mask, which decode_gaps() decodes first):
1. The state of each range coder lives in local variables, so numba keeps it in registers. The binary decisions, the
   integers and the range predictor are written out in the loop, because numba runs an inlined function that takes
   arrays (such as _bit() or _predict()) slower than the same code in the loop.
2. The points are computed on the way. The sine and cosine of the firing azimuths and of the laser angles are computed
   once per sweep (tables), and the small corrections of the angles go through the angle sum formulas with a short
   polynomial. Where a correction is large, the exact functions are used. The decoded points differ from those of
   coding.angle_pass() by less than 1e-9 m.
3. The output (x, y, z, intensity, laser) is written in the pass, and the canonical order (firing by firing or laser by
   laser) comes from counts made in the pass.
A payload whose order is not a canonical one (for example the azimuth order) is decoded in the order of the cells, and
its order is decoded afterwards (SweepCoder in codec.py).

The fast streams (FastCoders) code the low bits of a range residual as equiprobable bits, and the intensity of the
cells with a return only, without a mixer. OnePassCoder is StreamCoder with the fast streams and the tables of the
decoder.
"""

import math
import os
from typing import Optional

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))

from . import coding
from .coding import GAP_CONTEXTS, NUM_CANDIDATES, SCORE_CAP, SCORE_DECAY
from . import scan
from . import kernels_decode as kernels
from .scan import LASER_LAYOUT_KEY, MASK_CONTEXTS, RANGE_CONTEXTS
from .entropy import (INT_PREFIX, INT_SIGN, INT_SIZE, INT_SUFFIX, INT_ZERO, MAX_EXP,  # noqa: E402
                                          PROB_INIT, _shift_low, enc_bit)
from .direction import ANGLE_RES, FIRING_RES

MASK32 = 0xFFFFFFFF
TOP = 1 << 24
PAD = 64                      # Zero bytes after every stream, so that the decoder never reads past the end.
SMALL = 0.05                  # Angle corrections up to this (radians) use the polynomial, larger ones the exact sine.
FAST_FORMAT = 16              # The flag of the fast streams (see FastCoders).
FAST_RATE = 4                 # The fast streams: the intensity probability is the mean of a fast and a slow one.
SLOW_RATE = 6
ADAPT_BITS = 2                # The fast streams: the adaptive bits of a range residual below its leading bit.
ORDER_CELLS, ORDER_FIRINGS, ORDER_LASERS = 0, 1, 2   # The canonical orders the pass can write.
STRETCH16 = kernels.STRETCH.astype(np.int16)   # The tables of the mixer, small enough for the first level cache.
SQUASH16 = kernels.SQUASH.astype(np.int16)


# ---------------------------------------------------------------------------------------------------------------------
# The range decoders, with the state in local variables.
# ---------------------------------------------------------------------------------------------------------------------

@njit(inline='always')
def _init(data):
    """ The state (code, range, position) of a stream, as dec_init() of entropy.py. """
    code = 0
    for i in range(5):
        code = ((code << 8) | np.int64(data[i])) & MASK32
    return code, MASK32, 5


@njit(inline='always')
def _bit(code, rng, pos, data, probs, ctx, idx):
    """ dec_bit() of entropy.py. :return: (bit, code, range, position). """
    p = np.int64(probs[ctx, idx])
    bound = (rng >> 11) * p
    # Without branches: sel is all ones for a 1, zero for a 0.
    bit = np.int64(code >= bound)
    sel = -bit
    code -= bound & sel
    rng = bound + ((rng - 2 * bound) & sel)
    probs[ctx, idx] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
    while rng < TOP:
        rng = (rng << 8) & MASK32
        code = ((code << 8) | np.int64(data[pos])) & MASK32
        pos += 1
    return bit, code, rng, pos


@njit(inline='always')
def _int(code, rng, pos, data, probs, ctx, signed):
    """ dec_int() of entropy.py. :return: (value, code, range, position). """
    bit, code, rng, pos = _bit(code, rng, pos, data, probs, ctx, 0)
    if bit == 0:
        return 0, code, rng, pos
    negative = 0
    if signed:
        negative, code, rng, pos = _bit(code, rng, pos, data, probs, ctx, 1)
    e = 1
    while e < MAX_EXP:
        bit, code, rng, pos = _bit(code, rng, pos, data, probs, ctx, INT_PREFIX + e - 1)
        if bit == 0:
            break
        e += 1
    m = 1
    base = INT_SUFFIX + min(e - 1, MAX_EXP - 1) * MAX_EXP
    for i in range(e - 2, -1, -1):
        bit, code, rng, pos = _bit(code, rng, pos, data, probs, ctx, base + i)
        m = (m << 1) | bit
    return (-m if negative else m), code, rng, pos


@njit(inline='always')
def _int_fast(code, rng, pos, data, probs, ctx):
    """
    A signed integer of the fast streams (enc_int_fast()): as dec_int(), but only the ADAPT_BITS bits below the leading
    bit are adaptive. The lower bits are equiprobable and read at once. :return: (value, code, range, position).
    """
    bit, code, rng, pos = _bit(code, rng, pos, data, probs, ctx, 0)
    if bit == 0:
        return 0, code, rng, pos
    negative, code, rng, pos = _bit(code, rng, pos, data, probs, ctx, 1)
    e = 1
    while e < MAX_EXP:
        bit, code, rng, pos = _bit(code, rng, pos, data, probs, ctx, INT_PREFIX + e - 1)
        if bit == 0:
            break
        e += 1
    m = 1
    base = INT_SUFFIX + min(e - 1, MAX_EXP - 1) * MAX_EXP
    rest = max(e - 1 - ADAPT_BITS, 0)
    for i in range(e - 2, rest - 1, -1):
        bit, code, rng, pos = _bit(code, rng, pos, data, probs, ctx, base + i)
        m = (m << 1) | bit
    while rest > 0:
        num = min(rest, 16)
        rest -= num
        rng = rng >> num
        v = code // rng
        code -= v * rng
        m = (m << num) | v
        while rng < TOP:
            rng = (rng << 8) & MASK32
            code = ((code << 8) | np.int64(data[pos])) & MASK32
            pos += 1
    return (-m if negative else m), code, rng, pos


BIT_LENGTH8 = np.array([int(v).bit_length() for v in range(256)], dtype=np.int64)


@njit(inline='always')
def _bit_length(x):
    """ The number of bits of x (0 for x <= 0), with three comparisons and one table lookup instead of a loop. """
    x = max(x, 0)
    t = np.int64(x >= 4294967296) * 32
    x >>= t
    n = t
    t = np.int64(x >= 65536) * 16
    x >>= t
    n += t
    t = np.int64(x >= 256) * 8
    x >>= t
    return n + t + BIT_LENGTH8[x]


@njit(cache=True, nogil=True)
def decode_gaps(data, num_firings, num_lasers, row0=0, rows_total=0):
    """
    Decode the gap mask of coding.code_gaps(): the cells with a point, from the gaps between the points of each laser.
    :param data: <np.uint8>. The stream, padded with zeros.
    :param num_firings: The number of firings K.
    :param num_lasers: The number of lasers L.
    :param row0: For a block of lasers (laser_blocks.py): its first row in the lidar (the laser group of the context
                 is that of the row in the lidar).
    :param rows_total: The lasers of the lidar (0: num_lasers).
    :return: <np.uint8: K, L>. The mask.
    """
    mask = np.zeros((num_firings, num_lasers), dtype=np.uint8)
    probs = np.full((GAP_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    code, rng, pos = _init(data)
    total = rows_total if rows_total > 0 else num_lasers
    for j in range(num_lasers):
        prev = 0
        last = -1
        while True:
            ctx = min(prev, 7) * 4 + ((j + row0) * 4) // total
            gap, code, rng, pos = _int(code, rng, pos, data, probs, ctx, False)
            k = last + 1 + gap
            if k >= num_firings:
                break
            mask[k, j] = 1
            prev = k - last
            last = k
    return mask


# ---------------------------------------------------------------------------------------------------------------------
# Sine and cosine of a small angle.
# ---------------------------------------------------------------------------------------------------------------------

@njit(inline='always')
def _sincos_small(x):
    """ Sine and cosine of |x| <= SMALL by their series (the error is below 1e-17), with multiplications only. """
    x2 = x * x
    s = x + x * x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0)))
    c = 1.0 + x2 * (-0.5 + x2 * (1.0 / 24.0 + x2 * (-1.0 / 720.0 + x2 * (1.0 / 40320.0))))
    return s, c


@njit(inline='always')
def _rotate(s0, c0, x):
    """ Sine and cosine of a + x from those of a. """
    if abs(x) <= SMALL:
        s, c = _sincos_small(x)
    else:
        s, c = math.sin(x), math.cos(x)
    return s0 * c + c0 * s, c0 * c - s0 * s


# ---------------------------------------------------------------------------------------------------------------------
# The range predictor of coding.code_range_grid2().
# ---------------------------------------------------------------------------------------------------------------------

@njit(inline='always')
def _predict(j, num_lasers, last, last2, qrow, score, cand, best_of):
    """
    The prediction and the context of the range of a cell, as coding.code_range_grid2().
    :param j: The row.
    :param num_lasers: The number of lasers L.
    :param last: <np.int64: L + 1>. The latest return of every laser before this firing.
    :param last2: <np.int64: L + 1>. The one but latest return.
    :param qrow: <np.int64: L>. The ranges of this firing (rows below j) and of the last firing (the others).
    :param score: <np.float64: L, 7>. The decayed past errors of the candidates.
    :param cand: <np.int64: 7>. The candidates, filled in.
    :param best_of: Whether to use the best-of predictor.
    :return: (prediction, context).
    """
    raw_a = last[j]
    raw_b = qrow[j - 1] if j >= 1 else 0
    raw_c = last[j - 1] if j >= 1 else 0
    raw_d = last2[j]
    a = raw_a if raw_a > 0 else raw_b
    b = raw_b if raw_b > 0 else a
    c = raw_c if raw_c > 0 else a
    d = raw_d if raw_d > 0 else a
    activity = min(_bit_length(abs(a - d) + abs(b - c)), 15)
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
        lo = min(aa, b2)
        hi = max(aa, b2)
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
    return pred, activity * 16 + min(_bit_length(pred), 15)


@njit(inline='always')
def _scores(j, q, score, cand):
    """ Update the past errors of the candidates of row j with the decoded range q. """
    for m in range(NUM_CANDIDATES):
        score[j, m] = SCORE_DECAY * score[j, m] + min(abs(q - cand[m]), SCORE_CAP)


# ---------------------------------------------------------------------------------------------------------------------
# The pass.
# ---------------------------------------------------------------------------------------------------------------------

@njit(cache=True, nogil=True, error_model='numpy')
def decode_pass(num_firings, num_lasers, gap_mask, mask, best_of, predict_el, predict_az, placeholders,
                d_range, d_el, d_az, d_int, num_bits, learning_shift, level_values, ring,
                q_firing, firing_offset, q_offset, q_elev, tilt0, tilt1, wave, has_tilt_wave, origin, offsets,
                b_r, b_t, order, row_order, fast_format, row0=0, rows_total=0):
    """
    Decode the range (with the mask), the angle corrections and the intensity of all cells in one pass, firing by
    firing, and write the points. The streams are those of coding.code_range_grid2(), kernels.decode_angles() and
    kernels.intensity_grid(), or the fast streams of FastCoders. The points are those of coding.angle_pass().
    :param num_firings: The number of firings K.
    :param num_lasers: The number of lasers L.
    :param gap_mask: Whether the mask is coded in its own stream (decode_gaps()).
    :param mask: <np.uint8: K, L>. The mask, if gap_mask.
    :param best_of: Whether the range uses the best-of predictor.
    :param predict_el: Whether the elevation correction is predicted along the scan.
    :param predict_az: Whether the azimuth correction is predicted along the scan.
    :param placeholders: Whether every cell is written (nuScenes), else only the cells with a return.
    :param d_range: <np.uint8>. The stream of the range (and the mask), padded. The same for d_el, d_az, d_int.
    :param num_bits: The number of bits of an intensity level.
    :param learning_shift: The learning rate of the mixer.
    :param level_values: <np.float32: levels>. The intensity of every level.
    :param ring: <np.float32: L>. The laser index of every row.
    :param q_firing: <np.int64: K>. The firing azimuths in steps of FIRING_RES.
    :param firing_offset: The common offset of the firing azimuths, in steps.
    :param q_offset: <np.int64: L>. The azimuth offsets of the lasers in steps of ANGLE_RES.
    :param q_elev: <np.int64: L>. The elevations of the lasers in steps of ANGLE_RES.
    :param tilt0: The tilt of the spin axis (cosine part), 0 if none.
    :param tilt1: The tilt of the spin axis (sine part), 0 if none.
    :param wave: <np.float64: L, 4>. The elevation wave of every laser (zeros if none).
    :param has_tilt_wave: Whether there is a tilt or a wave.
    :param origin: <np.float64: K, 3>. The sensor position of every firing.
    :param offsets: <np.float64: L, 3>. The offset of every laser.
    :param b_r: The range budget.
    :param b_t: The budget of each angle.
    :param order: ORDER_CELLS, ORDER_FIRINGS or ORDER_LASERS: the canonical order of the output (see :return:).
    :param row_order: <np.int64: L>. The rows by their order key.
    :param fast_format: Whether the streams are those of FastCoders.
    :param row0: For a block of lasers (laser_blocks.py): its first row in the lidar. The laser groups of the
                 contexts are those of the rows in the lidar.
    :param rows_total: The lasers of the lidar (0: num_lasers).
    :return: (<np.float32: M, 5> the points, firing by firing (ORDER_FIRINGS: in row_order within a firing, else by
              row), <np.int64: M> their cells, <np.int64: M> for ORDER_LASERS the canonical order as indices into the
              points (else empty), <np.uint8: K, L> the cells with a return).
    """
    L = num_lasers
    total = num_firings * L
    pts = np.empty((total, 5), dtype=np.float32)
    cells = np.empty(total, dtype=np.int64)
    valid = np.zeros((num_firings, L), dtype=np.uint8)
    fb = np.empty((L, 4), dtype=np.float32)
    has = np.zeros(L, dtype=np.bool_)
    row_count = np.zeros(L, dtype=np.int64)
    # The laser group of every row in the contexts: a quarter and a 32nd of the lasers of the lidar.
    total_rows = rows_total if rows_total > 0 else L
    group4 = np.empty(L, dtype=np.int64)
    group32 = np.empty(L, dtype=np.int64)
    for j in range(L):
        group4[j] = ((j + row0) * 4) // total_rows
        group32[j] = ((j + row0) * 32) // total_rows

    # The coders.
    rc, rr, rp = _init(d_range)
    ec, er, ep = _init(d_el)
    ac, ar, ap = _init(d_az)
    ic, ir, ip = _init(d_int)
    probs_mask = np.full((MASK_CONTEXTS, 1), PROB_INIT, dtype=np.uint16)
    probs_range = np.full((RANGE_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    probs_el = np.full((16, INT_SIZE), PROB_INIT, dtype=np.uint16)
    probs_az = np.full((16, INT_SIZE), PROB_INIT, dtype=np.uint16)
    slots = 1 << num_bits
    p16 = np.full((2, 512, slots), kernels.INIT_P16, dtype=np.uint16)
    w = np.full((slots, 2), (1 << 16) // 2, dtype=np.int64)
    p1 = np.full((1024, slots), 1 << 15, dtype=np.uint16)
    p2 = np.full((1024, slots), 1 << 15, dtype=np.uint16)
    stretch = STRETCH16
    squash = SQUASH16
    prob_one = kernels.PROB_ONE
    prob_bits = kernels.PROB_BITS
    rate = kernels.RATE_SHIFT

    # The state of the predictors.
    last = np.zeros(L + 1, dtype=np.int64)
    last2 = np.zeros(L + 1, dtype=np.int64)
    valid_up = np.zeros(L, dtype=np.int64)
    score = np.zeros((L, NUM_CANDIDATES))
    cand = np.zeros(NUM_CANDIDATES, dtype=np.int64)
    qrow = np.zeros(L, dtype=np.int64)
    level_up = np.zeros(L, dtype=np.int64)
    last_el = np.zeros(L)
    last_az = np.zeros(L)

    # The tables of the angles.
    sin_off = np.empty(L)
    cos_off = np.empty(L)
    el0 = np.empty(L)
    sin_el0 = np.empty(L)
    cos_el0 = np.empty(L)
    for j in range(L):
        a = q_offset[j] * ANGLE_RES
        sin_off[j] = math.sin(a)
        cos_off[j] = math.cos(a)
        el0[j] = q_elev[j] * ANGLE_RES + 0.0
        sin_el0[j] = math.sin(el0[j])
        cos_el0[j] = math.cos(el0[j])
    two_bt = 2 * b_t
    two_br = 2 * b_r

    n = 0
    for k in range(num_firings):
        firing = (q_firing[k] + firing_offset) * FIRING_RES
        sf = math.sin(firing)
        cf = math.cos(firing)
        valid_left = 0
        for j in range(L):
            # The range, as coding.code_range_grid2().
            if gap_mask:
                has_return = np.int64(mask[k, j])
            else:
                ctx_mask = (valid_up[j] * 2 + valid_left) * 4 + group4[j]
                # _bit(), written out.
                p = np.int64(probs_mask[ctx_mask, 0])
                bound = (rr >> 11) * p
                bit = np.int64(rc >= bound)
                sel = -bit
                rc -= bound & sel
                rr = bound + ((rr - 2 * bound) & sel)
                probs_mask[ctx_mask, 0] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                while rr < TOP:
                    rr = (rr << 8) & MASK32
                    rc = ((rc << 8) | np.int64(d_range[rp])) & MASK32
                    rp += 1
                has_return = 1 - bit
            q = 0
            if has_return:
                # The prediction and context of _predict(), written out: numba runs an inlined function that takes
                # arrays slower than the same code in the loop.
                raw_a = last[j]
                raw_b = qrow[j - 1] if j >= 1 else 0
                raw_c = last[j - 1] if j >= 1 else 0
                raw_d = last2[j]
                a_p = raw_a if raw_a > 0 else raw_b
                b_p = raw_b if raw_b > 0 else a_p
                c_p = raw_c if raw_c > 0 else a_p
                d_p = raw_d if raw_d > 0 else a_p
                activity = min(_bit_length(abs(a_p - d_p) + abs(b_p - c_p)), 15)
                pred = a_p
                if best_of:
                    if j >= 1 and raw_b > 0:
                        b2 = raw_b
                        c2 = raw_c if raw_c > 0 else raw_b
                    elif j >= 1 and last[j - 1] > 0:
                        b2 = last[j - 1]
                        c2 = last2[j - 1] if last2[j - 1] > 0 else b2
                    else:
                        b2 = a_p
                        c2 = a_p
                    aa = a_p if a_p > 0 else b2
                    planar = aa + b2 - c2
                    if planar <= 0:
                        planar = aa
                    lo = min(aa, b2)
                    hi = max(aa, b2)
                    med = lo if planar < lo else (hi if planar > hi else planar)
                    low = last[j + 1] if (j + 1 < L and last[j + 1] > 0) else aa
                    m3 = max(min(aa, b2), min(max(aa, b2), low))
                    lin = 2 * aa - (d_p if d_p > 0 else aa)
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
                        sc = score[j, m] + (0.5 * score[j - 1, m] if j >= 1 else 0.0)
                        if sc < best_score:
                            best = m
                            best_score = sc
                    pred = cand[best]
                ctx = activity * 16 + min(_bit_length(pred), 15)
                if fast_format:
                    # _int_fast(), written out (the zero flag, the sign, the exponent prefix, ADAPT_BITS adaptive bits
                    # below the leading bit, the other bits at once). Every decision is _bit() written out.
                    v = 0
                    p = np.int64(probs_range[ctx, 0])
                    bound = (rr >> 11) * p
                    bit = np.int64(rc >= bound)
                    sel = -bit
                    rc -= bound & sel
                    rr = bound + ((rr - 2 * bound) & sel)
                    probs_range[ctx, 0] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                    while rr < TOP:
                        rr = (rr << 8) & MASK32
                        rc = ((rc << 8) | np.int64(d_range[rp])) & MASK32
                        rp += 1
                    if bit:
                        p = np.int64(probs_range[ctx, 1])
                        bound = (rr >> 11) * p
                        negative = np.int64(rc >= bound)
                        sel = -negative
                        rc -= bound & sel
                        rr = bound + ((rr - 2 * bound) & sel)
                        probs_range[ctx, 1] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                        while rr < TOP:
                            rr = (rr << 8) & MASK32
                            rc = ((rc << 8) | np.int64(d_range[rp])) & MASK32
                            rp += 1
                        e = 1
                        while e < MAX_EXP:
                            idx = INT_PREFIX + e - 1
                            p = np.int64(probs_range[ctx, idx])
                            bound = (rr >> 11) * p
                            bit = np.int64(rc >= bound)
                            sel = -bit
                            rc -= bound & sel
                            rr = bound + ((rr - 2 * bound) & sel)
                            probs_range[ctx, idx] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                            while rr < TOP:
                                rr = (rr << 8) & MASK32
                                rc = ((rc << 8) | np.int64(d_range[rp])) & MASK32
                                rp += 1
                            if bit == 0:
                                break
                            e += 1
                        m = 1
                        base = INT_SUFFIX + min(e - 1, MAX_EXP - 1) * MAX_EXP
                        rest = max(e - 1 - ADAPT_BITS, 0)
                        for i in range(e - 2, rest - 1, -1):
                            idx = base + i
                            p = np.int64(probs_range[ctx, idx])
                            bound = (rr >> 11) * p
                            bit = np.int64(rc >= bound)
                            sel = -bit
                            rc -= bound & sel
                            rr = bound + ((rr - 2 * bound) & sel)
                            probs_range[ctx, idx] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                            while rr < TOP:
                                rr = (rr << 8) & MASK32
                                rc = ((rc << 8) | np.int64(d_range[rp])) & MASK32
                                rp += 1
                            m = (m << 1) | bit
                        while rest > 0:
                            num = min(rest, 16)
                            rest -= num
                            rr = rr >> num
                            chunk = rc // rr
                            rc -= chunk * rr
                            m = (m << num) | chunk
                            while rr < TOP:
                                rr = (rr << 8) & MASK32
                                rc = ((rc << 8) | np.int64(d_range[rp])) & MASK32
                                rp += 1
                        v = -m if negative else m
                else:
                    v, rc, rr, rp = _int(rc, rr, rp, d_range, probs_range, ctx, True)
                q = pred + v
                if best_of:
                    # _scores(), written out.
                    for m in range(NUM_CANDIDATES):
                        score[j, m] = SCORE_DECAY * score[j, m] + min(abs(q - cand[m]), SCORE_CAP)
            qrow[j] = q
            valid_left = has_return
            valid_up[j] = has_return

            # The angle corrections, as kernels.decode_angles().
            qel = 0
            qaz = 0
            if q > 0:
                ctx = min(_bit_length(q), 15)
                # _int() of the elevation correction, written out.
                p = np.int64(probs_el[ctx, 0])
                bound = (er >> 11) * p
                bit = np.int64(ec >= bound)
                sel = -bit
                ec -= bound & sel
                er = bound + ((er - 2 * bound) & sel)
                probs_el[ctx, 0] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                while er < TOP:
                    er = (er << 8) & MASK32
                    ec = ((ec << 8) | np.int64(d_el[ep])) & MASK32
                    ep += 1
                if bit:
                    p = np.int64(probs_el[ctx, 1])
                    bound = (er >> 11) * p
                    negative = np.int64(ec >= bound)
                    sel = -negative
                    ec -= bound & sel
                    er = bound + ((er - 2 * bound) & sel)
                    probs_el[ctx, 1] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                    while er < TOP:
                        er = (er << 8) & MASK32
                        ec = ((ec << 8) | np.int64(d_el[ep])) & MASK32
                        ep += 1
                    e = 1
                    while e < MAX_EXP:
                        idx = INT_PREFIX + e - 1
                        p = np.int64(probs_el[ctx, idx])
                        bound = (er >> 11) * p
                        bit = np.int64(ec >= bound)
                        sel = -bit
                        ec -= bound & sel
                        er = bound + ((er - 2 * bound) & sel)
                        probs_el[ctx, idx] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                        while er < TOP:
                            er = (er << 8) & MASK32
                            ec = ((ec << 8) | np.int64(d_el[ep])) & MASK32
                            ep += 1
                        if bit == 0:
                            break
                        e += 1
                    m = 1
                    base = INT_SUFFIX + min(e - 1, MAX_EXP - 1) * MAX_EXP
                    for i in range(e - 2, -1, -1):
                        idx = base + i
                        p = np.int64(probs_el[ctx, idx])
                        bound = (er >> 11) * p
                        bit = np.int64(ec >= bound)
                        sel = -bit
                        ec -= bound & sel
                        er = bound + ((er - 2 * bound) & sel)
                        probs_el[ctx, idx] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                        while er < TOP:
                            er = (er << 8) & MASK32
                            ec = ((ec << 8) | np.int64(d_el[ep])) & MASK32
                            ep += 1
                        m = (m << 1) | bit
                    qel = -m if negative else m
                # _int() of the azimuth correction, written out.
                p = np.int64(probs_az[ctx, 0])
                bound = (ar >> 11) * p
                bit = np.int64(ac >= bound)
                sel = -bit
                ac -= bound & sel
                ar = bound + ((ar - 2 * bound) & sel)
                probs_az[ctx, 0] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                while ar < TOP:
                    ar = (ar << 8) & MASK32
                    ac = ((ac << 8) | np.int64(d_az[ap])) & MASK32
                    ap += 1
                if bit:
                    p = np.int64(probs_az[ctx, 1])
                    bound = (ar >> 11) * p
                    negative = np.int64(ac >= bound)
                    sel = -negative
                    ac -= bound & sel
                    ar = bound + ((ar - 2 * bound) & sel)
                    probs_az[ctx, 1] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                    while ar < TOP:
                        ar = (ar << 8) & MASK32
                        ac = ((ac << 8) | np.int64(d_az[ap])) & MASK32
                        ap += 1
                    e = 1
                    while e < MAX_EXP:
                        idx = INT_PREFIX + e - 1
                        p = np.int64(probs_az[ctx, idx])
                        bound = (ar >> 11) * p
                        bit = np.int64(ac >= bound)
                        sel = -bit
                        ac -= bound & sel
                        ar = bound + ((ar - 2 * bound) & sel)
                        probs_az[ctx, idx] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                        while ar < TOP:
                            ar = (ar << 8) & MASK32
                            ac = ((ac << 8) | np.int64(d_az[ap])) & MASK32
                            ap += 1
                        if bit == 0:
                            break
                        e += 1
                    m = 1
                    base = INT_SUFFIX + min(e - 1, MAX_EXP - 1) * MAX_EXP
                    for i in range(e - 2, -1, -1):
                        idx = base + i
                        p = np.int64(probs_az[ctx, idx])
                        bound = (ar >> 11) * p
                        bit = np.int64(ac >= bound)
                        sel = -bit
                        ac -= bound & sel
                        ar = bound + ((ar - 2 * bound) & sel)
                        probs_az[ctx, idx] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
                        while ar < TOP:
                            ar = (ar << 8) & MASK32
                            ac = ((ac << 8) | np.int64(d_az[ap])) & MASK32
                            ap += 1
                        m = (m << 1) | bit
                    qaz = -m if negative else m

            # The intensity, as kernels.intensity_grid().
            up = level_up[j]
            bucket = up if num_bits <= 4 else kernels.LOG16[up]
            c0 = bucket * 32 + group32[j]
            c1 = bucket * 16 + min(_bit_length(q), 15)
            node = 1
            if fast_format:
                # The fast streams: two adaptive probabilities per context and node, no mixer (encode_intensity_fast()).
                if q > 0:
                    c2 = (bucket * 4 + group4[j]) * 16 + min(_bit_length(q), 15)
                    for _ in range(num_bits):
                        pa = np.int64(p1[c2, node])
                        pb = np.int64(p2[c2, node])
                        pr = min(max((pa + pb) >> 5, 1), prob_one - 1)
                        bound = (ir >> prob_bits) * (prob_one - pr)
                        bit = np.int64(ic >= bound)
                        sel = -bit
                        ic -= bound & sel
                        ir = bound + ((ir - 2 * bound) & sel)
                        while ir < TOP:
                            ir = (ir << 8) & MASK32
                            ic = ((ic << 8) | np.int64(d_int[ip])) & MASK32
                            ip += 1
                        p1[c2, node] = pa + (((bit << 16) - pa) >> FAST_RATE)
                        p2[c2, node] = pb + (((bit << 16) - pb) >> SLOW_RATE)
                        node = (node << 1) | bit
            for _ in range(0 if fast_format else num_bits):
                pa = np.int64(p16[0, c0, node])
                pb = np.int64(p16[1, c1, node])
                s0 = stretch[min(max(pa >> 4, 1), prob_one - 1)]
                s1 = stretch[min(max(pb >> 4, 1), prob_one - 1)]
                dot = w[node, 0] * s0 + w[node, 1] * s1
                dot = min(max(dot >> 16, -2047), 2047)
                pr = min(max(squash[dot + 2048], 1), prob_one - 1)
                bound = (ir >> prob_bits) * (prob_one - pr)
                # Without branches, as _bit(): sel is all ones for a 1, zero for a 0.
                bit = np.int64(ic >= bound)
                sel = -bit
                ic -= bound & sel
                ir = bound + ((ir - 2 * bound) & sel)
                while ir < TOP:
                    ir = (ir << 8) & MASK32
                    ic = ((ic << 8) | np.int64(d_int[ip])) & MASK32
                    ip += 1
                err = (bit << prob_bits) - pr
                w[node, 0] += (s0 * err) >> learning_shift
                w[node, 1] += (s1 * err) >> learning_shift
                # The probabilities stay within 0 and 65535 by themselves (the step is at most the distance to the
                # bound, rounded towards the probability), so they need no clamp.
                p16[0, c0, node] = pa + (((bit << 16) - pa) >> rate)
                p16[1, c1, node] = pb + (((bit << 16) - pb) >> rate)
                node = (node << 1) | bit
            level = node - slots if (q > 0 or not fast_format) else 0
            level_up[j] = level

            # The point, as coding.angle_pass().
            if q > 0 or placeholders:
                s_az = sf * cos_off[j] + cf * sin_off[j]
                c_az = cf * cos_off[j] - sf * sin_off[j]
                if has_tilt_wave:
                    dw = (tilt0 * c_az + tilt1 * s_az + wave[j, 0] * c_az + wave[j, 1] * s_az
                          + wave[j, 2] * (c_az * c_az - s_az * s_az) + wave[j, 3] * (2 * s_az * c_az))
                    s_el, c_el = _rotate(sin_el0[j], cos_el0[j], dw)
                else:
                    s_el = sin_el0[j]
                    c_el = cos_el0[j]
                r_hat = q * two_br
                step_el = two_bt / max(r_hat, 1e-9)
                step_az = step_el / max(c_el, 1e-3)
                if q > 0:
                    p_el = last_el[j] if predict_el else 0.0
                    p_az = last_az[j] if predict_az else 0.0
                    e_el = p_el + qel * step_el
                    e_az = p_az + qaz * step_az
                    if predict_el:
                        last_el[j] = e_el
                    if predict_az:
                        last_az[j] = e_az
                else:
                    e_el = 0.0
                    e_az = 0.0
                s_eh, c_eh = _rotate(s_el, c_el, e_el)
                s_ah, c_ah = _rotate(s_az, c_az, e_az)
                fb[j, 0] = np.float32(origin[k, 0] + offsets[j, 0] + r_hat * (c_eh * c_ah))
                fb[j, 1] = np.float32(origin[k, 1] + offsets[j, 1] + r_hat * (c_eh * s_ah))
                fb[j, 2] = np.float32(origin[k, 2] + offsets[j, 2] + r_hat * s_eh)
                fb[j, 3] = level_values[level]
                has[j] = True
                row_count[j] += 1
            else:
                has[j] = False
            if q > 0:
                valid[k, j] = 1
        for j in range(L):
            if qrow[j] > 0:
                last2[j] = last[j]
                last[j] = qrow[j]
        # The points of the firing, in the order of the rows (by their key, or as they come).
        for p in range(L):
            j = row_order[p] if order == ORDER_FIRINGS else p
            if has[j]:
                for d in range(4):
                    pts[n, d] = fb[j, d]
                pts[n, 4] = ring[j]
                cells[n] = k * L + j
                n += 1
    if order == ORDER_LASERS:
        # Laser by laser in row_order, every laser by firing: a counting sort of the points by their row.
        start = np.zeros(L, dtype=np.int64)
        s = 0
        for p in range(L):
            start[row_order[p]] = s
            s += row_count[row_order[p]]
        perm = np.empty(n, dtype=np.int64)
        for i in range(n):
            j = cells[i] % L
            perm[start[j]] = i
            start[j] += 1
    else:
        perm = np.empty(0, dtype=np.int64)
    return pts[:n], cells[:n], perm, valid


# ---------------------------------------------------------------------------------------------------------------------
# The fast streams (encoder).
# ---------------------------------------------------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def enc_bits(state, out, value, num_bits):
    """ Encode num_bits (at most 16) equiprobable bits at once (read by _int_fast()). """
    r = state[1] >> np.uint64(num_bits)
    state[0] += np.uint64(value) * r
    state[1] = r
    while state[1] < np.uint64(TOP):
        state[1] = (state[1] << np.uint64(8)) & np.uint64(MASK32)
        _shift_low(state, out)


@njit(cache=True, nogil=True)
def enc_int_fast(state, out, probs, ctx, value):
    """ Encode a signed integer of the fast streams, see _int_fast(). """
    if value == 0:
        enc_bit(state, out, probs, ctx, INT_ZERO, 0)
        return
    enc_bit(state, out, probs, ctx, INT_ZERO, 1)
    enc_bit(state, out, probs, ctx, INT_SIGN, 1 if value < 0 else 0)
    m = abs(value)
    e = _bit_length(m)
    if e > MAX_EXP:
        raise ValueError('an integer of more than MAX_EXP bits cannot be coded')
    for i in range(1, e):
        enc_bit(state, out, probs, ctx, INT_PREFIX + i - 1, 1)
    if e < MAX_EXP:
        enc_bit(state, out, probs, ctx, INT_PREFIX + e - 1, 0)
    base = INT_SUFFIX + min(e - 1, MAX_EXP - 1) * MAX_EXP
    rest = max(e - 1 - ADAPT_BITS, 0)
    for i in range(e - 2, rest - 1, -1):
        enc_bit(state, out, probs, ctx, base + i, (m >> i) & 1)
    while rest > 0:
        num = min(rest, 16)
        rest -= num
        enc_bits(state, out, (m >> rest) & ((1 << num) - 1), num)


@njit(cache=True, nogil=True)
def encode_range_fast(qr, mask, known, best_of, state, buf, row0=0, rows_total=0):
    """
    coding.code_range_grid2() (encoding) with the residuals of enc_int_fast().
    :param qr: <np.int64: K, L>. The quantized ranges (0: no point).
    :param mask: <np.int64: K, L>. The mask, if known.
    :param known: Whether the mask is known (coded in its own stream).
    :param best_of: Whether to use the best-of predictor.
    :param state: The state of the range coder.
    :param buf: The output buffer.
    :param row0: For a block of lasers: its first row in the lidar (see decode_pass()).
    :param rows_total: The lasers of the lidar (0: all of qr).
    """
    num_firings, num_lasers = qr.shape
    total = rows_total if rows_total > 0 else num_lasers
    probs_mask = np.full((MASK_CONTEXTS, 1), PROB_INIT, dtype=np.uint16)
    probs_range = np.full((RANGE_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    last = np.zeros(num_lasers + 1, dtype=np.int64)
    last2 = np.zeros(num_lasers + 1, dtype=np.int64)
    valid_up = np.zeros(num_lasers, dtype=np.int64)
    score = np.zeros((num_lasers, NUM_CANDIDATES))
    cand = np.zeros(NUM_CANDIDATES, dtype=np.int64)
    qrow = np.zeros(num_lasers, dtype=np.int64)
    for k in range(num_firings):
        valid_left = 0
        for j in range(num_lasers):
            q = qr[k, j]
            if known:
                has_return = mask[k, j]
            else:
                ctx_mask = (valid_up[j] * 2 + valid_left) * 4 + ((j + row0) * 4) // total
                has_return = 1 if q > 0 else 0
                enc_bit(state, buf, probs_mask, ctx_mask, 0, 1 - has_return)
            if has_return:
                pred, ctx = _predict(j, num_lasers, last, last2, qrow, score, cand, best_of)
                enc_int_fast(state, buf, probs_range, ctx, q - pred)
                if best_of:
                    _scores(j, q, score, cand)
            qrow[j] = q
            valid_left = has_return
            valid_up[j] = has_return
        for j in range(num_lasers):
            if qrow[j] > 0:
                last2[j] = last[j]
                last[j] = qrow[j]


@njit(cache=True, nogil=True)
def encode_intensity_fast(levels, qr, num_bits, state, buf, row0=0, rows_total=0):
    """
    The intensity of the fast streams (encoding): only the cells with a return (the level of the others is 0), every
    bit of the level with one adaptive probability per context (the level of the laser in the previous firing, the
    laser group and the size of the range) and node of the binary tree: the mean of a fast and a slow adaptive
    probability. No mixer.
    :param levels: <np.int64: K, L>. The intensity levels.
    :param qr: <np.int64: K, L>. The quantized ranges (0: no point).
    :param num_bits: The number of bits of a level.
    :param state: The state of the range coder.
    :param buf: The output buffer.
    :param row0: For a block of lasers: its first row in the lidar (see decode_pass()).
    :param rows_total: The lasers of the lidar (0: all of levels).
    """
    num_firings, num_lasers = levels.shape
    total = rows_total if rows_total > 0 else num_lasers
    slots = 1 << num_bits
    p1 = np.full((1024, slots), 1 << 15, dtype=np.uint16)
    p2 = np.full((1024, slots), 1 << 15, dtype=np.uint16)
    for k in range(num_firings):
        for j in range(num_lasers):
            if qr[k, j] == 0:
                continue
            up = levels[k - 1, j] if k >= 1 and qr[k - 1, j] > 0 else 0
            bucket = up if num_bits <= 4 else kernels.LOG16[up]
            c2 = (bucket * 4 + ((j + row0) * 4) // total) * 16 + min(_bit_length(qr[k, j]), 15)
            node = 1
            value = levels[k, j]
            for shift in range(num_bits - 1, -1, -1):
                a = np.int64(p1[c2, node])
                b = np.int64(p2[c2, node])
                pr = min(max((a + b) >> 5, 1), kernels.PROB_ONE - 1)
                bound = (state[1] >> np.uint64(kernels.PROB_BITS)) * np.uint64(kernels.PROB_ONE - pr)
                bit = (value >> shift) & 1
                if bit == 0:
                    state[1] = bound
                else:
                    state[0] += bound
                    state[1] -= bound
                while state[1] < np.uint64(TOP):
                    state[1] = (state[1] << np.uint64(8)) & np.uint64(MASK32)
                    _shift_low(state, buf)
                p1[c2, node] = np.uint16(a + (((bit << 16) - a) >> FAST_RATE))
                p2[c2, node] = np.uint16(b + (((bit << 16) - b) >> SLOW_RATE))
                node = (node << 1) | bit


TRIES = ((False, False), (False, True), (True, False), (True, True))   # (gap mask, best-of), encode_streams.range_tries().


class FastCoders(coding.ContextCoders):
    """
    The context coders with the fast streams: the range residuals of enc_int_fast() and the intensity of the cells with
    a return only. Only for encoding, decode_pass() reads them.
    """

    def code_range(self, qr, mask, known, best_of, decode, state, buf):
        assert not decode
        encode_range_fast(qr, mask, known, best_of, state, buf)

    def code_range_tries(self, qr: np.ndarray, mask: np.ndarray, tries: list) -> Optional[dict]:
        """
        The range streams of several choices of the encoder in one pass (encode_streams.range_tries()), each with the
        bytes of code_range() for that choice.
        :param qr: <np.int64: K, L>. The quantized ranges.
        :param mask: <np.int64: K, L>. The mask.
        :param tries: The choices (gap mask, best-of).
        :return: {choice: the stream}, or None where the mask is not qr > 0 (then code_range() codes every choice).
        """
        from . import encode_streams
        qr = np.ascontiguousarray(qr, dtype=np.int64)
        if not np.array_equal(mask, qr > 0):
            return None
        do = np.array([t in tries for t in TRIES])
        streams = encode_streams.range_tries(qr, do)
        return {t: stream.tobytes() for t, stream, d in zip(TRIES, streams, do) if d}

    def code_intensity(self, levels, qr, num_bits, decode, state, buf):
        assert not decode
        encode_intensity_fast(levels, np.ascontiguousarray(qr, dtype=np.int64), num_bits, state, buf)

    def intensity_bytes(self, levels: np.ndarray, qr: np.ndarray, num_bits: int) -> bytes:
        """
        The stream of code_intensity(), from the faster coder of encode_streams.py (the same bytes).
        :param levels: <np.int64: K, L>. The intensity levels.
        :param qr: <K, L>. The quantized ranges.
        :param num_bits: The bits of a level.
        :return: The stream.
        """
        from . import encode_streams
        return encode_streams.intensity_stream(np.ascontiguousarray(levels, dtype=np.int64),
                                             np.ascontiguousarray(qr, dtype=np.int64), num_bits, 0, 0).tobytes()


# ---------------------------------------------------------------------------------------------------------------------
# The codec.
# ---------------------------------------------------------------------------------------------------------------------

_QUANTIZERS = {}


def _padded(blob: bytes) -> np.ndarray:
    """ The bytes of a stream with PAD zeros after them (at least 5 bytes). """
    out = np.zeros(max(len(blob), 5) + PAD, dtype=np.uint8)
    out[:len(blob)] = np.frombuffer(blob, dtype=np.uint8)
    return out


class OnePassCoder(coding.StreamCoder):
    """
    StreamCoder with the tables of the one-pass decoder (decode_pass(), used by SweepCoder in codec.py). By default the
    payload is that of StreamCoder. With fast_format the range residuals and the intensity are coded with FastCoders.
    """

    def __init__(self, setup: scan.SensorSetup, tol: float, fast_format: bool = False, **kwargs):
        """
        :param setup: The lidar and its fixed tables.
        :param tol: The maximum error of every point, in meters.
        :param fast_format: Whether the encoder writes the fast streams (FastCoders). The decoder reads both.
        :param kwargs: As StreamCoder (the context coders only).
        """
        if fast_format:
            kwargs['coders'] = FastCoders()
        super().__init__(setup, tol, **kwargs)
        self.fast_format = fast_format
        key = setup.order_key
        self.row_order = np.lexsort((np.arange(len(key)), key)).astype(np.int64)
        if setup.placeholders:
            self.order = ORDER_CELLS
        elif setup.order_mode != 'azimuth' and np.all((key >= 0) & (key < 1)):
            self.order = ORDER_FIRINGS
        elif setup.order_mode != 'azimuth' and np.all(key == np.round(key / LASER_LAYOUT_KEY) * LASER_LAYOUT_KEY) \
                and len(np.unique(key)) == len(key):
            self.order = ORDER_LASERS
        else:
            self.order = -1       # No canonical order: the order is decoded after the pass.
        self.ring = setup.ring_of_row.astype(np.float32)
        self.wave = np.ascontiguousarray(setup.wave_table(), dtype=np.float64)
        self.offsets = np.ascontiguousarray(self._offsets())

    def _set_levels(self, levels: int) -> None:
        # The quantizer of a number of levels only depends on the setup: made once.
        key = (id(self.setup), levels)
        if key not in _QUANTIZERS:
            _QUANTIZERS[key] = scan.HistogramQuantizer(self.setup.histogram, levels)
        self.levels = levels
        self.quantizer = _QUANTIZERS[key]
        self.num_bits = int(np.ceil(np.log2(levels)))

    def encode(self, points: np.ndarray, column=None, order: bool = True) -> bytes:
        """
        StreamCoder.encode(). With the fast streams, their flag is set in the header.
        :param points: <np.float32: N, 5>. The original sweep, see StreamCoder.encode().
        :param column: <np.int64: N>. The firing of every point in an organized cloud, or None.
        :param order: Whether to code the order.
        :return: The payload.
        """
        payload = super().encode(points, column, order)
        if self.fast_format:
            self.last_flags |= FAST_FORMAT
            payload = payload[:17] + bytes([payload[17] | FAST_FORMAT]) + payload[18:]
        return payload
