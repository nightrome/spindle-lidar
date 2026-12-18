# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The kernels of the decoder that take most of its time, compiled with numba. The encoder uses some of them too, so
that both get exactly the same numbers. Every kernel gives the same numbers, bit for bit, as the numpy code it stands
for:
- firings_from_residuals() and firing_residuals(): the firing azimuths, predicted from the speed of the motor.
- reconstruct_cells(): the decoded points of the cells with a return only, in one pass. The arithmetic is that of
  DirectionModel.predict(), the elevation wave and angle_steps(), in the same order.
- intensity_grid(): scan.code_intensity_grid() with mixing.mix_and_code() written out for its two models.
- canonical_cells(): the canonical order of the decoder for the layouts firing by firing (and the firing sequence) and
  laser by laser, by walking the grid instead of sorting all points.
- gather_points(): the output array in one pass.
- decode_angles(): the two streams of the angle corrections in one pass, with the contexts computed on the way.
- merge_two(): the merge of the points of two lidars (Argoverse 2) by their firing times, without sorting all points.
- order_skips(): scan.code_order() and scan.code_order_groups() with a pointer and blocks instead of a Fenwick tree.
- group_medians(): the medians of many small groups (the encoder, firing_gaps() and the phases of MultiLidarCoder).
"""

import math

import numpy as np
from numba import njit

from .entropy import INT_SIZE, PROB_INIT, TOP, _next_byte, _shift_low, dec_init, dec_int, enc_int
from .direction import ANGLE_RES, FIRING_RES
SPEED_WINDOW = 16  # Firings over which the speed of the motor is measured.
from . import mixing

PI = math.pi
TWO_PI = 2 * math.pi
STRETCH = mixing.STRETCH
SQUASH = mixing.SQUASH
LOG16 = mixing.LOG16
PROB_BITS = mixing.PROB_BITS
PROB_ONE = mixing.PROB_ONE
RATE_SHIFT = mixing.RATE_SHIFT
INIT_P16 = mixing.INIT_P16


@njit(cache=True, nogil=True)
def firings_from_residuals(q0, d1, residuals, num_firings):
    """
    The firing azimuths from their residuals: every firing is predicted with the mean step over the last SPEED_WINDOW
    firings, rounded to an integer.
    :param q0: The azimuth of the first firing.
    :param d1: The step from the first to the second firing.
    :param residuals: <np.int64: K - 2>. The residuals.
    :param num_firings: The number of firings K.
    :return: <np.int64: K>. The azimuths.
    """
    q = np.zeros(num_firings, dtype=np.int64)
    q[0] = q0
    if num_firings > 1:
        q[1] = q0 + d1
    for k in range(2, num_firings):
        w = min(SPEED_WINDOW, k - 1)
        num = q[k - 1] - q[k - 1 - w]
        q[k] = q[k - 1] + (2 * num + w) // (2 * w) + residuals[k - 2]
    return q


@njit(cache=True, nogil=True)
def firing_residuals(q):
    """ Invert firings_from_residuals(): <np.int64: K - 2> the residuals of the firings 2 to K - 1. """
    n = len(q)
    out = np.zeros(max(n - 2, 0), dtype=np.int64)
    for k in range(2, n):
        w = min(SPEED_WINDOW, k - 1)
        num = q[k - 1] - q[k - 1 - w]
        out[k - 2] = q[k] - (q[k - 1] + (2 * num + w) // (2 * w))
    return out


@njit(cache=True, nogil=True)
def _wrap(x):
    return (x + PI) % TWO_PI - PI


@njit(cache=True, nogil=True)
def reconstruct_cells(cells, num_lasers, q_firing, firing_offset, q_offset, q_elev, tilt0, tilt1, has_tilt, wave,
                      has_wave, origin, offsets, qr, qel, qaz, b_r, b_t):
    """
    The decoded points of some cells, with the arithmetic of DirectionModel.predict(), the elevation wave
    (ScanCoder._wave()) and angle_steps(), in the same order. A point is the sensor position plus the offset of its
    laser plus the decoded range along the decoded direction.
    :param cells: <np.int64: M>. The cells (firing x L + row).
    :param num_lasers: The number of lasers L.
    :param q_firing: <np.int64: K>. The firing azimuths in steps of FIRING_RES.
    :param firing_offset: The common offset of the firing azimuths, in steps.
    :param q_offset: <np.int64: L>. The azimuth offsets of the lasers in steps of ANGLE_RES.
    :param q_elev: <np.int64: L>. The elevations of the lasers in steps of ANGLE_RES.
    :param tilt0: The tilt of the spin axis (cosine part), as float64 of the stored float32.
    :param tilt1: The tilt of the spin axis (sine part).
    :param has_tilt: Whether the tilt is used (DirectionModel.predict() skips it where both are 0).
    :param wave: <np.float64: L, 4>. The elevation wave of every laser.
    :param has_wave: Whether the wave is used.
    :param origin: <np.float64: K, 3>. The sensor position of every firing.
    :param offsets: <np.float64: L, 3>. The offset of every laser.
    :param qr: <np.int64: K L>. The quantized ranges of all cells.
    :param qel: <np.int64: K L>. The elevation corrections of all cells.
    :param qaz: <np.int64: K L>. The azimuth corrections of all cells.
    :param b_r: The range budget.
    :param b_t: The budget of each angle.
    :return: <np.float64: M, 3>. The points.
    """
    out = np.empty((len(cells), 3))
    two_bt = 2 * b_t
    for i in range(len(cells)):
        c = cells[i]
        k = c // num_lasers
        j = c - k * num_lasers
        firing = (q_firing[k] + firing_offset) * FIRING_RES
        az = _wrap(firing + q_offset[j] * ANGLE_RES)
        el = q_elev[j] * ANGLE_RES + 0.0
        if has_tilt:
            el = el + tilt0 * math.cos(az) + tilt1 * math.sin(az)
        if has_wave:
            el = el + (wave[j, 0] * math.cos(az) + wave[j, 1] * math.sin(az) + wave[j, 2] * math.cos(2 * az)
                       + wave[j, 3] * math.sin(2 * az))
        else:
            el = el + 0.0
        r_hat = qr[c] * 2 * b_r
        step_el = two_bt / max(r_hat, 1e-9)
        step_az = step_el / max(math.cos(el), 1e-3)
        el_hat = el + qel[c] * step_el
        az_hat = az + qaz[c] * step_az
        ce = math.cos(el_hat)
        for d in range(3):
            o = origin[k, d] + offsets[j, d]
            if d == 0:
                v = ce * math.cos(az_hat)
            elif d == 1:
                v = ce * math.sin(az_hat)
            else:
                v = math.sin(el_hat)
            out[i, d] = o + r_hat * v
    return out


@njit(cache=True, nogil=True)
def _bit_length(x):
    n = 0
    while x > 0:
        n += 1
        x >>= 1
    return n


@njit(cache=True, nogil=True)
def intensity_grid(levels, qr, num_bits, decode, state, buf, learning_shift):
    """
    scan.code_intensity_grid() with mixing.mix_and_code() written out for its two models. The arithmetic is the same,
    step by step.
    :param levels: <np.int64: K, L>. The intensity levels. Filled in when decoding.
    :param qr: <np.int64: K, L>. The quantized ranges.
    :param num_bits: The number of bits of a level.
    :param decode: Whether we decode.
    :param state: The state of the range coder.
    :param buf: The output buffer (encoding) or the input bytes (decoding).
    :param learning_shift: The learning rate of the mixer weights, as a shift.
    """
    num_firings, num_lasers = levels.shape
    slots = 1 << num_bits
    p16 = np.full((2, 512, slots), INIT_P16, dtype=np.uint16)
    w = np.full((slots, 2), (1 << 16) // 2, dtype=np.int64)
    for k in range(num_firings):
        for j in range(num_lasers):
            up = levels[k - 1, j] if k >= 1 else 0
            bucket = up if num_bits <= 4 else LOG16[up]
            c0 = bucket * 32 + (j * 32) // num_lasers
            c1 = bucket * 16 + min(_bit_length(qr[k, j]), 15)
            node = 1
            value = 0 if decode else levels[k, j]
            for shift in range(num_bits - 1, -1, -1):
                a = np.int64(p16[0, c0, node])
                b = np.int64(p16[1, c1, node])
                s0 = STRETCH[min(max(a >> 4, 1), PROB_ONE - 1)]
                s1 = STRETCH[min(max(b >> 4, 1), PROB_ONE - 1)]
                dot = w[node, 0] * s0 + w[node, 1] * s1
                dot = min(max(dot >> 16, -2047), 2047)
                pr = min(max(SQUASH[dot + 2048], 1), PROB_ONE - 1)
                bound = (state[1] >> np.uint64(PROB_BITS)) * np.uint64(PROB_ONE - pr)
                if decode:
                    if state[0] < bound:
                        state[1] = bound
                        bit = 0
                    else:
                        state[0] -= bound
                        state[1] -= bound
                        bit = 1
                    while state[1] < np.uint64(TOP):
                        state[1] = (state[1] << np.uint64(8)) & np.uint64(0xFFFFFFFF)
                        state[0] = ((state[0] << np.uint64(8)) | _next_byte(state, buf)) & np.uint64(0xFFFFFFFF)
                else:
                    bit = (value >> shift) & 1
                    if bit == 0:
                        state[1] = bound
                    else:
                        state[0] += bound
                        state[1] -= bound
                    while state[1] < np.uint64(TOP):
                        state[1] = (state[1] << np.uint64(8)) & np.uint64(0xFFFFFFFF)
                        _shift_low(state, buf)
                err = (bit << PROB_BITS) - pr
                w[node, 0] += (s0 * err) >> learning_shift
                w[node, 1] += (s1 * err) >> learning_shift
                a += (((bit << 16) - a) >> RATE_SHIFT)
                b += (((bit << 16) - b) >> RATE_SHIFT)
                p16[0, c0, node] = np.uint16(min(max(a, 0), 65535))
                p16[1, c1, node] = np.uint16(min(max(b, 0), 65535))
                node = (node << 1) | bit
            if decode:
                levels[k, j] = node - slots


@njit(cache=True, nogil=True)
def canonical_cells(valid, row_order, keys, by_laser):
    """
    The canonical order of the decoder by walking the grid: the positions (in the order of the cells) of the points in
    the canonical order, and the tie group of every canonical position.
    - by_laser False (all keys in [0, 1)): firing after firing, the lasers of a firing in row_order (by key, then row).
      Points of one firing with the same key are one group.
    - by_laser True (keys = rank x LASER_LAYOUT_KEY): laser after laser in row_order, every laser by firing.
    :param valid: <bool: K, L>. The cells with a point.
    :param row_order: <np.int64: L>. The rows sorted by key, then row.
    :param keys: <np.float64: L>. The order key of every row.
    :param by_laser: The layout, see above.
    :return: (<np.int64: M> positions, <np.int64: M> groups).
    """
    num_firings, num_lasers = valid.shape
    rank = np.empty(num_firings * num_lasers, dtype=np.int64)
    n = 0
    for k in range(num_firings):
        for j in range(num_lasers):
            rank[k * num_lasers + j] = n
            if valid[k, j]:
                n += 1
    out = np.empty(n, dtype=np.int64)
    groups = np.empty(n, dtype=np.int64)
    i = 0
    g = -1
    last_k = -1
    last_key = -1.0
    if by_laser:
        for p in range(num_lasers):
            j = row_order[p]
            for k in range(num_firings):
                if valid[k, j]:
                    out[i] = rank[k * num_lasers + j]
                    g += 1
                    groups[i] = g
                    i += 1
    else:
        for k in range(num_firings):
            for p in range(num_lasers):
                j = row_order[p]
                if valid[k, j]:
                    if k != last_k or keys[j] != last_key:
                        g += 1
                        last_k = k
                        last_key = keys[j]
                    out[i] = rank[k * num_lasers + j]
                    groups[i] = g
                    i += 1
    return out, groups


@njit(cache=True, nogil=True)
def gather_points(xyz, intensity, ring_of_row, cells, num_lasers):
    """ np.column_stack([xyz[cells], intensity[cells], ring]).astype(np.float32) in one pass. """
    out = np.empty((len(cells), 5), dtype=np.float32)
    for i in range(len(cells)):
        c = cells[i]
        out[i, 0] = np.float32(xyz[c, 0])
        out[i, 1] = np.float32(xyz[c, 1])
        out[i, 2] = np.float32(xyz[c, 2])
        out[i, 3] = np.float32(np.float64(intensity[c]))
        out[i, 4] = np.float32(np.float64(ring_of_row[c % num_lasers]))
    return out


@njit(cache=True, nogil=True)
def decode_angles(data_el, data_az, qr, cells):
    """
    The corrections of the elevation and the azimuth of the cells with a return, as decode_ints_ctx() of the two
    streams with the contexts of range_contexts() (the number of bits of the range, at most 15), in one pass.
    :param data_el: <np.uint8>. The stream of the elevation corrections.
    :param data_az: <np.uint8>. The stream of the azimuth corrections.
    :param qr: <np.int64: K L>. The quantized ranges of all cells.
    :param cells: <np.int64: M>. The cells with a return, in the order of the cells.
    :return: (<np.int64: K L> the elevation corrections, <np.int64: K L> the azimuth corrections).
    """
    qel = np.zeros(len(qr), dtype=np.int64)
    qaz = np.zeros(len(qr), dtype=np.int64)
    state_el = dec_init(data_el)
    state_az = dec_init(data_az)
    probs_el = np.full((16, INT_SIZE), PROB_INIT, dtype=np.uint16)
    probs_az = np.full((16, INT_SIZE), PROB_INIT, dtype=np.uint16)
    for i in range(len(cells)):
        c = cells[i]
        ctx = min(_bit_length(max(qr[c], 1)), 15)
        qel[c] = dec_int(state_el, data_el, probs_el, ctx, True)
        qaz[c] = dec_int(state_az, data_az, probs_az, ctx, True)
    return qel, qaz


@njit(cache=True, nogil=True)
def merge_two(t0, t1):
    """
    Merge the points of two lidars, each sorted by (time, row), by (time, lidar, row), as np.lexsort((row, lidar,
    time)) of all points.
    :param t0: <np.float64: A>. The times of the first lidar, sorted.
    :param t1: <np.float64: B>. The times of the second lidar, sorted.
    :return: (<np.int64: A + B> the merged order as indices into the concatenation, <np.int64: A + B> the tie groups:
              a new group where the time or the lidar changes).
    """
    n0, n1 = len(t0), len(t1)
    out = np.empty(n0 + n1, dtype=np.int64)
    groups = np.empty(n0 + n1, dtype=np.int64)
    i = 0
    j = 0
    g = -1
    last_t = 0.0
    last_l = -1
    for p in range(n0 + n1):
        if j >= n1 or (i < n0 and t0[i] <= t1[j]):
            t = t0[i]
            lidar = 0
            idx = i
            i += 1
        else:
            t = t1[j]
            lidar = 1
            idx = n0 + j
            j += 1
        if lidar != last_l or t != last_t:
            g += 1
            last_t = t
            last_l = lidar
        out[p] = idx
        groups[p] = g
    return out, groups


ORDER_BLOCK = 256


@njit(cache=True, nogil=True)
def order_skips(positions, group, use_groups, decode, state, buf):
    """
    code_order() and code_order_groups() of scan.py with the same values and contexts, but with blocks of
    ORDER_BLOCK positions instead of a Fenwick tree: the first unwritten point is a pointer, and a skip walks over the
    counts of the blocks. Where the file follows the canonical order (a skip of 0) a point costs O(1) instead of
    O(log N).
    :param positions: <np.int64: N>. The position in the canonical order of every point of the file. Filled in when
                      decoding.
    :param group: <np.int64: N>. The tie group of every canonical position (used if use_groups).
    :param use_groups: True: the contexts of code_order_groups(), False: those of code_order().
    :param decode: Whether we decode.
    :param state: The state of the range coder.
    :param buf: The output buffer (encoding) or the input bytes (decoding).
    """
    n = len(positions)
    nb = (n + ORDER_BLOCK - 1) // ORDER_BLOCK
    count = np.empty(nb, dtype=np.int64)          # The unwritten points of every block.
    for b in range(nb):
        count[b] = min(ORDER_BLOCK, n - b * ORDER_BLOCK)
    written = np.zeros(n, dtype=np.bool_)
    left = np.zeros(1, dtype=np.int64)
    if use_groups:
        left = np.zeros(group[-1] + 2 if n > 0 else 1, dtype=np.int64)
        for i in range(n):
            left[group[i]] += 1
        probs = np.full((17, INT_SIZE), PROB_INIT, dtype=np.uint16)
    else:
        probs = np.full((8, INT_SIZE), PROB_INIT, dtype=np.uint16)
    first = 0
    ctx = 0
    for i in range(n):
        while first < n and written[first]:
            first += 1
        if use_groups:
            ctx = min(left[group[first]], 17) - 1
        if decode:
            skip = dec_int(state, buf, probs, ctx, False)
            if skip == 0:
                pos = first
            else:
                # The (skip + 1)-th unwritten point from first (all points before first are written).
                rest = skip
                b = first // ORDER_BLOCK
                start = first
                while rest >= count[b]:
                    rest -= count[b]
                    b += 1
                    start = b * ORDER_BLOCK
                pos = start
                while True:
                    if not written[pos]:
                        if rest == 0:
                            break
                        rest -= 1
                    pos += 1
            positions[i] = pos
        else:
            pos = positions[i]
            skip = 0                              # The unwritten points between first and pos.
            b_first = first // ORDER_BLOCK
            b_pos = pos // ORDER_BLOCK
            if b_first == b_pos:
                for p in range(first, pos):
                    if not written[p]:
                        skip += 1
            else:
                skip += count[b_first]
                for b in range(b_first + 1, b_pos):
                    skip += count[b]
                for p in range(b_pos * ORDER_BLOCK, pos):
                    if not written[p]:
                        skip += 1
            enc_int(state, buf, probs, ctx, skip, False)
        written[pos] = True
        count[pos // ORDER_BLOCK] -= 1
        if use_groups:
            left[group[pos]] -= 1
        else:
            ctx = min(_bit_length(skip), 7)


@njit(cache=True, nogil=True)
def group_medians(values, bounds):
    """
    The median of every group of a sorted array, as np.median() of every group (the middle value, or the mean of the
    two middle values), NaN for an empty group.
    :param values: <np.float64: N>. The values, group after group.
    :param bounds: <np.int64: G + 1>. Where every group starts, and the end.
    :return: <np.float64: G>. The medians.
    """
    out = np.empty(len(bounds) - 1)
    for g in range(len(bounds) - 1):
        a, b = bounds[g], bounds[g + 1]
        n = b - a
        if n == 0:
            out[g] = np.nan
            continue
        v = np.sort(values[a:b])
        if n % 2 == 1:
            out[g] = v[n // 2]
        else:
            out[g] = (v[n // 2 - 1] + v[n // 2]) / 2
    return out
