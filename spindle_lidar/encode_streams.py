# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The streams of the encoder with a faster range coder. The range coder of entropy.py keeps its state in an array, which
the compiled code reads and writes for every bit. Here the state is five local integers (low, range, cache, cache size,
position), passed from bit to bit as a tuple, so it stays in registers. The arithmetic is the same, so every stream has
exactly the bytes of the function it stands in for:
- range_tries(): the range streams of the four choices of the encoder in one pass, as four calls of
  one_pass.encode_range_fast() (the prediction, which only depends on the ranges, is made once).
- range_stream(): one range stream, as one_pass.encode_range_fast().
- intensity_stream(): the intensity of the fast streams, as one_pass.encode_intensity_fast().
- gap_stream(): the gap mask, as coding.code_gaps() when encoding.
- ints_stream(): integers with known contexts, as entropy.encode_ints_ctx().
- adaptive_stream() and runs_stream(): the residuals of the extra channels, as channels._encode_adaptive() and
  channels._encode_runs().
- order_stream(): the order of the file as skips, as kernels.order_skips() when encoding (laser_blocks.py).
Only the encoder uses them. The decoder reads the same streams with its own coders.
"""
import os

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))

from . import kernels_decode as kernels
from .entropy import (INT_PREFIX, INT_SIGN, INT_SIZE, INT_SUFFIX, INT_ZERO, MAX_EXP,  # noqa: E402
                                          MOVE_BITS, PROB_BITS, PROB_INIT, TOP)
from .coding import GAP_CONTEXTS, NUM_CANDIDATES
from .scan import MASK_CONTEXTS, RANGE_CONTEXTS  # noqa: E402
from .one_pass import ADAPT_BITS, FAST_RATE, MASK32, SLOW_RATE, _bit_length, _predict, _scores

PROB_ONE = 1 << PROB_BITS
START = (np.int64(0), np.int64(0xFFFFFFFF), np.int64(0), np.int64(1), np.int64(0))   # entropy.enc_init().


@njit(inline='always')
def _shift(s, out):
    """ entropy._shift_low(): s = (low, range, cache, cache size, position). """
    low, rng, cache, size, pos = s
    if low < 0xFF000000 or low >= 0x100000000:
        carry = (low >> 32) & 0xFF
        temp = cache
        while True:
            out[pos] = (temp + carry) & 0xFF
            pos += 1
            temp = 0xFF
            size -= 1
            if size == 0:
                break
        cache = (low >> 24) & 0xFF
    size += 1
    low = (low & 0x00FFFFFF) << 8
    return low, rng, cache, size, pos


@njit(inline='always')
def _normalize(s, out):
    """ The renormalization after every bit: shift out bytes while the range is below TOP. """
    while s[1] < TOP:
        s = (s[0], (s[1] << 8) & MASK32, s[2], s[3], s[4])
        s = _shift(s, out)
    return s


@njit(inline='always')
def _bit(s, out, probs, ctx, idx, bit):
    """ entropy.enc_bit(). """
    p = np.int64(probs[ctx, idx])
    bound = (s[1] >> PROB_BITS) * p
    if bit == 0:
        s = (s[0], bound, s[2], s[3], s[4])
        probs[ctx, idx] = p + ((PROB_ONE - p) >> MOVE_BITS)
    else:
        s = (s[0] + bound, s[1] - bound, s[2], s[3], s[4])
        probs[ctx, idx] = p - (p >> MOVE_BITS)
    return _normalize(s, out)


@njit(inline='always')
def _direct(s, out, value, num_bits):
    """ one_pass.enc_bits(): num_bits (at most 16) equiprobable bits at once. """
    r = s[1] >> num_bits
    s = (s[0] + value * r, r, s[2], s[3], s[4])
    return _normalize(s, out)


@njit(inline='always')
def _int_fast(s, out, probs, ctx, value):
    """ one_pass.enc_int_fast(). """
    if value == 0:
        return _bit(s, out, probs, ctx, INT_ZERO, 0)
    s = _bit(s, out, probs, ctx, INT_ZERO, 1)
    s = _bit(s, out, probs, ctx, INT_SIGN, 1 if value < 0 else 0)
    m = abs(value)
    e = _bit_length(m)
    if e > MAX_EXP:
        raise ValueError('an integer of more than MAX_EXP bits cannot be coded')
    for i in range(1, e):
        s = _bit(s, out, probs, ctx, INT_PREFIX + i - 1, 1)
    if e < MAX_EXP:
        s = _bit(s, out, probs, ctx, INT_PREFIX + e - 1, 0)
    base = INT_SUFFIX + min(e - 1, MAX_EXP - 1) * MAX_EXP
    rest = max(e - 1 - ADAPT_BITS, 0)
    for i in range(e - 2, rest - 1, -1):
        s = _bit(s, out, probs, ctx, base + i, (m >> i) & 1)
    while rest > 0:
        num = min(rest, 16)
        rest -= num
        s = _direct(s, out, (m >> rest) & ((1 << num) - 1), num)
    return s


@njit(inline='always')
def _int(s, out, probs, ctx, value, signed):
    """ entropy.enc_int(). """
    if value == 0:
        return _bit(s, out, probs, ctx, INT_ZERO, 0)
    s = _bit(s, out, probs, ctx, INT_ZERO, 1)
    m = value
    if signed:
        s = _bit(s, out, probs, ctx, INT_SIGN, 1 if value < 0 else 0)
        if value < 0:
            m = -value
    e = 0
    t = m
    while t > 0:
        e += 1
        t >>= 1
    if e > MAX_EXP:
        # The decoder reads at most MAX_EXP bits, and the suffix probabilities end there (a larger integer wrote past
        # the end of probs): the codec stores such a sweep as it is.
        raise ValueError('an integer of more than MAX_EXP bits cannot be coded')
    for i in range(1, e):
        s = _bit(s, out, probs, ctx, INT_PREFIX + min(i - 1, MAX_EXP - 1), 1)
    if e < MAX_EXP:
        s = _bit(s, out, probs, ctx, INT_PREFIX + min(e - 1, MAX_EXP - 1), 0)
    for i in range(e - 2, -1, -1):
        s = _bit(s, out, probs, ctx, INT_SUFFIX + min(e - 1, MAX_EXP - 1) * MAX_EXP + i, (m >> i) & 1)
    return s


@njit(inline='always')
def _finish(s, out):
    """ entropy.enc_finish(): the bytes of the stream. """
    for _ in range(5):
        s = _shift(s, out)
    return out[:s[4]]


@njit(cache=True, nogil=True)
def range_tries(qr, do):
    """
    The range streams of the four choices of the encoder in one pass, each with its own coder and probabilities, so
    each has the bytes of one_pass.encode_range_fast() for its choice: 0 the mask in the stream with the plain
    predictor, 1 the mask in the stream with the best-of predictor, 2 and 3 the same with the gap mask (in its own
    stream).
    :param qr: <np.int64: K, L>. The quantized ranges (0: no point).
    :param do: <np.bool: 4>. Which streams to code.
    :return: The four streams as <np.uint8> arrays (empty where not coded).
    """
    num_firings, num_lasers = qr.shape
    capacity = 64 + 8 * qr.size
    out0 = np.zeros(capacity if do[0] else 1, dtype=np.uint8)
    out1 = np.zeros(capacity if do[1] else 1, dtype=np.uint8)
    out2 = np.zeros(capacity if do[2] else 1, dtype=np.uint8)
    out3 = np.zeros(capacity if do[3] else 1, dtype=np.uint8)
    s0, s1, s2, s3 = START, START, START, START
    probs_mask0 = np.full((MASK_CONTEXTS, 1), PROB_INIT, dtype=np.uint16)
    probs_mask1 = np.full((MASK_CONTEXTS, 1), PROB_INIT, dtype=np.uint16)
    probs0 = np.full((RANGE_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    probs1 = np.full((RANGE_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    probs2 = np.full((RANGE_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    probs3 = np.full((RANGE_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    last = np.zeros(num_lasers + 1, dtype=np.int64)
    last2 = np.zeros(num_lasers + 1, dtype=np.int64)
    valid_up = np.zeros(num_lasers, dtype=np.int64)
    score = np.zeros((num_lasers, NUM_CANDIDATES))
    cand = np.zeros(NUM_CANDIDATES, dtype=np.int64)
    qrow = np.zeros(num_lasers, dtype=np.int64)
    best_of = do[1] or do[3]
    for k in range(num_firings):
        valid_left = 0
        for j in range(num_lasers):
            q = qr[k, j]
            has_return = 1 if q > 0 else 0
            ctx_mask = (valid_up[j] * 2 + valid_left) * 4 + (j * 4) // num_lasers
            if do[0]:
                s0 = _bit(s0, out0, probs_mask0, ctx_mask, 0, 1 - has_return)
            if do[1]:
                s1 = _bit(s1, out1, probs_mask1, ctx_mask, 0, 1 - has_return)
            if has_return:
                pred, ctx = _predict(j, num_lasers, last, last2, qrow, score, cand, False)
                if do[0]:
                    s0 = _int_fast(s0, out0, probs0, ctx, q - pred)
                if do[2]:
                    s2 = _int_fast(s2, out2, probs2, ctx, q - pred)
                if best_of:
                    pred, ctx = _predict(j, num_lasers, last, last2, qrow, score, cand, True)
                    if do[1]:
                        s1 = _int_fast(s1, out1, probs1, ctx, q - pred)
                    if do[3]:
                        s3 = _int_fast(s3, out3, probs3, ctx, q - pred)
                    _scores(j, q, score, cand)
            qrow[j] = q
            valid_left = has_return
            valid_up[j] = has_return
        for j in range(num_lasers):
            if qrow[j] > 0:
                last2[j] = last[j]
                last[j] = qrow[j]
    empty = np.zeros(0, dtype=np.uint8)
    return (_finish(s0, out0) if do[0] else empty, _finish(s1, out1) if do[1] else empty,
            _finish(s2, out2) if do[2] else empty, _finish(s3, out3) if do[3] else empty)


@njit(cache=True, nogil=True)
def range_stream(qr, mask, known, best_of, row0, rows_total):
    """
    one_pass.encode_range_fast() with the faster coder.
    :param qr: <np.int64: K, L>. The quantized ranges (0: no point).
    :param mask: <np.int64: K, L>. The mask, if known.
    :param known: Whether the mask is known (coded in its own stream).
    :param best_of: Whether to use the best-of predictor.
    :param row0: For a block of lasers: its first row in the lidar.
    :param rows_total: The lasers of the lidar (0: all of qr).
    :return: <np.uint8>. The stream.
    """
    num_firings, num_lasers = qr.shape
    total = rows_total if rows_total > 0 else num_lasers
    out = np.zeros(64 + 8 * qr.size, dtype=np.uint8)
    s = START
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
                s = _bit(s, out, probs_mask, ctx_mask, 0, 1 - has_return)
            if has_return:
                pred, ctx = _predict(j, num_lasers, last, last2, qrow, score, cand, best_of)
                s = _int_fast(s, out, probs_range, ctx, q - pred)
                if best_of:
                    _scores(j, q, score, cand)
            qrow[j] = q
            valid_left = has_return
            valid_up[j] = has_return
        for j in range(num_lasers):
            if qrow[j] > 0:
                last2[j] = last[j]
                last[j] = qrow[j]
    return _finish(s, out)


@njit(cache=True, nogil=True)
def intensity_stream(levels, qr, num_bits, row0, rows_total):
    """
    one_pass.encode_intensity_fast() with the faster coder.
    :param levels: <np.int64: K, L>. The intensity levels.
    :param qr: <np.int64: K, L>. The quantized ranges (0: no point).
    :param num_bits: The number of bits of a level.
    :param row0: For a block of lasers: its first row in the lidar.
    :param rows_total: The lasers of the lidar (0: all of levels).
    :return: <np.uint8>. The stream.
    """
    num_firings, num_lasers = levels.shape
    total = rows_total if rows_total > 0 else num_lasers
    out = np.zeros(64 + 8 * qr.size, dtype=np.uint8)
    s = START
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
                bound = (s[1] >> kernels.PROB_BITS) * (kernels.PROB_ONE - pr)
                bit = (value >> shift) & 1
                if bit == 0:
                    s = (s[0], bound, s[2], s[3], s[4])
                else:
                    s = (s[0] + bound, s[1] - bound, s[2], s[3], s[4])
                s = _normalize(s, out)
                p1[c2, node] = np.uint16(a + (((bit << 16) - a) >> FAST_RATE))
                p2[c2, node] = np.uint16(b + (((bit << 16) - b) >> SLOW_RATE))
                node = (node << 1) | bit
    return _finish(s, out)


@njit(cache=True, nogil=True)
def gap_stream(mask, row0, rows_total):
    """
    coding.code_gaps() (encoding) with the faster coder.
    :param mask: <np.int64: K, L>. 1 where there is a point.
    :param row0: For a block of lasers: its first row in the lidar.
    :param rows_total: The lasers of the lidar (0: all of mask).
    :return: <np.uint8>. The stream.
    """
    num_firings, num_lasers = mask.shape
    total = rows_total if rows_total > 0 else num_lasers
    out = np.zeros(64 + 8 * mask.size, dtype=np.uint8)
    s = START
    probs = np.full((GAP_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    for j in range(num_lasers):
        prev = 0
        last = -1
        while True:
            ctx = min(prev, 7) * 4 + ((j + row0) * 4) // total
            k = last + 1
            while k < num_firings and mask[k, j] == 0:
                k += 1
            s = _int(s, out, probs, ctx, k - last - 1, False)
            if k >= num_firings:
                break
            prev = k - last
            last = k
    return _finish(s, out)


@njit(cache=True, nogil=True)
def _ints_stream(values, contexts, num_contexts, signed):
    """ entropy._encode_ints() with the faster coder. """
    out = np.zeros(16 + 8 * len(values), dtype=np.uint8)
    s = START
    probs = np.full((num_contexts, INT_SIZE), PROB_INIT, dtype=np.uint16)
    for i in range(len(values)):
        s = _int(s, out, probs, contexts[i], values[i], signed)
    return _finish(s, out)


def ints_stream(values: np.ndarray, contexts: np.ndarray, num_contexts: int, signed: bool = True) -> bytes:
    """
    entropy.encode_ints_ctx() with the faster coder.
    :param values: <np.int64: N>. The integers.
    :param contexts: <np.int64: N>. The context of each integer, between 0 and num_contexts - 1.
    :param num_contexts: Number of contexts.
    :param signed: Whether values can be negative.
    :return: The encoded bytes.
    """
    return _ints_stream(np.ascontiguousarray(values, dtype=np.int64), np.ascontiguousarray(contexts, dtype=np.int64),
                        num_contexts, signed).tobytes()


# The residual streams of the extra channels (channels.py): the same coders with the state in registers. MAG is
# channels.MAG (channels._coders() checks that both are the same).
MAG = 12


@njit(cache=True, nogil=True)
def adaptive_stream(res, ctx, laser, num_ctx, num_lasers):
    """ channels._encode_adaptive(): the context is ctx x MAG + the bit length of the last residual of the laser. """
    out = np.zeros(16 + 8 * len(res), dtype=np.uint8)
    s = START
    probs = np.full((num_ctx * MAG, INT_SIZE), PROB_INIT, dtype=np.uint16)
    last = np.zeros(num_lasers, np.int64)
    for i in range(len(res)):
        s = _int(s, out, probs, ctx[i] * MAG + last[laser[i]], res[i], True)
        m, b = abs(res[i]), 0
        while m > 0 and b < MAG - 1:
            b += 1
            m >>= 1
        last[laser[i]] = b
    return _finish(s, out)


@njit(cache=True, nogil=True)
def runs_stream(res, ctx, laser, num_ctx, num_lasers):
    """ channels._encode_runs(): every run of zero residuals as its length, then the nonzero residual after it. """
    n = len(res)
    out = np.zeros(16 + 8 * n, dtype=np.uint8)
    s = START
    probs = np.full((num_ctx * MAG, INT_SIZE), PROB_INIT, dtype=np.uint16)
    run_probs = np.full((MAG, INT_SIZE), PROB_INIT, dtype=np.uint16)
    mag = np.zeros(num_lasers, np.int64)
    run_ctx = 0
    i = 0
    while True:
        j = i
        while j < n and res[j] == 0:
            mag[laser[j]] = 0
            j += 1
        s = _int(s, out, run_probs, run_ctx, j - i, True)
        run_ctx = min(_bit_length(j - i), MAG - 1)
        if j >= n:
            break
        s = _int(s, out, probs, ctx[j] * MAG + mag[laser[j]], res[j], True)
        mag[laser[j]] = min(_bit_length(abs(res[j])), MAG - 1)
        i = j + 1
        if i >= n:
            break
    return _finish(s, out)


ORDER_BLOCK = kernels.ORDER_BLOCK


@njit(cache=True, nogil=True)
def order_stream(positions, group, use_groups):
    """
    kernels.order_skips() when encoding (the order of the file as skips over the unwritten canonical positions), with the
    faster coder, and the skips counted with a Fenwick tree of the written positions instead of the counts of blocks of
    ORDER_BLOCK positions: the same skips, so the same bytes, in O(log N) per point where a point moves far.
    :param positions: <np.int64: N>. The position in the canonical order of every point of the file.
    :param group: <np.int64: N>. The tie group of every canonical position (used if use_groups).
    :param use_groups: True: the contexts of code_order_groups(), False: those of code_order().
    :return: <np.uint8>. The stream.
    """
    n = len(positions)
    written = np.zeros(n, dtype=np.bool_)
    tree = np.zeros(n + 1, dtype=np.int64)        # Fenwick tree: the written positions.
    left = np.zeros(1, dtype=np.int64)
    if use_groups:
        left = np.zeros(group[-1] + 2 if n > 0 else 1, dtype=np.int64)
        for i in range(n):
            left[group[i]] += 1
        probs = np.full((17, INT_SIZE), PROB_INIT, dtype=np.uint16)
    else:
        probs = np.full((8, INT_SIZE), PROB_INIT, dtype=np.uint16)
    out = np.zeros(64 + 8 * n, dtype=np.uint8)
    s = START
    first = 0
    ctx = 0
    for i in range(n):
        while first < n and written[first]:
            first += 1
        if use_groups:
            ctx = min(left[group[first]], 17) - 1
        pos = positions[i]
        # The written positions in [first, pos): prefix sums of the tree at pos and at first.
        done = 0
        x = pos
        while x > 0:
            done += tree[x]
            x -= x & -x
        x = first
        while x > 0:
            done -= tree[x]
            x -= x & -x
        skip = pos - first - done                 # The unwritten positions between first and pos.
        s = _int(s, out, probs, ctx, skip, False)
        written[pos] = True
        x = pos + 1
        while x <= n:
            tree[x] += 1
            x += x & -x
        if use_groups:
            left[group[pos]] -= 1
        else:
            ctx = min(_bit_length(skip), 7)
    return _finish(s, out)
