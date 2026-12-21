# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The coders of the extra channels of Spindle: every per-point field of a file besides x, y, z, intensity and laser
(timestamps, the organized column, elongation, no-label-zone flags, second returns ...). A compressed sweep must be just
as useful as the original, so no channel may be dropped.

Every extra channel has an entry in the section 'extra' of the configuration: {'coder': <name>, 'bound': ..., ...}.
The coders:
- 'int': an integer or a flag, lossless (bound 0) or with a bound in units of the value (step 2 bound + 1).
- 'float': a measurement on a grid of the file or with a bound. With 'step' (e.g. the 8-bit step of Waymo's
  elongation) it is lossless up to the float32 of the file, and 'bound' states that rounding. With 'bound' alone, the
  step is 2 bound. With 'dtype': 'float64' it decodes to float64 (fit sets it for a float64 field).
- 'time': a timestamp or time offset. 'unit' is the tick of the file in seconds (1e-6 for microseconds), 'bound' the
  largest error in seconds (0: lossless in ticks). The time is predicted from the latest point of the same laser and
  the number of firings between them (the firing time), and the residual is coded.
- 'return2': the second return of a pixel, as an extra layer of the grid: a flag per point of the first return, and
  the range of the second return along the decoded direction of the first, with the bound of the geometry. A second
  return that misses the bound this way gets a correction of x, y, z. Its other fields are channels named
  'return2_<field>', coded after it over the points of the second return.
- 'pose': the pose of the car at the firing of every point (Waymo), as a smooth trajectory per sweep and the index of
  every point into it, within 'bound' (meters) and 'bound_angle' (radians), see PoseCoder.

All streams are coded after the core, in the decoded order of the points, and use only what the decoder already knows
as context: the laser, the firing (from the grid of the core, if there is one), and the fields decoded before. The
contexts never depend on the value being coded, so every stream decodes in one call of the entropy coder.

Every integer stream picks the best of a few predictors per sweep (one byte):
- ORDER: the value of the point before it in the file.
- LASER: the value of the latest point of the same laser.
- FIRING: LASER plus the number of firings between the two points times a step (1 for the column, the firing period
  of the sweep for the time, stored as float32).
- ZERO: no prediction.
- CONST: every value is the same (no stream).
- SAME: the value of the first point of the same firing, plus the difference of the offsets of the two lasers in a
  firing (estimated from the decoded values). FIRING for the first point of a firing. A time that is the same for the
  whole firing (Ouster) is then free.
- COLUMN: every value is the firing plus a constant (the column of an organized cloud, Waymo). No stream.

The residuals of a stream are coded with one of four coders (one byte says which):
- the adaptive coder (2): adaptive binary decisions, several per value.
- the fast coder (3): rANS with a few static tables per sweep, one table lookup per value (see encode_fast()).
- the run coder (4): the adaptive coder for the lengths of the runs of zero residuals and the other residuals, for
  streams with at least 90% zeros (see encode_runs()).
- the fast coder in pieces (5): for a stream of at least PIECES_MIN points. The pieces share the tables, each has its
  own rANS stream and starts its predictor again, so the threads of the decoder decode them side by side (see
  encode_pieces()).
The encoder takes the fast or the run coder unless it is more than FAST_MARGIN (5%) larger than the adaptive coder,
and the fast coder in pieces unless it is more than PIECES_MARGIN (15%) larger. The faster coders take a few more bits,
but decode much faster.
"""

import math
import struct
from typing import Dict, List, Optional

import numpy as np
from numba import njit

from .packing import pack, unpack
from .entropy import (INT_PREFIX, INT_SIGN, INT_SIZE, INT_SUFFIX, INT_ZERO, MAX_EXP, PROB_INIT, dec_init, dec_int,
                      decode_ints_ctx, enc_finish, enc_init, enc_int)

from . import choices as choices  # noqa: E402  (the choices of the encoder, fixed per lidar if asked)

ORDER, LASER, FIRING, ZERO, CONST, SAME, COLUMN = 0, 1, 2, 3, 4, 5, 6
BIG = 1 << 22              # Larger residuals are split into a high and a low part (the coder takes up to 2^24).
PAD = 64                   # Zero bytes after a stream for the one-pass decoder, so that it never reads past the end.


class Context:
    """ What the decoder knows about the points of a stream before it decodes the stream. """

    def __init__(self, laser: np.ndarray, firing: Optional[np.ndarray], points: np.ndarray, tol: float, threads=None):
        """
        :param laser: <np.int64: N>. The laser of every point.
        :param firing: <np.int64: N>. The firing of every point in the grid of the core, or None.
        :param points: <np.float32: N, >= 3>. The decoded points.
        :param tol: The bound of the geometry, in meters.
        :param threads: The threads of the decoder (laser_blocks.Threads), for the streams in pieces. None: one.
        """
        self.laser = np.ascontiguousarray(laser, dtype=np.int64)
        self.firing = None if firing is None else np.ascontiguousarray(firing, dtype=np.int64)
        self.points = points
        self.tol = tol
        self.side = None           # <np.int64: N> side contexts, 0 to side_count - 1, or None.
        self.side_count = 1
        self.sides = {}            # The contexts with the side contexts of IntCoder, by the names of the context.
        self.threads = threads     # The threads of the decoder (laser_blocks.Threads), or None.

    def with_side(self, side: np.ndarray, count: int = 8) -> 'Context':
        """ The same context with side contexts (0 to count - 1). """
        out = Context(self.laser, self.firing, self.points, self.tol)
        out.threads = self.threads
        out.side = np.clip(np.asarray(side, dtype=np.int64), 0, count - 1)
        out.side_count = count
        return out

    def subset(self, mask: np.ndarray, points: np.ndarray) -> 'Context':
        """ The context of the points of a second layer: the laser and firing of their pixel, their own points. """
        out = Context(self.laser[mask], None if self.firing is None else self.firing[mask], points, self.tol)
        out.threads = self.threads
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Integers with a predictor.
# ---------------------------------------------------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _predict(values, laser, firing, mode, step, num_lasers, encode):
    """
    The residuals of integers under a predictor (encode), or the integers from their residuals (decode), and the
    contexts of the residuals (from the laser and the firing only, so the decoder knows them in advance).
    :param values: <np.int64: N>. The integers (encode) or the residuals (decode).
    :return: (<np.int64: N> the residuals or the integers, <np.int64: N> the contexts, 0 to 8).
    """
    n = len(values)
    out = np.empty(n, np.int64)
    q = values if encode else out
    ctx = np.empty(n, np.int64)
    last = np.full(num_lasers, -1, np.int64)
    num_firings = 1 + (np.max(firing) if n > 0 and mode == SAME else 0)
    first = np.full(num_firings, -1, np.int64)     # SAME: the first point of every firing.
    offset = np.zeros(num_lasers, np.int64)        # SAME: the offset of every laser in a firing, relative.
    for i in range(n):
        l = laser[i]
        j = last[l]
        pred = 0
        c = 0
        k = first[firing[i]] if mode == SAME else -1
        if mode == ORDER:
            if i > 0:
                pred = q[i - 1]
                c = 1 + (1 if laser[i] < laser[i - 1] else 0) + (2 if firing[i] != firing[i - 1] else 0)
        elif mode == SAME and k >= 0:
            pred = q[k] + offset[l] - offset[laser[k]]
            c = 1
        elif mode == LASER or mode == FIRING or mode == SAME:
            if j >= 0:
                pred = q[j]
                gap = firing[i] - firing[j]
                if mode != LASER:
                    pred += np.int64(np.round(step * gap))
                g = abs(gap)
                b = 0
                while g > 0 and b < 6:
                    b += 1
                    g >>= 1
                c = 2 + min(b, 5) if mode == SAME else 1 + b
            elif i > 0:
                pred = q[i - 1]
                c = 8
        if encode:
            out[i] = q[i] - pred
        else:
            out[i] = values[i] + pred
        ctx[i] = c
        last[l] = i
        if mode == SAME:
            if k < 0:
                first[firing[i]] = i
            else:
                offset[l] = q[i] - q[k] + offset[laser[k]]
    return out, ctx


NUM_PRED_CTX = 9           # The contexts of _predict().
NUM_CTX = 8 * NUM_PRED_CTX  # The default number of contexts of a residual stream.


MAG = 12                   # The size of the last residual of the laser, in bits (0 to 11), is part of the context.


def _coders():
    """
    The faster encoders of encode_streams.py: the same bytes as _encode_adaptive(), _encode_runs() and
    entropy.encode_ints_ctx(). Only the encoder uses them.
    """
    from . import encode_streams
    assert encode_streams.MAG == MAG
    return encode_streams


@njit(cache=True, nogil=True)
def _encode_adaptive(res, ctx, laser, num_ctx, num_lasers):
    """ Residuals with the context ctx x MAG + the bit length of the last residual of the same laser. """
    state, out = enc_init(16 + 8 * len(res))
    probs = np.full((num_ctx * MAG, INT_SIZE), PROB_INIT, dtype=np.uint16)
    last = np.zeros(num_lasers, np.int64)
    for i in range(len(res)):
        enc_int(state, out, probs, ctx[i] * MAG + last[laser[i]], res[i], True)
        m, b = abs(res[i]), 0
        while m > 0 and b < MAG - 1:
            b += 1
            m >>= 1
        last[laser[i]] = b
    return enc_finish(state, out)


@njit(cache=True, nogil=True)
def _decode_adaptive(data, ctx, laser, num_ctx, num_lasers):
    """ The inverse of _encode_adaptive(). """
    state = dec_init(data)
    probs = np.full((num_ctx * MAG, INT_SIZE), PROB_INIT, dtype=np.uint16)
    last = np.zeros(num_lasers, np.int64)
    res = np.zeros(len(ctx), np.int64)
    for i in range(len(ctx)):
        res[i] = dec_int(state, data, probs, ctx[i] * MAG + last[laser[i]], True)
        m, b = abs(res[i]), 0
        while m > 0 and b < MAG - 1:
            b += 1
            m >>= 1
        last[laser[i]] = b
    return res


def encode_res(res: np.ndarray, ctx: np.ndarray, laser: np.ndarray, num_ctx: int = NUM_CTX) -> bytes:
    """
    The residuals of a stream: with the adaptive context of _encode_adaptive() (flag 2), or split into a high and a
    low part if they are large (encode_big()).
    :param num_ctx: The number of contexts (ctx is 0 to num_ctx - 1).
    """
    if len(res) and np.abs(res).max() < BIG:
        num_lasers = int(laser.max()) + 1
        return b'\x02' + _coders().adaptive_stream(np.ascontiguousarray(res, dtype=np.int64),
                                                    np.ascontiguousarray(ctx, dtype=np.int64),
                                                    np.ascontiguousarray(laser, dtype=np.int64), num_ctx,
                                                    num_lasers).tobytes()
    return encode_big(res, ctx, num_ctx)


def decode_res(blob: bytes, ctx: np.ndarray, laser: np.ndarray, num_ctx: int = NUM_CTX) -> np.ndarray:
    """ The inverse of encode_res(). """
    if len(ctx) and blob[0] == 2:
        num_lasers = int(laser.max()) + 1
        return _decode_adaptive(np.frombuffer(blob[1:], dtype=np.uint8), ctx, laser, num_ctx, num_lasers)
    return decode_big(blob, ctx, num_ctx)


def encode_big(values: np.ndarray, ctx: np.ndarray, num_ctx: int) -> bytes:
    """
    Integers up to 2^43 in size: the residual coder, with the large ones split into a high and a low part (20 bits).
    """
    if len(values) and np.abs(values).max() >= 1 << 43:
        raise ValueError('An integer is too large for the residual coder')
    if len(values) == 0:
        return b''
    ints = _coders().ints_stream
    if np.abs(values).max() < BIG:
        return b'\x00' + ints(values, ctx, num_ctx)
    high = values >> 20
    low = values - (high << 20)
    return b'\x01' + pack([ints(high, ctx, num_ctx), ints(low, np.zeros_like(low), 1, False)])


def decode_big(blob: bytes, ctx: np.ndarray, num_ctx: int) -> np.ndarray:
    """ The inverse of encode_big(). """
    if len(ctx) == 0:
        return np.zeros(0, dtype=np.int64)
    if blob[0] == 0:
        return decode_ints_ctx(blob[1:], ctx, num_ctx)
    _, (a, b) = unpack(blob[1:])
    high = decode_ints_ctx(a, ctx, num_ctx)
    return (high << 20) + decode_ints_ctx(b, np.zeros(len(ctx), dtype=np.int64), 1, False)


def encode_q(q: np.ndarray, cx: Context, modes=(ORDER, LASER, FIRING, ZERO), step: float = 1.0,
             site: str = 'q') -> bytes:
    """
    Integers with the best of the predictors (see the module docstring), chosen per sweep.
    :param q: <np.int64: N>. The integers, in the decoded order of the points.
    :param cx: The context.
    :param modes: The predictors to try.
    :param step: The step of the FIRING predictor per firing.
    :param site: The name of the choice of the predictor and the coder (choices.py), unique within the channel. Fixed
                 per lidar, it is '<predictor>/adaptive' or '<predictor>/fast' (the fast, run or pieces coder, by the
                 rules of this function).
    :return: The stream: the predictor, the step (float32), the base, the residuals.
    """
    q = np.ascontiguousarray(q, dtype=np.int64)
    base = int(q.min()) if len(q) else 0
    step32 = float(np.float32(step))
    firing = cx.firing if cx.firing is not None else np.zeros(len(q), dtype=np.int64)
    num_lasers = int(cx.laser.max()) + 1 if len(q) else 1
    if len(q) == 0 or q.min() == q.max():
        return struct.pack('<Bfq', CONST, step32, base)
    if cx.firing is not None:
        # The value is the firing plus a constant (the column of an organized cloud): no stream.
        d = q - cx.firing
        if d.min() == d.max():
            return struct.pack('<Bfq', COLUMN, step32, int(d[0]))
    available = [m for m in modes if m not in (FIRING, SAME) or cx.firing is not None]
    coders = ('adaptive',) if FAST_MARGIN is None else ('adaptive', 'fast')
    fix = choices.fixed(site, '{}/adaptive'.format(available[0]))
    if fix is not None:
        # Fixed per lidar (choices.py): one predictor and one coder (the first predictor if it needs the firings and
        # there are none).
        mode_f, coder_f = fix.split('/')
        available = [m for m in available if m == int(mode_f)] or available[:1]
        coders = tuple(c for c in coders if c == coder_f) or ('adaptive',)
    elif choices.setting('extra_quick', False) and 'fast' in coders:
        # spindle-fast: only the faster coders (the adaptive one if none can take it), and only the predictor with the
        # smallest residuals (their bits estimated from a sample).
        coders = ('fast',)
        if len(available) > 1:
            costs = []
            for m in available:
                res, _ = _predict(q - base, cx.laser, firing, m, step32, num_lasers, True)
                costs.append(float(np.log2(1.0 + np.abs(res[::QUICK_SAMPLE])).sum()))
            available = [available[int(np.argmin(costs))]]

    saved = choices.current()

    def streams(mode: int, coders: tuple) -> tuple:
        """ The streams of one predictor: (the header, that of the adaptive coder, that of the faster coders). """
        with choices.inherit(saved):        # The scope of the choices of the calling thread (choices.py).
            res, ctx = _predict(q - base, cx.laser, firing, mode, step32, num_lasers, True)
            if cx.side is not None:
                ctx = ctx * cx.side_count + cx.side
            head = struct.pack('<Bfq', mode, step32, base)
            num_ctx = NUM_PRED_CTX * cx.side_count
            blob = head + encode_res(res, ctx, cx.laser, num_ctx) if 'adaptive' in coders else None
            fast = None
            if 'fast' in coders:
                # A stream of mostly zeros takes the run coder, any other the fast coder (in pieces if it is long).
                with choices.scope('{}/{}'.format(site, mode)):
                    fast = encode_runs(res, ctx, cx.laser, num_ctx)
                    if fast is None and len(q) >= PIECES_MIN:
                        fast = encode_pieces(q - base, cx, mode, step32, num_lasers)
                    elif fast is None:
                        fast = encode_fast(res, ctx, cx.laser, firing, num_ctx)
                        fast = None if fast is None else bytes([FAST]) + fast
            return head, blob, fast

    def tries(coders: tuple) -> tuple:
        """ The smallest stream of the adaptive coder and of the faster coders over the predictors. """
        # The predictors side by side on the threads, then the smallest streams in the order of the predictors.
        if cx.threads is None or cx.threads.count == 1:
            found = [streams(mode, coders) for mode in available]
        else:
            found = cx.threads.map(lambda mode: streams(mode, coders), available)
        best, best_fast = None, None
        for head, blob, fast in found:
            if blob is not None and (best is None or len(blob) < len(best)):
                best = blob
            if fast is not None and (best_fast is None or len(head) + len(fast) < len(best_fast)):
                best_fast = head + fast
        return best, best_fast

    best, best_fast = tries(coders)
    if best is None and best_fast is None:
        best, best_fast = tries(('adaptive',))      # Fixed to a faster coder that this stream cannot take.
    # The faster coders unless they cost more than FAST_MARGIN (a fraction) above the adaptive coder (PIECES_MARGIN for
    # the fast coder in pieces: the threads decode it side by side).
    margin = PIECES_MARGIN if best_fast is not None and best_fast[13] == PIECES else FAST_MARGIN
    if best_fast is not None and (best is None or len(best_fast) <= len(best) * (1 + margin)):
        choices.record(site, '{}/fast'.format(best_fast[0]))
        return best_fast
    choices.record(site, '{}/adaptive'.format(best[0]))
    return best


@njit(inline='always')
def _dec_bit(code, rng, pos, data, probs, ctx, idx):
    """ dec_bit() of entropy.py with the state in local variables. :return: (bit, code, range, pos). """
    p = np.int64(probs[ctx, idx])
    bound = (rng >> 11) * p
    bit = np.int64(code >= bound)
    sel = -bit
    code -= bound & sel
    rng = bound + ((rng - 2 * bound) & sel)
    probs[ctx, idx] = p + ((((2048 - p) >> 4) & ~sel) - ((p >> 4) & sel))
    while rng < (1 << 24):
        rng = (rng << 8) & 0xFFFFFFFF
        code = ((code << 8) | np.int64(data[pos])) & 0xFFFFFFFF
        pos += 1
    return bit, code, rng, pos


# The probabilities of the one-pass decoder in a compact order: the suffix bits of an exponent e (e - 1 of them) follow
# those of e - 1 directly, instead of MAX_EXP apart as in entropy.py. The same probabilities, relabelled, so the same
# integers. But a context takes 302 instead of 602 entries, and the few that a small integer uses share a cache line.
COMPACT_SIZE = INT_SUFFIX + (MAX_EXP - 1) * MAX_EXP // 2


@njit(inline='always')
def _dec_int(code, rng, pos, data, probs, ctx):
    """
    dec_int() of entropy.py (signed) with the state in local variables and the probabilities in the compact order
    (COMPACT_SIZE per context). :return: (value, code, range, pos).
    """
    bit, code, rng, pos = _dec_bit(code, rng, pos, data, probs, ctx, INT_ZERO)
    if bit == 0:
        return 0, code, rng, pos
    negative, code, rng, pos = _dec_bit(code, rng, pos, data, probs, ctx, INT_SIGN)
    e = 1
    while e < MAX_EXP:
        bit, code, rng, pos = _dec_bit(code, rng, pos, data, probs, ctx, INT_PREFIX + e - 1)
        if bit == 0:
            break
        e += 1
    m = 1
    base = INT_SUFFIX + (e - 2) * (e - 1) // 2
    for i in range(e - 2, -1, -1):
        bit, code, rng, pos = _dec_bit(code, rng, pos, data, probs, ctx, base + i)
        m = (m << 1) | bit
    return (-m if negative else m), code, rng, pos


@njit(cache=True, nogil=True)
def _decode_q_adaptive(data, laser, firing, mode, step, num_lasers, side, side_count):
    """
    decode_q() for a stream of _encode_adaptive() in one pass: the contexts and the predictions of _predict() and the
    residuals of _decode_adaptive(), with the coder state in local variables. The same integers as the three steps.
    :param data: <np.uint8>. The residual stream (without its flag byte), padded with zeros.
    :param side: <np.int64: N>. The side contexts (zeros if none).
    :return: <np.int64: N>. The integers minus the base.
    """
    n = len(laser)
    q = np.empty(n, np.int64)
    probs = np.full((NUM_PRED_CTX * side_count * MAG, COMPACT_SIZE), PROB_INIT, dtype=np.uint16)
    mag = np.zeros(num_lasers, np.int64)
    last = np.full(num_lasers, -1, np.int64)
    num_firings = 1 + (np.max(firing) if n > 0 and mode == SAME else 0)
    first = np.full(num_firings, -1, np.int64)
    offset = np.zeros(num_lasers, np.int64)
    code = 0
    for i in range(5):
        code = ((code << 8) | np.int64(data[i])) & 0xFFFFFFFF
    rng = 0xFFFFFFFF
    pos = 5
    for i in range(n):
        l = laser[i]
        j = last[l]
        pred = 0
        c = 0
        k = first[firing[i]] if mode == SAME else -1
        if mode == ORDER:
            if i > 0:
                pred = q[i - 1]
                c = 1 + (1 if laser[i] < laser[i - 1] else 0) + (2 if firing[i] != firing[i - 1] else 0)
        elif mode == SAME and k >= 0:
            pred = q[k] + offset[l] - offset[laser[k]]
            c = 1
        elif mode == LASER or mode == FIRING or mode == SAME:
            if j >= 0:
                pred = q[j]
                gap = firing[i] - firing[j]
                if mode != LASER:
                    pred += np.int64(np.round(step * gap))
                g = abs(gap)
                b = 0
                while g > 0 and b < 6:
                    b += 1
                    g >>= 1
                c = 2 + min(b, 5) if mode == SAME else 1 + b
            elif i > 0:
                pred = q[i - 1]
                c = 8
        ctx = (c * side_count + side[i]) * MAG + mag[l]
        res, code, rng, pos = _dec_int(code, rng, pos, data, probs, ctx)
        q[i] = res + pred
        m, b = abs(res), 0
        while m > 0 and b < MAG - 1:
            b += 1
            m >>= 1
        mag[l] = b
        last[l] = i
        if mode == SAME:
            if k < 0:
                first[firing[i]] = i
            else:
                offset[l] = q[i] - q[k] + offset[laser[k]]
    return q


def decode_q(blob: bytes, cx: Context) -> np.ndarray:
    """ The inverse of encode_q(). """
    mode, step32, base = struct.unpack('<Bfq', blob[:13])
    n = len(cx.laser)
    if mode == CONST:
        return np.full(n, base, dtype=np.int64)
    if mode == COLUMN:
        return cx.firing + base
    firing = cx.firing if cx.firing is not None else np.zeros(n, dtype=np.int64)
    num_lasers = int(cx.laser.max()) + 1 if n else 1
    if n and blob[13] == FAST:
        # The fast residuals: one pass with the rANS decoder.
        side = cx.side if cx.side is not None else np.zeros(n, dtype=np.int64)
        q = decode_fast(blob[14:], cx.laser, firing, mode, np.float32(step32), num_lasers,
                        np.ascontiguousarray(side, dtype=np.int64), cx.side_count)
        q += base            # In place: a new array of every point costs about as much as a simple pass.
        return q
    if n and blob[13] == PIECES:
        side = cx.side if cx.side is not None else np.zeros(n, dtype=np.int64)
        q = decode_pieces(blob[14:], cx.laser, firing, mode, np.float32(step32), num_lasers,
                          np.ascontiguousarray(side, dtype=np.int64), cx.side_count, cx.threads)
        q += base
        return q
    if n and blob[13] == RUNS:
        data = np.frombuffer(blob[14:] + bytes(PAD), dtype=np.uint8)
        side = cx.side if cx.side is not None else np.zeros(n, dtype=np.int64)
        q = _decode_q_runs(data, cx.laser, firing, mode, np.float32(step32), num_lasers,
                           np.ascontiguousarray(side, dtype=np.int64), cx.side_count)
        q += base
        return q
    if n and blob[13] == 2:
        # The adaptive residuals (the common case): one pass.
        data = np.frombuffer(blob[14:] + bytes(PAD), dtype=np.uint8)
        side = cx.side if cx.side is not None else np.zeros(n, dtype=np.int64)
        q = _decode_q_adaptive(data, cx.laser, firing, mode, np.float32(step32), num_lasers,
                               np.ascontiguousarray(side, dtype=np.int64), cx.side_count)
        q += base
        return q
    _, ctx = _predict(np.zeros(n, dtype=np.int64), cx.laser, firing, mode, step32, num_lasers, True)
    if cx.side is not None:
        ctx = ctx * cx.side_count + cx.side
    res = decode_res(blob[13:], ctx, cx.laser, NUM_PRED_CTX * cx.side_count)
    return _predict(res, cx.laser, firing, mode, step32, num_lasers, False)[0] + base


# ---------------------------------------------------------------------------------------------------------------------
# The fast residual coder: rANS with a few static tables per sweep.
# ---------------------------------------------------------------------------------------------------------------------
# The adaptive coder above takes several binary decisions per value. The fast coder takes one table lookup per value. A residual u (zigzag, or as it is if no residual is negative) is one symbol:
# 0 to FAST_DIRECT - 1 as they are, a larger one as its bit length and the bit below the top one (2 symbols per bit
# length), followed by its other bits as raw bits. The context of a residual is that of the adaptive coder (the
# predictor, the side context, the size of the last residual of the same laser) and the size of the last residual of
# the same firing (the laser before it in the firing). The encoder groups the contexts of a sweep into at most
# FAST_TABLES tables of symbol frequencies (k-means on the counts), and stores the map from the used contexts to the
# tables, the tables and the rANS stream (32-bit state, renormalized by 16-bit words, 11-bit probabilities).

FAST = 3                   # The flag of a residual stream of the fast coder (2: the adaptive coder).
QUICK_SAMPLE = 8           # spindle-fast: every this many residuals estimate the bits of a predictor.
QUICK_TABLES = 4           # spindle-fast: the number of tables of the fast coder (no search).
FAST_MARGIN = 0.05         # The fast coder is used unless it is more than this fraction larger. None: never.
FAST_DIRECT = 16           # The residuals coded as their own symbol.
FAST_SYMBOLS = FAST_DIRECT + 2 * 24
FAST_TABLES = 32           # The largest number of tables.
PROB_BITS = 11
PROB_SCALE = 1 << PROB_BITS
RANS_L = 1 << 16               # The lower end of the rANS state (32 bits, renormalized by 16-bit words).


@njit(inline='always')
def _bit_length(m):
    b = 0
    while m > 0:
        b += 1
        m >>= 1
    return b


@njit(cache=True, nogil=True)
def _fast_prepare(res, ctx, laser, firing, num_lasers, num_firings, nonneg):
    """
    The context, symbol and raw bits of every residual for the fast coder (the encoder knows all residuals).
    :return: (<np.int64: N> full context, <np.int64: N> symbol, <np.int64: N> raw bits, <np.int64: N> number of raw bits).
    """
    n = len(res)
    full = np.empty(n, np.int64)
    sym = np.empty(n, np.int64)
    raw = np.zeros(n, np.int64)
    nraw = np.zeros(n, np.int64)
    mag = np.zeros(num_lasers, np.int64)
    above = np.zeros(num_firings, np.int64)
    for i in range(n):
        l, f = laser[i], firing[i]
        full[i] = (ctx[i] * MAG + mag[l]) * MAG + above[f]
        r = res[i]
        u = r if nonneg else (2 * r if r >= 0 else -2 * r - 1)
        if u < FAST_DIRECT:
            sym[i] = u
        else:
            b = _bit_length(u)
            sym[i] = FAST_DIRECT + 2 * (b - 5) + ((u >> (b - 2)) & 1)
            nraw[i] = b - 2
            raw[i] = u & ((1 << (b - 2)) - 1)
        b = min(_bit_length(abs(r)), MAG - 1)
        mag[l] = b
        above[f] = b
    return full, sym, raw, nraw


@njit(inline='always')
def _rans_put(x, out, pos, cum, freq):
    """ Encode one symbol (in reverse order): at most one word out. :return: (state, pos). """
    if x >= ((RANS_L >> PROB_BITS) << 16) * freq:
        out[pos] = x & 0xFFFF
        pos += 1
        x >>= 16
    return ((x // freq) << PROB_BITS) + (x % freq) + cum, pos


@njit(cache=True, nogil=True)
def _rans_encode(table, sym, raw, nraw, cum, freq):
    """
    The rANS stream of the symbols and their raw bits (raw bits of up to PROB_BITS bits per step, as uniform symbols).
    :return: <np.uint16>. The stream in the order of the decoder.
    """
    n = len(sym)
    out = np.empty(8 + 3 * n, np.uint16)
    pos = 0
    x = np.int64(RANS_L)
    for i in range(n - 1, -1, -1):
        k = nraw[i]
        if k > PROB_BITS:
            # Two chunks: the decoder reads the high part first, so the low part goes in first.
            lo = k - PROB_BITS
            x, pos = _rans_put(x, out, pos, (raw[i] & ((1 << lo) - 1)) << (PROB_BITS - lo), 1 << (PROB_BITS - lo))
            x, pos = _rans_put(x, out, pos, raw[i] >> lo, 1)
        elif k > 0:
            x, pos = _rans_put(x, out, pos, raw[i] << (PROB_BITS - k), 1 << (PROB_BITS - k))
        t, s = table[i], sym[i]
        x, pos = _rans_put(x, out, pos, cum[t, s], freq[t, s])
    out[pos] = x & 0xFFFF
    out[pos + 1] = x >> 16
    pos += 2
    return out[:pos][::-1].copy()


def _normalize(counts: np.ndarray) -> np.ndarray:
    """ Symbol counts scaled to frequencies that sum to PROB_SCALE, every used symbol at least 1. """
    tot = counts.sum()
    f = np.where(counts > 0, np.maximum(1, np.round(counts * PROB_SCALE / max(tot, 1))), 0).astype(np.int64)
    while f.sum() != PROB_SCALE:
        d = PROB_SCALE - f.sum()
        # Change the largest frequencies, where it costs the least.
        i = int(np.argmax(f))
        f[i] += max(d, 1 - f[i]) if d < 0 else d
    return f


def _group_sums(counts: np.ndarray, assign: np.ndarray, k: int) -> np.ndarray:
    """
    The sum of the rows of every group, as np.array([counts[assign == j].sum(0) for j in range(k)]), but as one matrix
    product instead of k masks. The counts are whole numbers, so every partial sum is exact and the order of the
    additions does not change the result.
    :param counts: <float: C, S>. Whole numbers below 2^53.
    :param assign: <np.int64: C>. The group of every row, 0 to k - 1.
    :param k: The number of groups.
    :return: <float: k, S>. The sums.
    """
    member = np.zeros((k, len(counts)))
    member[assign, np.arange(len(counts))] = 1.0
    return member @ counts


def _cluster(counts: np.ndarray, k: int) -> np.ndarray:
    """
    Group contexts with similar symbol counts into k tables (k-means with the code length as distance).
    :param counts: <float: C, S>. The symbol counts of every used context.
    :return: <np.int64: C>. The table of every context, 0 to at most k - 1, without empty tables.
    """
    if k >= len(counts):
        return np.arange(len(counts), dtype=np.int64)
    order = np.argsort(-counts.sum(1), kind='stable')
    q = counts[order[:k]] + 0.5
    assign = np.zeros(len(counts), dtype=np.int64)
    for _ in range(12):
        log_q = np.log2(q / q.sum(1, keepdims=True))
        new = np.argmax(counts @ log_q.T, axis=1)
        if np.array_equal(new, assign) and _ > 0:
            break
        assign = new
        q = _group_sums(counts, assign, len(q)) + 0.1
    used, assign = _unique_inverse(assign)
    return assign.ravel().astype(np.int64)


def _unique_inverse(values: np.ndarray) -> tuple:
    """
    np.unique(values, return_inverse=True) for integers from 0, by counting instead of sorting.
    :param values: <np.int64: N>. Integers from 0, N > 0.
    :return: (<np.int64> the sorted distinct values, <np.int64: N> the index of every value among them).
    """
    top = int(values.max())
    if top > 4 * len(values) + (1 << 20):
        # Too sparse to count.
        used, inv = np.unique(values, return_inverse=True)
        return used, inv.ravel()
    present = np.bincount(values, minlength=top + 1) > 0
    return np.flatnonzero(present), (np.cumsum(present) - 1)[values]


def encode_fast(res: np.ndarray, ctx: np.ndarray, laser: np.ndarray, firing: np.ndarray, num_ctx: int) -> Optional[bytes]:
    """
    The residuals with the fast coder (see above), or None if they are too large for it.
    :param res: <np.int64: N>. The residuals.
    :param ctx: <np.int64: N>. Their contexts (predictor and side), 0 to num_ctx - 1.
    :param laser: <np.int64: N>. The laser of every point.
    :param firing: <np.int64: N>. The firing of every point (zeros without a grid).
    :param num_ctx: The number of contexts.
    :return: The stream: a flag (no negative residual), the number of symbols, of tables and of used contexts, then the
        map of the used contexts to the tables, the frequencies of the tables and the rANS stream.
    """
    if len(res) == 0 or np.abs(res).max() >= BIG:
        return None
    nonneg = bool(res.min() >= 0)
    full, sym, raw, nraw = _fast_prepare(res, ctx, laser, firing, int(laser.max()) + 1, int(firing.max()) + 1, nonneg)
    tables, inv, cum, freq = _fast_tables(full, sym, nraw)
    stream = _rans_encode(inv, sym, raw, nraw, cum, freq)
    return bytes([nonneg]) + tables[0] + pack([tables[1], tables[2], stream.tobytes()])


def _fast_tables(full: np.ndarray, sym: np.ndarray, nraw: np.ndarray) -> tuple:
    """
    The tables of the fast coder for the symbols of a stream (see encode_fast()).
    :param full: <np.int64: N>. The full context of every symbol.
    :param sym: <np.int64: N>. The symbols.
    :param nraw: <np.int64: N>. Their numbers of raw bits.
    :return: ((the sizes, the map of the contexts to the tables, the frequencies of the tables), <np.int64: N> the table
              of every symbol, <np.int64: T, S> the start of every symbol in its table, <np.int64: T, S> the
              frequencies).
    """
    num_sym = int(sym.max()) + 1
    used, inv = _unique_inverse(full)
    # The count of every symbol in every context, as np.add.at(counts, (inv, sym), 1), but with bincount.
    counts = np.bincount(inv * num_sym + sym, minlength=len(used) * num_sym).reshape(len(used), num_sym).astype(float)
    gaps = np.diff(np.r_[-1, used]) - 1
    raw_bits = int(nraw.sum())
    best = None
    numbers = [k for k in (1, 2, 4, 8, 16, FAST_TABLES) if k == 1 or k <= len(used)]
    fix = choices.fixed('tables', '1')
    if fix is None and choices.setting('extra_quick', False):
        fix = str(QUICK_TABLES)       # spindle-fast: one number of tables, not the search.
    if fix is not None:
        # Fixed per lidar (choices.py): that number of tables, or as many as there are contexts.
        numbers = [max(k for k in numbers if k <= int(fix))]
    sizes = {}
    for k in numbers:
        assign = _cluster(counts, k)
        tables = _group_sums(counts, assign, int(assign.max()) + 1)
        freq = np.array([_normalize(t) for t in tables])
        with np.errstate(divide='ignore'):
            bits = -(tables * np.where(freq > 0, np.log2(np.maximum(freq, 1) / PROB_SCALE), 0)).sum() + raw_bits
        head = encode_big(np.r_[gaps, assign], np.r_[np.zeros(len(gaps), np.int64), np.ones(len(assign), np.int64)], 2)
        body = encode_big(freq.ravel(), np.minimum(np.tile(np.arange(num_sym), len(freq)), 15), 16)
        size = bits / 8 + len(head) + len(body)
        sizes[k] = size
        if best is None or size < best[0]:
            best = (size, assign, freq, head, body, k)
    _, assign, freq, head, body, k = best
    choices.record('tables', k, sizes if fix is None else None)
    cum = np.cumsum(freq, axis=1) - freq
    return (struct.pack('<BBI', num_sym, len(freq), len(used)), head, body), assign[inv], cum, freq


@njit(inline='always')
def _rans_renorm(x, pos, data):
    """ Read one word if the state is below RANS_L (never more than one is needed), without a branch. """
    r = np.int64(x < RANS_L)
    x = (x << (16 * r)) | (np.int64(data[pos]) & -r)
    return x, pos + r


# The smallest residual (zigzag) of every symbol and its number of raw bits.
SYM_BASE = np.array([u if u < FAST_DIRECT else (2 + (u - FAST_DIRECT) % 2) << ((u - FAST_DIRECT) // 2 + 3)
                     for u in range(FAST_SYMBOLS)], dtype=np.int64)
SYM_RAW = np.array([0 if u < FAST_DIRECT else (u - FAST_DIRECT) // 2 + 3 for u in range(FAST_SYMBOLS)], dtype=np.int64)

# The size of a residual for the context (the bit length, at most MAG - 1), by table up to 2^11.
MAG_OF = np.array([min(int(v).bit_length(), MAG - 1) for v in range(1 << (MAG - 1))], dtype=np.int64)


@njit(cache=True, nogil=True)
def _decode_q_fast(data, cmap, freq, laser, firing, mode, step, num_lasers, side, side_count, nonneg):
    """
    decode_q() for a stream of the fast coder in one pass: the predictions of _predict() and the residuals of the rANS
    stream. The same integers as the encoder.
    :param data: <np.uint16>. The rANS stream, padded with zeros.
    :param cmap: <np.uint8: C>. The table of every full context.
    :param freq: <np.int64: K, S>. The frequencies of the tables.
    :return: <np.int64: N>. The integers minus the base.
    """
    n = len(laser)
    num_full = len(cmap)
    num_tables, num_sym = freq.shape
    # The symbol of every slot of every table (small, so that it stays in the cache), and the start of every symbol.
    sym_of = np.zeros((num_tables, PROB_SCALE), np.uint8)
    cum = np.zeros((num_tables, num_sym), np.int64)
    for t in range(num_tables):
        c = 0
        for s in range(num_sym):
            cum[t, s] = c
            for j in range(c, c + freq[t, s]):
                sym_of[t, j] = s
            c += freq[t, s]
    q = np.empty(n, np.int64)
    mag = np.zeros(num_lasers, np.int64)
    num_firings = 1 + (np.max(firing) if n > 0 else 0)
    above = np.zeros(num_firings, np.int64)
    last = np.full(num_lasers, -1, np.int64)
    first = np.full(num_firings if mode == SAME else 1, -1, np.int64)
    offset = np.zeros(num_lasers, np.int64)
    x = (np.int64(data[0]) << 16) | np.int64(data[1])
    pos = 2
    mask = PROB_SCALE - 1
    for i in range(n):
        l = laser[i]
        f = firing[i]
        # The prediction and context of _predict(), written out as in _decode_q_adaptive() (a helper function is slow).
        j = last[l]
        pred = 0
        c = 0
        k = first[f] if mode == SAME else -1
        if mode == ORDER:
            if i > 0:
                pred = q[i - 1]
                c = 1 + (1 if laser[i] < laser[i - 1] else 0) + (2 if firing[i] != firing[i - 1] else 0)
        elif mode == SAME and k >= 0:
            pred = q[k] + offset[l] - offset[laser[k]]
            c = 1
        elif mode == LASER or mode == FIRING or mode == SAME:
            if j >= 0:
                pred = q[j]
                gap = firing[i] - firing[j]
                if mode != LASER:
                    pred += np.int64(np.round(step * gap))
                g = abs(gap)
                b = 0
                while g > 0 and b < 6:
                    b += 1
                    g >>= 1
                c = 2 + min(b, 5) if mode == SAME else 1 + b
            elif i > 0:
                pred = q[i - 1]
                c = 8
        fc = ((c * side_count + side[i]) * MAG + mag[l]) * MAG + above[f]
        t = np.int64(cmap[fc]) if fc < num_full else 0
        slot = x & mask
        s = np.int64(sym_of[t, slot])
        x = freq[t, s] * (x >> PROB_BITS) + slot - cum[t, s]
        x, pos = _rans_renorm(x, pos, data)
        # The raw bits of the symbol (none for a small residual: then the state is unchanged), without a branch
        # except for the rare residuals of 2^13 and more.
        kraw = SYM_RAW[s]
        v = np.int64(0)
        if kraw > PROB_BITS:
            # The high PROB_BITS bits as a uniform symbol of frequency 1, then the rest.
            v = x & mask
            x, pos = _rans_renorm(x >> PROB_BITS, pos, data)
            kraw -= PROB_BITS
        sh = PROB_BITS - kraw
        slot = x & mask
        v = (v << kraw) | (slot >> sh)
        x, pos = _rans_renorm(((x >> PROB_BITS) << sh) + (slot & ((1 << sh) - 1)), pos, data)
        u = SYM_BASE[s] | v
        res = u if nonneg else (u >> 1) ^ -(u & 1)
        q[i] = res + pred
        a = abs(res)
        b = MAG_OF[a] if a < (1 << (MAG - 1)) else MAG - 1
        mag[l] = b
        above[f] = b
        last[l] = i
        if mode == SAME:
            if k < 0:
                first[f] = i
            else:
                offset[l] = q[i] - q[k] + offset[laser[k]]
    return q


def _read_tables(blob: bytes) -> tuple:
    """
    The tables of a stream of the fast coder.
    :param blob: The stream of encode_fast() (or of encode_pieces() after its flag and count).
    :return: (whether no residual is negative, <np.uint8: C> the table of every full context, <np.int64: T, S> the
              frequencies of the tables, the rANS streams).
    """
    nonneg, num_sym, num_tables, num_used = struct.unpack('<BBBI', blob[:7])
    _, blobs = unpack(blob[7:])
    head, body = blobs[:2]
    ids = decode_big(head, np.r_[np.zeros(num_used, np.int64), np.ones(num_used, np.int64)], 2)
    used = np.cumsum(ids[:num_used] + 1) - 1
    cmap = np.zeros(int(used[-1]) + 1, dtype=np.uint8)
    cmap[used] = ids[num_used:]
    freq = decode_big(body, np.minimum(np.tile(np.arange(num_sym), num_tables), 15), 16).reshape(num_tables, num_sym)
    return bool(nonneg), cmap, freq, blobs[2:]


def decode_fast(blob: bytes, laser: np.ndarray, firing: np.ndarray, mode: int, step: float, num_lasers: int,
                side: np.ndarray, side_count: int) -> np.ndarray:
    """ The integers (minus the base) of a stream of encode_fast() under the predictor mode. """
    nonneg, cmap, freq, (stream,) = _read_tables(blob)
    data = np.frombuffer(stream + bytes(PAD), dtype=np.uint16)
    return _decode_q_fast(data, cmap, freq, laser, firing, mode, step, num_lasers, side, side_count, nonneg)


# ---------------------------------------------------------------------------------------------------------------------
# The fast coder in pieces: a long stream is cut into pieces of consecutive points that share the tables of
# the fast coder, each with its own rANS stream and its own predictor state (a piece starts like a stream of its own).
# The threads of the decoder decode the pieces side by side. The pieces follow from the number of points and the number
# of pieces, so only the number is stored.
# ---------------------------------------------------------------------------------------------------------------------

PIECES = 5                 # The flag of a residual stream of the fast coder in pieces.
PIECE_POINTS = 16384       # A stream of at least PIECES_MIN points is cut into pieces of about PIECE_POINTS points,
PIECES_MIN = 2 * PIECE_POINTS
MAX_PIECES = 32            # at most MAX_PIECES.
PIECES_MARGIN = 0.15       # The fast coder in pieces is used unless it is more than this fraction larger than the
                           # adaptive coder (whose stream the decoder cannot cut).


def piece_bounds(n: int) -> np.ndarray:
    """ :return: <np.int64: P + 1>. The first point of every piece of a stream of n points, and n. """
    count = int(min(MAX_PIECES, max(1, round(n / PIECE_POINTS))))
    return (np.arange(count + 1, dtype=np.int64) * n) // count


def encode_pieces(q: np.ndarray, cx: Context, mode: int, step: float, num_lasers: int) -> Optional[bytes]:
    """
    Integers (minus their base) with a predictor and the fast coder in pieces, or None if a residual is too large.
    :param q: <np.int64: N>. The integers minus the base.
    :param cx: The context.
    :param mode: The predictor.
    :param step: The step of the FIRING predictor (float32).
    :param num_lasers: The number of lasers (as the decoder finds it).
    :return: The residual stream with its flag: PIECES, the number of pieces (2 bytes), the tables of the fast coder
             and the rANS stream of every piece (as encode_fast()).
    """
    n = len(q)
    firing = cx.firing if cx.firing is not None else np.zeros(n, dtype=np.int64)
    bounds = piece_bounds(n)
    pieces = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        res, ctx = _predict(q[a:b], cx.laser[a:b], firing[a:b], mode, step, num_lasers, True)
        if cx.side is not None:
            ctx = ctx * cx.side_count + cx.side[a:b]
        if np.abs(res).max() >= BIG:
            return None
        pieces.append((res, ctx))
    nonneg = bool(min(res.min() for res, _ in pieces) >= 0)
    num_firings = int(firing.max()) + 1
    prepared = [_fast_prepare(res, ctx, cx.laser[a:b], firing[a:b], num_lasers, num_firings, nonneg)
                for (res, ctx), a, b in zip(pieces, bounds[:-1], bounds[1:])]
    full, sym, nraw = (np.concatenate([p[i] for p in prepared]) for i in (0, 1, 3))
    tables, inv, cum, freq = _fast_tables(full, sym, nraw)
    streams = [_rans_encode(inv[a:b], p[1], p[2], p[3], cum, freq).tobytes()
               for p, a, b in zip(prepared, bounds[:-1], bounds[1:])]
    return (bytes([PIECES]) + struct.pack('<H', len(streams)) + bytes([nonneg]) + tables[0] +
            pack([tables[1], tables[2]] + streams))


def decode_pieces(blob: bytes, laser: np.ndarray, firing: np.ndarray, mode: int, step: float, num_lasers: int,
                  side: np.ndarray, side_count: int, threads=None) -> np.ndarray:
    """
    The integers (minus the base) of a stream of encode_pieces() after its flag. The threads decode the pieces.
    The other parameters are those of decode_fast().
    :param threads: The threads (laser_blocks.Threads), or None: one.
    :return: <np.int64: N>. The integers minus the base.
    """
    (count,) = struct.unpack('<H', blob[:2])
    nonneg, cmap, freq, streams = _read_tables(blob[2:])
    n = len(laser)
    bounds = piece_bounds(n)
    assert len(bounds) == count + 1 == len(streams) + 1, 'The pieces of a stream do not match its points'
    q = np.empty(n, dtype=np.int64)

    def one(i):
        a, b = int(bounds[i]), int(bounds[i + 1])
        data = np.frombuffer(streams[i] + bytes(PAD), dtype=np.uint16)
        q[a:b] = _decode_q_fast(data, cmap, freq, laser[a:b], firing[a:b], mode, step, num_lasers, side[a:b],
                                side_count, nonneg)
    if threads is None or threads.count == 1:
        for i in range(count):
            one(i)
    else:
        threads.map(one, list(range(count)))
    return q


# ---------------------------------------------------------------------------------------------------------------------
# The run coder: the adaptive coder for streams with mostly zero residuals.
# ---------------------------------------------------------------------------------------------------------------------
# The length of every run of zero residuals is coded (context: the size of the run before), then the nonzero residual
# after it with the contexts of the adaptive coder. The decoder takes no decision for a zero in a run, so a stream of
# mostly zeros (Waymo's pose index, the column of a lidar with gaps) costs about one prediction per point.

RUNS = 4                   # The flag of a residual stream of the run coder.
RUNS_MIN_ZEROS = 0.9       # The run coder is tried if at least this fraction of the residuals is zero (else it is slower).


@njit(cache=True, nogil=True)
def _encode_runs(res, ctx, laser, num_ctx, num_lasers):
    """ The residuals as runs of zeros and the nonzero residuals (see above). """
    n = len(res)
    state, out = enc_init(16 + 8 * n)
    probs = np.full((num_ctx * MAG, INT_SIZE), PROB_INIT, dtype=np.uint16)
    run_probs = np.full((MAG, INT_SIZE), PROB_INIT, dtype=np.uint16)
    mag = np.zeros(num_lasers, np.int64)
    run_ctx = 0
    i = 0
    while True:
        # The run of zeros from i.
        j = i
        while j < n and res[j] == 0:
            mag[laser[j]] = 0
            j += 1
        enc_int(state, out, run_probs, run_ctx, j - i, True)
        run_ctx = min(_bit_length(j - i), MAG - 1)
        if j >= n:
            break
        enc_int(state, out, probs, ctx[j] * MAG + mag[laser[j]], res[j], True)
        mag[laser[j]] = min(_bit_length(abs(res[j])), MAG - 1)
        i = j + 1
        if i >= n:
            break
    return enc_finish(state, out)


@njit(cache=True, nogil=True)
def _decode_q_runs(data, laser, firing, mode, step, num_lasers, side, side_count):
    """ decode_q() for a stream of the run coder in one pass (as _decode_q_adaptive()). """
    n = len(laser)
    q = np.empty(n, np.int64)
    probs = np.full((NUM_PRED_CTX * side_count * MAG, COMPACT_SIZE), PROB_INIT, dtype=np.uint16)
    run_probs = np.full((MAG, COMPACT_SIZE), PROB_INIT, dtype=np.uint16)
    mag = np.zeros(num_lasers, np.int64)
    last = np.full(num_lasers, -1, np.int64)
    num_firings = 1 + (np.max(firing) if n > 0 and mode == SAME else 0)
    first = np.full(num_firings, -1, np.int64)
    offset = np.zeros(num_lasers, np.int64)
    code = 0
    for i in range(5):
        code = ((code << 8) | np.int64(data[i])) & 0xFFFFFFFF
    rng = 0xFFFFFFFF
    pos = 5
    run, code, rng, pos = _dec_int(code, rng, pos, data, run_probs, 0)
    run_ctx = min(_bit_length(run), MAG - 1)
    for i in range(n):
        l = laser[i]
        f = firing[i]
        # The prediction and context of _predict(), written out as in _decode_q_adaptive() (a helper function is slow).
        j = last[l]
        pred = 0
        c = 0
        k = first[f] if mode == SAME else -1
        if mode == ORDER:
            if i > 0:
                pred = q[i - 1]
                c = 1 + (1 if laser[i] < laser[i - 1] else 0) + (2 if firing[i] != firing[i - 1] else 0)
        elif mode == SAME and k >= 0:
            pred = q[k] + offset[l] - offset[laser[k]]
            c = 1
        elif mode == LASER or mode == FIRING or mode == SAME:
            if j >= 0:
                pred = q[j]
                gap = firing[i] - firing[j]
                if mode != LASER:
                    pred += np.int64(np.round(step * gap))
                g = abs(gap)
                b = 0
                while g > 0 and b < 6:
                    b += 1
                    g >>= 1
                c = 2 + min(b, 5) if mode == SAME else 1 + b
            elif i > 0:
                pred = q[i - 1]
                c = 8
        if run > 0:
            run -= 1
            q[i] = pred
            mag[l] = 0
        else:
            res, code, rng, pos = _dec_int(code, rng, pos, data, probs, (c * side_count + side[i]) * MAG + mag[l])
            q[i] = res + pred
            mag[l] = min(_bit_length(abs(res)), MAG - 1)
            if i + 1 < n:
                run, code, rng, pos = _dec_int(code, rng, pos, data, run_probs, run_ctx)
                run_ctx = min(_bit_length(run), MAG - 1)
        last[l] = i
        if mode == SAME:
            if k < 0:
                first[f] = i
            else:
                offset[l] = q[i] - q[k] + offset[laser[k]]
    return q


def encode_runs(res: np.ndarray, ctx: np.ndarray, laser: np.ndarray, num_ctx: int) -> Optional[bytes]:
    """ The residuals with the run coder (flag included), or None if they are too large or too few are zero. """
    if len(res) == 0 or np.abs(res).max() >= BIG or np.mean(res == 0) < RUNS_MIN_ZEROS:
        return None
    return bytes([RUNS]) + _coders().runs_stream(np.ascontiguousarray(res, dtype=np.int64),
                                                 np.ascontiguousarray(ctx, dtype=np.int64),
                                                 np.ascontiguousarray(laser, dtype=np.int64), num_ctx,
                                                 int(laser.max()) + 1).tobytes()


@njit(cache=True, nogil=True)
def _stable_order(laser, num_lasers):
    """
    np.argsort(laser, kind='stable') for lasers from 0 to num_lasers - 1, by counting. The same permutation.
    :param laser: <np.int64: N>. The laser of every point.
    :param num_lasers: More than the largest laser.
    :return: <np.int64: N>. The points by laser, then by index.
    """
    start = np.zeros(num_lasers + 1, dtype=np.int64)
    for i in range(len(laser)):
        start[laser[i] + 1] += 1
    for j in range(num_lasers):
        start[j + 1] += start[j]
    order = np.empty(len(laser), dtype=np.int64)
    for i in range(len(laser)):
        order[start[laser[i]]] = i
        start[laser[i]] += 1
    return order


def laser_order(cx: Context) -> np.ndarray:
    """
    The points of a context by laser, then by index (np.argsort(cx.laser, kind='stable')), computed once per context
    by counting, as the lasers are small integers.
    :param cx: The context.
    :return: <np.int64: N>. The points by laser, then by index.
    """
    order = getattr(cx, '_laser_order', None)
    if order is None:
        laser = cx.laser
        if len(laser) and 0 <= laser.min() and laser.max() < (1 << 16):
            order = _stable_order(laser, int(laser.max()) + 1)
        else:
            order = np.argsort(laser, kind='stable')
        cx._laser_order = order
    return order


@njit(cache=True, nogil=True)
def _few_distinct(q, limit):
    """
    Whether q has at most limit distinct values. A hash set that stops at limit + 1 values, so that a stream with many
    distinct values is not sorted only to find that out.
    :param q: <np.int64: N>. The values.
    :param limit: The most distinct values, >= 0.
    :return: True if there are at most limit distinct values.
    """
    size = 1
    while size < 2 * (limit + 1):
        size *= 2
    keys = np.zeros(size, dtype=np.int64)
    used = np.zeros(size, dtype=np.bool_)
    count = 0
    for i in range(len(q)):
        v = q[i]
        s = (v * np.int64(-7046029254386353131)) & (size - 1)
        while used[s] and keys[s] != v:
            s = (s + 1) & (size - 1)
        if not used[s]:
            used[s] = True
            keys[s] = v
            count += 1
            if count > limit:
                return False
    return True


@njit(cache=True, nogil=True)
def _unique_few(q, limit):
    """
    np.unique(q, return_inverse=True) where q has at most limit distinct values, with a hash set (_few_distinct())
    instead of a sort of all values: the distinct values are sorted, then every value finds its rank in the set.
    :param q: <np.int64: N>. The values, N > 0.
    :param limit: The most distinct values, >= 0.
    :return: (the number of distinct values, or -1 if there are more than limit, <np.int64: U> the sorted distinct
              values, <np.int64: N> the index of every value among them).
    """
    size = 1
    while size < 2 * (limit + 1):
        size *= 2
    keys = np.zeros(size, dtype=np.int64)
    used = np.zeros(size, dtype=np.bool_)
    slot = np.empty(len(q), dtype=np.int64)
    count = 0
    for i in range(len(q)):
        v = q[i]
        s = (v * np.int64(-7046029254386353131)) & (size - 1)
        while used[s] and keys[s] != v:
            s = (s + 1) & (size - 1)
        if not used[s]:
            used[s] = True
            keys[s] = v
            count += 1
            if count > limit:
                return -1, q[:0].copy(), q[:0].copy()
        slot[i] = s
    table = np.empty(count, dtype=np.int64)
    j = 0
    for s in range(size):
        if used[s]:
            table[j] = keys[s]
            j += 1
    table.sort()
    rank = np.zeros(size, dtype=np.int64)
    for r in range(count):
        v = table[r]
        s = (v * np.int64(-7046029254386353131)) & (size - 1)
        while keys[s] != v:
            s = (s + 1) & (size - 1)
        rank[s] = r
    index = np.empty(len(q), dtype=np.int64)
    for i in range(len(q)):
        index[i] = rank[slot[i]]
    return count, table, index


def firing_step(q: np.ndarray, cx: Context) -> float:
    """
    The median change of q per firing between two points of the same laser (the firing period of a time). The stream
    stores it, so the encoder may find it from a sample (spindle-fast: evenly spaced pairs, at most the setting
    'step_sample').
    """
    if cx.firing is None or len(q) < 2:
        return 0.0
    # By laser, then by index: np.lexsort((np.arange(len(q)), cx.laser)), as one stable sort by counting.
    order = laser_order(cx)
    sample = choices.setting('step_sample', None)
    if sample is not None and len(order) - 1 > sample:
        first = np.linspace(0, len(order) - 2, sample).astype(np.int64)
        a, b = order[first], order[first + 1]
        same = cx.laser[a] == cx.laser[b]
        df = (cx.firing[b] - cx.firing[a])[same]
        dq = (q[b] - q[a])[same]
    else:
        same = cx.laser[order][1:] == cx.laser[order][:-1]
        df = np.diff(cx.firing[order])[same]
        dq = np.diff(q[order])[same]
    ok = df != 0
    return float(np.median(dq[ok] / df[ok])) if ok.any() else 0.0


# ---------------------------------------------------------------------------------------------------------------------
# The coders.
# ---------------------------------------------------------------------------------------------------------------------

SIDE_KINDS = {'range': 0, 'intensity': 1}    # The side contexts IntCoder knows.


@njit(cache=True, nogil=True)
def _side_contexts(points, kinds):
    """
    The side contexts of IntCoder in one pass: for every kind, 8 bins, the first kind the most significant.
    'range' (0): the range in the bins below 5 m, 5 to 10 m, 10 to 20 m, ... 320 m and more (floor(log2(r / 2.5)),
    clipped to 0 to 7, found by comparing with the edges). 'intensity' (1): the decoded intensity // 32, clipped.
    :param points: <np.float32: N, >= 3>. The decoded points (x, y, z, intensity, ...). 'intensity' needs the fourth
                   column.
    :param kinds: <np.int64: K>. The kinds of the context.
    :return: <np.int64: N>. The side context of every point, 0 to 8^K - 1.
    """
    n = points.shape[0]
    side = np.zeros(n, np.int64)
    for i in range(n):
        s = 0
        for kind in kinds:
            if kind == 0:
                x, y, z = np.float64(points[i, 0]), np.float64(points[i, 1]), np.float64(points[i, 2])
                r = math.sqrt(x * x + y * y + z * z)
                # The number of edges below r, without a branch.
                value = ((r >= 5.0) + (r >= 10.0) + (r >= 20.0) + (r >= 40.0) + (r >= 80.0) + (r >= 160.0) +
                         (r >= 320.0))
            else:
                value = min(max(np.int64(points[i, 3]) // 32, 0), 7)
            s = s * 8 + value
        side[i] = s
    return side


class IntCoder:
    """
    An integer or a flag: lossless (bound 0) or within a bound (step 2 bound + 1). 'context' lists what the decoder
    already knows about the point and is part of the context of the residual: 'range' (the decoded range, 8 bins:
    below 5 m, 5 to 10 m, 10 to 20 m, ...) and 'intensity' (the decoded intensity, 8 bins of 32). Waymo's elongation
    grows with the range and falls with the intensity. The previous value of the same laser is always part of the
    context (the size of its residual, see _encode_adaptive()).
    """

    def __init__(self, spec: dict):
        self.bound = int(spec.get('bound', 0))
        self.step = 2 * self.bound + 1
        context = spec.get('context') or []
        self.context = [context] if isinstance(context, str) else list(context)

    def _cx(self, cx: Context) -> Context:
        if not self.context:
            return cx
        key = tuple(self.context)
        if key not in cx.sides:
            # The same side contexts serve every channel with this context (Waymo: four), so they are made once.
            kinds = []
            for name in self.context:
                if name not in SIDE_KINDS:
                    raise ValueError('Unknown context ' + name)
                kinds.append(SIDE_KINDS[name])
            points = cx.points
            if points.dtype != np.float32 or not points.flags['C_CONTIGUOUS']:
                points = np.ascontiguousarray(points, dtype=np.float32)
            side = _side_contexts(points, np.array(kinds, dtype=np.int64))    # No copy: it only reads x, y, z, i.
            cx.sides[key] = cx.with_side(side, 8 ** len(kinds))
        return cx.sides[key]

    def encode(self, values: np.ndarray, cx: Context) -> bytes:
        v = np.asarray(values).astype(np.int64)
        q = np.floor_divide(v + self.bound, self.step)
        return encode_q(q, self._cx(cx), (ORDER, LASER, FIRING, ZERO), 1.0 / self.step)

    def decode(self, blob: bytes, cx: Context) -> np.ndarray:
        q = decode_q(blob, self._cx(cx))
        if self.step != 1:
            q *= self.step
        return q

    def error(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.abs(np.asarray(a).astype(np.int64) - np.asarray(b).astype(np.int64)).max()) if len(a) else 0.0


class FloatCoder:
    """
    A measurement: on the grid 'step' of the file (lossless up to float32, or float64 with 'dtype': 'float64'), or
    within 'bound' (step 2 bound). With 'nan': true a value may be NaN (nuReasoning: the range, which only the top lidar
    has): a flag per point says which values are NaN, and they are coded as 0 in the stream of the values. With
    'predict': 'range' the value is coded as its difference to the distance of the decoded point from the origin (the
    range of a lidar coded in its own frame, nuReasoning's top lidar).
    """

    def __init__(self, spec: dict):
        self.step = float(spec['step']) if 'step' in spec else 2.0 * float(spec['bound'])
        self.dtype = np.dtype(spec.get('dtype', 'float32'))
        self.nan = bool(spec.get('nan', False))
        self.predict = spec.get('predict')
        if self.predict not in (None, 'range'):
            raise ValueError('Unknown prediction of a float channel: {}'.format(self.predict))

    def _base(self, cx: Context) -> np.ndarray:
        """ The prediction of every value on the grid: the distance of the decoded point from the origin, or 0. """
        if self.predict is None:
            return np.zeros(len(cx.laser), dtype=np.int64)
        p = np.asarray(cx.points[:, :3], dtype=np.float64)
        return np.round(np.sqrt(p[:, 0] * p[:, 0] + p[:, 1] * p[:, 1] + p[:, 2] * p[:, 2]) / self.step).astype(np.int64)

    def encode(self, values: np.ndarray, cx: Context) -> bytes:
        v = np.asarray(values, dtype=np.float64)
        if self.nan:
            missing = np.isnan(v)
            v = np.where(missing, 0.0, v)
        q = np.round(v / self.step).astype(np.int64)
        if self.predict is not None:
            q = q - self._base(cx)
            if self.nan:
                q[missing] = 0
        if self.nan:
            return pack([encode_q(missing.astype(np.int64), cx, (ORDER, LASER, ZERO), site='nan'),
                         encode_q(q, cx, (ORDER, LASER, ZERO))])
        return encode_q(q, cx, (ORDER, LASER, ZERO))

    def decode(self, blob: bytes, cx: Context) -> np.ndarray:
        if not self.nan and self.predict is None:
            return (decode_q(blob, cx) * self.step).astype(self.dtype)
        flags, values = unpack(blob)[1] if self.nan else (None, blob)
        q = decode_q(values, cx)
        if self.predict is not None:
            q = q + self._base(cx)
        out = (q * self.step).astype(self.dtype)
        if self.nan:
            out[decode_q(flags, cx) != 0] = np.nan
        return out

    def error(self, a: np.ndarray, b: np.ndarray) -> float:
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        if self.nan:
            # The same NaN, and the other values within the bound.
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                return float('inf')
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        return float(np.abs(a - b).max()) if len(a) else 0.0


class TimeCoder:
    """
    A timestamp or time offset, as integer ticks of 'unit' seconds (int64). Lossless with bound 0, else the ticks are
    quantized with the step 2 b + 1 (b = bound / unit ticks), so the error is at most b ticks. The FIRING predictor
    predicts the time from the latest point of the same laser plus the firing period times the firings between them.
    Where a sweep has few distinct times (Ouster: one time per column of the scan), the table of the distinct times is
    coded, and the index of every point into it. The encoder keeps the smaller of the two (the first byte says which).
    """

    def __init__(self, spec: dict):
        self.unit = float(spec['unit'])
        self.bound = float(spec.get('bound', 0.0))
        self.b = int(np.floor(self.bound / self.unit + 1e-9))
        self.step = 2 * self.b + 1

    def encode(self, values: np.ndarray, cx: Context) -> bytes:
        v = np.asarray(values).astype(np.int64)
        q = np.floor_divide(v + self.b, self.step)
        # The table only pays with few distinct times. They are counted first, so np.unique only runs where it pays.
        table, index = (q[:0], None)
        if len(q) > 0:
            found = _unique_few(np.ascontiguousarray(q, dtype=np.int64), len(q) // 8)
            if found[0] >= 0:
                table, index = found[1], found[2]
        possible = 0 < len(table) <= len(q) // 8
        # Fixed per lidar (choices.py): the table or not, where the sweep allows one.
        fix = choices.fixed('table', 'off') if possible else None
        best = None
        if fix != 'on':
            best = b'\x00' + encode_q(q, cx, (ORDER, LASER, FIRING, SAME), firing_step(q, cx))
        if possible and fix != 'off':
            head = encode_big(np.diff(table), np.zeros(len(table) - 1, dtype=np.int64), 1)
            blob = b'\x01' + pack([struct.pack('<Iq', len(table), int(table[0])) + head,
                                   encode_q(index, cx, (ORDER, LASER, FIRING, SAME), firing_step(index, cx),
                                            site='index')])
            sizes = None if best is None else {'off': len(best), 'on': len(blob)}
            if best is None or len(blob) < len(best):
                best = blob
        if possible:
            choices.record('table', 'on' if best[0] == 1 else 'off', sizes if fix is None else None)
        return best

    def decode(self, blob: bytes, cx: Context) -> np.ndarray:
        if blob[0] == 0:
            q = decode_q(blob[1:], cx)
            if self.step != 1:
                q *= self.step
            return q
        _, (head, body) = unpack(blob[1:])
        count, first = struct.unpack('<Iq', head[:12])
        table = first + np.r_[0, np.cumsum(decode_big(head[12:], np.zeros(count - 1, dtype=np.int64), 1))]
        return table[decode_q(body, cx)] * self.step

    def error(self, a: np.ndarray, b: np.ndarray) -> float:
        """ The largest error in seconds. """
        if not len(a):
            return 0.0
        return float(np.abs(np.asarray(a).astype(np.int64) - np.asarray(b).astype(np.int64)).max()) * self.unit


@njit(cache=True, nogil=True)
def _first_returns(points, mask, laser, firing):
    """
    The first returns of the points in mask in one pass (no copies of the cloud).
    :return: (<np.float64: M> range, <np.float64: M, 3> direction, <np.int64: M> laser, <np.int64: M> firing).
    """
    m = 0
    for i in range(len(mask)):
        m += mask[i]
    d1 = np.empty(m, np.float64)
    u1 = np.empty((m, 3), np.float64)
    out_laser = np.empty(m, np.int64)
    out_firing = np.empty(m, np.int64)
    j = 0
    for i in range(len(mask)):
        if mask[i]:
            x, y, z = np.float64(points[i, 0]), np.float64(points[i, 1]), np.float64(points[i, 2])
            d = math.sqrt(x * x + y * y + z * z)
            e = max(d, 1e-9)
            d1[j] = d
            u1[j, 0] = x / e
            u1[j, 1] = y / e
            u1[j, 2] = z / e
            out_laser[j] = laser[i]
            out_firing[j] = firing[i]
            j += 1
    return d1, u1, out_laser, out_firing


class Return2Coder:
    """
    The second return of a pixel (an extra layer of the grid). The value is a dict with 'mask' <bool: N> (the points of
    the first return that have a second return) and 'xyz' <np.float32: M, 3> (the second returns, in the order of the
    first). The range of a second return is coded along the decoded direction of its first return, with the step tol
    (an error of at most half the bound). Where the point then misses the bound tol (the direction of the first return
    has an error too), a correction of x, y and z with the step 2 tol / sqrt(3) follows, so every point is within tol.
    """

    def __init__(self, spec: dict):
        self.spec = spec

    def encode(self, value: dict, cx: Context) -> bytes:
        mask = np.asarray(value['mask'], dtype=bool)
        xyz = np.asarray(value['xyz'], dtype=np.float64)
        blobs = [encode_q(mask.astype(np.int64), cx, (ORDER, LASER, ZERO), site='mask')]
        d1, u1, laser, firing = self._first(mask, cx)
        tol = cx.tol
        k = np.round((np.linalg.norm(xyz, axis=1) - d1) / tol).astype(np.int64)
        pred = self._predict(u1, d1, k, tol)
        err = np.linalg.norm(pred - xyz, axis=1)
        esc = err > tol * 0.999
        s = 2 * tol / np.sqrt(3) * 0.999
        corr = np.round((xyz[esc] - pred[esc]) / s).astype(np.int64)
        sub = Context(laser, None if cx.firing is None else firing, pred.astype(np.float32), cx.tol, cx.threads)
        blobs.append(encode_q(k, sub, (ORDER, LASER, ZERO), site='range'))
        blobs.append(encode_q(esc.astype(np.int64), sub, (ORDER, LASER, ZERO), site='escapes'))
        blobs.append(encode_big(corr.ravel(), np.zeros(corr.size, dtype=np.int64), 1))
        self.escapes = int(esc.sum())
        return pack(blobs)

    @staticmethod
    def _predict(u1, d1, k, tol):
        return u1 * (d1 + k * tol)[:, None]

    def decode(self, blob: bytes, cx: Context) -> dict:
        _, (b_mask, b_k, b_esc, b_corr) = unpack(blob)
        mask = decode_q(b_mask, cx).astype(bool)
        d1, u1, laser, firing = self._first(mask, cx)
        tol = cx.tol
        sub = Context(laser, None if cx.firing is None else firing, None, cx.tol, cx.threads)
        k = decode_q(b_k, sub)
        pred = self._predict(u1, d1, k, tol)
        esc = decode_q(b_esc, sub).astype(bool)
        s = 2 * tol / np.sqrt(3) * 0.999
        corr = decode_big(b_corr, np.zeros(3 * esc.sum(), dtype=np.int64), 1).reshape(-1, 3)
        pred[esc] += corr * s
        xyz = pred.astype(np.float32)
        # The context of the fields of the second return (see _context_of()), made here from what is known already.
        sub.points = xyz
        cx.sides['return2'] = sub
        return {'mask': mask, 'xyz': xyz}

    @staticmethod
    def _first(mask: np.ndarray, cx: Context) -> tuple:
        """ The range, the direction, the laser and the firing of the first returns with a second return. """
        firing = cx.firing if cx.firing is not None else np.zeros(len(mask), dtype=np.int64)
        return _first_returns(cx.points, mask, cx.laser, firing)

    def error(self, a: dict, b: dict) -> float:
        if not np.array_equal(np.asarray(a['mask'], bool), np.asarray(b['mask'], bool)):
            return float('inf')
        if not len(a['xyz']):
            return 0.0
        return float(np.linalg.norm(np.asarray(a['xyz'], np.float64) - np.asarray(b['xyz'], np.float64), axis=1).max())


def _unique_rows(v: np.ndarray) -> tuple:
    """
    np.unique(v, axis=0, return_inverse=True), but faster for many rows with few distinct values (the poses of
    Waymo). The rows are grouped by a hash of their bytes, every row is checked against the first row of its group,
    and only these first rows are sorted with np.unique. Without -0.0 and NaN two rows have the same bytes exactly when
    they have the same values, so the table and the indices are those of np.unique. With -0.0 or NaN, or if two
    different rows share a hash, np.unique is used.
    :param v: <np.float64: N, C>. The rows, N > 0.
    :return: (<np.float64: U, C> the distinct rows, sorted as np.unique sorts them, <np.int64: N> the index of every
              row in the table).
    """
    if np.isnan(v).any() or ((v == 0) & np.signbit(v)).any():
        table, index = np.unique(v, axis=0, return_inverse=True)
        return table, index.ravel()
    bits = np.ascontiguousarray(v).view(np.uint64).reshape(len(v), -1)
    key = np.zeros(len(v), dtype=np.uint64)
    for c in range(bits.shape[1]):
        key = (key * np.uint64(0x9E3779B97F4A7C15)) ^ bits[:, c]     # Wraps around: a hash, not a sum.
    _, first, group = np.unique(key, return_index=True, return_inverse=True)
    group = group.ravel()
    if not np.array_equal(bits, bits[first][group]):
        table, index = np.unique(v, axis=0, return_inverse=True)
        return table, index.ravel()
    table, index = np.unique(v[first], axis=0, return_inverse=True)
    return table, index.ravel()[group]


class PoseCoder:
    """
    The pose of the car at the firing of every point (Waymo's range_image_top_pose: roll, pitch, yaw in radians, x, y, z
    in meters, per pixel, for the motion compensation of the devkit). The poses of a sweep lie on one smooth trajectory:
    about one distinct pose per column, and within a column the lasers fire at slightly different times. Coded as:
    - the index of every point into the table of the distinct poses, in time order (the rank), predicted like a time
      from the latest point of the same laser and the firings between them (see TimeCoder).
    - the table: the first pose (6 float64), then every component quantized with the step 2 bound ('bound' in meters
      for x, y, z, 'bound_angle' in radians for the angles), coded as the residual of a smooth trajectory. One byte
      says which: the second difference along the table, or a cubic polynomial of the table index plus the first
      difference of the residual.
    Every component of every point is then within its bound. error() gives the largest error in meters, with an angle
    error scaled so that bound_angle counts as bound.
    """

    def __init__(self, spec: dict):
        self.bound = float(spec['bound'])
        self.bound_angle = float(spec['bound_angle'])
        # The steps, a little below twice the bound so that the rounding of float64 never crosses it.
        self.steps = 2 * (1 - 1e-6) * np.array([self.bound_angle] * 3 + [self.bound] * 3)

    def encode(self, values: np.ndarray, cx: Context) -> bytes:
        v = np.asarray(values, dtype=np.float64)
        table, index = _unique_rows(v)
        # The time order of the table: by the mean firing of its points (on the circle of the turn), cut where the
        # trajectory jumps (the start of the turn).
        firing = cx.firing if cx.firing is not None else np.arange(len(v))
        turn = 2 * np.pi * firing / (firing.max() + 1)
        shift = np.zeros(int(cx.laser.max()) + 1)       # The time offset of every laser, as an angle of the turn.
        for _ in range(choices.setting('pose_iterations', 3)):
            # The time of a pose is the mean of the firings of its points, each moved by the offset of its laser. The
            # offset of a laser is the mean difference between the times of its poses and its firings.
            z = np.exp(1j * (turn + shift[cx.laser]))
            mean = np.angle(np.bincount(index, z.real, len(table)) + 1j * np.bincount(index, z.imag, len(table)))
            d = np.exp(1j * (mean[index] - turn))
            shift = np.angle(np.bincount(cx.laser, d.real, len(shift)) + 1j * np.bincount(cx.laser, d.imag, len(shift)))
        order = np.argsort(mean, kind='stable')
        if len(order) > 2:
            jump = np.linalg.norm(np.diff(table[order][:, 3:], axis=0), axis=1)
            start = int(np.argmax(np.r_[jump, np.linalg.norm(table[order[0], 3:] - table[order[-1], 3:])])) + 1
            order = np.roll(order, -start)
        rank = np.empty(len(table), dtype=np.int64)
        rank[order] = np.arange(len(table))
        blobs = [encode_q(rank[index], cx, (ORDER, LASER, FIRING, SAME), firing_step(rank[index], cx), site='index')]
        blobs.append(self._encode_table(table[order]))
        return pack(blobs)

    def _encode_table(self, table: np.ndarray) -> bytes:
        """ The table in time order (see the class docstring). """
        first = table[0]
        q = np.round((table - first) / self.steps).astype(np.int64)
        k = np.arange(len(q), dtype=np.float64)
        zeros = np.zeros(len(q) * 6, dtype=np.int64)
        # Fixed per lidar (choices.py): the cubic or not, where the table is long enough for one.
        fix = choices.fixed('fit', 'off') if len(q) > 4 else None
        best = None
        if fix != 'on':
            second = np.diff(np.vstack([np.zeros((2, 6), np.int64), q]), n=2, axis=0)
            best = b'\x00' + encode_big(second.T.ravel(), zeros, 1)
        if len(q) > 4 and fix != 'off':
            coef = np.array([np.polyfit(k, q[:, c], 3) for c in range(6)])
            fit = np.round(np.array([np.polyval(coef[c], k) for c in range(6)]).T).astype(np.int64)
            first_diff = np.diff(np.vstack([np.zeros((1, 6), np.int64), q - fit]), axis=0)
            blob = b'\x01' + coef.astype(np.float64).tobytes() + encode_big(first_diff.T.ravel(), zeros, 1)
            sizes = None if best is None else {'off': len(best), 'on': len(blob)}
            if best is None or len(blob) < len(best):
                best = blob
            choices.record('fit', 'on' if best[0] == 1 else 'off', sizes if fix is None else None)
        return struct.pack('<I', len(q)) + first.tobytes() + best

    def decode(self, blob: bytes, cx: Context) -> np.ndarray:
        _, (b_rank, b_table) = unpack(blob)
        rank = decode_q(b_rank, cx)
        (count,) = struct.unpack('<I', b_table[:4])
        first = np.frombuffer(b_table[4:52], dtype=np.float64)
        mode, body = b_table[52], b_table[53:]
        zeros = np.zeros(count * 6, dtype=np.int64)
        if mode == 0:
            second = decode_big(body, zeros, 1).reshape(6, count).T
            q = np.cumsum(np.cumsum(second, axis=0), axis=0)
        else:
            coef = np.frombuffer(body[:192], dtype=np.float64).reshape(6, 4)
            k = np.arange(count, dtype=np.float64)
            fit = np.round(np.array([np.polyval(coef[c], k) for c in range(6)]).T).astype(np.int64)
            q = np.cumsum(decode_big(body[192:], zeros, 1).reshape(6, count).T, axis=0) + fit
        # The poses of the table, then of every point (np.take is faster than indexing here).
        return np.take(first + q * self.steps, rank, axis=0)

    def error(self, a: np.ndarray, b: np.ndarray) -> float:
        if not len(a):
            return 0.0
        d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
        return float(max(d[:, 3:].max(), d[:, :3].max() * self.bound / self.bound_angle))


CODERS = {'int': IntCoder, 'float': FloatCoder, 'time': TimeCoder, 'return2': Return2Coder, 'pose': PoseCoder}


def make_coder(spec: dict):
    """ The coder of a channel from its entry in the section 'extra' of the configuration. """
    if spec.get('coder') not in CODERS:
        raise ValueError('Unknown channel coder {}'.format(spec.get('coder')))
    return CODERS[spec['coder']](spec)


def bound_of(spec: dict, tol: float) -> float:
    """ The stated bound of a channel, in its unit: seconds for a time, meters for a second return. """
    if spec['coder'] == 'return2':
        return tol
    return float(spec.get('bound', 0))


# ---------------------------------------------------------------------------------------------------------------------
# All extra channels of a sweep.
# ---------------------------------------------------------------------------------------------------------------------

def _context_of(name: str, spec: dict, cx: Context, decoded: Dict[str, object]) -> Context:
    """ The context of a channel: that of the sweep, or of the second returns for 'return2_<field>'. """
    if name.startswith('return2_'):
        if 'return2' not in cx.sides:            # One context for all fields of the second return.
            r2 = decoded['return2']
            cx.sides['return2'] = cx.subset(r2['mask'], r2['xyz'])
        return cx.sides['return2']
    return cx


def encode_extra(names: List[str], specs: dict, extra: Dict[str, object], cx: Context) -> tuple:
    """
    Code the extra channels of a sweep, in the order of the configuration.
    :param names: The extra channels (config.extra_channels).
    :param specs: The section 'extra' of the configuration.
    :param extra: The value of every channel, in the decoded order of the points.
    :param cx: The context of the sweep (from the decoded core).
    :return: (the stream of every channel, the decoded value of every channel).
    """
    blobs, decoded = [], {}
    for name in names:
        if name not in extra:
            raise ValueError('The sweep has no channel {}'.format(name))
        coder = make_coder(specs[name])
        c = _context_of(name, specs[name], cx, decoded)
        with choices.scope(name):
            blob = coder.encode(extra[name], c)
        blobs.append(blob)
        decoded[name] = coder.decode(blob, c)     # The later channels see what the decoder sees.
    return blobs, decoded


def decode_extra(names: List[str], specs: dict, blobs: List[bytes], cx: Context) -> Dict[str, object]:
    """ The inverse of encode_extra(): the decoded value of every channel. """
    decoded = {}
    for name, blob in zip(names, blobs):
        coder = make_coder(specs[name])
        decoded[name] = coder.decode(blob, _context_of(name, specs[name], cx, decoded))
    return decoded


def check_extra(names: List[str], specs: dict, extra: Dict[str, object], decoded: Dict[str, object],
                tol: float) -> dict:
    """
    Compare every extra channel with the original.
    :return: {name: {'max_err', 'bound', 'ok'}}.
    """
    out = {}
    for name in names:
        spec = specs[name]
        err = make_coder(spec).error(extra[name], decoded[name])
        bound = bound_of(spec, tol)
        out[name] = {'max_err': err, 'bound': bound, 'ok': bool(err <= bound * (1 + 1e-9))}
    return out
