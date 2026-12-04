# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The exact intensity of the bright returns.

The intensity of Spindle is coded as levels of equal count (8, or more where a sweep needs them). The top level is
wide: on nuScenes it covers the intensities 42 to 255 and always decodes to 63. The bright returns (signs, number
plates, road markings, on nuScenes the 0.7% of the points from 100 up) would lose most of their value. So the
intensity of every point at or above a threshold T is kept exact.

The threshold is a value of the configuration (intensity.exact_from): the smallest intensity with at most EXACT_SHARE of
the histogram at or above it (exact_threshold(), 100 on nuScenes). The levels are coded as usual. Only the points whose
level can hold a bright value (the decoded value is at least that of the level of T, the candidates) get one more
symbol in an extra stream: a flag (bright or not) and, for a bright point, its value minus T. The flag has a context of
the level (the level of T or one above), the flag of the last candidate of the same laser and the flag of the last
candidate. The value has a context of the last bright value of the same laser. The candidates are taken in the order of
the cells (firing by firing, laser by laser), so the stream follows the grid of the core, and it is coded per chunk
(laser_blocks.py) so that the threads decode it with their chunk.

The decoder writes T + the value for a bright point, and at most T - 1 for a candidate that is not bright (its level may
decode to a value of T or more where T lies inside a level). So every bright point stays above every other point, as in
the original. The intensity RDO never moves the level of a bright point (intensity_rdo.py).

The stream of a sweep: 1 byte T, then per chunk a varint with the length of its stream, then the streams. A stream
without candidates is empty.
"""

import numpy as np
from numba import njit

from .entropy import INT_SIZE, PROB_INIT, dec_bit, dec_init, dec_int, enc_bit, enc_finish, \
    enc_init, enc_int

EXACT_SHARE = 0.0085      # The share of the histogram at or above the threshold (nuScenes: 0.83% from 100 up).
FLAG_CONTEXTS = 8         # The contexts of the flag: the level, the last flag of the laser, the last flag.
VALUE_CONTEXTS = 9        # The contexts of the value: no bright value in the laser yet, or the bits of the last.
PAD = 8                   # Zero bytes after a stream for the decoder.


def exact_threshold(histogram: np.ndarray, share: float = EXACT_SHARE) -> int:
    """
    The threshold of the exact intensity of a lidar: the smallest intensity (1 to 255) with at most `share` of the
    histogram at or above it, or 255 if even the value 255 holds more.
    :param histogram: <np.float64: 256>. The histogram of the intensity (the configuration).
    :param share: The share of the points that may be exact.
    :return: The threshold T.
    """
    h = np.asarray(histogram, dtype=np.float64)
    tail = np.cumsum(h[::-1])[::-1] / h.sum()
    ok = np.flatnonzero(tail[1:] <= share)
    return int(ok[0] + 1) if len(ok) else 255


def candidate_value(quantizer, threshold: int) -> float:
    """
    The decoded value of the level of T.
    :param quantizer: The quantizer of the sweep (scan.HistogramQuantizer).
    :param threshold: The threshold T.
    :return: The decoded value of the level of T: a point whose decoded level value is at least this is a candidate.
    """
    return float(quantizer.value_of_index[quantizer.index_of_value[int(threshold)]])


@njit(cache=True, nogil=True)
def _bit_length(x):
    """ The number of bits of x >= 0. """
    n = 0
    while x > 0:
        n += 1
        x >>= 1
    return n


@njit(cache=True, nogil=True)
def _encode(value, qr, orig, threshold, v_t):
    """
    The stream of one chunk.
    :param value: <np.float64: K, L>. The decoded value of the level of every cell.
    :param qr: <np.int64: K, L>. The range cells (0: no point).
    :param orig: <np.int64: K, L>. The original intensity of every cell, rounded (0 to 255).
    :param threshold: T.
    :param v_t: See candidate_value().
    :return: (<np.uint8> the stream, the number of candidates).
    """
    num_firings, num_lasers = value.shape
    state, out = enc_init(64 + 4 * num_firings * num_lasers)
    probs_flag = np.full((FLAG_CONTEXTS, 1), PROB_INIT, dtype=np.uint16)
    probs_value = np.full((VALUE_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    row_flag = np.zeros(num_lasers, dtype=np.int64)
    row_value = np.full(num_lasers, -1, dtype=np.int64)
    last = 0
    count = 0
    for k in range(num_firings):
        for j in range(num_lasers):
            if qr[k, j] == 0 or value[k, j] < v_t:
                continue
            count += 1
            top = 1 if value[k, j] > v_t else 0
            bright = 1 if orig[k, j] >= threshold else 0
            enc_bit(state, out, probs_flag, top * 4 + row_flag[j] * 2 + last, 0, bright)
            if bright == 1:
                d = orig[k, j] - threshold
                ctx = 0 if row_value[j] < 0 else 1 + min(_bit_length(row_value[j]), 7)
                enc_int(state, out, probs_value, ctx, d, False)
                row_value[j] = d
            row_flag[j] = bright
            last = bright
    return enc_finish(state, out), count


@njit(cache=True, nogil=True)
def _decode(pts, cells, num_lasers, data, threshold, v_t):
    """
    Write the exact intensity of the bright points of one chunk (the inverse of _encode()).
    :param pts: <np.float32: M, 5>. The decoded points of the chunk, whose intensity is replaced in place.
    :param cells: <np.int64: M>. The cell of every point in the chunk (firing x L + row).
    :param num_lasers: The rows L of the chunk.
    :param data: <np.uint8>. The stream, padded.
    :param threshold: T.
    :param v_t: See candidate_value().
    """
    n = len(cells)
    idx = np.empty(n, dtype=np.int64)
    m = 0
    ordered = True
    for i in range(n):
        if pts[i, 3] >= v_t:
            if m > 0 and cells[i] < cells[idx[m - 1]]:
                ordered = False
            idx[m] = i
            m += 1
    if m == 0:
        return
    idx = idx[:m]
    if not ordered:
        # The pass wrote another order (one chunk, the order of the lidar): the candidates by their cells.
        key = np.empty(m, dtype=np.int64)
        for t in range(m):
            key[t] = cells[idx[t]]
        idx = idx[np.argsort(key)]
    state = dec_init(data)
    probs_flag = np.full((FLAG_CONTEXTS, 1), PROB_INIT, dtype=np.uint16)
    probs_value = np.full((VALUE_CONTEXTS, INT_SIZE), PROB_INIT, dtype=np.uint16)
    row_flag = np.zeros(num_lasers, dtype=np.int64)
    row_value = np.full(num_lasers, -1, dtype=np.int64)
    last = 0
    below = np.float32(threshold - 1)
    for t in range(m):
        i = idx[t]
        j = cells[i] % num_lasers
        top = 1 if pts[i, 3] > v_t else 0
        bright = dec_bit(state, data, probs_flag, top * 4 + row_flag[j] * 2 + last, 0)
        if bright == 1:
            ctx = 0 if row_value[j] < 0 else 1 + min(_bit_length(row_value[j]), 7)
            d = dec_int(state, data, probs_value, ctx, False)
            pts[i, 3] = np.float32(threshold + d)
            row_value[j] = d
        elif pts[i, 3] > below:
            pts[i, 3] = below
        row_flag[j] = bright
        last = bright


def encode_chunk(value: np.ndarray, qr: np.ndarray, orig: np.ndarray, threshold: int, v_t: float) -> bytes:
    """
    The stream of one chunk (see the module docstring).
    :param value: <np.float64: K, L>. The decoded value of the level of every cell of the chunk.
    :param qr: <np.int64: K, L>. The range cells of the chunk (0: no point).
    :param orig: <np.int64: K, L>. The original intensity of every cell, rounded (0 to 255).
    :param threshold: T.
    :param v_t: See candidate_value().
    :return: The stream, empty without candidates. Its trailing zero bytes are left out (the decoder reads zeros).
    """
    data, count = _encode(np.ascontiguousarray(value, dtype=np.float64), np.ascontiguousarray(qr, dtype=np.int64),
                          np.ascontiguousarray(orig, dtype=np.int64), int(threshold), float(v_t))
    if count == 0:
        return b''
    return data.tobytes().rstrip(b'\x00')


def decode_chunk(pts: np.ndarray, cells: np.ndarray, num_lasers: int, stream: bytes, threshold: int,
                 v_t: float) -> None:
    """
    Write the exact intensity of the bright points of one decoded chunk, in place.
    :param pts: <np.float32: M, 5>. The points of the chunk (one_pass.decode_pass()).
    :param cells: <np.int64: M>. Their cells in the chunk.
    :param num_lasers: The rows of the chunk.
    :param stream: The stream of the chunk.
    :param threshold: T.
    :param v_t: See candidate_value().
    """
    data = np.frombuffer(stream + bytes(PAD), dtype=np.uint8)
    _decode(pts, np.asarray(cells, dtype=np.int64), int(num_lasers), data, int(threshold), float(v_t))


def write_streams(threshold: int, streams: list) -> bytes:
    """
    The blob of a sweep: T, the length of every stream (varints), the streams.
    :param threshold: T.
    :param streams: The stream of every chunk.
    :return: The blob.
    """
    from .laser_blocks import put_varint
    out = bytearray([int(threshold)])
    for s in streams:
        put_varint(out, len(s))
    return bytes(out) + b''.join(streams)


def read_streams(blob: bytes, count: int) -> tuple:
    """
    The inverse of write_streams().
    :param blob: The blob.
    :param count: The number of chunks.
    :return: (T, the stream of every chunk).
    """
    from .laser_blocks import get_varint
    pos, lengths = 1, []
    for _ in range(count):
        size, pos = get_varint(blob, pos)
        lengths.append(size)
    streams = []
    for size in lengths:
        streams.append(blob[pos:pos + size])
        pos += size
    return blob[0], streams
