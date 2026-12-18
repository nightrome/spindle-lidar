# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
An adaptive binary arithmetic coder (a range coder as in LZMA) with context modeling, compiled with numba.

General-purpose compressors like Zstandard are not good at coding small integers with a skewed distribution.
Instead we binarize each integer (as in CABAC of H.264) and code every binary decision with an adaptive probability.
The probability of each decision is selected by a *context*, e.g. the magnitude of neighboring values, such that
similar situations share statistics.

Integers are binarized as follows:
- A zero flag.
- A sign bit (for signed integers).
- The magnitude m >= 1 as an Exp-Golomb code: the number of bits e of m in unary, then the e - 1 lower bits of m.
Each of these binary decisions has its own adaptive probability per context. enc_int() and dec_int() code one integer,
encode_ints_ctx() and decode_ints_ctx() a stream of integers whose contexts the decoder knows in advance.
"""

import numpy as np
from numba import njit

# Probabilities have 11 bits of precision and adapt with a shift of 4.
PROB_BITS = 11
PROB_INIT = 1 << (PROB_BITS - 1)
MOVE_BITS = 4
TOP = 1 << 24

# Layout of the probabilities of one context of an integer: zero flag, sign, 24 unary prefix bits, 24 x 24 suffix bits.
MAX_EXP = 24
INT_ZERO = 0
INT_SIGN = 1
INT_PREFIX = 2
INT_SUFFIX = INT_PREFIX + MAX_EXP
INT_SIZE = INT_SUFFIX + MAX_EXP * MAX_EXP



# Encoder state: [low, range, cache, cache_size, pos]. The output buffer is a separate uint8 array.
@njit(cache=True, nogil=True)
def enc_init(capacity):
    state = np.zeros(5, dtype=np.uint64)
    state[1] = 0xFFFFFFFF
    state[3] = 1
    return state, np.zeros(capacity, dtype=np.uint8)


@njit(cache=True, nogil=True)
def _shift_low(state, out):
    low = state[0]
    if low < np.uint64(0xFF000000) or low >= np.uint64(0x100000000):
        carry = np.uint8(low >> np.uint64(32))
        temp = np.uint8(state[2])
        while True:
            pos = state[4]
            out[pos] = np.uint8(temp + carry)
            state[4] = pos + np.uint64(1)
            temp = np.uint8(0xFF)
            state[3] -= np.uint64(1)
            if state[3] == 0:
                break
        state[2] = (low >> np.uint64(24)) & np.uint64(0xFF)
    state[3] += np.uint64(1)
    state[0] = (low & np.uint64(0x00FFFFFF)) << np.uint64(8)


@njit(cache=True, nogil=True)
def enc_bit(state, out, probs, ctx, idx, bit):
    p = np.uint64(probs[ctx, idx])
    bound = (state[1] >> np.uint64(PROB_BITS)) * p
    if bit == 0:
        state[1] = bound
        probs[ctx, idx] = np.uint16(p + ((np.uint64(1 << PROB_BITS) - p) >> np.uint64(MOVE_BITS)))
    else:
        state[0] += bound
        state[1] -= bound
        probs[ctx, idx] = np.uint16(p - (p >> np.uint64(MOVE_BITS)))
    while state[1] < np.uint64(TOP):
        state[1] = (state[1] << np.uint64(8)) & np.uint64(0xFFFFFFFF)
        _shift_low(state, out)



@njit(cache=True, nogil=True)
def enc_finish(state, out):
    for _ in range(5):
        _shift_low(state, out)
    return out[:state[4]]


# Decoder state: [code, range, pos].
@njit(cache=True, nogil=True)
def dec_init(data):
    state = np.zeros(3, dtype=np.uint64)
    state[1] = 0xFFFFFFFF
    code = np.uint64(0)
    for i in range(5):
        code = ((code << np.uint64(8)) | np.uint64(data[i])) & np.uint64(0xFFFFFFFF)
    state[0] = code
    state[2] = 5
    return state


@njit(cache=True, nogil=True)
def _next_byte(state, data):
    pos = state[2]
    state[2] = pos + np.uint64(1)
    if pos < len(data):
        return np.uint64(data[pos])
    return np.uint64(0)


@njit(cache=True, nogil=True)
def dec_bit(state, data, probs, ctx, idx):
    p = np.uint64(probs[ctx, idx])
    bound = (state[1] >> np.uint64(PROB_BITS)) * p
    if state[0] < bound:
        state[1] = bound
        probs[ctx, idx] = np.uint16(p + ((np.uint64(1 << PROB_BITS) - p) >> np.uint64(MOVE_BITS)))
        bit = 0
    else:
        state[0] -= bound
        state[1] -= bound
        probs[ctx, idx] = np.uint16(p - (p >> np.uint64(MOVE_BITS)))
        bit = 1
    while state[1] < np.uint64(TOP):
        state[1] = (state[1] << np.uint64(8)) & np.uint64(0xFFFFFFFF)
        state[0] = ((state[0] << np.uint64(8)) | _next_byte(state, data)) & np.uint64(0xFFFFFFFF)
    return bit



@njit(cache=True, nogil=True)
def enc_int(state, out, probs, ctx, value, signed):
    """ Encode an integer with the binarization described above. """
    if value == 0:
        enc_bit(state, out, probs, ctx, INT_ZERO, 0)
        return
    enc_bit(state, out, probs, ctx, INT_ZERO, 1)
    m = value
    if signed:
        enc_bit(state, out, probs, ctx, INT_SIGN, 1 if value < 0 else 0)
        if value < 0:
            m = -value
    # Number of bits of m, in unary.
    e = 0
    t = m
    while t > 0:
        e += 1
        t >>= 1
    if e > MAX_EXP:
        # The decoder reads at most MAX_EXP bits (and the suffix probabilities end there): such an integer cannot be
        # coded, the codec stores the sweep as it is.
        raise ValueError('an integer of more than MAX_EXP bits cannot be coded')
    for i in range(1, e):
        enc_bit(state, out, probs, ctx, INT_PREFIX + min(i - 1, MAX_EXP - 1), 1)
    if e < MAX_EXP:
        enc_bit(state, out, probs, ctx, INT_PREFIX + min(e - 1, MAX_EXP - 1), 0)
    # The e - 1 lower bits of m, each with its own probability.
    for i in range(e - 2, -1, -1):
        enc_bit(state, out, probs, ctx, INT_SUFFIX + min(e - 1, MAX_EXP - 1) * MAX_EXP + i, (m >> i) & 1)


@njit(cache=True, nogil=True)
def dec_int(state, data, probs, ctx, signed):
    """ Decode an integer encoded with enc_int(). """
    if dec_bit(state, data, probs, ctx, INT_ZERO) == 0:
        return 0
    negative = False
    if signed:
        negative = dec_bit(state, data, probs, ctx, INT_SIGN) == 1
    e = 1
    while e < MAX_EXP and dec_bit(state, data, probs, ctx, INT_PREFIX + min(e - 1, MAX_EXP - 1)) == 1:
        e += 1
    m = 1
    for i in range(e - 2, -1, -1):
        m = (m << 1) | dec_bit(state, data, probs, ctx, INT_SUFFIX + min(e - 1, MAX_EXP - 1) * MAX_EXP + i)
    return -m if negative else m


@njit(cache=True, nogil=True)
def _encode_ints(values, contexts, num_contexts, signed):
    state, out = enc_init(16 + 8 * len(values))
    probs = np.full((num_contexts, INT_SIZE), PROB_INIT, dtype=np.uint16)
    for i in range(len(values)):
        enc_int(state, out, probs, contexts[i], values[i], signed)
    return enc_finish(state, out)


@njit(cache=True, nogil=True)
def _decode_ints(data, contexts, num_contexts, signed):
    state = dec_init(data)
    probs = np.full((num_contexts, INT_SIZE), PROB_INIT, dtype=np.uint16)
    values = np.zeros(len(contexts), dtype=np.int64)
    for i in range(len(contexts)):
        values[i] = dec_int(state, data, probs, contexts[i], signed)
    return values


def encode_ints_ctx(values: np.ndarray, contexts: np.ndarray, num_contexts: int, signed: bool = True) -> bytes:
    """
    Encode integers whose contexts are known to the decoder in advance.
    :param values: <np.int64: N>. The integers.
    :param contexts: <np.int64: N>. The context of each integer, between 0 and num_contexts - 1.
    :param num_contexts: Number of contexts.
    :param signed: Whether values can be negative.
    :return: The encoded bytes.
    """
    return _encode_ints(np.ascontiguousarray(values, dtype=np.int64), np.ascontiguousarray(contexts, dtype=np.int64),
                        num_contexts, signed).tobytes()


def decode_ints_ctx(data: bytes, contexts: np.ndarray, num_contexts: int, signed: bool = True) -> np.ndarray:
    """ Invert encode_ints_ctx(). """
    return _decode_ints(np.frombuffer(data, dtype=np.uint8), np.ascontiguousarray(contexts, dtype=np.int64),
                        num_contexts, signed)



