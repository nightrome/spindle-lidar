# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Context mixing for the binary arithmetic coder, in integer arithmetic.

Two or more models (each with its own context) predict the probability of every binary decision. The predictions are
turned into log-odds (the "stretch"), added with weights, and turned back into a probability (the "squash"). After the
decision the weights move towards the models that were right. This is the mixer of PAQ and lpaq. All arithmetic is
integer, so the encoder and the decoder compute exactly the same probabilities on every machine.

The tables follow lpaq: probabilities have 12 bits, log-odds are scaled by 256 and limited to +-2047, weights have 16
bits after the point. new_models() creates the models and the weights, mix_and_code() codes one decision.
"""

import numpy as np
from numba import njit

from .entropy import TOP, _next_byte, _shift_low

PROB_BITS = 12
PROB_ONE = 1 << PROB_BITS

# Squash: log-odds (times 256) to probability (12 bits), by linear interpolation between 33 points as in lpaq.
_SQUASH_POINTS = [1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348, 3607,
                  3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094]


def _make_tables():
    squash = np.zeros(4096, dtype=np.int64)
    for d in range(-2048, 2048):
        if d > 2047:
            value = 4095
        else:
            w = d & 127
            i = (d >> 7) + 16
            value = (_SQUASH_POINTS[i] * (128 - w) + _SQUASH_POINTS[min(i + 1, 32)] * w + 64) >> 7
        squash[d + 2048] = value
    # Stretch is the inverse of squash.
    stretch = np.zeros(4096, dtype=np.int64)
    pi = 0
    for x in range(-2047, 2048):
        v = int(squash[x + 2048])
        for i in range(pi, v + 1):
            stretch[i] = x
        pi = v + 1
    for i in range(pi, 4096):
        stretch[i] = 2047
    return squash, stretch


SQUASH, STRETCH = _make_tables()

# The bucket of a value between 0 and 255 on a log scale with 16 steps.
LOG16 = np.minimum(np.floor(np.log2(np.arange(256) + 1.0) * 2.0), 15).astype(np.int64)

INIT_P16 = 1 << 15
RATE_SHIFT = 4


@njit(cache=True, nogil=True)
def encode_with(state, out, p1, bit):
    """ Encode a bit with the probability p1 (12 bits) that it is 1. """
    bound = (state[1] >> np.uint64(PROB_BITS)) * np.uint64(PROB_ONE - p1)
    if bit == 0:
        state[1] = bound
    else:
        state[0] += bound
        state[1] -= bound
    while state[1] < np.uint64(TOP):
        state[1] = (state[1] << np.uint64(8)) & np.uint64(0xFFFFFFFF)
        _shift_low(state, out)


@njit(cache=True, nogil=True)
def decode_with(state, data, p1):
    """ Decode a bit with the probability p1 (12 bits) that it is 1. """
    bound = (state[1] >> np.uint64(PROB_BITS)) * np.uint64(PROB_ONE - p1)
    if state[0] < bound:
        state[1] = bound
        bit = 0
    else:
        state[0] -= bound
        state[1] -= bound
        bit = 1
    while state[1] < np.uint64(TOP):
        state[1] = (state[1] << np.uint64(8)) & np.uint64(0xFFFFFFFF)
        state[0] = ((state[0] << np.uint64(8)) | _next_byte(state, data)) & np.uint64(0xFFFFFFFF)
    return bit


@njit(cache=True, nogil=True)
def mix_and_code(state, buf, decode, p16, w, st, ctx, slot, bit, learning_shift):
    """
    Code one binary decision with the mix of several models, and update the models.
    :param state: The state of the range coder.
    :param buf: The output buffer (encoding) or the input bytes (decoding).
    :param decode: Whether we decode.
    :param p16: <np.uint16: models, contexts, slots>. The probability of a 1 of every model, 16 bits.
    :param w: <np.int64: slots, models>. The weights of the mixer, 16 bits after the point.
    :param st: <np.int64: models>. Scratch memory for the log-odds of the models.
    :param ctx: <np.int64: models>. The context of every model.
    :param slot: Which decision of the symbol this is (the node of the tree).
    :param bit: The decision (ignored when decoding).
    :param learning_shift: The mixer moves its weights by (log-odds * error) >> learning_shift.
    :return: The decision.
    """
    num_models = p16.shape[0]
    dot = 0
    for m in range(num_models):
        p = np.int64(p16[m, ctx[m], slot]) >> 4
        p = min(max(p, 1), PROB_ONE - 1)
        st[m] = STRETCH[p]
        dot += w[slot, m] * st[m]
    dot = min(max(dot >> 16, -2047), 2047)
    pr = min(max(SQUASH[dot + 2048], 1), PROB_ONE - 1)
    if decode:
        bit = decode_with(state, buf, pr)
    else:
        encode_with(state, buf, pr, bit)
    err = (bit << PROB_BITS) - pr
    for m in range(num_models):
        w[slot, m] += (st[m] * err) >> learning_shift
        p = np.int64(p16[m, ctx[m], slot])
        p += (((bit << 16) - p) >> RATE_SHIFT)
        p16[m, ctx[m], slot] = np.uint16(min(max(p, 0), 65535))
    return bit


@njit(cache=True, nogil=True)
def new_models(num_models, num_contexts, num_slots):
    """ The probabilities and the weights of a mixer, all at their start values. """
    p16 = np.full((num_models, num_contexts, num_slots), INIT_P16, dtype=np.uint16)
    w = np.full((num_slots, num_models), (1 << 16) // num_models, dtype=np.int64)
    return p16, w
