# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The intensity RDO of Spindle: a choice of the encoder alone. The decoder and the payload format do not depend on it.

The intensity of a sweep must keep a rank correlation with the original of at least a target (codec.RDO_DEFAULT). The
quantizer of Spindle keeps more than that (8 levels of equal count give about 0.988), so some of the rank budget is
unused. The encoder spends it: for every cell, in the order of the intensity coder, it may code the level next to the
quantized one if that is cheaper. A move is priced with the coder's own probabilities (the adaptive contexts of the
fast streams, one_pass.encode_intensity_fast(), whose state the encoder follows along) plus a penalty on the error of
the rank. A search per sweep finds a penalty that keeps the rank correlation of the sweep at the target, a little
above it at most. Cells without a point are not coded. The level of a bright point (its intensity is exact,
bright_intensity.py) never moves.

The search is cheap: it starts at a penalty that suits most lidars, and takes secant steps on the logarithm of the
penalty. It stops as soon as the rank correlation is between the target and the target plus RHO_SLACK, after
MAX_PASSES at most. A pass also counts the points and sums their ranks per level, so the rank correlation of a pass
comes from a few sums and needs no sort.

Main functions: intensity_rdo() (the search) and rdo_pass_ctx() (one pass).
"""

import math
from typing import Optional

import numpy as np
from numba import njit
from . import choices
from . import kernels_decode as kernels
from .kernels_encode import average_ranks  # noqa: E402  (the ranks of scipy.stats.rankdata(), counted)
from .kernels_decode import LOG16, PROB_ONE
from .one_pass import FAST_RATE, SLOW_RATE

# The search: the penalty in bits per squared error of the rank (a rank between 0 and 1). The final penalty lies
# between about 275 and 503 on nuScenes and ONCE, so the search starts at 400.
PENALTY_START = 400.0
PENALTY_MAX = 1e6
MAX_PASSES = 6          # Passes of the search, more only while no pass meets the target.
RHO_SLACK = 0.0002      # The search stops at a rank correlation between the target and the target plus this.


@njit(cache=True, nogil=True)
def log_tables() -> tuple:
    """
    :return: (<np.float64: PROB_ONE> log2 of the probability of a 1, <np.float64: PROB_ONE> log2 of that of a 0), for
             every probability of the coder, with the same arithmetic as the pass without tables.
    """
    one = np.zeros(PROB_ONE)
    zero = np.zeros(PROB_ONE)
    for pr in range(1, PROB_ONE):
        one[pr] = math.log2(pr / PROB_ONE)
        zero[pr] = math.log2(1.0 - pr / PROB_ONE)
    return one, zero


LOG_ONE, LOG_ZERO = log_tables()


@njit(cache=True, nogil=True)
def rdo_contexts(qr):
    """
    The part of the context of every cell that is the same in every pass of the RDO (computed once per sweep, not once
    per pass): the group of the laser and the bit length of the range, as rdo_pass() combines them.
    :param qr: <np.int64: K, L>. The range cells.
    :return: <np.int64: K, L>. (4 j // L) * 16 + min(bit length of qr, 15) for the cell of laser j.
    """
    num_firings, num_lasers = qr.shape
    ctx = np.empty((num_firings, num_lasers), dtype=np.int64)
    for k in range(num_firings):
        for j in range(num_lasers):
            ctx[k, j] = ((j * 4) // num_lasers) * 16 + min(kernels._bit_length(qr[k, j]), 15)
    return ctx


@njit(cache=True, nogil=True)
def rdo_pass(levels, qr, valid, u, rank, centre, num_levels, lam, num_bits, log_one, log_zero, count, rank_sum, fixed):
    """
    One pass of the RDO, see rdo_pass_ctx(), with the contexts of rdo_contexts().
    :return: The bits of the chosen levels, as the coder would spend them.
    """
    return rdo_pass_ctx(levels, qr, rdo_contexts(qr), valid, u, rank, centre, num_levels, lam, num_bits, log_one,
                        log_zero, count, rank_sum, fixed)


@njit(cache=True, nogil=True)
def rdo_pass_ctx(levels, qr, ctx, valid, u, rank, centre, num_levels, lam, num_bits, log_one, log_zero, count, rank_sum,
                 fixed):
    """
    One pass of the RDO in the order of the intensity coder of the fast streams (one_pass.encode_intensity_fast()),
    with the same contexts and updates: only the cells with a range are coded, every node of the binary tree of a level
    with the mean of a fast and a slow adaptive probability per context. The level of a point moves by one at most.
    :param levels: <np.int64: K, L>. The levels of the quantizer, replaced by the chosen ones.
    :param qr: <np.int64: K, L>. The range cells (known to the decoder before the intensity, 0: no point).
    :param ctx: <np.int64: K, L>. The contexts of rdo_contexts(qr).
    :param valid: <np.int64: K, L>. 1 for a point of the file, 0 for an empty cell.
    :param u: <np.float64: K, L>. The rank of the original intensity in the sweep, between 0 and 1.
    :param rank: <np.float64: K, L>. The average rank of the original intensity (1 to the number of points).
    :param centre: <np.float64: num_levels>. The mean rank of the points of each level.
    :param num_levels: The number of levels.
    :param lam: The penalty on the squared error of the rank, in bits.
    :param num_bits: The bits of a level, as in the coder.
    :param log_one: <np.float64: PROB_ONE>. See log_tables().
    :param log_zero: <np.float64: PROB_ONE>. See log_tables().
    :param count: <np.int64: num_levels>. Filled with the number of points per chosen level.
    :param rank_sum: <np.float64: num_levels>. Filled with the sum of the ranks of the points per chosen level.
    :param fixed: <np.int64: K, L>. 1 for a cell whose level must not move (a bright point, its intensity is exact).
    :return: The bits of the chosen levels, as the coder would spend them.
    """
    num_firings, num_lasers = levels.shape
    slots = 1 << num_bits
    p1 = np.full((1024, slots), 1 << 15, dtype=np.int64)
    p2 = np.full((1024, slots), 1 << 15, dtype=np.int64)
    count[:] = 0
    rank_sum[:] = 0.0
    total = 0.0
    for k in range(num_firings):
        for j in range(num_lasers):
            if qr[k, j] == 0:
                continue
            up = levels[k - 1, j] if k >= 1 and qr[k - 1, j] > 0 else 0
            bucket = up if num_bits <= 4 else LOG16[up]
            c2 = bucket * 64 + ctx[k, j]
            lo = max(levels[k, j] - 1, 0)
            hi = min(levels[k, j] + 1, num_levels - 1)
            if fixed[k, j] == 1:
                lo = hi = levels[k, j]
            best, best_c, best_bits = 1e18, levels[k, j], 0.0
            for c in range(lo, hi + 1):
                bits = 0.0
                node = 1
                for shift in range(num_bits - 1, -1, -1):
                    pr = min(max((p1[c2, node] + p2[c2, node]) >> 5, 1), PROB_ONE - 1)
                    bit = (c >> shift) & 1
                    bits -= log_one[pr] if bit == 1 else log_zero[pr]
                    node = (node << 1) | bit
                cost = bits
                if valid[k, j] == 1:
                    d = u[k, j] - centre[c]
                    cost += lam * d * d
                if cost < best:
                    best, best_c, best_bits = cost, c, bits
            levels[k, j] = best_c
            total += best_bits
            if valid[k, j] == 1:
                count[best_c] += 1
                rank_sum[best_c] += rank[k, j]
            # The updates of the coder for the chosen level.
            node = 1
            for shift in range(num_bits - 1, -1, -1):
                bit = (best_c >> shift) & 1
                p1[c2, node] += ((bit << 16) - p1[c2, node]) >> FAST_RATE
                p2[c2, node] += ((bit << 16) - p2[c2, node]) >> SLOW_RATE
                node = (node << 1) | bit
    return total


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """
    The Spearman rank correlation with average ranks for ties.
    :param a: <N>. The first values.
    :param b: <N>. The second values.
    :return: The rank correlation (1 or 0 if one side is constant).
    """
    ra, rb = average_ranks(a), average_ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 1.0 if np.array_equal(ra, rb) else 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def spearman_of_levels(count: np.ndarray, rank_sum: np.ndarray, rank_sq: float) -> float:
    """
    The Spearman rank correlation between the original intensities and their levels, from sums per level. The points
    of a level share its average rank, so no sort is needed.
    :param count: <np.int64: num_levels>. The number of points per level.
    :param rank_sum: <np.float64: num_levels>. The sum of the ranks of the original intensities per level.
    :param rank_sq: The sum of the squared ranks of the original intensities.
    :return: The rank correlation, nan if one side is constant.
    """
    n = count.sum()
    level_rank = np.cumsum(count) - count + (count + 1) / 2.0      # The average rank of the points of each level.
    mean_sq = n * ((n + 1) / 2.0) ** 2
    cov = float((level_rank * rank_sum).sum()) - mean_sq
    var_b = float((count * level_rank ** 2).sum()) - mean_sq
    var_a = rank_sq - mean_sq
    if var_a <= 0 or var_b <= 0:
        return float('nan')
    return cov / math.sqrt(var_a * var_b)


def next_penalty(tried: list, target: float) -> float:
    """
    The next penalty of the search: a secant step on the logarithm of the penalty towards the middle of the accepted
    band, between the closest penalties below and above the target if there are both, and kept inside that bracket.
    :param tried: [(penalty, rank correlation)] of the passes so far.
    :param target: The rank correlation to keep.
    :return: The penalty of the next pass.
    """
    goal = target + RHO_SLACK / 2
    above = [(lam, r) for lam, r in tried if r >= target]
    below = [(lam, r) for lam, r in tried if r < target]
    if above and below:
        (l1, r1), (l2, r2) = max(below), min(above)
    elif len(tried) >= 2:
        (l1, r1), (l2, r2) = tried[-2], tried[-1]
    else:
        lam, r = tried[-1]
        return lam / 1.3 if r >= target else lam * 1.3
    x1, x2 = math.log(l1), math.log(l2)
    x = x2 + (goal - r2) * (x2 - x1) / (r2 - r1) if r2 != r1 else 0.5 * (x1 + x2)
    if above and below:
        # Stay inside the bracket, away from its ends, so that it shrinks.
        x = min(max(x, x1 + 0.1 * (x2 - x1)), x2 - 0.1 * (x2 - x1))
    else:
        # Out of a bracket: at most a factor 3 per step, in the direction that the target asks for.
        last, r = tried[-1]
        step = x - math.log(last)
        step = min(max(step, 0.05), math.log(3)) if r < target else max(min(step, -0.05), -math.log(3))
        x = math.log(last) + step
    return math.exp(x)


def intensity_rdo(levels: np.ndarray, qr: np.ndarray, intensity: np.ndarray, present: np.ndarray, num_levels: int,
                  num_bits: int, target: float, fixed: Optional[np.ndarray] = None, threads=None) -> tuple:
    """
    The levels to code: a penalty on the error of the rank that keeps the rank correlation of the sweep at the target,
    found by a search that stops at a pass at most RHO_SLACK above the target or after MAX_PASSES passes. Of the passes
    that meet the target, the one with the fewest bits.
    :param levels: <np.int64: K, L>. The levels of the quantizer.
    :param qr: <np.int64: K, L>. The range cells.
    :param intensity: <np.float64: K, L>. The original intensity of every cell (any value in an empty cell).
    :param present: <np.bool: K, L>. The cells with a point of the file.
    :param num_levels: The number of levels of the quantizer.
    :param num_bits: The bits of a level in the coder.
    :param target: The rank correlation to keep.
    :param fixed: <np.bool: K, L>. The cells whose level must not move: the bright points, whose intensity is coded
                  exactly (bright_intensity.py). None: none. The rank correlation of the search is that of the levels
                  alone. The exact values only split ties of the top levels in the order of the original, which in
                  practice does not lower it.
    :param threads: The threads of the encoder (laser_blocks.Threads), or None. With more than one thread, the first
                    pass and both passes that can follow it run side by side. The search and its result are the same.
    :return: (<np.int64: K, L> the levels to code, the rank correlation of their points). The levels of the quantizer
             if even they miss the target.
    """
    orig = intensity[present]
    if len(orig) < 2:
        return levels, spearman(orig, levels[present])
    ranks = average_ranks(orig)
    rank_sq = float((ranks ** 2).sum())
    quantized = levels[present]
    rho0 = spearman_of_levels(np.bincount(quantized, minlength=num_levels),
                              np.bincount(quantized, weights=ranks, minlength=num_levels), rank_sq)
    if math.isnan(rho0):
        return levels, spearman(orig, quantized)
    if rho0 < target:
        return levels, rho0
    u = np.zeros(levels.shape)
    u[present] = (ranks - 0.5) / len(orig)
    rank = np.zeros(levels.shape)
    rank[present] = ranks
    count0 = np.bincount(quantized, minlength=num_levels)
    centre = np.where(count0 > 0, np.bincount(quantized, weights=u[present], minlength=num_levels) / np.maximum(count0, 1),
                      (np.arange(num_levels) + 0.5) / num_levels)
    valid = present.astype(np.int64)
    qr = np.ascontiguousarray(qr, dtype=np.int64)
    fixed = np.zeros(levels.shape, dtype=np.int64) if fixed is None else np.ascontiguousarray(fixed, dtype=np.int64)
    ctx = rdo_contexts(qr)

    def run(lam: float) -> tuple:
        out = np.ascontiguousarray(levels, dtype=np.int64).copy()
        count = np.zeros(num_levels, dtype=np.int64)
        rank_sum = np.zeros(num_levels)
        bits = rdo_pass_ctx(out, qr, ctx, valid, u, rank, centre, num_levels, lam, num_bits, LOG_ONE, LOG_ZERO, count,
                            rank_sum, fixed)
        return out, spearman_of_levels(count, rank_sum, rank_sq), bits

    # The passes done so far, by penalty. The second penalty of the search is always the first divided or multiplied
    # by 1.3 (next_penalty() after one pass), so with threads all three passes run at once.
    done = {}
    if threads is not None and threads.count > 1:
        first = [PENALTY_START, PENALTY_START / 1.3, PENALTY_START * 1.3]
        done.update(zip(first, threads.map(run, first)))

    # The rank correlation is not quite monotonic in the penalty, so of the passes that meet the target the one with
    # the fewest bits is kept.
    tried, best = [], None
    lam = PENALTY_START
    while True:
        out, r, bits = done.pop(lam) if lam in done else run(lam)
        tried.append((lam, r))
        if r >= target and (best is None or bits < best[0]):
            best = (bits, out, r)
        passes = choices.setting('rdo_passes', MAX_PASSES)     # Fewer with spindle-fast.
        if best is not None and (target <= r <= target + RHO_SLACK or len(tried) >= passes):
            return best[1], best[2]
        if best is None and lam >= PENALTY_MAX:
            return levels, rho0
        lam = min(next_penalty(tried, target), PENALTY_MAX)
