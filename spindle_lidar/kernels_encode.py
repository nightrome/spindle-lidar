# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Compiled versions of the slowest numpy steps of the encoder. Every function returns exactly the values of the numpy
code it replaces, so the payloads are the same byte for byte:
- average_ranks(): the ranks of scipy.stats.rankdata() (ties get their mean rank) by counting the distinct values
  instead of sorting all values. The intensity has few distinct values, so this takes linear time.
- direction_fit(): the loop of scan.fit_direction_model(): the medians of the angles per laser and per firing, with the
  wrap of direction.py, in one compiled pass instead of masked numpy arrays.
- placeholder_distance(): the distance of every cell of a grid to the sensor position of its firing (codec.from_grid()).
- group_medians(): kernels_decode.group_medians() with a selection instead of a sort in every group.
- find_origins(), fit_origins(): the placeholders of a nuScenes grid and the path of the sensor through them, as
  direction.py finds them, with a small hash table per firing instead of a sort.
- stable_order(): np.argsort(rows, kind='stable') for small integers, by counting.
- unwrap_groups(): np.unwrap() of the azimuths of every laser in one pass.
- polar_parts(): the vectors from the sensor to the points and their lengths, as numpy computes them.
"""
import numpy as np
from numba import njit

MAX_DISTINCT = 4096          # More distinct values than this: average_ranks() sorts like scipy.
TABLE_SIZE = 1 << 14         # The slots of the hash table of the distinct values (a power of two).
MAX_INTEGER = 1 << 16        # Integer values below this are counted directly.


@njit(cache=True, nogil=True)
def _codes_of(x):
    """
    The code of every value: its position among the distinct values in increasing order (codes may skip numbers).
    :param x: <np.float64: N>. The values (no NaN), -0.0 already replaced by 0.0.
    :return: (<np.int64: N> the codes, the number of codes or -1 with too many distinct values or a NaN).
    """
    n = len(x)
    codes = np.empty(n, dtype=np.int64)
    # Integers from 0 to MAX_INTEGER - 1: the value is its code.
    integer = True
    top = 0
    for i in range(n):
        v = x[i]
        if not (v >= 0.0 and v < MAX_INTEGER and v == np.floor(v)):
            integer = False
            break
        c = int(v)
        codes[i] = c
        if c > top:
            top = c
    if integer:
        return codes, top + 1
    # Any other values: a hash table of the distinct values, then their order.
    bits = x.view(np.uint64)
    keys = np.zeros(TABLE_SIZE, dtype=np.uint64)
    slot_id = np.full(TABLE_SIZE, -1, dtype=np.int64)
    values = np.empty(MAX_DISTINCT)
    count = 0
    mask = np.uint64(TABLE_SIZE - 1)
    for i in range(n):
        v = x[i]
        if v != v:
            return codes, -1
        b = bits[i]
        h = ((b * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(50)) & mask
        while True:
            s = int(h)
            if slot_id[s] < 0:
                if count == MAX_DISTINCT:
                    return codes, -1
                keys[s] = b
                slot_id[s] = count
                values[count] = v
                codes[i] = count
                count += 1
                break
            if keys[s] == b:
                codes[i] = slot_id[s]
                break
            h = (h + np.uint64(1)) & mask
    order = np.argsort(values[:count])
    position = np.empty(count, dtype=np.int64)
    for r in range(count):
        position[order[r]] = r
    for i in range(n):
        codes[i] = position[codes[i]]
    return codes, count


@njit(cache=True, nogil=True)
def _ranks_of_codes(codes, num_codes):
    """ The mean rank of every value from its code: the values below it plus (its count + 1) / 2. """
    count = np.zeros(num_codes, dtype=np.int64)
    for c in codes:
        count[c] += 1
    rank_of = np.empty(num_codes)
    below = 0
    for c in range(num_codes):
        rank_of[c] = 0.5 * (2 * below + count[c] + 1)
        below += count[c]
    out = np.empty(len(codes))
    for i in range(len(codes)):
        out[i] = rank_of[codes[i]]
    return out


def average_ranks(values: np.ndarray) -> np.ndarray:
    """
    scipy.stats.rankdata(values) with the method 'average', with exactly its values.
    :param values: <N>. The values.
    :return: <np.float64: N>. The rank of every value from 1. Tied values share the mean of their ranks.
    """
    x = np.array(values, dtype=np.float64).ravel()
    if len(x) == 0:
        return np.zeros(0)
    x[x == 0.0] = 0.0          # -0.0 and 0.0 are tied, as in scipy.
    codes, num = _codes_of(x)
    if num < 0:
        from scipy.stats import rankdata
        return rankdata(values).astype(np.float64).ravel()
    return _ranks_of_codes(codes, num)


@njit(cache=True, nogil=True)
def _wrap(angle):
    """ direction.wrap() for one angle (Python's float modulo, as numpy's). """
    return (angle + np.pi) % (2 * np.pi) - np.pi


@njit(cache=True, nogil=True)
def _median(buf, n):
    """
    The median of buf[:n] as np.median computes it: the middle value, or the mean of the two middle values. buf is
    reordered. Few values are sorted, many are selected (the values are the same either way).
    """
    if n <= 48:
        for i in range(1, n):
            v = buf[i]
            j = i - 1
            while j >= 0 and buf[j] > v:
                buf[j + 1] = buf[j]
                j -= 1
            buf[j + 1] = v
        if n % 2 == 1:
            return buf[n // 2]
        return (buf[n // 2 - 1] + buf[n // 2]) / 2
    k = n // 2
    lo, hi = 0, n - 1
    while hi > lo:
        mid = (lo + hi) >> 1
        if buf[mid] < buf[lo]:
            buf[mid], buf[lo] = buf[lo], buf[mid]
        if buf[hi] < buf[lo]:
            buf[hi], buf[lo] = buf[lo], buf[hi]
        if buf[hi] < buf[mid]:
            buf[hi], buf[mid] = buf[mid], buf[hi]
        pivot = buf[mid]
        i, j = lo, hi
        while i <= j:
            while buf[i] < pivot:
                i += 1
            while buf[j] > pivot:
                j -= 1
            if i <= j:
                buf[i], buf[j] = buf[j], buf[i]
                i += 1
                j -= 1
        if k <= j:
            hi = j
        elif k >= i:
            lo = i
        else:
            break
    upper = buf[k]
    if n % 2 == 1:
        return upper
    lower = buf[0]
    for i in range(1, k):
        if buf[i] > lower:
            lower = buf[i]
    return (lower + upper) / 2


@njit(cache=True, nogil=True)
def direction_fit(az, el, valid):
    """
    The loop of scan.fit_direction_model() (direction.DirectionModel.fit()): the elevation of every laser (the median
    of its points), then three times the azimuth of every firing (its first point plus the median of the others
    relative to it) and the azimuth offset of every laser (the median relative to the firings).
    A firing without a point gets NaN, a laser without a point 0, as in the numpy code.
    :param az: <np.float64: K, L>. The azimuth of every cell.
    :param el: <np.float64: K, L>. The elevation of every cell (minus the elevation wave).
    :param valid: <np.bool: K, L>. The cells with a point.
    :return: (<np.float64: L> elevations, <np.float64: L> azimuth offsets, <np.float64: K> firing azimuths).
    """
    num_firings, num_lasers = az.shape
    elev = np.zeros(num_lasers)
    offset = np.zeros(num_lasers)
    firing = np.zeros(num_firings)
    col = np.empty(num_firings)
    row = np.empty(num_lasers)
    for j in range(num_lasers):
        n = 0
        for k in range(num_firings):
            if valid[k, j]:
                col[n] = el[k, j]
                n += 1
        if n > 0:
            elev[j] = _median(col, n)
    for _ in range(3):
        for k in range(num_firings):
            first = -1
            for j in range(num_lasers):
                if valid[k, j]:
                    first = j
                    break
            if first < 0:
                firing[k] = np.nan
                continue
            anchor = _wrap(az[k, first] - offset[first])
            n = 0
            for j in range(num_lasers):
                if valid[k, j]:
                    row[n] = _wrap(_wrap(az[k, j] - offset[j]) - anchor)
                    n += 1
            firing[k] = _wrap(anchor + _median(row, n))
        for j in range(num_lasers):
            n = 0
            for k in range(num_firings):
                if valid[k, j]:
                    col[n] = _wrap(az[k, j] - firing[k])
                    n += 1
            offset[j] = _median(col, n) if n > 0 else 0.0
    return elev, offset, firing


@njit(cache=True, nogil=True)
def firing_azimuths(az, valid, offset):
    """
    The azimuth of every firing for spindle-fast, where the azimuth offset of every laser is known: the first point of
    the firing plus the median of the others relative to it, each minus the offset of its laser. One pass of the loop of
    direction_fit() instead of three.
    :param az: <np.float64: K, L>. The azimuth of every cell.
    :param valid: <np.bool: K, L>. The cells with a point.
    :param offset: <np.float64: L>. The azimuth offset of every laser.
    :return: <np.float64: K>. The azimuth of every firing, NaN for a firing without a point.
    """
    num_firings, num_lasers = az.shape
    firing = np.empty(num_firings)
    row = np.empty(num_lasers)
    for k in range(num_firings):
        first = -1
        for j in range(num_lasers):
            if valid[k, j]:
                first = j
                break
        if first < 0:
            firing[k] = np.nan
            continue
        anchor = _wrap(az[k, first] - offset[first])
        n = 0
        for j in range(num_lasers):
            if valid[k, j]:
                row[n] = _wrap(_wrap(az[k, j] - offset[j]) - anchor)
                n += 1
        firing[k] = _wrap(anchor + _median(row, n))
    return firing


@njit(cache=True, nogil=True)
def placeholder_distance(grid, sensor):
    """
    :param grid: <np.float32: K, L, 3>. The points of a sweep as a grid.
    :param sensor: <np.float64: K, 3>. The sensor position of every firing.
    :return: <np.float64: K L>. The distance of every cell to the sensor position of its firing, as
             np.linalg.norm(grid.astype(np.float64) - sensor[:, None, :], axis=2).ravel().
    """
    num_firings, num_lasers, _ = grid.shape
    out = np.empty(num_firings * num_lasers)
    for k in range(num_firings):
        for j in range(num_lasers):
            dx = np.float64(grid[k, j, 0]) - sensor[k, 0]
            dy = np.float64(grid[k, j, 1]) - sensor[k, 1]
            dz = np.float64(grid[k, j, 2]) - sensor[k, 2]
            out[k * num_lasers + j] = np.sqrt(dx * dx + dy * dy + dz * dz)
    return out


@njit(cache=True, nogil=True)
def group_medians(values, bounds):
    """
    kernels_decode.group_medians() with a selection instead of a sort in every group: the median of every group, NaN
    for an empty group. The middle values are the same either way. The caller must not pass NaN or zeros (whose sign
    the order of a sort decides), see scan._group_medians().
    :param values: <np.float64: N>. The values, group after group.
    :param bounds: <np.int64: G + 1>. Where every group starts, and the end.
    :return: <np.float64: G>. The medians.
    """
    groups = len(bounds) - 1
    out = np.empty(groups)
    largest = 0
    for g in range(groups):
        largest = max(largest, bounds[g + 1] - bounds[g])
    buf = np.empty(max(largest, 1))
    for g in range(groups):
        a, b = bounds[g], bounds[g + 1]
        n = b - a
        if n == 0:
            out[g] = np.nan
            continue
        for i in range(n):
            buf[i] = values[a + i]
        out[g] = _median(buf, n)
    return out


@njit(cache=True, nogil=True)
def _duplicates(bits):
    """
    The loop of find_origins(): in every firing, the smallest hash of direction.find_origins() that two cells share,
    found with a small hash table instead of a sort of every firing.
    :param bits: <np.uint32: K, L, 3>. The bits of the float32 points of a grid.
    :return: (<np.int64: M> the firings with a shared hash, <np.int64: M> a cell of each with the smallest such hash,
             whether two cells with the same hash have different bits, so that the cell could differ from the sort).
    """
    num_firings, num_lasers = bits.shape[0], bits.shape[1]
    size = 1
    while size < 2 * num_lasers:
        size *= 2
    mask = np.uint64(size - 1)
    slot_mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    first = np.zeros(size, dtype=np.int64)
    used = np.zeros(size, dtype=np.bool_)
    firings = np.empty(num_firings, dtype=np.int64)
    cells = np.empty(num_firings, dtype=np.int64)
    m = 0
    collision = False
    for k in range(num_firings):
        used[:] = False
        found = False
        best = np.uint64(0)
        best_cell = -1
        for j in range(num_lasers):
            h = ((np.uint64(bits[k, j, 0]) * np.uint64(73856093)) ^ (np.uint64(bits[k, j, 1]) * np.uint64(19349663))
                 ^ (np.uint64(bits[k, j, 2]) * np.uint64(83492791)))
            s = np.int64(h & mask)
            while used[s] and keys[s] != h:
                s = (s + 1) & slot_mask
            if used[s]:
                c = first[s]
                if bits[k, j, 0] != bits[k, c, 0] or bits[k, j, 1] != bits[k, c, 1] or bits[k, j, 2] != bits[k, c, 2]:
                    collision = True
                if not found or h < best:
                    best = h
                    best_cell = c
                    found = True
            else:
                used[s] = True
                keys[s] = h
                first[s] = j
        if found:
            firings[m] = k
            cells[m] = best_cell
            m += 1
    return firings[:m], cells[:m], collision


def find_origins(grid: np.ndarray):
    """
    direction.find_origins() with a compiled loop: the same firings and the same points. The numpy function sorts the
    hashes of every firing and takes a point with the smallest hash that occurs twice. This function finds that hash
    without sorting. If two different points share a hash (which is rare), the numpy function decides which one.
    :param grid: <np.float32: K, L, 3>. The points of a sweep as a grid of firings x lasers.
    :return: (<np.int64: M> indices of the firings with a duplicate point, <np.float64: M, 3> duplicate points).
    """
    from . import direction
    grid = np.ascontiguousarray(grid, dtype=np.float32)
    firings, cells, collision = _duplicates(grid.view(np.uint32))
    if collision:
        return direction.find_origins(grid)
    return firings, grid[firings, cells].astype(np.float64)


@njit(cache=True, nogil=True)
def polar_parts(grid, k, j, origin, offsets):
    """
    The vectors from the sensor to some cells of the grid and their lengths, in one pass: the values of
    v = grid[k, j].astype(np.float64) - (origin[k] + offsets[j]), np.linalg.norm(v[:, :2], axis=1) and
    np.linalg.norm(v, axis=1), which adds the squares from left to right.
    :param grid: <np.float32: K, L, 3>. The points as a grid.
    :param k: <np.int64: M>. The firing of every cell.
    :param j: <np.int64: M>. The row of every cell.
    :param origin: <np.float64: K, 3>. The sensor position of every firing.
    :param offsets: <np.float64: L, 3>. The offset of every laser from the sensor position.
    :return: (<np.float64: M, 3> the vectors, <np.float64: M> their horizontal lengths, <np.float64: M> their lengths).
    """
    m = len(k)
    v = np.empty((m, 3))
    rxy = np.empty(m)
    r = np.empty(m)
    for i in range(m):
        a, b = k[i], j[i]
        x = np.float64(grid[a, b, 0]) - (origin[a, 0] + offsets[b, 0])
        y = np.float64(grid[a, b, 1]) - (origin[a, 1] + offsets[b, 1])
        z = np.float64(grid[a, b, 2]) - (origin[a, 2] + offsets[b, 2])
        v[i, 0] = x
        v[i, 1] = y
        v[i, 2] = z
        sxy = x * x + y * y
        rxy[i] = np.sqrt(sxy)
        r[i] = np.sqrt(sxy + z * z)
    return v, rxy, r


@njit(cache=True, nogil=True)
def stable_order(values, num):
    """
    np.argsort(values, kind='stable') for integers from 0 to num - 1, by counting: the same permutation.
    :param values: <np.int64: N>. The values.
    :param num: More than the largest value.
    :return: <np.int64: N>. The indices by value, then by index.
    """
    start = np.zeros(num + 1, dtype=np.int64)
    for i in range(len(values)):
        start[values[i] + 1] += 1
    for v in range(num):
        start[v + 1] += start[v]
    order = np.empty(len(values), dtype=np.int64)
    for i in range(len(values)):
        order[start[values[i]]] = i
        start[values[i]] += 1
    return order


@njit(cache=True, nogil=True)
def unwrap_groups(p, order, bounds, out):
    """
    np.unwrap(p[m]) for every group m = order[bounds[g]:bounds[g + 1]], written to out[m] (one compiled pass with the
    arithmetic of np.unwrap() for the period 2 pi: every jump dd becomes mod(dd + pi, 2 pi) - pi, a jump of exactly
    pi upwards stays pi, jumps below pi are not corrected, and the corrections are summed in order).
    :param p: <np.float64: N>. The angles.
    :param order: <np.int64: N>. The points, group after group.
    :param bounds: <np.int64: G + 1>. Where every group starts in order, and the end.
    :param out: <np.float64: N>. Filled in at the points of the groups.
    """
    lo = -np.pi
    hi = np.pi
    period = 2 * np.pi
    for g in range(len(bounds) - 1):
        a, b = bounds[g], bounds[g + 1]
        if b <= a:
            continue
        prev = p[order[a]]
        out[order[a]] = prev
        total = 0.0
        for t in range(a + 1, b):
            cur = p[order[t]]
            dd = cur - prev
            ddmod = (dd - lo) % period + lo
            if ddmod == lo and dd > 0:
                ddmod = hi
            correct = ddmod - dd
            if abs(dd) < hi:
                correct = 0.0
            total = correct if t == a + 1 else total + correct
            out[order[t]] = cur + total
            prev = cur


def fit_origins(grid: np.ndarray) -> np.ndarray:
    """
    direction.fit_origins() with the compiled find_origins() above: the same coefficients (the fit itself is the same
    numpy code).
    :param grid: <np.float32: K, L, 3>. The points of a sweep as a grid of firings x lasers.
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
