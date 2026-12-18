# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The chunks of a sweep and the threads that decode them.

A sweep of one lidar is coded in independent chunks, so that several threads can decode it at the same time:
- The geometry streams (the gap mask, the range with the mask, the two angle corrections, the intensity) are coded in
  chunks. A chunk is a block of lasers (the rows j0 to j1 - 1 of the grid) in a sector (a run of firings). A chunk is
  coded like a lidar of its own with j1 - j0 lasers (its own coder states, probabilities and predictor state), by the
  same coders and the same one-pass decoder (one_pass.decode_pass()). Only the neighbours across the edge of a block
  are lost (the laser above the first row, the laser below the last), so a block costs few bits. The prediction of the
  angle corrections runs along the scan of every laser, so blocks do not change it. The encoder picks the rows of the
  blocks so that they take about the same time to decode (the number of cells and points of every row). The rows are
  in the payload.
- The order of the points (the exceptions to the canonical order, scan.encode_positions()) is coded in pieces of
  consecutive points of the file. The encoder cuts the file only where the points before the cut are exactly the first
  points of the canonical order, so every piece is the same code of its own points.
With one chunk and one piece, the streams are those of coding.StreamCoder, stream for stream.
The order may also list its far moves as exceptions (the byte 3). Where a few short runs of points are stored far
from their place (TruckScenes keeps some points of every laser at the end of the file), these runs are a list, and the
other points are coded in pieces by their ranks among the canonical positions that are not in the list.

The decoder takes a number of threads (Threads). With 1 thread it decodes everything in the calling thread, in order.
With more it decodes the chunks, the pieces of the order and of the channel streams, the lidars of a file and the extra
channels side by side, and shares out the passes over all points (the merge of the chunks, the canonical order, the
merges of lidars and parts, the reordering of the points). The payload is the same for every number of threads, and so
is the output.

The chunk table of the geometry streams (one blob of the core payload, see write_blocks()):
- varint: the number of sectors S, then S varints: the firings of every sector.
- varint: the number of blocks B, then B varints: the lasers of every block (from the first row).
- per chunk (sector after sector, the blocks of a sector): 5 varints, the lengths of its streams (gaps, range,
  elevation, azimuth, intensity).
- the streams, chunk after chunk.
The order in pieces: the byte 2, a varint with the number of pieces, per piece 3 varints (its points, its first
canonical position, the length of its stream, which is 0 if the piece follows the canonical order), then the streams.
The order with exceptions: the byte 3, a varint with the number of runs, per run 3 varints (the points of the file
since the end of the run before, its points - 1, its first canonical position), then the order of the other points in
pieces (the byte 2, over the ranks).
"""

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Sequence

import numpy as np
from numba import njit

from . import choices as choices  # noqa: E402  (the choices of the encoder, fixed per lidar if asked)

from .entropy import INT_SIZE, PROB_INIT, dec_int

CHUNKS = 32               # The flag of a core payload whose geometry streams are coded in chunks (in its header).
CHUNK_POINTS = 20000      # The encoder uses about a chunk per CHUNK_POINTS points,
SMALL_SWEEP = 30000       # one chunk for a sweep with fewer points (it decodes fast enough on one thread),
MIN_CHUNKS = 4            # else at least MIN_CHUNKS chunks (the lidars of Argoverse 2 decode side by side after them),
MAX_CHUNKS = 16           # at most MAX_CHUNKS chunks per lidar,
MAX_BLOCKS = 4            # at most MAX_BLOCKS blocks (the rest are sectors: blocks of 8 lasers or more cost fewer bits
MIN_BLOCK = 8             # than sectors, 4 sectors x 4 blocks fewer than 2 x 8) and a block per MIN_BLOCK lasers.
MIN_ROWS = 8              # The fewest rows of a block.
POINT_WEIGHT = 8          # The decode time of a point, in the time of an empty cell (to balance the blocks).
ORDER_PIECE = 4096        # The encoder cuts the order into pieces of about this many points,
MAX_ORDER_PIECES = 64     # and at most this many.
MIN_ORDER_PIECE = 512     # A piece has at least this many points (but the last).
EXCEPTIONS_PIECE = 4 * ORDER_PIECE   # With a piece this large, the encoder tries the far moves as exceptions (byte 3),
EXCEPTIONS_MARGIN = 0.25  # and keeps them if they cost at most this fraction (and 64 bytes) more.
NUM_STREAMS = 5           # The streams of a block: gaps, range (with the mask), elevation, azimuth, intensity.
ORDER_CELLS, ORDER_FIRINGS, ORDER_LASERS = 0, 1, 2    # The canonical orders of one_pass.decode_pass().


# ---------------------------------------------------------------------------------------------------------------------
# The threads.
# ---------------------------------------------------------------------------------------------------------------------

def default_threads() -> int:
    """ The number of cores this process may use (all available cores, or one if the process is pinned to one core). """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:          # Windows.
        pass
    try:
        import psutil
        return max(1, len(psutil.Process().cpu_affinity()))
    except (ImportError, AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


_POOLS = {}
_POOLS_LOCK = threading.Lock()


class Threads:
    """
    The threads of a decode. The work (a chunk, a piece of a stream, an extra channel, a part of a file) is done by the
    calling thread and at most `count` - 1 workers of a pool that lives as long as the process (no threads are started
    per call). The numba functions release the GIL, so they run in parallel. The caller takes part in the work, so a
    task may itself use map() (a part of a file decodes its chunks): it never waits for a worker that is busy. With
    count = 1 everything runs in the calling thread, in order: the single-core path.
    """

    def __init__(self, count: Optional[int] = None):
        """
        :param count: The number of threads. None: all available cores.
        """
        self.count = default_threads() if count is None else max(1, int(count))

    def _pool(self) -> ThreadPoolExecutor:
        with _POOLS_LOCK:
            if self.count not in _POOLS:
                _POOLS[self.count] = ThreadPoolExecutor(self.count - 1, thread_name_prefix='spindle')
            return _POOLS[self.count]

    def map(self, fn: Callable, items: Sequence, sizes: Optional[Sequence[float]] = None) -> list:
        """
        Do fn(item) for every item, on the calling thread and the workers. fn may call map() again.
        :param fn: The work.
        :param items: The items.
        :param sizes: The expected time of every item: the largest start first, which balances the threads.
        :return: The results, in the order of the items.
        """
        n = len(items)
        if self.count == 1 or n <= 1:
            return [fn(item) for item in items]
        order = list(range(n)) if sizes is None else \
            [int(i) for i in np.argsort(-np.asarray(sizes, dtype=np.float64), kind='stable')]
        results, errors = [None] * n, []
        state = {'next': 0, 'done': 0}
        lock = threading.Lock()
        finished = threading.Event()

        def work():
            # Take the next item until there are none left.
            while True:
                with lock:
                    k = state['next']
                    state['next'] = k + 1
                if k >= n:
                    return
                i = order[k]
                try:
                    results[i] = fn(items[i])
                except BaseException as e:           # Raised again in the calling thread.
                    errors.append(e)
                with lock:
                    state['done'] += 1
                    if state['done'] == n:
                        finished.set()
        pool = self._pool()
        for _ in range(min(self.count, n) - 1):
            pool.submit(work)
        work()
        finished.wait()
        if errors:
            raise errors[0]
        return results

    def together(self, fns: List[Callable]) -> list:
        """
        Run several tasks side by side (the parts of a file, its lidars). A task may use map().
        :param fns: The tasks (functions without arguments).
        :return: Their results, in order.
        """
        return self.map(lambda fn: fn(), fns)

    def pieces(self, total: int, min_size: int = 8192) -> int:
        """
        The number of pieces to cut a pass over `total` items into: one per thread, but at least min_size items each
        (a piece costs a few microseconds to start).
        :param total: The number of items.
        :param min_size: The fewest items of a piece.
        :return: The number of pieces.
        """
        return int(max(1, min(self.count, total // max(1, min_size))))


@njit(cache=True, nogil=True)
def _take_rows(src, index, a, b, out):
    """ out[i] = src[index[i]] for the rows a to b - 1 (a 1-D or 2-D src). """
    for i in range(a, b):
        out[i] = src[index[i]]



@njit(cache=True, nogil=True)
def _merge_runs(key, order, cuts):
    """ Merge runs of positions (order[cuts[p]:cuts[p + 1]], each sorted by key, stable) into one stable order. """
    num = len(cuts) - 1
    pos = cuts[:-1].copy()
    out = np.empty(len(order), np.int64)
    for n in range(len(order)):
        best = -1
        for p in range(num):
            if pos[p] < cuts[p + 1] and (best < 0 or key[order[pos[p]]] < key[order[pos[best]]]):
                best = p
        out[n] = order[pos[best]]
        pos[best] += 1
    return out


def argsort_stable(key: np.ndarray, threads: Threads) -> np.ndarray:
    """
    np.argsort(key, kind='stable') on the threads: every thread sorts a piece of the keys (numpy sorts without the GIL),
    and the sorted pieces are merged (stable: at equal keys the earlier piece first). The same order.
    :param key: <np.int64: N>. The keys.
    :param threads: The threads.
    :return: <np.int64: N>. The order.
    """
    pieces = threads.pieces(len(key), 16384)
    if pieces <= 1:
        return np.argsort(key, kind='stable')
    key = np.ascontiguousarray(key)
    cuts = (np.arange(pieces + 1, dtype=np.int64) * len(key)) // pieces
    order = np.empty(len(key), dtype=np.int64)

    def one(p):
        a, b = int(cuts[p]), int(cuts[p + 1])
        order[a:b] = np.argsort(key[a:b], kind='stable') + a
    threads.map(one, list(range(pieces)))
    return _merge_runs(key, order, cuts)


def take(src: np.ndarray, index: np.ndarray, threads: Threads) -> np.ndarray:
    """
    src[index] (the rows of src in a new order), in pieces on the threads.
    :param src: <N, ...>. The rows (C-contiguous).
    :param index: <np.int64: M>. The rows to take.
    :param threads: The threads.
    :return: <M, ...>. The rows.
    """
    pieces = threads.pieces(len(index), 16384)
    if pieces <= 1:
        return src[index]
    src = np.ascontiguousarray(src)
    index = np.ascontiguousarray(index, dtype=np.int64)
    out = np.empty((len(index),) + src.shape[1:], dtype=src.dtype)
    cuts = (np.arange(pieces + 1) * len(index)) // pieces
    threads.map(lambda p: _take_rows(src, index, int(cuts[p]), int(cuts[p + 1]), out), list(range(pieces)))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Varints.
# ---------------------------------------------------------------------------------------------------------------------

def put_varint(out: bytearray, value: int) -> None:
    """ Append a non-negative integer, 7 bits per byte. """
    value = int(value)
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)


def get_varint(data: bytes, pos: int) -> tuple:
    """ :return: (the integer at pos, the position after it). """
    value, shift = 0, 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
        shift += 7


# ---------------------------------------------------------------------------------------------------------------------
# The blocks of the geometry streams.
# ---------------------------------------------------------------------------------------------------------------------

def layout(num_lasers: int, num_points: int) -> tuple:
    """
    The chunks the encoder uses by default: about one per CHUNK_POINTS points (one below SMALL_SWEEP points, else at
    least MIN_CHUNKS), at most MAX_CHUNKS. As many of them as allowed are blocks (at most MAX_BLOCKS, one per MIN_BLOCK
    lasers), the rest are sectors.
    :param num_lasers: The lasers of the lidar.
    :param num_points: The points of the sweep.
    :return: (the number of blocks, the number of sectors).
    """
    count = 1 if num_points < SMALL_SWEEP else int(min(MAX_CHUNKS, max(MIN_CHUNKS, round(num_points / CHUNK_POINTS))))
    blocks = int(max(1, min(num_lasers // MIN_BLOCK, MAX_BLOCKS, count)))
    return blocks, int(max(1, round(count / blocks)))


def block_bounds(present: np.ndarray, blocks: int) -> np.ndarray:
    """
    The rows of the blocks: B blocks of consecutive rows with at least MIN_ROWS rows each, such that the slowest block
    is as fast as possible (the time of a row: its cells plus POINT_WEIGHT times its points).
    :param present: <bool: K, L>. The cells with a point (placeholders: all cells).
    :param blocks: The number of blocks B (fewer if the lidar has too few lasers).
    :return: <np.int64: B + 1>. The first row of every block, and L.
    """
    num_firings, num_lasers = present.shape
    blocks = max(1, min(int(blocks), num_lasers // MIN_ROWS))
    if blocks == 1:
        return np.array([0, num_lasers], dtype=np.int64)
    weight = num_firings + POINT_WEIGHT * present.sum(axis=0).astype(np.float64)
    return _partition(weight, blocks, MIN_ROWS)


@njit(cache=True, nogil=True)
def _partition(weight, blocks, min_rows):
    """ The split of the rows into blocks with the smallest largest sum of the weights (dynamic programming). """
    n = len(weight)
    total = np.zeros(n + 1)
    for j in range(n):
        total[j + 1] = total[j] + weight[j]
    best = np.full((blocks + 1, n + 1), np.inf)
    cut = np.zeros((blocks + 1, n + 1), dtype=np.int64)
    best[0, 0] = 0.0
    for b in range(1, blocks + 1):
        for j in range(b * min_rows, n + 1):
            for i in range((b - 1) * min_rows, j - min_rows + 1):
                cost = max(best[b - 1, i], total[j] - total[i])
                if cost < best[b, j]:
                    best[b, j] = cost
                    cut[b, j] = i
    bounds = np.zeros(blocks + 1, dtype=np.int64)
    bounds[blocks] = n
    for b in range(blocks, 0, -1):
        bounds[b - 1] = cut[b, bounds[b]]
    return bounds


def encode_block(grids: dict, j0: int, j1: int, num_bits: int, k0: int = 0, k1: int = -1) -> List[bytes]:
    """
    The streams of one chunk: the rows j0 to j1 - 1 (a block) of the firings k0 to k1 - 1 (a sector) of the grids,
    coded like a sweep of a lidar with j1 - j0 lasers by the coders of the fast streams (as StreamCoder.encode() with
    one_pass.FastCoders codes the whole grid).
    :param grids: The grids of the sweep (StreamCoder.last_grids): range, mask, angle corrections, levels, and the
                  choices gap and best_of. With sectors, the encoder quantizes the angle corrections with a prediction
                  that starts again in every sector (StreamCoder.sectors).
    :param j0: The first row.
    :param j1: The row after the last.
    :param num_bits: The bits of an intensity level.
    :param k0: The first firing.
    :param k1: The firing after the last (-1: all).
    :return: The NUM_STREAMS streams (the gap stream is empty without the gap mask).
    """
    from . import encode_streams
    from .direction import range_contexts
    total = grids['qr'].shape[1]
    k1 = grids['qr'].shape[0] if k1 < 0 else k1
    grids = {key: value[k0:k1] if isinstance(value, np.ndarray) else value for key, value in grids.items()}
    qr = np.ascontiguousarray(grids['qr'][:, j0:j1], dtype=np.int64)
    mask = np.ascontiguousarray(grids['mask'][:, j0:j1], dtype=np.int64)
    gap, best_of = bool(grids['gap']), bool(grids['best_of'])
    # The coders of encode_streams.py write the bytes of coding.code_gaps(), one_pass.encode_range_fast(),
    # entropy.encode_ints_ctx() and one_pass.encode_intensity_fast(), with a faster range coder.
    gap_bytes = encode_streams.gap_stream(mask, j0, total).tobytes() if gap else b''
    range_bytes = encode_streams.range_stream(qr, mask, gap, best_of, j0, total).tobytes()
    valid = qr > 0
    ctx = range_contexts(qr[valid])
    el_bytes = encode_streams.ints_stream(grids['qel'][:, j0:j1][valid], ctx, 16)
    az_bytes = encode_streams.ints_stream(grids['qaz'][:, j0:j1][valid], ctx, 16)
    levels = np.ascontiguousarray(grids['levels'][:, j0:j1], dtype=np.int64)
    return [gap_bytes, range_bytes, el_bytes, az_bytes,
            encode_streams.intensity_stream(levels, qr, num_bits, j0, total).tobytes()]


def write_blocks(sectors: np.ndarray, bounds: np.ndarray, streams: List[List[bytes]]) -> bytes:
    """
    The chunk table and the streams of the chunks (see the module docstring).
    :param sectors: <np.int64: S + 1>. The firings of the sectors.
    :param bounds: <np.int64: B + 1>. The rows of the blocks.
    :param streams: Per chunk (sector after sector, the blocks of a sector) its NUM_STREAMS streams.
    :return: The blob.
    """
    out = bytearray()
    put_varint(out, len(sectors) - 1)
    for s in range(len(sectors) - 1):
        put_varint(out, sectors[s + 1] - sectors[s])
    put_varint(out, len(bounds) - 1)
    for b in range(len(bounds) - 1):
        put_varint(out, bounds[b + 1] - bounds[b])
    for row in streams:
        for blob in row:
            put_varint(out, len(blob))
    return bytes(out) + b''.join(b''.join(row) for row in streams)


def read_blocks(blob: bytes) -> tuple:
    """
    The inverse of write_blocks().
    :param blob: The chunk table and the streams.
    :return: (<np.int64: S + 1> the firings of the sectors, <np.int64: B + 1> the rows of the blocks, per chunk its
              NUM_STREAMS streams).
    """
    num_sectors, pos = get_varint(blob, 0)
    sectors = [0]
    for _ in range(num_sectors):
        size, pos = get_varint(blob, pos)
        sectors.append(sectors[-1] + size)
    num_blocks, pos = get_varint(blob, pos)
    bounds = [0]
    for _ in range(num_blocks):
        size, pos = get_varint(blob, pos)
        bounds.append(bounds[-1] + size)
    count = num_sectors * num_blocks
    lengths = []
    for _ in range(count * NUM_STREAMS):
        size, pos = get_varint(blob, pos)
        lengths.append(size)
    streams = []
    for b in range(count):
        row = []
        for s in range(NUM_STREAMS):
            size = lengths[b * NUM_STREAMS + s]
            row.append(blob[pos:pos + size])
            pos += size
        streams.append(row)
    return np.array(sectors, dtype=np.int64), np.array(bounds, dtype=np.int64), streams


@njit(cache=True, nogil=True)
def scatter_block(grid, valid, pts, cells, block_valid, k0, j0, num_lasers):
    """
    Put the points of a chunk (one_pass.decode_pass() in the order of the cells of the chunk) in the cells of the whole
    grid.
    :param grid: <np.float32: K L, 5>. The points of every cell of the lidar, filled in.
    :param valid: <np.uint8: K, L>. The cells with a return of the lidar, filled in.
    :param pts: <np.float32: M, 5>. The points of the chunk.
    :param cells: <np.int64: M>. Their cells in the chunk (firing in the chunk x its lasers + row in the chunk).
    :param block_valid: <np.uint8: K_c, L_c>. The cells with a return of the chunk.
    :param k0: The first firing of the chunk.
    :param j0: The first row of the chunk.
    :param num_lasers: The number of lasers L of the lidar.
    """
    rows = block_valid.shape[1]
    for i in range(len(cells)):
        k = cells[i] // rows
        c = (k0 + k) * num_lasers + j0 + cells[i] - k * rows
        for d in range(5):
            grid[c, d] = pts[i, d]
    for k in range(block_valid.shape[0]):
        for j in range(rows):
            valid[k0 + k, j0 + j] = block_valid[k, j]


@njit(cache=True, nogil=True)
def gather_firings(grid, valid, placeholders, by_key, row_order, k0, k1, start, pts, cells):
    """
    Write the points of the firings k0 to k1 - 1 in the order of decode_pass(): firing by firing, the rows of a firing
    by their key (by_key: ORDER_FIRINGS) or as they come.
    :param grid: <np.float32: K L, 5>. The points of every cell.
    :param valid: <np.uint8: K, L>. The cells with a return.
    :param placeholders: Whether every cell is a point (nuScenes).
    :param by_key: Whether the rows of a firing go in row_order.
    :param row_order: <np.int64: L>. The rows by their order key.
    :param k0: The first firing.
    :param k1: The firing after the last.
    :param start: The position of the first point of firing k0 in the output.
    :param pts: <np.float32: N, 5>. The output, filled in.
    :param cells: <np.int64: N>. The cell of every point, filled in.
    """
    num_lasers = valid.shape[1]
    n = start
    for k in range(k0, k1):
        for p in range(num_lasers):
            j = row_order[p] if by_key else p
            if placeholders or valid[k, j]:
                c = k * num_lasers + j
                for d in range(5):
                    pts[n, d] = grid[c, d]
                cells[n] = c
                n += 1


@njit(cache=True, nogil=True)
def gather_lasers(grid, valid, placeholders, row_order, p0, p1, start, pts, cells):
    """
    Write the points of the lasers row_order[p0] to row_order[p1 - 1] in the order ORDER_LASERS of decode_pass(): laser
    by laser in row_order, every laser by firing.
    :param p0: The first place in row_order.
    :param p1: The place after the last.
    :param start: The position of the first point of laser row_order[p0] in the output.
    The other parameters are those of gather_firings().
    """
    num_firings, num_lasers = valid.shape
    n = start
    for p in range(p0, p1):
        j = row_order[p]
        for k in range(num_firings):
            if placeholders or valid[k, j]:
                c = k * num_lasers + j
                for d in range(5):
                    pts[n, d] = grid[c, d]
                cells[n] = c
                n += 1


@njit(cache=True, nogil=True)
def chunk_firings(cells, block_valid, valid, k0, j0, counts):
    """
    The number of points of every firing of a chunk, and its cells with a return in those of the lidar (the first step
    of merge_chunks(), done by the thread of the chunk right after its decode).
    :param cells: <np.int64: M>. The cells of the points of the chunk (firing in the chunk x its rows + row), in order.
    :param block_valid: <np.uint8: K_c, L_c>. The cells with a return of the chunk.
    :param valid: <np.uint8: K, L>. The cells with a return of the lidar, filled in.
    :param k0: The first firing of the chunk.
    :param j0: The first row of the chunk.
    :param counts: <np.int64: K>. The points of every firing of the lidar in the block of the chunk, filled in.
    """
    rows = block_valid.shape[1]
    for i in range(len(cells)):
        counts[k0 + cells[i] // rows] += 1
    for k in range(block_valid.shape[0]):
        for j in range(rows):
            valid[k0 + k, j0 + j] = block_valid[k, j]


@njit(cache=True, nogil=True)
def firing_slots(valid, placeholders, row_order, k0, k1, slot):
    """
    The place of every point of the firings k0 to k1 - 1 within its firing in ORDER_FIRINGS (the rows of a firing by
    their key).
    :param valid: <np.uint8: K, L>. The cells with a return.
    :param placeholders: Whether every cell is a point.
    :param row_order: <np.int64: L>. The rows by their order key.
    :param k0: The first firing.
    :param k1: The firing after the last.
    :param slot: <K, L>. The place of the point of every cell among the points of its firing, filled in.
    """
    for k in range(k0, k1):
        r = 0
        for p in range(len(row_order)):
            j = row_order[p]
            if placeholders or valid[k, j]:
                slot[k, j] = r
                r += 1


@njit(cache=True, nogil=True)
def scatter_chunk(pts, cells, k0, k1, j0, rows, num_lasers, start, before, by_key, slot, out_pts, out_cells):
    """
    Write the points of a chunk to their place in the output of the lidar: firing by firing, the rows of a firing in
    order (ORDER_CELLS) or by their key (by_key, ORDER_FIRINGS).
    :param pts: <np.float32: M, 5>. The points of the chunk, in the order of its cells.
    :param cells: <np.int64: M>. Their cells in the chunk.
    :param k0: The first firing of the chunk.
    :param k1: The firing after its last.
    :param j0: The first row of the chunk.
    :param rows: The rows of the chunk.
    :param num_lasers: The number of lasers L of the lidar.
    :param start: <np.int64: K + 1>. The position of the first point of every firing in the output.
    :param before: <np.int64: K>. ORDER_CELLS: the points of every firing in the blocks before this one.
    :param by_key: Whether the rows of a firing go in row_order.
    :param slot: <K, L>. With by_key: the place of every cell within its firing (firing_slots()).
    :param out_pts: <np.float32: N, 5>. The output, filled in.
    :param out_cells: <np.int64: N>. The cell of every point, filled in.
    """
    m = len(cells)
    if not by_key:
        prev, t = -1, 0
        for i in range(m):
            k = cells[i] // rows
            if k != prev:
                t = start[k0 + k] + before[k0 + k]
                prev = k
            for d in range(5):
                out_pts[t, d] = pts[i, d]
            out_cells[t] = (k0 + k) * num_lasers + j0 + cells[i] - k * rows
            t += 1
        return
    for i in range(m):
        k = cells[i] // rows
        j = cells[i] - k * rows
        t = start[k0 + k] + slot[k0 + k, j0 + j]
        for d in range(5):
            out_pts[t, d] = pts[i, d]
        out_cells[t] = (k0 + k) * num_lasers + j0 + j


def _even_cuts(start: np.ndarray, pieces: int) -> np.ndarray:
    """
    Cut a list of items into about equal parts by their points.
    :param start: <np.int64: M + 1>. The first point of every item, and the number of points.
    :param pieces: The number of parts.
    :return: <np.int64>. The first item of every part, and M.
    """
    cuts = np.searchsorted(start, np.linspace(0, start[-1], pieces + 1)[1:-1]).clip(0, len(start) - 1)
    return np.unique(np.r_[0, cuts, len(start) - 1]).astype(np.int64)


def merge_chunks(parts: list, sectors: np.ndarray, bounds: np.ndarray, num_lasers: int, placeholders: bool, order: int,
                 row_order: np.ndarray, threads: Threads, counts: np.ndarray, valid: np.ndarray) -> tuple:
    """
    The output of one_pass.decode_pass() for the whole lidar from the outputs of its chunks, for ORDER_CELLS and
    ORDER_FIRINGS: every chunk writes its points straight to their place in the output (the threads write the chunks
    side by side), without a grid of the whole lidar. The same output as merge_blocks().
    :param parts: Per chunk (points, cells, perm, valid) of decode_pass() with ORDER_CELLS.
    :param sectors: <np.int64: S + 1>. The firings of the sectors.
    :param bounds: <np.int64: B + 1>. The rows of the blocks.
    :param num_lasers: The number of lasers L.
    :param placeholders: Whether every cell is a point.
    :param order: ORDER_CELLS or ORDER_FIRINGS.
    :param row_order: <np.int64: L>. The rows by their order key.
    :param threads: The threads.
    :param counts: <np.int64: B, K>. The points of every firing in every block (chunk_firings() of every chunk).
    :param valid: <np.uint8: K, L>. The cells with a return (chunk_firings() of every chunk).
    :return: As decode_pass(): (points, cells, perm (empty), valid).
    """
    num_blocks = len(bounds) - 1
    per_firing = counts.sum(axis=0)
    start = np.zeros(len(per_firing) + 1, dtype=np.int64)
    np.cumsum(per_firing, out=start[1:])
    before = np.cumsum(counts, axis=0) - counts
    total = int(start[-1])
    pts = np.empty((total, 5), dtype=np.float32)
    cells = np.empty(total, dtype=np.int64)
    by_key = order == ORDER_FIRINGS
    num_firings = valid.shape[0]
    slot = np.zeros((1, 1), dtype=np.uint8)
    if by_key:
        slot = np.empty((num_firings, num_lasers), dtype=np.uint8 if num_lasers <= 256 else np.int64)
        ks = _even_cuts(start, threads.pieces(int(start[-1]), 16384))
        threads.map(lambda i: firing_slots(valid, placeholders, row_order, int(ks[i]), int(ks[i + 1]), slot),
                    list(range(len(ks) - 1)))

    def one(c):
        s, b = c // num_blocks, c % num_blocks
        scatter_chunk(parts[c][0], parts[c][1], int(sectors[s]), int(sectors[s + 1]), int(bounds[b]),
                      int(bounds[b + 1] - bounds[b]), num_lasers, start, before[b], by_key, slot, pts, cells)
    threads.map(one, list(range(len(parts))), [len(p[0]) for p in parts])
    return pts, cells, np.empty(0, dtype=np.int64), valid


def merge_blocks(parts: list, sectors: np.ndarray, bounds: np.ndarray, num_firings: int, num_lasers: int,
                 placeholders: bool, order: int, row_order: np.ndarray, threads: Threads) -> tuple:
    """
    The output of decode_pass() for the whole lidar from the outputs of its chunks.
    :param parts: Per chunk (points, cells, perm, valid) of decode_pass() with ORDER_CELLS.
    :param sectors: <np.int64: S + 1>. The firings of the sectors.
    :param bounds: <np.int64: B + 1>. The rows of the blocks.
    :param num_firings: The number of firings K.
    :param num_lasers: The number of lasers L.
    :param placeholders: Whether every cell is a point.
    :param order: The canonical order to write (ORDER_CELLS, ORDER_FIRINGS or ORDER_LASERS).
    :param row_order: <np.int64: L>. The rows by their order key.
    :param threads: The threads.
    :return: As decode_pass(): (points, cells, perm, valid), but ORDER_LASERS is written as it is (perm None).
    """
    total = sum(len(p[0]) for p in parts)
    grid = np.empty((num_firings * num_lasers, 5), dtype=np.float32)
    valid = np.empty((num_firings, num_lasers), dtype=np.uint8)
    num_blocks = len(bounds) - 1
    threads.map(lambda c: scatter_block(grid, valid, parts[c][0], parts[c][1], parts[c][3],
                                        int(sectors[c // num_blocks]), int(bounds[c % num_blocks]), num_lasers),
                list(range(len(parts))), [len(p[0]) for p in parts])
    pts = np.empty((total, 5), dtype=np.float32)
    cells = np.empty(total, dtype=np.int64)
    pieces = threads.pieces(total)                            # About one part per thread.
    if order == ORDER_LASERS:
        per_row = np.full(num_lasers, num_firings, dtype=np.int64) if placeholders else \
            valid.sum(axis=0, dtype=np.int64)
        start = np.r_[0, np.cumsum(per_row[row_order])]
        ps = _even_cuts(start, pieces)
        threads.map(lambda i: gather_lasers(grid, valid, placeholders, row_order, int(ps[i]), int(ps[i + 1]),
                                            int(start[ps[i]]), pts, cells), list(range(len(ps) - 1)))
        return pts, cells, None, valid
    per_firing = np.full(num_firings, num_lasers, dtype=np.int64) if placeholders else \
        valid.sum(axis=1, dtype=np.int64)
    start = np.r_[0, np.cumsum(per_firing)]
    ks = _even_cuts(start, pieces)
    by_key = order == ORDER_FIRINGS
    threads.map(lambda i: gather_firings(grid, valid, placeholders, by_key, row_order, int(ks[i]), int(ks[i + 1]),
                                         int(start[ks[i]]), pts, cells), list(range(len(ks) - 1)))
    perm = np.empty(0, dtype=np.int64)
    return pts, cells, perm, valid


# ---------------------------------------------------------------------------------------------------------------------
# The canonical order in pieces.
# ---------------------------------------------------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _row_prefix(valid, placeholders, k0, k1, before, per_firing, per_row):
    """
    For the firings k0 to k1 - 1: the points of every firing before every row, the points of every firing, and the
    points of every row (added to per_row).
    """
    num_lasers = valid.shape[1]
    for k in range(k0, k1):
        c = 0
        for j in range(num_lasers):
            before[k, j] = c
            if placeholders or valid[k, j]:
                c += 1
                per_row[j] += 1
        per_firing[k] = c


@njit(cache=True, nogil=True)
def _laser_walk(valid, before, first, row_order, p0, p1, start, out):
    """ The canonical positions of the lasers row_order[p0] to row_order[p1 - 1], laser by laser, each by firing. """
    i = start
    for p in range(p0, p1):
        j = row_order[p]
        for k in range(valid.shape[0]):
            if valid[k, j]:
                out[i] = first[k] + before[k, j]
                i += 1


@njit(cache=True, nogil=True)
def _firing_walk(valid, before, first, row_order, keys, k0, k1, out, groups):
    """
    The canonical positions of the firings k0 to k1 - 1, firing by firing, the rows of a firing in row_order, and their
    tie groups (points of a firing with the same key) counted from 0.
    :return: The number of groups.
    """
    i = first[k0]
    g = -1
    for k in range(k0, k1):
        last_key = -1.0
        new = True
        for p in range(len(row_order)):
            j = row_order[p]
            if valid[k, j]:
                if new or keys[j] != last_key:
                    g += 1
                    last_key = keys[j]
                    new = False
                out[i] = first[k] + before[k, j]
                groups[i] = g
                i += 1
    return g + 1


@njit(cache=True, nogil=True)
def _add(values, a, b, offset):
    for i in range(a, b):
        values[i] += offset


def canonical(valid: np.ndarray, row_order: np.ndarray, keys: np.ndarray, by_laser: bool, threads: Threads) -> tuple:
    """
    kernels_decode.canonical_cells() in pieces on the threads (the same output): the positions (in the order of the
    cells) of the points in the canonical order, and the tie group of every canonical position.
    :param valid: <bool: K, L>. The cells with a point.
    :param row_order: <np.int64: L>. The rows sorted by key, then row.
    :param keys: <np.float64: L>. The order key of every row.
    :param by_laser: False: firing after firing, the rows of a firing in row_order. True: laser after laser in
                     row_order, every laser by firing (every point is its own group).
    :param threads: The threads.
    :return: (<np.int64: M> positions, <np.int64: M> groups).
    """
    num_firings, num_lasers = valid.shape
    pieces = threads.pieces(valid.size, 65536)
    ks = (np.arange(pieces + 1) * num_firings) // pieces
    before = np.empty((num_firings, num_lasers), dtype=np.uint8 if num_lasers <= 256 else np.int64)
    per_firing = np.empty(num_firings, dtype=np.int64)
    per_row = np.zeros((pieces, num_lasers), dtype=np.int64)
    threads.map(lambda p: _row_prefix(valid, False, int(ks[p]), int(ks[p + 1]), before, per_firing, per_row[p]),
                list(range(pieces)))
    first = np.zeros(num_firings + 1, dtype=np.int64)
    np.cumsum(per_firing, out=first[1:])
    n = int(first[-1])
    out = np.empty(n, dtype=np.int64)
    if by_laser:
        start = np.zeros(num_lasers + 1, dtype=np.int64)
        np.cumsum(per_row.sum(axis=0)[row_order], out=start[1:])
        ps = _even_cuts(start, pieces)
        threads.map(lambda i: _laser_walk(valid, before, first, row_order, int(ps[i]), int(ps[i + 1]),
                                          int(start[ps[i]]), out), list(range(len(ps) - 1)))
        return out, np.arange(n, dtype=np.int64)
    groups = np.empty(n, dtype=np.int64)
    counts = threads.map(lambda p: _firing_walk(valid, before, first, row_order, keys, int(ks[p]), int(ks[p + 1]),
                                                out, groups), list(range(pieces)))
    offsets = np.r_[0, np.cumsum(counts)]
    if pieces > 1:
        threads.map(lambda p: _add(groups, int(first[ks[p]]), int(first[ks[p + 1]]), int(offsets[p])),
                    list(range(1, pieces)))
    return out, groups


# ---------------------------------------------------------------------------------------------------------------------
# The order in pieces.
# ---------------------------------------------------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _order_pieces(positions, size, min_size, max_pieces):
    """
    Cut the file into pieces of consecutive points whose canonical positions are consecutive too (in any order). From
    the start of a piece: the first cut after `size` points where this holds, or if there is none there, the last cut
    before it with at least min_size points (files that store blocks of points in another order: TruckScenes).
    :param positions: <np.int64: N>. The canonical position of every point of the file.
    :param size: The points of a piece the encoder aims at.
    :param min_size: The fewest points of a piece, unless there is no other cut.
    :param max_pieces: With more than 4 max_pieces pieces the whole file is one piece.
    :return: <np.int64: P + 1>. The first point of every piece, and N.
    """
    n = len(positions)
    bounds = [0]
    a = 0
    while a < n:
        lo, hi = positions[a], positions[a]
        b = a + 1
        last = -1                                   # The last possible cut with at least min_size points,
        shortest = -1                               # and the first with any number of points.
        while b < n:
            if hi - lo + 1 == b - a:
                if b - a >= size:
                    break
                if b - a >= min_size:
                    last = b
                if shortest < 0:
                    shortest = b
            elif b - a >= size and last > 0:
                b = last
                break
            lo = min(lo, positions[b])
            hi = max(hi, positions[b])
            b += 1
        if b == n and hi - lo + 1 != n - a:
            # The rest of the file is not one piece: cut where possible (one point always is).
            b = last if last > 0 else shortest
        bounds.append(b)
        a = b
    if len(bounds) > 4 * max_pieces:                # Too many small pieces: one piece.
        return np.array([0, n], dtype=np.int64)
    return np.array(bounds, dtype=np.int64)


def _encode_pieces(positions: np.ndarray, groups: Optional[np.ndarray]) -> tuple:
    """
    The order in pieces (the byte 2, see the module docstring).
    :param positions: <np.int64: N>. The canonical position of every point of the file.
    :param groups: <np.int64: N>. The tie group of every canonical position, or None.
    :return: (the bytes, the points of the largest piece).
    """
    from . import encode_streams
    n = len(positions)
    size = max(ORDER_PIECE, -(-n // MAX_ORDER_PIECES))
    bounds = _order_pieces(positions, size, MIN_ORDER_PIECE, MAX_ORDER_PIECES)
    head, streams = bytearray(b'\x02'), []
    put_varint(head, len(bounds) - 1)
    for a, b in zip(bounds[:-1], bounds[1:]):
        first = int(positions[a:b].min())
        local = positions[a:b] - first
        if np.array_equal(local, np.arange(b - a)):
            stream = b''
        else:
            g = np.zeros(1, dtype=np.int64) if groups is None else groups[first:first + b - a] - groups[first]
            # The bytes of kernels_decode.order_skips(), written by the faster coder of encode_streams.py.
            stream = encode_streams.order_stream(np.ascontiguousarray(local, dtype=np.int64),
                                               np.ascontiguousarray(g, dtype=np.int64), groups is not None).tobytes()
        put_varint(head, b - a)
        put_varint(head, first)
        put_varint(head, len(stream))
        streams.append(stream)
    return bytes(head) + b''.join(streams), int(np.diff(bounds).max())


def _encode_exceptions(positions: np.ndarray, groups: Optional[np.ndarray], min_run: int) -> Optional[tuple]:
    """
    The order with its far moves as exceptions (the byte 3). A run is a longest range of points of the file with
    consecutive canonical positions. The runs shorter than min_run points are the exceptions (TruckScenes stores a few
    short runs of points of every laser at the end of the file). They are coded as a list of runs (per run 3 varints:
    the points of the file since the run before, its points - 1, its first canonical position). The other points are
    coded in pieces (the byte 2) by their ranks among the canonical positions that are not in an exception, so the far
    moves do not prevent the cuts.
    :param positions: <np.int64: N>. The canonical position of every point of the file.
    :param groups: <np.int64: N>. The tie group of every canonical position, or None.
    :param min_run: The points of the shortest run that is not an exception.
    :return: (the bytes, the points of the largest piece), or None if there is no exception (or only exceptions).
    """
    n = len(positions)
    change = np.flatnonzero(np.diff(positions) != 1) + 1
    starts, ends = np.r_[0, change], np.r_[change, n]
    short = (ends - starts) < min_run
    if not short.any() or short.all():
        return None
    head = bytearray(b'\x03')
    put_varint(head, int(short.sum()))
    last = 0
    for a, b in zip(starts[short], ends[short]):
        put_varint(head, a - last)
        put_varint(head, b - a - 1)
        put_varint(head, positions[a])
        last = b
    exception = np.repeat(short, ends - starts)
    kept = np.ones(n, dtype=bool)
    kept[positions[exception]] = False
    rank_of = np.cumsum(kept) - 1
    rest, largest = _encode_pieces(rank_of[positions[~exception]], None if groups is None else groups[kept])
    return bytes(head) + rest, largest


def encode_positions(canon: np.ndarray, groups: Optional[np.ndarray]) -> bytes:
    """
    scan.encode_positions() in pieces: the order of the file as exceptions to a canonical order, one byte if they
    agree. The file is cut into pieces of consecutive points whose canonical positions are consecutive too (a piece
    of the file that is moved as a whole is fine). Every piece is coded by itself, as the order of its own points
    (kernels_decode.order_skips() with the tie groups of its positions), with its first canonical position. If a few
    points moved far keep the pieces large (at least EXCEPTIONS_PIECE points), the encoder also tries the far moves as
    a list (_encode_exceptions()) and keeps it if its largest piece is at most half as large and it costs at most
    EXCEPTIONS_MARGIN more.
    :param canon: <np.int64: N>. The indices of the points of the file in the canonical order.
    :param groups: <np.int64: N>. The tie group of every canonical position, or None.
    :return: The bytes.
    """
    n = len(canon)
    if np.array_equal(canon, np.arange(n)):
        return b'\x00'
    positions = np.empty(n, dtype=np.int64)
    positions[canon] = np.arange(n)
    best, largest = _encode_pieces(positions, groups)
    if largest >= EXCEPTIONS_PIECE:
        limit = len(best) * (1 + EXCEPTIONS_MARGIN) + 64
        runs = (16, 64, 256, 1024)
        fix = choices.fixed('exceptions', 'none')
        if fix is not None:
            runs = [r for r in runs if str(r) == fix]      # Fixed per lidar (choices.py): one try, or none.
        tried = [(_encode_exceptions(positions, groups, min_run), min_run) for min_run in runs]
        tried = [t + (str(min_run),) for t, min_run in tried
                 if t is not None and 2 * t[1] <= largest and len(t[0]) <= limit]
        took = 'none'
        if tried:
            best, largest, took = min(tried, key=lambda t: (t[1], len(t[0])))
        choices.record('exceptions', took)
    return best


def decode_positions(blob: bytes, n: int, groups: Optional[np.ndarray],
                     threads: Optional[Threads] = None) -> Optional[np.ndarray]:
    """
    The inverse of encode_positions() (and of scan.encode_positions()): the canonical position of every point of the
    file, or None if they agree. The pieces are decoded by the threads.
    :param blob: The coded order.
    :param n: The number of points.
    :param groups: <np.int64: N>. The tie group of every canonical position, or None.
    :param threads: The threads, or None for the calling thread only.
    :return: <np.int64: N>. The canonical position of every point of the file, or None.
    """
    if blob[:1] == b'\x03':
        return _decode_exceptions(blob, n, groups, threads)
    if blob[:1] != b'\x02':
        from .scan import decode_positions as decode_whole
        return decode_whole(blob, n, groups)
    from .entropy import dec_init
    count, pos = get_varint(blob, 1)
    sizes, firsts, lengths = [], [], []
    for _ in range(count):
        for values in (sizes, firsts, lengths):
            value, pos = get_varint(blob, pos)
            values.append(value)
    positions = np.empty(n, dtype=np.int64)
    starts = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    offsets = pos + np.r_[0, np.cumsum(lengths)].astype(np.int64)
    assert starts[-1] == n, 'The pieces of the order do not cover the points'

    def piece(i):
        a, b, first = int(starts[i]), int(starts[i + 1]), firsts[i]
        out = positions[a:b]
        data = np.frombuffer(blob[offsets[i]:offsets[i + 1]], dtype=np.uint8).copy()
        g = np.zeros(1, dtype=np.int64) if groups is None else \
            np.ascontiguousarray(groups[first:first + b - a] - groups[first])
        local = np.zeros(b - a, dtype=np.int64)
        decode_skips(local, g, groups is not None, dec_init(data), data)
        out[:] = local + first
    # The pieces that follow the canonical order in one pass, the others on the threads.
    plain = np.asarray(lengths) == 0
    if plain.any():
        shift = np.repeat(np.asarray(firsts, dtype=np.int64) - starts[:-1], sizes)
        np.add(np.arange(n, dtype=np.int64), shift, out=positions)
    coded = [i for i in range(count) if not plain[i]]
    work = [sizes[i] for i in coded]
    # Few points to decode: one thread (a task on a worker costs more than it saves).
    (threads if threads is not None and sum(work) >= 4 * ORDER_PIECE else Threads(1)).map(piece, coded, work)
    return positions


def _decode_exceptions(blob: bytes, n: int, groups: Optional[np.ndarray], threads: Optional[Threads]) -> np.ndarray:
    """ The inverse of _encode_exceptions(): the canonical position of every point of the file. """
    count, pos = get_varint(blob, 1)
    runs = np.empty((count, 3), dtype=np.int64)
    for r in range(count):
        for k in range(3):
            runs[r, k], pos = get_varint(blob, pos)
    lengths = runs[:, 1] + 1
    first = np.cumsum(runs[:, 0] + np.r_[0, lengths[:-1]])          # The first point of every run in the file.
    offset = np.arange(int(lengths.sum())) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    where = np.repeat(first, lengths) + offset
    canon = np.repeat(runs[:, 2], lengths) + offset
    kept_pos = _others(n, canon)                          # The canonical positions that are not exceptions.
    rest = decode_positions(blob[pos:], len(kept_pos), None if groups is None else groups[kept_pos], threads)
    positions = np.empty(n, dtype=np.int64)
    _fill_positions(where, canon, kept_pos, np.zeros(0, dtype=np.int64) if rest is None else rest, rest is not None,
                    positions)
    return positions


@njit(cache=True, nogil=True)
def _others(n, taken):
    """ :return: <np.int64>. The integers 0 to n - 1 that are not in taken, in order. """
    mark = np.zeros(n, np.uint8)
    for v in taken:
        mark[v] = 1
    out = np.empty(n - len(taken), np.int64)
    i = 0
    for v in range(n):
        if mark[v] == 0:
            out[i] = v
            i += 1
    return out


@njit(cache=True, nogil=True)
def _fill_positions(where, canon, kept_pos, rest, has_rest, positions):
    """ The positions of the exceptions (where: canon) and of the other points (kept_pos[rest], in the file order). """
    n = len(positions)
    mark = np.zeros(n, np.uint8)
    for w in where:
        mark[w] = 1
    r = 0
    for i in range(n):
        if mark[i] == 0:
            positions[i] = kept_pos[rest[r]] if has_rest else kept_pos[r]
            r += 1
    for e in range(len(where)):
        positions[where[e]] = canon[e]


@njit(cache=True, nogil=True)
def _bit_length(x):
    """ The number of bits of x >= 0. """
    n = 0
    while x > 0:
        x >>= 1
        n += 1
    return n


@njit(cache=True, nogil=True)
def _lowest_bit(x):
    """ The position of the lowest set bit of x (a np.uint64, not 0). """
    n = 0
    while (x & np.uint64(0xFF)) == np.uint64(0):
        x >>= np.uint64(8)
        n += 8
    while (x & np.uint64(1)) == np.uint64(0):
        x >>= np.uint64(1)
        n += 1
    return n


@njit(cache=True, nogil=True)
def decode_skips(positions, group, use_groups, state, buf):
    """
    The decoder of kernels_decode.order_skips() (the same stream, the same positions), faster where many points of the
    file are far from their canonical position (TruckScenes): the unwritten positions are bits of 64-bit words, with the
    count of every word and of every 64 words, so a skip jumps over whole words instead of walking over the positions.
    :param positions: <np.int64: N>. The canonical position of every point of the file, filled in.
    :param group: <np.int64: N>. The tie group of every canonical position (used if use_groups).
    :param use_groups: The contexts of scan.code_order_groups() (else those of scan.code_order()).
    :param state: The state of the range coder (dec_init()).
    :param buf: The input bytes.
    """
    n = len(positions)
    num_words = (n + 63) // 64
    free = np.zeros(num_words, dtype=np.uint64)           # A set bit: the position is not written yet.
    word_count = np.zeros(num_words, dtype=np.int64)
    super_count = np.zeros((num_words + 63) // 64, dtype=np.int64)
    for w in range(num_words):
        bits = min(64, n - 64 * w)
        free[w] = np.uint64(0xFFFFFFFFFFFFFFFF) if bits == 64 else (np.uint64(1) << np.uint64(bits)) - np.uint64(1)
        word_count[w] = bits
        super_count[w // 64] += bits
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
        # The first unwritten position.
        while first < n and ((free[first >> 6] >> np.uint64(first & 63)) & np.uint64(1)) == np.uint64(0):
            if free[first >> 6] == np.uint64(0):
                first = (first | 63) + 1
            else:
                first += 1
        if use_groups:
            ctx = min(left[group[first]], 17) - 1
        skip = dec_int(state, buf, probs, ctx, False)
        # The (skip + 1)-th unwritten position (all positions before first are written).
        rest = skip
        s = first >> 12
        while rest >= super_count[s]:
            rest -= super_count[s]
            s += 1
        w = max(s * 64, first >> 6)
        while rest >= word_count[w]:
            rest -= word_count[w]
            w += 1
        x = free[w]
        for _ in range(rest):
            x &= x - np.uint64(1)
        pos = w * 64 + _lowest_bit(x)
        positions[i] = pos
        free[w] &= ~(np.uint64(1) << np.uint64(pos & 63))
        word_count[w] -= 1
        super_count[w >> 6] -= 1
        if use_groups:
            left[group[pos]] -= 1
        else:
            ctx = min(_bit_length(skip), 7)
