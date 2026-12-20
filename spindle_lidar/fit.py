# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Make the configuration of a new lidar from a few of its sweeps, in one command. describe.inspect() finds out how the
files are stored, fit() fits the tables of the lidar on a few sweeps (the table sweeps), and setup() writes
<name>.json (to the current folder by default). There is no hand tuning: every choice is made by a fixed rule on the
files and the table sweeps.
A configuration made by fit is for a lidar we did not test, so check the results on your own sweeps.

describe.py writes the sections 'name', 'lidar', 'reader' (how to read the files, see readers.py), 'grid'
{'source'}, 'lidars', 'channels', 'extra' and 'fit' {'options'}. The options of the fit:
- table_sweeps: the number of sweeps the tables are fitted on. It is 3, or 6 for a fleet of cars with a calibration
  per log (Argoverse 2).
- vertical_offset: whether every laser gets a height above the origin (lasers that do not share one origin). 'auto':
  if it makes the robust spread of the elevation of the lasers at least 20% smaller on the table sweeps. Never with
  placeholders (raw nuScenes): they are the sensor position, which every laser shares.
- rank_rows: if the laser index is the rank of the elevation peak in a sweep (TruckScenes), the number of rows.
- layout: 'auto' (the order of the file is chosen by the fewest bits) or 'rows' (the file is stored laser by laser,
  in the order of the laser index, e.g. the range image of Waymo).
- lasers, laser_model_sweeps: for the reader option laser_index = 'firing_order' (View-of-Delft, ONCE), the number of
  lasers and the number of sweeps (offset 0.25) its laser model is fitted on (readers.fit_firing_order_model()).
- lasers_per_lidar: several lidars of one model in a file (Argoverse 2, ZOD's VLP-16).
- laser_count: the number of lasers, where it is known and the table sweeps miss many of them (the 200 rows of the
  range image of Waymo's short-range lidars, whose top and bottom rows rarely see anything). Every laser from 0 to
  laser_count - 1 then gets a table (fill_missing_lasers()).
- firing_pattern: for a file with placeholders (grid source 'placeholders', raw nuScenes), the laser indices of a
  firing in the order of the file. The grid, the order and the sensor position then come from the file.

fit_tables() then fits and chooses, in this order: the laser order by elevation and the vertical offsets, the
histogram of the intensity, the firing step (half the median step where more than 3% of the steps are half steps),
whether the firings follow the turn, the order of the file (the candidate with the fewest bits, or the firing sequence
where the files have times), the number of intensity levels, the sensor position (fitted to the points only if that is
smaller), the elevation wave (only if it is at least 0.25% smaller on table sweeps it was not fitted on) and the laser
tables (the direction model of every table sweep). fit() makes two more choices: the firings follow the turn only if
that also makes the table sweeps smaller at 4 cm (else they follow the file), and the configuration takes 8 intensity
levels (the encoder takes more per sweep where the rank correlation needs them, see codec.SweepCoder.encode()).

Usage:
    python -m spindle_lidar.fit <folders, files or glob patterns of the sweeps> --name <name>   # A new lidar.
    python -m spindle_lidar.fit <configuration file> [--out <file>]                             # Fit it again.
Fitting a configuration file again reads only the sections of describe.py from it and overwrites it (or writes --out).
A file with lidars of several models (ZOD) gives one configuration per model (<name>_p0, <name>_p1, ...) and the
configuration <name> of the whole file (the section 'parts').
"""

import argparse
import json
import os
import re
import sys
from typing import Optional

import numpy as np
from scipy.stats import rankdata

from . import choices
from . import codec as spindle
from . import readers
from . import scan
from .scan import LASER_LAYOUT_KEY, HistogramQuantizer, ScanCoder, SensorSetup, build_grid, scan_angle


def elevation_fit(sweeps: list, use_offset: bool) -> dict:
    """
    The elevation of every laser, and its height above the origin: z = h + rho tan(E) per laser, by least squares.
    :param sweeps: The sweeps, each a dict with 'points' <np.float32: N, 5>.
    :param use_offset: Whether to fit the height h, else h = 0.
    :return: {ring: (elevation in radians, height in meters, robust spread of the elevation in degrees)}.
    """
    pts = np.concatenate([s['points'] for s in sweeps]).astype(np.float64)
    out = {}
    for ring in np.unique(pts[:, 4]).astype(int):
        p = pts[pts[:, 4] == ring]
        rho = np.hypot(p[:, 0], p[:, 1])
        h = 0.0
        if use_offset and len(p) > 10:
            design = np.column_stack([np.ones(len(p)), rho])
            h = float(np.linalg.lstsq(design, p[:, 2], rcond=None)[0][0])
        el = np.arctan2(p[:, 2] - h, rho)
        out[ring] = (float(np.median(el)), h, float(np.degrees(np.subtract(*np.percentile(el, [75, 25]))) / 1.349))
    return out


def order_candidates(sweeps: list, rows_of: callable, num_lasers: int, divisor: int, sort_azimuth: bool) -> dict:
    """
    Candidate order keys of the lasers: firing by firing (the position of a laser within its firing), the firing times
    (a least-squares key that makes neighbours in the file neighbours in firing + key), and laser by laser (the rank of
    a laser by where its points are in the file).
    :param sweeps: The table sweeps.
    :param rows_of: The function from the laser index to the row.
    :param num_lasers: The number of lasers.
    :param divisor: The divisor of the firing step (see build_grid()).
    :param sort_azimuth: Whether the firings follow the turn instead of the file.
    :return: {name of the candidate: <np.float64: L> the order key of every row}.
    """
    pos_in_firing = [[] for _ in range(num_lasers)]
    file_pos = [[] for _ in range(num_lasers)]
    normal = np.zeros((num_lasers, num_lasers))
    rhs = np.zeros(num_lasers)
    for s in sweeps:
        rows = rows_of(s['points'][:, 4])
        firing, _ = build_grid(s['points'][:, :3].astype(np.float64), rows, s.get('column'), divisor, sort_azimuth)
        n = len(rows)
        for j in range(num_lasers):
            file_pos[j].extend((np.flatnonzero(rows == j) / n).tolist())
        # Position within a run of equal firings in the file.
        start = np.r_[0, np.flatnonzero(np.diff(firing) != 0) + 1]
        run = np.repeat(start, np.diff(np.r_[start, n]))
        rank = np.arange(n) - run
        for j in range(num_lasers):
            pos_in_firing[j].extend(rank[rows == j].tolist())
        # Least squares: firing + key grows by a small constant from one point to the next.
        eps = firing.max() / n
        a, b = rows[:-1], rows[1:]
        d = (firing[1:] - firing[:-1]).astype(np.float64)
        close = np.abs(d) <= 2
        for x, y, dk in zip(a[close], b[close], d[close]):
            # (key_y - key_x) = eps - dk
            normal[y, y] += 1
            normal[x, x] += 1
            normal[x, y] -= 1
            normal[y, x] -= 1
            rhs[y] += eps - dk
            rhs[x] -= eps - dk
    normal[0, 0] += 1e6        # Fix the key of the first laser at 0.
    time_key = np.linalg.solve(normal + 1e-9 * np.eye(num_lasers), rhs)
    # The firing times by iteration: the key of a laser is the median difference between its firing and the running
    # median of firing + key in the file, i.e. when in the file its points come.
    smooth_key = np.zeros(num_lasers)
    grids = [(rows_of(s['points'][:, 4]), build_grid(s['points'][:, :3].astype(np.float64), rows_of(s['points'][:, 4]),
                                                     s.get('column'), divisor, sort_azimuth)[0]) for s in sweeps]
    for _ in range(5):
        diffs = [[] for _ in range(num_lasers)]
        for rows, firing in grids:
            key = firing + smooth_key[rows]
            window = 255
            pad = np.pad(key, window // 2, mode='edge')
            running = np.median(np.lib.stride_tricks.sliding_window_view(pad, window), axis=1)
            for j in range(num_lasers):
                diffs[j].extend((running[rows == j] - firing[rows == j]).tolist())
        smooth_key = np.array([np.median(d) if d else 0.0 for d in diffs])
    # Within a time slot (equal firing + rounded key) the lasers come in a fixed order: add it as the fraction.
    smooth_key = np.round(smooth_key)
    slot_pos = [[] for _ in range(num_lasers)]
    for rows, firing in grids:
        key = firing + smooth_key[rows]
        start = np.r_[0, np.flatnonzero(np.diff(key) != 0) + 1]
        rank = np.arange(len(key)) - np.repeat(start, np.diff(np.r_[start, len(key)]))
        for j in range(num_lasers):
            slot_pos[j].extend(rank[rows == j].tolist())
    frac = np.array([np.mean(p) if p else 0.0 for p in slot_pos])
    smooth_key = smooth_key + np.argsort(np.argsort(frac + 1e-6 * np.arange(num_lasers))) / num_lasers
    firing_key = np.array([np.median(p) if p else 0 for p in pos_in_firing])
    firing_key = np.argsort(np.argsort(firing_key + 1e-6 * np.arange(num_lasers))) / num_lasers
    laser_rank = np.argsort(np.argsort([np.median(p) if p else 2 for p in file_pos]))
    return {'firing by firing': firing_key, 'firing times': time_key - time_key.min(),
            'firing times (running median)': smooth_key - smooth_key.min(),
            'laser by laser': laser_rank * LASER_LAYOUT_KEY}


def fit_sequence_key(sweeps: list, rows_of: callable, num_lasers: int) -> tuple:
    """
    The firing sequence of the sensor from the times of measurement of the table sweeps (ZOD, Argoverse 2). The codec
    itself never gets the times. Two ways:
    - By phase, where the sensor fires at a fixed period (Argoverse 2: 55.296 us): the period (the usual time between
      two points of a laser), the phase of every laser in it, the cycle cut at the largest gap between the phases, and
      lasers that fire at the same time (within 1% of the period) in one slot.
    - By the groups of equal times, where the period varies (ZOD: 53 to 65 us): lasers that usually share a time form a
      slot, the slots follow each other in the most frequent order, and the cycle starts at the slot of laser 0.
    The first is used where the phases of the lasers are stable (mean resultant length above 0.9).
    :param sweeps: The table sweeps, each with the field 'time'.
    :param rows_of: The function from the laser index to the row.
    :param num_lasers: The number of lasers L.
    :return: (<np.float64: L> the position of every row in the firing sequence between 0 and 1, the way).
    """
    steps = []
    for s in sweeps:
        rows, t = rows_of(s['points'][:, 4]), s['time'].astype(np.float64)
        d = np.concatenate([np.diff(t[rows == j]) for j in range(num_lasers) if (rows == j).sum() > 1])
        usual = np.median(d[d > 0])
        steps.append(d[(d > 0.9 * usual) & (d < 1.1 * usual)])
    period = float(np.mean(np.concatenate(steps)))
    phases, lengths = [], []
    for s in sweeps:
        rows, t = rows_of(s['points'][:, 4]), s['time'].astype(np.float64)
        z = [np.exp(2j * np.pi * (t[rows == j] % period) / period).mean() if (rows == j).any() else np.nan
             for j in range(num_lasers)]
        phases.append(np.angle(z))
        lengths.extend(np.abs(z))
    if np.nanmedian(lengths) > 0.9:
        ref = phases[0]
        aligned = []
        for p in phases:    # Every sweep starts at another time: align its phases with those of the first sweep.
            shift = np.nanmedian(np.angle(np.exp(1j * (p - ref))))
            aligned.append(np.angle(np.exp(1j * (p - shift))))
        a = np.array(aligned)
        phase = np.arctan2(np.nanmean(np.sin(a), axis=0), np.nanmean(np.cos(a), axis=0)) % (2 * np.pi)
        phase = np.nan_to_num(phase) / (2 * np.pi)
        order = np.argsort(phase)
        gaps = np.diff(np.r_[phase[order], phase[order[0]] + 1])
        start = phase[order[(np.argmax(gaps) + 1) % num_lasers]]
        key = (phase - start) % 1.0
        order = np.argsort(key)
        slot = np.r_[0, np.cumsum(np.diff(key[order]) > 0.01)]
        out = np.zeros(num_lasers)
        for g in np.unique(slot):
            out[order[slot == g]] = key[order[slot == g]].mean()
        return out, 'phase'

    # By the groups of equal times.
    together = np.zeros((num_lasers, num_lasers))
    runs = []
    for s in sweeps:
        rows, t = rows_of(s['points'][:, 4]), s['time']
        bounds = np.r_[0, np.flatnonzero(np.diff(t) != 0) + 1, len(t)]
        for a0, b0 in zip(bounds[:-1], bounds[1:]):
            together[np.ix_(rows[a0:b0], rows[a0:b0])] += 1
        runs.append(rows[bounds[:-1]])
    np.fill_diagonal(together, 0)
    slot = np.arange(num_lasers)
    for j in range(num_lasers):          # Join every laser with the lasers it usually shares a time with.
        if together[j].max() > 0:
            for m in np.flatnonzero(together[j] > 0.5 * together[j].max()):
                old, new = max(slot[j], slot[m]), min(slot[j], slot[m])
                slot[slot == old] = new
    labels = {v: i for i, v in enumerate(np.unique(slot))}
    slot = np.array([labels[v] for v in slot])
    count = len(labels)
    follow = np.zeros((count, count))
    for first in runs:
        np.add.at(follow, (slot[first[:-1]], slot[first[1:]]), 1)
    np.fill_diagonal(follow, 0)
    sequence = [int(slot[0])]
    while len(sequence) < count:
        nxt = int(np.argmax(follow[sequence[-1]]))
        if follow[sequence[-1], nxt] == 0 or nxt in sequence:
            nxt = next(g for g in range(count) if g not in sequence)
        sequence.append(nxt)
    rank = np.zeros(count)
    rank[sequence] = np.arange(count) / count
    return rank[slot], 'groups of equal times'


def without_placeholders(sweeps: list) -> list:
    """
    The sweeps without the points within 1 m of the origin: the missing returns of a file with placeholders.
    :param sweeps: The sweeps.
    :return: The sweeps without these points.
    """
    return [dict(s, points=s['points'][np.linalg.norm(s['points'][:, :3], axis=1) >= 1.0]) for s in sweeps]


def fill_missing_lasers(fit: dict, laser_count: int = 0) -> list:
    """
    Adds the lasers that the table sweeps do not show (a laser that sees only the truck it is mounted on has no point in
    some sweeps), so that a later sweep with them is not stored as it is. Only if the elevation follows the laser index
    (Ouster, Hesai; a rank correlation of at least 0.9, as the elevations of a lidar whose pose is fitted to the points
    are noisy): a missing laser gets the elevation and the offset interpolated between its neighbours. The lasers
    run from the lowest seen to the highest seen, or from 0 to the usual count of lasers (32, 64, 128) if the
    highest seen is close below it.
    :param fit: {laser index: (elevation, vertical offset, spread)}, changed in place.
    :param laser_count: The number of lasers if it is known (the fit option laser_count), else 0. The lasers then run
                        from 0 to laser_count - 1, however many of them the table sweeps miss.
    :return: The laser indices that were added.
    """
    seen = np.array(sorted(fit), dtype=np.int64)
    if len(seen) < 8:
        return []
    elev = np.array([fit[r][0] for r in seen])
    step = np.diff(elev)
    # With a known number of lasers every laser needs a table (a laser without one makes a sweep fall back), so the
    # elevation need not follow the laser index then.
    if not laser_count and abs(np.corrcoef(rankdata(seen), rankdata(elev))[0, 1]) < 0.9:
        return []
    top = int(seen.max()) + 1
    for count in (32, 64, 128):
        if 0.9 * count <= top <= count:
            top = count
    full = np.arange(0 if top in (32, 64, 128) else int(seen.min()), top)
    if laser_count:
        full = np.arange(laser_count)
    missing = np.setdiff1d(full, seen)
    if len(missing) == 0 or (len(missing) > 0.25 * len(full) and not laser_count):
        return []
    offset = np.array([fit[r][1] for r in seen])
    # Beyond the lasers seen, the elevation goes on with the median step between neighbouring lasers.
    per_index = float(np.median(step / np.diff(seen)))
    for r in missing:
        if r < seen[0]:
            e = elev[0] + (r - seen[0]) * per_index
        elif r > seen[-1]:
            e = elev[-1] + (r - seen[-1]) * per_index
        else:
            e = float(np.interp(r, seen, elev))
        fit[int(r)] = (float(e), float(np.interp(r, seen, offset)), 0.0)
    return [int(r) for r in missing]


def fit_tables(dataset: str, sweeps: list, use_offset: bool, rank_rows: int = 0,
               firing_pattern: list = None, sort_azimuth: Optional[bool] = None, laser_count: int = 0) -> tuple:
    """
    Fit the tables of a dataset on a few sweeps, see SensorSetup.
    :param dataset: The name of the dataset.
    :param sweeps: The sweeps of the tables.
    :param use_offset: Whether every laser gets a vertical offset.
    :param rank_rows: If the laser index is the rank of the elevation peak within the sweep (TruckScenes), the number of
                      rows: row = laser index. The same index can then be another laser in another sweep.
    :param firing_pattern: For a file with placeholders (raw nuScenes: every firing has a point of every laser, and a
                           missing return is at the sensor position), the laser indices of a firing in the order of the
                           file.
                           The rows are then the lasers in this order (the decoder writes the grid cell by cell), the
                           grid and the order come from the file, and the sensor position from the placeholders.
    :param sort_azimuth: Whether the firings follow the turn instead of the file. None: by the rule below.
    :param laser_count: The number of lasers if it is known (the fit option laser_count), see fill_missing_lasers().
    :return: (the setup, a dict with what was chosen and why).
    """
    info = {}
    placeholders = firing_pattern is not None
    if placeholders:
        # The placeholders of a firing are one point, the sensor position, which every laser shares. With a height per
        # laser the encoder would see them as returns at that height, and the decoded grid would lose them: every
        # sweep would be stored as it is.
        use_offset = False
    fit_sweeps = without_placeholders(sweeps) if placeholders else sweeps
    fit = elevation_fit(fit_sweeps, use_offset)
    if use_offset:
        plain = elevation_fit(fit_sweeps, False)
        info['elevation_spread_deg'] = {'without offset': float(np.median([v[2] for v in plain.values()])),
                                        'with offset': float(np.median([v[2] for v in fit.values()]))}
    else:
        info['elevation_spread_deg'] = {'without offset': float(np.median([v[2] for v in fit.values()]))}
    if not placeholders and not rank_rows:
        added = fill_missing_lasers(fit, laser_count)
        if added:
            info['lasers_not_in_table_sweeps'] = added
    rings = np.array(sorted(fit, key=lambda r: fit[r][0]), dtype=np.int64)
    if placeholders:
        rings = np.array(firing_pattern, dtype=np.int64)
    if rank_rows:
        rings = np.arange(rank_rows)
        fit = {r: fit.get(r, (0.0, 0.0, 0.0)) for r in rings}
    num_lasers = len(rings)
    row_of = {int(r): j for j, r in enumerate(rings)}
    rows_of = lambda ring: np.array([row_of[int(r)] for r in ring], dtype=np.int64)   # noqa: E731
    offset = np.array([fit[r][1] for r in rings])
    hist = np.zeros(256)
    for s in sweeps:
        hist += np.bincount(np.clip(np.round(s['points'][:, 3]), 0, 255).astype(np.int64), minlength=256)
    setup = SensorSetup(dataset, rings, np.zeros((0, 2 * num_lasers), dtype=np.int64),
                        np.arange(num_lasers) / num_lasers, hist, offset)
    if placeholders:
        setup.placeholders = True
        info['grid'] = 'placeholders: {} points per firing in the order of the file'.format(num_lasers)
        info['layout'] = 'the grid of the file'
        _fit_rest(setup, sweeps, hist, info, fit_motion=False)
        return setup, info

    # The firing step: half the median step if many steps of a laser are half a step (KITTI).
    ratios = []
    for s in sweeps:
        rows = rows_of(s['points'][:, 4])
        if s.get('column') is not None:
            continue
        u = scan_angle(s['points'][:, :3].astype(np.float64), rows)
        for j in range(num_lasers):
            d = np.diff(u[rows == j])
            if len(d) > 10:
                ratios.append(d / np.median(d[d > 0]))
    half = float(np.mean((np.concatenate(ratios) > 0.4) & (np.concatenate(ratios) < 0.6))) if ratios else 0.0
    setup.grid_divisor = 2 if half > 0.03 else 1
    info['half_steps'] = half
    # The firings follow the turn instead of the file where more than 1% of the steps of a laser go against the turn.
    back = float(np.mean(np.concatenate(ratios) < 0)) if ratios else 0.0
    setup.sort_azimuth = back > 0.01 if sort_azimuth is None else bool(sort_azimuth)
    info['steps_against_turn'] = back
    info['sort_azimuth'] = setup.sort_azimuth
    info['grid_divisor'] = setup.grid_divisor

    # The order key with the fewest bits on these sweeps.
    order_bits = {}
    best = None
    for name, key in order_candidates(sweeps, rows_of, num_lasers, setup.grid_divisor, setup.sort_azimuth).items():
        setup.order_key = key
        codec = ScanCoder(setup, 0.08)
        bits = sum(8 * len(codec._encode_order(*_grid(s, rows_of, setup))) for s in sweeps)
        order_bits[name] = bits / sum(len(s['points']) for s in sweeps)
        if best is None or order_bits[name] < order_bits[best[0]]:
            best = (name, key)
    setup.order_key = best[1]
    # The order by the decoded azimuth, measured with the whole codec at 8 cm.
    setup.order_mode = 'azimuth'
    bits, points = 0, 0
    for s in sweeps:
        codec = ScanCoder(setup, 0.08)
        codec.encode(s['points'], s.get('column'))
        bits += 8 * codec.last_sizes['order']
        points += len(s['points'])
    order_bits['by the decoded azimuth'] = bits / points
    if order_bits['by the decoded azimuth'] < order_bits[best[0]]:
        best = ('by the decoded azimuth', best[1])
    else:
        setup.order_mode = 'key'
    # The firing sequence of the sensor, where the table sweeps have the times of measurement.
    if all('time' in s for s in sweeps):
        mode, key = setup.order_mode, setup.order_key
        setup.order_mode = 'sequence'
        setup.order_key, info['firing_sequence_fit'] = fit_sequence_key(sweeps, rows_of, num_lasers)
        bits = 0
        for s in sweeps:
            codec = ScanCoder(setup, 0.08)
            codec.encode(s['points'], s.get('column'))
            bits += 8 * codec.last_sizes['order']
        order_bits['firing sequence'] = bits / points
        info['firing_slots'] = int(len(np.unique(setup.order_key)))
        if order_bits['firing sequence'] < order_bits[best[0]]:
            best = ('firing sequence', setup.order_key)
        else:
            setup.order_mode, setup.order_key = mode, key
    info['order_bits_per_point'] = order_bits
    info['layout'] = best[0]
    _fit_rest(setup, sweeps, hist, info, fit_motion=True)
    return setup, info


def _fit_rest(setup: SensorSetup, sweeps: list, hist: np.ndarray, info: dict, fit_motion: bool) -> None:
    """
    The steps of fit_tables() after the grid and the order: the intensity levels, the sensor position, the elevation
    wave and the laser tables. They are set in the setup, and what was chosen in info.
    :param setup: The setup with the grid and the order.
    :param sweeps: The table sweeps.
    :param hist: <np.float64: 256>. The histogram of the intensity.
    :param info: What was chosen and why, extended here.
    :param fit_motion: Whether to try the sensor position fitted to the points (not with placeholders, which hold it).
    """
    num_lasers = setup.num_lasers
    # The number of intensity levels: 8, or 16 if 8 do not keep the ranking.
    rho = {}
    for levels in (8, 16):
        q = HistogramQuantizer(hist, levels)
        rho[levels] = float(np.mean([intensity_rank_correlation(s['points'], np.column_stack(
            [s['points'][:, :3], q.values(q.indices(s['points'][:, 3])), s['points'][:, 4]]))[0] for s in sweeps]))
    setup.intensity_levels = 8 if rho[8] >= 0.99 else 16
    info['intensity_rho_on_table_sweeps'] = rho

    # The sensor position fitted to the points (motion compensation), if it makes the payload smaller at 4 cm.
    sizes = {}
    for motion in ((False, True) if fit_motion else (False,)):
        setup.fit_motion = motion
        sizes[motion] = sum(len(ScanCoder(setup, 0.04).encode(s['points'], s.get('column'))) for s in sweeps)
    setup.fit_motion = fit_motion and sizes[True] < sizes[False]
    info['fit_motion'] = setup.fit_motion
    info['fit_motion_bytes'] = {'off': sizes[False], 'on': sizes.get(True)}

    # The elevation wave of every laser (4 numbers per laser), if it makes the payload at 4 cm at least 0.25% smaller.
    # A smaller gain does not carry over to other sweeps. With several table sweeps the gain is measured on files the
    # wave was not fitted on (leave one file out): a wave measured on the files it was fitted on can look smaller there
    # and still make other sweeps larger.
    design, target = [], []
    for s in sweeps:
        codec = ScanCoder(setup, 0.04)
        codec.encode(s['points'], s.get('column'))
        az, el, az_pred, el_pred, valid = codec.last_angles
        design.append([]), target.append([])
        for j in range(num_lasers):
            a = az_pred[valid[:, j], j]
            design[-1].append(np.column_stack([np.ones_like(a), np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)]))
            target[-1].append((el - el_pred)[valid[:, j], j])
    wave = fit_wave(design, target, range(len(sweeps)), num_lasers)
    sizes = {}
    setup.elevation_wave = None
    sizes['off'] = sum(len(ScanCoder(setup, 0.04).encode(s['points'], s.get('column'))) for s in sweeps)
    sizes['on'] = 0
    # The lidars of one file (split by split_lidars(): '<file>#<lidar>') see one scene, so they are left out together.
    group = [str(s.get('name', k)).split('#')[0] for k, s in enumerate(sweeps)]
    for k, s in enumerate(sweeps):
        others = [i for i in range(len(sweeps)) if group[i] != group[k]]
        setup.elevation_wave = fit_wave(design, target, others, num_lasers) if others else wave
        sizes['on'] += len(ScanCoder(setup, 0.04).encode(s['points'], s.get('column')))
    setup.elevation_wave = wave if sizes['on'] < 0.9975 * sizes['off'] else None    # At least 0.25% smaller.
    info['elevation_wave'] = setup.elevation_wave is not None
    info['elevation_wave_bytes'] = sizes
    info['elevation_wave_measured'] = 'leave one file out' if len(set(group)) > 1 else 'on the file it was fitted on'

    # The laser tables: the direction model of every sweep.
    tables = []
    for s in sweeps:
        codec = ScanCoder(setup, 0.08)
        codec.encode(s['points'], s.get('column'))
        tables.append(np.concatenate([codec.last_model.q_elev, codec.last_model.q_offset]))
    setup.laser_tables = np.array(tables, dtype=np.int64)
    info['lasers'] = num_lasers


def fit_wave(design: list, target: list, use, num_lasers: int) -> np.ndarray:
    """
    The elevation wave of every laser: the elevation residual as a function of the azimuth (cos, sin, cos 2, sin 2),
    fitted robustly on some sweeps.
    :param design: Per sweep, per laser: <N, 5> the regressors (1, cos, sin, cos 2a, sin 2a).
    :param target: Per sweep, per laser: <N> the elevation residuals.
    :param use: The sweeps to fit on.
    :param num_lasers: The number of lasers.
    :return: <np.float64: L, 4>. The wave of every laser.
    """
    wave = np.zeros((num_lasers, 4))
    use = list(use)
    for j in range(num_lasers):
        x = np.concatenate([design[k][j] for k in use])
        y = np.concatenate([target[k][j] for k in use])
        if len(y) > 100:
            coef = np.linalg.lstsq(x, y, rcond=None)[0]
            for _ in range(2):          # Robust: refit without the largest residuals.
                keep = np.abs(y - x @ coef) < 3 * np.median(np.abs(y - x @ coef)) + 1e-9
                coef = np.linalg.lstsq(x[keep], y[keep], rcond=None)[0]
            wave[j] = coef[1:]
    return wave


def _grid(sweep: dict, rows_of: callable, setup: SensorSetup) -> tuple:
    """
    The firing and the row of every point of a sweep.
    :param sweep: The sweep.
    :param rows_of: The function from the laser index to the row.
    :param setup: The setup with the grid divisor and whether the firings follow the turn.
    :return: (<np.int64: N> the firing, <np.int64: N> the row).
    """
    rows = rows_of(sweep['points'][:, 4])
    firing, _ = build_grid(sweep['points'][:, :3].astype(np.float64), rows, sweep.get('column'), setup.grid_divisor,
                           setup.sort_azimuth)
    return firing, rows


def intensity_rank_correlation(orig: np.ndarray, dec: np.ndarray) -> tuple:
    """
    The Spearman rank correlation of the intensity of every original point and its decoded point.
    :param orig: <np.float32: N, 5>. The original points.
    :param dec: <np.float32: M, 5>. The decoded points.
    :return: (The correlation, the share of the points that were compared: 1, or 0 if the numbers of points differ).
    """
    if len(dec) != len(orig) or len(orig) < 2:
        return 0.0, 0.0
    a, b = rankdata(orig[:, 3]), rankdata(dec[:, 3])
    if a.std() == 0 or b.std() == 0:
        return (1.0 if np.array_equal(a, b) else 0.0), 1.0
    return float(np.corrcoef(a, b)[0, 1]), 1.0


def check_sweep(orig: np.ndarray, dec: np.ndarray, tol: float) -> dict:
    """
    Check the rules of Spindle point by point: the same number of points, the same laser, and the largest error.
    :param orig: <np.float32: N, 5>. The original points.
    :param dec: <np.float32: M, 5>. The decoded points.
    :param tol: The bound of the error in meters (the caller compares it with 'max_err').
    :return: {'same_count', 'max_err', 'ring_exact', 'rho'}.
    """
    if len(orig) != len(dec):
        return {'same_count': False, 'max_err': float('inf'), 'ring_exact': False, 'rho': 0.0}
    err = np.linalg.norm(dec[:, :3].astype(np.float64) - orig[:, :3].astype(np.float64), axis=1)
    return {'same_count': True, 'max_err': float(err.max()), 'ring_exact': bool(np.array_equal(orig[:, 4], dec[:, 4])),
            'rho': intensity_rank_correlation(orig, dec)[0]}


def split_lidars(sweep: dict, num_lasers: int) -> list:
    """
    The sweeps of every lidar of a car in its own frame (as MultiLidarCoder codes them): lidar i has the laser indices
    i L to (i + 1) L - 1, and its laser index becomes 0 to L - 1.
    :param sweep: The sweep with the poses of its lidars ('lidars': [(rotation, translation)]).
    :param num_lasers: The number of lasers L of one lidar.
    :return: The sweep of every lidar, named '<file>#<lidar>'.
    """
    out = []
    ring = sweep['points'][:, 4].astype(np.int64)
    for i, (rot, trans) in enumerate(sweep['lidars']):
        m = ring // num_lasers == i
        local = sweep['points'][m].copy()
        local[:, :3] = ((sweep['points'][m, :3].astype(np.float64) - trans) @ rot).astype(np.float32)
        local[:, 4] = ring[m] - i * num_lasers
        s = {'name': '{}#{}'.format(sweep['name'], i), 'points': local}
        if 'time' in sweep:
            s['time'] = sweep['time'][m]
        out.append(s)
    return out


def table_sweeps(seed: dict) -> list:
    """
    The table sweeps of a seed: picked with offset 0.0, read, and split per lidar.
    :param seed: The sections of describe.inspect().
    :return: (the table sweeps, their file names).
    """
    options = seed.get('fit', {}).get('options', {})
    reader = seed['reader']
    names = seed.get('fit', {}).get('table_sweeps') or readers.pick(reader, options.get('table_sweeps', 3), 0.0)
    sweeps = [s for s in (readers.read(reader, n) for n in names) if s is not None]
    if seed['grid'].get('repeated_firings', False):
        # Every firing once, as the codec codes it.
        num_lasers = len(reader['laser_model']['elevation'])
        for s in sweeps:
            index = readers.unique_firings(s['points'], num_lasers)[0]
            s['points'], s['column'] = s['points'][index], s['column'][index]
    if seed.get('lidars', 1) > 1:
        sweeps = [x for s in sweeps for x in split_lidars(s, options['lasers_per_lidar'])]
    if seed['grid']['source'] != 'column':
        sweeps = [{k: v for k, v in s.items() if k != 'column'} for s in sweeps]
    return sweeps, names


def fit(seed: dict) -> spindle.LidarConfig:
    """
    Fit the tables of a lidar.
    :param seed: The sections of describe.inspect() (or a configuration: only those sections are read).
    :return: The configuration.
    """
    options = seed.get('fit', {}).get('options', {})
    reader = seed['reader']
    if reader.get('laser_index') == 'firing_order' and 'laser_model' not in reader:
        # The laser model of the reader, from the firings with a point of every laser of other sweeps.
        model_sweeps = readers.pick(reader, options.get('laser_model_sweeps', 20), 0.25)
        reader['laser_model'] = readers.fit_firing_order_model(reader, model_sweeps, options['lasers'])
        reader['laser_model']['sweeps'] = [os.path.relpath(n, readers.root_of(reader)) for n in model_sweeps]
    sweeps, names = table_sweeps(seed)
    pattern = options.get('firing_pattern') if seed['grid']['source'] == 'placeholders' else None
    auto = None
    if pattern is not None and options.get('vertical_offset'):
        # A grid with placeholders: the lasers share the sensor position, no height per laser (see fit_tables()).
        options = dict(options, vertical_offset=False)
        auto = {'rule': 'none with placeholders: they are the sensor position, which every laser shares'}
    elif options.get('vertical_offset') == 'auto':
        # A height per laser if it makes the robust spread of the elevation at least 20% smaller.
        fit_sweeps = without_placeholders(sweeps) if pattern is not None else sweeps
        without = float(np.median([v[2] for v in elevation_fit(fit_sweeps, False).values()]))
        with_offset = float(np.median([v[2] for v in elevation_fit(fit_sweeps, True).values()]))
        options = dict(options, vertical_offset=bool(with_offset < 0.8 * without))
        auto = {'without offset': without, 'with offset': with_offset, 'rule': 'offsets if 20% smaller'}
    laser_count = int(options.get('laser_count', 0))
    setup, info = fit_tables(seed['name'], sweeps, bool(options.get('vertical_offset', False)),
                                      int(options.get('rank_rows', 0)), pattern, laser_count=laser_count)
    if info.get('sort_azimuth'):
        # The firings follow the turn (more than 1% of the steps go against it) only if that makes the table sweeps
        # smaller at 4 cm. Else the firings follow the file, and the steps back cost a little geometry instead
        # (on KITTI, following the turn costs more in the order exceptions).
        other, other_info = fit_tables(seed['name'], sweeps, bool(options.get('vertical_offset', False)),
                                                int(options.get('rank_rows', 0)), pattern, sort_azimuth=False,
                                                laser_count=laser_count)
        sizes = {'on': table_bytes(setup, seed, sweeps), 'off': table_bytes(other, seed, sweeps)}
        if sizes['off'] <= sizes['on']:
            setup, info = other, other_info
        info['sort_azimuth_bytes'] = sizes
    if not setup.placeholders:
        # The fewest intensity levels: the encoder takes more per sweep where the rank correlation needs them
        # (codec.SweepCoder.encode()). The choice of 8 or 16 on the table sweeps depends on which sweeps they are, so
        # it is only kept as information.
        info['intensity_levels'] = '{} (fit), 8 in the configuration: the encoder chooses per sweep'.format(
            setup.intensity_levels)
        setup.intensity_levels = 8
    if auto:
        info['vertical_offset_auto'] = auto
    if options.get('layout', 'auto') == 'rows':
        # The file is stored laser by laser in the order of the laser index.
        setup.order_mode = 'key'
        setup.order_key = setup.ring_of_row.astype(np.float64) * scan.LASER_LAYOUT_KEY
        info['layout'] = 'laser by laser, in the order of the laser index (option layout = rows)'
    source = seed['grid']['source']
    if setup.order_mode == 'sequence':
        source = 'sequence'
    info = json.loads(json.dumps(info, default=float))
    fit_info = {'options': options, 'table_sweeps': names, 'choices': info}
    if 'inspect' in seed.get('fit', {}):
        fit_info['inspect'] = seed['fit']['inspect']
    config = spindle.LidarConfig.from_setup(setup, dict(seed, grid_source=source, fit=fit_info))
    if setup.order_mode == 'azimuth' and int(seed.get('lidars', 1)) == 1 and not decodes(config, sweeps):
        # A safety check (the order by the azimuth can break the rules, e.g. on raw nuScenes files, see
        # scan.azimuth_order()): if a table sweep does not decode within the rules, the best order key instead.
        setup.order_mode = 'key'
        info['layout'] = 'the best order key (the order by the azimuth broke a rule on the table sweeps)'
        config = spindle.LidarConfig.from_setup(setup, dict(seed, grid_source=source, fit=fit_info))
    config.data['fast'] = {'choices': fast_choices(config, sweeps)}
    return config


def fast_choices(config: spindle.LidarConfig, sweeps: list, tol: float = 0.02) -> dict:
    """
    The choices of spindle-fast (choices.py): every site takes the option that made the table sweeps the smallest in the
    full search, or the option it took most often where the search did not measure the others.
    :param config: The configuration.
    :param sweeps: The table sweeps.
    :param tol: The bound of the error in meters.
    :return: {site: option}.
    """
    sizes, counts = {}, {}
    for s in sweeps:
        choices.LOG.clear()
        try:
            spindle.SpindleCodec(config, tol, s.get('lidars')).encode(s['points'], s.get('column'), s.get('extra'))
        except Exception:  # noqa: BLE001  (a sweep the encoder cannot code adds no choices)
            continue
        for site, entry in choices.LOG.items():
            counts.setdefault(site, {})
            counts[site][entry['took']] = counts[site].get(entry['took'], 0) + 1
            for option, size in (entry['sizes'] or {}).items():
                sizes.setdefault(site, {})
                sizes[site][option] = sizes[site].get(option, 0.0) + size
    table = {}
    for site, taken in sorted(counts.items()):
        measured = sizes.get(site, {})
        if measured and len(measured) > 1:
            table[site] = min(measured, key=lambda o: (measured[o], o))
        else:
            table[site] = max(taken, key=lambda o: (taken[o], o))
    return table


def table_bytes(setup: scan.SensorSetup, seed: dict, sweeps: list, tol: float = 0.04) -> int:
    """
    The size of the table sweeps (split per lidar, see table_sweeps()) with Spindle at 4 cm under a fitted setup.
    :param setup: The fitted setup.
    :param seed: The sections of describe.inspect().
    :param sweeps: The table sweeps.
    :param tol: The bound of the error in meters.
    :return: The bytes.
    """
    source = 'sequence' if setup.order_mode == 'sequence' else seed['grid']['source']
    config = spindle.LidarConfig.from_setup(setup, dict(seed, grid_source=source, lidars=1, extra={},
                                                       channels=spindle.CORE_CHANNELS))
    return sum(len(spindle.SpindleCodec(config, tol).encode(s['points'], s.get('column'))) for s in sweeps)


def decodes(config: spindle.LidarConfig, sweeps: list, tol: float = 0.04) -> bool:
    """
    Whether every sweep decodes within the rules: the same points in the same order, within the bound, same laser.
    :param config: The configuration.
    :param sweeps: The sweeps.
    :param tol: The bound of the error in meters.
    :return: Whether every sweep decodes within the rules.
    """
    for s in sweeps:
        payload = spindle.SpindleCodec(config, tol).encode(s['points'], s.get('column'), s.get('extra'))
        check = check_sweep(s['points'], spindle.SpindleCodec(config, tol).decode(payload), tol)
        if not (check['same_count'] and check['ring_exact'] and check['max_err'] <= tol):
            return False
    return True


def setup(inputs: list, name: str, out_dir: str = '.', dataset: str = '', one_lidar: bool = False,
          options: dict = None) -> list:
    """
    Inspect the files of a new lidar, fit its tables and write its configuration(s).
    :param inputs: Folders, files or glob patterns of the sweeps.
    :param name: The name of the configuration.
    :param out_dir: The folder to write it to.
    :param dataset: The name of the dataset (for information).
    :param one_lidar: The files hold one lidar, see describe.inspect().
    :param options: Fit options to add to those of describe.inspect() (e.g. laser_count).
    :return: The paths written.
    """
    from . import api, describe
    api.check_name(name)             # Before the fit: the name goes into every file that the configuration codes.
    found = describe.inspect(inputs, name, one_lidar)
    written = []
    os.makedirs(out_dir, exist_ok=True)
    for seed in found['seeds']:
        if dataset:
            seed['datasets'] = [dataset]
        if options:
            seed.setdefault('fit', {})['options'] = dict(seed['fit'].get('options', {}), **options)
        path = os.path.join(out_dir, seed['name'] + '.json')
        fit(seed).save(path)
        written.append(path)
    if found['parts']:
        parts = dict(found['parts'], format_version=spindle.FORMAT_VERSION)
        if dataset:
            parts['datasets'] = [dataset]
        path = os.path.join(out_dir, name + '.json')
        spindle.LidarConfig(parts).save(path)
        written.append(path)
    return written


def default_name(first_input: str) -> str:
    """
    The name of a configuration that has none: the last folder of the first input without wildcards (the folder of a
    file, the current folder for '.' or a file name alone), in characters that a name may have.
    :param first_input: A folder, file or glob pattern of the sweeps.
    :return: The name.
    """
    folder = first_input
    while any(c in folder for c in '*?['):
        folder = os.path.dirname(folder)
    folder = os.path.abspath(folder)
    if os.path.isfile(folder):
        folder = os.path.dirname(folder)
    name = re.sub(r'[^A-Za-z0-9_.-]+', '_', os.path.basename(folder).lower()).strip('._')
    return name or 'my_lidar'


def main() -> None:
    """ Make the configuration of a new lidar, or fit a configuration file again (see the module docstring). """
    parser = argparse.ArgumentParser(description='Make the configuration of a lidar for Spindle.')
    parser.add_argument('inputs', nargs='*', help='Folders, files or glob patterns of the sweeps (a new lidar), or one '
                                                  'configuration file to fit again.')
    parser.add_argument('--name', default=None, help='The name of the configuration (default: the last folder name).')
    parser.add_argument('--dataset', default='', help='The name of the dataset (for information).')
    parser.add_argument('--out', default=None, help='Where to write: a folder for a new lidar (default: the current '
                                                    'folder), a file when fitting a configuration again.')
    args = parser.parse_args()
    if not args.inputs:
        parser.error('give the folders, files or glob patterns of the sweeps')
    try:
        run(args)
    except (ValueError, FileNotFoundError) as e:
        sys.exit('Error: {}'.format(e))


def run(args) -> None:
    """ The work of main(), for the arguments of its parser. """
    if len(args.inputs) == 1 and args.inputs[0].endswith('.json'):
        with open(args.inputs[0]) as f:
            seed = json.load(f)
        config = fit(seed)
        out = args.out or args.inputs[0]
    else:
        name = args.name or default_name(args.inputs[0])
        for path in setup(args.inputs, name, args.out or '.', args.dataset):
            print('Wrote {} ({} bytes)'.format(path, os.path.getsize(path)))
        return
    config.save(out)
    print('Wrote {} ({} bytes)'.format(out, os.path.getsize(out)))


if __name__ == '__main__':
    main()
