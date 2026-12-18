# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Find out how the files of a lidar are stored, and propose the section 'reader' and the fit options of its
configuration. Every choice is made by a fixed rule on a few files. fit.py then fits the tables.

Given a folder (or a list of folders, files or glob patterns), inspect() finds, in this order:
1. The files: the container (formats.py: bin, pcd, ply, las/laz, npy, npz, parquet, feather), the folders with the
   sweeps (a folder name that varies becomes '*'), and whether to take one sweep per folder (more than 100 folders:
   the middle file of each) or to count numbered folders instead of listing them (more than 3000).
   Files that no generic parser can read have a named converter (CONVERTERS: Waymo's TFRecord).
2. The fields: which field is x, y, z, the intensity, the laser and the time, from the names of the fields. A bin file
   has no header: the number of columns is the one (3 to 8) that divides every file and for which neighbouring points
   of the file are closest. The columns after x, y, z are the intensity, then a laser index if integer valued with at
   most 256 values. Every other field is kept as an extra channel. Integer x, y, z with a resolution in the metadata
   are scaled. A width and a height in the metadata whose product is the number of points make an organized cloud
   (its column is a channel, cells with x = y = z = 0 have no return).
3. The intensity, by the first rule that holds: integers up to 255 are kept as they are, values up to 1 are multiplied
   by 255, values on a regular step (at least 75% of the steps between the values of 99.5% of the points are the most
   common one) are divided by the step, at most 256 values become a table of values. Else the values are scaled to 255
   at the largest value.
4. The time: its unit (1, 1e-3, 1e-6 or 1e-9 s per stored unit: the one for which a sweep lasts closest to 0.1 s), the
   tick of a float time (2^-k or 10^-k s), the bound (lossless for ticks of 1 us or more, else 1 us), and the order
   rule (files sorted by time with many equal times: 'file_up_to_equal_times').
5. The laser index. Stored: the lasers whose points beyond 3 m fit z = h + rho tan(E) with a small height (below 1 m)
   and one elevation (robust spread below 1 degree) belong to the lidar of the frame of the file. Blocks of other
   laser values are other lidars (ZOD's VLP-16), split where the median azimuth of the lasers jumps by more than 90
   degrees. Their poses come from a calibration table next to the files (Argoverse 2) or are fitted to the points
   (the elevation of every laser and the pose of the lidar, then per sweep by the reader). Not stored: every firing
   stored twice ('repeated_firings'), lasers stored one after the other as full turns ('turns'), lasers stored one
   after the other as parts of a turn, in parts of all lasers ('runs', CARLA: the lasers from their elevation in the
   frame of the lidar, whose pose is fitted to the runs, see laser_runs()), firings stored laser
   after laser with a jump of the elevation between firings ('firing_order', the laser model is fitted by
   fit.py), or else the rank of the elevation peak ('elevation_rank', rows: the next power of two above the
   most peaks of a sample).
6. The grid: from the firings of the file where the reader finds them ('column'). From the file itself where every
   firing has a point of every laser, in the same order, and a missing return is a point at the sensor position that
   other lasers of the firing share exactly ('placeholders', raw nuScenes: see placeholder_grid()). Else from the
   azimuth. The vertical offsets are chosen by fit.py on the table sweeps ('vertical_offset': 'auto').

Usage (prints what it found and the proposed sections):
    python -m spindle_lidar.describe <folders, files or glob patterns of the sweeps> --name <name>
python -m spindle_lidar.fit runs this and the fit in one go.
"""

import argparse
import glob
import json
import os
from typing import List, Optional

import numpy as np

from . import formats
from . import readers

INTENSITY_NAMES = ('intensity', 'reflectivity', 'reflectance', 'remission', 'i', 'signal')
LASER_NAMES = ('ring', 'laser', 'laser_number', 'laser_id', 'laser_index', 'diode_index', 'diode', 'beam', 'beam_id',
               'channel', 'line', 'row', 'scanner_channel')
TIME_NAMES = ('time', 'timestamp', 't', 'offset_ns', 'offset_time', 'gps_time', 'time_offset', 'timestamp_ns')
MANY_FOLDERS = 100          # More folders than this: one sweep per folder.
NUMBERED = 3000             # More folders than this (all numbers of one width): numbered, not listed.
SAMPLES = 4                 # The sweeps the rules are applied to (offset 0.0, as the table sweeps).

# Files that no generic parser can read: a named converter and what it knows about the files.
CONVERTERS = {
    '.tfrecord': {
        'lidar': 'Waymo top lidar (64 beams)', 'datasets': ['Waymo Open Dataset v1.4'],
        'reader': {'format': 'waymo_tfrecord', 'intensity_map': 'tanh', 'intensity_scale': 255,
                   'laser_index': 'stored', 'order_rule': 'file',
                   'note': 'first return of the top lidar in the frame of the lidar, laser = row of the range image '
                           '(waymo.py)'},
        'grid': {'source': 'column'}, 'lidars': 1,
        'channels': ['x', 'y', 'z', 'intensity', 'laser', 'column', 'elongation', 'nlz', 'return2',
                     'return2_intensity', 'return2_elongation', 'return2_nlz', 'pose'],
        'fit': {'options': {'table_sweeps': 3, 'vertical_offset': False, 'rank_rows': 0, 'layout': 'rows'}},
        'extra': {'column': {'coder': 'int', 'bound': 0},
                  'elongation': {'coder': 'int', 'bound': 0, 'context': ['range', 'intensity']},
                  'nlz': {'coder': 'int', 'bound': 0}, 'return2': {'coder': 'return2'},
                  'return2_intensity': {'coder': 'int', 'bound': 0},
                  'return2_elongation': {'coder': 'int', 'bound': 0, 'context': 'range'},
                  'return2_nlz': {'coder': 'int', 'bound': 0},
                  'pose': {'coder': 'pose', 'bound': 0.001, 'bound_angle': 1e-05}}},
}


# ---------------------------------------------------------------------------------------------------------------------
# 1. The files.
# ---------------------------------------------------------------------------------------------------------------------

def scan(folder: str, limit: int) -> tuple:
    """
    The files and folders of a folder, at most `limit` entries, and whether there are more.
    :param folder: The folder.
    :param limit: The largest number of entries to list.
    :return: (sorted file names, sorted folder names, whether there are more entries).
    """
    files, dirs, more = [], [], False
    with os.scandir(folder) as it:
        for k, e in enumerate(it):
            if k >= limit:
                more = True
                break
            (dirs if e.is_dir() else files).append(e.name)
    return sorted(files), sorted(dirs), more


def discover(folder: str, depth: int = 6) -> List[tuple]:
    """
    The folders below a folder that hold point cloud files. A folder with many subfolders is sampled (its first 3):
    they are taken to have the same structure.
    :param folder: The folder.
    :param depth: The deepest level to look at.
    :return: [(relative folder as a tuple of names, extension, number of files, {level: the number of subfolders of
              the folder at that level, -1 if more than NUMBERED})].
    """
    out = []

    def walk(rel, level_counts):
        path = os.path.join(folder, *rel)
        files, dirs, more = scan(path, NUMBERED)
        exts = {}
        for f in files:
            ext = '.pcd.bin' if f.endswith('.pcd.bin') else os.path.splitext(f)[1].lower()
            if formats.container_of(f) or ext in CONVERTERS:
                exts[ext] = exts.get(ext, 0) + 1
        for ext, count in exts.items():
            out.append((rel, ext, count, dict(level_counts)))
        if len(rel) >= depth or not dirs:
            return
        counts = dict(level_counts)
        counts[len(rel)] = -1 if more else len(dirs)
        for d in (dirs[:3] if len(dirs) > 3 else dirs):
            walk(rel + (d,), counts)
    walk((), {})
    return out


def generalize(found: List[tuple]) -> dict:
    """
    Group the found folders into patterns: a level with several sampled folders becomes '*'.
    :param found: The folders of discover().
    :return: {(pattern, extension): {'files', 'examples', 'level_counts'}}.
    """
    groups = {}
    for rel, ext, count, level_counts in found:
        # A level becomes '*' if it was sampled from many folders, or if the found folders differ there.
        others = [r for r, e, c, l in found if e == ext and len(r) == len(rel)]
        pattern = tuple('*' if level_counts.get(k, 1) == -1 or level_counts.get(k, 1) > 3 or
                        len({r[k] for r in others if r[:k] + r[k + 1:] == rel[:k] + rel[k + 1:]}) > 1 else name
                        for k, name in enumerate(rel))
        g = groups.setdefault((pattern, ext), {'files': 0, 'examples': [], 'level_counts': level_counts})
        g['files'] += count
        g['examples'].append(rel)
    return groups


def is_point_cloud(path: str, container: str) -> bool:
    """
    Whether a file holds points: a bin file of float32 numbers, or a file with the fields x, y, z.
    :param path: The path of the file.
    :param container: The container of the file (formats.container_of()).
    :return: Whether it holds points.
    """
    try:
        if container == 'bin':
            return os.path.getsize(path) % 12 == 0 or os.path.getsize(path) % 16 == 0
        fields, _ = formats.read_fields(path, container)
        names = {k.lower() for k in fields}
        return {'x', 'y', 'z'} <= names or {'c0', 'c1', 'c2'} <= names
    except Exception:  # noqa: BLE001  (any file that does not parse is not a point cloud)
        return False


def find_files(inputs: List[str]) -> dict:
    """
    The files of a lidar and how to list them.
    :param inputs: Folders, files or glob patterns.
    :return: {'root', 'folders' or 'numbered', 'extension', 'container', 'one_per_folder', 'converter'}.
    """
    for x in inputs:
        if not glob.glob(x) and not os.path.exists(x):
            raise ValueError('No file or folder {}'.format(x))
    # A path with [ ] in its name is a pattern to glob, so a path that exists is also taken as it is.
    paths = [p for x in inputs for p in (sorted(glob.glob(x)) or [x])]
    candidates = []
    for p in paths:
        if os.path.isdir(p):
            for (pattern, ext), g in generalize(discover(p)).items():
                candidates.append((p, pattern, ext, g))
        else:
            ext = '.pcd.bin' if p.endswith('.pcd.bin') else os.path.splitext(p)[1].lower()
            # A file in the current folder has no folder in its name.
            candidates.append((os.path.dirname(p) or '.', (), ext,
                               {'files': 1, 'examples': [()], 'level_counts': {}}))
    ok = []
    for base, pattern, ext, g in candidates:
        if ext in CONVERTERS:
            ok.append((base, pattern, ext, g))
            continue
        folder = os.path.join(base, *g['examples'][0])
        example = next(os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(ext))
        if is_point_cloud(example, formats.container_of(example)):
            ok.append((base, pattern, ext, g))
    patterns = {(pattern, ext) for base, pattern, ext, g in ok}
    if len(patterns) != 1:
        raise ValueError('Found {} kinds of point cloud files: {}. Give the folder of one lidar.'.format(
            len(patterns), sorted('/'.join(p) + ' *' + e for p, e in patterns)))
    bases = sorted({base for base, pattern, ext, g in ok})
    root = os.path.commonpath(bases) if len(bases) > 1 else bases[0]
    pattern, ext = next(iter(patterns))
    g = ok[0][3]
    folders = sorted({os.path.relpath(os.path.join(b, *pattern), root).replace('\\', '/') for b in bases})
    folders = [f if f != '.' else '' for f in folders]
    out = {'root': root.replace('\\', '/'), 'extension': ext, 'container': formats.container_of('x' + ext)}
    if ext in CONVERTERS:
        out['converter'] = ext
        return out
    stars = [k for k, name in enumerate(pattern) if name == '*']
    counts = [g['level_counts'].get(k, 1) for k in stars]
    if len(folders) == 1 and len(stars) == 1 and counts[0] == -1:
        # Too many folders to list: numbered folders (all names numbers of one width).
        k = stars[0]
        parent = os.path.join(root, folders[0].split('/*')[0]) if k else root
        names = scan(parent, 50)[1]
        width = len(names[0])
        if all(n.isdigit() and len(n) == width for n in names):
            count = numbered_count(parent, width)
            out['numbered'] = {'pattern': folders[0].replace('*', '{:0' + str(width) + 'd}', 1), 'count': count}
            out['one_per_folder'] = True
            return out
    out['folders'] = folders
    out['one_per_folder'] = any(c == -1 or c > MANY_FOLDERS for c in counts)
    return out


def numbered_count(parent: str, width: int) -> int:
    """
    The number of numbered folders 0 to n - 1 (by bisection on their existence, without listing them).
    :param parent: The folder that holds them.
    :param width: The number of digits of their names.
    :return: The number n.
    """
    name = '{:0' + str(width) + 'd}'
    lo, hi = 0, 10 ** width
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if os.path.isdir(os.path.join(parent, name.format(mid))):
            lo = mid
        else:
            hi = mid
    return hi


def relative_root(root: str) -> str:
    """
    The root relative to the default root of the datasets (SPINDLE_ROOT), if it is below it.
    :param root: The root of the files.
    :return: The relative root, or the root as it is.
    """
    base = readers.DEFAULT_ROOT.replace('\\', '/').rstrip('/')
    if base and root.lower().startswith(base.lower() + '/'):
        return root[len(base) + 1:]
    return root


# ---------------------------------------------------------------------------------------------------------------------
# 2. The fields.
# ---------------------------------------------------------------------------------------------------------------------

def bin_columns(paths: List[str]) -> tuple:
    """
    The number of float32 columns of headerless files: the one (3 to 8) that divides every file and for which
    neighbouring points of the file are closest (a wrong number mixes the fields into x, y, z).
    :param paths: The paths of a few files.
    :return: (columns, {columns: score}).
    """
    scores = {}
    for c in range(3, 9):
        if any(os.path.getsize(p) % (4 * c) for p in paths):
            continue
        s = []
        for p in paths:
            a = np.fromfile(p, dtype=np.float32).reshape(-1, c)[:, :3].astype(np.float64)
            a = a[np.isfinite(a).all(axis=1) & (np.abs(a) < 1e4).all(axis=1)]
            if len(a) < 100:
                s.append(np.inf)
                continue
            step = np.median(np.linalg.norm(np.diff(a, axis=0), axis=1))
            s.append(step / max(np.median(np.linalg.norm(a, axis=1)), 1e-9))
        scores[c] = float(np.mean(s))
    if not scores:
        raise ValueError('No number of float32 columns divides the files')
    return min(scores, key=scores.get), scores


def is_integer(v: np.ndarray) -> bool:
    """
    Whether all values are integers.
    :param v: The values.
    :return: Whether they are integers.
    """
    v = np.asarray(v)
    return v.dtype.kind in 'iub' or bool(np.all(np.isfinite(v)) and np.all(v == np.round(v)))


def field_roles(fields: dict, meta: dict) -> dict:
    """
    Which field of the file is x, y, z, the intensity, the laser and the time. Every other field is an extra channel.
    :param fields: The fields of one file (formats.read_fields()).
    :param meta: Its metadata.
    :return: {'fields': {role: field}, 'extra_fields': [...], 'xyz_scale', 'organized_width', 'notes'}.
    """
    lower = {k.lower(): k for k in fields}
    roles, notes = {}, []
    if 'c0' in fields and 'x' not in lower:                   # No header: by position.
        names = sorted(fields, key=lambda k: int(k[1:]))
        roles.update(x=names[0], y=names[1], z=names[2])
        rest = names[3:]
        if rest:
            roles['intensity'] = rest.pop(0)
        for k in list(rest):
            v = fields[k]
            if 'laser' not in roles and is_integer(v) and 1 < len(np.unique(v)) <= 256:
                roles['laser'] = k
                rest.remove(k)
        notes.append('no header: x, y, z, intensity by position' + (', laser: integer column ' + roles['laser']
                                                                     if 'laser' in roles else ''))
    else:
        for c in 'xyz':
            roles[c] = lower[c]
        for role, names in (('intensity', INTENSITY_NAMES), ('laser', LASER_NAMES), ('time', TIME_NAMES)):
            k = next((lower[n] for n in names if n in lower), None)
            if k is None:
                continue
            if role == 'laser' and not (is_integer(fields[k]) and len(np.unique(fields[k])) <= 256):
                continue
            roles[role] = k
    used = set(roles.values())
    out = {'fields': roles, 'extra_fields': [k for k in fields if k not in used], 'notes': notes}
    if fields[roles['x']].dtype.kind in 'iu':
        key = next((k for k in meta if 'resolution' in k.lower() or 'scale' in k.lower()), None)
        if key is None:
            raise ValueError('x, y, z are integers and the metadata has no resolution; set xyz_scale in the reader of the configuration')
        out['xyz_scale'] = float(meta[key])
        notes.append('x, y, z are integers of {} m (metadata {})'.format(out['xyz_scale'], key))
    n = len(fields[roles['x']])
    width_key = next((k for k in meta if k.lower().endswith('width')), None)
    height_key = next((k for k in meta if k.lower().endswith('height')), None)
    if width_key and height_key:
        width, height = int(float(str(meta[width_key]).split()[0])), int(float(str(meta[height_key]).split()[0]))
        if height > 1 and width * height == n:
            out['organized_width'] = width
            notes.append('organized cloud of {} x {} (metadata {})'.format(height, width, width_key))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 3. and 4. The intensity and the time.
# ---------------------------------------------------------------------------------------------------------------------

def intensity_rule(values: np.ndarray) -> tuple:
    """
    How the intensity becomes 0 to 255 (see the module docstring).
    :param values: The intensity of the points of a few sweeps.
    :return: ({'intensity_scale': s} or {'intensity_values': [...]}, a note).
    """
    v = np.asarray(values, dtype=np.float64)
    u = np.unique(v)
    top = float(u.max())
    if is_integer(u) and top <= 255 and u.min() >= 0:
        return {'intensity_scale': 1}, 'integers 0 to {:g}'.format(top)
    if top <= 1 and u.min() >= 0:
        return {'intensity_scale': 255}, 'values 0 to 1: times 255'
    # The step of the values that hold 99.5% of the points (a few large values may be off the step).
    common = np.unique(v[v <= np.quantile(v, 0.995)])
    if len(common) > 2:
        gaps = np.diff(common)
        step = float(np.median(gaps))
        rounded = np.round(gaps / step, 3)
        values_, counts = np.unique(rounded, return_counts=True)
        mode = values_[np.argmax(counts)] * step
        share = float(np.mean(np.abs(gaps - mode) <= 1e-4 * mode))
        if share >= 0.75 and top / mode <= 255.5:
            scale = float(np.round(1 / mode, 6))
            return {'intensity_scale': scale}, 'values on a step of 1/{:g} ({:.0%} of the steps): times {:g}'.format(
                scale, share, scale)
    if len(u) <= 256:
        return {'intensity_values': [float(x) for x in u]}, '{} values, not on one step: a table'.format(len(u))
    scale = 255 / top
    scale = float(np.round(scale, 3)) if scale >= 1 else float(2.0 ** -np.ceil(np.log2(top / 255)))
    return {'intensity_scale': scale}, '{} values up to {:g}: times {:g}'.format(len(u), top, scale)


def time_rule(values: List[np.ndarray]) -> tuple:
    """
    The tick, the bound and the order rule of the time field.
    :param values: The time of the points of a few sweeps, one array per sweep, in the order of the files.
    :return: ({'time_ticks', 'order_rule'}, the spec of the channel 'time', a note).
    """
    spans = [float(np.max(v)) - float(np.min(v)) for v in values]
    units = [1.0, 1e-3, 1e-6, 1e-9]
    unit = min(units, key=lambda u: abs(np.log10(max(np.median(spans), 1e-12) * u / 0.1)))
    ticks, rounded = 1.0, False
    if not all(is_integer(v) for v in values):
        # A binary tick 2^-k of the stored unit of at least 1 us, else a decimal one (a float32 time in seconds on a
        # microsecond grid, or float64 seconds since 1970, which hold microseconds only up to their rounding), else a
        # finer binary tick (KITScenes: 2^-22 s). Times on none of these are rounded to about 1 ns (the bound is 1 us).
        coarse = int(np.floor(np.log2(unit / 1e-6) + 1e-9))
        candidates = [2.0 ** k for k in range(0, coarse + 1)] + [10.0 ** k for k in range(1, 10)] + \
            [2.0 ** k for k in range(max(coarse + 1, 0), 41)]
        ticks = next((c for c in candidates if all(readers.time_ticks(v, c) is not None for v in values)), None)
        if ticks is None:
            ticks, rounded = 2.0 ** int(np.ceil(np.log2(unit / 1e-9))), True
    tick = unit / ticks
    bound = 0.0 if tick >= 1e-6 * (1 - 1e-9) else 1e-6
    d = np.concatenate([np.diff(v.astype(np.int64) if v.dtype.kind in 'iub' else v.astype(np.float64))
                        for v in values])
    sorted_share, ties = float(np.mean(d >= 0)), float(np.mean(d == 0))
    # Only times that tell the firings apart may order the points: one time per sweep, or a few, keep the file order.
    distinct = float(np.median([len(np.unique(v)) for v in values]))
    rule = 'file_up_to_equal_times' if sorted_share >= 0.99 and ties >= 0.1 and distinct >= 100 else 'file'
    note = 'time: {:g} s per stored unit (a sweep lasts {:.3f} s), tick {:g} s, bound {:g} s; {:.1%} of the steps ' \
           'forward, {:.1%} equal: order rule {}'.format(unit, np.median(spans) * unit, tick, bound, sorted_share, ties,
                                                          rule)
    reader = {'time_ticks': ticks, 'order_rule': rule}
    if rounded:
        reader['time_round'] = True
        note += '; the times are on no tick and are rounded to it'
    return reader, {'coder': 'time', 'unit': tick, 'bound': bound}, note


def float_spec(values: np.ndarray) -> dict:
    """
    The spec of a float extra field (channels.FloatCoder), lossless: the coarsest binary grid 2^-k that holds all values,
    which any float is on, decoded in the stored type. The integers on the grid must stay below 2^41 (the residual
    coder takes differences of up to 2^43), so values that span more than 41 bits (most float64 measurements, or a
    float32 of 1e-9 next to 1) get the finest grid that fits and its half step as the bound, 2^-42 of the largest value.
    :param values: <N> the values of a few sweeps (float32 or float64).
    :return: The spec of the channel.
    """
    v = np.asarray(values, dtype=np.float64)
    top = float(np.max(np.abs(v))) if len(v) else 0.0
    spec = {'coder': 'float'}
    if values.dtype == np.float64:
        spec['dtype'] = 'float64'
    k = 0
    while top * 2.0 ** (k + 1) < 2.0 ** 41:
        k += 1
        if np.all(v * 2.0 ** k == np.round(v * 2.0 ** k)):
            return dict(spec, step=2.0 ** -k)
    return dict(spec, step=2.0 ** -k, bound=2.0 ** -(k + 1))


# ---------------------------------------------------------------------------------------------------------------------
# 5. The laser index.
# ---------------------------------------------------------------------------------------------------------------------

def elevation_deg(xyz: np.ndarray) -> np.ndarray:
    """
    The elevation of every point seen from the origin.
    :param xyz: <N, 3>. The points.
    :return: <np.float64: N>. The elevation in degrees.
    """
    return np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))


def robust_spread(v: np.ndarray) -> float:
    """
    The robust spread of values: the interquartile range scaled to the standard deviation of a normal distribution.
    :param v: The values.
    :return: The spread, or infinity for 10 values or fewer.
    """
    return float(np.subtract(*np.percentile(v, [75, 25])) / 1.349) if len(v) > 10 else np.inf


def laser_groups(xyz: np.ndarray, laser: np.ndarray) -> List[dict]:
    """
    The lidars of a file with a stored laser value: the values whose points have one elevation seen from the origin
    (z = h + rho tan(E) with |h| < 1 m and a spread below 1 degree) are the lidar of the frame of the file. Contiguous
    blocks of the other values are other lidars, split where the median azimuth of neighbouring values jumps by more
    than 90 degrees.
    :param xyz: <N, 3>. The points of a few sweeps.
    :param laser: <np.int64: N>. Their stored laser values.
    :return: [{'lo', 'hi' (first and last value), 'lidars' (the number of lidars), 'in_frame'}].
    """
    ids = np.unique(laser).astype(np.int64)
    az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    rho = np.hypot(xyz[:, 0], xyz[:, 1])
    in_frame = np.zeros(len(ids), dtype=bool)
    known = np.zeros(len(ids), dtype=bool)
    for k, i in enumerate(ids):
        # z = h + rho tan(E) on the points beyond 3 m (not the car): a laser of the lidar of the frame has a small
        # height and one elevation.
        m = (laser == i) & (rho > 3)
        if m.sum() < 30:
            continue
        known[k] = True
        h = np.linalg.lstsq(np.column_stack([np.ones(m.sum()), rho[m]]), xyz[m, 2], rcond=None)[0][0]
        in_frame[k] = abs(h) < 1.0 and robust_spread(np.degrees(np.arctan2(xyz[m, 2] - h, rho[m]))) < 1.0
        # A laser that only sees flat ground draws a circle, where any height fits: one elevation seen from the
        # origin itself is enough.
        in_frame[k] |= robust_spread(np.degrees(np.arctan2(xyz[m, 2], rho[m]))) < 1.0
    # A laser with too few points to judge (the lowest lasers of a lidar on a truck see only the truck) belongs with
    # its nearest judged neighbour, not to another lidar.
    if known.any() and not known.all():
        near = np.flatnonzero(known)
        pick = near[np.abs(np.arange(len(ids))[:, None] - near[None, :]).argmin(axis=1)]
        in_frame = in_frame[pick]
    # Runs of fewer than 8 values join their neighbours (a few lasers that happen to fit).
    changed = True
    while changed and len(ids) > 8:
        changed = False
        runs = np.flatnonzero(np.r_[True, in_frame[1:] != in_frame[:-1], True])
        for a, b in zip(runs[:-1], runs[1:]):
            if b - a < 8 and b - a < len(ids):
                in_frame[a:b] = ~in_frame[a]
                changed = True
                break
    median_az = np.array([np.degrees(np.angle(np.mean(np.exp(1j * np.radians(az[laser == i]))))) for i in ids])
    groups = []
    start = 0
    for k in range(1, len(ids) + 1):
        if k == len(ids) or in_frame[k] != in_frame[start]:
            groups.append({'lo': int(ids[start]), 'hi': int(ids[k - 1]), 'in_frame': bool(in_frame[start])})
            start = k
    for g in groups:
        g['lidars'] = 1
        if not g['in_frame']:
            m = (ids >= g['lo']) & (ids <= g['hi'])
            jumps = np.abs((np.diff(median_az[m]) + 180) % 360 - 180) > 90
            g['lidars'] = int(jumps.sum()) + 1
            size = (g['hi'] - g['lo'] + 1) / g['lidars']
            if size != int(size) or np.any(np.flatnonzero(jumps) % int(size) != int(size) - 1):
                g['lidars'] = 1            # Not blocks of one size: one lidar (its pose from a table or fitted).
    return groups


def fit_pose_and_elevations(xyz: np.ndarray, laser: np.ndarray, num: int) -> tuple:
    """
    The pose of a lidar that is not at the origin of the file and the elevation of each of its lasers, fitted together
    so that every point has the elevation of its laser in the frame of the lidar. The start: the axis of the lidar is
    the normal of the flattest laser (a laser near 0 degrees scans a plane), the position the origin.
    :param xyz: <np.float64: N, 3>. The points of the lidar in the frame of the file.
    :param laser: <np.int64: N>. Their laser, 0 to num - 1.
    :param num: The number of lasers.
    :return: (rotvec, translation, <num> elevations in degrees, the median error of the elevation in degrees).
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    best = None
    for j in range(num):
        p = xyz[laser == j]
        if len(p) < 100:
            continue
        w, v = np.linalg.eigh(np.cov((p - p.mean(axis=0)).T))
        if best is None or w[0] / w[2] < best[0]:
            best = (w[0] / w[2], v[:, 0] if v[2, 0] >= 0 else -v[:, 0])
    axis = best[1]
    # The rotation that takes the z axis to the axis of the lidar.
    rot = Rotation.align_vectors([axis], [[0.0, 0.0, 1.0]])[0]
    m = np.arange(len(xyz))[::max(1, len(xyz) // 20000)]
    p, j = xyz[m], laser[m]

    def residual(x):
        q = (p - x[3:6]) @ Rotation.from_rotvec(x[:3]).as_matrix()
        return np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])) - x[6:][j]
    q = p @ rot.as_matrix()
    start = np.array([np.median(np.arctan2(q[j == k, 2], np.hypot(q[j == k, 0], q[j == k, 1]))) if np.any(j == k)
                      else 0.0 for k in range(num)])
    # Every residual depends on the pose and the elevation of its own laser only: with this pattern the Jacobian takes
    # a few calls of residual() instead of one per laser (minutes instead of most of an hour for a 128-laser lidar).
    from scipy.sparse import lil_matrix
    sparsity = lil_matrix((len(p), 6 + num), dtype=np.int8)
    sparsity[:, :6] = 1
    sparsity[np.arange(len(p)), 6 + j] = 1
    x = least_squares(residual, np.r_[rot.as_rotvec(), np.zeros(3), start], loss='soft_l1', f_scale=1e-3,
                      jac_sparsity=sparsity).x
    err = float(np.degrees(np.median(np.abs(residual(x)))))
    return x[:3], x[3:6], np.degrees(x[6:]), err


def laser_runs(sweeps: List[np.ndarray]) -> Optional[tuple]:
    """
    Whether the files store the lasers one after the other, each a part of a turn, in parts of all lasers from the top
    down (CARLA's ray-cast lidar, laser_index 'runs'), and the values of the reader for it. The runs of
    sweeps.runs_of_lasers() must be many (at least 16 per sweep), cover less than 90% of a turn each, and have one
    elevation each: the pose of the lidar is fitted to the runs of the first part of every sweep (the median of the
    sweeps), and the median error of the elevation must be below 0.1 degrees. A part ends where the elevation of the
    next run rises by more than a quarter of the elevations of the runs. The lasers of a part are as many as the most
    runs of a part (runs of one elevation count once), their elevations the medians of the parts with that many runs.
    Where a part is 5 cm or more from the lidar (sweeps.part_position()), the reader moves every part to the lidar.
    :param sweeps: The points of a few files (<N, C>, x, y, z first), in the order of the files.
    :return: ({the values of the reader}, {fit options}, a note), or None.
    """
    from scipy.spatial.transform import Rotation
    from .sweeps import lasers_of_runs, runs_of_lasers
    found, covers = [], []
    for pts in sweeps:
        xyz = pts[:, :3].astype(np.float64)
        run = runs_of_lasers(xyz)
        count = int(run.max()) + 1
        if count < 16:
            return None
        az = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
        first, last = np.searchsorted(run, np.arange(count)), np.searchsorted(run, np.arange(count), side='right') - 1
        cover = np.abs(az[last] - az[first]) / (2 * np.pi)
        if np.median(cover) >= 0.9:
            return None
        found.append((xyz, run, count))
        covers.append(float(np.median(cover)))

    def parts(el: np.ndarray) -> np.ndarray:
        """ The part of every run, from the median elevations of the runs. """
        return np.r_[0, np.cumsum(np.diff(el) > 0.25 * (el.max() - el.min()))]

    def medians(xyz: np.ndarray, run: np.ndarray, count: int) -> np.ndarray:
        """ The median elevation of every run in degrees. """
        el = elevation_deg(xyz)
        return np.array([np.median(el[run == r]) for r in range(count)])
    poses, errors = [], []
    for xyz, run, count in found:
        part = parts(medians(xyz, run, count))
        m = part[run] == 0
        if int(part.max()) == 0 or len(np.unique(run[m])) < 8:
            return None
        rotvec, trans, _, err = fit_pose_and_elevations(xyz[m], run[m], int(run[m].max()) + 1)
        poses.append(np.r_[rotvec, trans])
        errors.append(err)
    if np.median(errors) >= 0.1:
        return None
    pose = np.median(poses, axis=0)
    rot = Rotation.from_rotvec(pose[:3]).as_matrix()
    levels, most = [], 0
    for xyz, _, _ in found:
        # The runs again in the frame of the lidar, where they are cleaner.
        local = (xyz - pose[3:]) @ rot
        run = runs_of_lasers(local)
        el = medians(local, run, int(run.max()) + 1)
        part = parts(el)
        for p in range(int(part.max()) + 1):
            v = el[part == p]
            # Runs of one laser (split where it saw nothing for a quarter turn) count once.
            step = np.median(np.abs(np.diff(v))) if len(v) > 1 else 0.0
            levels.append(v[np.r_[True, np.abs(np.diff(v)) >= step / 3]])
        most = max(most, int(part.max()) + 1)
    lasers = max(len(v) for v in levels)
    full = [v for v in levels if len(v) == lasers]
    elevations = np.median(full, axis=0)
    values = {'laser_index': 'runs', 'run_elevations_deg': [round(float(x), 4) for x in elevations]}
    moved = float(np.linalg.norm(pose[3:])) >= 0.05 or float(np.linalg.norm(pose[:3])) >= np.radians(0.1)
    if moved:
        values['run_frame'] = {'rotvec': [round(float(x), 6) for x in pose[:3]],
                               'translation': [round(float(x), 4) for x in pose[3:]]}
    # Parts that come from different places (CARLA in LEAD: the parts of the frame before, moved by the motion of the
    # car) are moved to the origin by the reader (run_shift), if a part is 5 cm or more off in one of the sweeps.
    shift = 0.0
    for xyz, _, _ in found:
        local = (xyz - pose[3:]) @ rot
        _, places = lasers_of_runs(local, runs_of_lasers(local), elevations, positions=True)
        shift = max(shift, float(np.max(np.linalg.norm(places, axis=1))) if len(places) else 0.0)
    if shift >= 0.05:
        values['run_shift'] = True
    note = ('stored laser after laser, each a part of a turn ({} lasers in parts of {} runs, up to {} parts, median '
            'cover {:.0%} of a turn, elevation error {:.3f} deg{}{}): lasers from the runs and their elevation'.format(
                lasers * most, lasers, most, np.median(covers), np.median(errors),
                ', the lidar at {} in the frame of the file'.format(np.round(pose[3:], 3).tolist()) if moved else '',
                ', parts up to {:.2f} m apart, each moved to the lidar'.format(shift) if shift >= 0.05 else ''))
    return values, {'laser_count': lasers * most}, note


def recover_lasers(sweeps: List[np.ndarray]) -> tuple:
    """
    How to recover the laser index of files that do not store it (see the module docstring).
    :param sweeps: The points of a few files (<N, C>, x, y, z first), in the order of the files.
    :return: ({the values of the reader}, {fit options}, a note).
    """
    from .sweeps import rings_by_turns
    from .sweeps import rings_by_elevation
    lens = []
    for pts in sweeps:
        starts, ln, end = readers.repeated_blocks(np.ascontiguousarray(pts.astype(np.float32)), 256)
        if end != len(pts) or len(ln) == 0:
            lens = None
            break
        lens.append(int(ln.max()))
    if lens:
        num = max(lens)
        return ({'laser_index': 'firing_order', 'repeated_firings': True, 'azimuth_weight': 0.1},
                {'lasers': num, 'laser_model_sweeps': 20},
                'every firing is stored twice in a row (up to {} points): lasers from the order of the firings'.format(
                    num))
    cover, spread, turns = [], [], []
    for pts in sweeps:
        xyz = pts[:, :3].astype(np.float64)
        ring = rings_by_turns(xyz.astype(np.float32)).astype(np.int64)
        el, az = elevation_deg(xyz), np.arctan2(xyz[:, 1], xyz[:, 0])
        for k in np.unique(ring):
            m = ring == k
            if m.sum() > 50:
                d = np.abs(np.diff(np.unwrap(az[m])))
                cover.append(m.sum() * np.median(d) / (2 * np.pi))
                spread.append(robust_spread(el[m]))
        turns.append(int(ring.max()) + 1)
    if min(turns) >= 4 and np.median(cover) >= 0.8 and np.median(spread) < 1.0:
        return ({'laser_index': 'turns'}, {},
                'stored laser after laser, each a full turn ({} to {} turns, {:.0%} of a turn each, elevation spread '
                '{:.2f} deg): lasers by counting the turns'.format(min(turns), max(turns), np.median(cover),
                                                                  np.median(spread)))
    firings, down = [], []
    for jump in (1.0, -1.0):
        firings, down = [], []
        for pts in sweeps:
            _, _, _, ln = readers.generic_firings({'firing_jump_deg': jump}, pts, 0)
            el = elevation_deg(pts[:, :3])
            inside = np.ones(len(pts) - 1, dtype=bool)
            inside[np.cumsum(ln)[:-1] - 1] = False
            d = np.diff(el)[inside]
            down.append(float(np.mean(d < 0 if jump > 0 else d > 0)))
            firings.append((len(ln), int(ln.max())))
        if min(f for f, _ in firings) >= 100 and max(m for _, m in firings) <= 256 and np.mean(down) >= 0.9:
            num = max(m for _, m in firings)
            return ({'laser_index': 'firing_order', 'firing_split': 'elevation_jump', 'firing_jump_deg': jump,
                     'azimuth_weight': 0.1}, {'lasers': num, 'laser_model_sweeps': 20},
                    'stored firing by firing ({} firings of up to {} points, the lasers from the {}): lasers from the '
                    'order of the firings'.format(firings[0][0], num, 'top down' if jump > 0 else 'bottom up'))
    found = laser_runs(sweeps)
    if found is not None:
        return found
    peaks = max(int(rings_by_elevation(pts[:, :3].astype(np.float64)).max()) + 1 for pts in sweeps)
    # Rows for the most peaks of any sweep: the next power of two (a sweep may show more peaks than the samples).
    rows = int(2 ** np.ceil(np.log2(peaks)))
    return ({'laser_index': 'elevation_rank'}, {'rank_rows': rows},
            'no firing structure in the order of the file (full turns {:.0%}, firings {}): the rank of the elevation '
            'peak, up to {} peaks: {} rows'.format(np.median(cover), firings, peaks, rows))


# ---------------------------------------------------------------------------------------------------------------------
# The whole inspection.
# ---------------------------------------------------------------------------------------------------------------------

def firing_layout(pts: List[np.ndarray], laser: List[np.ndarray], lasers: int) -> Optional[str]:
    """
    Whether the files store the points firing by firing: the laser index rises (or falls) within every firing, a
    firing has at least lasers / 8 points on average, and the points of a firing share their azimuth (the spread of 90%
    of the firings is below 15 degrees: the azimuth offsets of the lasers, 7.9 degrees on the OT128).
    :param pts: The points of the sample sweeps (x, y, z first).
    :param laser: The laser index of every point, from 0.
    :param lasers: The number of lasers.
    :return: 'laser_up', 'laser_down', or None.
    """
    for split, sign in (('laser_up', 1), ('laser_down', -1)):
        ok = True
        for p, ring in zip(pts, laser):
            starts = np.flatnonzero(np.r_[True, np.diff(ring) * sign <= 0])
            if len(ring) < 2 or len(ring) / len(starts) < max(4.0, lasers / 8):
                ok = False
                break
            azimuth = np.unwrap(np.arctan2(p[:, 1], p[:, 0]))
            spread = np.maximum.reduceat(azimuth, starts) - np.minimum.reduceat(azimuth, starts)
            if np.percentile(spread, 90) > np.radians(15.0):
                ok = False
                break
        if ok:
            return split
    return None


def placeholder_grid(sweeps: List[np.ndarray], laser: List[np.ndarray], lasers: int) -> Optional[tuple]:
    """
    Whether the files store the full grid with placeholders (raw nuScenes): every sweep has a multiple of L points,
    every block of L points has every laser once, in the same order, and at least 1% of the points are placeholders.
    A placeholder is a missing return, stored at the sensor position: a point that another laser of its firing shares
    exactly. At least 99% of them must be within 1 m of the origin (the sensor moves by less than that in a sweep).
    :param sweeps: <np.float64: N, >=3>. The points of every sample sweep, x, y, z first.
    :param laser: <np.int64: N>. The laser index of every point (0 to L - 1), for every sweep.
    :param lasers: The number of lasers L.
    :return: (the laser indices of a firing in the order of the file, the share of placeholders), or None.
    """
    pattern, shares = None, []
    for pts, lz in zip(sweeps, laser):
        if len(pts) == 0 or len(pts) % lasers != 0:
            return None
        block = lz.reshape(-1, lasers)
        if pattern is None:
            pattern = block[0]
        if not np.array_equal(np.sort(pattern), np.arange(lasers)) or not np.all(block == pattern):
            return None
        xyz = pts[:, :3].reshape(-1, lasers, 3)
        shared = (xyz[:, :, None, :] == xyz[:, None, :, :]).all(axis=3).sum(axis=2) > 1
        if shared.mean() < 0.01 or np.mean(np.linalg.norm(xyz[shared], axis=1) < 1.0) < 0.99:
            return None
        shares.append(float(shared.mean()))
    return [int(x) for x in pattern], float(np.mean(shares))


def pose_table(path: str, num_lidars_hint: int = 0) -> Optional[dict]:
    """
    A calibration table next to the files (in a folder 'calibration' of a parent folder, up to 3 levels up): a feather
    or parquet file with a name column, a quaternion (qw, qx, qy, qz) and a translation of every sensor.
    :param path: The path of a sweep.
    :param num_lidars_hint: Not used.
    :return: The table spec of readers.lidar_poses_from_table() without 'names', or None.
    """
    folder = os.path.dirname(path)
    for up in range(1, 4):
        parent = os.path.normpath(os.path.join(folder, *(['..'] * up)))
        for sub in ('calibration', 'calib', ''):
            d = os.path.join(parent, sub)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if formats.container_of(f) not in ('feather', 'parquet'):
                    continue
                try:
                    fields, _ = formats.read_fields(os.path.join(d, f), formats.container_of(f))
                except Exception:  # noqa: BLE001
                    continue
                cols = set(fields)
                rot = ['qw', 'qx', 'qy', 'qz']
                trans = next((t for t in (['tx_m', 'ty_m', 'tz_m'], ['tx', 'ty', 'tz'], ['x', 'y', 'z'])
                              if set(t) <= cols), None)
                name = next((c for c in fields if fields[c].dtype.kind in 'OUS'), None)
                if set(rot) <= cols and trans and name:
                    lidars = [str(n) for n in fields[name] if 'lidar' in str(n).lower()]
                    rel = os.path.relpath(os.path.join(d, f), folder).replace('\\', '/')
                    return {'file': rel, 'name_column': name, 'rotation': rot, 'translation': trans,
                            'lidars': lidars}
    return None


def inspect(inputs: List[str], name: str, one_lidar: bool = False) -> dict:
    """
    Inspect the files of a lidar and propose its seed(s): the sections of a configuration that fit.fit() needs.
    :param inputs: Folders, files or glob patterns of the sweeps.
    :param name: The name of the configuration.
    :param one_lidar: The files hold one lidar (123D gives a cloud per lidar): its laser values are not split into
                      lidars, and if most of them do not have one elevation in the frame of the file, the pose of the
                      lidar is fitted to the points.
    :return: {'seeds': [seed of every lidar model], 'parts': the configuration of the whole file if it has lidars of
              several models (else None), 'notes': what was found}.
    """
    files = find_files(inputs)
    notes = []
    root = relative_root(files['root'])
    if 'converter' in files:
        seed = json.loads(json.dumps(CONVERTERS[files['converter']]))
        seed['name'] = name
        seed['reader']['root'] = root
        seed['fit']['inspect'] = ['a {} file: the named converter {}'.format(files['extension'],
                                                                             seed['reader']['format'])]
        return {'seeds': [seed], 'parts': None, 'notes': seed['fit']['inspect']}
    reader = {'format': files['container'], 'root': root, 'extension': files['extension']}
    for key in ('folders', 'numbered', 'one_per_folder'):
        if key in files:
            reader[key] = files[key]
    notes.append('files: {} ({}), {}'.format(files['extension'], files['container'], 'numbered folders {}'.format(
        files['numbered']) if 'numbered' in files else 'folders {}{}'.format(
        files['folders'], ', one sweep per folder' if files.get('one_per_folder') else '')))
    samples = [readers.generic_file(reader, s) for s in readers.pick(reader, SAMPLES, 0.0)]
    samples = [s for s in samples if s is not None]
    if reader['format'] == 'bin':
        reader['columns'], scores = bin_columns(samples)
        reader['dtype'] = 'float32'
        notes.append('bin: {} float32 columns (the score of neighbouring points {})'.format(
            reader['columns'], {k: round(v, 4) for k, v in scores.items()}))
    raw = [formats.read_fields(s, reader['format'], reader.get('columns', 0))[0] for s in samples]
    meta = formats.read_fields(samples[0], reader['format'], reader.get('columns', 0))[1]
    roles = field_roles(raw[0], meta)
    notes += roles['notes']
    reader['fields'] = roles['fields']
    reader['extra_fields'] = roles['extra_fields']
    for key in ('xyz_scale', 'organized_width'):
        if key in roles:
            reader[key] = roles[key]
    names = reader['fields']
    notes.append('fields: {}; extra channels: {}'.format(names, roles['extra_fields'] or 'none'))
    # The points of the samples, with the laser values of all lidars of the file.
    probe = dict(reader, laser_index='stored')
    got = [readers.generic_points(probe, s) for s in samples]
    col = got[0][1]
    pts = [g[0] for g in got]
    raw = [g[4] for g in got]                         # The time and the extra fields in their stored type.
    extra = {}
    if names.get('intensity'):
        rule, note = intensity_rule(np.concatenate([p[:, col[names['intensity']]] for p in pts]))
        if 'intensity_values' in rule:
            # A table of values: collected over more sweeps, so that rare values are in it.
            more = [readers.generic_points(probe, readers.generic_file(reader, s)) for s in readers.pick(reader, 40)]
            rule, note = intensity_rule(np.concatenate([m[0][:, col[names['intensity']]] for m in more
                                                        if m is not None] + [p[:, col[names['intensity']]]
                                                                             for p in pts]))
        reader.update(rule)
        notes.append('intensity: ' + note)
    if names.get('time'):
        rule, spec, note = time_rule([r[names['time']] for r in raw])
        reader.update(rule)
        extra['time'] = spec
        notes.append(note)
    else:
        reader['order_rule'] = 'file'
    channels = ['x', 'y', 'z', 'intensity', 'laser'] + (['column'] if 'organized_width' in reader else []) + \
        (['time'] if names.get('time') else []) + roles['extra_fields']
    if 'organized_width' in reader:
        extra['column'] = {'coder': 'int', 'bound': 0}
    for f in roles['extra_fields']:
        v = np.concatenate([readers.extra_values(r[f]) for r in raw])
        extra[f] = {'coder': 'int', 'bound': 0} if v.dtype.kind == 'i' else float_spec(v)
    options = {'table_sweeps': 3, 'vertical_offset': 'auto', 'rank_rows': 0, 'layout': 'auto'}
    base = {'lidar': '', 'datasets': [], 'grid': {'source': 'azimuth'}, 'lidars': 1, 'channels': channels,
            'extra': extra}
    if not names.get('laser'):
        values, fit_options, note = recover_lasers(pts)
        reader.update(values)
        options.update(fit_options)
        notes.append('laser: ' + note)
        if reader.get('repeated_firings') or reader['laser_index'] == 'firing_order':
            base['grid'] = {'source': 'column', 'repeated_firings': True} if reader.get('repeated_firings') \
                else {'source': 'column'}
        seed = dict(base, name=name, reader=reader, fit={'options': options})
        lasers = options.get('lasers') or options.get('rank_rows') or options.get('laser_count') or 0
        seed['lidar'] = lidar_text(lasers, 1)
        seed['fit']['inspect'] = notes
        return {'seeds': [seed], 'parts': None, 'notes': notes}
    # A stored laser value: the lidars of the file.
    xyz = np.concatenate([p[:, :3] for p in pts])
    laser = np.concatenate([p[:, col[names['laser']]] for p in pts]).astype(np.int64)
    groups = laser_groups(xyz, laser)
    notes.append('laser: stored ({}), {}'.format(names['laser'], ', '.join(
        'values {} to {}: {}'.format(g['lo'], g['hi'], 'the lidar of the frame of the file' if g['in_frame'] else
                                     '{} lidar(s) not at the origin'.format(g['lidars'])) for g in groups)))
    table = None
    if not all(g['in_frame'] for g in groups):
        table = pose_table(samples[0])
    seeds = []
    if one_lidar and len(groups) > 1:
        # The values in the frame of the file are the majority or not: the lidar is in that frame, or its pose is fitted.
        in_frame = sum(g['hi'] - g['lo'] + 1 for g in groups if g['in_frame']) >= 0.95 * sum(
            g['hi'] - g['lo'] + 1 for g in groups)
        groups = [{'lo': groups[0]['lo'], 'hi': groups[-1]['hi'], 'in_frame': in_frame, 'lidars': 1}]
        notes.append('one lidar: the laser values {} to {} are not split'.format(groups[0]['lo'], groups[0]['hi']))
    if len(groups) == 1 and groups[0]['in_frame']:
        # One lidar: its laser values keep their numbers from 0, as the lowest values may be missing from these sweeps.
        groups[0]['lo'] = min(groups[0]['lo'], 0)
    for k, g in enumerate(groups):
        r = dict(reader, laser_index='stored', laser_offset=-g['lo'])
        if len(groups) > 1:
            r['laser_range'] = [g['lo'], g['hi']]
        lasers = g['hi'] - g['lo'] + 1
        seed = dict(base, name=name if len(groups) == 1 else '{}_p{}'.format(name, k), reader=r,
                    fit={'options': dict(options)})
        if not g['in_frame']:
            if table and table['lidars'] and lasers % len(table['lidars']) == 0:
                count = len(table['lidars'])
                per = lasers // count
                names_ = order_lidars(table, samples[0], xyz[:len(pts[0])], laser[:len(pts[0])] - g['lo'], per)
                r['lidar_poses'] = {'table': {k2: v for k2, v in table.items() if k2 != 'lidars'}}
                r['lidar_poses']['table']['names'] = names_
                notes.append('poses of the {} lidars from the calibration table {} (names {})'.format(
                    count, table['file'], names_))
                # A calibration per log: a fleet of cars, whose lidars differ a little. The tables are fitted on 6
                # sweeps, because with 3 the order key and the intensity histogram depend on which logs are picked.
                seed['fit']['options']['table_sweeps'] = 6
            else:
                count = g['lidars']
                per = lasers // count
                spec = {'fit': 'elevation', 'lasers_per_lidar': per, 'first_laser': 0, 'elevations_deg': None,
                        'initial': []}
                first = pts[0]
                fm = (first[:, col[names['laser']]] >= g['lo']) & (first[:, col[names['laser']]] <= g['hi'])
                local = first[fm, col[names['laser']]].astype(np.int64) - g['lo']
                elevations = []
                for i in range(count):
                    mi = local // per == i
                    rotvec, trans, el, err = fit_pose_and_elevations(first[fm][mi, :3], local[mi] - i * per, per)
                    spec['initial'].append({'rotvec': [round(float(x), 4) for x in rotvec],
                                            'translation': [round(float(x), 4) for x in trans]})
                    elevations.append(el)
                    notes.append('lidar {} of values {} to {}: pose fitted to the points (median error of the '
                                 'elevation {:.2g} deg)'.format(i, g['lo'] + i * per, g['lo'] + (i + 1) * per - 1, err))
                spec['elevations_deg'] = [round(float(x), 4) for x in np.mean(elevations, axis=0)]
                r['lidar_poses'] = spec
                seed['lidar_poses'] = 'payload'
            seed['lidars'] = count
            seed['fit']['options']['lasers_per_lidar'] = per
            seed['lidar'] = lidar_text(per, count)
        else:
            seed['lidar'] = lidar_text(lasers, 1)
            local = [p[:, col[names['laser']]].astype(np.int64) - g['lo'] for p in pts]
            found = placeholder_grid(pts, local, lasers) if len(groups) == 1 else None
            if found is not None:
                # The file stores the grid: the firings, the order and the sensor position come from it.
                seed['grid'] = {'source': 'placeholders'}
                seed['fit']['options']['firing_pattern'] = found[0]
                notes.append('grid: {} points per firing, the same order of the lasers in every firing, and {:.0%} of '
                             'the points are missing returns at the sensor position (placeholders)'.format(
                                 lasers, found[1]))
            else:
                split = firing_layout(pts, local, lasers) if len(groups) == 1 else None
                if split is not None:
                    # The file stores the points firing by firing: the firings come from the order of the lasers.
                    seed['grid'] = {'source': 'column'}
                    seed['reader'] = dict(seed['reader'], firing_split=split)
                    notes.append('grid: firing by firing, the laser index {} in every firing'.format(
                        'rising' if split == 'laser_up' else 'falling'))
        seed['fit']['inspect'] = notes
        seeds.append(seed)
    parts = None
    if len(groups) > 1:
        lo, hi = groups[0]['lo'], groups[-1]['hi']
        r = dict(reader, laser_index='stored', laser_offset=-lo, laser_range=[lo, hi])
        for g, s in zip(groups, seeds):
            if isinstance(s['reader'].get('lidar_poses'), dict) and 'fit' in s['reader']['lidar_poses']:
                r['lidar_poses'] = dict(s['reader']['lidar_poses'], first_laser=g['lo'] - lo)
        parts = {'name': name, 'lidar': ' and '.join(s['lidar'] for s in seeds), 'datasets': [], 'reader': r,
                 'parts': [{'config': s['name'], 'lasers': [g['lo'] - lo, g['hi'] - lo + 1]}
                           for g, s in zip(groups, seeds)],
                 'channels': channels}
        if extra:
            parts['extra'] = extra
    return {'seeds': seeds, 'parts': parts, 'notes': notes}


def order_lidars(table: dict, path: str, xyz: np.ndarray, local: np.ndarray, per: int) -> List[str]:
    """
    The lidars of a calibration table in the order of their laser values: the order in which the points of every block
    of laser values have the smallest spread of the elevation in the frame of their lidar.
    :param table: The calibration table of pose_table().
    :param path: The path of a sweep (the table is found next to it).
    :param xyz: <N, 3>. The points of the sweep.
    :param local: <np.int64: N>. Their laser values, from 0.
    :param per: The number of lasers per lidar.
    :return: The names of the lidars in the order of their laser values.
    """
    import itertools
    poses = {n: readers.lidar_poses_from_table(path, dict(table, names=[n]))[0] for n in table['lidars']}
    count = len(table['lidars'])
    best = None
    for order in itertools.permutations(table['lidars'], count):
        cost = 0.0
        for i, n in enumerate(order):
            rot, trans = poses[n]
            for j in range(i * per, (i + 1) * per):
                p = xyz[local == j]
                if len(p) > 10:
                    cost += robust_spread(elevation_deg((p - trans) @ rot))
        if best is None or cost < best[0]:
            best = (cost, list(order))
    return best[1]


def lidar_text(lasers: int, count: int) -> str:
    """
    The description of the lidar.
    :param lasers: The number of lasers of one lidar.
    :param count: The number of lidars.
    :return: The description, e.g. '2 x 32-laser lidar'.
    """
    one = '{}-laser lidar'.format(lasers)
    return one if count == 1 else '{} x {}'.format(count, one)


def main() -> None:
    """ Inspect the files of a lidar and print what was found and the proposed sections. """
    parser = argparse.ArgumentParser(description='Inspect the files of a lidar and print what it found.')
    parser.add_argument('inputs', nargs='+', help='Folders, files or glob patterns of the sweeps.')
    parser.add_argument('--name', default='lidar', help='The name of the configuration.')
    args = parser.parse_args()
    out = inspect(args.inputs, args.name)
    for note in out['notes']:
        print('-', note)
    print(json.dumps({k: v for k, v in out.items() if k != 'notes'}, indent=1, default=float)[:4000])


if __name__ == '__main__':
    main()
