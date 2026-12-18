# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The readers of Spindle: they turn a file of a dataset into the input of the codec. They are not part of the codec.

A reader is chosen by the section 'reader' of a configuration, and all its parameters are values of that section:
- format: the file format (see FORMATS). A new file format needs a new reader function here (a parser, as for any
  codec). A new lidar with a known format only needs a configuration.
- root: the folder of the dataset. A relative root is relative to the folder of datasets, which is set by the
  environment variable SPINDLE_ROOT. A root that starts with '/' or a drive letter is used as it is.
- folders: a list of glob patterns (relative to root) of the folders with the sweeps (for the formats with one file
  per sweep in a folder).
- intensity_scale: the stored intensity is multiplied by this and rounded to 0 to 255.
- laser_index: 'stored' (a field of the file), 'turns' (lasers stored one after the other, each a full turn: the number
  of turns, sweeps.rings_by_turns()), 'runs' (lasers stored one after the other, each a part of a turn, in parts of
  all lasers: the laser of every run by its elevation, laser_of_runs(); with run_shift every part is moved to the
  origin and the sweep has 'part_shifts'), 'elevation_rank' (the rank of the elevation peak in the sweep,
  sweeps.rings_by_elevation()), or 'firing_order' (files stored firing by firing in the order of the lasers, without
  the lasers that have no return: assign_lasers() with the laser model 'laser_model' of the configuration).
- repeated_firings: the file stores every firing twice in a row (View-of-Delft). The firing of every point is then
  returned as 'column'.
- order_rule: 'file' (the exact order of the file) or 'file_up_to_equal_times' (points with the same time may be
  swapped, and the reference is sorted by time, lidar and row, see apply_order_rule()), or 'time' (the order of the
  file carries no information, PhysicalAI-AV: that of its Draco coder, and the points are stored by time and laser).
- lidar: the lidar of a Waymo frame (format waymo_tfrecord): TOP (the default), or one of the four short-range lidars
  FRONT, SIDE_LEFT, SIDE_RIGHT and REAR.
A sweep is a dict with 'name', 'points' <np.float32: N, 5> (x, y, z in the frame of the lidar, intensity 0 to 255,
laser index), 'extra' (every other field of the file, see below), and where the file has them 'column' (the firing of
every point in an organized cloud, for the grid of the codec), 'time' (the time of every point, for the order rule) and
'lidars' (the poses of the lidars of a car, as (rotation, translation)). A dataset with two lidar models stores the
sweeps of both in one format (KITScenes: a Velodyne VLS-128 AP and a Hesai OT128). Its reader tells them apart by the
file and names the configuration of the lidar of every sweep ('config'), so that the sweep is coded with it
(codec.LidarConfig.for_sweep()).

'extra' holds every other per-point field of the file, as it is stored, in the order of the points. The codec codes
every one of them (channels.py), so no channel is dropped:
- time: the timestamp or time offset in ticks of the file (int64): KITScenes 2^-22 s (float64 seconds, all multiples of
  2^-22 s), TruckScenes microseconds (uint64), ZOD microseconds (int32), Argoverse 2 ns (offset_ns).
- column: the column of an organized cloud (KITScenes 1708 columns, Waymo 2650).
- sensor_id, sensor_specific_data: the two further fields of KITScenes (0 in the files we checked).
- elongation (the 8-bit value of the file), nlz (the no-label-zone flag, 1 inside, 0 outside): Waymo.
- pose: Waymo's pose of the car at the firing of every point, <np.float32: N, 6> (roll, pitch, yaw, x, y, z).
- return2: the second return of Waymo, {'mask': <bool: N> the points with a second return, 'xyz': <np.float32: M, 3>}.
  Its fields are return2_intensity (0 to 255, the map of the first return), return2_elongation and return2_nlz.
- no_return1: 1 for a point that is the second return of a pixel without a first return, else 0 (the short-range lidars
  of Waymo).
Cells without a return (x = y = z = 0 in KITScenes, range <= 0 in Waymo) are not points. Their fields hold no
measurement (reflectivity -1, range -1) and are not kept.

The dataset readers read the official layouts of the datasets: nuScenes, KITTI, KITTI-360, View-of-Delft, KITScenes,
TruckScenes, ZOD, Argoverse 2, Waymo and ONCE. Any other file of a common container is read by the generic reader
(read_generic()), whose section 'reader' is written by describe.py.
"""

import glob
import os
import pickle
from typing import List, Optional

import numpy as np

from . import sweeps
from .sweeps import quaternion_matrix, rings_by_elevation

DEFAULT_ROOT = os.environ.get('SPINDLE_ROOT', '')   # The folder that a relative root of a reader starts from.
CACHE_VERSION = 'all_fields_pose'    # Part of the cache key.
CACHE = os.environ.get('SPINDLE_CACHE')          # Optional folder to cache the read sweeps in.


def root_of(reader: dict) -> str:
    """ The folder of the dataset of a reader. """
    root = reader.get('root', '')
    if os.path.isabs(root) or (len(root) > 1 and root[1] == ':'):
        return root
    return os.path.join(DEFAULT_ROOT, root)


def spread(items: list, k: int, offset: float = 0.5) -> list:
    """ k items spread over a sorted list (sweeps.spread()), without repeating an item. """
    out = sweeps.spread(items, min(k, len(items)), offset)
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------------------------------------------------------------
# The files of a dataset.
# ---------------------------------------------------------------------------------------------------------------------

def list_sweeps(reader: dict) -> List[str]:
    """
    The sweeps of a dataset that a reader can read, sorted. A sweep is a path, or for Waymo '<segment file>#<frame>'.
    Some datasets give a sample spread over the dataset instead of every sweep, because listing every sweep is slow:
    every 20th frame of a Waymo segment, and one sweep per log or sequence (its middle sweep) of Argoverse 2, ONCE and
    KITScenes in its official layout.
    :param reader: The section 'reader' of a configuration.
    :return: The sweeps.
    """
    fmt, root = reader['format'], root_of(reader)
    if fmt == 'nuscenes_grid':
        return sorted(glob.glob(os.path.join(root, 'samples', 'LIDAR_TOP', '*.pcd.bin')) +
                      glob.glob(os.path.join(root, 'sweeps', 'LIDAR_TOP', '*.pcd.bin')))
    if fmt == 'kitscenes_parquet' and not os.path.isdir(os.path.join(root, reader['folders'][0])):
        return list_kitscenes(reader)
    if fmt in ('bin_xyzi', 'kitscenes_parquet') or (fmt == 'pcd' and 'fields' not in reader):
        ext = {'bin_xyzi': '.bin', 'kitscenes_parquet': '.parquet', 'pcd': '.pcd'}[fmt]
        folders = sorted({f for pattern in reader['folders'] for f in glob.glob(os.path.join(root, pattern))})
        return [os.path.join(folder, f) for folder in folders for f in sorted(os.listdir(folder)) if f.endswith(ext)]
    if fmt == 'zod_npy':
        # The official layout of ZOD: 100000 numbered frames. Listing them is slow, so a sweep is the frame folder.
        return [os.path.join(root, 'single_frames', '{:06d}'.format(i), 'lidar_velodyne') for i in range(100000)]
    if fmt == 'av2_feather':
        # The official layout of Argoverse 2. One sweep per log is enough to spread over the dataset: the sweep is the
        # log folder, and the file is picked on reading.
        split = os.path.join(root, 'train')
        return [os.path.join(split, log) for log in sorted(os.listdir(split))]
    if fmt == 'once_bin':
        # One sweep per sequence, as listing all 581 folders of frames is slow. The sweep is the folder, and the file
        # is picked on reading.
        return list_once(reader)
    if fmt in GENERIC:
        return list_generic(reader)
    if fmt == 'waymo_tfrecord':
        names = sorted(f for f in os.listdir(root) if f.endswith('.tfrecord'))
        return ['{}#{}'.format(os.path.join(root, n), i) for n in names for i in range(0, 198, 20)]
    raise ValueError('Unknown reader format ' + fmt)


def pick(reader: dict, k: int, offset: float = 0.5, exclude: Optional[List[str]] = None) -> List[str]:
    """
    k sweeps spread over a dataset.
    :param reader: The section 'reader' of a configuration.
    :param k: The number of sweeps.
    :param offset: Where in each of the k parts to pick (0.0 for the sweeps that the tables are fitted on, 0.5 for
                   the others).
    :param exclude: Sweeps that must not be picked (for example the sweeps that the tables are fitted on).
    :return: The sweeps.
    """
    items = list_sweeps(reader)
    if exclude:
        drop = set(exclude)
        items = [s for s in items if s not in drop]
    return spread(items, k, offset)


# ---------------------------------------------------------------------------------------------------------------------
# KITScenes logs: a sweep read directly from the tar archive of its log (the official layout, data/<split>/<log>.tar).
# ---------------------------------------------------------------------------------------------------------------------

# An optional folder to cache the index of every tar in (one small JSON per log). Without it the index is kept in
# memory only.
TAR_INDEX = os.environ.get('SPINDLE_TAR_INDEX')
_TAR_INDEX_MEMORY = {}
# The two top lidars of KITScenes by the layout of their files: the VLS-128 AP stores a sweep laser by laser, the OT128
# firing by firing.
KITSCENES_CONFIGS = {False: 'kitscenes_vls128', True: 'kitscenes_ot128'}



def _tar_header(block: bytes) -> Optional[tuple]:
    """
    One tar header (POSIX ustar).
    :param block: 512 bytes.
    :return: (name, size, type), or None if the block is not a valid ustar header.
    """
    if len(block) < 512 or block[257:262] != b'ustar':
        return None
    try:
        check = int(block[148:156].split(b'\0')[0].strip() or b'0', 8)
    except ValueError:
        return None
    if check != sum(block[:148]) + 8 * 32 + sum(block[156:512]):
        return None
    name = block[:100].split(b'\0')[0].decode('utf-8', 'replace')
    prefix = block[345:500].split(b'\0')[0].decode('utf-8', 'replace')
    if prefix:
        name = prefix + '/' + name
    raw = block[124:136]
    size = int.from_bytes(raw[1:], 'big') if raw[0] & 0x80 else int(raw.split(b'\0')[0].strip() or b'0', 8)
    return name, size, chr(block[156]) if block[156] else '0'


def _tar_next(offset: int, size: int) -> int:
    """ The offset of the header after a member whose header is at offset (the data is padded to 512 bytes). """
    return offset + 512 + (size + 511) // 512 * 512


def _tar_probe(f, offset: int, end: int, log: str) -> Optional[tuple]:
    """
    The first member header of a log's tar at or after an offset, found by its ustar magic and checksum (the name must
    begin with the log, which rules out a match in the data of a file).
    :param f: The open tar file.
    :param offset: Where to start (rounded up to 512 bytes).
    :param end: Where to stop.
    :param log: The log (the top folder of every member).
    :return: (offset, name, size, type), or None if there is no header before end.
    """
    pos = (offset + 511) // 512 * 512
    chunk = 1 << 20
    while pos < end:
        f.seek(pos)
        data = f.read(min(chunk, end - pos) + 512)
        if not data:
            return None
        i = data.find(b'ustar', 257)
        while i >= 0:
            start = i - 257
            if start % 512 == 0 and start + 512 <= len(data) and pos + start < end:
                h = _tar_header(data[start:start + 512])
                if h is not None and h[0].startswith(log):
                    return (pos + start,) + h
            i = data.find(b'ustar', i + 1)
        pos += chunk
    return None


def _tar_walk_folder(path: str, folder: str) -> dict:
    """
    The members of one folder of a log's tar, without reading the whole archive: the members of a KITScenes tar are
    sorted by their path, so the folder is found by a binary search over the offsets (_tar_probe()), and its members are
    then read header by header.
    :param path: The tar.
    :param folder: The folder in the log, e.g. 'lidar_top'.
    :return: {member name: [offset of the data, size]} of the regular files directly in the folder.
    """
    log = os.path.basename(path)[:-4]
    target = (log, folder)

    def key(name):
        return tuple(name.rstrip('/').split('/'))[:2]

    with open(path, 'rb') as f:
        end = os.fstat(f.fileno()).st_size
        first = _tar_probe(f, 0, 1024, log)
        if first is None or key(first[1]) >= target:
            raise ValueError('{}: no header of the log {} at the start'.format(path, log))
        lo, hi = first, end
        # Binary search: lo is a header before the folder, the folder starts before hi.
        while hi - lo[0] > (4 << 20):
            h = _tar_probe(f, (lo[0] + hi) // 2, hi, log)
            if h is None or key(h[1]) >= target:
                hi = (lo[0] + hi) // 2 if h is None else h[0]
            else:
                lo = h
        # Header by header from lo to the end of the folder.
        out, pos, h = {}, lo[0], lo[1:]
        while True:
            if h[2] in 'xgLK':
                raise ValueError('{}: a pax or long-name header at {}; not supported'.format(path, pos))
            k = key(h[0])
            if k > target:
                break
            parts = h[0].rstrip('/').split('/')
            if k == target and len(parts) == 3 and h[2] in '07':
                out[h[0]] = [pos + 512, h[1]]
            pos = _tar_next(pos, h[1])
            if pos + 512 > end:
                break
            f.seek(pos)
            h = _tar_header(f.read(512))
            if h is None:
                break                    # The end of the archive (blocks of zeros).
    return out


def tar_index(path: str, folder: str = 'lidar_top') -> dict:
    """
    The index of one folder of a log's tar, made once and cached in TAR_INDEX (with the size and time of the tar, so a
    changed tar is indexed again).
    :param path: The tar.
    :param folder: The folder in the log.
    :return: {member name: [offset of the data, size]}.
    """
    import json
    st = os.stat(path)
    stamp = [st.st_size, int(st.st_mtime)]
    mem_key = (os.path.normcase(os.path.abspath(path)), folder)
    if mem_key in _TAR_INDEX_MEMORY:
        return _TAR_INDEX_MEMORY[mem_key]
    cache = None
    if TAR_INDEX:
        parts = os.path.normpath(path).replace('\\', '/').split('/')
        cache = os.path.join(TAR_INDEX, '{}_{}.{}.json'.format(parts[-2], parts[-1][:-4], folder))
        if os.path.exists(cache):
            with open(cache) as fh:
                saved = json.load(fh)
            if saved.get('stamp') == stamp:
                _TAR_INDEX_MEMORY[mem_key] = saved['members']
                return saved['members']
    members = _tar_walk_folder(path, folder)
    if cache:
        os.makedirs(TAR_INDEX, exist_ok=True)
        tmp = cache + '.tmp{}'.format(os.getpid())
        with open(tmp, 'w') as fh:
            json.dump({'tar': path, 'folder': folder, 'stamp': stamp, 'members': members}, fh)
        os.replace(tmp, cache)
    _TAR_INDEX_MEMORY[mem_key] = members
    return members


def list_kitscenes(reader: dict) -> List[str]:
    """
    The logs of KITScenes in its official layout, data/<split>/<log>.tar, or as extracted folders <log>/lidar_top. A
    sweep is the log, and kitscenes_source() reads its middle sweep: listing every sweep of the 700 logs would mean
    reading the index of every tar.
    :param reader: The section 'reader' of a configuration.
    :return: The tars and folders, sorted.
    """
    root = root_of(reader)
    tars = glob.glob(os.path.join(root, 'data', '*', '*.tar'))
    folders = [os.path.dirname(f) for name in reader['folders'] for f in glob.glob(os.path.join(root, '*', name, ''))]
    return sorted(tars + folders)     # A folder is the lidar folder of a log, <log>/lidar_top.


def kitscenes_source(sweep: str, folder: str = 'lidar_top'):
    """
    The file of a KITScenes sweep: a path, or for a sweep in the tar of its log '<tar>#<member>' (the tar relative to
    the folder of datasets, e.g. 'kitscenes/data/val/<log>.tar#<log>/lidar_top/0000000000.parquet'), read directly from
    the tar: only that member is read (tar_index()). For a log of list_kitscenes() (a tar or a folder), its middle
    sweep.
    :param sweep: The sweep.
    :param folder: The lidar folder of the log, for the sweep of a tar (a log of list_kitscenes()).
    :return: The path, or the bytes of the member as a file object.
    """
    import io
    if os.path.isdir(sweep):
        return os.path.join(sweep, spread(sorted(f for f in os.listdir(sweep) if f.endswith('.parquet')), 1, 0.5)[0])
    if sweep.endswith('.tar'):
        members = sorted(m for m in tar_index(sweep, folder) if m.endswith('.parquet'))
        if not members:
            raise FileNotFoundError('{} has no {} sweep'.format(sweep, folder))
        sweep = sweep + '#' + spread(members, 1, 0.5)[0]
    if '#' not in sweep:
        return sweep
    path, member = sweep.split('#', 1)
    if not (os.path.isabs(path) or (len(path) > 1 and path[1] == ':')):
        path = os.path.join(DEFAULT_ROOT, path)
    folder = member.split('/')[1]
    index = tar_index(path, folder)
    if member not in index:
        raise FileNotFoundError('{} is not in {}'.format(member, path))
    offset, size = index[member]
    with open(path, 'rb') as f:
        f.seek(offset)
        data = f.read(size)
    if len(data) != size:
        raise OSError('{}: read {} of {} bytes'.format(sweep, len(data), size))
    return io.BytesIO(data)


# ---------------------------------------------------------------------------------------------------------------------
# Reading one sweep.
# ---------------------------------------------------------------------------------------------------------------------

def _laser_index(reader: dict, xyz: np.ndarray, stored: Optional[np.ndarray] = None) -> np.ndarray:
    """ The laser index of every point, see the module docstring. """
    how = reader.get('laser_index', 'stored')
    if how == 'stored':
        return stored.astype(np.float64) + reader.get('laser_offset', 0)
    if how == 'turns':
        return sweeps.rings_by_turns(xyz).astype(np.float64)
    if how == 'runs':
        return laser_of_runs(reader, xyz).astype(np.float64)
    if how == 'elevation_rank':
        return rings_by_elevation(xyz).astype(np.float64)
    if how == 'none':
        return np.zeros(len(xyz))                 # A lidar that does not spin (grid source 'points').
    raise ValueError('Unknown laser_index ' + how)


def laser_of_runs(reader: dict, xyz: np.ndarray, positions: bool = False):
    """
    The laser index of a file stored laser after laser, each laser a part of a turn (laser_index 'runs'): the runs of
    sweeps.runs_of_lasers(), and the laser of every run by its elevation (sweeps.lasers_of_runs(), with the elevations
    'run_elevations_deg' of the lasers of one part). With 'run_frame' {'rotvec', 'translation'} (the pose of the lidar
    in the frame of the points, where the two differ) the elevations are taken in the frame of the lidar.
    :param reader: The section 'reader' of a configuration.
    :param xyz: <np.float: N, 3>. The points in the order of the file.
    :param positions: Whether to return the position of every part too (in the frame of the points).
    :return: <np.int64: N>. The laser index. With positions also <np.float64: P, 3>, the position of every part.
    """
    xyz = xyz.astype(np.float64)
    rot, trans = np.eye(3), np.zeros(3)
    if 'run_frame' in reader:
        from scipy.spatial.transform import Rotation
        rot = Rotation.from_rotvec(reader['run_frame']['rotvec']).as_matrix()
        trans = np.asarray(reader['run_frame']['translation'], dtype=np.float64)
        xyz = (xyz - trans) @ rot
    run = sweeps.runs_of_lasers(xyz, jump_deg=float(reader.get('run_jump_deg', 20.0)))
    got = sweeps.lasers_of_runs(xyz, run, np.asarray(reader['run_elevations_deg'], dtype=np.float64), positions)
    if not positions:
        return got
    return got[0], got[1] @ rot.T + trans


def _intensity(reader: dict, value: np.ndarray) -> np.ndarray:
    """ The intensity scaled to 0 to 255 (see intensity_scale and intensity_map). """
    value = value.astype(np.float64)
    if reader.get('intensity_map') == 'tanh':
        value = np.tanh(np.maximum(value, 0))
    return np.clip(np.round(value * reader.get('intensity_scale', 1.0)), 0, 255)


def _cache_params(reader: dict) -> str:
    """
    The parameters of a reader as part of the cache key (ZOD: the same file read for different lidars), with the
    version of its format's reader (READER_VERSIONS), so that cached sweeps of another version are read again.
    :param reader: The section 'reader' of a configuration.
    :return: A short hash of the parameters.
    """
    import hashlib
    import json
    if reader.get('format') in READER_VERSIONS:
        reader = dict(reader, reader_version=READER_VERSIONS[reader['format']])
    return hashlib.md5(json.dumps(reader, sort_keys=True, default=str).encode()).hexdigest()[:8]


# The version of the reader of a format, part of the cache key. A new version makes the cached sweeps of that format
# invalid.
READER_VERSIONS = {'kitscenes_parquet': 2}


def read(reader: dict, sweep: str, num_lasers: Optional[int] = None) -> Optional[dict]:
    """
    Read one sweep, cached in SPINDLE_CACHE if it is set.
    :param reader: The section 'reader' of a configuration.
    :param sweep: A sweep of list_sweeps(), or the path of a cached sweep (a .pkl file in SPINDLE_CACHE).
    :param num_lasers: The number of laser indices of the configuration. If given, a laser index that the reader
                       recovered from the points never exceeds it (limit_lasers()).
    :return: The sweep (see the module docstring), or None if the file is missing.
    """
    path = None
    if sweep.endswith('.pkl') and os.path.isfile(sweep):
        path = sweep
    elif CACHE:
        key = sweep.replace(':', '').replace('/', '_').replace('\\', '_').replace('#', '_')
        path = os.path.join(CACHE, reader['format'] + '_' + CACHE_VERSION,
                            key[-150:] + '_' + _cache_params(reader) + '.pkl')
    if path and os.path.exists(path):
        with open(path, 'rb') as f:
            out = pickle.load(f)
    else:
        out = _read(reader, sweep)
        if path and out is not None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'wb') as f:
                pickle.dump(out, f)
    if out is not None and num_lasers is not None and reader.get('laser_index') in ('turns', 'elevation_rank'):
        out['points'][:, 4] = limit_lasers(out['points'][:, :3], out['points'][:, 4], num_lasers)
    return out


def limit_lasers(xyz: np.ndarray, ring: np.ndarray, num_lasers: int) -> np.ndarray:
    """
    A laser index recovered from the points (the turns or the elevation) never exceeds the lasers of the lidar. A file
    stored laser by laser can give one cluster more than there are lasers (KITTI-360: the last point of the last laser
    begins a new turn, 65 lasers). While there are too many, the smallest cluster is merged into its neighbour in the
    order of the index with the closer median elevation, and the lasers above it move down by one.
    :param xyz: <np.float32: N, 3>. The points.
    :param ring: <N>. The recovered laser index.
    :param num_lasers: The number of lasers.
    :return: <np.float32: N>. The laser index, 0 to num_lasers - 1.
    """
    ring = np.asarray(ring).astype(np.int64)
    count = int(ring.max()) + 1 if len(ring) else 0
    if count <= num_lasers:
        return ring.astype(np.float32)
    elevation = np.arctan2(xyz[:, 2].astype(np.float64), np.hypot(xyz[:, 0], xyz[:, 1]))
    while count > num_lasers:
        sizes = np.bincount(ring, minlength=count)
        small = int(np.argmin(sizes))
        if sizes[small] > 0:
            median = {r: np.median(elevation[ring == r]) for r in (small - 1, small, small + 1)
                      if 0 <= r < count and sizes[r] > 0}
            target = min((r for r in median if r != small), key=lambda r: abs(median[r] - median[small]))
            ring[ring == small] = target
        ring[ring > small] -= 1          # An empty index (or the merged cluster): the lasers above it move down.
        count -= 1
    return ring.astype(np.float32)


NUSCENES_LASERS = 32        # The HDL-32E of nuScenes: every firing of the file has 32 points.
NEAR_RADIUS = 1.0           # The rule of the nuScenes devkit: points with |x| < 1 m and |y| < 1 m are removed.


def nuscenes_grid(raw: np.ndarray) -> tuple:
    """
    The firing x laser grid of a nuScenes sweep, which Spindle codes. The points that the devkit removes (|x| < 1 m and
    |y| < 1 m: the car itself and the missing returns, which nuScenes stores at the sensor) become placeholders at the
    sensor position of their firing, with intensity 0 and the laser kept. The decoder drops them again
    (codec.from_grid).
    :param raw: <np.float32: N, 5>. The points of the file: x, y, z, intensity, laser.
    :return: The grid <np.float32: N, 5>, and the points that are kept <np.float32: M, 5> (the decoded sweep).
    """
    from .direction import fit_origins, origins
    near = (np.abs(raw[:, 0]) < NEAR_RADIUS) & (np.abs(raw[:, 1]) < NEAR_RADIUS)
    num_firings = len(raw) // NUSCENES_LASERS
    grid = raw[:, :3].reshape(num_firings, NUSCENES_LASERS, 3).astype(np.float32)
    origin = origins(fit_origins(grid), num_firings).astype(np.float32)
    out = raw.copy()
    out[near, :3] = np.repeat(origin, NUSCENES_LASERS, axis=0)[near]
    out[near, 3] = 0
    return out, raw[~near]


def _read(reader: dict, sweep: str) -> Optional[dict]:
    """
    Read one sweep from the dataset, without the cache.
    :param reader: The section 'reader' of a configuration.
    :param sweep: A sweep of list_sweeps().
    :return: The sweep (see the module docstring), or None if the file is missing.
    """
    fmt = reader['format']
    if fmt == 'nuscenes_grid':
        # nuScenes: float32 x, y, z, intensity, laser, 32 points per firing (see nuscenes_grid()).
        if not os.path.isfile(sweep):
            return None
        grid, kept = nuscenes_grid(np.fromfile(sweep, dtype=np.float32).reshape(-1, 5))
        return {'name': sweep, 'points': grid, 'original': kept, 'extra': {}}
    if fmt == 'bin_xyzi':
        # KITTI, KITTI-360, View-of-Delft: float32 x, y, z, reflectance (and more columns if 'columns' says so).
        pts = np.fromfile(sweep, dtype=np.float32).reshape(-1, reader.get('columns', 4))
        pts = sweeps.finite(pts)
        if reader.get('drop_origin', False):
            pts = pts[np.any(pts[:, :3] != 0, axis=1)]
        out = {'name': sweep}
        if reader.get('repeated_firings', False):
            # Every firing is stored twice (View-of-Delft): the firing of every point is known from the file.
            model = reader['laser_model']
            num_lasers = len(model['elevation'])
            index, firing, lens = unique_firings(pts, num_lasers)
            check_firings(sweep, lens, num_lasers)
            copy = index + np.repeat(lens, lens)
            ring = np.empty(len(pts))
            column = np.empty(len(pts), dtype=np.int64)
            column[index] = column[copy] = firing
            if reader.get('laser_index') == 'firing_order':
                lab = assign_lasers(np.ascontiguousarray(pts[index, :3], dtype=np.float64),
                                    np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64), lens.astype(np.int64),
                                    np.array(model['elevation']), np.array(model['height']), np.array(model['azimuth']),
                                    float(reader.get('azimuth_weight', 0.1)))
                ring[index] = ring[copy] = lab
            else:
                ring = _laser_index(reader, pts[:, :3])
            out['column'] = column
        else:
            ring = _laser_index(reader, pts[:, :3], pts[:, reader['laser_column']] if 'laser_column' in reader else None)
        out['points'] = np.column_stack([pts[:, :3], _intensity(reader, pts[:, 3]), ring]).astype(np.float32)
        out['extra'] = {}            # x, y, z and the reflectance are all the file has.
        if pts.shape[1] > 4:
            raise ValueError('{} has {} fields; Spindle codes only 4 of this format'.format(sweep, pts.shape[1]))
        return out
    if fmt == 'kitscenes_parquet':
        import pyarrow.parquet as pq
        f = pq.ParquetFile(kitscenes_source(sweep, reader['folders'][0]))
        meta = f.schema_arrow.metadata
        res = float(meta[b'discretization_resolution'])
        width = int(meta[b'pcl_width'])
        t = f.read()
        known = {'x', 'y', 'z', 'reflectivity', 'ring', 'timestamp', 'sensor_id', 'sensor_specific_data'}
        if set(t.column_names) != known:
            raise ValueError('{}: unexpected fields {}'.format(sweep, sorted(set(t.column_names) ^ known)))
        xyz = np.column_stack([t[c].to_numpy().astype(np.float64) * res for c in ('x', 'y', 'z')])
        keep = np.any(xyz != 0, axis=1)          # x = y = z = 0: no return.
        ring = t['ring'].to_numpy()
        pts = np.column_stack([xyz, _intensity(reader, t['reflectivity'].to_numpy()), _laser_index(reader, xyz, ring)])
        # The VLS-128 AP is stored row by row (a row per laser), the OT128 firing by firing (a firing per pcl_height
        # rows). The layout is that of the file: the laser changes from one point to the next only firing by firing
        # (in every point of an OT128 file, in about 1 of 1,000 of a VLS-128 file). A folder of KITScenes can hold
        # sweeps of both lidars, so the sweep also names the configuration of its lidar.
        by_firing = bool(np.mean(ring[1:] != ring[:-1]) > 0.5) if len(ring) > 1 else bool(reader.get('by_firing'))
        column = (np.arange(len(xyz)) // int(meta[b'pcl_height']) if by_firing
                  else np.arange(len(xyz)) % width)[keep]
        # The timestamp (float64 seconds) is a multiple of 2^-22 s (238 ns), and is kept as these integer ticks.
        ticks = t['timestamp'].to_numpy()[keep] * 2.0 ** 22
        if np.any(ticks != np.round(ticks)):
            raise ValueError('{}: a timestamp is not a multiple of 2^-22 s'.format(sweep))
        extra = {'time': ticks.astype(np.int64), 'column': column,
                 'sensor_id': t['sensor_id'].to_numpy()[keep].astype(np.int64),
                 'sensor_specific_data': t['sensor_specific_data'].to_numpy()[keep].astype(np.int64)}
        out = {'name': sweep, 'points': pts[keep].astype(np.float32), 'column': column, 'extra': extra}
        if not reader.get('own_config'):
            out['config'] = KITSCENES_CONFIGS[by_firing]     # own_config: a lidar of its own (not the VLS-128 or OT128).
        return out
    if fmt == 'pcd' and 'fields' not in reader:
        # MAN TruckScenes (a configuration made by fit uses the generic reader below).
        f = read_pcd_fields(sweep)
        if set(f) != {'x', 'y', 'z', 'intensity', 'timestamp'}:
            raise ValueError('{}: unexpected fields {}'.format(sweep, sorted(f)))
        pts = np.column_stack([f['x'], f['y'], f['z'], f['intensity']]).astype(np.float32)
        keep = np.isfinite(pts).all(axis=1)
        pts = pts[keep]
        ring = _laser_index(reader, pts[:, :3])
        return {'name': sweep, 'points': np.column_stack([pts[:, :3], _intensity(reader, pts[:, 3]), ring])
                .astype(np.float32), 'extra': {'time': f['timestamp'][keep].astype(np.int64)}}
    if fmt == 'zod_npy':
        # A sweep is the folder lidar_velodyne of a frame (as list_sweeps() gives it) or the file in it.
        if os.path.isdir(sweep):
            # Any case: a Windows share may show the short names (050000~1.NPY).
            files = sorted(f for f in os.listdir(sweep) if f.lower().endswith('.npy'))
            if not files:
                return None
            path = os.path.join(sweep, files[0])
        elif os.path.isfile(sweep):
            path = sweep
        else:
            return None
        a = np.load(path)
        if set(a.dtype.names) != {'timestamp', 'x', 'y', 'z', 'intensity', 'diode_index'}:
            raise ValueError('{}: unexpected fields {}'.format(path, a.dtype.names))
        pts = np.column_stack([a['x'], a['y'], a['z'], _intensity(reader, a['intensity']),
                               _laser_index(reader, None, a['diode_index'])])
        # The lidars of the file by their diode index: 1 to 128 the VLS-128, 129 to 160 the two VLP-16 side lidars.
        keep = ((a['diode_index'] >= reader.get('min_laser_field', 1))
                & (a['diode_index'] <= reader.get('max_laser_field', 128)) & np.isfinite(pts).all(axis=1))
        time = a['timestamp'][keep].astype(np.int64)
        out = {'name': sweep, 'points': pts[keep].astype(np.float32), 'time': time, 'extra': {'time': time}}
        if isinstance(reader.get('lidar_poses'), dict):
            out['lidars'] = fit_lidar_poses(out['points'][:, :3], out['points'][:, 4].astype(np.int64),
                                            reader['lidar_poses'])
        return out
    if fmt == 'av2_feather':
        import pyarrow.feather as feather
        if sweep.endswith('.feather'):
            # One file of a log, in the official layout of Argoverse 2: <log>/sensors/lidar/<file>.
            folder, path = os.path.split(sweep)
            sweep = os.path.dirname(os.path.dirname(folder))
        else:
            # A log: its middle file.
            folder = os.path.join(sweep, 'sensors', 'lidar')
            path = spread(sorted(os.listdir(folder)), 1, 0.5)[0]
        cal = feather.read_table(os.path.join(sweep, 'calibration', 'egovehicle_SE3_sensor.feather'))
        names = cal['sensor_name'].to_pylist()
        t = feather.read_table(os.path.join(folder, path))
        if set(t.column_names) != {'x', 'y', 'z', 'intensity', 'laser_number', 'offset_ns'}:
            raise ValueError('{}: unexpected fields {}'.format(path, t.column_names))
        pts = np.column_stack([t[c].to_numpy().astype(np.float64) for c in ('x', 'y', 'z', 'intensity', 'laser_number')])
        pts[:, 3] = _intensity(reader, pts[:, 3])
        keep = np.isfinite(pts).all(axis=1)
        lidars = []
        for which in reader.get('lidar_names', ['up_lidar', 'down_lidar']):
            i = names.index(which)
            v = {c: cal[c][i].as_py() for c in ('qw', 'qx', 'qy', 'qz', 'tx_m', 'ty_m', 'tz_m')}
            lidars.append((quaternion_matrix(v['qw'], v['qx'], v['qy'], v['qz']),
                           np.array([v['tx_m'], v['ty_m'], v['tz_m']])))
        time = t['offset_ns'].to_numpy()[keep].astype(np.int64)
        return {'name': os.path.join(folder, path), 'points': pts[keep].astype(np.float32), 'time': time,
                'extra': {'time': time}, 'lidars': lidars}
    if fmt == 'waymo_tfrecord':
        from . import waymo
        if '#' not in sweep:
            raise ValueError('{}: give a Waymo sweep as <segment file>#<frame>, e.g. {}#0'.format(sweep, sweep))
        segment, index = sweep.rsplit('#', 1)
        return read_waymo_top(waymo, segment, int(index), sweep, reader.get('lidar', 'TOP'))
    if fmt == 'once_bin':
        return read_once(reader, sweep)
    if fmt in GENERIC:
        return read_generic(reader, sweep)
    raise ValueError('Unknown reader format ' + fmt)


def fit_lidar_poses(xyz: np.ndarray, laser: np.ndarray, spec: dict) -> List[tuple]:
    """
    The poses of the lidars of a file that does not store them (ZOD: the two VLP-16 side lidars, whose mounting differs
    from car to car). The pose of every lidar is fitted to its points: the rotation and translation for which the
    elevation of every point in the frame of the lidar is the elevation of its laser (from the data sheet). On ZOD the
    fit is exact (the median error of the elevation is below 1e-6 degrees). With 'fit': 'rotation' only the rotation is
    fitted, and the translation stays that of 'initial': the elevations leave the position of a lidar whose lasers lie
    near the horizon open (nuPlan's Pandar20P), so it is fitted once with the azimuths (fit_lidars_with_reader.py).
    :param xyz: <np.float: N, 3>. The points in the frame of the file.
    :param laser: <np.int64: N>. The laser index of every point.
    :param spec: 'fit' ('elevation' or 'rotation'), 'lasers_per_lidar', 'first_laser' (the laser index of laser 0 of
                 the first lidar), 'elevations_deg' (of the lasers of one lidar, or a list per lidar for lidars of
                 several models, nuPlan and nuReasoning) and 'initial' (a start pose of every lidar: 'rotvec' and
                 'translation').
    :return: [(<3, 3> rotation, <3> translation)] of every lidar.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    num = int(spec['lasers_per_lidar'])
    elevations = np.radians(np.array(spec['elevations_deg'], dtype=np.float64))
    rotation_only = spec.get('fit') == 'rotation'
    out = []
    for i, start in enumerate(spec['initial']):
        elevation = elevations[i] if elevations.ndim == 2 else elevations
        local = laser - int(spec['first_laser']) - i * num
        m = np.flatnonzero((local >= 0) & (local < num))
        m = m[::max(1, len(m) // 5000)]
        p, j = xyz[m].astype(np.float64), local[m]
        fixed = np.asarray(start['translation'], dtype=np.float64)

        def residual(x):
            q = (p - (fixed if rotation_only else x[3:])) @ Rotation.from_rotvec(x[:3]).as_matrix()
            return np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])) - elevation[j]
        x0 = np.asarray(start['rotvec'], dtype=np.float64) if rotation_only else np.r_[start['rotvec'], fixed]
        x = least_squares(residual, x0, loss='soft_l1', f_scale=1e-3).x
        out.append((Rotation.from_rotvec(x[:3]).as_matrix(), fixed.copy() if rotation_only else x[3:].copy()))
    return out


def read_pcd_fields(path: str) -> dict:
    """
    Every field of a PCD file (binary or binary_compressed), as stored.
    :param path: The file.
    :return: {field: <N> values}.
    """
    from .pcd import lzf_decompress
    with open(path, 'rb') as f:
        data = f.read()
    end = data.index(b'DATA ')
    header = data[:end].decode('ascii').split('\n')
    kind = data[end:data.index(b'\n', end)].split()[1].decode()
    body = data[data.index(b'\n', end) + 1:]

    def value(key):
        return next(line.split()[1:] for line in header if line.startswith(key))
    fields, types = value('FIELDS'), value('TYPE')
    sizes = [int(x) for x in value('SIZE')]
    n = int(value('POINTS')[0])
    dtypes = [np.dtype({'F': 'f', 'U': 'u', 'I': 'i'}[t] + str(s)) for t, s in zip(types, sizes)]
    if kind == 'binary_compressed':
        comp, raw = np.frombuffer(body[:8], dtype=np.uint32)
        flat = lzf_decompress(np.frombuffer(body[8:8 + comp], dtype=np.uint8), raw).tobytes()
        out, offset = {}, 0
        for name, dt in zip(fields, dtypes):     # One field after the other.
            out[name] = np.frombuffer(flat[offset:offset + n * dt.itemsize], dtype=dt)
            offset += n * dt.itemsize
        return out
    rec = np.frombuffer(body[:n * sum(sizes)], dtype=np.dtype(list(zip(fields, dtypes))))
    return {name: rec[name] for name in fields}


def read_waymo_top(waymo, segment: str, index: int, name: str, lidar: str = 'TOP') -> Optional[dict]:
    """
    The top lidar of one Waymo frame with every field of its range images: the first return as the points (as
    waymo.sweep_from_top() computes them), and as extra channels its column, elongation and no-label-zone flag and the
    second return (x, y, z by the same formula, intensity, elongation, no-label-zone flag).
    The range images have 4 channels: range (m, -1 without a return), intensity (no upper bound), elongation (8 bits,
    0 to 1.49) and the no-label-zone flag (1 inside, -1 outside). The pose of every pixel (range_image_top_pose: the
    pose of the car at the firing, roll, pitch, yaw, x, y, z, for the motion compensation of the devkit) is the extra
    channel 'pose'. Not kept: the camera projection of every pixel (from the calibration) and the segmentation labels
    (annotations).
    The reader option 'lidar' reads one of the four short-range lidars instead (range images of 200 x 600 pixels) with
    the same fields. Waymo stores no pose of every pixel for them, so their sweeps have no channel 'pose'. They have
    second returns without a first return (up to 90% of the second returns of a sweep): such a return is a point of the
    sweep with the flag 'no_return1' (1, and 0 for the other points), not a second return.
    :param waymo: The module waymo.py of this package.
    :param segment: The TFRecord file.
    :param index: The frame.
    :param name: The name of the sweep.
    :param lidar: The lidar: TOP, or a short-range lidar (FRONT, SIDE_LEFT, SIDE_RIGHT, REAR).
    :return: The sweep, or None if the file has fewer frames.
    """
    from .waymo import matrix_float, proto_fields, tfrecord
    if lidar not in waymo.LIDARS:
        raise ValueError('Unknown Waymo lidar {}, use one of {}'.format(lidar, ', '.join(waymo.LIDARS)))
    number = waymo.LIDARS[lidar]
    frame = tfrecord(segment, index)
    if frame is None:
        return None
    top, second, pose = None, None, None
    for num, wire, value in proto_fields(memoryview(frame)):
        if num != 5:                                    # Frame.lasers.
            continue
        fields = list(proto_fields(value))
        if not any(n == 1 and v == number for n, w, v in fields):
            continue
        for n2, w2, image in fields:
            if n2 == 3:                                 # Laser.ri_return2.
                for n3, w3, blob in proto_fields(image):
                    if n3 == 2:
                        second = matrix_float(bytes(blob))
            elif n2 == 2:                               # Laser.ri_return1.
                for n3, w3, blob in proto_fields(image):
                    if n3 == 4:                         # RangeImage.range_image_pose_compressed.
                        pose = matrix_float(bytes(blob))
    top = waymo.read_top(segment, index, number)
    first = top['range_image']
    second_only = (second[..., 0] > 0) & ~(first[..., 0] > 0)
    if number != waymo.TOP:
        # A short-range lidar has second returns without a first return. Such a return is a point of the sweep (with
        # the flag no_return1), not a second return.
        first = np.where(second_only[..., None], second, first)
        second = np.where(second_only[..., None], np.float32(-1), second)
        top = dict(top, range_image=first)
    s = waymo.sweep_from_top(top, name)
    rows, cols = np.nonzero(first[..., 0] > 0)
    if len(rows) != len(s['points']):
        raise ValueError('{}: a point of the first return is not finite'.format(name))
    valid2 = second[..., 0] > 0
    if (valid2 & ~(first[..., 0] > 0)).any():
        raise ValueError('{}: a second return without a first return'.format(name))
    s2 = waymo.sweep_from_top(dict(top, range_image=second), name)
    step = float(np.float32(ELONGATION_MAX)) / 255
    extra = {'column': s['column'], 'elongation': np.round(first[rows, cols, 2] / step).astype(np.int64),
             'nlz': (first[rows, cols, 3] > 0).astype(np.int64), 'return2': {'mask': valid2[rows, cols],
                                                                            'xyz': s2['points'][:, :3]}}
    r2, c2 = np.nonzero(valid2)
    extra['return2_intensity'] = s2['points'][:, 3].astype(np.int64)
    extra['return2_elongation'] = np.round(second[r2, c2, 2] / step).astype(np.int64)
    extra['return2_nlz'] = (second[r2, c2, 3] > 0).astype(np.int64)
    # The pose of the car at the firing of every pixel (roll, pitch, yaw, x, y, z), as stored (float32). Only the top
    # lidar has it.
    if pose is not None:
        extra['pose'] = pose[rows, cols].astype(np.float32)
    if number != waymo.TOP:
        extra['no_return1'] = second_only[rows, cols].astype(np.int64)
    for key, image in (('elongation', first[rows, cols, 2]), ('return2_elongation', second[r2, c2, 2])):
        if np.abs(extra[key] * step - image).max(initial=0) > 1e-6:
            raise ValueError('{}: the elongation is not on the 8-bit grid'.format(name))
    return {'name': name, 'points': s['points'], 'column': s['column'], 'extra': extra}


ELONGATION_MAX = 1.493107    # The largest elongation of Waymo: 255 steps of the 8-bit value.


# ---------------------------------------------------------------------------------------------------------------------
# Files stored firing by firing, with every firing twice (View-of-Delft).
# ---------------------------------------------------------------------------------------------------------------------

from numba import njit  # noqa: E402


@njit(cache=True)
def repeated_blocks(points, max_len):
    """
    Split a file that stores every firing twice in a row (the points of the firing, then the same points again) into
    its firings. View-of-Delft stores its HDL-64 S3 this way (dual return, both returns the same).
    :param points: <np.float32: N, C>. The points in the order of the file.
    :param max_len: The largest number of points of a firing (the number of lasers).
    :return: (<np.int64: F> the start of every firing, <np.int64: F> its number of points, the number of points
              explained. If this is less than N, the file does not follow the pattern from there on).
    """
    n = len(points)
    starts = np.empty(n, np.int64)
    lens = np.empty(n, np.int64)
    b = 0
    i = 0
    while i < n:
        found = 0
        for m in range(1, max_len + 1):
            if i + 2 * m > n:
                break
            same = True
            for t in range(m):
                for c in range(points.shape[1]):
                    if points[i + t, c] != points[i + m + t, c]:
                        same = False
                        break
                if not same:
                    break
            if same:
                found = m
                break
        if found == 0:
            return starts[:b], lens[:b], i
        starts[b] = i
        lens[b] = found
        b += 1
        i += 2 * found
    return starts[:b], lens[:b], n


def check_firings(path: str, lens: np.ndarray, num_lasers: int) -> None:
    """
    assign_lasers() gives every point of a firing its own laser: a firing with more points than the lasers of the model
    (two firings that no jump of the elevation separates, for example) is not a firing of this lidar.
    :raises ValueError: If a firing has more points than there are lasers.
    """
    if len(lens) and lens.max() > num_lasers:
        raise ValueError('{}: a firing has {} points, the laser model has {} lasers'.format(
            path, lens.max(), num_lasers))


@njit(cache=True)
def assign_lasers(xyz, starts, lens, elevation, height, azimuth, az_weight):
    """
    The laser of every point of files stored firing by firing in the order of the lasers, without the lasers that have
    no return: the points of a firing get increasing lasers, chosen to fit the laser model best (dynamic programming).
    The cost of laser j for a point is the difference between its elevation seen from the height of the laser and the
    elevation of the laser, plus az_weight times the difference of its azimuth from the firing azimuth and the azimuth
    offset of the laser (in degrees).
    :param xyz: <np.float64: M, 3>. The points of the firings (every firing once).
    :param starts: <np.int64: F>. The first point of every firing in xyz.
    :param lens: <np.int64: F>. The number of points of every firing.
    :param elevation: <np.float64: L>. The elevation of every laser, in degrees.
    :param height: <np.float64: L>. The height of every laser above the origin, in meters.
    :param azimuth: <np.float64: L>. The azimuth offset of every laser, in degrees.
    :param az_weight: The weight of the azimuth in the cost.
    :return: <np.int64: M>. The laser of every point.
    """
    num = len(elevation)
    out = np.empty(len(xyz), np.int64)
    for f in range(len(starts)):
        s = starts[f]
        m = lens[f]
        el = np.empty((m, num))
        az = np.empty(m)
        for i in range(m):
            x, y, z = xyz[s + i, 0], xyz[s + i, 1], xyz[s + i, 2]
            rho = np.sqrt(x * x + y * y)
            az[i] = np.degrees(np.arctan2(y, x))
            for j in range(num):
                el[i, j] = abs(np.degrees(np.arctan2(z - height[j], rho)) - elevation[j])
        # The firing azimuth, roughly: the median azimuth of the points minus the mean offset of the lasers.
        ref = np.median(az) - np.mean(azimuth)
        cost = np.full((m + 1, num + 1), 1e18)
        take = np.zeros((m + 1, num + 1), np.bool_)
        for j in range(num + 1):
            cost[0, j] = 0.0
        for i in range(1, m + 1):
            for j in range(i, num + 1):
                d = az[i - 1] - azimuth[j - 1] - ref
                d = (d + 180.0) % 360.0 - 180.0
                a = cost[i - 1, j - 1] + el[i - 1, j - 1] + az_weight * abs(d)
                if a <= cost[i, j - 1]:
                    cost[i, j] = a
                    take[i, j] = True
                else:
                    cost[i, j] = cost[i, j - 1]
        i = m
        j = num
        while i > 0:
            if take[i, j]:
                out[s + i - 1] = j - 1
                i -= 1
            j -= 1
    return out


def unique_firings(points: np.ndarray, max_len: int) -> tuple:
    """
    The firings of a file that stores every firing twice (repeated_blocks()), every firing once.
    :param points: <np.float32: N, C>. The points in the order of the file.
    :param max_len: The number of lasers.
    :return: (<np.int64: M> the index in the file of the first copy of every point, <np.int64: M> its firing,
              <np.int64: F> the number of points of every firing).
    """
    starts, lens, end = repeated_blocks(np.ascontiguousarray(points), max_len)
    if end != len(points):
        raise ValueError('The file does not store every firing twice (from point {} of {})'.format(end, len(points)))
    index = np.concatenate([np.arange(s, s + m) for s, m in zip(starts, lens)])
    return index, np.repeat(np.arange(len(lens)), lens), lens


def fit_firing_order_model(reader: dict, names: List[str], num_lasers: int) -> dict:
    """
    The laser model of assign_lasers(), from the firings with a point of every laser (their lasers are known: the
    order of the file). Per laser: the elevation and the height by least squares (z = h + rho tan E, then refit
    without the largest residuals), and the azimuth offset from the mean azimuth of the firing.
    :param reader: The section 'reader' of a configuration.
    :param names: The sweeps to fit on.
    :param num_lasers: The number of lasers.
    :return: {'elevation': [...], 'height': [...], 'azimuth': [...] (degrees, meters), 'firings': the number used}.
    """
    rows = [[] for _ in range(num_lasers)]
    count = 0
    for name in names:
        if reader['format'] in GENERIC:
            pts = generic_points(reader, name)[0]
            pts, index, firing, lens = generic_firings(reader, pts, num_lasers)
        elif reader['format'] == 'once_bin':
            # ONCE: every firing once, found by the jumps of the elevation (split_firings()).
            pts = np.fromfile(once_file(name), dtype=np.float32).reshape(-1, 4)
            index, firing, lens = split_firings(pts[:, :3], reader.get('firing_jump_deg', 1.0))
        else:
            pts = np.fromfile(name, dtype=np.float32).reshape(-1, reader.get('columns', 4))
            index, firing, lens = unique_firings(pts, num_lasers)
        xyz = pts[index, :3].astype(np.float64)
        starts = np.r_[0, np.cumsum(lens)[:-1]]
        for s, m in zip(starts, lens):
            if m != num_lasers:
                continue
            count += 1
            p = xyz[s:s + m]
            az = np.arctan2(p[:, 1], p[:, 0])
            ref = np.arctan2(np.sin(az).mean(), np.cos(az).mean())
            for j in range(m):
                rows[j].append((np.hypot(p[j, 0], p[j, 1]), p[j, 2], np.degrees((az[j] - ref + np.pi) % (2 * np.pi) - np.pi)))
    elevation, height, azimuth = [], [], []
    for j in range(num_lasers):
        a = np.array(rows[j])
        design = np.column_stack([np.ones(len(a)), a[:, 0]])
        coef = np.linalg.lstsq(design, a[:, 1], rcond=None)[0]
        for _ in range(2):
            res = np.abs(a[:, 1] - design @ coef)
            keep = res <= 3 * np.median(res) + 1e-6
            coef = np.linalg.lstsq(design[keep], a[keep, 1], rcond=None)[0]
        height.append(float(coef[0]))
        elevation.append(float(np.degrees(np.arctan(coef[1]))))
        azimuth.append(float(np.median(a[:, 2])))
    return {'elevation': elevation, 'height': height, 'azimuth': azimuth, 'firings': count}


def apply_order_rule(sweep: dict, config) -> dict:
    """
    The reference order of a sweep under the order rule of the configuration. With 'file_up_to_equal_times' the points
    of a time are sorted by lidar and row (the tie break of the codec), so the rule is checked point by point.
    :param sweep: A sweep of read().
    :param config: The LidarConfig.
    :return: The sweep, sorted if needed. A sorted sweep has 'order': the position in the file of every point.
    """
    if config['reader'].get('order_rule', 'file') != 'file_up_to_equal_times' or 'time' not in sweep:
        return sweep
    ring = sweep['points'][:, 4].astype(np.int64)
    part, lidar, row = np.zeros_like(ring), np.zeros_like(ring), np.zeros_like(ring)
    if 'parts' in config.data:
        # A file with lidars of several models: by time, part (model), lidar, row.
        parts = [(config.load_part(p['config']), p['lasers'][0], p['lasers'][1]) for p in config['parts']]
    else:
        parts = [(config, 0, int(ring.max()) + 1)]
    for k, (sub, lo, hi) in enumerate(parts):
        ring_of_row = np.array(sub['lasers']['ring_of_row'], dtype=np.int64)
        num_lasers = len(ring_of_row)
        row_of = np.zeros(int(ring_of_row.max()) + 1, dtype=np.int64)
        row_of[ring_of_row] = np.arange(num_lasers)
        m = (ring >= lo) & (ring < hi)
        local = ring[m] - lo
        part[m], lidar[m], row[m] = k, local // num_lasers, row_of[local % num_lasers]
    perm = np.lexsort((row, lidar, part, sweep['time']))
    out = dict(sweep)
    out['points'], out['time'], out['order'] = sweep['points'][perm], sweep['time'][perm], perm
    if 'column' in sweep:
        out['column'] = sweep['column'][perm]
    if any(not isinstance(v, np.ndarray) or len(v) != len(perm) for v in sweep.get('extra', {}).values()):
        raise ValueError('Only per-point extra channels can be sorted by the order rule')
    out['extra'] = {k: v[perm] for k, v in sweep.get('extra', {}).items()}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The generic reader: any file of a common container (formats.py), described by the section 'reader' that
# describe.py writes.
# ---------------------------------------------------------------------------------------------------------------------

GENERIC = ('bin', 'pcd', 'ply', 'las', 'npy', 'npz', 'parquet', 'feather', 'pandas', 'draco_parquet', 'ncore_zarr')


def time_ticks(values: np.ndarray, ticks: float) -> Optional[np.ndarray]:
    """
    The stored times as integer ticks: the time times `ticks` (describe.time_rule()).
    Integers are taken exactly (float64 cannot hold every int64, such as nanoseconds since 1970). With a binary tick
    (a power of two) a float time must be exactly on the tick. With a decimal tick it may be off by the rounding of the
    stored float, at most 2 steps of its type: 3e-6 s times 1e6 is not exactly 3, and a float32 time of 0.1 s is only
    within 7e-9 s of 0.1. Either way the tick is fine enough to give back the stored float.
    :param values: <N> the times as stored (any integer or float type).
    :param ticks: The ticks per stored unit.
    :return: <np.int64: N> the ticks, or None if a time is not on the tick.
    """
    v = np.asarray(values)
    if v.dtype.kind in 'iub' and ticks == 1.0:
        return v.astype(np.int64)
    t = v.astype(np.float64) * ticks
    r = np.round(t)
    if not np.all(np.abs(r) < 2.0 ** 62):
        return None
    if np.log2(ticks) == np.round(np.log2(ticks)):
        ok = np.all(t == r)
    else:
        step = np.spacing(np.abs(v)).astype(np.float64) if v.dtype.kind == 'f' else 0.0
        ok = np.all(np.abs(t - r) <= np.minimum(2 * step * ticks + np.spacing(np.abs(t)), 0.25))
    return r.astype(np.int64) if ok else None


def extra_values(values: np.ndarray) -> np.ndarray:
    """
    The values of an extra field for the codec: integers (and floats that are all integers) as int64, other floats in
    their stored type, float32 or float64.
    :param values: <N> the values as stored.
    :return: <N> the values.
    """
    v = np.asarray(values)
    if v.dtype.kind in 'iub' or (np.all(np.isfinite(v)) and np.all(v == np.round(v))):
        return v.astype(np.int64)
    return v.astype(np.float64 if v.dtype == np.float64 else np.float32)


def list_generic(reader: dict) -> List[str]:
    """
    The sweeps of a generic reader: every file with the extension 'extension' in the folders (glob patterns relative to
    root), or with 'one_per_folder' one sweep per folder (the folder, whose middle file is read). With 'numbered'
    {'pattern', 'count'} the folders are numbered (ZOD: 100000 folders, too many to list): pattern.format(i).
    :param reader: The section 'reader' of a configuration.
    :return: The sweeps, sorted.
    """
    root = root_of(reader)
    if 'numbered' in reader:
        return [os.path.join(root, reader['numbered']['pattern'].format(i)) for i in range(reader['numbered']['count'])]
    folders = sorted({f for pattern in reader.get('folders', ['']) for f in expand(root, pattern)})
    if reader.get('one_per_folder', False):
        return folders
    ext = reader['extension']
    files = [os.path.join(folder, f) for folder in folders if os.path.isdir(folder)
             for f in sorted(os.listdir(folder)) if f.endswith(ext)]
    if reader['format'] == 'draco_parquet':
        # One sweep per row (PhysicalAI-AV: one spin per row of a clip): '<file>#<row>'.
        from . import formats
        return ['{}#{}'.format(f, i) for f in files for i in range(formats.parquet_rows(f))]
    if reader['format'] == 'ncore_zarr':
        # One sweep per frame of the archive (NCore: one spin per frame): '<itar>#<frame>'.
        from . import formats
        return ['{}#{}'.format(f, name) for f in files for name in formats.ncore_frames(f)]
    return files


def expand(root: str, pattern: str) -> List[str]:
    """
    The folders of a glob pattern below root. Only the parts with a wildcard are listed. The fixed parts after them are
    not checked (Argoverse 2 has 16000 logs, and checking every <log>/sensors/lidar on a network drive is slow). A
    folder that does not exist gives no sweep when it is read.
    :param root: The folder of the dataset.
    :param pattern: The glob pattern, relative to root.
    :return: The folders.
    """
    import fnmatch
    out = [root]
    for part in [p for p in pattern.replace('\\', '/').split('/') if p]:
        if any(c in part for c in '*?['):
            out = [os.path.join(p, d) for p in out if os.path.isdir(p)
                   for d in sorted(os.listdir(p)) if fnmatch.fnmatch(d, part)]
        else:
            out = [os.path.join(p, part) for p in out]
    return out


def generic_file(reader: dict, sweep: str) -> Optional[str]:
    """ The file of a sweep: the sweep, or for a folder its middle file (by name), None if there is none. """
    if '#' in sweep:
        return sweep if os.path.exists(sweep.split('#')[0]) else None     # A row of a file with one sweep per row.
    if not os.path.isdir(sweep):
        return sweep if os.path.exists(sweep) else None
    files = sorted(f for f in os.listdir(sweep) if f.endswith(reader['extension']))
    return os.path.join(sweep, spread(files, 1, 0.5)[0]) if files else None


def generic_points(reader: dict, sweep: str) -> tuple:
    """
    The points of a file of a generic reader, in the order of the file, before the laser index is recovered.
    :param reader: The section 'reader' of a configuration (see read_generic()).
    :param sweep: A sweep of list_generic().
    :return: (<np.float64: N, 3 + K> x, y, z and the K fields of reader['keep'] in this order (intensity, laser,
              time, extra fields), {field: column}, the file, <np.int64: N> the index of every point in the file,
              {field: <N> the values of the K fields in their stored type}), or None if the file is missing.
    """
    from . import formats
    if isinstance(sweep, dict):
        # The fields of a sweep in memory, {field: <N> values} (the 123D adapter, see py123d_codec.generic_fields()).
        path, fields = '<memory>', sweep
    else:
        path = generic_file(reader, sweep)
        if path is None:
            return None
        fields, _ = formats.read_fields(path, reader['format'], reader.get('columns', 0),
                                        reader.get('dtype', 'float32'))
    rows = None
    if 'select' in reader:
        # A file with the points of several lidars (PandaSet: the field d, 0 the Pandar64, 1 the PandarGT): the rows of
        # this one. The field is implied by the configuration.
        rows = np.flatnonzero(fields[reader['select']['field']] == reader['select']['value'])
        fields = {k: v[rows] for k, v in fields.items() if k != reader['select']['field']}
    names = reader['fields']
    if 'lidar_field' in reader:
        # A file with the points of several lidars, numbered by a field (nuPlan, nuReasoning: lidar_info): the laser
        # value is the lidar times lidar_lasers plus the stored laser, so the laser channel holds both fields.
        fields = dict(fields)
        lidar = fields.pop(reader['lidar_field']).astype(np.int64)
        fields[names['laser']] = lidar * int(reader['lidar_lasers']) + fields[names['laser']].astype(np.int64)
    keep = [f for f in [names.get('intensity'), names.get('laser'), names.get('time')] + reader.get('extra_fields', [])
            if f is not None]
    if reader.get('column_field') and reader['column_field'] not in keep:
        keep.append(reader['column_field'])
    missing = set(keep + [names[c] for c in 'xyz']) - set(fields)
    if missing:
        raise ValueError('{}: the fields {} are missing'.format(path, sorted(missing)))
    unknown = set(fields) - set(keep) - {names[c] for c in 'xyz'} - set(reader.get('ignore_fields', []))
    if unknown:
        raise ValueError('{}: fields {} not described by the configuration (no channel is dropped)'.format(
            path, sorted(unknown)))
    scale = float(reader.get('xyz_scale', 1.0))
    xyz = np.column_stack([fields[names[c]].astype(np.float64) * scale for c in 'xyz'])
    if 'frame_pose' in reader and path != '<memory>':
        # Points in another frame (PandaSet: the world): coded in the frame of the lidar (frame_pose()).
        rot, trans = frame_pose(reader['frame_pose'], path)
        xyz = (xyz - trans) @ rot
    ok = np.isfinite(xyz).all(axis=1)
    if reader.get('organized_width'):
        ok &= np.any(xyz != 0, axis=1)                 # x = y = z = 0: a cell without a return.
    for f in keep:
        if fields[f].dtype.kind == 'f' and f not in reader.get('nan_fields', []):
            ok &= np.isfinite(fields[f])
    if 'laser_range' in reader:
        lo, hi = reader['laser_range']
        laser = fields[names['laser']]
        ok &= (laser >= lo) & (laser <= hi)
    index = np.flatnonzero(ok)
    if reader.get('order_rule') == 'time' and path != '<memory>':
        # The order of the file carries no information (PhysicalAI-AV: the order of the Draco coder, which sorts the
        # points in space): the points are stored by time, then laser (a decision of the supervisor, Dec. 11, 2026).
        index = index[np.lexsort((fields[names['laser']][index], fields[names['time']][index]))]
    pts = np.column_stack([xyz[index]] + [fields[f][index].astype(np.float64) for f in keep])
    # The time and the extra fields as stored: float64 cannot hold every int64 (nanoseconds since 1970).
    raw = {f: fields[f][index] for f in keep}
    if rows is not None:
        index = rows[index]                            # The rows of the file.
    return pts, {f: 3 + i for i, f in enumerate(keep)}, path, index, raw


def frame_pose(spec: dict, path: str) -> tuple:
    """
    The pose of the lidar in the frame of the points of a file that are not in the frame of the lidar.
    - kind 'pandaset': 'file' is a list with the pose of every frame (position x, y, z and heading w, x, y, z), the
      frame is the number of the file. PandaSet's own lidar poses (lidar/poses.json) are off, so the configurations use
      the poses of the front camera (camera/front_camera/poses.json) and 'extrinsics': the poses [x, y, z, qw, qx, qy,
      qz] that lead from it to the lidar (the static calibration of the PandaSet devkit, as 123D does): the camera to
      the main lidar, and for the PandarGT the main lidar to it.
    :param spec: The section frame_pose of the reader: 'kind', 'file' (relative to the folder of the file) and
                 optionally 'extrinsics'.
    :param path: The file of the sweep.
    :return: (<3, 3> rotation, <3> translation): a point p of the lidar is rotation @ p + translation in the file.
    """
    import json
    if spec['kind'] != 'pandaset':
        raise ValueError('Unknown frame pose ' + spec['kind'])
    with open(os.path.join(os.path.dirname(path), spec['file'])) as f:
        pose = json.load(f)[int(os.path.basename(path).split('.')[0])]
    h, p = pose['heading'], pose['position']
    rot = quaternion_matrix(h['w'], h['x'], h['y'], h['z'])
    trans = np.array([p['x'], p['y'], p['z']], dtype=np.float64)
    for x, y, z, qw, qx, qy, qz in spec.get('extrinsics', []):
        step = quaternion_matrix(qw, qx, qy, qz)
        rot, trans = rot @ step, rot @ np.array([x, y, z], dtype=np.float64) + trans
    return rot, trans


def generic_firings(reader: dict, pts: np.ndarray, num_lasers: int) -> tuple:
    """
    The firings of a file stored firing by firing. With repeated_firings every firing is stored twice
    (unique_firings()). With firing_split 'elevation_jump' a firing starts where the elevation jumps by more than
    firing_jump_deg against the order of the lasers in a firing (ONCE: up, the lasers go from the top down).
    :param reader: The section 'reader' of a configuration.
    :param pts: <np.float64: N, 3 + K>. The points of generic_points().
    :param num_lasers: The number of lasers.
    :return: (pts, <M> the index of every point of the firings (every firing once), <M> its firing, <F> the lengths).
    """
    if reader.get('repeated_firings', False):
        index, firing, lens = unique_firings(np.ascontiguousarray(pts.astype(np.float32)), num_lasers)
        return pts, index, firing, lens
    jump = float(reader.get('firing_jump_deg', 1.0))
    el = np.degrees(np.arctan2(pts[:, 2], np.hypot(pts[:, 0], pts[:, 1])))
    d = np.diff(el)
    starts = np.flatnonzero(np.r_[True, d > jump if jump > 0 else d < jump])
    lens = np.diff(np.r_[starts, len(pts)])
    return pts, np.arange(len(pts)), np.repeat(np.arange(len(lens)), lens), lens


def read_generic(reader: dict, sweep: str) -> Optional[dict]:
    """
    Read a sweep with the generic reader. The section 'reader' (written by describe.py):
    - format (a container of formats.py), root, folders, extension, one_per_folder, numbered: see list_generic().
    - columns, dtype: for bin, the numbers per point and their type.
    - fields: the field of the file of x, y, z, intensity and, if stored, laser and time. extra_fields: every other
      field, each coded as the extra channel of its name. ignore_fields: fields that hold no measurement.
    - xyz_scale: x, y, z are stored as integers of this step (KITScenes 5 mm).
    - organized_width: the file is an organized cloud of this width (row by row). The column of every point is the
      extra channel 'column', and cells with x = y = z = 0 have no return.
    - intensity_scale, intensity_map, or intensity_values (a table of the sensor: the position in the table, the
      nearest value for a value outside it).
    - time_ticks: the stored time times this is the integer tick of the channel 'time' (time_ticks()). With time_round
      the times are on no tick and are rounded to it (the bound of the channel covers this).
    - laser_index, laser_offset, laser_range (the stored laser values of this lidar, first and last), repeated_firings,
      firing_split, firing_jump_deg, laser_model, azimuth_weight: see the module docstring and generic_firings().
      With a stored laser, firing_split 'laser_up' (or 'laser_down') finds the firings of a file stored firing by
      firing: a firing starts where the laser index does not rise (fall). With lidar_field it may be a list, the rule
      of every lidar (None: no firings).
    - select {'field', 'value'}: the file holds the points of several lidars, this one has the value in the field.
    - lidar_field, lidar_lasers: the file holds the points of several lidars, numbered by the field lidar_field
      (nuPlan, nuReasoning: lidar_info). The laser value is the lidar times lidar_lasers plus the stored laser (ring),
      so the laser channel holds both fields and lidar k has the laser values k lidar_lasers to (k + 1) lidar_lasers - 1.
    - nan_fields: float fields whose NaN is a value (nuReasoning: the range, which only the top lidar has). They keep
      their NaN, and a NaN there does not drop the point (channels.FloatCoder with 'nan').
    - frame_pose {'kind', 'file'}: the points are in another frame (PandaSet: the world), coded in the frame of the lidar
      (frame_pose()). The sweep has 'frame_pose', which the Spindle file stores.
    - lidar_poses: the poses of the lidars of a file: {'table': ...} (a calibration file, lidar_poses_from_table()) or
      the fit to the points (fit_lidar_poses()).
    - order_rule.
    :param reader: The section 'reader' of a configuration.
    :param sweep: A sweep of list_generic().
    :return: The sweep, or None if the file is missing.
    """
    got = generic_points(reader, sweep)
    if got is None:
        return None
    pts, col, path, index, raw = got
    names = reader['fields']
    xyz = pts[:, :3]
    out = {'name': path, 'extra': {}}
    if 'frame_pose' in reader and path != '<memory>':
        out['frame_pose'] = frame_pose(reader['frame_pose'], path)
    if isinstance(sweep, dict):
        out['index'] = index                           # The rows of the fields that the sweep holds.
    if reader.get('organized_width'):
        out['column'] = index % int(reader['organized_width'])
        out['extra']['column'] = out['column']
    elif reader.get('column_field'):
        # The firing of every point is stored (PhysicalAI-AV: the column of model_element): the extra channel 'column'.
        out['column'] = raw[reader['column_field']].astype(np.int64)
        out['extra']['column'] = out['column']
    if names.get('intensity') is None:
        intensity = np.zeros(len(pts))
    elif 'intensity_values' in reader:
        table = np.array(reader['intensity_values'], dtype=np.float64)
        value = pts[:, col[names['intensity']]]
        code = np.clip(np.searchsorted(table, value), 1, len(table) - 1)
        intensity = np.where(np.abs(table[code - 1] - value) <= np.abs(table[code] - value), code - 1, code)
        intensity = np.where(value <= table[0], 0, intensity).astype(np.float64)
    else:
        intensity = _intensity(reader, pts[:, col[names['intensity']]])
    how = reader.get('laser_index', 'stored')
    if how == 'firing_order' or reader.get('repeated_firings', False):
        model = reader['laser_model']
        num_lasers = len(model['elevation'])
        _, first, firing, lens = generic_firings(reader, pts, num_lasers)
        if how == 'firing_order':
            check_firings(path, lens, num_lasers)
        ring = np.empty(len(pts))
        column = np.empty(len(pts), dtype=np.int64)
        both = [first] if len(first) == len(pts) else [first, first + np.repeat(lens, lens)]
        if how == 'firing_order':
            lab = assign_lasers(np.ascontiguousarray(xyz[first]), np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64),
                                lens.astype(np.int64), np.array(model['elevation']), np.array(model['height']),
                                np.array(model['azimuth']), float(reader.get('azimuth_weight', 0.1)))
        else:
            lab = _laser_index(reader, xyz[first], pts[first, col[names['laser']]] if 'laser' in names else None)
        for idx in both:
            ring[idx], column[idx] = lab, firing
        out['column'] = column
    elif how == 'runs' and reader.get('run_shift'):
        # The parts of a sweep come from different places (CARLA in LEAD: the parts of the frame before are moved by
        # the motion of the car). Every part is moved to the origin, and the sweep keeps the moves ('part_shifts', which
        # the 123D adapter stores and adds back).
        ring, shifts = laser_of_runs(reader, xyz.astype(np.float32), positions=True)
        shifts = np.round(shifts, 4)
        xyz = xyz.astype(np.float64) - shifts[ring // len(reader['run_elevations_deg'])]
        ring = ring.astype(np.float64)
        out['part_shifts'] = shifts
    else:
        ring = _laser_index(reader, xyz.astype(np.float32), pts[:, col[names['laser']]] if 'laser' in names else None)
        if reader.get('firing_split') in ('laser_up', 'laser_down'):
            # Firing by firing: a firing starts where the laser index does not rise (or fall).
            sign = 1 if reader['firing_split'] == 'laser_up' else -1
            out['column'] = np.cumsum(np.r_[0, np.diff(ring) * sign <= 0]).astype(np.int64)
        elif isinstance(reader.get('firing_split'), list):
            # One rule per lidar of lidar_field (nuReasoning: the lasers of the top lidar do not rise in a firing, those
            # of the others rise or fall). A firing also starts with every lidar; a lidar without a rule (None) gets one
            # firing per point, which the grid of its configuration does not use.
            lidar = (ring // int(reader['lidar_lasers'])).astype(np.int64)
            sign = np.array([{'laser_up': 1, 'laser_down': -1}.get(s, 0) for s in reader['firing_split']])[lidar]
            start = (np.diff(ring) * sign[1:] <= 0) | (lidar[1:] != lidar[:-1])
            out['column'] = np.cumsum(np.r_[0, start]).astype(np.int64)
    out['points'] = np.column_stack([xyz, intensity, ring]).astype(np.float32)
    if names.get('time') is not None:
        step = float(reader.get('time_ticks', 1.0))
        if reader.get('time_round', False):
            ticks = np.round(raw[names['time']].astype(np.float64) * step).astype(np.int64)
        else:
            ticks = time_ticks(raw[names['time']], step)
        if ticks is None:
            raise ValueError('{}: a time is not on the tick of the configuration'.format(path))
        out['extra']['time'] = ticks
        if reader.get('order_rule') == 'file_up_to_equal_times':
            out['time'] = out['extra']['time']
    for f in reader.get('extra_fields', []):
        out['extra'][f] = extra_values(raw[f])
    poses = reader.get('lidar_poses')
    if isinstance(poses, dict) and 'table' in poses:
        out['lidars'] = lidar_poses_from_table(path, poses['table'])
    elif isinstance(poses, dict):
        out['lidars'] = fit_lidar_poses(out['points'][:, :3], out['points'][:, 4].astype(np.int64), poses)
    return out


def lidar_poses_from_table(path: str, table: dict) -> List[tuple]:
    """
    The poses of the lidars of a file from a calibration table next to it (the official layout of Argoverse 2:
    <log>/calibration/egovehicle_SE3_sensor.feather): one row per sensor, a quaternion and a translation.
    :param path: The file of the sweep.
    :param table: 'file' (relative to the folder of the sweep), 'name_column', 'names' (the lidars, in the order of
                  their laser values), 'rotation' (the columns of qw, qx, qy, qz), 'translation' (of x, y, z).
    :return: [(<3, 3> rotation, <3> translation)] of every lidar.
    """
    from . import formats
    file = os.path.normpath(os.path.join(os.path.dirname(path), table['file']))
    fields, _ = formats.read_fields(file, formats.container_of(file))
    names = [str(x) for x in fields[table['name_column']]]
    out = []
    for which in table['names']:
        i = names.index(which)
        q = [float(fields[c][i]) for c in table['rotation']]
        out.append((quaternion_matrix(*q), np.array([float(fields[c][i]) for c in table['translation']])))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# ONCE: the 40-beam roof lidar, with the elevations of a Hesai Pandar40P. The official layout of ONCE:
# data/<sequence>/lidar_roof/<timestamp>.bin.
# ---------------------------------------------------------------------------------------------------------------------

def list_once(reader: dict) -> List[str]:
    """
    The sequences of ONCE that have lidar files. A sweep is the folder lidar_roof of a sequence, and read_once() reads
    its middle file.
    :param reader: The section 'reader' of a configuration.
    :return: The folders, sorted.
    """
    root = root_of(reader)
    return [os.path.join(root, s, 'lidar_roof') for s in sorted(os.listdir(root))
            if os.path.isdir(os.path.join(root, s, 'lidar_roof'))]


def once_file(sweep: str) -> str:
    """ The file of a sweep of list_once(): the middle file of the folder, or the sweep itself if it is a file. """
    if sweep.endswith('.bin'):
        return sweep
    return os.path.join(sweep, spread(sorted(f for f in os.listdir(sweep) if f.endswith('.bin')), 1, 0.5)[0])


def split_firings(xyz: np.ndarray, jump_deg: float) -> tuple:
    """
    The firings of a file stored firing by firing, with the points of a firing in the order of the lasers from the
    top down (ONCE): a new firing starts where the elevation goes up by more than jump_deg. On ONCE this finds 1800
    firings of at most 40 points per sweep, for any jump from 0.3 to 2 degrees.
    :param xyz: <np.float: N, 3>. The points in the order of the file.
    :param jump_deg: The jump of the elevation that starts a firing, in degrees.
    :return: (<np.int64: N> the index of every point (all of them, in order), <np.int64: N> its firing,
              <np.int64: F> the number of points of every firing), as unique_firings().
    """
    el = np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    starts = np.flatnonzero(np.r_[True, np.diff(el) > jump_deg])
    lens = np.diff(np.r_[starts, len(xyz)])
    return np.arange(len(xyz)), np.repeat(np.arange(len(lens)), lens), lens


def read_once(reader: dict, sweep: str) -> Optional[dict]:
    """
    Read a sweep of ONCE: float32 x, y, z, intensity in the frame of the roof lidar, as released (no laser index, no
    time). The intensity takes the 255 values of the table reader['intensity_values'] (0 to 99.5, then 132, 196, 242:
    a table of the sensor, not integers). The codec gets the position in this table (0 to 254), which keeps the order.
    The laser index comes from the order of the file: split_firings(), then assign_lasers() with the laser model.
    The firing of every point is returned as 'column'.
    :param reader: The section 'reader' of a configuration.
    :param sweep: A sweep of list_once() or a file.
    :return: The sweep.
    """
    path = once_file(sweep)
    pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    if not np.isfinite(pts).all():
        raise ValueError('{}: a point is not finite'.format(path))
    table = np.array(reader['intensity_values'], dtype=np.float32)
    code = np.searchsorted(table, pts[:, 3])
    if np.any(code >= len(table)) or np.any(table[np.minimum(code, len(table) - 1)] != pts[:, 3]):
        raise ValueError('{}: an intensity is not in the table intensity_values'.format(path))
    _, firing, lens = split_firings(pts[:, :3], reader.get('firing_jump_deg', 1.0))
    model = reader['laser_model']
    check_firings(path, lens, len(model['elevation']))
    ring = assign_lasers(pts[:, :3].astype(np.float64), np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64),
                         lens.astype(np.int64), np.array(model['elevation']), np.array(model['height']),
                         np.array(model['azimuth']), float(reader.get('azimuth_weight', 0.1)))
    points = np.column_stack([pts[:, :3], code, ring]).astype(np.float32)
    return {'name': path, 'points': points, 'column': firing, 'extra': {}}


FORMATS = ['nuscenes_grid', 'bin_xyzi', 'kitscenes_parquet', 'pcd', 'zod_npy', 'av2_feather', 'waymo_tfrecord', 'once_bin']
