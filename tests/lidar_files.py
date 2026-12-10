# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Synthetic lidar files stored in the many ways that drivers and datasets use, for the tests of `spindle fit`: the
container (PCD, PLY, NPY, NPZ, Parquet, Feather, LAS, bin), the order of the points, the type and unit of the time,
the stored laser index, the type of the intensity and extra fields. A case is a dict, see BASE and file_fields().
"""

import os

import numpy as np

from synthetic import kitti_like_sweep

FIRINGS = 1000
# The base case: a 32-laser lidar stored firing by firing in binary PCD, with the ring and a float32 time in seconds.
BASE = dict(fmt='pcd_bin', order='firing', time='f32_s_rel', ring=True, intensity='u8', extra='none', lasers=32,
            nan=False, sweeps=3)
EXTENSION = {'pcd_bin': 'pcd', 'pcd_ascii': 'pcd', 'ply_bin': 'ply', 'ply_ascii': 'ply', 'npy': 'npy', 'npz': 'npz',
             'parquet': 'parquet', 'feather': 'feather', 'bin': 'bin', 'las': 'las'}
# The name of the time field and its unit in seconds, by the kind of time.
TIME_FIELD = {'f32_s_rel': ('time', 1.0), 'f64_s_rel': ('time', 1.0), 'f64_ms_rel': ('time', 1e-3),
              'f64_s_abs': ('timestamp', 1.0), 'i64_ns_abs': ('timestamp', 1e-9), 'u32_us_rel': ('t', 1e-6),
              'i64_ns_rel': ('offset_ns', 1e-9), 'f64_noisy': ('time', 1.0), 'const_s': ('time', 1.0)}


def file_fields(case: dict, seed: int, histogram: np.ndarray) -> dict:
    """
    The fields of one sweep of a case, in the order of the file.
    :param case: The case (see BASE).
    :param seed: The seed of the sweep.
    :param histogram: The intensity histogram of kitti_like_sweep().
    :return: {field: <N> values}. The time is 100 us per firing and 1 us per laser, a sweep of 0.1 s.
    """
    p = kitti_like_sweep(histogram, num_lasers=case['lasers'], firings=FIRINGS, seed=seed)['points'].astype(np.float64)
    azimuth = np.arctan2(p[:, 1], p[:, 0])
    firing = np.clip(np.floor((np.pi - azimuth) / (2 * np.pi) * FIRINGS), 0, FIRINGS - 1).astype(np.int64)
    rng = np.random.default_rng(seed + 7)
    order = {'firing': lambda: np.lexsort((p[:, 4], firing)), 'laser': lambda: np.arange(len(p)),
             'reversed': lambda: np.lexsort((p[:, 4], firing))[::-1],
             'shuffled': lambda: rng.permutation(len(p))}[case['order']]()
    p, firing = p[order], firing[order]
    f = {'x': p[:, 0].astype(np.float32), 'y': p[:, 1].astype(np.float32), 'z': p[:, 2].astype(np.float32)}
    i = p[:, 3]
    f['intensity'] = {'u8': lambda: i.astype(np.uint8), 'f01': lambda: (i / 255).astype(np.float32),
                      'u16': lambda: (i * 257).astype(np.uint16)}[case['intensity']]()
    if case['ring']:
        f['ring'] = p[:, 4].astype(np.uint16)
    us = firing * 100 + p[:, 4].astype(np.int64)
    t0_us = 1_700_000_000_000_000 + seed * 100_000
    kind = case['time']
    if kind != 'none':
        name, _ = TIME_FIELD[kind]
        f[name] = {'f32_s_rel': lambda: (us * 1e-6).astype(np.float32), 'f64_s_rel': lambda: us * 1e-6,
                   'f64_ms_rel': lambda: us * 1e-3, 'f64_s_abs': lambda: (t0_us + us) * 1e-6,
                   'i64_ns_abs': lambda: (t0_us + us) * 1000, 'u32_us_rel': lambda: us.astype(np.uint32),
                   'i64_ns_rel': lambda: us * 1000,
                   'f64_noisy': lambda: us * 1e-6 + rng.uniform(0, 1e-9, len(us)),
                   'const_s': lambda: np.full(len(us), 1.7e9 + seed * 0.1)}[kind]()
    if case['extra'] in ('flag', 'both'):
        f['return_type'] = rng.integers(0, 2, len(p)).astype(np.uint8)
    if case['extra'] in ('float32', 'both'):
        f['elongation'] = rng.uniform(0, 1, len(p)).astype(np.float32)
    if case['extra'] == 'float64':
        f['range_rate'] = rng.normal(0, 3, len(p))
    if case['nan']:
        missing = rng.random(len(p)) < 0.05                    # Missing returns stored as NaN.
        for k in 'xyz':
            f[k] = np.where(missing, np.float32(np.nan), f[k])
    return f


def _structured(fields: dict) -> np.ndarray:
    a = np.empty(len(fields['x']), dtype=[(k, v.dtype) for k, v in fields.items()])
    for k, v in fields.items():
        a[k] = v
    return a


def _ascii_rows(a: np.ndarray) -> bytes:
    cols = [a[k] for k in a.dtype.names]
    return ('\n'.join(' '.join(repr(c[j].item()) for c in cols) for j in range(len(a))) + '\n').encode()


def write_file(case: dict, fields: dict, path: str) -> None:
    """
    Store the fields of a sweep in the container of a case.
    :param case: The case (see BASE).
    :param fields: The fields of file_fields().
    :param path: The file to write.
    """
    fmt = case['fmt']
    if fmt in ('pcd_bin', 'pcd_ascii'):
        a = _structured(fields)
        kinds = [({'f': 'F', 'u': 'U', 'i': 'I'}[a.dtype[k].kind], a.dtype[k].itemsize) for k in a.dtype.names]
        head = ('VERSION 0.7\nFIELDS {}\nSIZE {}\nTYPE {}\nCOUNT {}\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n'
                'POINTS {n}\nDATA {}\n').format(' '.join(a.dtype.names), ' '.join(str(s) for _, s in kinds),
                                               ' '.join(t for t, _ in kinds), ' '.join('1' for _ in kinds),
                                               'binary' if fmt == 'pcd_bin' else 'ascii', n=len(a))
        with open(path, 'wb') as f:
            f.write(head.encode('ascii'))
            f.write(a.tobytes() if fmt == 'pcd_bin' else _ascii_rows(a))
    elif fmt in ('ply_bin', 'ply_ascii'):
        a = _structured(fields)
        names = {('f', 4): 'float', ('f', 8): 'double', ('u', 1): 'uchar', ('u', 2): 'ushort', ('u', 4): 'uint',
                 ('i', 8): 'int64', ('u', 8): 'uint64'}
        props = ''.join('property {} {}\n'.format(names[(a.dtype[k].kind, a.dtype[k].itemsize)], k)
                        for k in a.dtype.names)
        head = 'ply\nformat {} 1.0\nelement vertex {}\n{}end_header\n'.format(
            'binary_little_endian' if fmt == 'ply_bin' else 'ascii', len(a), props)
        with open(path, 'wb') as f:
            f.write(head.encode('ascii'))
            f.write(a.tobytes() if fmt == 'ply_bin' else _ascii_rows(a))
    elif fmt == 'npy':
        np.save(path, _structured(fields))
    elif fmt == 'npz':
        np.savez(path, xyz=np.column_stack([fields['x'], fields['y'], fields['z']]),
                 **{k: v for k, v in fields.items() if k not in 'xyz'})
    elif fmt in ('parquet', 'feather'):
        import pyarrow as pa
        import pyarrow.feather as feather
        import pyarrow.parquet as pq
        table = pa.table(dict(fields))
        if fmt == 'parquet':
            pq.write_table(table, path)
        else:
            feather.write_feather(table, path)
    elif fmt == 'bin':                                         # KITTI style: float32 x, y, z, intensity (, ring).
        cols = [fields['x'], fields['y'], fields['z'], fields['intensity'].astype(np.float32)]
        if 'ring' in fields:
            cols.append(fields['ring'].astype(np.float32))
        np.column_stack(cols).astype(np.float32).tofile(path)
    elif fmt == 'las':
        import laspy
        name = next((k for k in ('time', 'timestamp', 't', 'offset_ns') if k in fields), None)
        las = laspy.create(point_format=1 if name else 0, file_version='1.2')
        las.header.scales = [0.001, 0.001, 0.001]
        las.header.offsets = [0, 0, 0]
        las.x, las.y, las.z = fields['x'], fields['y'], fields['z']
        las.intensity = fields['intensity'].astype(np.uint16)
        if name:
            las.gps_time = fields[name].astype(np.float64)
        las.write(path)
    else:
        raise ValueError('Unknown container ' + fmt)


def write_case(case: dict, folder: str, histogram: np.ndarray) -> list:
    """
    Write the sweeps of a case.
    :param case: The case (see BASE).
    :param folder: The folder, created if needed.
    :param histogram: The intensity histogram of kitti_like_sweep().
    :return: [(the file, its fields)] of every sweep.
    """
    os.makedirs(folder, exist_ok=True)
    out = []
    for seed in range(case['sweeps']):
        path = os.path.join(folder, '{:06d}.{}'.format(seed, EXTENSION[case['fmt']]))
        fields = file_fields(case, seed, histogram)
        write_file(case, fields, path)
        out.append((path, fields))
    return out
