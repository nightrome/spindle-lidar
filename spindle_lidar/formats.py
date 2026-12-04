# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Pure-Python parsers of the common point cloud containers. Each one returns every per-point field of a file, as it is
stored, and the metadata of the file. They know nothing about lidars: which field is x, the intensity or the laser is
decided by describe.py and written into the section 'reader' of the configuration. The main function is read_fields().

The containers (by file extension, see CONTAINERS):
- bin: raw numbers without a header (KITTI, nuScenes, View-of-Delft, ONCE). The number of columns and the number type
  are not in the file, describe.py finds them. The fields are called c0, c1, ...
- pcd: the Point Cloud Library format (ascii, binary and binary_compressed).
- ply: the Stanford format (ascii and binary), the element 'vertex'.
- las / laz: the ASPRS LAS format 1.0 to 1.4, point formats 0 to 10. X, Y, Z are returned scaled (x, y, z in
  meters). LAZ needs the package laspy.
- npy: a structured array (every field) or a 2D array (fields c0, c1, ...).
- npz: every array with one value per point. An array <N, k> gives the fields <name>0 to <name>k-1 (xyz: x, y, z).
- parquet, feather: every column. The key-value metadata of the file is returned as metadata.
"""

import os
import struct
from typing import Dict, Optional, Tuple

import numpy as np

CONTAINERS = {'.bin': 'bin', '.pcd': 'pcd', '.ply': 'ply', '.las': 'las', '.laz': 'las', '.npy': 'npy', '.npz': 'npz',
              '.parquet': 'parquet', '.feather': 'feather', '.arrow': 'feather'}


def container_of(path: str) -> Optional[str]:
    """
    The container of a file, by its extension.
    :param path: The file.
    :return: The container (a value of CONTAINERS), or None if it is not a point cloud container.
    """
    return CONTAINERS.get(os.path.splitext(path)[1].lower())


def read_fields(path: str, container: str, columns: int = 0, dtype: str = 'float32') -> Tuple[Dict[str, np.ndarray],
                                                                                             dict]:
    """
    Every per-point field of a file.
    :param path: The file.
    :param container: The container (see CONTAINERS).
    :param columns: For bin: the number of numbers per point.
    :param dtype: For bin: the type of the numbers.
    :return: ({field: <N> values, in the order of the file}, {metadata key: value}).
    """
    if container == 'bin':
        a = np.fromfile(path, dtype=dtype)
        if columns <= 0 or len(a) % columns:
            raise ValueError('{}: {} numbers do not split into {} columns'.format(path, len(a), columns))
        a = a.reshape(-1, columns)
        return {'c{}'.format(i): a[:, i] for i in range(columns)}, {}
    if container == 'pcd':
        return read_pcd(path)
    if container == 'ply':
        return read_ply(path)
    if container == 'las':
        return read_las(path)
    if container == 'npy':
        return split_array(np.load(path), ''), {}
    if container == 'npz':
        out = {}
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        n = max((len(a) for a in arrays.values() if a.ndim >= 1), default=0)
        for k, a in arrays.items():
            if a.ndim >= 1 and len(a) == n and n > 1:
                out.update(split_array(a, k))
        meta = {k: a.tolist() for k, a in arrays.items() if not (a.ndim >= 1 and len(a) == n and n > 1) and a.size < 64}
        return out, meta
    if container in ('parquet', 'feather'):
        import pyarrow.feather as feather
        import pyarrow.parquet as pq
        t = pq.read_table(path) if container == 'parquet' else feather.read_table(path)
        meta = {k.decode(errors='replace'): v.decode(errors='replace') for k, v in (t.schema.metadata or {}).items()
                if k != b'pandas'}
        return {c: t[c].to_numpy() for c in t.column_names}, meta
    raise ValueError('Unknown container ' + container)


def split_array(a: np.ndarray, name: str) -> Dict[str, np.ndarray]:
    """
    The fields of an array: a structured array by its field names, a 2D array by column, xyz as x, y, z.
    :param a: The array.
    :param name: The name of the array, the prefix of the fields of a 2D array ('' gives c0, c1, ...).
    :return: {field: <N> values}.
    """
    if a.dtype.names:
        return {k: a[k] for k in a.dtype.names}
    if a.ndim == 1:
        return {name or 'c0': a}
    if a.ndim == 2 and name.lower() == 'xyz' and a.shape[1] == 3:
        return {'x': a[:, 0], 'y': a[:, 1], 'z': a[:, 2]}
    return {'{}{}'.format(name or 'c', i): a[:, i] for i in range(a.shape[1])}


# ---------------------------------------------------------------------------------------------------------------------
# PCD.
# ---------------------------------------------------------------------------------------------------------------------

def read_pcd(path: str) -> Tuple[Dict[str, np.ndarray], dict]:
    """
    Every field of a PCD file (ascii, binary or binary_compressed), as stored. A field with COUNT k > 1 gives the fields
    <name>0 to <name>k-1.
    :param path: The file.
    :return: ({field: <N> values}, the header as metadata).
    """
    with open(path, 'rb') as f:
        data = f.read()
    end = data.index(b'DATA ')
    header = data[:end].decode('ascii', errors='replace').split('\n')
    kind = data[end:data.index(b'\n', end)].split()[1].decode()
    body = data[data.index(b'\n', end) + 1:]

    def value(key, default=None):
        return next((line.split()[1:] for line in header if line.startswith(key + ' ')), default)
    fields, types = value('FIELDS'), value('TYPE')
    sizes = [int(x) for x in value('SIZE')]
    counts = [int(x) for x in value('COUNT', ['1'] * len(fields))]
    n = int(value('POINTS')[0])
    names, dtypes = [], []
    for name, t, s, c in zip(fields, types, sizes, counts):
        for k in range(c):
            names.append(name if c == 1 else '{}{}'.format(name, k))
            dtypes.append(np.dtype({'F': 'f', 'U': 'u', 'I': 'i'}[t] + str(s)))
    meta = {'pcd_' + line.split()[0].lower(): ' '.join(line.split()[1:]) for line in header
            if line and not line.startswith('#')}
    if kind == 'ascii':
        rows = np.loadtxt(body.decode().splitlines(), ndmin=2)[:n]
        return {name: rows[:, i].astype(dt) for i, (name, dt) in enumerate(zip(names, dtypes))}, meta
    if kind == 'binary_compressed':
        comp, raw = np.frombuffer(body[:8], dtype=np.uint32)
        flat = lzf_decompress(body[8:8 + comp], int(raw))
        out, offset = {}, 0
        for name, dt in zip(names, dtypes):     # One field after the other.
            out[name] = np.frombuffer(flat[offset:offset + n * dt.itemsize], dtype=dt)
            offset += n * dt.itemsize
        return out, meta
    rec = np.frombuffer(body[:n * sum(dt.itemsize for dt in dtypes)], dtype=np.dtype(list(zip(names, dtypes))))
    return {name: rec[name] for name in names}, meta


def lzf_decompress(src: bytes, size: int) -> bytes:
    """
    LZF decompression (the compression of binary_compressed PCD files).
    :param src: The compressed bytes.
    :param size: The size of the decompressed data in bytes.
    :return: The decompressed bytes.
    """
    from .pcd import lzf_decompress as lzf
    return lzf(np.frombuffer(src, dtype=np.uint8), size).tobytes()


# ---------------------------------------------------------------------------------------------------------------------
# PLY.
# ---------------------------------------------------------------------------------------------------------------------

PLY_TYPES = {'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1', 'short': 'i2', 'int16': 'i2', 'ushort': 'u2',
             'uint16': 'u2', 'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4', 'float': 'f4', 'float32': 'f4',
             'double': 'f8', 'float64': 'f8'}


def read_ply(path: str) -> Tuple[Dict[str, np.ndarray], dict]:
    """
    The fields of the element 'vertex' of a PLY file (ascii, binary_little_endian or binary_big_endian). Elements before
    'vertex' must have no list properties.
    :param path: The file.
    :return: ({field: <N> values}, {'ply_format': ..., 'ply_comments': [...]}).
    """
    with open(path, 'rb') as f:
        data = f.read()
    end = data.index(b'end_header') + len(b'end_header')
    end = data.index(b'\n', end) + 1
    lines = data[:end].decode('ascii', errors='replace').splitlines()
    fmt, elements, comments = None, [], []
    for line in lines:
        w = line.split()
        if not w:
            continue
        if w[0] == 'format':
            fmt = w[1]
        elif w[0] == 'comment':
            comments.append(' '.join(w[1:]))
        elif w[0] == 'element':
            elements.append((w[1], int(w[2]), []))
        elif w[0] == 'property':
            if w[1] == 'list':
                elements[-1][2].append((w[-1], None))
            else:
                elements[-1][2].append((w[-1], PLY_TYPES[w[1]]))
    meta = {'ply_format': fmt, 'ply_comments': comments}
    body = data[end:]
    if fmt == 'ascii':
        rows = body.decode().split('\n')
        start = 0
        for name, count, props in elements:
            if name == 'vertex':
                values = np.loadtxt(rows[start:start + count], ndmin=2)
                return {p: values[:, i].astype(t) for i, (p, t) in enumerate(props)}, meta
            start += count
        raise ValueError(path + ': no element vertex')
    order = '<' if fmt == 'binary_little_endian' else '>'
    offset = 0
    for name, count, props in elements:
        if any(t is None for p, t in props):
            raise ValueError('{}: list properties in element {} are not supported'.format(path, name))
        dt = np.dtype([(p, order + t) for p, t in props])
        if name == 'vertex':
            rec = np.frombuffer(body[offset:offset + count * dt.itemsize], dtype=dt)
            return {p: rec[p] for p, t in props}, meta
        offset += count * dt.itemsize
    raise ValueError(path + ': no element vertex')


# ---------------------------------------------------------------------------------------------------------------------
# LAS.
# ---------------------------------------------------------------------------------------------------------------------

LAS_CORE = [('X', 'i4'), ('Y', 'i4'), ('Z', 'i4'), ('intensity', 'u2')]
LAS_LEGACY = [('return_bits', 'u1'), ('classification', 'u1'), ('scan_angle_rank', 'i1'), ('user_data', 'u1'),
              ('point_source_id', 'u2')]
LAS_NEW = [('return_bits', 'u1'), ('flag_bits', 'u1'), ('classification', 'u1'), ('user_data', 'u1'),
           ('scan_angle', 'i2'), ('point_source_id', 'u2'), ('gps_time', 'f8')]
LAS_RGB = [('red', 'u2'), ('green', 'u2'), ('blue', 'u2')]
LAS_WAVE = [('wave_packet', 'u1'), ('wave_offset', 'u8'), ('wave_size', 'u4'), ('wave_location', 'f4'),
            ('wave_x', 'f4'), ('wave_y', 'f4'), ('wave_z', 'f4')]
LAS_FORMATS = {0: LAS_LEGACY, 1: LAS_LEGACY + [('gps_time', 'f8')], 2: LAS_LEGACY + LAS_RGB,
               3: LAS_LEGACY + [('gps_time', 'f8')] + LAS_RGB, 4: LAS_LEGACY + [('gps_time', 'f8')] + LAS_WAVE,
               5: LAS_LEGACY + [('gps_time', 'f8')] + LAS_RGB + LAS_WAVE, 6: LAS_NEW, 7: LAS_NEW + LAS_RGB,
               8: LAS_NEW + LAS_RGB + [('nir', 'u2')], 9: LAS_NEW + LAS_WAVE,
               10: LAS_NEW + LAS_RGB + [('nir', 'u2')] + LAS_WAVE}


def read_las(path: str) -> Tuple[Dict[str, np.ndarray], dict]:
    """
    Every field of a LAS file (point formats 0 to 10). The bit fields are split: return_number, number_of_returns,
    scan_direction, edge_of_flight_line, and for formats 6 to 10 classification_flags and scanner_channel (the lidar of
    a point, if several). Bytes after the standard fields (extra bytes) are the fields extra_byte<i>. LAZ files are read
    with laspy.
    :param path: The file.
    :return: ({field: <N> values, with x, y, z in meters (scale and offset applied)}, the header values).
    """
    if path.lower().endswith('.laz'):
        import laspy
        las = laspy.read(path)
        out = {'x': np.asarray(las.x), 'y': np.asarray(las.y), 'z': np.asarray(las.z)}
        for name in las.point_format.dimension_names:
            if name not in ('X', 'Y', 'Z'):
                out[name] = np.asarray(las[name])
        return out, {'las_point_format': int(las.header.point_format.id)}
    with open(path, 'rb') as f:
        data = f.read()
    if data[:4] != b'LASF':
        raise ValueError(path + ': not a LAS file')
    minor = data[25]
    data_offset = struct.unpack_from('<I', data, 96)[0]
    point_format = data[104] & 0x3F
    record = struct.unpack_from('<H', data, 105)[0]
    n = struct.unpack_from('<I', data, 107)[0]
    if minor >= 4 and n == 0:
        n = struct.unpack_from('<Q', data, 247)[0]
    scale = np.array(struct.unpack_from('<3d', data, 131))
    offset = np.array(struct.unpack_from('<3d', data, 155))
    fields = LAS_CORE + LAS_FORMATS[point_format]
    size = int(sum(np.dtype(t).itemsize for _, t in fields))
    fields = fields + [('extra_byte{}'.format(i), 'u1') for i in range(record - size)]
    rec = np.frombuffer(data[data_offset:data_offset + n * record], dtype=np.dtype([(k, '<' + t) for k, t in fields]))
    out = {'x': rec['X'] * scale[0] + offset[0], 'y': rec['Y'] * scale[1] + offset[1],
           'z': rec['Z'] * scale[2] + offset[2]}
    for k, _ in fields[3:]:
        v = rec[k]
        if k == 'return_bits':
            if point_format < 6:
                out['return_number'], out['number_of_returns'] = v & 7, (v >> 3) & 7
                out['scan_direction'], out['edge_of_flight_line'] = (v >> 6) & 1, v >> 7
            else:
                out['return_number'], out['number_of_returns'] = v & 15, v >> 4
        elif k == 'flag_bits':
            out['classification_flags'], out['scanner_channel'] = v & 15, (v >> 4) & 3
            out['scan_direction'], out['edge_of_flight_line'] = (v >> 6) & 1, v >> 7
        else:
            out[k] = v
    meta = {'las_version': '1.{}'.format(minor), 'las_point_format': point_format, 'las_scale': scale.tolist(),
            'las_offset': offset.tolist()}
    return out, meta
