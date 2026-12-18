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
- ncore_zarr: the lidar store of an NCore clip (.itar, a tar archive of a zarr v2 store, one frame per spin; needs the
  package numcodecs).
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
    if container == 'draco_parquet':
        return read_draco_row(path), {}
    if container == 'ncore_zarr':
        return read_ncore_frame(path), {}
    if container == 'pandas':
        # A pickled pandas table (PandaSet: <sequence>/lidar/<frame>.pkl.gz, x, y, z, i, t, d).
        import pandas as pd
        table = pd.read_pickle(path)
        return {str(c): table[c].to_numpy() for c in table.columns}, {}
    if container in ('parquet', 'feather'):
        import pyarrow.feather as feather
        import pyarrow.parquet as pq
        t = pq.read_table(path) if container == 'parquet' else feather.read_table(path)
        meta = {k.decode(errors='replace'): v.decode(errors='replace') for k, v in (t.schema.metadata or {}).items()
                if k != b'pandas'}
        return {c: t[c].to_numpy() for c in t.column_names}, meta
    raise ValueError('Unknown container ' + container)


def parquet_rows(path: str) -> int:
    """ The number of rows of a parquet file (from its footer). """
    import pyarrow.parquet as pq
    return pq.ParquetFile(path).metadata.num_rows


def read_draco_row(sweep: str) -> Dict[str, np.ndarray]:
    """
    The fields of one Draco point cloud in a row of a parquet file (PhysicalAI-AV: <clip>.lidar_top_360fov.parquet, one
    spin per row, column draco_encoded_pointcloud): x, y, z (the frame of the lidar), and every named attribute,
    model_element split into beam and column.
    :param sweep: '<file>#<row>'.
    :return: {field: <N> values, in the order of the Draco point cloud}.
    """
    import DracoPy
    import pyarrow.parquet as pq
    path, row = sweep.rsplit('#', 1)
    pf = pq.ParquetFile(path)
    row, start = int(row), 0
    for g in range(pf.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        if row < start + n:
            blob = pf.read_row_group(g, columns=['draco_encoded_pointcloud']).column(0)[row - start].as_py()
            break
        start += n
    else:
        raise IndexError('{}: no row {}'.format(path, row))
    mesh = DracoPy.decode(blob)
    xyz = np.asarray(mesh.points, dtype=np.float32).reshape(-1, 3)
    out = {'x': xyz[:, 0], 'y': xyz[:, 1], 'z': xyz[:, 2]}
    for attribute in getattr(mesh, 'attributes', None) or []:
        name, data = attribute.get('name'), np.asarray(attribute['data'])
        if name == 'model_element':
            data = data.reshape(-1, 2)
            out['beam'], out['column'] = data[:, 0], data[:, 1]
        elif name:
            out[name] = data.reshape(len(xyz), -1)[:, 0] if data.size == len(xyz) else data.reshape(-1)
    return out


def ncore_frames(path: str) -> list:
    """
    The frames of the lidar store of an NCore clip (<clip>.ncore4-<lidar>.zarr.itar, a tar archive of a zarr v2 store).
    :param path: The itar file.
    :return: The names of the frames (the folders below lidars/<lidar>/frames), in the order of the archive.
    """
    import tarfile
    out = []
    with tarfile.open(path) as t:
        for m in t:
            if m.name.endswith('/ray_bundle/model_element/.zarray'):
                out.append(m.name.split('/frames/')[1].split('/')[0])
    return out


def read_ncore_frame(sweep: str) -> Dict[str, np.ndarray]:
    """
    The fields of one frame (spin) of an NCore lidar store: the zarr arrays are blosc chunks (one chunk per array), read
    with the package numcodecs. Only the rays with a return (ray_bundle_returns_valid_mask_packed) are kept. A ray has a
    direction (unit vector), the distance of its first return, the intensity, the time in us, and model_element =
    (beam, column), so x, y, z = direction * distance.
    :param sweep: '<itar file>#<frame>'.
    :return: {field: <N> values, in the order of the ray bundle}: x, y, z, intensity, timestamp, beam, column.
    """
    import tarfile
    import numcodecs.blosc as blosc
    path, frame = sweep.rsplit('#', 1)
    lidar = os.path.basename(path).split('.ncore4-')[1].split('.zarr')[0]
    base = 'lidars/{}/frames/{}/'.format(lidar, frame)
    with tarfile.open(path) as t:

        def chunk(name: str, dtype: str, shape: tuple) -> np.ndarray:
            f = t.extractfile(base + name)
            return np.frombuffer(blosc.decompress(f.read()), dtype=dtype).reshape(shape)

        n = len(chunk('ray_bundle/timestamp_us/0', '<u8', (-1,)))
        direction = chunk('ray_bundle/direction/0.0', '<f4', (n, 3))
        element = chunk('ray_bundle/model_element/0.0', '<u2', (n, 2))
        stamp = chunk('ray_bundle/timestamp_us/0', '<u8', (n,))
        dist = chunk('ray_bundle_returns/distance_m/0.0', '<f4', (-1, n))[0]
        inten = chunk('ray_bundle_returns/intensity/0.0', '<f4', (-1, n))[0]
        valid = np.unpackbits(chunk('ray_bundle_returns_valid_mask_packed/0', '|u1', (-1,)))[:n].astype(bool)
    xyz = direction * dist[:, None]
    k = valid
    return {'x': xyz[k, 0], 'y': xyz[k, 1], 'z': xyz[k, 2], 'intensity': inten[k], 'timestamp': stamp[k],
            'beam': element[k, 0], 'column': element[k, 1]}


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
    <name>0 to <name>k-1. The padding fields that PCL writes, named '_', are in the file but not returned.
    :param path: The file.
    :return: ({field: <N> values}, the header as metadata).
    :raises ValueError: If the file holds fewer points than its header says.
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
            # Padding is in the layout of the points, and there may be several '_' in one file.
            names.append(None if name == '_' else name if c == 1 else '{}{}'.format(name, k))
            dtypes.append(np.dtype({'F': 'f', 'U': 'u', 'I': 'i'}[t] + str(s)))
    stored = ['_pad{}'.format(i) if name is None else name for i, name in enumerate(names)]
    meta = {'pcd_' + line.split()[0].lower(): ' '.join(line.split()[1:]) for line in header
            if line and not line.startswith('#')}
    if kind == 'ascii':
        lines = body.decode().splitlines()
        rows = np.loadtxt(lines, ndmin=2)[:n] if n else np.zeros((0, len(names)))
        if len(rows) < n:
            raise ValueError('{}: the header says {} points, the file has {}'.format(path, n, len(rows)))
        return {name: rows[:, i].astype(dt) for i, (name, dt) in enumerate(zip(names, dtypes)) if name}, meta
    if kind == 'binary_compressed':
        comp, raw = np.frombuffer(body[:8], dtype=np.uint32)
        flat = lzf_decompress(body[8:8 + comp], int(raw))
        if len(flat) < n * sum(dt.itemsize for dt in dtypes):
            raise ValueError('{}: the header says {} points, the data is shorter'.format(path, n))
        out, offset = {}, 0
        for name, dt in zip(names, dtypes):     # One field after the other.
            if name:
                out[name] = np.frombuffer(flat[offset:offset + n * dt.itemsize], dtype=dt)
            offset += n * dt.itemsize
        return out, meta
    size = n * sum(dt.itemsize for dt in dtypes)
    if len(body) < size:
        raise ValueError('{}: the header says {} points, the data is shorter'.format(path, n))
    rec = np.frombuffer(body[:size], dtype=np.dtype(list(zip(stored, dtypes))))
    return {name: rec[name] for name in names if name}, meta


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
    :raises ValueError: If the file holds fewer vertices than its header says.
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
                chunk = rows[start:start + count]
                values = np.loadtxt(chunk, ndmin=2) if count and len(chunk) == count else np.zeros((0, len(props)))
                if len(values) < count:
                    raise ValueError('{}: the header says {} vertices, the file has {}'.format(
                        path, count, len(values)))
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
            if len(body) - offset < count * dt.itemsize:
                raise ValueError('{}: the header says {} vertices, the data is shorter'.format(path, count))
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
