# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
PCD files (binary and binary_compressed with LZF), as stored by TruckScenes. The main functions are lzf_decompress()
and read_pcd().
"""

import numpy as np
from numba import njit


@njit(cache=True)
def lzf_decompress(src, out_len):
    """
    LZF decompression, as used by the binary_compressed PCD files of TruckScenes.
    :param src: <np.uint8: M>. The compressed bytes.
    :param out_len: The size of the decompressed data in bytes.
    :return: <np.uint8: out_len>. The decompressed bytes.
    """
    out = np.empty(out_len, dtype=np.uint8)
    i, o, n = 0, 0, len(src)
    while i < n:
        ctrl = src[i]
        i += 1
        if ctrl < 32:
            length = ctrl + 1
            out[o:o + length] = src[i:i + length]
            i += length
            o += length
        else:
            length = ctrl >> 5
            ref = o - ((ctrl & 0x1f) << 8) - 1
            if length == 7:
                length += src[i]
                i += 1
            ref -= src[i]
            i += 1
            length += 2
            for _ in range(length):
                out[o] = out[ref]
                o += 1
                ref += 1
    return out


def read_pcd(path: str) -> np.ndarray:
    """
    x, y, z and intensity of a PCD file (binary or binary_compressed, float32 fields followed by others).
    :param path: The file.
    :return: <np.float32: N, 4>. x, y, z and intensity of every point.
    """
    with open(path, 'rb') as f:
        data = f.read()
    header_end = data.index(b'DATA ')
    header = data[:header_end].decode('ascii').split('\n')
    kind = data[header_end:data.index(b'\n', header_end)].split()[1].decode()
    body = data[data.index(b'\n', header_end) + 1:]
    fields = next(line.split()[1:] for line in header if line.startswith('FIELDS'))
    sizes = [int(s) for s in next(line.split()[1:] for line in header if line.startswith('SIZE'))]
    types = next(line.split()[1:] for line in header if line.startswith('TYPE'))
    n = int(next(line.split()[1] for line in header if line.startswith('POINTS')))
    dtypes = [np.dtype({'F': 'f', 'U': 'u', 'I': 'i'}[t] + str(s)) for t, s in zip(types, sizes)]
    columns = {}
    if kind == 'binary_compressed':
        comp, raw = np.frombuffer(body[:8], dtype=np.uint32)
        flat = lzf_decompress(np.frombuffer(body[8:8 + comp], dtype=np.uint8), raw).tobytes()
        offset = 0
        for name, dt in zip(fields, dtypes):   # One field after the other.
            columns[name] = np.frombuffer(flat[offset:offset + n * dt.itemsize], dtype=dt)
            offset += n * dt.itemsize
    else:
        rec = np.frombuffer(body[:n * sum(sizes)], dtype=np.dtype(list(zip(fields, dtypes))))
        columns = {name: rec[name] for name in fields}
    return np.column_stack([columns['x'], columns['y'], columns['z'], columns['intensity']]).astype(np.float32)
