# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Helper functions shared by the coders: pack() and unpack() join byte strings into one payload and split it again,
encode_ints() and decode_ints() store integers with the smallest type and Zstandard.
"""

import struct
from typing import List, Tuple

import numpy as np

try:
    from compression import zstd as _zstd       # Python 3.14 and later: Zstandard in the standard library.
except ImportError:
    _zstd = None
    import zstandard

NUM_RINGS = 32             # The number of lasers of the nuScenes lidar.

# Zstandard compression level used by default. Level 19 is slow to encode, but decoding speed is independent of it.
ZSTD_LEVEL = 19
# The error of a damaged Zstandard frame.
ZstdError = _zstd.ZstdError if _zstd is not None else zstandard.ZstdError


def pack(blobs: List[bytes], header: bytes = b'') -> bytes:
    """
    Concatenate byte strings into one payload, such that they can be split again.
    :param blobs: The byte strings.
    :param header: An optional fixed-size header that is stored first.
    :return: The payload.
    """
    lengths = struct.pack('<B{}I'.format(len(blobs)), len(blobs), *[len(b) for b in blobs])
    return header + lengths + b''.join(blobs)


def unpack(payload: bytes, header_size: int = 0) -> Tuple[bytes, List[bytes]]:
    """
    Split a payload created with pack().
    :param payload: The payload.
    :param header_size: The size of the fixed header.
    :return: (header, blobs).
    """
    header = payload[:header_size]
    n = payload[header_size]
    lengths = struct.unpack_from('<{}I'.format(n), payload, header_size + 1)
    offset = header_size + 1 + 4 * n
    blobs = []
    for length in lengths:
        blobs.append(payload[offset:offset + length])
        offset += length
    return header, blobs


def zstd_compress(data: bytes, level: int = ZSTD_LEVEL) -> bytes:
    """
    Compress bytes with Zstandard: with the module of the standard library from Python 3.14 on, else with the
    package zstandard. Both use libzstd and give the same bytes for the same version of libzstd (1.5.6 and 1.5.7 give
    the same bytes as well). The frame holds the size of the data.
    """
    if _zstd is not None:
        return _zstd.compress(data, level=level)
    return zstandard.ZstdCompressor(level=level).compress(data)


def zstd_decompress(data: bytes) -> bytes:
    """ Decompress bytes with Zstandard. """
    if _zstd is not None:
        return _zstd.decompress(data)
    return zstandard.ZstdDecompressor().decompress(data)



def smallest_int_type(values: np.ndarray) -> np.dtype:
    """ Return the smallest signed integer type that can hold all values. """
    lo, hi = int(values.min(initial=0)), int(values.max(initial=0))
    for dtype in (np.int8, np.int16, np.int32):
        if np.iinfo(dtype).min <= lo and hi <= np.iinfo(dtype).max:
            return np.dtype(dtype)
    return np.dtype(np.int64)


def encode_ints(values: np.ndarray) -> bytes:
    """ Store integers with the smallest type and Zstandard. The type is stored in the first byte. """
    dtype = smallest_int_type(values)
    return bytes([dtype.itemsize]) + zstd_compress(values.astype(dtype).tobytes())


def decode_ints(data: bytes) -> np.ndarray:
    """ Invert encode_ints(). """
    dtype = {1: np.int8, 2: np.int16, 4: np.int32, 8: np.int64}[data[0]]
    return np.frombuffer(zstd_decompress(data[1:]), dtype=dtype).astype(np.int64)
