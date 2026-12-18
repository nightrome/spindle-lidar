# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The top lidar of the Waymo Open Dataset (v1.4, the official TFRecord files of the segments), read without TensorFlow:
the TFRecord container, the protobuf fields and the compressed range images are parsed here. The main functions are
read_top() and sweep_from_top(). read_top() also reads the four short-range lidars (see LIDARS).
"""

import struct
import zlib
from typing import List, Optional

import numpy as np


def varint(buf: memoryview, i: int) -> (int, int):
    """
    A protobuf varint.
    :param buf: The bytes.
    :param i: The position of the varint.
    :return: (the value, the position after it).
    """
    value, shift = 0, 0
    while True:
        b = buf[i]
        i += 1
        value |= (b & 0x7f) << shift
        if b < 0x80:
            return value, i
        shift += 7


def proto_fields(buf: memoryview):
    """
    (field number, wire type, value) of every field of a protobuf message. Submessages stay bytes.
    :param buf: The message.
    :return: A generator of (field number, wire type, value).
    """
    i, n = 0, len(buf)
    while i < n:
        key, i = varint(buf, i)
        num, wire = key >> 3, key & 7
        if wire == 0:
            value, i = varint(buf, i)
        elif wire == 1:
            value, i = buf[i:i + 8], i + 8
        elif wire == 2:
            length, i = varint(buf, i)
            value, i = buf[i:i + length], i + length
        elif wire == 5:
            value, i = buf[i:i + 4], i + 4
        else:
            raise ValueError('unknown wire type {}'.format(wire))
        yield num, wire, value


def matrix_float(blob: bytes) -> np.ndarray:
    """
    A zlib compressed MatrixFloat (field 1: the packed floats, field 2: the shape, whose field 1 holds the dims).
    :param blob: The compressed message.
    :return: The matrix in its shape.
    """
    data, dims = None, []
    for num, wire, value in proto_fields(memoryview(zlib.decompress(blob))):
        if num == 1:
            data = np.frombuffer(value, dtype='<f4')
        elif num == 2:
            for n2, w2, v2 in proto_fields(value):
                if w2 == 0:
                    dims.append(v2)
                else:   # Packed.
                    j = 0
                    while j < len(v2):
                        d, j = varint(v2, j)
                        dims.append(d)
    return data.reshape(dims)


def tfrecord(path: str, index: int) -> Optional[bytes]:
    """
    One record of a TFRecord file (each record is stored as length, CRC, data, CRC).
    :param path: The file.
    :param index: The record.
    :return: The data of the record, or None if the file has fewer records.
    """
    with open(path, 'rb') as f:
        for _ in range(index):
            head = f.read(8)
            if len(head) < 8:
                return None
            f.seek(struct.unpack('<Q', head)[0] + 8, 1)
        head = f.read(8)
        if len(head) < 8:
            return None
        length = struct.unpack('<Q', head)[0]
        f.seek(4, 1)
        return f.read(length)


TOP = 1                     # LaserName.TOP.
# The lidars of a frame by name (LaserName): the top lidar and the four short-range lidars.
LIDARS = {'TOP': 1, 'FRONT': 2, 'SIDE_LEFT': 3, 'SIDE_RIGHT': 4, 'REAR': 5}


def packed_doubles(wire: int, value) -> List[float]:
    """
    The values of a repeated double field: packed (wire type 2) or a single value (wire type 1).
    :param wire: The wire type.
    :param value: The bytes of the field.
    :return: The values.
    """
    return list(np.frombuffer(bytes(value), dtype='<f8'))


def read_top(path: str, index: int, lidar: int = TOP) -> Optional[dict]:
    """
    The top lidar of one frame of a segment, or another lidar of the frame.
    :param path: The TFRecord file of the segment.
    :param index: The frame.
    :param lidar: The lidar (LaserName, see LIDARS). The four short-range lidars store no beam inclinations: their
                  beams (the 200 rows of the range image) are spread evenly between the smallest and the largest
                  inclination of the calibration, as in the devkit (range_image_utils.compute_inclination()). They
                  store no pose of every pixel.
    :return: None if the file has fewer frames, else a dict with 'range_image' <np.float32: 64, 2650, 4> (the first
             return; 200, 600, 4 for a short-range lidar), 'inclinations' <np.float64: 64> (as stored, the lowest beam
             first), 'extrinsic' <np.float64: 4, 4>, and the sizes in bytes of what Waymo stores for it:
             'stored_range_image' (the compressed range image of the first return), 'stored_pose' (the compressed pose
             of every pixel).
    """
    frame = tfrecord(path, index)
    if frame is None:
        return None
    out, bounds = {}, {}
    for num, wire, value in proto_fields(memoryview(frame)):
        if num == 1:                                    # Frame.context.
            for n2, w2, cal in proto_fields(value):
                if n2 != 3:                             # Context.laser_calibrations.
                    continue
                fields = list(proto_fields(cal))
                if not any(n == 1 and v == lidar for n, w, v in fields):
                    continue
                incl = []
                for n3, w3, v3 in fields:
                    if n3 == 2:                         # beam_inclinations.
                        incl += packed_doubles(w3, v3)
                    elif n3 in (3, 4):                  # beam_inclination_min, beam_inclination_max.
                        bounds[n3] = packed_doubles(w3, v3)[0]
                    elif n3 == 5:                       # extrinsic (Transform.transform, 16 doubles, row major).
                        tr = []
                        for n4, w4, v4 in proto_fields(v3):
                            tr += packed_doubles(w4, v4)
                        out['extrinsic'] = np.array(tr).reshape(4, 4)
                out['inclinations'] = np.array(incl)
        elif num == 5:                                  # Frame.lasers.
            fields = list(proto_fields(value))
            if not any(n == 1 and v == lidar for n, w, v in fields):
                continue
            for n2, w2, image in fields:
                if n2 != 2:                             # Laser.ri_return1.
                    continue
                for n3, w3, blob in proto_fields(image):
                    if n3 == 2:                         # RangeImage.range_image_compressed.
                        out['stored_range_image'] = len(blob)
                        out['range_image'] = matrix_float(bytes(blob))
                    elif n3 == 4:                       # RangeImage.range_image_pose_compressed.
                        out['stored_pose'] = len(blob)
    if 'range_image' in out and len(out.get('inclinations', [])) == 0:
        # No beam inclinations stored (the short-range lidars): the beams are spread evenly, the lowest first.
        height = out['range_image'].shape[0]
        out['inclinations'] = bounds[3] + (np.arange(height) + 0.5) / height * (bounds[4] - bounds[3])
    return out


def sweep_from_top(top: dict, name: str) -> dict:
    """
    The point cloud of the top lidar: x, y, z from the range, the beam inclination and the azimuth of the column, the
    intensity as 255 tanh(intensity), and the row of the range image as the laser index.
    :param top: The output of read_top().
    :param name: The name of the sweep.
    :return: A sweep as in readers.py, with 'column' (the column of every point), and the sizes of Waymo's storage
             ('stored_range_image', 'stored_pose').
    """
    ri = top['range_image']
    width = ri.shape[1]
    valid = ri[..., 0] > 0
    rows, cols = np.nonzero(valid)                      # Row by row, the order of the range image.
    r = ri[rows, cols, 0].astype(np.float64)
    ext = top['extrinsic']
    incl = top['inclinations'][::-1][rows]
    az = (1 - 2 * (cols + 0.5) / width) * np.pi - np.arctan2(ext[1, 0], ext[0, 0])
    xyz = r[:, None] * np.stack([np.cos(incl) * np.cos(az), np.cos(incl) * np.sin(az), np.sin(incl)], axis=1)
    intensity = np.round(255 * np.tanh(np.maximum(ri[rows, cols, 1].astype(np.float64), 0)))
    points = np.column_stack([xyz, intensity, rows]).astype(np.float32)
    keep = np.isfinite(points).all(axis=1)
    return {'name': name, 'points': points[keep], 'column': cols[keep].astype(np.int64),
            'stored_range_image': top['stored_range_image'], 'stored_pose': top.get('stored_pose', 0)}
