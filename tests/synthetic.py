# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Synthetic sweeps for the tests: a spinning lidar in a simple scene (a ground plane and a wall around the car), stored
laser by laser as KITTI stores its sweeps. No dataset is needed.
"""

import numpy as np


def kitti_like_sweep(histogram: np.ndarray, num_lasers: int = 64, firings: int = 2000, seed: int = 0) -> dict:
    """
    A sweep that looks like one of the HDL-64E of KITTI: every laser one full turn, from the top laser down.
    :param histogram: <N>. The histogram of the intensity of the lidar (the intensity of the configuration). The
                      intensity of the points is drawn from it.
    :param num_lasers: The number of lasers.
    :param firings: The number of firings per turn.
    :param seed: The seed of the noise.
    :return: {'points': <np.float32: N, 5> x, y, z, intensity, laser}.
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(histogram, dtype=np.float64)
    p = p / p.sum()
    elevation = np.radians(np.linspace(2.0, -24.8, num_lasers))
    rows = []
    for laser in range(num_lasers):
        azimuth = np.pi - 2 * np.pi * (np.arange(firings) + 0.5) / firings
        el = elevation[laser]
        wall = 12 + 4 * np.sin(3 * azimuth) + rng.normal(0, 0.02, firings)
        ground = 1.73 / np.tan(-el) if el < -0.01 else np.inf
        r = np.minimum(wall / np.cos(el), ground / np.cos(el)) if np.isfinite(ground) else wall / np.cos(el)
        keep = rng.random(firings) > 0.03                      # A few missing returns.
        x = r * np.cos(el) * np.cos(azimuth)
        y = r * np.cos(el) * np.sin(azimuth)
        z = r * np.sin(el)
        intensity = rng.choice(len(p), size=firings, p=p)
        rows.append(np.column_stack([x, y, z, intensity, np.full(firings, laser)])[keep])
    return {'points': np.concatenate(rows).astype(np.float32)}


def write_kitti_bin(sweep: dict, path: str) -> None:
    """
    Store a sweep as KITTI does: x, y, z and the reflectance (0 to 1) as float32, without the laser index.
    :param sweep: A sweep of kitti_like_sweep().
    :param path: The file to write.
    """
    points = sweep['points'][:, :4].copy()
    points[:, 3] /= 255.0
    points.astype(np.float32).tofile(path)


def write_pcd(sweep: dict, path: str) -> None:
    """
    Store a sweep as a binary PCD file with the fields x, y, z (float32), intensity (uint8) and ring (uint16), as many
    lidar drivers write it.
    :param sweep: A sweep of kitti_like_sweep().
    :param path: The file to write.
    """
    points = sweep['points']
    record = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', 'u1'), ('ring', '<u2')])
    data = np.empty(len(points), dtype=record)
    for i, name in enumerate(['x', 'y', 'z', 'intensity', 'ring']):
        data[name] = points[:, i]
    header = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity ring\nSIZE 4 4 4 1 2\n'
              'TYPE F F F U U\nCOUNT 1 1 1 1 1\nWIDTH {0}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {0}\n'
              'DATA binary\n').format(len(points))
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(data.tobytes())
