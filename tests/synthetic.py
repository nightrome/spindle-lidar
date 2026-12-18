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


def write_pcd_with_time(sweep: dict, path: str, firings: int = 2000, period: float = 0.1) -> None:
    """
    Store a sweep as a binary PCD file firing by firing, as many lidar drivers write it, with the fields x, y, z,
    intensity (float32), ring (uint16) and time (float32, seconds since the start of the sweep).
    :param sweep: A sweep of kitti_like_sweep().
    :param path: The file to write.
    :param firings: The number of firings per turn of the sweep.
    :param period: The time of one turn in seconds.
    """
    points = sweep['points']
    azimuth = np.arctan2(points[:, 1], points[:, 0]).astype(np.float64)
    firing = np.clip(np.floor((np.pi - azimuth) / (2 * np.pi) * firings), 0, firings - 1)
    order = np.lexsort((points[:, 4], firing))                 # Firing by firing, the lasers of a firing in order.
    record = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'), ('ring', '<u2'),
                       ('time', '<f4')])
    data = np.empty(len(points), dtype=record)
    for i, name in enumerate(['x', 'y', 'z', 'intensity', 'ring']):
        data[name] = points[order, i]
    data['time'] = firing[order] * period / firings
    header = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity ring time\n'
              'SIZE 4 4 4 4 2 4\nTYPE F F F F U F\nCOUNT 1 1 1 1 1 1\nWIDTH {0}\nHEIGHT 1\n'
              'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {0}\nDATA binary\n').format(len(points))
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(data.tobytes())


def two_lidar_sweep(histogram: np.ndarray, seed: int = 0) -> dict:
    """
    A sweep of a file with lidars of two models and no timestamps: a 64-laser lidar at the origin (lasers 0 to 63),
    then a 16-laser lidar 1.2 m to the side and 0.3 m lower (lasers 64 to 79).
    :param histogram: <N>. The histogram of the intensity (see kitti_like_sweep()).
    :param seed: The seed of the noise.
    :return: {'points': <np.float32: N, 5> x, y, z, intensity, laser}.
    """
    main = kitti_like_sweep(histogram, seed=seed)['points']
    side = kitti_like_sweep(histogram, num_lasers=16, firings=900, seed=seed + 100)['points']
    side[:, :3] += np.array([0.4, 1.1, -0.3], dtype=np.float32)
    side[:, 4] += 64
    return {'points': np.concatenate([main, side])}


def carla_like_sweep(num_lasers: int = 32, firings: int = 900, seed: int = 0, sky: tuple = (),
                     drive: float = 0.0) -> dict:
    """
    A sweep that looks like one of CARLA's ray-cast lidar as LEAD stores it: four parts of half a turn each (the rear
    half, the front half, the front half again and the rear half again), every part laser by laser from the top
    laser down, about half of the rays dropped at random. The lidar is 2 m above the ground in a round wall.
    :param num_lasers: The number of lasers.
    :param firings: The number of rays of a laser in a full turn.
    :param seed: The seed of the dropped rays.
    :param sky: The lasers that see nothing in the first part (as the top lasers of CARLA in an open field).
    :param drive: How far the car drove between the two frames of the sweep, in meters: the last two parts (the frame
                  before) are that far behind the lidar.
    :return: {'points': <np.float32: N, 5> x, y, z, intensity, laser of the part (part times num_lasers plus laser)}.
    """
    rng = np.random.default_rng(seed)
    elevation = np.radians(np.linspace(10.0, -30.0, num_lasers))
    rows = []
    # Clockwise half turns: the rear half from -90 degrees through 180 to 90, the front half from 90 through 0 to -90.
    for part, start in enumerate((-0.5 * np.pi, 0.5 * np.pi, 0.5 * np.pi + 0.01, -0.5 * np.pi + 0.01)):
        for laser in range(num_lasers):
            if part == 0 and laser in sky:
                continue
            azimuth = start - np.pi * np.arange(firings // 2) / (firings // 2)
            el = elevation[laser]
            wall = 15 + 5 * np.sin(2 * azimuth)
            r = np.minimum(wall, 2.0 / np.tan(-el)) / np.cos(el) if el < -0.01 else wall / np.cos(el)
            keep = rng.random(len(azimuth)) > 0.45
            x = r * np.cos(el) * np.cos(azimuth)
            y = r * np.cos(el) * np.sin(azimuth)
            z = r * np.sin(el)
            x = x - drive if part >= 2 else x
            rows.append(np.column_stack([x, y, z, np.ones(len(x)), np.full(len(x), part * num_lasers + laser)])[keep])
    return {'points': np.concatenate(rows).astype(np.float32)}
