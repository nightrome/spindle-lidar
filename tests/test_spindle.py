# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Tests of Spindle. Most tests need no dataset: they code a synthetic sweep. The last test codes real sweeps of every
dataset whose folder is given in an environment variable, e.g. SPINDLE_DATA_KITTI_HDL64E=/data/kitti/dataset/sequences
(see the entry layout of the reader of each configuration). Run them with: python -m pytest tests
"""

import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spindle_lidar import api, codec, fast, fit, readers  # noqa: E402
from synthetic import (carla_like_sweep, kitti_like_sweep, two_lidar_sweep, write_kitti_bin, write_pcd,  # noqa: E402
                       write_pcd_with_time)

BOUND = 0.02
FAST = fast.available()       # Whether this installation has the compiled core of spindle-fast.
needs_fast = pytest.mark.skipif(not FAST, reason='spindle-fast is not built (no C compiler)')
# The SHA-256 of the payload of the synthetic sweep at 2 cm. If it changes, the format changed.
PAYLOAD_SHA256 = 'cf6f635305e52421f617e4b1a189c9021cfee00f21657d3896b6f566abf1c1c1'
# The SHA-256 of the decoded points of tests/data/synthetic_v5.spdl. The same on every platform: the decoder gives the
# same bits everywhere.
DECODED_SHA256 = '9e591ed5a90c368f2ff690795d3f6c33560aa5d0dc7780e3f4cad18b5185c461'


@pytest.fixture(scope='module')
def synthetic():
    config = api.load_config('kitti_hdl64e')
    return config, kitti_like_sweep(config['intensity']['histogram'])


def check_rules(original: np.ndarray, decoded: np.ndarray, bound: float) -> None:
    """ Every point is kept, in its order, with its laser, and within the bound. """
    assert len(decoded) == len(original)
    assert np.array_equal(decoded[:, 4], original[:, 4])
    error = np.linalg.norm(decoded[:, :3].astype(np.float64) - original[:, :3].astype(np.float64), axis=1)
    assert error.max() <= bound


def test_configs():
    """ Every shipped configuration loads. """
    names = api.lidars()
    assert len(names) == 60
    for name in names:
        assert api.load_config(name).name == name


def test_round_trip(synthetic):
    """ The synthetic sweep is coded by the codec itself, not stored as it is, and decodes within the rules. """
    config, sweep = synthetic
    spindle = codec.SpindleCodec(config, BOUND)
    payload = spindle.encode(sweep['points'])
    assert spindle.last_fallback == []
    assert 8 * len(payload) / len(sweep['points']) < 8          # Far below the 128 bits of five float32.
    check_rules(sweep['points'], codec.SpindleCodec(config, BOUND).decode(payload), BOUND)
    assert hashlib.sha256(payload).hexdigest() == PAYLOAD_SHA256


def test_fast_built():
    """ Where the core of spindle-fast must be built (CI, the wheels of a release), it is. """
    if os.environ.get('SPINDLE_REQUIRE_FAST'):
        assert FAST


@needs_fast
def test_fast(synthetic):
    """ spindle-fast: its own core (format version 6), every rule holds (the full check of the default encoder finds
    nothing), the payload is the same for every number of threads, and api.decode() reads it. """
    config, sweep = synthetic
    normal = codec.SpindleCodec(config, BOUND).encode(sweep['points'])
    coder = codec.SpindleCodec(config, BOUND, fast=True, threads=1)
    payload = coder.encode(sweep['points'])
    assert payload[0] == fast.FAST_VERSION and coder.last_fallback == []
    assert codec.SpindleCodec(config, BOUND).check(payload, sweep['points']) is None
    assert len(normal) < len(payload) < 2 * len(normal)
    assert payload == codec.SpindleCodec(config, BOUND, fast=True, threads=4).encode(sweep['points'])
    other = kitti_like_sweep(config['intensity']['histogram'], seed=5)
    check_rules(other['points'], api.decode(api.encode(config, other, BOUND, fast=True), config)['points'], BOUND)
    # Two lidars of one model in a file, each in its own frame.
    two = two_lidar_sweep(config['intensity']['histogram'])
    poses = [(np.eye(3), np.zeros(3)), (np.eye(3), np.array([0.4, 1.1, -0.3]))]
    spindle = codec.copy_config(config, lidars=2)
    payload = codec.SpindleCodec(spindle, BOUND, poses, fast=True).encode(two['points'])
    assert payload[0] == fast.FAST_VERSION
    check_rules(two['points'], codec.SpindleCodec(spindle, BOUND, poses).decode(payload), BOUND)


@needs_fast
def test_fast_damaged(synthetic):
    """ A damaged payload of spindle-fast gives an error or other points, never a crash of the decoder. """
    config, sweep = synthetic
    payload = bytearray(codec.SpindleCodec(config, BOUND, fast=True).encode(sweep['points']))
    rng = np.random.default_rng(0)
    for trial in range(300):
        bad = bytearray(payload)
        if trial % 3 == 0:
            bad = bad[:int(rng.integers(2, len(bad)))]                  # Cut short.
        else:
            for i in rng.integers(2, len(bad), size=1 + trial % 5):     # A few bytes changed.
                bad[i] = int(rng.integers(0, 256))
        try:
            codec.SpindleCodec(config, BOUND).decode(bytes(bad))
        except Exception:  # noqa: BLE001  (any error is fine, a crash is not)
            pass


def test_stored_file():
    """ A Spindle file written by version 1.0.0 (payload format 5) still decodes to the same sweep. A new version of
    Spindle must keep this test as it is and add a file of every new format. """
    config = api.load_config('kitti_hdl64e')
    sweep = kitti_like_sweep(config['intensity']['histogram'], firings=400, seed=7)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'synthetic_v5.spdl'), 'rb') as f:
        data = f.read()
    out = api.decode(data)
    assert out['lidar'] == 'kitti_hdl64e' and out['bound'] == BOUND
    check_rules(sweep['points'], out['points'], BOUND)
    assert hashlib.sha256(out['points'].tobytes()).hexdigest() == DECODED_SHA256
    assert api.encode(config, sweep, BOUND) == data                    # The encoder still writes the same bytes.


def test_deterministic(synthetic):
    """ The same sweep gives the same bytes every time. """
    config, sweep = synthetic
    assert api.encode(config, sweep, BOUND) == api.encode(config, sweep, BOUND)


def test_threads(synthetic):
    """ The encoder writes the same bytes with one thread and with several (also for a file with two lidars). """
    config, sweep = synthetic
    assert api.encode(config, sweep, BOUND, threads=1) == api.encode(config, sweep, BOUND, threads=4)
    two = two_lidar_sweep(config['intensity']['histogram'])
    poses = [(np.eye(3), np.zeros(3)), (np.eye(3), np.array([0.4, 1.1, -0.3]))]
    spindle = codec.copy_config(config, lidars=2)
    one = codec.SpindleCodec(spindle, BOUND, poses, threads=1).encode(two['points'])
    assert one == codec.SpindleCodec(spindle, BOUND, poses, threads=4).encode(two['points'])


def test_bounds(synthetic):
    """ Any bound can be chosen: the error stays within it, and a larger bound gives a smaller payload. """
    config, sweep = synthetic
    sizes = []
    for bound in [0.005, 0.01, 0.04, 0.1]:
        data = api.encode(config, sweep, bound)
        out = api.decode(data)
        assert out['bound'] == bound
        check_rules(sweep['points'], out['points'], bound)
        sizes.append(len(data))
    assert sizes == sorted(sizes, reverse=True)


def test_file(synthetic):
    """ A Spindle file names its configuration and bound, so it decodes without them. """
    config, sweep = synthetic
    data = api.encode(config, sweep, BOUND)
    out = api.decode(data)
    assert out['lidar'] == 'kitti_hdl64e' and out['bound'] == BOUND
    check_rules(sweep['points'], out['points'], BOUND)
    with pytest.raises(ValueError):
        api.decode(b'not a Spindle file')


def test_unusual_sweep(synthetic):
    """ A sweep that does not look like the lidar (random points) still decodes within the rules. """
    config, sweep = synthetic
    rng = np.random.default_rng(1)
    points = sweep['points'][:5000].copy()
    points[:, :3] = rng.uniform(-50, 50, (len(points), 3)).astype(np.float32)
    out = api.decode(api.encode(config, {'points': points}, BOUND))
    check_rules(points, out['points'], BOUND)


def test_command_line(synthetic, tmp_path):
    """ spindle encode and spindle decode on a sweep stored as KITTI stores it. """
    config, sweep = synthetic
    path = str(tmp_path / '000000.bin')
    write_kitti_bin(sweep, path)
    run = [sys.executable, '-m', 'spindle_lidar']
    subprocess.run(run + ['encode', 'kitti_hdl64e', path, '--bound', '0.04', '-o', str(tmp_path / 'a.spdl')],
                   check=True)
    subprocess.run(run + ['decode', str(tmp_path / 'a.spdl'), '-o', str(tmp_path / 'a.npy')], check=True)
    original = api.read_sweep(config, path)['points']
    check_rules(original, np.load(str(tmp_path / 'a.npy')), 0.04)


@pytest.mark.filterwarnings('error:.*stored as it is:UserWarning')
def test_fit(synthetic, tmp_path):
    """ fit makes a configuration for a new lidar from a few sweeps, and Spindle codes its sweeps with it. """
    config, _ = synthetic
    folder = tmp_path / 'sweeps'
    folder.mkdir()
    for seed in range(4):
        sweep = kitti_like_sweep(config['intensity']['histogram'], seed=seed)
        write_kitti_bin(sweep, str(folder / '{:06d}.bin'.format(seed)))
    subprocess.run([sys.executable, '-m', 'spindle_lidar', 'fit', str(folder), '--name', 'my_lidar', '--out',
                    str(tmp_path)], check=True)
    new = api.load_config(str(tmp_path / 'my_lidar.json'))
    sweep = api.read_sweep(new, str(folder / '000000.bin'))
    data = api.encode(new, sweep, BOUND)
    check_rules(sweep['points'], api.decode(data, new)['points'], BOUND)
    assert 8 * len(data) / len(sweep['points']) < 16
    if FAST:
        check_rules(sweep['points'], api.decode(api.encode(new, sweep, BOUND, fast=True), new)['points'], BOUND)


def test_fit_pcd(synthetic, tmp_path):
    """ fit on PCD files that store the laser index (ring), with the default output folder (the current one). """
    config, _ = synthetic
    folder = tmp_path / 'my_lidar'
    folder.mkdir()
    for seed in range(4):
        sweep = kitti_like_sweep(config['intensity']['histogram'], seed=seed)
        write_pcd(sweep, str(folder / '{:06d}.pcd'.format(seed)))
    # Run in another folder, so that spindle_lidar is found through PYTHONPATH when it is not installed.
    package = os.path.dirname(os.path.dirname(os.path.abspath(api.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [package, os.environ.get('PYTHONPATH')])))
    subprocess.run([sys.executable, '-m', 'spindle_lidar', 'fit', str(folder)], check=True, cwd=str(tmp_path), env=env)
    new = api.load_config(str(tmp_path / 'my_lidar.json'))
    sweep = api.read_sweep(new, str(folder / '000000.pcd'))
    expected = kitti_like_sweep(config['intensity']['histogram'], seed=0)['points']
    assert np.array_equal(sweep['points'][:, 4], expected[:, 4])       # The laser index is the stored ring.
    codec_ = codec.SpindleCodec(new, BOUND)
    payload = codec_.encode(sweep['points'], sweep.get('column'), sweep.get('extra'))
    assert codec_.last_fallback == []                                    # Coded, not stored as it is.
    check_rules(sweep['points'], codec.SpindleCodec(new, BOUND).decode(payload), BOUND)
    assert 8 * len(payload) / len(sweep['points']) < 16


def test_fit_pcd_with_time(synthetic, tmp_path):
    """ fit on PCD files stored firing by firing with a timestamp per point: the time is an extra channel. """
    config, _ = synthetic
    folder = tmp_path / 'timed_lidar'
    folder.mkdir()
    for seed in range(4):
        sweep = kitti_like_sweep(config['intensity']['histogram'], num_lasers=32, seed=seed)
        write_pcd_with_time(sweep, str(folder / '{:06d}.pcd'.format(seed)))
    package = os.path.dirname(os.path.dirname(os.path.abspath(api.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [package, os.environ.get('PYTHONPATH')])))
    subprocess.run([sys.executable, '-m', 'spindle_lidar', 'fit', str(folder)], check=True, cwd=str(tmp_path), env=env)
    new = api.load_config(str(tmp_path / 'timed_lidar.json'))
    assert 'time' in new['extra']
    sweep = api.read_sweep(new, str(folder / '000000.pcd'))
    decoded = api.decode(api.encode(new, sweep, BOUND), new)
    check_rules(sweep['points'], decoded['points'], BOUND)
    error = np.abs(np.asarray(decoded['extra']['time']) - np.asarray(sweep['extra']['time']))
    assert error.max() * new['extra']['time']['unit'] <= new['extra']['time']['bound']
    # The check of fit for the order by the azimuth codes the sweeps with their extra channels.
    assert fit.decodes(new, [sweep])
    # spindle-fast codes the time without decoding the core first: the same rules hold.
    if FAST:
        payload = codec.SpindleCodec(new, BOUND, fast=True).encode(sweep['points'], sweep.get('column'),
                                                                   sweep['extra'])
        assert payload[0] == fast.FAST_VERSION
        assert codec.SpindleCodec(new, BOUND).check(payload, sweep['points'], sweep['extra']) is None


@pytest.mark.filterwarnings('error:.*stored as it is:UserWarning')
def test_two_models_without_time(synthetic, tmp_path):
    """ A file with lidars of two models and no timestamps: fit makes one configuration per model, and the file is
    coded (not stored as it is) and decoded in its order. """
    config, _ = synthetic
    folder = tmp_path / 'two'
    folder.mkdir()
    for seed in range(4):
        write_pcd(two_lidar_sweep(config['intensity']['histogram'], seed=seed), str(folder / '{:06d}.pcd'.format(seed)))
    subprocess.run([sys.executable, '-m', 'spindle_lidar', 'fit', str(folder), '--out', str(tmp_path)], check=True)
    new = api.load_config(str(tmp_path / 'two.json'))
    assert len(new['parts']) == 2
    sweep = api.read_sweep(new, str(folder / '000000.pcd'))
    data = api.encode(new, sweep, BOUND)
    check_rules(sweep['points'], api.decode(data, new)['points'], BOUND)
    assert 8 * len(data) / len(sweep['points']) < 16
    if FAST:
        check_rules(sweep['points'], api.decode(api.encode(new, sweep, BOUND, fast=True), new)['points'], BOUND)


def test_parts_in_lidar_frames(synthetic, tmp_path):
    """ A file with two lidars without their poses (nuPlan, nuReasoning): every part is one lidar, coded in its own
    frame with its pose in the payload. A float channel with NaN, predicted by the range, is lossless. """
    from scipy.spatial.transform import Rotation
    config, sweep = synthetic
    points = sweep['points']
    part = dict(config.data, name='one_frame', channels=codec.CORE_CHANNELS + ['range'],
                extra={'range': {'coder': 'float', 'step': 0.001, 'nan': True, 'predict': 'range'}})
    codec.LidarConfig(part).save(str(tmp_path / 'one_frame.json'))
    whole = {'name': 'two_frames', 'lidar': 'two lidars', 'datasets': [], 'format_version': codec.FORMAT_VERSION,
             'reader': config['reader'], 'parts': [{'config': 'one_frame', 'lasers': [0, 64], 'lidar': 0},
                                                   {'config': 'one_frame', 'lasers': [64, 128], 'lidar': 1}],
             'channels': part['channels'], 'extra': part['extra']}
    codec.LidarConfig(whole).save(str(tmp_path / 'two_frames.json'))
    new = codec.LidarConfig.load(str(tmp_path / 'two_frames.json'))
    poses = [(Rotation.from_rotvec([0.0, 0.0, 0.3]).as_matrix(), np.array([1.0, 0.5, 1.8])),
             (Rotation.from_rotvec([0.1, -0.05, 2.0]).as_matrix(), np.array([-0.5, 0.2, 0.9]))]
    both = []
    for k, (rot, trans) in enumerate(poses):
        p = points.copy()
        p[:, :3] = (points[:, :3].astype(np.float64) @ rot.T + trans).astype(np.float32)
        p[:, 4] += 64 * k
        both.append(p)
    both = np.concatenate(both)
    # The range of the first lidar in mm, NaN for the second (nuReasoning: only the top lidar has one).
    rng = np.round(np.linalg.norm(points[:, :3].astype(np.float64), axis=1) * 1000) / 1000
    values = np.r_[rng, np.full(len(points), np.nan)].astype(np.float32)
    spindle = codec.SpindleCodec(new, BOUND, poses)
    payload = spindle.encode(both, None, {'range': values})
    assert spindle.last_fallback == []
    decoder = codec.SpindleCodec(new, BOUND)
    check_rules(both, decoder.decode(payload), BOUND)
    got = decoder.last_extra['range']
    assert np.array_equal(np.isnan(got), np.isnan(values))
    assert np.array_equal(got[:len(points)], values[:len(points)])
    # The geometry in the frames of the lidars (below 8 bits, see test_round_trip()), the range a few bits.
    assert 8 * len(payload) / len(both) < 12


def test_fit_decimal_time(synthetic, tmp_path):
    """ fit on files with a float64 time in seconds on a 1 us tick: the time is a decimal tick of the stored floats. """
    config, _ = synthetic
    folder = tmp_path / 'timed'
    folder.mkdir()
    record = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', 'u1'), ('ring', '<u2'),
                       ('time', '<f8')])
    for seed in range(4):
        points = kitti_like_sweep(config['intensity']['histogram'], num_lasers=32, seed=seed)['points']
        data = np.empty(len(points), dtype=record)
        for i, name in enumerate(['x', 'y', 'z', 'intensity', 'ring']):
            data[name] = points[:, i]
        azimuth = np.arctan2(points[:, 1], points[:, 0]).astype(np.float64)
        firing = np.clip(np.floor((np.pi - azimuth) / (2 * np.pi) * 2000), 0, 1999)
        # 50 us per firing and 1 us per laser within a firing, not exact in binary.
        data['time'] = (firing * 50 + points[:, 4]) * 1e-6
        np.save(str(folder / '{:06d}.npy'.format(seed)), data)
    subprocess.run([sys.executable, '-m', 'spindle_lidar', 'fit', str(folder), '--out', str(tmp_path)], check=True)
    new = api.load_config(str(tmp_path / 'timed.json'))
    assert new['extra']['time']['unit'] == pytest.approx(1e-6)
    sweep = api.read_sweep(new, str(folder / '000001.npy'))
    decoded = api.decode(api.encode(new, sweep, BOUND), new)
    check_rules(sweep['points'], decoded['points'], BOUND)
    time = np.asarray(decoded['extra']['time']) * new['extra']['time']['unit']
    assert np.abs(time - np.load(str(folder / '000001.npy'))['time']).max() < 1e-12


def test_firing_longer_than_the_lasers(tmp_path):
    """ A firing with more points than lasers has no laser for some points: an error, not random laser indices. """
    def firing(azimuth, count):
        el = np.radians(np.linspace(10, -10, count))
        return np.c_[20 * np.cos(el) * np.cos(azimuth), 20 * np.cos(el) * np.sin(azimuth), 20 * np.sin(el)]
    xyz = np.vstack([firing(0.1, 4), firing(0.2, 5), firing(0.3, 4)])
    cloud = np.zeros(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('i', '<f4')])
    cloud['x'], cloud['y'], cloud['z'], cloud['i'] = xyz[:, 0], xyz[:, 1], xyz[:, 2], 5
    np.save(str(tmp_path / 'a.npy'), cloud)
    reader = {'format': 'npy', 'root': str(tmp_path), 'folders': [''], 'extension': '.npy',
              'fields': {'x': 'x', 'y': 'y', 'z': 'z', 'intensity': 'i'}, 'laser_index': 'firing_order',
              'firing_split': 'elevation_jump', 'firing_jump_deg': 1.0,
              'laser_model': {'elevation': list(np.linspace(10, -10, 4)), 'height': [0.0] * 4, 'azimuth': [0.0] * 4}}
    with pytest.raises(ValueError, match='a firing has 5 points'):
        readers.read_generic(reader, str(tmp_path / 'a.npy'))
    # The same file with a model of five lasers is fine, and every point gets a laser of the model.
    reader['laser_model'] = {'elevation': list(np.linspace(10, -10, 5)), 'height': [0.0] * 5, 'azimuth': [0.0] * 5}
    lasers = readers.read_generic(reader, str(tmp_path / 'a.npy'))['points'][:, 4]
    assert lasers.min() >= 0 and lasers.max() <= 4


def test_errors(synthetic, tmp_path):
    """ Wrong input gives a clear error, also on the command line (a message, no traceback). """
    config, sweep = synthetic
    with pytest.raises(ValueError):
        api.load_config('no_such_lidar')
    with pytest.raises(ValueError):
        api.encode(config, sweep, 0)
    with pytest.raises(ValueError):
        api.encode(config, dict(sweep, config='kitti360_hdl64e'), BOUND)
    run = subprocess.run([sys.executable, '-m', 'spindle_lidar', 'encode', 'no_such_lidar', 'x.bin'],
                         capture_output=True, text=True)
    assert run.returncode != 0 and 'Error:' in run.stderr and 'Traceback' not in run.stderr


def test_plot(synthetic, tmp_path):
    """ The plot of a sweep before and after coding. """
    pytest.importorskip('matplotlib')
    from spindle_lidar.plot import plot_sweep
    config, sweep = synthetic
    data = api.encode(config, sweep, BOUND)
    out = str(tmp_path / 'sweep.png')
    plot_sweep(sweep['points'], api.decode(data)['points'], BOUND, 8 * len(data) / len(sweep['points']), out=out)
    assert os.path.getsize(out) > 0


def test_py123d(synthetic):
    """ The 123D adapter on a synthetic KITTI-360 sweep in the frame of the car, as 123D hands it over. """
    pytest.importorskip('py123d')
    from spindle_lidar import py123d_codec as adapter
    config = api.load_config('kitti360_hdl64e')
    sweep = kitti_like_sweep(config['intensity']['histogram'])
    pose = np.eye(4)
    pose[:3, 3] = [0.8, 0.3, 1.7]
    xyz = sweep['points'][:, :3] + pose[:3, 3].astype(np.float32)
    features = {adapter.INTENSITY: sweep['points'][:, 3].astype(np.uint8),
                adapter.IDS: np.full(len(xyz), adapter.TOP, dtype=np.uint8)}
    blob = adapter.encode_sweep(xyz, features, {adapter.TOP: pose}, 'kitti360', adapter.SpindleCodecConfig())
    assert adapter.is_spindle_binary(blob)
    decoded, decoded_features = adapter.load_sweep(blob)
    assert np.linalg.norm(decoded.astype(np.float64) - xyz, axis=1).max() <= BOUND
    assert np.array_equal(decoded_features[adapter.IDS], features[adapter.IDS])
    assert 8 * len(blob) / len(xyz) < 16


def test_py123d_registry(synthetic):
    """ The functions for the codec registry of 123D: the pose as 7 values, the settings from the codec config. """
    pytest.importorskip('py123d')
    from types import SimpleNamespace
    from spindle_lidar import py123d_codec as adapter
    config = api.load_config('kitti360_hdl64e')
    sweep = kitti_like_sweep(config['intensity']['histogram'])
    angle = 0.3                                                  # A lidar turned by 0.3 rad about z.
    pose = [0.8, 0.3, 1.7, np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]
    matrix = adapter.pose_matrix(pose)
    assert np.allclose(matrix[:3, :3] @ matrix[:3, :3].T, np.eye(3))
    xyz = (sweep['points'][:, :3].astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32)
    features = {adapter.INTENSITY: sweep['points'][:, 3].astype(np.uint8)}      # No lidar ids: one lidar.
    settings = SimpleNamespace(spindle_dataset='kitti360', spindle_bound_m=BOUND, spindle_near='keep',
                               spindle_config='')
    blob = adapter.encode_point_cloud(xyz, features, settings, {adapter.TOP: pose})
    decoded, decoded_features = adapter.decode_point_cloud(blob)
    assert np.linalg.norm(decoded.astype(np.float64) - xyz, axis=1).max() <= BOUND
    assert set(decoded_features) == {adapter.INTENSITY}
    assert 8 * len(blob) / len(xyz) < 16
    with pytest.raises(ValueError, match='dataset'):
        adapter.encode_point_cloud(xyz, features, SimpleNamespace(), {adapter.TOP: pose})


def test_py123d_general(synthetic):
    """
    A dataset of 123D without a tested path: a configuration is fitted on the first sweep and carried in the blob, the
    next sweep reuses it, a lidar with few points is stored on the grid, and every feature but the intensity is exact.
    """
    pytest.importorskip('py123d')
    import warnings
    from types import SimpleNamespace
    from spindle_lidar import py123d_codec as adapter
    sweep = kitti_like_sweep(api.load_config('kitti360_hdl64e')['intensity']['histogram'])
    pose = [0.8, 0.3, 1.7, 1.0, 0.0, 0.0, 0.0]
    xyz = (sweep['points'][:, :3] + np.array(pose[:3], dtype=np.float32)).astype(np.float32)
    n, few = len(xyz), 500
    rng = np.random.RandomState(1)
    xyz = np.r_[xyz, rng.uniform(-30, 30, (few, 3)).astype(np.float32)]   # A second lidar with few points.
    features = {adapter.IDS: np.r_[np.full(n, adapter.TOP), np.full(few, 7)].astype(np.uint8),
                adapter.INTENSITY: np.r_[sweep['points'][:, 3], rng.randint(0, 256, few)].astype(np.uint8),
                adapter.CHANNEL: np.r_[sweep['points'][:, 4], np.zeros(few)].astype(np.uint8),
                adapter.TIMESTAMPS: 1_700_000_000_000_000 + np.arange(n + few, dtype=np.int64) // 50}
    settings = SimpleNamespace(spindle_dataset='a_new_dataset', spindle_bound_m=BOUND, spindle_near='keep',
                               spindle_config='')
    adapter._FITTED.clear()
    adapter._FITS.clear()
    for k in range(2):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            blob = adapter.encode_point_cloud(xyz, features, settings, {adapter.TOP: pose})
        assert any('fits a configuration' in str(w.message) for w in caught) == (k == 0)
        assert blob[4] == adapter.VERSION_LIDARS
        decoded, got = adapter.decode_point_cloud(blob)
        assert np.linalg.norm(decoded.astype(np.float64) - xyz, axis=1).max() <= BOUND
        for key in (adapter.IDS, adapter.CHANNEL, adapter.TIMESTAMPS):
            assert np.array_equal(got[key], features[key]), key
        assert 8 * len(blob) / len(xyz) < 16


def test_py123d_routed_subset(synthetic):
    """
    123D picks the codec per lidar: its lidar writer hands over only the lidars that use Spindle (here the top lidar of
    a sweep whose front lidar goes to kedec), with the poses of these lidars and a codec config that has only
    spindle_dataset and spindle_bound_m. The rows come back in their order, every feature but the intensity exact.
    """
    pytest.importorskip('py123d')
    import warnings
    from types import SimpleNamespace
    from spindle_lidar import py123d_codec as adapter
    sweep = kitti_like_sweep(api.load_config('kitti360_hdl64e')['intensity']['histogram'], firings=1000)
    pose = [0.8, 0.3, 1.7, 1.0, 0.0, 0.0, 0.0]
    xyz = (sweep['points'][:, :3] + np.array(pose[:3], dtype=np.float32)).astype(np.float32)
    n = len(xyz)
    features = {adapter.IDS: np.full(n, adapter.TOP, dtype=np.uint8),
                adapter.INTENSITY: sweep['points'][:, 3].astype(np.uint8),
                adapter.CHANNEL: sweep['points'][:, 4].astype(np.uint8),
                adapter.TIMESTAMPS: 1_700_000_000_000_000 + np.arange(n, dtype=np.int64) // 50,
                'row': np.arange(n, dtype=np.uint32)}
    settings = SimpleNamespace(spindle_dataset='a_routed_dataset', spindle_bound_m=BOUND)
    adapter._FITTED.clear()
    adapter._FITS.clear()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        blob = adapter.encode_point_cloud(xyz, features, settings, {adapter.TOP: pose})
    decoded, got = adapter.decode_point_cloud(blob)
    assert np.linalg.norm(decoded.astype(np.float64) - xyz, axis=1).max() <= BOUND
    for key in (adapter.IDS, adapter.CHANNEL, adapter.TIMESTAMPS, 'row'):
        assert np.array_equal(got[key], features[key]), key
    assert 8 * len(blob) / n < 16
    assert adapter.shipped_configs('a_routed_dataset') == {}
    assert adapter.shipped_configs('nuscenes') == {adapter.TOP: 'nuscenes_hdl32e'}
    assert adapter.shipped_configs('truckdrive') == {int(adapter.LidarID.LIDAR_FRONT): 'truckdrive_123d_lidar_front',
                                                     int(adapter.LidarID.LIDAR_SIDE_LEFT):
                                                         'truckdrive_123d_lidar_side_left',
                                                     int(adapter.LidarID.LIDAR_SIDE_RIGHT):
                                                         'truckdrive_123d_lidar_side_right'}
    # A lidar that does not spin (spindle_grid_lidars, from the lidar model of 123D) is stored on the grid without a
    # fit: no fitted configuration, the points within the bound, every feature exact.
    adapter._FITTED.clear()
    adapter._FITS.clear()
    grid = SimpleNamespace(spindle_dataset='a_routed_dataset', spindle_bound_m=BOUND, spindle_grid_lidars=[adapter.TOP])
    blob = adapter.encode_point_cloud(xyz, features, grid, {adapter.TOP: pose})
    assert not adapter._FITS and not adapter._FITTED
    decoded, got = adapter.decode_point_cloud(blob)
    assert np.linalg.norm(decoded.astype(np.float64) - xyz, axis=1).max() <= BOUND
    for key in (adapter.IDS, adapter.CHANNEL, adapter.TIMESTAMPS, 'row'):
        assert np.array_equal(got[key], features[key]), key


def test_py123d_moved_parts():
    """
    A dataset of 123D whose sweeps hold parts of two frames (CARLA in LEAD): the fit on the fly moves the parts of the
    frame before to the lidar, the blob stores the moves, and the decoder puts the parts back.
    """
    pytest.importorskip('py123d')
    import warnings
    from types import SimpleNamespace
    from spindle_lidar import py123d_codec as adapter
    xyz = carla_like_sweep(seed=4, drive=0.4)['points'][:, :3]
    features = {adapter.IDS: np.full(len(xyz), adapter.TOP, dtype=np.uint8),
                adapter.INTENSITY: np.ones(len(xyz), dtype=np.uint8)}
    settings = SimpleNamespace(spindle_dataset='a_moving_dataset', spindle_bound_m=BOUND, spindle_near='keep',
                               spindle_config='')
    adapter._FITTED.clear()
    adapter._FITS.clear()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        blob = adapter.encode_point_cloud(xyz, features, settings, {adapter.TOP: [0, 0, 0, 1, 0, 0, 0]})
    assert adapter._FITTED[('a_moving_dataset', adapter.TOP)][0]['reader'].get('run_shift')
    decoded, _ = adapter.decode_point_cloud(blob)
    assert np.linalg.norm(decoded.astype(np.float64) - xyz, axis=1).max() <= BOUND


def test_lossless_time():
    """ A configuration fitted on the sweeps of 123D codes the time exactly (123D gives integers, e.g. nanoseconds). """
    pytest.importorskip('py123d')
    from spindle_lidar import py123d_codec as adapter
    config = codec.LidarConfig({'reader': {'time_ticks': 1.0}, 'extra': {'time': {'coder': 'time', 'unit': 1e-9,
                                                                                    'bound': 1e-6}}})
    assert adapter.lossless_time(config)['extra']['time']['bound'] == 0.0


def test_range_within_bound():
    """ A range of 123D (Waymo) is coded within the bound, predicted from the decoded point, not exactly. """
    pytest.importorskip('py123d')
    from spindle_lidar import py123d_codec as adapter
    field = adapter.FEATURE_PREFIX + adapter.RANGE
    config = codec.LidarConfig({'reader': {'extra_fields': [field]},
                                'extra': {field: {'coder': 'float', 'step': 2.0 ** -20}}})
    spec = adapter.range_within_bound(config, BOUND)['extra'][field]
    assert spec['predict'] == 'range' and spec['bound'] == BOUND and spec['step'] < 2 * BOUND


def test_nan_fields():
    """ A float field that is NaN at every point of a lidar (nuReasoning's range) is a channel with NaN flags. """
    pytest.importorskip('py123d')
    from spindle_lidar import py123d_codec as adapter
    field = adapter.FEATURE_PREFIX + adapter.RANGE
    assert adapter.nan_fields({field: np.full(3, np.nan, np.float32), 'x': np.zeros(3, np.float32)}) == [field]
    config = codec.LidarConfig({'reader': {}, 'channels': ['x']})
    data = adapter.add_nan_fields(config, {field: np.float32}).data
    assert data['reader']['extra_fields'] == [field] and data['reader']['nan_fields'] == [field]
    assert data['extra'][field]['nan'] and data['channels'] == ['x', field]


def test_column_as_firing():
    """ The column of 123D (Waymo, NCore) is the firing of every point, and its channel is 'column'. """
    pytest.importorskip('py123d')
    from spindle_lidar import py123d_codec as adapter
    field = adapter.FEATURE_PREFIX + adapter.COLUMN
    config = codec.LidarConfig({'reader': {'extra_fields': [field], 'firing_split': 'laser_up'},
                                'grid': {'source': 'azimuth', 'divisor': 1}, 'channels': ['x', field],
                                'extra': {field: {'coder': 'int', 'bound': 0}}})
    data = adapter.column_as_firing(config).data
    assert data['reader']['column_field'] == field and field not in data['reader']['extra_fields']
    assert data['grid']['source'] == 'column' and 'firing_split' not in data['reader']
    assert data['channels'] == ['x', 'column'] and data['extra'] == {'column': {'coder': 'int', 'bound': 0}}


def test_value_grid():
    """ A float feature on a uniform grid (Waymo's elongation, 256 levels of 1.49 / 255) is coded on that grid. """
    pytest.importorskip('py123d')
    from spindle_lidar import py123d_codec as adapter
    values = (np.arange(256) * np.float32(1.4931640625 / 255)).astype(np.float32)
    step = adapter.value_grid(values[[0, 3, 1, 255, 7]], 1e-6)
    assert step is not None and abs(step - 1.4931640625 / 255) < 1e-7
    # A few of the levels, more than one step apart (Waymo's short-range lidars).
    step = adapter.value_grid(values[[0, 9, 20, 47, 255]], 1e-6)
    assert step is not None and abs(step - 1.4931640625 / 255) < 1e-7
    assert adapter.value_grid(np.float32([0.1, 0.25, 0.3001]), 1e-6) is None


def test_fitted_pose():
    """ The rotation of a lidar fitted to the elevations of its lasers (nuPlan in 123D gives no lidar poses). """
    pytest.importorskip('py123d')
    from scipy.spatial.transform import Rotation
    from spindle_lidar import py123d_codec as adapter
    rng = np.random.default_rng(3)
    elevations = np.linspace(-15.0, 10.0, 20)
    ring = rng.integers(0, 20, 4000)
    azimuth = rng.uniform(-np.pi, np.pi, 4000)
    distance = rng.uniform(3.0, 60.0, 4000)
    el = np.radians(elevations[ring])
    local = distance[:, None] * np.c_[np.cos(el) * np.cos(azimuth), np.cos(el) * np.sin(azimuth), np.sin(el)]
    rotation = Rotation.from_rotvec([0.01, -0.02, 0.4]).as_matrix()
    translation = np.array([3.6, -0.06, 0.03])
    xyz = local @ rotation.T + translation                  # The points in the frame of 123D.
    spec = {'fit': 'rotation', 'rotvec': [0.0, 0.0, 0.4], 'translation': translation.tolist(),
            'elevations_deg': elevations.tolist() + [None]}
    pose = adapter.fitted_pose(spec, xyz, ring)
    # The yaw is not seen by the elevations: compare the elevations of the points in the fitted frame.
    back = (xyz - pose[:3, 3]) @ pose[:3, :3]
    got = np.degrees(np.arctan2(back[:, 2], np.hypot(back[:, 0], back[:, 1])))
    assert np.abs(got - elevations[ring]).max() < 1e-4


def test_py123d_order_free():
    """ The sweeps of PhysicalAI-AV and NCore are coded sorted by lidar, time and laser (the order of 123D on ties). """
    pytest.importorskip('py123d')
    from spindle_lidar import py123d_codec as adapter
    assert {'physical-ai-av', 'ncore'} <= adapter.ORDER_FREE
    features = {adapter.TIMESTAMPS: np.array([5, 3, 3, 9, 1], dtype=np.int64)}
    assert adapter.order_free_rows(features, 5).tolist() == [4, 1, 2, 0, 3]


# The hashes of the shipped configurations that blobs of 123D name (py123d_codec.config_hash()). A blob stores the hash
# of its configuration and the decoder refuses another version: a refitted configuration must get a new name.
CONFIG_HASHES = {
    'carla_123d_lidar_top': 'af0586de9a6cded2',
    'griffin_123d_lidar_top': '8ee12ef1d334da53',
    'ncore_123d_lidar_top': '0b96fd526670040c',
    'nuplan_123d_lidar_back': '02ed8f76e8e8d733',
    'nuplan_123d_lidar_front': '3ae97e95a363e47d',
    'nuplan_123d_lidar_side_left': '853480595864e984',
    'nuplan_123d_lidar_side_right': '55c20e2835ea5755',
    'nuplan_123d_lidar_top': '6b4835868b058a0e',
    'nureasoning_123d_lidar_back': 'c736de629c66406d',
    'nureasoning_123d_lidar_front': 'be0da92860dd8e03',
    'nureasoning_123d_lidar_side_left': '389e3f7e19832056',
    'nureasoning_123d_lidar_side_right': '848a106e8fe859d3',
    'nureasoning_123d_lidar_top': '328fe449e357436b',
    'truckdrive_123d_lidar_front': '2fc100ed4be8b643',
    'truckdrive_123d_lidar_side_left': '85200401c73bc2aa',
    'truckdrive_123d_lidar_side_right': 'e5e825b05154af4c',
    'wod_perception_123d_lidar_back': '28faad02b3a85a8f',
    'wod_perception_123d_lidar_front': '6348a7383a1facfb',
    'wod_perception_123d_lidar_side_left': '8a326c53ca16f994',
    'wod_perception_123d_lidar_side_right': '03126bbf3818d953',
    'wod_perception_123d_lidar_top': '6c67320265e929d0',
    'zod_123d_lidar_side': '292ffec070283d71',
    'nuscenes_hdl32e': '1ced1a97e7ff7e42',
    'kitti360_hdl64e': '4773ad04d7fe0dae',
    'av2_vlp32c': '3cc23633a9173227',
    'waymo_top': '5c96f11108634b47',
    'kitscenes_ot128': 'bbf51808e92a5f98',
    'kitscenes_vls128': '9fae1cbb6c263c7b',
}


def _kitti360_123d_sweep(intensity=None):
    """ A synthetic KITTI-360 sweep in the frame of the car, as 123D hands it over: points, features, poses. """
    from spindle_lidar import py123d_codec as adapter
    sweep = kitti_like_sweep(api.load_config('kitti360_hdl64e')['intensity']['histogram'])
    pose = np.eye(4)
    pose[:3, 3] = [0.8, 0.3, 1.7]
    xyz = sweep['points'][:, :3] + pose[:3, 3].astype(np.float32)
    features = {adapter.INTENSITY: sweep['points'][:, 3].astype(np.uint8) if intensity is None else intensity,
                adapter.IDS: np.full(len(xyz), adapter.TOP, dtype=np.uint8)}
    return xyz, features, {adapter.TOP: pose}


def _small_123d_sweep(n=500, seed=0):
    """ A few points of one lidar (too few for Spindle: stored on the grid of the bound), with every kind of feature. """
    from spindle_lidar import py123d_codec as adapter
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(-30, 30, (n, 3)).astype(np.float32)
    features = {adapter.IDS: np.full(n, adapter.TOP, dtype=np.uint8),
                adapter.INTENSITY: rng.integers(0, 256, n).astype(np.uint8),
                adapter.CHANNEL: rng.integers(0, 32, n).astype(np.uint8),
                adapter.TIMESTAMPS: 1_700_000_000_000_000 + np.arange(n, dtype=np.int64)}
    return xyz, features


def test_py123d_config_hash(tmp_path, monkeypatch):
    """
    The shipped configurations that blobs of 123D name are frozen. Every blob that names one stores its hash, and the
    decoder refuses another version of it (a blob without a hash, written before 1.1.1, decodes as before). Only the
    shipped file counts, not a file of that name in the current folder or SPINDLE_CONFIG_<NAME>.
    """
    pytest.importorskip('py123d')
    import glob
    import json
    from types import SimpleNamespace
    from spindle_lidar import py123d_codec as adapter
    shipped = {os.path.basename(p)[:-len('.json')] for p in glob.glob(os.path.join(codec.CONFIG_DIR, '*_123d_*.json'))}
    assert shipped <= set(CONFIG_HASHES), 'a new configuration of 123D: add its hash'
    for name, value in CONFIG_HASHES.items():
        assert adapter.config_hash(name) == value, '{} changed: give a refitted configuration a new name'.format(name)

    # A blob of version 2 (KITTI-360).
    xyz, features, poses = _kitti360_123d_sweep()
    blob = adapter.encode_sweep(xyz, features, poses, 'kitti360', adapter.SpindleCodecConfig())
    meta_blob, payload, side = adapter.unpack_sections(blob[5:], 3)
    meta = json.loads(meta_blob.decode())
    assert meta['config_hash'] == CONFIG_HASHES['kitti360_hdl64e']

    def with_meta(new: dict) -> bytes:
        return blob[:5] + adapter.pack_sections([json.dumps(new).encode(), payload, side])
    with pytest.raises(ValueError, match='another version'):
        adapter.load_sweep(with_meta(dict(meta, config_hash='0' * 16)))
    old = {k: v for k, v in meta.items() if k != 'config_hash'}
    decoded, _ = adapter.load_sweep(with_meta(old))
    assert np.linalg.norm(decoded.astype(np.float64) - xyz, axis=1).max() <= BOUND

    # A blob of version 3: a lidar that names a configuration is checked before it is decoded.
    small, small_features = _small_123d_sweep()
    settings = SimpleNamespace(spindle_dataset='a_hash_dataset', spindle_bound_m=BOUND)
    blob = adapter.encode_point_cloud(small, small_features, settings, {adapter.TOP: [0, 0, 0, 1, 0, 0, 0]})
    meta_blob, side = adapter.unpack_sections(blob[5:], 2)
    meta = json.loads(meta_blob.decode())
    meta['lidars'] = [{'id': adapter.TOP, 'pose': adapter._values(np.eye(4)), 'start_us': 0, 'payload': 0,
                       'config': 'kitti360_hdl64e', 'config_hash': '0' * 16}]
    with pytest.raises(ValueError, match='another version'):
        adapter.load_lidars(blob[:5] + adapter.pack_sections([json.dumps(meta).encode(), side]))

    # The adapter reads the shipped file, never one in the current folder or one that SPINDLE_CONFIG_<NAME> names.
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'kitti360_hdl64e').write_text('{}')
    monkeypatch.setenv('SPINDLE_CONFIG_KITTI360_HDL64E', str(tmp_path / 'kitti360_hdl64e'))
    assert adapter._config_file('kitti360_hdl64e') == os.path.join(codec.CONFIG_DIR, 'kitti360_hdl64e.json')


def test_py123d_far_points():
    """
    Rows farther than MAX_RANGE from the car are stored next to the payload, like rows that are not finite, and the
    coder refuses an integer of more than MAX_EXP bits instead of writing past its probabilities (a point thousands of
    kilometers away crashed the process).
    """
    pytest.importorskip('py123d')
    import warnings
    from types import SimpleNamespace
    from spindle_lidar import encode_streams
    from spindle_lidar import py123d_codec as adapter
    with pytest.raises(ValueError, match='MAX_EXP'):
        encode_streams.ints_stream(np.array([1 << 30]), np.zeros(1, dtype=np.int64), 1)
    assert len(encode_streams.ints_stream(np.array([(1 << 24) - 1, -5, 0]), np.zeros(3, dtype=np.int64), 1)) > 0
    xyz, features, poses = _kitti360_123d_sweep()
    xyz = xyz.copy()
    xyz[10], xyz[20], xyz[30] = [3e7, 0.0, 0.0], [2e4, 5.0, 1.0], [np.nan, 0.0, 0.0]
    finite = np.isfinite(xyz).all(axis=1)
    assert not adapter._codable(xyz)[[10, 20, 30]].any() and adapter._codable(xyz)[0]
    blob = adapter.encode_sweep(xyz, features, poses, 'kitti360', adapter.SpindleCodecConfig())
    decoded, _ = adapter.load_sweep(blob)
    assert np.linalg.norm(decoded[finite].astype(np.float64) - xyz[finite], axis=1).max() <= BOUND
    assert np.isnan(decoded[30, 0])
    # The general path (a configuration fitted on the sweep).
    settings = SimpleNamespace(spindle_dataset='a_far_dataset', spindle_bound_m=BOUND)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        blob = adapter.encode_point_cloud(xyz, features, settings, {adapter.TOP: [0.8, 0.3, 1.7, 1, 0, 0, 0]})
    assert blob[4] == adapter.VERSION_LIDARS
    decoded, _ = adapter.decode_point_cloud(blob)
    assert np.linalg.norm(decoded[finite].astype(np.float64) - xyz[finite], axis=1).max() <= BOUND
    assert np.isnan(decoded[30, 0])


def test_py123d_intensity_ranks(monkeypatch):
    """
    The decoded intensity keeps a rank correlation of at least MIN_RANK. An intensity on another scale than the
    configuration (here floats from 0 to 1 instead of 0 to 255) is stored exactly; one on its scale is not. On the
    general path, a lidar whose decoded intensity loses its ranks gets it stored exactly.
    """
    pytest.importorskip('py123d')
    import json
    import warnings
    from types import SimpleNamespace
    from spindle_lidar import py123d_codec as adapter
    sweep = kitti_like_sweep(api.load_config('kitti360_hdl64e')['intensity']['histogram'], firings=500)
    n = len(sweep['points'])
    features = {adapter.IDS: np.full(n, adapter.TOP, dtype=np.uint8),
                adapter.INTENSITY: sweep['points'][:, 3].astype(np.uint8),
                adapter.CHANNEL: sweep['points'][:, 4].astype(np.uint8)}
    real = adapter.general_features

    def reversed_intensity(*args, **kwargs):
        out = real(*args, **kwargs)
        if adapter.INTENSITY in out:
            out[adapter.INTENSITY] = out[adapter.INTENSITY][::-1].copy()
        return out
    monkeypatch.setattr(adapter, 'general_features', reversed_intensity)
    settings = SimpleNamespace(spindle_dataset='a_rank_dataset', spindle_bound_m=BOUND)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        blob = adapter.encode_point_cloud(sweep['points'][:, :3], features, settings, {adapter.TOP: [0, 0, 0, 1, 0, 0, 0]})
    meta = json.loads(adapter.unpack_sections(blob[5:], 1)[0].decode())
    assert meta['lidars'], 'the lidar is coded by Spindle'
    side = adapter.unpack_features(adapter.unpack_sections(blob[5:], 2)[1])
    assert len(side['fix_rows:' + adapter.INTENSITY])
    _, got = adapter.decode_point_cloud(blob)
    assert adapter._ranks_kept(features[adapter.INTENSITY], got[adapter.INTENSITY])
    monkeypatch.undo()
    assert adapter._ranks_kept(np.arange(5), np.arange(5)) and not adapter._ranks_kept(np.ones(5), np.zeros(5))
    assert not adapter._ranks_kept(np.arange(100.0), np.arange(100.0)[::-1])

    # Only the rows that need it are fixed: here the 40 rows whose intensity was swapped, out of 10,000.
    original = np.arange(10000.0)
    decoded = original.copy()
    decoded[:20], decoded[-20:] = original[-20:], original[:20]
    fixed = adapter._intensity_fixes(original, decoded, np.ones(len(original), dtype=bool))
    assert 0 < len(fixed) <= 40 and set(fixed.tolist()) <= set(range(20)) | set(range(9980, 10000))
    decoded[fixed] = original[fixed]
    assert adapter._ranks_kept(original, decoded)
    assert len(adapter._intensity_fixes(original, original + 0.4, np.ones(len(original), dtype=bool))) == 0

    # The path of KITTI-360: an intensity on the scale of the configuration is not fixed, one on another scale keeps
    # its ranks. The rank correlation is checked per lidar, not for the sweep as a whole.
    xyz, features, poses = _kitti360_123d_sweep()
    blob = adapter.encode_sweep(xyz, features, poses, 'kitti360', adapter.SpindleCodecConfig())
    side = adapter.unpack_features(adapter.unpack_sections(blob[5:], 3)[2])
    assert 'fix:' + adapter.INTENSITY not in side
    rng = np.random.default_rng(5)
    scaled = rng.random(len(xyz)).astype(np.float32)
    xyz, features, poses = _kitti360_123d_sweep(intensity=scaled)
    blob = adapter.encode_sweep(xyz, features, poses, 'kitti360', adapter.SpindleCodecConfig())
    _, got = adapter.load_sweep(blob)
    assert got[adapter.INTENSITY].dtype == np.float32 and adapter._ranks_kept(scaled, got[adapter.INTENSITY])


def test_py123d_paths_that_fall_back():
    """
    Sweeps that the path of their dataset cannot take go the general path instead of failing: an Argoverse 2 sweep with
    one of its two lidars or without points, and a nuScenes sweep that is not whole firings of 32 points, has rows that
    Spindle may not code, or comes with two poses.
    """
    pytest.importorskip('py123d')
    from types import SimpleNamespace
    from spindle_lidar import py123d_codec as adapter
    pose = [0.8, 0.3, 1.7, 1.0, 0.0, 0.0, 0.0]
    matrix = adapter.pose_matrix(pose)
    xyz, features = _small_123d_sweep()
    for dataset, poses, n in [('av2-sensor', {adapter.TOP: pose}, 500),
                              ('av2-sensor', {adapter.TOP: pose, adapter.DOWN: pose}, 0),
                              ('nuscenes', {adapter.TOP: pose}, 33),
                              ('nuscenes', {adapter.TOP: pose, adapter.DOWN: pose}, 64)]:
        part, part_features = xyz[:n], {k: v[:n] for k, v in features.items()}
        assert adapter._sweep_path(part, part_features, poses, dataset) == 'general', (dataset, n)
        settings = SimpleNamespace(spindle_dataset=dataset, spindle_bound_m=BOUND)
        blob = adapter.encode_point_cloud(part, part_features, settings, poses)
        assert blob[4] == adapter.VERSION_LIDARS
        decoded, got = adapter.decode_point_cloud(blob)
        assert len(decoded) == n
        if n:
            assert np.linalg.norm(decoded.astype(np.float64) - part, axis=1).max() <= BOUND
        for key, value in part_features.items():
            assert np.array_equal(got[key], value), key
        assert np.array_equal(adapter.spindle_order(part, part_features, {k: matrix for k in poses}, dataset),
                              np.arange(n))
    nan = xyz[:64].copy()
    nan[3] = np.nan
    one = {adapter.TOP: pose}
    assert adapter._sweep_path(nan, {k: v[:64] for k, v in features.items()}, one, 'nuscenes') == 'general'
    assert adapter._sweep_path(xyz[:64], {k: v[:64] for k, v in features.items()}, one, 'nuscenes') == 'nuscenes'
    both = {adapter.TOP: pose, adapter.DOWN: pose}
    assert adapter._sweep_path(xyz, features, both, 'av2-sensor') == 'dataset'


def test_py123d_feature_shapes():
    """ A feature of more than one dimension keeps its shape; a one-dimensional one is stored as before. """
    pytest.importorskip('py123d')
    import lzma
    import struct
    from types import SimpleNamespace
    from spindle_lidar import py123d_codec as adapter
    flat = np.arange(5, dtype=np.uint8)
    before = lzma.compress(adapter.pack_sections([struct.pack('<I', 1), b'b', flat.dtype.str.encode(), flat.tobytes()]),
                           preset=9)
    assert adapter.pack_features({'b': flat}) == before
    values = {'a': np.arange(10, dtype=np.int16).reshape(5, 2), 'b': flat,
              'c': np.arange(24, dtype=np.float32).reshape(2, 3, 4)}
    got = adapter.unpack_features(adapter.pack_features(values))
    for key, value in values.items():
        assert got[key].shape == value.shape and got[key].dtype == value.dtype and np.array_equal(got[key], value)
    xyz, features = _small_123d_sweep()
    features['pair'] = np.arange(2 * len(xyz), dtype=np.int16).reshape(-1, 2)
    settings = SimpleNamespace(spindle_dataset='a_shape_dataset', spindle_bound_m=BOUND)
    _, decoded = adapter.decode_point_cloud(adapter.encode_point_cloud(xyz, features, settings,
                                                                        {adapter.TOP: [0, 0, 0, 1, 0, 0, 0]}))
    assert decoded['pair'].shape == (len(xyz), 2) and np.array_equal(decoded['pair'], features['pair'])


def test_py123d_extra_allows_py123d_0_9():
    """ The extra py123d allows the version of 123D that has Spindle in its codec registry (0.9). """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pyproject.toml')
    if not os.path.exists(path):
        pytest.skip('no pyproject.toml next to the tests')
    with open(path) as f:
        line = next(line for line in f if line.startswith('py123d = '))
    assert '>=0.7.0,<0.10' in line


def test_py123d_shipped_configs():
    """ shipped_configs() gives the configuration that the codec registry of 123D uses for every lidar. """
    pytest.importorskip('py123d')
    from spindle_lidar import py123d_codec as adapter
    assert adapter.shipped_configs('wod-perception')[adapter.TOP] == 'wod_perception_123d_lidar_top'
    assert adapter.shipped_configs('nuscenes') == {adapter.TOP: 'nuscenes_hdl32e'}
    assert adapter.shipped_configs('av2-sensor') == {adapter.TOP: 'av2_vlp32c'}


def test_py123d_fit_once_in_threads(monkeypatch):
    """ Threads that encode sweeps of a lidar at the same time (encode_threads of 123D) fit it once and share the fit. """
    pytest.importorskip('py123d')
    import threading
    import warnings
    from spindle_lidar import py123d_codec as adapter
    sweep = kitti_like_sweep(api.load_config('kitti360_hdl64e')['intensity']['histogram'], firings=1000)
    n = len(sweep['points'])
    features = {adapter.INTENSITY: sweep['points'][:, 3].astype(np.uint8),
                adapter.CHANNEL: sweep['points'][:, 4].astype(np.uint8),
                adapter.TIMESTAMPS: 1_700_000_000_000_000 + np.arange(n, dtype=np.int64) // 50}
    fields = adapter.general_fields(sweep['points'][:, :3], features, np.arange(n), 1_700_000_000_000_000)
    calls = []
    real = adapter.fit_lidar

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(adapter, 'fit_lidar', counting)
    adapter._FITTED.clear()
    adapter._FITS.clear()
    results = [None] * 4

    def run(k):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            results[k] = adapter._encode_lidar('a_threaded_dataset', adapter.TOP, fields, BOUND)
    threads = [threading.Thread(target=run, args=(k,)) for k in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1
    assert all(r is not None for r in results) and len({r[2] for r in results}) == 1


def test_quaternion_matrix():
    """ A unit quaternion gives its matrix as it is, a quaternion whose norm is off is normalized first. """
    from spindle_lidar.sweeps import quaternion_matrix
    q = np.array([0.9, 0.1, -0.3, 0.2])
    q /= np.linalg.norm(q)
    w, x, y, z = q
    expected = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    assert np.array_equal(quaternion_matrix(*q), expected)
    off = quaternion_matrix(*(1.002 * q))
    assert np.allclose(off @ off.T, np.eye(3), atol=1e-12)
    assert np.allclose(off, expected, atol=1e-12)


def test_fill_missing_lasers():
    """ Lasers that the sweeps of the tables do not show get a row, if the elevation follows the laser index. """
    seen = [r for r in range(128) if r not in (3, 50, 126, 127)]
    fitted = {r: (-0.4 + 0.005 * r, 0.0, 0.01) for r in seen}
    assert fit.fill_missing_lasers(fitted) == [3, 50, 126, 127]
    assert sorted(fitted) == list(range(128))
    assert abs(fitted[50][0] - (-0.4 + 0.005 * 50)) < 1e-12
    assert abs(fitted[127][0] - (-0.4 + 0.005 * 127)) < 1e-12
    # Noisy elevations that still follow the laser index (a pose fitted to the points): filled.
    rng = np.random.RandomState(0)
    noisy = {r: (-0.4 + 0.005 * r + rng.normal(0, 0.004), 0.0, 0.01) for r in range(120) if r != 60}
    assert fit.fill_missing_lasers(noisy) == [60, 120, 121, 122, 123, 124, 125, 126, 127]
    # Elevations that do not follow the laser index (an interleaved layout): nothing is added.
    assert fit.fill_missing_lasers({r: (((r * 37) % 64) * 0.01, 0.0, 0.01) for r in range(60)}) == []


def test_laser_groups_sparse_lasers():
    """ One lidar whose lowest lasers see almost nothing beyond 3 m (a lidar on a truck) is one lidar, not two. """
    from spindle_lidar import describe
    rng = np.random.RandomState(0)
    xyz, laser = [], []
    for k, elevation in enumerate(np.radians(np.linspace(-25, 15, 64))):
        n = 5 if k < 12 else 400
        azimuth, rho = rng.uniform(-np.pi, np.pi, n), rng.uniform(5, 40, n)
        xyz.append(np.c_[rho * np.cos(azimuth), rho * np.sin(azimuth), rho * np.tan(elevation)])
        laser.append(np.full(n, k))
    groups = describe.laser_groups(np.concatenate(xyz), np.concatenate(laser).astype(np.int64))
    assert len(groups) == 1 and groups[0]['in_frame']


def test_lasers_of_runs():
    """
    A lidar stored laser after laser in parts of half a turn (CARLA's ray-cast lidar in LEAD): the reader 'runs' finds
    the laser of every point from the order of the points and the elevations of the lasers, also where lasers of a part
    are missing (the top lasers see only the sky), and the fit finds the lidar stored that way.
    """
    from spindle_lidar import describe, readers
    full = carla_like_sweep()
    elevations = np.linspace(10.0, -30.0, 32)
    reader = {'laser_index': 'runs', 'run_elevations_deg': elevations.tolist()}
    got = readers.laser_of_runs(reader, full['points'][:, :3])
    assert np.array_equal(got, full['points'][:, 4])
    sky = carla_like_sweep(seed=1, sky=(0, 1, 2, 7))
    assert np.array_equal(readers.laser_of_runs(reader, sky['points'][:, :3]), sky['points'][:, 4])
    # The same lidar 1.5 m ahead of the origin of the points: the elevations are taken in its frame.
    moved = dict(reader, run_frame={'rotvec': [0.0, 0.0, 0.0], 'translation': [1.5, 0.0, 0.0]})
    shifted = full['points'][:, :3] + np.array([1.5, 0.0, 0.0], dtype=np.float32)
    assert np.array_equal(readers.laser_of_runs(moved, shifted), full['points'][:, 4])
    # The fit: the lidar 0.5 m ahead of and 0.3 m above the origin of the points.
    offset = np.float32([0.5, 0.0, 0.3])
    values, options, _ = describe.laser_runs([np.c_[full['points'][:, :3] + offset, full['points'][:, 3:]],
                                              np.c_[sky['points'][:, :3] + offset, sky['points'][:, 3:]]])
    assert values['laser_index'] == 'runs' and options['laser_count'] == 4 * 32
    assert np.allclose(values['run_elevations_deg'], elevations, atol=0.01)
    assert np.allclose(values['run_frame']['translation'], offset, atol=0.01)
    assert 'run_shift' not in values
    # A car that drives 0.4 m between the two frames of a sweep: the reader moves the parts of the frame before.
    drives = [carla_like_sweep(seed=2, drive=0.4)['points'], carla_like_sweep(seed=3, drive=0.3)['points']]
    values, _, _ = describe.laser_runs(drives)
    assert values.get('run_shift') and 'run_frame' not in values
    sweep = readers.read_generic(dict(values, fields={'x': 'x', 'y': 'y', 'z': 'z', 'intensity': 'i'}),
                                 {'x': drives[0][:, 0], 'y': drives[0][:, 1], 'z': drives[0][:, 2], 'i': drives[0][:, 3]})
    assert np.array_equal(sweep['points'][:, 4], drives[0][:, 4])
    assert np.allclose(sweep['part_shifts'], [[0, 0, 0], [0, 0, 0], [-0.4, 0, 0], [-0.4, 0, 0]], atol=0.01)
    # A lidar stored as full turns is not taken for one stored in parts of a turn.
    assert describe.laser_runs([kitti_like_sweep(np.ones(256))['points']]) is None


@pytest.mark.parametrize('name', api.lidars())
def test_dataset(name):
    """ Real sweeps of a dataset, if its folder is given in SPINDLE_DATA_<NAME>. """
    root = os.environ.get('SPINDLE_DATA_' + name.upper())
    if not root:
        pytest.skip('Set SPINDLE_DATA_{} to the folder of the dataset'.format(name.upper()))
    config = api.load_config(name)
    sweeps = api.list_sweeps(config, root)
    assert sweeps, 'no sweep found in ' + root
    # Three sweeps spread over the dataset, then the others in order, until three are coded. A folder of KITScenes
    # holds sweeps of two lidars, so some sweeps may belong to the other configuration.
    first = sweeps[::max(1, len(sweeps) // 3)][:3]
    taken = set(first)
    coded = 0
    for path in (first + [p for p in sweeps if p not in taken])[:30]:
        sweep = api.read_sweep(config, path, root)
        assert sweep is not None, 'cannot read ' + path
        if sweep.get('config', name) != name:
            continue
        original = sweep.get('original', sweep['points'])
        if 'frame_pose' in sweep:
            # Read in the frame of the lidar, decoded in the frame of the file (PandaSet: the world).
            rot, trans = sweep['frame_pose']
            original = original.astype(np.float64)
            original[:, :3] = original[:, :3] @ rot.T + trans
        for with_fast in [False, True] if FAST else [False]:
            out = api.decode(api.encode(config, sweep, BOUND, fast=with_fast))
            check_rules(original, out['points'], BOUND)
        coded += 1
        if coded == 3:
            break
    if coded == 0:
        pytest.skip('Only sweeps of other lidars in ' + root)
