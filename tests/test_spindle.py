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
from spindle_lidar import api, codec, fit  # noqa: E402
from synthetic import (kitti_like_sweep, two_lidar_sweep, write_kitti_bin, write_pcd,  # noqa: E402
                       write_pcd_with_time)

BOUND = 0.02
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
    assert len(names) == 14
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
        out = api.decode(api.encode(config, sweep, BOUND))
        original = sweep.get('original', sweep['points'])
        check_rules(original, out['points'], BOUND)
        coded += 1
        if coded == 3:
            break
    if coded == 0:
        pytest.skip('Only sweeps of other lidars in ' + root)
