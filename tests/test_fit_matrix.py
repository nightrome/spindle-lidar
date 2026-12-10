# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Tests of `spindle fit` on lidars stored in many ways (tests/lidar_files.py): fit makes a configuration from the files,
and Spindle must then code every sweep within the rules (every point, in the order of the file, with its laser, within
the bound) and give back the time and the extra fields. A few cases always run. The full matrix (one factor at a time
around a base case, and some combinations) takes about 2 minutes and runs with SPINDLE_FIT_MATRIX=1:
    SPINDLE_FIT_MATRIX=1 python -m pytest tests/test_fit_matrix.py
"""

import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spindle_lidar import api, describe, fit, readers  # noqa: E402
from lidar_files import BASE, TIME_FIELD, write_case  # noqa: E402

BOUND = 0.02
HISTOGRAM = api.load_config('kitti_hdl64e')['intensity']['histogram']


def variants() -> dict:
    """ The cases of the full matrix: one factor at a time around BASE, and some combinations. """
    factors = {'fmt': ['pcd_ascii', 'ply_bin', 'ply_ascii', 'npy', 'npz', 'parquet', 'feather', 'bin', 'las'],
               'order': ['laser', 'reversed', 'shuffled'],
               'time': ['none', 'f64_s_rel', 'f64_ms_rel', 'f64_s_abs', 'i64_ns_abs', 'u32_us_rel', 'i64_ns_rel',
                        'f64_noisy', 'const_s'],
               'ring': [False], 'intensity': ['f01', 'u16'], 'extra': ['flag', 'float32', 'float64', 'both'],
               'lasers': [16, 64, 128], 'nan': [True], 'sweeps': [1]}
    out = {'base': dict(BASE)}
    for key, values in factors.items():
        for value in values:
            case = dict(BASE, **{key: value})
            if case['fmt'] == 'bin':
                case['time'] = 'none'                          # A bin file has no field names, so no time.
            out['{}={}'.format(key, value)] = case
    out.update({
        'npy laser f64_s_abs no ring': dict(BASE, fmt='npy', order='laser', time='f64_s_abs', ring=False),
        'parquet ns both': dict(BASE, fmt='parquet', time='i64_ns_rel', extra='both'),
        'ply ms f01 no ring': dict(BASE, fmt='ply_bin', time='f64_ms_rel', intensity='f01', ring=False),
        'npz shuffled ns': dict(BASE, fmt='npz', order='shuffled', time='i64_ns_abs'),
        'npy nan no ring': dict(BASE, fmt='npy', nan=True, ring=False),
        'bin laser no ring': dict(BASE, fmt='bin', order='laser', time='none', ring=False),
    })
    return out


# The cases that always run: the most common ways of storing the time, and the extra fields.
QUICK = ['base', 'time=i64_ns_abs', 'time=f64_s_rel', 'extra=both', 'time=const_s']
FULL = os.environ.get('SPINDLE_FIT_MATRIX', '') == '1'
CASES = variants()


def check_case(case: dict, folder: str) -> None:
    """
    Fit a configuration on the files of a case and check every sweep (see the module docstring).
    :param case: The case.
    :param folder: An empty folder.
    """
    if case['fmt'] in ('parquet', 'feather'):
        pytest.importorskip('pyarrow')
    if case['fmt'] == 'las':
        pytest.importorskip('laspy')
    files = write_case(case, os.path.join(folder, 'my_lidar'), HISTOGRAM)
    written = fit.setup([os.path.join(folder, 'my_lidar')], 'my_lidar', folder)
    config = api.load_config(written[-1])
    for path, fields in files:
        valid = np.isfinite(fields['x'])
        fields = {k: v[valid] for k, v in fields.items()}
        sweep = api.read_sweep(config, path)
        points = sweep['points']
        assert len(points) == len(fields['x']), 'every point with a return is read'
        if 'order' not in sweep:                               # The order of the file.
            tol = 1e-3 if case['fmt'] == 'las' else 1e-6       # LAS stores millimeters.
            assert np.abs(points[:, 0] - fields['x']).max() <= tol
        if 'ring' in fields and case['fmt'] != 'las':          # The LAS files of the test store no ring.
            assert np.array_equal(points[:, 4], fields['ring'][sweep.get('order', slice(None))])
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='.*stored as it is')
            data = api.encode(config, sweep, BOUND)
        decoded = api.decode(data, config)
        out = decoded['points']
        assert len(out) == len(points)
        assert np.array_equal(out[:, 4], points[:, 4])
        error = np.linalg.norm(out[:, :3].astype(np.float64) - points[:, :3].astype(np.float64), axis=1)
        assert error.max() <= BOUND
        if case['order'] not in ('shuffled',) and case['extra'] in ('none', 'flag'):
            assert 8 * len(data) / len(points) < 8, 'far below the 128 bits of five float32'
        for name, values in sweep['extra'].items():
            back = decoded['extra'][name]
            if name == 'time':
                spec = config['extra']['time']
                ticks = np.abs(np.asarray(back, np.int64) - np.asarray(values, np.int64))
                assert ticks.max() * spec['unit'] <= spec['bound'] * (1 + 1e-9)
            else:
                assert np.asarray(back).dtype == np.asarray(values).dtype
                bound = config['extra'][name].get('bound', 0)
                assert np.abs(np.asarray(back, np.float64) - np.asarray(values, np.float64)).max() <= bound, \
                    'extra field {} is within its bound (0: lossless)'.format(name)
        time_name = TIME_FIELD.get(case['time'], (None,))[0]
        if time_name and case['fmt'] != 'las':
            assert 'time' in sweep['extra'], 'the time is read'
            spec = config['extra']['time']
            stored, unit = fields[time_name], TIME_FIELD[case['time']][1]
            back = np.asarray(decoded['extra']['time'], np.int64)
            if 'order' in sweep:
                stored = stored[sweep['order']]
            ratio = spec['unit'] / unit
            if stored.dtype.kind in 'iu' and abs(ratio - round(ratio)) < 1e-9:
                err = np.abs(back * int(round(ratio)) - stored.astype(np.int64)).max() * unit
            else:
                err = np.abs(back * spec['unit'] - stored.astype(np.float64) * unit).max()
            # Within the bound, up to the rounding of the stored floats (float64 seconds since 1970: 0.24 us).
            assert err <= spec['bound'] + 3e-7


@pytest.mark.parametrize('name', QUICK)
def test_fit_quick(name, tmp_path):
    """ fit on a few common ways of storing a lidar. """
    check_case(CASES[name], str(tmp_path))


@pytest.mark.skipif(not FULL, reason='the full matrix runs with SPINDLE_FIT_MATRIX=1')
@pytest.mark.parametrize('name', [n for n in CASES if n not in QUICK])
def test_fit_matrix(name, tmp_path):
    """ fit on every way of storing a lidar of the matrix. """
    check_case(CASES[name], str(tmp_path))


def test_time_ticks():
    """ The integer ticks of stored times: exact for integers and binary ticks, up to the float rounding otherwise. """
    ns = np.array([1_700_000_000_123_456_789, 1_700_000_000_123_457_789], dtype=np.int64)
    assert np.array_equal(readers.time_ticks(ns, 1.0), ns)                         # Beyond the 53 bits of float64.
    us = np.arange(0, 100_000, 7)
    assert np.array_equal(readers.time_ticks((us * 1e-6).astype(np.float32), 1e6), us)
    assert np.array_equal(readers.time_ticks(us * 1e-6, 1e6), us)
    assert readers.time_ticks(np.array([0.5e-6, 3e-6]), 1e6) is None                # Half a tick off.
    assert readers.time_ticks(np.array([0.1]), 2.0 ** 10) is None                   # Not on a binary tick.


def test_time_rule():
    """ fit picks the tick that gives the stored times back, and keeps the file order unless times tell it apart. """
    us = np.arange(0, 100_000, 7)
    rule, spec, _ = describe.time_rule([(us * 1e-6).astype(np.float32)])           # float32 seconds: 1 us, exact.
    assert spec['unit'] == pytest.approx(1e-6) and spec['bound'] == 0 and 'time_round' not in rule
    rule, spec, _ = describe.time_rule([1.7e9 + us * 1e-6])                          # Seconds since 1970: 1 us.
    assert spec['unit'] == pytest.approx(1e-6) and spec['bound'] == 0
    rule, spec, _ = describe.time_rule([us * 1e-6 + np.linspace(0, 1e-10, len(us))])  # On no tick: rounded.
    assert rule['time_round'] and spec['bound'] == 1e-6
    rule, _, _ = describe.time_rule([np.full(1000, 1.7e9)])                           # One time per sweep.
    assert rule['order_rule'] == 'file'


def test_float_spec():
    """ A float extra field is coded losslessly in its type. """
    v32 = np.random.default_rng(0).uniform(0, 1, 1000).astype(np.float32)
    spec = describe.float_spec(v32)
    assert 'dtype' not in spec and 'bound' not in spec
    assert np.all(v32 / spec['step'] == np.round(v32 / spec['step']))
    v64 = np.round(np.random.default_rng(1).normal(0, 3, 1000), 3)
    spec = describe.float_spec(v64)
    assert spec['dtype'] == 'float64'
    assert np.abs(v64 / spec['step'] - np.round(v64 / spec['step'])).max() * spec['step'] <= spec.get('bound', 0)
