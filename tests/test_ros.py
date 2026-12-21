# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Tests of the ROS support: PointCloud2 clouds (pointcloud2.py, no ROS needed) and bags (bags.py, needs the package
rosbags). The clouds are synthetic, laid out as lidar drivers publish them.
"""

import os
import sys
import tempfile
import types
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spindle_lidar import api, fast, fit, packing, pointcloud2  # noqa: E402
from synthetic import kitti_like_sweep  # noqa: E402

BOUND = 0.02
# x, y, z, intensity, ring and time with the padding of the Velodyne driver, and a field of its own.
FIELDS = [('x', 0, 7), ('y', 4, 7), ('z', 8, 7), ('intensity', 16, 7), ('ring', 20, 4), ('ambient', 22, 4),
          ('time', 24, 7)]
RECORD = np.dtype({'names': [f[0] for f in FIELDS], 'formats': ['<f4', '<f4', '<f4', '<f4', '<u2', '<u2', '<f4'],
                   'offsets': [f[1] for f in FIELDS], 'itemsize': 32})


def points(seed: int) -> np.ndarray:
    """ A sweep of a 32-laser lidar, firing by firing. """
    histogram = api.load_config('kitti_hdl64e')['intensity']['histogram']
    p = kitti_like_sweep(histogram, num_lasers=32, seed=seed)['points']
    azimuth = np.arctan2(p[:, 1], p[:, 0])
    firing = np.clip(np.floor((np.pi - azimuth) / (2 * np.pi) * 2000), 0, 1999)
    order = np.lexsort((p[:, 4], firing))
    out = np.zeros(len(p), RECORD)
    for i, name in enumerate(['x', 'y', 'z', 'intensity', 'ring']):
        out[name] = p[order, i]
    out['ambient'] = (firing[order] % 7).astype(np.uint16)
    out['time'] = (firing[order] * 50 + p[order, 4]) * 1e-6
    return out


def cloud(a: np.ndarray, height: int = 1, row_padding: int = 0, data: bytes = None) -> types.SimpleNamespace:
    """ The attributes of a PointCloud2 with the points of a. """
    width, step = len(a) // height, a.dtype.itemsize
    fields = [types.SimpleNamespace(name=n, offset=o, datatype=d, count=1) for n, o, d in FIELDS]
    if data is None:
        rows = np.frombuffer(a.tobytes(), np.uint8).reshape(height, width * step)
        data = np.pad(rows, ((0, 0), (0, row_padding))).tobytes()
    return types.SimpleNamespace(fields=fields, point_step=step, row_step=width * step + row_padding, width=width,
                                 height=height, is_bigendian=a.dtype['x'].byteorder == '>', data=data,
                                 is_dense=bool(np.isfinite(a['x']).all()))


def fit_config(folder, name: str, clouds: list):
    """ The configuration that fit makes for the lidar of some clouds. """
    sweeps = folder / name
    sweeps.mkdir()
    for i, a in enumerate(clouds):
        packed = np.zeros(len(a), dtype=[(n, a.dtype[n]) for n in a.dtype.names])
        for n in a.dtype.names:
            packed[n] = a[n]
        np.save(str(sweeps / '{:06d}.npy'.format(i)), packed)
    fit.setup([str(sweeps)], name, str(folder))
    return api.load_config(str(folder / (name + '.json')))


@pytest.fixture(scope='module')
def config(tmp_path_factory):
    return fit_config(tmp_path_factory.mktemp('fit'), 'lidar', [points(seed) for seed in range(4)])


def check(original: np.ndarray, data: bytes, bound: float = BOUND, exact=('ring', 'ambient')) -> None:
    """ The promises of pointcloud2.py: the points within the bound, the time within the rounding of its float32,
    the other fields and the dropped points exact. """
    decoded = np.frombuffer(data, original.dtype)
    assert len(decoded) == len(original)
    finite = np.isfinite(original['x']) & np.isfinite(original['y']) & np.isfinite(original['z'])
    error = np.sqrt(sum((decoded[n][finite].astype(np.float64) - original[n][finite]) ** 2 for n in 'xyz'))
    assert error.max(initial=0) <= bound
    valid = np.isfinite(original['time'])
    np.testing.assert_allclose(decoded['time'][valid], original['time'][valid], rtol=0, atol=2e-8)
    np.testing.assert_array_equal(decoded['time'][~valid], original['time'][~valid])
    for name in exact:
        np.testing.assert_array_equal(decoded[name], original[name])
    for name in original.dtype.names:
        np.testing.assert_array_equal(decoded[name][~finite], original[name][~finite])


def round_trip(message, config, bound: float = BOUND, fast: bool = False) -> tuple:
    blob = pointcloud2.encode_cloud(message, config, bound, fast)
    return blob, pointcloud2.decode_cloud(message, blob, config)


@pytest.mark.skipif(not fast.available(), reason='spindle-fast is not built (no C compiler)')
def test_cloud_fast(config):
    """ spindle-fast: the same rules, the same decoder. """
    original = points(9)
    check(original, round_trip(cloud(original), config, fast=True)[1])


def test_cloud(config):
    original = points(9)
    blob, data = round_trip(cloud(original), config)
    check(original, data)
    assert len(blob) < original.nbytes / 20
    assert sorted(pointcloud2.unpack(blob)[1]) == ['spindle']         # Nothing had to be stored beside the payload.
    ranks = [np.argsort(np.argsort(v)) for v in (original['intensity'], np.frombuffer(data, RECORD)['intensity'])]
    assert np.corrcoef(*ranks)[0, 1] > 0.97


def test_points_that_are_not_finite(config):
    """ NaN returns are kept byte for byte, at their place. """
    original = points(9)
    for name in 'xyz':
        original[name][::97] = np.nan
    check(original, round_trip(cloud(original), config)[1])


def test_values_the_configuration_did_not_see(config):
    """ An intensity out of the range of the lidar, and a NaN time: kept as they are, not clipped. """
    original = points(9)
    original['intensity'][10] = 4000.5
    original['time'][20] = np.nan
    data = round_trip(cloud(original), config)[1]
    check(original, data)
    np.testing.assert_array_equal(np.frombuffer(data, RECORD)['intensity'], original['intensity'])


def test_organized_and_big_endian(config):
    original = points(9)
    original = original[:len(original) // 32 * 32]
    message = cloud(original, height=32, row_padding=12)
    data = round_trip(message, config)[1]
    assert len(data) == len(message.data)
    check(original, b''.join(data[i * message.row_step:i * message.row_step + message.width * 32] for i in range(32)))
    big = original.astype(original.dtype.newbyteorder('>'))
    check(big, round_trip(cloud(big), config)[1])


@pytest.mark.parametrize('count', [0, 1, 5])
def test_tiny_and_empty(config, count):
    original = points(9)[:count]
    check(original, round_trip(cloud(original), config)[1])
    original['x'] = np.nan
    check(original, round_trip(cloud(original), config)[1])


def test_time_ties_keep_the_order(tmp_path):
    """ One time per firing: the codec sorts the points of a time, and the decoder puts them back. """
    def sweep(seed):
        a = points(seed)
        a['time'] = np.floor(a['time'] / 50e-6) * 50e-6
        a = a[np.lexsort((np.random.default_rng(seed).random(len(a)), a['time']))]
        return a
    tied = fit_config(tmp_path, 'tied', [sweep(seed) for seed in range(4)])
    assert tied['reader']['order_rule'] == 'file_up_to_equal_times'
    original = sweep(9)
    check(original, round_trip(cloud(original), tied)[1])


def test_errors(config, tmp_path):
    original = points(9)
    with pytest.raises(ValueError, match='fields'):
        message = cloud(original)
        message.fields = message.fields[:3]
        pointcloud2.encode_cloud(message, config)
    with pytest.raises(ValueError, match='shorter'):
        pointcloud2.encode_cloud(cloud(original, data=b'\0' * 100), config)
    with pytest.raises(ValueError, match='spindle bag fit'):
        pointcloud2.encode_cloud(cloud(original), api.load_config('kitti_hdl64e'))
    blob = pointcloud2.encode_cloud(cloud(original), config)
    with pytest.raises(ValueError, match='Not a point cloud'):
        pointcloud2.decode_cloud(cloud(original), b'nonsense', config)
    with pytest.raises(ValueError, match='cut off'):
        pointcloud2.decode_cloud(cloud(original), blob[:-10], config)
    # A damaged section is an error of the data, not a crash of the decoder.
    nan = original.copy()
    nan['x'][::50] = np.nan
    blob = pointcloud2.encode_cloud(cloud(nan), config)
    header, sections = pointcloud2.unpack(blob)
    start = len(blob) - len(sections['records'])
    damaged = blob[:start] + bytes(len(sections['records']))
    with pytest.raises(ValueError, match='damaged'):
        pointcloud2.decode_cloud(cloud(nan), damaged, config)
    # The same name with other tables: fitted again.
    other = fit_config(tmp_path, 'lidar', [points(seed) for seed in range(20, 23)])
    with pytest.raises(ValueError, match='coded with the configuration'):
        pointcloud2.decode_cloud(cloud(original), blob, other)


# ---------------------------------------------------------------------------------------------------------------------
# Bags.
# ---------------------------------------------------------------------------------------------------------------------

def write_bag(path, kind: str, clouds: list) -> None:
    """ A bag with a cloud and a string per sweep. kind: 'ros1', 'sqlite3' or 'mcap'. """
    from rosbags.typesys import Stores, get_typestore
    store = get_typestore(Stores.ROS1_NOETIC if kind == 'ros1' else Stores.ROS2_HUMBLE)
    names = ['sensor_msgs/msg/PointCloud2', 'sensor_msgs/msg/PointField', 'std_msgs/msg/Header',
             'builtin_interfaces/msg/Time', 'std_msgs/msg/String']
    cloud_type, field_type, header_type, time_type, string_type = [store.types[n] for n in names]
    if kind == 'ros1':
        from rosbags.rosbag1 import Writer
        writer, serialize = Writer(path), store.serialize_ros1
    else:
        from rosbags.rosbag2 import StoragePlugin, Writer
        writer, serialize = Writer(path, version=8, storage_plugin=StoragePlugin[kind.upper()]), store.serialize_cdr
    with writer:
        lidar = writer.add_connection('/points', cloud_type.__msgtype__, typestore=store)
        other = writer.add_connection('/chatter', string_type.__msgtype__, typestore=store)
        for i, a in enumerate(clouds):
            message = cloud(a)
            stamp = dict(stamp=time_type(sec=100 + i, nanosec=5), frame_id='lidar')
            if kind == 'ros1':
                stamp['seq'] = i
            fields = [field_type(name=n, offset=o, datatype=d, count=1) for n, o, d in FIELDS]
            if a.dtype != RECORD:               # A cloud without the field 'ambient'.
                fields = [f for f in fields if f.name in a.dtype.names]
            out = cloud_type(header=header_type(**stamp), height=1, width=len(a), fields=fields, is_bigendian=False,
                             point_step=a.dtype.itemsize, row_step=a.nbytes,
                             data=np.frombuffer(a.tobytes(), np.uint8), is_dense=message.is_dense)
            writer.write(lidar, 10 ** 9 * (100 + i), serialize(out, cloud_type.__msgtype__))
            writer.write(other, 10 ** 9 * (100 + i) + 1, serialize(string_type(data=str(i)), string_type.__msgtype__))


def read_bag(path) -> list:
    """ (topic, type, hash, time, bytes) of every message. """
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore
    with AnyReader([path], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        return [(c.topic, c.msgtype, c.digest, t, bytes(raw)) for c, t, raw in reader.messages()]


@pytest.mark.parametrize('kind', ['ros1', 'sqlite3', 'mcap'])
def test_bag(tmp_path, kind):
    """ fit, compress and decompress on the command line, with one cloud that cannot be coded. """
    pytest.importorskip('rosbags')
    from spindle_lidar import bags
    suffix = '.bag' if kind == 'ros1' else ''
    source, small, back = (tmp_path / (name + suffix) for name in ('source', 'small', 'back'))
    clouds = [points(seed) for seed in range(6)]
    for name in 'xyz':
        clouds[1][name][::50] = np.nan
    write_bag(source, kind, clouds)
    bags.main(['fit', str(source), '--topic', '/points', '--name', 'lidar', '--out', str(tmp_path), '--sweeps', '3'])
    # A cloud with other fields, in the middle of the bag: it stays as it is.
    odd = clouds[3].copy()
    odd = np.array(list(zip(*(odd[n] for n in ('x', 'y', 'z')))), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
    clouds[3] = odd
    source = tmp_path / ('mixed' + suffix)
    write_bag(source, kind, clouds)

    config = str(tmp_path / 'lidar.json')
    assert tempfile.gettempdir() not in (tmp_path / 'lidar.json').read_text().replace(str(tmp_path), '')
    stats = bags.compress(str(source), str(small), '/points', config, BOUND, workers=2)
    assert (stats['coded'], stats['raw']) == (5, 1) and 'missing' in stats['reason']
    assert stats['bytes_in'] > 20 * stats['bytes_out']
    if kind != 'ros1':                                                  # The files are named after the bag.
        assert sorted(f.name.split('.')[0] for f in small.iterdir()) == ['metadata', 'small']
    if kind == 'ros1':
        # No LZ4 chunks: those of rosbags cannot be read by ROS 1.
        assert b'compression=none' in small.read_bytes() and b'compression=lz4' not in small.read_bytes()
    topics = [m[0] for m in read_bag(small)]
    assert [topics.count(t) for t in ('/points/spindle', '/points', '/points/spindle/config')] == [5, 1, 1]
    assert bags.decompress(str(small), str(back)) == 5                 # With the configuration in the bag.

    before, after = read_bag(source), read_bag(back)
    assert [m[:4] for m in before] == [m[:4] for m in after]           # Topics, types, hashes and times.
    from rosbags.typesys import Stores, get_typestore
    store = get_typestore(Stores.ROS1_NOETIC if kind == 'ros1' else Stores.ROS2_HUMBLE)
    read = store.deserialize_ros1 if kind == 'ros1' else store.deserialize_cdr
    for (topic, msgtype, _, _, old), (_, _, _, _, new) in zip(before, after):
        if topic != '/points':
            assert old == new
            continue
        a, b = read(old, msgtype), read(new, msgtype)
        assert (a.header.stamp.sec, a.header.frame_id, a.width) == (b.header.stamp.sec, b.header.frame_id, b.width)
        original = clouds[a.header.stamp.sec - 100]
        if original is odd:
            assert old == new
        else:
            check(original, bytes(b.data))

    for arguments in (['compress', str(source), str(small), '--topic', '/points', '--config', config],     # Exists.
                      ['compress', str(small), str(tmp_path / 'x'), '--topic', '/points', '--config', config],
                      ['compress', str(source), str(tmp_path / 'y'), '--topic', '/nothing', '--config', config]):
        with pytest.raises(SystemExit, match='Error:'):
            bags.main(arguments)
    assert not list(tmp_path.glob('*.partial')) and not (tmp_path / 'x').exists()


def test_nuscenes_placeholders(tmp_path):
    """ Real nuScenes clouds, if SPINDLE_DATA_NUSCENES_HDL32E is set: a grid whose cells without a return are
    placeholders at the lidar, which the decoder leaves out. They must come back exactly. """
    root = os.environ.get('SPINDLE_DATA_NUSCENES_HDL32E')
    if not root:
        pytest.skip('Set SPINDLE_DATA_NUSCENES_HDL32E to the folder of nuScenes')
    record = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'), ('ring', '<u2')])
    fields = [('x', 0, 7), ('y', 4, 7), ('z', 8, 7), ('intensity', 12, 7), ('ring', 16, 4)]

    def load(path: str) -> np.ndarray:
        raw = np.fromfile(path, dtype=np.float32).reshape(-1, 5)
        out = np.zeros(len(raw), record)
        for i, name in enumerate(record.names):
            out[name] = raw[:, i]
        return out

    files = api.list_sweeps(api.load_config('nuscenes_hdl32e'), root)
    config = fit_config(tmp_path, 'nuscenes', [load(f) for f in files[:8]])
    assert config['grid']['source'] == 'placeholders'
    original = load(files[-1])
    message = types.SimpleNamespace(
        fields=[types.SimpleNamespace(name=n, offset=o, datatype=d, count=1) for n, o, d in fields],
        point_step=record.itemsize, row_step=original.nbytes, width=len(original), height=1, is_bigendian=False,
        data=original.tobytes(), is_dense=True)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*stored as it is')      # Not the plain fallback.
        blob, data = round_trip(message, config)
    decoded = np.frombuffer(data, record)
    error = np.sqrt(sum((decoded[n].astype(np.float64) - original[n]) ** 2 for n in 'xyz'))
    assert error.max() <= BOUND
    np.testing.assert_array_equal(decoded['ring'], original['ring'])
    dropped = np.frombuffer(packing.zstd_decompress(pointcloud2.unpack(blob)[1]['dropped']), '<u4')
    assert len(dropped) > 0
    assert decoded[dropped].tobytes() == original[dropped].tobytes()       # The placeholders, byte for byte.


def placeholder_grid(seed: int, heights: np.ndarray) -> np.ndarray:
    """ A raw nuScenes-like grid: 32 points per firing, every laser once, a missing return at the sensor position. The
    lasers have different heights, so that a fit could give every laser a vertical offset. """
    rng = np.random.default_rng(seed)
    num_firings, lasers = 1000, len(heights)
    elevation = np.radians(np.linspace(-30, 10, lasers))
    azimuth = np.linspace(np.pi, -np.pi, num_firings, endpoint=False)[:, None] + rng.normal(0, 1e-4, (1, lasers))
    rng_ = rng.uniform(3, 40, (num_firings, lasers))
    out = np.zeros(num_firings * lasers, [('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
                                          ('ring', '<u2')])
    out['x'] = (rng_ * np.cos(elevation) * np.cos(azimuth)).ravel()
    out['y'] = (rng_ * np.cos(elevation) * np.sin(azimuth)).ravel()
    out['z'] = (rng_ * np.sin(elevation) + heights).ravel()
    out['intensity'] = rng.integers(0, 100, len(out))
    out['ring'] = np.tile(np.arange(lasers), num_firings)
    missing = rng.random(len(out)) < 0.1
    for name in ['x', 'y', 'z', 'intensity']:
        out[name][missing] = 0          # nuScenes: the sensor position, which every laser of the firing shares.
    return out


def test_fit_placeholders_without_offsets(tmp_path):
    """ A grid with placeholders gets no height per laser, even if asked: the placeholders are the sensor position of
    their firing, and with a height per laser the decoded grid would lose them (every sweep stored as it is). """
    heights = np.linspace(-0.2, 0.2, 32)
    sweeps = tmp_path / 'grid'
    sweeps.mkdir()
    for seed in range(4):
        np.save(str(sweeps / '{:06d}.npy'.format(seed)), placeholder_grid(seed, heights))
    fit.setup([str(sweeps)], 'grid', str(tmp_path), options={'vertical_offset': True})
    config = api.load_config(str(tmp_path / 'grid.json'))
    assert config['grid']['source'] == 'placeholders'
    assert not any(config['lasers']['vertical_offset'])
    original = placeholder_grid(9, heights)
    raw = np.stack([original[n].astype(np.float32) for n in ['x', 'y', 'z', 'intensity', 'ring']], axis=1)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*stored as it is')
        data = api.encode(config, {'points': raw}, BOUND)
    decoded = api.decode(data, config)['points']
    kept = np.any(raw[:, :3] != 0, axis=1)
    assert len(decoded) == kept.sum()
    assert len(data) < raw.nbytes / 5
