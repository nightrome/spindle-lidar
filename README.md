# Spindle

Spindle is a lidar codec for spinning lidars. It compresses a lidar sweep with a bound on the error of every point
(2 cm by default). It keeps every point, in the order of the original data, with its laser index and every other
channel (intensity, timestamps, second returns and so on). A decoded sweep can therefore replace the original sweep in
any tool that reads the dataset.

Spindle knows how a spinning lidar scans: the lasers fire in a fixed pattern while the head turns. It predicts the
direction of every point from this pattern and codes mostly the range. At a bound of 2 cm a sweep takes 3 to 11 bits
per point, depending on the lidar and the scene, instead of the 128 bits of five float32 values.

![Decoded sweeps of six lidars](docs/figures/gallery.png)

## Results
Spindle ships tested configurations for 13 lidars of 10 datasets, plus one for the whole sweep of ZOD (three lidars
in one file). The figures below are made by
`python -m spindle_lidar.figures` from 5 sweeps spread over each dataset (see [Figures](#figures)). They are a
sample, not a full evaluation: the results we report are measured on many more sweeps of fixed test splits, so their
numbers differ a little from these. The size of a sweep depends on the scene (open roads, dense cities, vegetation).

![Bits per point per lidar](docs/figures/bits_per_point.png)

The bound sets the size: a larger bound gives smaller files. The error of every point stays within the bound.

![Bits per point against the bound](docs/figures/bits_vs_bound.png)

![The error of every point](docs/figures/errors.png)

## Installation
```
git clone https://github.com/nightrome/spindle-lidar.git
cd spindle-lidar
pip install -e ".[datasets,plot,test]"
```
Spindle needs Python 3.9 or newer, numpy, numba, scipy and zstandard. The version of zstandard is pinned, because its
output is part of the payload. `datasets` adds the readers of Argoverse 2, KITScenes and LAS data (pyarrow and laspy),
`plot` adds matplotlib and `test` adds pytest. The first encode and decode of a session compile the codec with numba,
which takes a minute. Later calls use the cache.

## Usage
From the command line (`python -m spindle_lidar` does the same as `spindle`):
```
spindle lidars                                                   # The lidars with a tested configuration.
spindle encode kitti_hdl64e /data/kitti/dataset/sequences/00/velodyne/000000.bin -o 000000.spdl
spindle decode 000000.spdl -o 000000.npy                         # x, y, z, intensity, laser as float32.
spindle plot kitti_hdl64e /data/kitti/dataset/sequences/00/velodyne/000000.bin -o sweep.png
```
`--bound` sets the largest error of every point in meters (default 0.02). The plot shows the sweep from above before
and after coding, with the error of every point.

From Python:
```python
from spindle_lidar import api

config = api.load_config('kitti_hdl64e')
sweep = api.read_sweep(config, '/data/kitti/dataset/sequences/00/velodyne/000000.bin')
data = api.encode(config, sweep, bound=0.02)     # bytes
decoded = api.decode(data)                       # {'points': <N, 5>, 'extra': {...}, 'lidar': ..., 'bound': ...}
```
`api.list_sweeps(config, root)` lists the sweeps of a dataset folder. A Spindle file is a small header (the name of
the configuration, the bound and, for Argoverse 2, the poses of the lidars) followed by the payload of
`codec.SpindleCodec`, which you can also use directly.

Before it returns, the encoder decodes its own payload and checks it: every point within the bound, the order and the
laser index unchanged, the rank correlation of the intensity at least 0.98 and every other channel as in the original.
If a check fails, the sweep is stored without loss instead.

## Lidars and datasets
Spindle ships a configuration for every lidar we tested. Each reader takes the dataset as it is downloaded:

| Configuration | Lidar | Dataset | Folder to give |
|---|---|---|---|
| `nuscenes_hdl32e` | Velodyne HDL-32E | nuScenes | the nuScenes folder, with `samples/LIDAR_TOP` and `sweeps/LIDAR_TOP` |
| `kitti_hdl64e` | Velodyne HDL-64E | KITTI odometry, SemanticKITTI | `dataset/sequences` |
| `kitti360_hdl64e` | Velodyne HDL-64E | KITTI-360 | `data_3d_raw` |
| `waymo_top` | Waymo top lidar (64 beams) | Waymo Open Dataset v1.4 | a folder with the `.tfrecord` segments |
| `av2_vlp32c` | 2 x Velodyne VLP-32C | Argoverse 2 sensor | the dataset folder, with `train/<log>/sensors/lidar` |
| `once_40beam` | 40-beam roof lidar | ONCE | `data` |
| `vod_hdl64` | Velodyne HDL-64 S3 | View-of-Delft | `lidar`, with `training/velodyne` |
| `zod_vls128` | Velodyne VLS-128 | Zenseact Open Dataset | the dataset folder, with `single_frames` |
| `zod_vlp16` | 2 x Velodyne VLP-16 | Zenseact Open Dataset | the dataset folder, with `single_frames` |
| `zod_file` | all three lidars of a ZOD sweep | Zenseact Open Dataset | the dataset folder, with `single_frames` |
| `truckscenes_pandar64` | Hesai Pandar64 | MAN TruckScenes | `samples`, with `LIDAR_LEFT` |
| `truckscenes_top_front` | 64-beam lidar | MAN TruckScenes | `samples`, with `LIDAR_TOP_FRONT` |
| `kitscenes_vls128` | Velodyne VLS-128 | KITScenes | the folder of the logs |
| `kitscenes_ot128` | Hesai OT128, two returns | KITScenes | the folder of the logs |

`spindle lidars` and the field `reader.layout` of each configuration give the same information. Waymo is read without
TensorFlow: Spindle has its own small parser of the TFRecord and protobuf data.

**nuScenes.** Spindle codes the points that the nuScenes devkit keeps. The devkit removes the points with |x| < 1 m and
|y| < 1 m (the car itself and the missing returns, which nuScenes stores at the sensor). The decoder returns the kept
points in their order, as the devkit loads them.

## A new lidar
`fit` makes a configuration for a lidar that Spindle has no configuration for. It reads a few sweeps, finds out how
the data is stored, fits the tables of the lidar and writes its configuration:
```
spindle fit /data/my_lidar/sweeps --name my_lidar
```
Every choice is made by a fixed rule, without hand tuning. We did not test such a configuration, so check the results
on your own sweeps. See `spindle_lidar/fit.py` for the options.

## 123D
[123D](https://github.com/kesai-labs/py123d) stores driving datasets in one format. `spindle_lidar/py123d_codec.py`
adds Spindle to its lidar codecs (py123d 0.7.0) without changing 123D:
```python
from spindle_lidar import py123d_codec

py123d_codec.install()                                    # Once, before 123D writes or reads a log.
writer_config = py123d_codec.log_writer_config(bound=0.02)
```
Pass `writer_config` where 123D takes its `LogWriterConfig`. The reader of 123D then decodes Spindle sweeps by itself.
The adapter codes the tested lidars of the 123D datasets nuScenes, Waymo (top lidar), Argoverse 2 and KITTI-360 with
their configuration, and gives back every row of 123D with all its features. What Spindle does not code is stored next
to the payload: the other lidars of a sweep (the four short-range lidars of Waymo) and the rare point that is outside
the bound in the frame of the car. Some details:
- The points are within the bound, and the intensity keeps its ranks, as with Spindle on the original data.
- nuScenes: with `near='keep'` (the default) the points within 1 m of the sensor are stored as well.
- Argoverse 2: points of the same time come sorted by lidar and laser, and the time is within 1 microsecond (the
  bound of the time channel of the configuration).
- Waymo: Spindle codes the top lidar from the original TFRecord file, with every field of its range images, and the
  decoder computes the points of 123D from it as the Waymo devkit does. The four short-range lidars are stored on a
  grid within the bound. 123D itself needs TensorFlow to read Waymo; the decoder of Spindle does not.

The other datasets of the table above have no loader in 123D. Use the readers of Spindle for them.

### Why the sizes in 123D differ from the reported ones
The sizes we report for Spindle are measured on the original data of each dataset, read by the readers of Spindle.
Through 123D a sweep is a little larger. Spindle itself is the same: the difference comes from what 123D changes in
the data, and from what the adapter stores so that 123D gets back every row and every feature. Measured at 2 cm on 6
sweeps spread over each dataset (nuScenes: 294 sweeps of 3 scenes), in bits per point:

| Dataset | Original data | Through the 123D adapter | Why |
|---|---|---|---|
| KITTI-360 | 6.78 | 6.81 | A header of about 0.5 KB per sweep (configuration, bound, pose of the lidar, list of features). |
| Argoverse 2 | 9.69 | 9.87 | The header, and 123D keeps the time in whole microseconds instead of the nanoseconds of the file, which Spindle codes less well (+0.11). |
| Waymo | 10.60 | 12.32 | Per point of all five lidars in 123D. The four short-range lidars (10% of the points) have no tested configuration and are stored on a grid within the bound (about 26 bits per point). The top lidar alone takes 10.71: it is coded with a bound of 1.815 cm, so that the points of 123D, which 123D moves with the pose of the car at every firing, are within 2 cm. |
| nuScenes | 4.93 | 4.97 (`near='drop'`) or 7.29 (`near='keep'`) | Per point that the nuScenes devkit keeps. 123D also keeps the points within 1 m of the sensor (the car itself and the missing returns), which the devkit removes. With `near='keep'` (the default) the adapter stores them as well; with `near='drop'` it drops them, as the devkit does. |

The intensity of Waymo differs as well. Spindle keeps the ranks of the intensity on the scale of its configuration,
255 tanh(intensity). 123D stores 255 times the intensity as 8 bits, which wraps for the brightest returns, so against
the intensity of 123D the rank correlation can be slightly below 0.98 (0.9797 at worst on our test frames).

## Tests
```
python -m pytest tests
```
The tests code a synthetic sweep and need no data. To test on a dataset, set `SPINDLE_DATA_<CONFIGURATION>` to its
folder, e.g. `SPINDLE_DATA_KITTI_HDL64E=/data/kitti/dataset/sequences`.

## Figures
The figures of this README are made from real sweeps by
```
python -m spindle_lidar.figures --out docs/figures --sweeps 5
```
with the folder of every dataset in `SPINDLE_DATA_<CONFIGURATION>`, as for the tests. Lidars without a folder are left
out. The measurements go to `docs/figures/results.json`; `--plot-only` draws the figures again from it.

## Code
| Module | What it does |
|---|---|
| `api.py` | Read, encode and decode a sweep; the Spindle file |
| `codec.py` | `SpindleCodec` and `LidarConfig` |
| `scan.py`, `direction.py` | The grid of firings and lasers, and the direction of every point |
| `coding.py`, `encode_streams.py`, `one_pass.py`, `choices.py` | The predictors and streams, the encoder, the decoder, and the choices the encoder makes per sweep |
| `entropy.py`, `mixing.py`, `packing.py` | The range coder, context mixing and the layout of the payload |
| `kernels_encode.py`, `kernels_decode.py`, `laser_blocks.py` | Compiled helpers and threads |
| `channels.py`, `bright_intensity.py`, `intensity_rdo.py` | The intensity and the other channels |
| `readers.py`, `formats.py`, `pcd.py`, `waymo.py`, `sweeps.py` | The readers of the datasets |
| `fit.py`, `describe.py` | The configuration of a new lidar |
| `plot.py`, `figures.py`, `__main__.py`, `py123d_codec.py` | The plot of a sweep, the figures of this README, the command line and the 123D adapter |

## License
Apache License 2.0, see [LICENSE](LICENSE). The datasets keep their own licenses.
