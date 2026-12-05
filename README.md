<p align="center">
  <img src="https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/logos/spindle.svg" alt="Spindle" width="340">
</p>

<p align="center">
  <a href="https://github.com/nightrome/spindle-lidar/actions/workflows/tests.yml"><img src="https://github.com/nightrome/spindle-lidar/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://arxiv.org/abs/2611.37689"><img src="https://img.shields.io/badge/arXiv-2611.37689-b31b1b.svg" alt="arXiv"></a>
  <a href="https://github.com/nightrome/spindle-lidar/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
  <a href="#123d"><img src="https://img.shields.io/badge/123D-supported-2a78d6.svg" alt="123D"></a>
</p>

<p align="center">
  <b>The Spindle Lidar Codec: Point Cloud Compression for Spinning Lidars</b><br>
  Holger Caesar<br>
  Intelligent Vehicles group, Delft University of Technology<br>
  <a href="https://arxiv.org/abs/2611.37689">Paper</a> | <a href="#citation">BibTeX</a>
</p>

<p align="center">
  <a href="https://www.tudelft.nl">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/logos/tudelft_dark.png">
      <img src="https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/logos/tudelft.png" alt="TU Delft" width="160">
    </picture>
  </a>
</p>

Spindle compresses the point clouds of spinning lidars. Every point stays within an error bound that you choose (2 cm
by default), with its laser index and all other channels, in the order of the original data.
A decoded sweep can therefore replace the original data, and labels that refer to points by their index stay valid.

Why use Spindle (numbers at 2 cm on nuScenes):
- **About 30 times smaller than raw points.** The nuScenes lidar data takes 6.3 GB instead of 199 GB, with 33% fewer
  bits than G-PCC.
- **About 5 times faster training from remote storage.** Over a 100 Mbit/s connection, raw points limit the training
  of CenterPoint to 1.8 samples per second. With Spindle the GPU runs at its full speed of 9.2 samples per second.
- **Fast decoding on the CPU.** A sweep decodes in 2 ms on one core, more than ten times faster than G-PCC. No GPU and
  no trained network.
- **Negligible loss in accuracy.** Segmentation and detection networks keep 99% of their accuracy on decoded data,
  without retraining.
- **Works on 10 datasets.** nuScenes, KITTI, KITTI-360, Waymo, Argoverse 2, ONCE, View-of-Delft, Zenseact, MAN
  TruckScenes and KITScenes, with 13 lidars in total. Spindle reads the original data of each dataset as downloaded.
  It can also be used within 123D, but does not need it.

![Decoded sweeps of six lidars](https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/figures/gallery.png)

## News
- **Dec 2026:** Code released.
- **Nov 2026:** Paper on [arXiv](https://arxiv.org/abs/2611.37689).

## Installation
```
git clone https://github.com/nightrome/spindle-lidar.git
cd spindle-lidar
pip install -e ".[datasets,plot,test]"
```
The first call compiles the codec with numba, which takes about a minute.

## Getting started
From the command line:
```
spindle lidars                                                   # The lidars with a tested configuration
spindle encode kitti_hdl64e /data/kitti/dataset/sequences/00/velodyne/000000.bin -o 000000.spdl
spindle decode 000000.spdl -o 000000.npy                         # x, y, z, intensity, laser as float32
spindle plot kitti_hdl64e /data/kitti/dataset/sequences/00/velodyne/000000.bin -o sweep.png
```
`--bound` sets the error bound in meters, e.g. `--bound 0.04` for 4 cm.

From Python:
```python
from spindle_lidar import api

config = api.load_config('kitti_hdl64e')
sweep = api.read_sweep(config, '/data/kitti/dataset/sequences/00/velodyne/000000.bin')
data = api.encode(config, sweep, bound=0.02)     # bytes
decoded = api.decode(data)                       # {'points': <N, 5>, 'extra': {...}, 'lidar': ..., 'bound': ...}
```
The [tutorial notebook](https://github.com/nightrome/spindle-lidar/blob/main/notebooks/tutorial.ipynb) goes through these steps on a KITTI sweep and checks what was kept.

## How it works
A spinning lidar fires its lasers in a fixed pattern, so most of a sweep follows from a short description of the
sensor. Spindle codes this description once per lidar and, per point, only what the description does not predict.

![How Spindle codes a sweep](https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/figures/pipeline.png)

The [paper](https://arxiv.org/abs/2611.37689) explains each step. The byte layout of a Spindle file is described in
[docs/FORMAT.md](https://github.com/nightrome/spindle-lidar/blob/main/docs/FORMAT.md).

## Supported lidars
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
| `kitscenes_vls128` | Velodyne VLS-128 | KITScenes | the dataset folder, with `data/<split>/<log>.tar` |
| `kitscenes_ot128` | Hesai OT128, two returns | KITScenes | the dataset folder, with `data/<split>/<log>.tar` |

Waymo is read without TensorFlow. For nuScenes, Spindle codes the points that the nuScenes devkit keeps. Argoverse 2
and Zenseact store points of the same time in no fixed order, so Spindle sorts these points by lidar and laser.

To list the sweeps of a dataset, give its folder: `api.list_sweeps(config, '/data/kitti/dataset/sequences')`.

For another spinning lidar, `spindle fit /data/my_lidar/sweeps --name my_lidar` writes `my_lidar.json` to the current
folder from a few sweeps. Use it with `spindle encode my_lidar.json <sweep>` and
`spindle decode <file.spdl> --config my_lidar.json`, or in Python with `api.load_config('my_lidar.json')`.
We have not tested such configurations, so please check the results on your own data.

**Limitations.** Spindle is made for single sweeps of spinning lidars. It does not code solid-state lidars or point
clouds merged from several sweeps. A payload made with a configuration of `spindle fit` can only be decoded with that
configuration file. There is no decoder outside this package yet.

## Results
Bits per point at 2 cm, made with `python -m spindle_lidar.figures` from sweeps spread over each dataset (5 per lidar,
KITScenes VLS-128: one sweep from each of 64 logs):

![Bits per point per lidar](https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/figures/bits_per_point.png)

<p>
  <img src="https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/figures/bits_vs_bound.png" alt="Bits per point against the bound" width="49%">
  <img src="https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/figures/errors.png" alt="The error of every point" width="49%">
</p>

**Why these numbers differ from the paper.** The size of a sweep depends on the scene: open roads, dense traffic and
vegetation give different sizes. With 5 sweeps per lidar the figures therefore differ from the paper by up to 13%
(ONCE 6.74 instead of 5.98, nuScenes 5.59 instead of 5.04), and 8 of the 13 lidars are within 5%. The paper measures
1,000 sweeps per lidar, drawn at random over all sequences (for nuScenes all 6,008 keyframes of the test split), and
counts the payload without the header of a file. The code is the same: it gives byte-identical output to the code of
the paper. To reproduce the numbers of the paper, code the same sweeps with
```
python tools/reproduce_paper.py --lidar kitti_hdl64e --root /data/kitti/dataset/sequences
```
It compares every sweep with the size that the paper measured. For ZOD the script may code another sweep of the same
frame than the paper (see the script). On our copy of ZOD it gives 7.48 and 6.33 bits per point, the paper 7.48 and
6.32.

## 123D
[123D](https://github.com/kesai-labs/py123d) stores many driving datasets in one format. Spindle adds itself as a lidar
codec of py123d 0.7.0 (`pip install -e ".[py123d]"`):
```python
from spindle_lidar import py123d_codec

py123d_codec.install()                                    # Once, before 123D writes or reads a log
writer_config = py123d_codec.log_writer_config(bound=0.02)
```
Pass `writer_config` where 123D takes its `LogWriterConfig`. The reader of 123D then decodes Spindle sweeps by itself.
This works for nuScenes, KITTI-360, Argoverse 2 and Waymo, and every row and feature of 123D comes back.

### Why the sizes in 123D differ
Through 123D some sweeps are larger than in the paper, because 123D changes the data and the adapter must give back
everything that 123D stores. Bits per point at 2 cm on 6 sweeps of each dataset (nuScenes: 294 sweeps of 3 scenes):

| Dataset | Original data | Through 123D | Why |
|---|---|---|---|
| KITTI-360 | 6.79 | 6.79 | |
| Argoverse 2 | 9.70 | 9.82 | 123D rounds the timestamps to microseconds, which code less well than the original nanoseconds. |
| Waymo | 10.58 | 12.28 | 123D includes four short-range lidars (10% of the points) without a tested configuration, stored at about 26 bits per point. The top lidar alone takes 10.71: 123D moves every point with the pose of the car, so Spindle codes it with a slightly tighter bound. |
| nuScenes | 4.97 | 4.97 (`near='drop'`), 7.28 (`near='keep'`) | 123D keeps the points within 1 m of the sensor, which the nuScenes devkit removes. `near='keep'` (the default) stores them as well. |

The sizes leave out a fixed header of 140 to 700 bytes per sweep (the configuration, the bound, the pose of the lidar
and the list of features), which the reader of 123D needs because it gets only the stored bytes of a sweep.

For Waymo, 123D stores the intensity as 8 bits, which wraps around for the brightest returns. Against this intensity
the rank correlation of Spindle can be slightly below 0.98 (0.9797 at worst on our test frames).

## Tests
```
python -m pytest tests
```
The tests use synthetic sweeps and need no data. They run on Linux, Windows and macOS for every push. To test on a
dataset, set `SPINDLE_DATA_<CONFIGURATION>` to its folder, e.g. `SPINDLE_DATA_KITTI_HDL64E=/data/kitti/dataset/sequences`.

## Citation
```bibtex
@article{caesar2026spindle,
  title   = {The Spindle Lidar Codec: Point Cloud Compression for Spinning Lidars},
  author  = {Caesar, Holger},
  journal = {arXiv preprint arXiv:2611.37689},
  year    = {2026}
}
```

## License
Apache License 2.0, see [LICENSE](https://github.com/nightrome/spindle-lidar/blob/main/LICENSE). The datasets keep their own licenses.
