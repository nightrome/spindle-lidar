<p align="center">
  <img src="https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/logos/spindle.svg" alt="Spindle" width="340">
</p>

<p align="center">
  <a href="https://github.com/nightrome/spindle-lidar/actions/workflows/tests.yml"><img src="https://github.com/nightrome/spindle-lidar/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://pypi.org/project/spindle-lidar/"><img src="https://img.shields.io/pypi/v/spindle-lidar.svg" alt="PyPI"></a>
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

Spindle compresses the point clouds of spinning lidars, such as the lidars of nuScenes, KITTI and Waymo.
You choose an error bound, 2 cm by default, and every decoded point lies within this distance of the original point.
All points are kept in their original order, with their laser index, intensity and all other channels.
A decoded sweep can therefore replace the original data, and labels that refer to points by their index stay valid.

On nuScenes the lidar data takes 6.3 GB instead of 199 GB, and a sweep decodes in 2 ms on one CPU core.
For the geometry Spindle needs 20% fewer bits than PACE, the published codec with the fewest bits, and 33% fewer than
G-PCC, the point cloud standard of MPEG (see the [comparison](#comparison-with-other-codecs) below).
Networks for segmentation and detection keep 99% of their accuracy on the decoded data, without retraining.
When the data is read from remote storage over 100 Mbit/s, CenterPoint trains at 9.2 instead of 1.8 samples per
second, the full speed of the GPU.

![Figure 1 of the paper](https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/figures/teaser.png)

*Figure 1 of the paper.* (a) Bits per point of 13 lidars in 10 datasets at 2 cm, split into geometry, intensity and
the other channels. The number after each bar is the compression ratio over the original data.
(b) Geometry bits per point on nuScenes and the share of points that each codec returns. (c) Decoding time per sweep.

## Installation
```
pip install spindle-lidar
```
The extra `datasets` adds the readers of Argoverse 2, KITScenes and LAZ files, and `plot` the figures, e.g.
`pip install "spindle-lidar[datasets,plot]"`. To run the tests, the tutorial notebook or the scripts in `tools`, install
from source instead:
```
git clone https://github.com/nightrome/spindle-lidar.git
cd spindle-lidar
pip install -e ".[datasets,plot,test]"
```
The first call compiles the codec with numba, which takes about a minute.

## Getting started
From the command line:
```
spindle lidars                       # The lidars with a tested configuration
spindle encode kitti_hdl64e /data/kitti/dataset/sequences/00/velodyne/000000.bin -o 000000.spdl
spindle decode 000000.spdl -o 000000.npy
spindle plot kitti_hdl64e /data/kitti/dataset/sequences/00/velodyne/000000.bin -o sweep.png
```
The decoded `.npy` holds x, y, z, intensity and the laser index as float32.
`--bound` sets the error bound in meters, e.g. `--bound 0.04` for 4 cm.

From Python:
```python
from spindle_lidar import api

config = api.load_config('kitti_hdl64e')
sweep = api.read_sweep(config, '/data/kitti/dataset/sequences/00/velodyne/000000.bin')
data = api.encode(config, sweep, bound=0.02)    # bytes
decoded = api.decode(data)                      # A dict with 'points' (N x 5), 'extra', 'lidar' and 'bound'
```
The [tutorial notebook](https://github.com/nightrome/spindle-lidar/blob/main/notebooks/tutorial.ipynb) goes through
these steps on a KITTI sweep and checks what was kept.

## How it works
A spinning lidar fires its lasers in a fixed pattern, so most of a sweep follows from a short description of the
sensor. Spindle measures this description from a few sweeps, stores it once per lidar, and per point codes only what
the description does not predict.

![How Spindle codes a sweep](https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/figures/pipeline.png)

Every point is a cell in a grid of firings and lasers (1), so the order of the points and their laser index cost no
bits. The sensor model (2) gives the direction of each cell from the angles of the lasers and the rotation of the
sensor, which leaves the range and two small corrections per point. These are quantized with steps that follow from
the bound (3), predicted from earlier points of the scan (4) and written with an adaptive arithmetic coder (6).
The intensity is coded in levels that keep the ranking of the returns (5), and other channels, such as timestamps or
second returns, are coded as extra streams. Before it returns, the encoder decodes its own output and checks the bound.
The [paper](https://arxiv.org/abs/2611.37689) explains each step, and
[docs/FORMAT.md](https://github.com/nightrome/spindle-lidar/blob/main/docs/FORMAT.md) describes the byte layout of a
Spindle file.

## Supported lidars
Spindle comes with a tested configuration for 13 lidars in 10 datasets, and reads the data of each dataset as it is
downloaded.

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

To list the sweeps of a dataset, give its folder: `api.list_sweeps(config, '/data/kitti/dataset/sequences')`.
Waymo is read without TensorFlow. For nuScenes, Spindle codes the points that the nuScenes devkit keeps.
Argoverse 2 and Zenseact store points of the same time in no fixed order, so Spindle sorts these points by lidar and
laser.

![Decoded sweeps of six lidars](https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/figures/gallery.png)

### Other lidars
For another spinning lidar, `spindle fit /data/my_lidar/sweeps --name my_lidar` measures a configuration from a few
sweeps and writes it to `my_lidar.json` in the current folder. Use it with `spindle encode my_lidar.json <sweep>` and
`spindle decode <file.spdl> --config my_lidar.json`, or in Python with `api.load_config('my_lidar.json')`.
We have not tested such configurations, so please check the results on your own data.

### Limitations
Spindle is made for single sweeps of spinning lidars. It does not code solid-state lidars or point clouds merged from
several sweeps. A file made with a configuration of `spindle fit` can only be decoded with that configuration file.
There is no decoder outside this package yet.

## Comparison with other codecs
The table comes from the paper, which compares more codecs. Every codec codes the same 300 keyframes of the nuScenes
test split with its setting for a 2 cm bound. RENO, AnyPcc and PACE code only the geometry (–), while zstd, LAZ and
Cloudini code all channels together (n/a).

| Codec | Max. error (cm) | Points kept (%) | Ordered | Geometry (bits per point) | All channels (bits per point) | Decode (ms) | Device |
|---|---:|---:|:---:|---:|---:|---:|---|
| Raw points (float32) | 0.00 | 100.0 | yes | 96.00 | 160.00 | 0 | – |
| zstd | 0.00 | 100.0 | yes | n/a | 93.31 | 0.5 | CPU |
| LAZ | 1.73 | 100.0 | yes | n/a | 27.77 | 6 | CPU |
| Cloudini | 1.99 | 100.0 | yes | n/a | 22.53 | 0.9 | CPU |
| G-PCC, octree | 1.99 | 100.0 | no | 10.25 | 14.25 | 41 | CPU |
| RENO, retrained on nuScenes | 1.99 | 98.5 | no | 7.68 | – | 36 | GPU |
| AnyPcc | 1.99 | 98.5 | no | 6.95 | – | 154 | GPU |
| PACE, autoregressive | 1.94 | 99.998 | no | 4.72 | – | 23,852 | GPU |
| G-PCC, predictive | 1.74 | 100.0 | no | 5.60 | 9.68 | 29 | CPU |
| **Spindle** | 1.99 | 100.0 | yes | **3.77** | **5.03** | 2 | CPU |

The codecs that keep the order of the points, such as LAZ and Cloudini, need more than four times the bits of Spindle.
All others return the points in an order of their own, and RENO, AnyPcc and PACE also drop points and need a GPU.
Of these, PACE needs the fewest geometry bits, and Spindle needs 20% fewer. The predictive mode of G-PCC, the point
cloud standard of MPEG, is the closest fast codec. Spindle needs 33% fewer bits and decodes more than ten times faster.

## Reproducing the paper
This code gives byte-identical output to the code of the paper. To reproduce the numbers of the paper, code the same
sweeps with
```
python tools/reproduce_paper.py --lidar kitti_hdl64e --root /data/kitti/dataset/sequences
```
The script compares every sweep with the size that the paper measured. Like the paper, it counts the payload without
the header of a file. The paper uses 1,000 sweeps per lidar, drawn at random over all sequences, and for nuScenes all
6,008 keyframes of the test split. For ZOD the script may code another sweep of the same frame than the paper (see the
script). On our copy of ZOD it gives 7.48 and 6.33 bits per point, the paper 7.48 and 6.32.

The figures below are made with `python -m spindle_lidar.figures` from 5 sweeps per lidar (KITScenes VLS-128: one
sweep from each of 64 logs). The size of a sweep depends on the scene, as open roads, dense traffic and vegetation give
different sizes. With 5 sweeps the sizes therefore differ from the paper by up to 13% (ONCE 6.74 instead of 5.98 bits
per point, nuScenes 5.59 instead of 5.04), and 8 of the 13 lidars are within 5%.

<p>
  <img src="https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/figures/bits_vs_bound.png" alt="Bits per point against the bound" width="49%">
  <img src="https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/figures/errors.png" alt="The error of every point" width="49%">
</p>

## 123D
[123D](https://github.com/kesai-labs/py123d) stores many driving datasets in one format. Spindle adds itself as a lidar
codec of py123d 0.7.0 (`pip install "spindle-lidar[py123d]"`):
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
Please use the following citation when referencing Spindle:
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
