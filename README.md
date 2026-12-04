<p align="center">
  <img src="docs/logos/spindle.svg" alt="Spindle" width="340">
</p>

<p align="center">
  <a href="https://github.com/nightrome/spindle-lidar/actions/workflows/tests.yml"><img src="https://github.com/nightrome/spindle-lidar/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://arxiv.org/abs/2611.37689"><img src="https://img.shields.io/badge/arXiv-2611.37689-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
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
      <source media="(prefers-color-scheme: dark)" srcset="docs/logos/tudelft_dark.png">
      <img src="docs/logos/tudelft.png" alt="TU Delft" width="160">
    </picture>
  </a>
</p>

Spindle compresses the sweeps of spinning lidars. You choose the largest error of a point (2 cm by default), and
Spindle keeps every point in its original order, with its laser index and all other channels (intensity, timestamps,
second returns, ...). The decoded sweep can replace the original sweep in any tool that reads the dataset.

The trick is that Spindle models the sensor, not the point cloud. A spinning lidar fires its lasers in a fixed pattern
while the head turns, so the direction of most points can be predicted and mostly the range needs to be coded. At 2 cm
a sweep takes 3 to 11 bits per point, instead of 128 bits for five float32 values. Spindle runs on the CPU and needs
no training.

![Decoded sweeps of six lidars](docs/figures/gallery.png)

## News
- **Dec 2026:** Code released, with tested configurations for 13 lidars of 10 datasets and an adapter for 123D.
- **Nov 2026:** The paper is on [arXiv](https://arxiv.org/abs/2611.37689).

## Installation
```
git clone https://github.com/nightrome/spindle-lidar.git
cd spindle-lidar
pip install -e ".[datasets,plot,test]"
```
Spindle needs Python 3.10 or newer, numpy, numba, scipy and zstandard. The zstandard version is pinned, because its
output is part of the payload. The extras add the readers of Argoverse 2, KITScenes and LAS data (`datasets`),
matplotlib (`plot`) and pytest (`test`). The first call in a session compiles the codec with numba, which takes about a
minute. After that the compiled code is cached.

## Getting started
From the command line:
```
spindle lidars                                                   # The lidars with a tested configuration
spindle encode kitti_hdl64e /data/kitti/dataset/sequences/00/velodyne/000000.bin -o 000000.spdl
spindle decode 000000.spdl -o 000000.npy                         # x, y, z, intensity, laser as float32
spindle plot kitti_hdl64e /data/kitti/dataset/sequences/00/velodyne/000000.bin -o sweep.png
```
`--bound` sets the largest error in meters, e.g. `--bound 0.04` for 4 cm. The bound is stored in the file, so
`decode` does not need it.

From Python:
```python
from spindle_lidar import api

config = api.load_config('kitti_hdl64e')
sweep = api.read_sweep(config, '/data/kitti/dataset/sequences/00/velodyne/000000.bin')
data = api.encode(config, sweep, bound=0.02)     # bytes
decoded = api.decode(data)                       # {'points': <N, 5>, 'extra': {...}, 'lidar': ..., 'bound': ...}
```
`api.list_sweeps(config, root)` lists the sweeps of a dataset folder. Before it returns, the encoder decodes its own
output and checks it: every point within the bound, order and laser index unchanged, a rank correlation of the
intensity of at least 0.98 and every other channel as in the original. If a check fails, the sweep is stored without
loss instead.

## Supported lidars
Each reader takes the dataset as it is downloaded:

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

Waymo is read without TensorFlow, by a small parser of TFRecord and protobuf that comes with Spindle. For nuScenes,
Spindle codes the points that the nuScenes devkit keeps: the devkit removes the points with |x| < 1 m and |y| < 1 m
(the car itself and missing returns, which nuScenes stores at the sensor).

**A new lidar.** `spindle fit /data/my_lidar/sweeps --name my_lidar` reads a few sweeps, finds out how the data is
stored, fits the tables of the lidar and writes a configuration. Every choice is made by a fixed rule, without hand
tuning. We have not tested such configurations, so please check the results on your own sweeps.

## Results
Bits per point at a bound of 2 cm, measured with `python -m spindle_lidar.figures` on 5 sweeps spread over each
dataset:

![Bits per point per lidar](docs/figures/bits_per_point.png)

A larger bound gives smaller files, and the error of every point stays within the bound:

<p>
  <img src="docs/figures/bits_vs_bound.png" alt="Bits per point against the bound" width="49%">
  <img src="docs/figures/errors.png" alt="The error of every point" width="49%">
</p>

**Why do these numbers differ from the paper?** The figures above are a quick sample of 5 sweeps per lidar, so that
anyone can make them again. The paper measures many more sweeps on fixed test splits. The size of a sweep depends on
the scene (open roads, dense cities, vegetation), so the numbers differ a little. Spindle is the same: this code gives
byte-identical output to the code of the paper. Through 123D the numbers differ for other reasons, see
[below](#why-the-sizes-in-123d-differ).

## 123D
[123D](https://github.com/kesai-labs/py123d) stores many driving datasets in one format. `spindle_lidar/py123d_codec.py`
adds Spindle as a lidar codec of py123d 0.7.0, without changing 123D:
```python
from spindle_lidar import py123d_codec

py123d_codec.install()                                    # Once, before 123D writes or reads a log
writer_config = py123d_codec.log_writer_config(bound=0.02)
```
Pass `writer_config` where 123D takes its `LogWriterConfig`. The reader of 123D then decodes Spindle sweeps by itself.
Install it with `pip install -e ".[py123d]"`. The adapter covers the four datasets of 123D with a tested lidar:
nuScenes, KITTI-360, Argoverse 2 and Waymo. It gives back every row of 123D with all its features. Whatever Spindle does
not code itself, such as the four short-range lidars of Waymo, is stored next to the payload within the same bound.

- nuScenes: with `near='keep'` (the default) the points within 1 m of the sensor are stored as well.
- Argoverse 2: points with the same timestamp come back sorted by lidar and laser. Timestamps are kept within 1
  microsecond.
- Waymo: Spindle codes the top lidar from the original TFRecord file, and the decoder computes the points of 123D from
  it, as the Waymo devkit does. Reading Waymo in 123D needs TensorFlow, but the Spindle decoder does not.

The other datasets in the table above have no loader in 123D. Use the Spindle readers for them.

### Why the sizes in 123D differ
The paper measures Spindle on the original data of each dataset. Through 123D a sweep is a little larger. The codec is
the same, but 123D changes the data a bit, and the adapter stores what 123D needs to get every row and feature back.
Bits per point at 2 cm, on 6 sweeps spread over each dataset (nuScenes: 294 sweeps of 3 scenes):

| Dataset | Original data | Through 123D | Why |
|---|---|---|---|
| KITTI-360 | 6.78 | 6.81 | A header of about 0.5 KB per sweep (configuration, bound, lidar pose, list of features). |
| Argoverse 2 | 9.69 | 9.87 | The header, and 123D rounds the timestamps to microseconds, which code less well than the original nanoseconds. |
| Waymo | 10.60 | 12.32 | Counted over all five lidars. The four short-range lidars (10% of the points) have no tested configuration and are stored on a grid within the bound (about 26 bits per point). The top lidar alone takes 10.71, because it is coded with a bound of 1.815 cm: 123D moves every point with the pose of the car at its firing time, and the points must still be within 2 cm after that. |
| nuScenes | 4.93 | 4.97 (`near='drop'`), 7.29 (`near='keep'`) | Counted over the points the nuScenes devkit keeps. 123D also keeps the points within 1 m of the sensor. `near='keep'` stores them as well, `near='drop'` drops them like the devkit. |

The Waymo intensity also differs slightly. Spindle keeps the ranks of the intensity on its own scale,
255 tanh(intensity). 123D stores 255 times the intensity as 8 bits, which wraps around for the brightest returns.
Compared with the 123D intensity, the rank correlation can therefore drop slightly below 0.98 (0.9797 at worst on our
test frames).

## Tests
```
python -m pytest tests
```
The tests run on synthetic sweeps and need no data. They check the rules of the codec at several bounds, a pinned
hash of the output, the command line, `fit`, the plot and the 123D adapter (if py123d is installed). They run on Linux,
Windows and macOS for every push. To also test on real data, set `SPINDLE_DATA_<CONFIGURATION>` to the dataset folder,
e.g. `SPINDLE_DATA_KITTI_HDL64E=/data/kitti/dataset/sequences`.

The figures in this README are made with
```
python -m spindle_lidar.figures --out docs/figures --sweeps 5
```
using the same environment variables. Lidars without a folder are left out. `--plot-only` redraws the figures from
`docs/figures/results.json`.

## Citation
If you use Spindle, please cite:
```bibtex
@article{caesar2026spindle,
  title   = {The Spindle Lidar Codec: Point Cloud Compression for Spinning Lidars},
  author  = {Caesar, Holger},
  journal = {arXiv preprint arXiv:2611.37689},
  year    = {2026}
}
```

## License
Spindle is released under the [Apache License 2.0](LICENSE). The datasets keep their own licenses.
