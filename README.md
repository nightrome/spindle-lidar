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
  <a href="#ros"><img src="https://img.shields.io/badge/ROS_1_%7C_ROS_2-supported-22314e.svg" alt="ROS"></a>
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

Spindle is a lossy codec for the point clouds of spinning lidars, such as those of nuScenes, KITTI and Waymo. It
bounds the error of every point: at the default bound of 2 cm, each decoded point lies within 2 cm of the original.
Spindle keeps the order of the points and all of their channels, including the laser index and the intensity, so a
decoded sweep can stand in for the original data, and labels that refer to points by their index remain valid. The
codec also compresses the lidar topics of ROS 1 and ROS 2 bags without a ROS installation, and two ROS 2 nodes
compress a live point cloud stream (see [ROS](#ros)).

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

## Contents
- [Installation](#installation)
- [Getting started](#getting-started): [spindle-fast](#spindle-fast)
- [How it works](#how-it-works)
- [Supported lidars](#supported-lidars)
- [Comparison with other codecs](#comparison-with-other-codecs)
- [Reproducing the paper](#reproducing-the-paper)
- [ROS](#ros): [bags](#bags) and [ROS 2 nodes](#ros-2-nodes)
- [123D](#123d)
- [Tests](#tests)
- [Changelog](#changelog)
- [Citation](#citation)
- [License](#license)

## Installation
```
pip install spindle-lidar
```
The extra `datasets` adds the readers of Argoverse 2, KITScenes and LAZ files, `rosbag` the commands for
[ROS](#ros) bags, and `plot` the figures, e.g.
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

### spindle-fast
spindle-fast is a second codec for where time matters more than the last bits, e.g. on a vehicle:
`spindle encode --fast`, `api.encode(config, sweep, fast=True)`, `spindle bag compress --fast`, or `-p fast:=true` for
the [ROS 2 encoder](#ros-2-nodes). `api.decode()` reads its files like any other. The rules are the same as for
Spindle: every point within the bound, in its order, with its laser index, the ranks of the intensity, and every extra
channel.

Spindle fits a model of the sensor to every sweep, puts the points on a grid and tries several ways to code each part.
spindle-fast takes the lasers from the configuration and codes the points in one pass in the order of the file, in C.
Every point gets its firing from its azimuth (or from the order of the lasers, where the file stores them firing by
firing), and its range and two small offsets along the beam of its laser are predicted from the previous point of the
same laser. The extra channels use the coders of Spindle, but pick the predictor of each from a sample instead of
trying all of them. A sweep that spindle-fast cannot code (a point beyond its bound,
which only very far points can be) gets the core of Spindle.

The table compares both on 20 sweeps of every lidar at a bound of 2 cm, on one desktop (Intel Xeon w5-2455X). Times are
in ms per sweep: Spindle on one thread (its encoder includes the check of its own output), spindle-fast on one and on
four threads. Both keep every rule on every sweep. spindle-fast needs 2% to 70% more bits and encodes 6 to 40 times
faster on one thread. Where a lidar has many extra channels (Waymo, KITScenes), they take most of its time.
These 20 sweeps are not the sweeps of the paper, so the numbers of Spindle here differ a little from those in
[Supported lidars](#supported-lidars) and in the paper (nuScenes: 4.92 instead of 5.04 bits per point, and 2.5 instead
of 2 ms to decode on the 300 keyframes of the paper).

| Lidar | Spindle bits/point | Spindle encode / decode | Spindle-fast bits/point | Spindle-fast 1 thread: encode / decode | Spindle-fast 4 threads: encode / decode |
|---|---|---|---|---|---|
| nuScenes (HDL-32E) | 4.92 | 41 / 2.5 | 8.37 | 4.6 / 2.6 | 4.6 / 2.7 |
| KITTI (HDL-64E) | 7.35 | 308 / 15.8 | 7.51 | 7.4 / 4.9 | 3.8 / 2.5 |
| KITTI-360 (HDL-64E) | 6.67 | 278 / 13.7 | 7.31 | 7.1 / 4.4 | 2.5 / 1.7 |
| Argoverse 2 (2x VLP-32C) | 9.75 | 400 / 18.5 | 11.87 | 20.9 / 11.6 | 21.3 / 10.8 |
| ONCE (40 beams) | 6.48 | 128 / 7.2 | 7.73 | 4.0 / 2.9 | 2.4 / 2.0 |
| View-of-Delft (HDL-64) | 3.13 | 184 / 11.7 | 3.82 | 9.5 / 5.7 | 6.4 / 3.8 |
| Waymo (top lidar) | 10.84 | 614 / 23.7 | 13.09 | 101 / 16.6 | 62 / 7.2 |
| ZOD (2x VLP-16) | 6.02 | 250 / 5.8 | 9.12 | 8.7 / 4.3 | 8.5 / 4.2 |
| ZOD (VLS-128) | 7.06 | 820 / 26.5 | 8.26 | 32.6 / 14.2 | 24.4 / 6.3 |
| TruckScenes (Pandar64) | 9.21 | 532 / 15.6 | 9.42 | 12.5 / 5.4 | 11.9 / 3.4 |
| TruckScenes (top front) | 6.19 | 176 / 5.0 | 6.82 | 4.6 / 1.1 | 4.5 / 1.1 |
| KITScenes (VLS-128) | 9.90 | 692 / 29.5 | 11.63 | 50.6 / 18.4 | 28.4 / 7.4 |
| KITScenes (OT128) | 5.04 | 2519 / 75.7 | 7.16 | 192 / 43.5 | 126 / 19.0 |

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
second returns, are coded as extra streams. Before it returns, the encoder decodes its own output and checks the bound
(not with [spindle-fast](#spindle-fast), which keeps the bound without this check).
The [paper](https://arxiv.org/abs/2611.37689) explains each step, and
[docs/FORMAT.md](https://github.com/nightrome/spindle-lidar/blob/main/docs/FORMAT.md) describes the byte layout of a
Spindle file.

## Supported lidars
Spindle comes with tested configurations for the spinning lidars of 17 datasets, and reads the data of each dataset as
it is downloaded. The table gives the bits per point at 2 cm. The rows above the line are the lidars of the paper,
measured on 1,000 sweeps drawn at random over all sequences (nuScenes: the 6,008 keyframes of the test split,
KITScenes VLS-128: 702 sweeps). The rows below the line are not in the paper, and all but `zod_file` are new in
1.1.1: they were fitted on some sweeps of each dataset and measured on 10 other sweeps (3 per log for KITScenes), where
every point was within 2 cm and no sweep had to be stored as it is. Such small samples are less precise: with 5 sweeps,
the lidars of the paper differ from the paper by up to 13% (see below). Rows with several configurations list them in
order. `zod_file` was not measured on its own.

| Configuration | Lidar | Dataset | Folder to give | Bits per point |
|---|---|---|---|---|
| `nuscenes_hdl32e` | Velodyne HDL-32E | nuScenes | the nuScenes folder, with `samples/LIDAR_TOP` and `sweeps/LIDAR_TOP` | 5.04 |
| `kitti_hdl64e` | Velodyne HDL-64E | KITTI odometry, SemanticKITTI | `dataset/sequences` | 7.65 |
| `kitti360_hdl64e` | Velodyne HDL-64E | KITTI-360 | `data_3d_raw` | 6.58 |
| `waymo_top` | Waymo top lidar (64 beams) | Waymo Open Dataset v1.4 | a folder with the `.tfrecord` segments | 10.99 |
| `av2_vlp32c` | 2 x Velodyne VLP-32C | Argoverse 2 sensor | the dataset folder, with `train/<log>/sensors/lidar` | 9.65 |
| `once_40beam` | 40-beam roof lidar | ONCE | `data` | 5.98 |
| `vod_hdl64` | Velodyne HDL-64 S3 | View-of-Delft | `lidar`, with `training/velodyne` | 3.11 |
| `zod_vls128` | Velodyne VLS-128 | Zenseact Open Dataset | the dataset folder, with `single_frames` | 7.48 |
| `zod_vlp16` | 2 x Velodyne VLP-16 | Zenseact Open Dataset | the dataset folder, with `single_frames` | 6.32 |
| `truckscenes_pandar64` | Hesai Pandar64 | MAN TruckScenes | `samples`, with `LIDAR_LEFT` | 9.57 |
| `truckscenes_top_front` | 64-beam lidar | MAN TruckScenes | `samples`, with `LIDAR_TOP_FRONT` | 6.13 |
| `kitscenes_vls128` | Velodyne VLS-128 | KITScenes | the dataset folder, with `data/<split>/<log>.tar` | 9.62 |
| `kitscenes_ot128` | Hesai OT128, two returns | KITScenes | the dataset folder, with `data/<split>/<log>.tar` | 5.37 |
| **Not in the paper** | | | | |
| `zod_file` | all three lidars of a ZOD sweep | Zenseact Open Dataset | the dataset folder, with `single_frames` | - |
| `kitscenes_corner` | 2 corner lidars (32 lasers) | KITScenes | the folder with the logs, `<log>/lidar_corner_left` | 4.03 to 4.20 |
| `waymo_front`, `waymo_rear`, `waymo_side_left`, `waymo_side_right` | Waymo short-range lidars (200 beams) | Waymo Open Dataset v1.4 | a folder with the `.tfrecord` segments | 9.57 / 9.84 / 9.72 / 9.26 |
| `nuplan_merged` | 3 x Hesai Pandar40P, 2 x Hesai Pandar20P | nuPlan | `sensor_blobs/<split>`, with `<log>/MergedPointCloud` | 8.95 |
| `nureasoning_merged` | five 128-laser lidars | nuReasoning | the folder with the clips, `<clip>/lidar` | 25.21 |
| `pandaset_pandar64` | Hesai Pandar64 | PandaSet | the dataset folder, with `<sequence>/lidar` | 8.12 |
| `physical_ai_av_top` | 128-beam top lidar | NVIDIA PhysicalAI-AV | the dataset folder, with `lidar/lidar_top_360fov` | 4.71 |
| `ncore_top` | 128-beam top lidar | NVIDIA NCore | the folder with the clips | 6.28 |
| `griffin_top` | 128-laser lidar | Griffin | `vehicle-side/lidar/lidar_top` | 10.76 |
| `truckdrive_ouster_forward_center`, `truckdrive_ouster_sideward_left`, `truckdrive_ouster_sideward_right` | Ouster OS2-128 | TruckDrive | `lidar/ouster/<lidar>/points` of a scene | 10.12 / 10.33 / 10.44 |

To list the sweeps of a dataset, give its folder: `api.list_sweeps(config, '/data/kitti/dataset/sequences')`.
Waymo is read without TensorFlow. For nuScenes, Spindle codes the points that the nuScenes devkit keeps.
Argoverse 2 and Zenseact store points of the same time in no fixed order, so Spindle sorts these points by lidar and
laser. PhysicalAI-AV and NCore store their points in an order that carries no information, so Spindle sorts them by
time and laser. nuPlan and nuReasoning merge their five lidars into one file without the poses of the lidars: Spindle
codes each lidar in its own frame, with a pose that it fits to the points and stores.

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
The table comes from the paper. Every codec codes the same 300 keyframes of the nuScenes test split with its setting
for a 2 cm bound. Green marks a met requirement and red a violated one. A dash means that the codec codes only the
geometry, and n/a that it codes all channels together.

![Comparison with other codecs on nuScenes at 2 cm](https://raw.githubusercontent.com/nightrome/spindle-lidar/main/docs/figures/comparison.png)

The codecs that keep the order of the points, such as LAZ and Cloudini, need more than four times the bits of Spindle.
All others return the points in an order of their own, and the learned voxel codecs also drop points and need a GPU.
These use the weights released by their authors, which are trained on KITTI or Ford and not on nuScenes, except PACE.
RENO is also retrained on nuScenes. Of the other codecs, PACE needs the fewest geometry bits, and Spindle needs 20%
fewer. The predictive mode of G-PCC, the point cloud standard of MPEG, is the closest fast codec. Spindle needs 33%
fewer bits and decodes more than ten times faster.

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

## ROS
Spindle codes `sensor_msgs/PointCloud2` as `point_cloud_interfaces/CompressedPointCloud2` with the format `spindle`,
on `<topic>/spindle`. The decoded cloud has the layout of the original one: x, y and z are within the bound, the
intensity keeps the ranking of the returns, the time is within the bound of its channel (or the rounding of its stored
float) and every other field is exactly as it was. Points with NaN are kept as they were. The padding between the
fields becomes zero.

First make the configuration of your lidar from a bag with its raw clouds, as `spindle fit` does from files. A `ring`
field helps: without one the laser of every point is recovered from the points, and the compression is lower.

### Bags
These commands read ROS 1 and ROS 2 bags and need no ROS installation:
```
pip install "spindle-lidar[rosbag]"
spindle bag fit drive.bag --topic /points --name my_lidar
spindle bag compress drive.bag drive_small.bag --topic /points --config my_lidar.json
spindle bag decompress drive_small.bag drive_decoded.bag
```
For ROS 2, give the folder of a bag. Every other topic is copied byte for byte, with its time. The compressed bag holds
the configuration on `<topic>/spindle/config`, so it decodes on its own. A cloud that cannot be coded, e.g. one with
fields that the configuration does not describe, stays as it is. ROS 1 bags are written without chunk compression
(`rosbag compress` can add it). Keep the original bags until you have checked the decoded ones: x, y, z and the
intensity are not the original values.

### ROS 2 nodes
The package [ros2/spindle_lidar_ros](https://github.com/nightrome/spindle-lidar/tree/main/ros2/spindle_lidar_ros) has
an encoder and a decoder node. CI tests them on Humble and Jazzy: `ros2/ci.sh` runs the steps below in a container and
checks the nodes with `ros2/check_nodes.py`. ROS is built against NumPy 1, so keep it:
```
sudo apt install ros-$ROS_DISTRO-point-cloud-interfaces
git clone https://github.com/nightrome/spindle-lidar.git
python3 -m pip install --upgrade pip              # The pip of Ubuntu 22.04 (Humble) cannot install Spindle.
python3 -m pip install "./spindle-lidar[rosbag]" "numpy<2"        # Jazzy: add --break-system-packages.
cp -r spindle-lidar/ros2/spindle_lidar_ros ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --packages-select spindle_lidar_ros && source install/setup.bash
```
```
ros2 run spindle_lidar_ros encoder --ros-args -p config:=my_lidar.json      # points -> points/spindle
ros2 run spindle_lidar_ros decoder                                          # points/spindle -> points
```
For another topic, remap `points`, `points/spindle` and `points/spindle/config` with `-r`. If both nodes see the same
topics, e.g. on one machine, also remap the output of the decoder (`-r points:=points_decoded`), or its clouds go back
into the encoder.

The decoder takes the configuration from `<topic>/spindle/config`, which the encoder and compressed bags publish. So
`ros2 bag play drive_small` with the decoder running gives the clouds again.

On one core of a laptop, a nuScenes cloud (35,000 points) takes about 50 ms to code, with the check of every cloud
before it is sent, and 5 ms to decode. With `-p fast:=true` ([spindle-fast](#spindle-fast)) the encoder takes about a
tenth of that. So the encoder keeps up with a lidar at 10 Hz. Larger clouds take longer, and
clouds that arrive while the encoder is still busy are dropped. In the first minute after the installation, while
the codec compiles, both nodes lose the clouds that arrive. The nodes subscribe reliably where the publisher allows it,
as a large cloud that a driver publishes best effort can get lost before it reaches the encoder.
There are no live nodes for ROS 1, as Spindle needs Python 3.10 or newer: decompress a bag to play it there.


## 123D
[123D](https://github.com/kesai-labs/py123d) stores many driving datasets in one format. Spindle adds itself as a lidar
codec of py123d 0.7 to 0.9 (`pip install "spindle-lidar[py123d]"`):
```python
from spindle_lidar import py123d_codec

py123d_codec.install()                                    # Once, before 123D writes or reads a log
writer_config = py123d_codec.log_writer_config(bound=0.02)
```
Pass `writer_config` where 123D takes its `LogWriterConfig`. The reader of 123D then decodes Spindle sweeps by itself.
This works for every dataset of 123D with a spinning lidar, and every row and feature of 123D comes back. Spindle ships
configurations fitted on the sweeps of 123D (`<dataset>_123d_<lidar>`). A lidar without one gets a configuration
fitted on its first sweep, which its blobs carry. Every blob that names a shipped configuration also stores a short
hash of it, so a blob is never decoded with another configuration.

### Bits per point in 123D
Bits per point at 2 cm, counting the whole stored blob, header included. kedec is the other lidar codec of 123D, and
the last column is the codec that 123D uses by default for the dataset.

| Dataset | Spindle in 123D | kedec | 123D's default codec |
|---|---|---|---|
| Argoverse 2 | **9.3** | 17.4 | 56.1 (ipc_zstd) |
| CARLA (LEAD) | **7.3** | 13.0 | 15.1 (LAZ) |
| Griffin | **12.0** | 19.3 | 34.8 (LAZ) |
| KITScenes (7 lidars, Velodyne roof lidar) | **17.1** | 29.9 | 101.8 (ipc_lz4) |
| KITScenes (7 lidars, Hesai OT128 roof lidar) | **16.6** | 26.5 | 118.1 (ipc_lz4) |
| KITTI-360 | **6.9** | 15.6 | 17.3 (LAZ) |
| NCore | **6.5** | 10.2 | 41.2 (LAZ) |
| nuPlan (5 lidars) | **9.1** | 25.2 | 35.2 (LAZ) |
| nuReasoning (5 lidars) | **23.6** | 35.7 | 46.5 (LAZ) |
| nuScenes | **5.4** | 13.0 | 29.3 (LAZ) |
| ONCE | **5.4** | 6.6 | 29.2 (LAZ) |
| PandaSet (PandarGT on kedec) | **16.7** | 18.7 | 40.1 (LAZ) |
| PhysicalAI-AV | **4.3** | 7.4 | 43.2 (LAZ) |
| TruckDrive Ousters | **4.8** | 12.1 | 26.1 to 28.8 (LAZ) |
| Waymo (5 lidars) | **10.4** | 39.5 | 47.6 (LAZ) |
| ZOD (3 lidars) | **12.8** | 15.7 | 50.0 (LAZ) |

The Spindle and kedec columns code the same sweeps, the first sweeps of 1 to 8 logs per dataset. The last column was
measured on other sweeps of the same datasets, except for KITScenes with the Hesai OT128 (the same sweeps). Where 123D
picks the codec per lidar, the four raster lidars of KITScenes and the PandarGT of PandaSet, which do not spin, are
coded on Spindle's grid or with kedec, whichever is smaller, and TruckDrive's Aevas stay with kedec.

Through 123D some sweeps differ in size from the original data, because 123D changes the data and the adapter must give
back everything that 123D stores. For example, 123D keeps the points of nuScenes within 1 m of the sensor, which the
nuScenes devkit removes (`near='keep'`, the default, stores them as well), and it moves the points of Waymo and ZOD
with the pose of the car.

In every sweep, the decoded intensity of every lidar keeps a rank correlation of at least 0.98 with the intensity that
123D stores. Where the codec alone would fall short, the intensity of the few rows whose rank moved most is stored
exactly.

## Tests
```
python -m pytest tests
```
The tests use synthetic sweeps and need no data. They run on Linux, Windows and macOS for every push. To test on a
dataset, set `SPINDLE_DATA_<CONFIGURATION>` to its folder, e.g. `SPINDLE_DATA_KITTI_HDL64E=/data/kitti/dataset/sequences`.

## Changelog
The full list of changes is in [CHANGELOG.md](CHANGELOG.md).
- 1.2.0: a faster encoder with the same payloads (threads), and [spindle-fast](#spindle-fast), a second codec in C
  that codes a sweep many times faster for a larger file.
- 1.1.1: ROS 1 and ROS 2 bags and nodes, every dataset of 123D, looser dependencies, and fixes from outside PRs.
- 1.1.0: `spindle fit` handles more ways of storing the time and float fields of the points.
- 1.0.1: the README with the figures of the paper.
- 1.0.0: the first release, with the code of the paper.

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
