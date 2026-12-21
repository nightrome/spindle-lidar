# Changelog

## 1.2.0 (December 2026)
- A faster encoder with the same payloads: the independent steps of a sweep run side by side on the threads (the angles,
  the range and the intensity of the core, the chunks, the first passes of the intensity RDO, the extra channels and
  their predictors, the lidars of a file). `api.encode()` takes `threads` (None: all available cores, 1: one core).
- spindle-fast, a second codec for x, y, z, intensity and laser, written in C: `spindle encode --fast`,
  `api.encode(..., fast=True)`, `spindle bag compress --fast` and the parameter `fast` of the ROS 2 encoder. It codes and
  decodes a sweep many times faster than Spindle, for a larger file (see [spindle-fast](README.md#spindle-fast)). The
  rules are the same: every point within the bound, in its order, with its laser index, the ranks of the intensity, and
  every extra channel, which spindle-fast codes with the coders of Spindle but a quicker choice among them. Its files have the format version 6, which Spindle 1.2
  and later read. The package now has a compiled part (`spindle_lidar/fast_core.c`). The wheels on PyPI have it; an
  installation from source without a C compiler has everything but spindle-fast.

## 1.1.1 (December 2026)
- Fewer and looser dependencies: zstandard is no longer pinned to 0.25.0 but needs 0.23 or newer, and from Python 3.14
  on Spindle uses the Zstandard module of the standard library instead. All of them give the same bytes (libzstd 1.5.6
  and 1.5.7), and every version decodes every payload.
- ROS support (#4, by Anish Mathew Oommen): `spindle bag fit|compress|decompress` codes the PointCloud2 topic of ROS 1
  and ROS 2 bags without a ROS installation (extra `rosbag`), and the package `ros2/spindle_lidar_ros` has an encoder
  and a decoder node for ROS 2. A cloud becomes a `point_cloud_interfaces/CompressedPointCloud2` with the format
  `spindle`. Points and fields that Spindle does not give back as they were, and the placeholders of a nuScenes grid,
  are stored losslessly beside the payload.
  CI builds and runs the ROS 2 nodes in the containers of Humble and Jazzy (`ros2/ci.sh`).
- `spindle fit` on raw nuScenes clouds (a grid with placeholders) no longer gives every laser a height: the
  placeholders are the sensor position, which every laser shares. Before, every sweep coded with such a configuration
  was stored as it is (no compression).
- A firing with more points than the lidar has lasers is an error in every reader, instead of random laser indices
  (#6, by Anish Mathew Oommen).
- A tiny bound no longer crashes the encoder (the sweep is stored as it is), and empty, cut-off or unusual inputs give
  clear errors: PCD padding fields, empty ASCII PCD and PLY files, files shorter than their header, empty sweeps,
  `spindle fit` on file names alone, names of configurations, cut-off Spindle files (#7, by Anish Mathew Oommen).
- 123D 0.8.0: `py123d_codec.encode_point_cloud()` and `decode_point_cloud()` fit the codec registry of 123D, which
  passes the poses of the lidars as 7 values (position and quaternion). The extra `py123d` allows 0.7.0 and 0.8.0.
  123D picks the codec per lidar: `encode_point_cloud()` codes the lidars that 123D hands over, and stores the lidars
  in `spindle_grid_lidars` of the codec config (lidars that do not spin, by their lidar model) on the grid of the bound
  without a fit (0.3 to 0.7 instead of 2 to 70 seconds per sweep). `shipped_configs()` lists the shipped
  configurations of a dataset.
- Every dataset of 123D: a lidar without a tested configuration gets one fitted by `spindle fit` on its first sweep,
  which the blobs carry. KITScenes (OT128 and VLS-128 AP) has its own path.
- `spindle fit` finds the firings of files stored firing by firing with a stored laser index (the OT128 of KITScenes:
  4.4 instead of 13 bits per point).
- A KITTI-360 sweep without lidar ids in 123D is taken as one lidar.
- A sweep that does not fit its configuration (e.g. stored firing by firing for a lidar stored laser by laser) is
  stored as it is at once. Before, the codec first tried to allocate a firing grid of up to hundreds of gigabytes.
- Configurations fitted on the sweeps of 123D (`<dataset>_123d_<lidar>`), used before a fit on the sweep: the two
  VLP-16 of ZOD coded as one pair (as in its own files), and the top lidar of Griffin with the configuration of its
  own files. The five lidars of nuReasoning, fitted on one clip and checked on another
  (no sweep stored as it is, 4 instead of 185 seconds per sweep without the fit on the sweep). A configuration may list several lidar ids of one model (`lidar_ids`) and code
  in the ego frame (`py123d_frame`).
- 123D: the sweeps of PhysicalAI-AV and NCore are coded sorted by lidar, time and laser, as their order is that of
  the Draco coder of the files and carries no information. `spindle_order()` gives the order of the decoded points.
- `spindle fit` on lidars mounted on trucks and on the lidars of 123D: a laser with too few points to judge is no
  longer taken for another lidar, lasers that the sweeps of the tables do not show get a row (so that a sweep with
  them is not stored as it is), and a lidar of 123D is fitted as one lidar, with its pose fitted to the points if
  its rings do not have one elevation in the frame of 123D. The fit of a lidar pose is many times faster (one sweep
  of five lidars in 6 instead of 53 minutes). A lidar that is stored on the grid now says why.
- CARLA in 123D (the logs of LEAD): the configuration `carla_123d_lidar_top`, 7.6 instead of 15.4 bits per point
  (LAZ 15.6, kedec 17.9). The reader option `laser_index: 'runs'` finds the lasers of files stored laser after laser
  in parts of a turn, `run_shift` moves parts taken from another place (the frame before) to the lidar, and the 123D
  adapter stores these moves. A configuration of 123D can give the pose of its lidar (`py123d_pose`).
- A reader of the lidar files of NCore (zarr stores in a tar, with beam and column; needs `numcodecs`).
- Waymo: the reader option `lidar` reads the four short-range lidars (FRONT, SIDE_LEFT, SIDE_RIGHT, REAR) with every
  channel of the top lidar; a second return without a first one is a point with the flag `no_return1`. The top lidar
  reads as before. The fit option `laser_count` gives every laser a table when the number of lasers is known.
- A file that merges several lidars without their poses (nuPlan, nuReasoning): a part of a configuration can be one
  lidar (`'lidar': k`), coded in its own frame with a pose that the reader fits to the points. The poses are stored in
  the payload (flag POSES). Reader options `lidar_field`, `lidar_lasers`, `nan_fields` and a `firing_split` per lidar.
  Float channels can hold NaN (`nan`) and be predicted from the range of the point (`predict: 'range'`).
- Readers: the order rule `time` (points sorted by time and laser, for files whose order carries no information) and
  the pose of a lidar as a chain of extrinsics (`frame_pose` with `extrinsics`; PandaSet: 33 to 8 bits per point for
  the Pandar64).
- Fix: a calibration quaternion whose norm is off by more than 1e-6 is normalized. Two of ten Argoverse 2 logs have
  quaternions off by 0.2 %, which scaled their points, and their sweeps were stored as they are (75 instead of 19
  bits per point).
- 123D: a configuration fitted on the sweeps of 123D codes the time exactly (`lossless_time()`). 123D picks the codec
  per lidar, and Spindle is not offered for lidars that do not spin (TruckDrive's Aevas), so the adapter no longer
  splits a lidar by sensor and the configurations of the Aeva sensors are gone.
- TruckDrive in 123D (times in microseconds, the Ouster reflectivity as intensity): the configurations of the front
  and left Ouster are fitted again on one scene, and the right Ouster gets the one of the left Ouster. On the other
  scene: front 5.1 bits per point (kedec 11.3, LAZ 26.1), right 5.1 (kedec 13.0, LAZ 28.8).
- nuPlan in 123D: the configurations `nuplan_123d_<lidar>` code every lidar in its own frame. 123D gives the identity
  as the pose of all five lidars, so the configuration holds the pose fitted to the points (`py123d_pose_fit`), and
  the adapter fits the rotation of every lidar to the points of every sweep and stores it with the lidar (9.1 instead
  of 21.9 bits per point on two held-out logs; kedec 25.5, LAZ 35.2).
- Waymo in 123D: the range is coded within the bound, predicted from the decoded point (`range_within_bound()`), the
  elongation on its grid of 256 levels within its tolerance (`value_grid()`), and the row and column of the range
  image (CHANNEL and COLUMN of 123D) are the laser and the firing (`column_as_firing()`). The configurations
  `wod_perception_123d_<lidar>`, fitted on five segments, give 10.6 bits per point on five others (kedec 40.9,
  LAZ 47.6). Before: 26.5.
- 123D: the adapter keeps every new feature of 123D exactly (radial velocity, reflectivity, return index, column). The
  column of an organized cloud of KITScenes is coded in the channel 'column' of the VLS-128 AP. A float feature that is
  NaN at every point of a lidar (nuReasoning: the range of the lidars but the top one) costs nothing. The
  configurations of nuReasoning are fitted again with its range and return index: 22.9 bits per point on the
  held-out clip (kedec 34.8, LAZ 46.5) instead of 29.3 with the old ones. Griffin's intensity is
  now a uint8 in 123D (the float of its files times 255), and its configuration reads it so.
- Fix (123D): the two VLP-16 of ZOD are coded as one pair again (13.1 bits per point; kedec 16.9).
  The lidar ids of the pair were looked up as if they were sorted, and the number of points of the blob was
  overwritten (the sweep could not be decoded).
- Tools: `release/tools/bits_123d.py` splits the bits of a sweep of 123D by lidar and channel, and `hf_samples.py`
  downloads a second NCore clip, so that its configuration is fitted on one clip and checked on another (4.8 bits per
  point on the other clip; kedec 8.2).
- 123D: every blob that names a shipped configuration stores a short hash of it (`config_hash()`), and the decoder
  raises an error if the installed configuration differs, instead of decoding wrong points. A test freezes the hashes,
  so a refitted configuration needs a new name. The adapter reads a shipped configuration only from the package
  (not from the current folder or `SPINDLE_CONFIG_<NAME>`).
- 123D: rows farther than 10 km from the car are stored next to the payload, like rows that are not finite. An integer
  of more than 24 bits now raises an error in the coder (the sweep is stored as it is) instead of writing past its
  probabilities: a point thousands of kilometers away crashed the process.
- 123D: the decoded intensity of every lidar keeps a rank correlation of at least 0.98 in every sweep. Where Spindle
  does not (e.g. an intensity on another scale than the configuration), the intensity of the rows whose rank moved
  most is stored exactly, as few rows as needed.
- 123D: an Argoverse 2 sweep without both lidars, or without points, takes the general path instead of failing.
- 123D: a nuScenes sweep that is not whole firings of 32 points (or has rows that Spindle may not code) takes the
  general path instead of failing.
- 123D: features of more than one dimension keep their shape.
- 123D: the extra `py123d` allows py123d 0.9.
- 123D: `shipped_configs('wod-perception')` gives the configuration that the codec registry uses for the top lidar
  (`wod_perception_123d_lidar_top`).
- 123D: threads that encode sweeps at the same time (encode_threads) fit a lidar only once and share the fit.
- Tested configurations of the original files of every spinning lidar of 123D, fitted on some sweeps and checked on 10
  others (3 per log for KITScenes), every point within 2 cm and no sweep stored as it is. Bits per point:
  `kitscenes_corner` (the two corner lidars of KITScenes) 4.0, `waymo_front`, `waymo_rear`, `waymo_side_left`,
  `waymo_side_right` (the short-range lidars of Waymo) 9.3 to 9.8, `nuplan_merged` (the five lidars of a nuPlan file,
  each in its own frame, parts `nuplan_merged_l0` to `_l4`) 9.0, `nureasoning_merged` (the same for nuReasoning) 25.2,
  `pandaset_pandar64` 8.1, `physical_ai_av_top` 4.7, `ncore_top` 6.3, `griffin_top` 10.8, and the three Ouster lidars
  of TruckDrive (`truckdrive_ouster_forward_center`, `_sideward_left`, `_sideward_right`) 10.1 to 10.4. Lidars that
  do not spin (the four side lidars of KITScenes, the PandarGT of PandaSet, the Aevas of TruckDrive) have none.
- The payloads of the tested lidars are the same as in 1.0.0, except for the sweeps of Argoverse 2 logs with such
  quaternions, which are now coded instead of stored as they are.

## 1.1.0 (December 2026)
`spindle fit` handles more of the ways in which lidar files store their points. The payloads of the tested lidars
are the same as in 1.0.0.
- `spindle fit` no longer crashes on lidars with a time per point
  ([#1](https://github.com/nightrome/spindle-lidar/pull/1), thanks to Shanmukha Vishnu).
- Times in float seconds or milliseconds on a microsecond grid are accepted
  ([#2](https://github.com/nightrome/spindle-lidar/pull/2), thanks to Anish Mathew Oommen).
- Times as int64 nanoseconds since 1970 are kept exactly. Before, they went through float64 and lost their last digits.
- Times in float32 seconds and float64 seconds since 1970 get a microsecond tick. Times on no tick are rounded to
  about a nanosecond, within the bound of 1 us, instead of failing.
- Float extra fields (such as an elongation or a range rate) are coded in their own type, float32 or float64,
  losslessly or within 2^-42 of their largest value. Before, a sweep with such a field was stored as it is.
- One time per sweep no longer changes the order of the points.
- Tests of `spindle fit` on lidars stored in many ways: containers, point orders, time types and units, intensity
  types, extra fields and numbers of lasers (`tests/test_fit_matrix.py`).

## 1.0.1 (December 2026)
- README: installation from PyPI, Figure 1, the method figure and the comparison table of the paper.
  The code and its output are the same as in 1.0.0.

## 1.0.0 (December 2026)
First release, with the code of the paper
[The Spindle Lidar Codec](https://arxiv.org/abs/2611.37689).
- Encoder and decoder, with byte-identical payloads to the code of the paper.
- Tested configurations of 13 lidars in 10 datasets, and readers of their original data.
- `spindle fit` to make the configuration of another spinning lidar, also for files with lidars of several models
  and no timestamps.
- An adapter for 123D.
- A tutorial notebook, a figure of how Spindle works, a description of the file format and a script that reproduces
  the numbers of the paper on the same sweeps.
