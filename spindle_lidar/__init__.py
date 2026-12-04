# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Spindle, a lidar codec for spinning lidars. It codes every point within a bound on its position, keeps the order of
the points and every channel of the original data.

The main entry points:
- codec.py: SpindleCodec encodes and decodes the sweeps of a lidar, LidarConfig is the configuration of a lidar.
- readers.py: read() reads one sweep of a dataset with the section 'reader' of a configuration.
- fit.py: fit() fits the tables of a new lidar and returns its configuration.
"""
