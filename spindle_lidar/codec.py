# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Spindle: one codec for every spinning lidar. What differs between two lidars is a configuration file
(configs/<lidar>.json), never the code.

The core codec of one lidar is SweepCoder: OnePassCoder of one_pass.py with the standard tricks of coding.py (the angle
corrections predicted along the scan, the gap mask and the per-laser best-of range predictor) and the one-pass decoder
of one_pass.py. There is one payload format and one decoder path (decode_pass() of one_pass.py) for every lidar, also
for a file with several lidars of one model (MultiLidar) and for a file with lidars of several models (the section
'parts'). A configuration that asks for another choice of the streams is refused (check_format()).

The geometry streams of every lidar are coded in chunks (blocks of lasers in sectors of firings) and the order in pieces
(laser_blocks.py), so that several threads decode a sweep: the chunks of a lidar, the lidars and parts of a file and the
extra channels side by side. The long streams of the extra channels are coded in pieces too (channels.py), and the
order may code its far moves as exceptions so that the rest is cut into pieces. The number of threads is a choice of
the decoder (SpindleCodec(threads=...), 1: the single-core path). The payload and the output are the same for every
number of threads.
The intensity of the bright returns is exact: every point at or above the threshold of the configuration
(intensity.exact_from, nuScenes: 100) has its exact intensity in a stream of its own, per chunk (bright_intensity.py).
The intensity below the threshold is quantized to levels.

The main classes are LidarConfig (a configuration), SpindleCodec (the codec of a configuration and an error bound),
SweepCoder (the core codec of one lidar) and MultiLidar (several lidars of one model).

A payload is:
- 1 byte: the version of the format.
- 1 byte: flags (EXTRA: extra streams follow, REPEAT: see below, PARTS: lidars of several models).
- The core payload of SweepCoder (or of MultiLidar for a car with several lidars of one model, e.g. Argoverse 2). With
  version 6 instead the core payload of spindle-fast (fast.FastCoder, for one lidar or several of one model).
- With POSES (configuration 'lidar_poses': 'payload', for files without the poses of their lidars, ZOD's VLP-16): the
  pose of every lidar (rotation vector and translation, 6 float32) and the core payload, split with pack().
- With PARTS (a file with lidars of several models, ZOD: one VLS-128 and two VLP-16): one Spindle payload per model,
  split with pack(). The decoder merges the parts by the order rule (time, part, lidar, row). A file without times,
  or in another order, sets PART_RUNS and has one more stream: the part and the length of every run of points. With
  POSES (parts that are one lidar each, coded in their own frames: nuPlan, nuReasoning) the last blob holds the poses
  of the lidars, 6 float32 each.
- With REPEAT (grid.repeated_firings, View-of-Delft: every firing is stored twice in a row): the core payload codes
  every firing once, and a second blob holds the number of points of every firing, split with pack(). The decoder
  writes every firing twice.
- With EXTRA: the core payload and one stream per extra channel, split with pack(). Extra channels are all fields of
  the file besides x, y, z, intensity and laser (timestamps, the organized column, second returns, elongation,
  no-label-zone flags ...): a compressed sweep must be just as useful as the original, so no channel may be dropped.
  The streams are coded after the core, in the decoded order of the points, with the coders of channels.py. They use
  the decoded points, their lasers and their firings in the grid of the core as context. Every channel of the
  configuration needs an entry in its section 'extra' (the coder and its bound), else the codec refuses it.
- With TIME_ORDER (with EXTRA, for a file with lossless times, the encoder's choice per sweep): the order follows from the
  times. The core is coded without its order, the times are coded first in the order of the cells of the grid, and the
  decoder sorts the points by (time, lidar, row). Where the file differs from this order, the exceptions are coded
  (scan.encode_positions()). Blobs: the core, the times, the exceptions, the other extra channels.
"""

import copy
import io
import json
import lzma
import os
import struct
import time
import warnings
import zlib
from typing import Dict, List, Optional

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))

from . import one_pass
from . import bright_intensity as bright  # noqa: E402
from . import choices as choices  # noqa: E402  (the choices of the encoder, fixed per lidar if asked)
from . import channels as channels  # noqa: E402
from . import laser_blocks
from .laser_blocks import CHUNKS, Threads
from . import scan
from . import coding
from . import direction
from . import packing
from .packing import pack, unpack  # noqa: E402
from .entropy import decode_ints_ctx, encode_ints_ctx  # noqa: E402

CONFIG_DIR = os.path.join(HERE, 'configs')
FORMAT_VERSION = 5            # The version of the format the encoder writes.
READABLE_VERSIONS = (1, 2, 3, 4, 5, 6)  # The versions the decoder reads. Lower versions use fewer stream modes (1 and 2
                                        # have no chunks, 1 to 4 no exact bright intensity), which the same decoder
                                        # reads. 6: the core of spindle-fast (fast.py), the rest as 5.
PART_RUNS = 1                 # The flags of the Spindle header. With PARTS: the parts are merged by a stream of runs.
EXTRA = 2
REPEAT = 4
PARTS = 8
POSES = 16
TIME_ORDER = 32               # The order follows from the lossless times (see the module docstring).
PLAIN = 128                   # The sweep is stored as it is (the last fallback of the encoder, see SpindleCodec.encode()).
GRID = 64                     # The points on the grid of the bound, in the order of the file: a lidar that does not spin
                              # (grid source 'points', see SpindleCodec._encode_grid()). In the header of Spindle, not
                              # that of a core payload (EXACT).
GRID_SHARE = 0.999            # The cell of GRID: its half diagonal is this share of the bound.
EXACT = 64                    # The flag of a core payload (the header of coding.py) with the exact bright intensity.
CORE_CHANNELS = ['x', 'y', 'z', 'intensity', 'laser']
# The standard tricks of coding.py: every lidar may use all of them (the encoder picks per sweep what helps).
STANDARD_TRICKS = coding.PREDICT_EL | coding.PREDICT_AZ | coding.GAP_MASK | coding.BEST_OF
_QUANTIZERS = {}              # The intensity quantizer of every histogram and number of levels.
RULE_RHO = 0.98               # The requirement on the intensity: the smallest rank correlation of the decoded intensity.
MAX_LEVELS = 256              # The most intensity levels: one per value, so the intensity is exact (the header stores
                              # the number in a byte, 256 as 0).
BOUND_STEP = 0.98             # A sweep with a point over the bound is coded again at this share of the bound,
BOUND_TRIES = 4               # this often at most.
RDO_DEFAULT = 0.983           # The intensity RDO is on by default, with this target rank correlation per sweep, a small
                              # margin above RULE_RHO.
# spindle-fast (SpindleCodec(fast=True)): the settings of the encoder (choices.setting()) besides the fast core.
FAST_SETTINGS = {
    'no_rdo': True,              # No intensity RDO (the fast core picks its quantizer itself).
    'no_check': True,            # No full decode of the payload (encode()): the fast core keeps every rule itself.
    'no_decode': True,           # No decode of the core for the extra channels where none needs the decoded points.
    'step_sample': 20000,        # The firing period of a time channel from a sample (channels.firing_step()).
    'extra_quick': True,         # The extra channels: only the faster entropy coders, one number of tables.
}
RDO_TARGET_STEP = 0.002       # The intensity RDO of a file with several lidars: the step of the target per lidar,
RDO_MAX_TARGET = 0.999        # and the highest target.


# ---------------------------------------------------------------------------------------------------------------------
# The configuration.
# ---------------------------------------------------------------------------------------------------------------------

class LidarConfig:
    """
    The configuration of one lidar: everything the codec needs to know about the sensor and its files. It is a JSON
    file with these sections (see README.md for every value):
    - name, lidar, datasets: what it describes.
    - reader: how the files are read (format and its parameters), used by readers.py, not by the codec.
    - grid: how the firing of every point is found ('placeholders', 'column', 'azimuth' or 'sequence'), the firing
      step divisor and whether the firings follow the turn.
    - order: the canonical order the decoder writes ('key', 'sequence' or 'azimuth') and the order key of every laser.
    - lasers: the laser index of every row, the vertical offset and the elevation wave of every laser, the laser tables.
    - intensity: the number of levels, the histogram and the threshold of the exact intensity (exact_from, absent:
      no exact intensity).
    - sensor_position: 'placeholders' (fitted to the missing returns), 'origin' or 'fit' (fitted to the points).
    - lidars: the number of lidars of this model in one file (Argoverse 2: 2). Their poses are metadata of the file,
        or with lidar_poses = 'payload' (files without them, ZOD) fitted by the reader and stored in the payload.
    - parts: for a file with lidars of several models (ZOD): the configuration of every model and its lasers in the
      file. Such a configuration has no grid, order, lasers or intensity of its own. A part with 'lidar' (an index into
      the poses that the reader fits, nuPlan and nuReasoning) is one lidar, coded in its own frame.
    - channels: the channels of the file. Anything besides CORE_CHANNELS needs an extra stream.
    - extra: the coder of every extra channel and its bound (see channels.py).
    - fit: what fit.py measured when it made the choices (for information only).
    """

    def __init__(self, data: dict, path: Optional[str] = None):
        """
        :param data: The content of the configuration file.
        :param path: The file it was read from, if any.
        """
        self.data = data
        self.path = path

    @classmethod
    def load(cls, name_or_path: str) -> 'LidarConfig':
        """
        Load a configuration.
        :param name_or_path: A file, or the name of a file in configs/ (without .json). The environment variable
                             SPINDLE_CONFIG_<NAME> can point to a file elsewhere (a configuration that is not shipped
                             with the package, e.g. one made by fit).
        :return: The configuration.
        """
        path = name_or_path
        if not os.path.exists(path):
            path = os.environ.get('SPINDLE_CONFIG_' + name_or_path.upper(), os.path.join(CONFIG_DIR, name_or_path + '.json'))
        with open(path) as f:
            return cls(json.load(f), path)

    def save(self, path: str) -> None:
        """ Write the configuration as JSON: the settings first, one table per line. """
        with open(path, 'w') as f:
            f.write(dumps(self.data))
        self.path = path

    def __getitem__(self, key):
        return self.data[key]

    def get(self, key, default=None):
        return self.data.get(key, default)

    @property
    def name(self) -> str:
        return self.data['name']

    @property
    def extra_channels(self) -> List[str]:
        return [c for c in self.data.get('channels', CORE_CHANNELS) if c not in CORE_CHANNELS]

    @property
    def extra_specs(self) -> dict:
        """ The section 'extra': the coder and the bound of every extra channel. """
        return self.data.get('extra', {})

    def for_sweep(self, sweep: dict) -> 'LidarConfig':
        """
        The configuration of the lidar that recorded a sweep. A dataset that changed its lidar stores the sweeps of both
        in one format (KITScenes: a VLS-128 AP, later an OT128), and its reader names the
        configuration of every sweep (readers.py, 'config'). Read with another configuration, such a sweep must be read
        again with this one (its reader scales the intensity of its lidar), then coded with it.
        :param sweep: A sweep of readers.read().
        :return: This configuration, or that of the lidar of the sweep.
        """
        name = sweep.get('config')
        return self if name is None or name == self.name else LidarConfig.load(name)

    def load_part(self, name: str) -> 'LidarConfig':
        """
        A configuration that this one names as a part (a file with lidars of several models): the file next to this
        one if there is one (configurations made by fit are written side by side), else load(name).
        """
        if self.path:
            sibling = os.path.join(os.path.dirname(self.path), name + '.json')
            if os.path.exists(sibling):
                return LidarConfig.load(sibling)
        return LidarConfig.load(name)

    def size_bytes(self) -> int:
        """
        The size of the configuration: the side information of the codec. For a file with lidars of several models
        (section 'parts'): its file and the configuration files of its parts.
        """
        parts = sum(self.load_part(p['config']).size_bytes() for p in self.data.get('parts', []))
        return len(dumps(self.data).encode()) + parts

    def to_setup(self) -> scan.SensorSetup:
        """ The scan.SensorSetup with the values of this configuration. """
        d = self.data
        lasers, grid, order, intensity = d['lasers'], d['grid'], d['order'], d['intensity']
        num_lasers = len(lasers['ring_of_row'])
        tables = np.array(lasers['tables'], dtype=np.int64).reshape(-1, 2 * num_lasers)
        wave = lasers.get('elevation_wave')
        setup = scan.SensorSetup(
            name=d['name'], ring_of_row=np.array(lasers['ring_of_row'], dtype=np.int64), laser_tables=tables,
            order_key=np.array(order['key'], dtype=np.float64),
            histogram=np.array(intensity['histogram'], dtype=np.float64),
            vertical_offset=np.array(lasers.get('vertical_offset') or np.zeros(num_lasers), dtype=np.float64),
            intensity_levels=int(intensity['levels']), placeholders=grid['source'] == 'placeholders',
            grid_divisor=int(grid.get('divisor', 1)), sort_azimuth=bool(grid.get('sort_azimuth', False)),
            order_mode=order['mode'], fit_motion=d.get('sensor_position') == 'fit',
            elevation_wave=np.array(wave, dtype=np.float64) if wave is not None else None)
        # The grid source and the order mode must agree: files stored in the firing sequence are read that way.
        assert (grid['source'] == 'sequence') == (order['mode'] == 'sequence'), \
            'grid.source "sequence" and order.mode "sequence" go together'
        assert (grid['source'] == 'placeholders') == (d.get('sensor_position') == 'placeholders'), \
            'Only a file with placeholders (missing returns at the sensor position) has the sensor position in it'
        return setup

    @classmethod
    def from_setup(cls, setup: scan.SensorSetup, meta: dict) -> 'LidarConfig':
        """
        A configuration from a scan.SensorSetup and the other values.
        :param setup: The setup (tables and choices).
        :param meta: The other sections: name, lidar, datasets, reader, grid['source'], lidars, channels, extra, fit.
        :return: The configuration.
        """
        wave = setup.elevation_wave
        data = {
            'name': meta['name'], 'lidar': meta.get('lidar', ''), 'datasets': meta.get('datasets', []),
            'format_version': FORMAT_VERSION,
            'reader': meta.get('reader', {}),
            'grid': dict(meta.get('grid', {}), source=meta['grid_source'], divisor=int(setup.grid_divisor),
                         sort_azimuth=bool(setup.sort_azimuth)),
            'order': {'mode': setup.order_mode, 'key': [float(x) for x in setup.order_key]},
            'sensor_position': 'placeholders' if setup.placeholders else ('fit' if setup.fit_motion else 'origin'),
            'lidars': int(meta.get('lidars', 1)),
            'intensity': {'levels': int(setup.intensity_levels),
                          'exact_from': bright.exact_threshold(setup.histogram),
                          'histogram': [int(x) for x in np.round(setup.histogram)]},
            'channels': meta.get('channels', CORE_CHANNELS),
            'lasers': {'count': int(setup.num_lasers), 'ring_of_row': [int(x) for x in setup.ring_of_row],
                       'vertical_offset': [float(np.float32(x)) for x in setup.vertical_offset],
                       'elevation_wave': None if wave is None or not np.any(wave)
                       else [[float(v) for v in row] for row in wave],
                       'tables': [[int(x) for x in t] for t in setup.laser_tables]},
            'fit': meta.get('fit', {})}
        if meta.get('extra'):
            data['extra'] = meta['extra']
        if meta.get('lidar_poses'):
            data['lidar_poses'] = meta['lidar_poses']
        return cls(data)


def dumps(data: dict) -> str:
    """ JSON with the scalar settings readable and every list on one line. """
    def plain(x):
        return json.dumps(x, separators=(',', ':'))

    def block(obj, indent):
        pad = ' ' * indent
        if isinstance(obj, dict):
            if not obj:
                return '{}'
            items = ['{}{}: {}'.format(pad + ' ', json.dumps(k), block(v, indent + 1)) for k, v in obj.items()]
            return '{\n' + ',\n'.join(items) + '\n' + pad + '}'
        return plain(obj)
    return block(data, 0) + '\n'


# ---------------------------------------------------------------------------------------------------------------------
# The codec.
# ---------------------------------------------------------------------------------------------------------------------

def check_format(config: 'LidarConfig') -> None:
    """
    Refuse a configuration that asks for something outside the one format of Spindle: its section 'coder' may not
    choose the streams (the fast streams of one_pass.py are always used) or another coder.
    :param config: The configuration.
    """
    coder = config.get('coder') or {}
    if coder:
        raise ValueError('{}: the section coder is not part of the format of Spindle'.format(config.name))


class SpindleCodec:
    """ The Spindle codec for one lidar configuration and one error bound. """

    def __init__(self, config: LidarConfig, tol: float, lidar_poses: Optional[List[tuple]] = None,
                 intensity_rdo: Optional[float] = 'default', blocks: Optional[int] = None,
                 threads: Optional[int] = None, sectors: Optional[int] = None, fast: bool = False):
        """
        :param config: The configuration of the lidar (or of a file with lidars of several models: section 'parts').
        :param tol: The maximum error of every point, in meters.
        :param lidar_poses: For a file with several lidars (config 'lidars' > 1): the pose of every lidar in the frame
                            of the file, as (rotation, translation). They are metadata of the file (its calibration),
                            or with lidar_poses = 'payload' fitted by the reader and stored in the payload (the decoder
                            needs none).
        :param intensity_rdo: The rank correlation of the intensity that the encoder keeps per sweep and lidar with the
                              intensity RDO (intensity_rdo.py): RDO_DEFAULT unless given (on), a target, or None (off). An
                              encoder-side choice: the payload format and the decoder are the same.
        :param blocks: The encoder: the number of blocks of lasers of the geometry streams of every lidar
                       (laser_blocks.py). None: laser_blocks.layout() (about a chunk per 20000 points, at most 4 blocks
                       and 16 chunks). 1: one block.
        :param threads: The decoder: the number of threads. None: all available cores, 1: everything in the calling
                        thread (the single-core path). The output is the same for every number of threads.
        :param sectors: The encoder: the number of sectors (runs of firings) of the geometry streams of every lidar.
                        None: laser_blocks.layout(). A chunk is a block of lasers of a sector. One block of one sector
                        holds the streams of the whole sweep.
        :param fast: The encoder: spindle-fast, the core of fast.py, many times faster for a larger payload. The extra
                     channels are coded as without it, without a full decode of the payload (FAST_SETTINGS). Any
                     decoder of format version 6 reads the payload.
        """
        check_format(config)
        self.fast = fast
        self._fast_now = False
        missing = [c for c in config.extra_channels if 'coder' not in config.extra_specs.get(c, {})]
        if missing:
            raise NotImplementedError('No coder for the extra channels {}'.format(missing))
        self.config = config
        self.tol = tol
        self.last_tol = tol                       # The bound of the last decoded payload (read from its header).
        self.min_levels = 0                       # The encoder: the fewest intensity levels (raised by encode()).
        self.last_fallback: List[str] = []        # What encode() had to do to meet the requirements (see encode()).
        self.intensity_rdo = RDO_DEFAULT if intensity_rdo == 'default' else intensity_rdo
        self.blocks = blocks
        self.sectors = sectors
        self.threads = threads if isinstance(threads, Threads) else Threads(threads)
        self.parts = None
        self.last_sizes: Dict[str, int] = {}
        self.last_flags: List[int] = []           # The flags of the core of every lidar (the tricks it used).
        self.last_extra: Dict[str, object] = {}
        self.last_parts: List[dict] = []
        self._memo = None                         # The core of one lidar while _encode_file() runs (_one_core()).
        self.poses_in_payload = config.get('lidar_poses') == 'payload'
        self.grid_only = config.get('grid', {}).get('source') == 'points'
        if self.grid_only:
            # A lidar that does not spin: no laser layout, every sweep is stored on the grid (_encode_grid()).
            self.setup, self.exact_from, self.lidar_poses = None, None, lidar_poses
            return
        if 'parts' in config.data:
            self.lidar_poses = lidar_poses
            self.parts = [(SpindleCodec(config.load_part(p['config']), tol, intensity_rdo=intensity_rdo, blocks=blocks,
                                       threads=self.threads, sectors=sectors, fast=fast), int(p['lasers'][0]),
                           int(p['lasers'][1]))
                          for p in config['parts']]
            # A part that is one lidar of the file, coded in its frame: the index of its pose (see _encode_parts()).
            self.part_lidars = [p.get('lidar') for p in config['parts']]
            return
        if config.extra_channels and config['grid'].get('repeated_firings', False):
            raise NotImplementedError('Extra channels of a file with repeated firings are not supported')
        self.setup = config.to_setup()
        self.exact_from = config['intensity'].get('exact_from')
        self.lidar_poses = lidar_poses
        if config.get('lidars', 1) > 1 and not self.lidar_poses and not self.poses_in_payload:
            raise ValueError('{} has {} lidars: their poses are needed'.format(config.name, config['lidars']))

    def encode(self, points: np.ndarray, column: Optional[np.ndarray] = None,
               extra: Optional[Dict[str, object]] = None) -> bytes:
        """
        The payload of a sweep. The encoder decodes every payload and checks every requirement before it returns it
        (check()): all points in their order, the exact laser index, every point within the bound, the rank correlation
        of the intensity of the sweep at least RULE_RHO, every extra channel within its bound. A sweep that misses one is
        coded again:
        - the intensity: without the intensity RDO, then with twice the levels, up to MAX_LEVELS (the intensity is then
          exact).
        - the bound (the roundings of the decoder): at BOUND_STEP of the bound, BOUND_TRIES times at most.
        - anything else, or an error of the encoder: the sweep is stored as it is (the flag PLAIN), which meets every
          requirement.
        What was needed is in self.last_fallback (empty for nearly every sweep).
        :param points: <np.float32: N, 5>. The sweep in the order of the file: x, y, z, intensity (0 to 255), laser
                       index. With grid source 'placeholders' (nuScenes): the grid with placeholders, 32 points per
                       firing.
        :param column: <np.int64: N>. The firing of every point, used only with grid source 'column'.
        :param extra: The value of every extra channel of the configuration, in the order of the points (see
                      channels.py).
        :return: The payload.
        """
        if self.fast and not self._fast_now:
            self._fast_now = True
            try:
                with choices.mode(None, FAST_SETTINGS):
                    return self.encode(points, column, extra)
            finally:
                self._fast_now = False
        if self.grid_only:
            payload = self._encode_grid(points, extra)
            problem = self.check(payload, points, extra)
            if problem is None:
                return payload
            self.last_fallback = ['{}: {}'.format(*problem)]
            return self._encode_plain(points, extra)
        saved = (self.intensity_rdo, self.min_levels, self.tol)
        rdo, floor, tol, tries = saved + (0,)
        if choices.setting('no_rdo', False):
            rdo = None                            # spindle-fast: no intensity RDO.
        # spindle-fast: no full decode of every payload (the encoder already keeps every point within the bound).
        verify = not choices.setting('no_check', False)
        base = self._base_levels()
        self.last_fallback = []
        try:
            while True:
                self._set_encoder(rdo, floor, tol)
                try:
                    payload = self._encode_rdo(points, column, extra)
                    sizes, flags, parts = dict(self.last_sizes), list(self.last_flags), list(self.last_parts)
                    problem = self.check(payload, points, extra, saved[2]) if verify else None
                    self.last_sizes, self.last_flags, self.last_parts = sizes, flags, parts
                except ImportError:
                    # A broken environment, not a sweep the grid cannot hold: fail loudly instead of storing every
                    # sweep as it is (e.g. a warm numba cache of a module without an entry in sys.modules).
                    raise
                except Exception as e:  # noqa: BLE001  (a sweep the grid cannot hold is stored as it is)
                    problem = ('error', '{}: {}'.format(type(e).__name__, e)[:200])
                if problem is None:
                    return payload
                self.last_fallback.append('{}: {}'.format(*problem))
                if problem[0] == 'intensity' and rdo is not None:
                    rdo = None
                elif problem[0] == 'intensity' and floor < MAX_LEVELS:
                    floor = max(2 * floor, 2 * base)
                elif problem[0] == 'bound' and tries < BOUND_TRIES:
                    tol, tries = tol * BOUND_STEP, tries + 1
                else:
                    break
        finally:
            self._set_encoder(*saved)
        warnings.warn('{}: a sweep is stored as it is ({})'.format(self.config.name, '; '.join(self.last_fallback)))
        return self._encode_plain(points, extra)

    def _set_encoder(self, rdo: Optional[float], floor: int, tol: float) -> None:
        """ Set the intensity RDO, the fewest intensity levels and the bound of the encoder, also of the parts. """
        self.intensity_rdo, self.min_levels, self.tol = rdo, floor, tol
        for codec, _, _ in self.parts or []:
            codec.intensity_rdo, codec.min_levels, codec.tol = rdo, floor, tol

    def _base_levels(self) -> int:
        """ The fewest intensity levels of the configuration (of its parts). """
        if self.parts is not None:
            return min(codec._base_levels() for codec, _, _ in self.parts)
        return MAX_LEVELS if self.grid_only else int(self.setup.intensity_levels)

    def check(self, payload: bytes, points: np.ndarray, extra: Optional[Dict[str, object]] = None,
              bound: Optional[float] = None) -> Optional[tuple]:
        """
        Decode a payload and compare it with the sweep.
        :param payload: The payload of the sweep.
        :param points: <np.float32: N, 5>. The sweep, as given to encode().
        :param extra: Its extra channels.
        :param bound: The maximum error that was asked for, in meters (None: that of this object).
        :return: None if every requirement holds, else (the requirement: 'count', 'laser', 'bound', 'intensity' or
                 'extra', what was measured).
        """
        bound = self.tol if bound is None else bound
        decoder = SpindleCodec(self.config, bound, self.lidar_poses, threads=self.threads)
        ref = np.asarray(points)
        if self.parts is None and not self.grid_only and self.setup.placeholders:
            # A grid with placeholders: the requirements hold for the points without the placeholders. The points of
            # the sweep are found while the payload decodes.
            ref, decoded = coding.run_parts(self.threads, [lambda: from_grid(np.asarray(points, dtype=np.float32)),
                                                           lambda: decoder.decode(payload)])
            decoded = from_grid(decoded)
        else:
            decoded = decoder.decode(payload)
        if len(ref) != len(decoded):
            return 'count', '{} points, {} decoded'.format(len(ref), len(decoded))
        if len(ref) == 0:
            return None
        if not np.array_equal(ref[:, 4], decoded[:, 4]):
            return 'laser', '{} points with another laser index'.format(int((ref[:, 4] != decoded[:, 4]).sum()))
        diff = decoded[:, :3].astype(np.float64) - ref[:, :3].astype(np.float64)
        err = float(np.sqrt((diff * diff).sum(axis=1).max()))
        if not err <= bound:
            return 'bound', 'largest error {:.6f} m'.format(err)
        rho = scan.spearman(ref[:, 3], decoded[:, 3])
        if not rho >= RULE_RHO:
            return 'intensity', 'rank correlation {:.4f}'.format(rho)
        if self.parts is None and self.exact_from is not None:
            # The bright returns must decode exactly. A miss goes to the fallbacks like any intensity miss.
            bright = np.round(ref[:, 3]) >= self.exact_from
            missed = int((decoded[bright, 3] != np.round(ref[bright, 3])).sum())
            if missed:
                return 'intensity', '{} bright returns not exact'.format(missed)
        names = self.config.extra_channels
        if names:
            result = channels.check_extra(names, self.config.extra_specs, extra or {}, decoder.last_extra, bound)
            bad = [name for name in names if not result[name]['ok']]
            if bad:
                return 'extra', 'channels {} over their bound'.format(bad)
        return None

    def _encode_plain(self, points: np.ndarray, extra: Optional[Dict[str, object]] = None) -> bytes:
        """
        The sweep as it is: its points and every extra channel of the configuration, lossless, with a general-purpose
        compressor. The last fallback of encode(): large, but it meets every requirement for any input.
        :return: The payload with the flag PLAIN.
        """
        points = np.ascontiguousarray(points, dtype=np.float32)
        names = self.config.extra_channels
        blobs = [zlib.compress(np.ascontiguousarray(points[:, [0, 1, 2, 4]]).tobytes(), 6),
                 zlib.compress(np.ascontiguousarray(points[:, 3]).tobytes(), 6)]
        blobs += [zlib.compress(dump_value((extra or {})[name]), 6) for name in names]
        payload = struct.pack('<BB', FORMAT_VERSION, PLAIN) + pack(blobs)
        self.last_flags, self.last_parts = [], []
        # The sizes with the names of a coded sweep: the points count as the range stream.
        self.last_sizes = {'plain': 1, 'range_mask': len(blobs[0]), 'elevation': 0, 'azimuth': 0, 'fallback': 0,
                           'intensity': len(blobs[1]), 'extra': sum(len(b) for b in blobs[2:]), 'spindle_header': 2}
        for name, blob in zip(names, blobs[2:]):
            self.last_sizes['extra_' + name] = len(blob)
        return payload

    def _encode_grid(self, points: np.ndarray, extra: Optional[Dict[str, object]] = None) -> bytes:
        """
        The sweep of a lidar that does not spin: every point on the grid of the bound (cells whose half diagonal is
        GRID_SHARE of it) in the order of the file, the differences of its cells to the previous point with lzma; the
        intensity, the laser index and every extra channel lossless with lzma.
        :return: The payload with the flag GRID.
        """
        points = np.asarray(points, dtype=np.float32)
        step = GRID_SHARE * 2.0 * self.tol / np.sqrt(3.0)
        cells = np.round(points[:, :3].astype(np.float64) / step).astype(np.int64)
        diff = np.diff(cells, axis=0, prepend=np.zeros((1, 3), dtype=np.int64))
        if len(diff) and np.abs(diff).max() >= 2 ** 31:
            raise ValueError('{}: a point is too far for the grid'.format(self.config.name))
        names = self.config.extra_channels
        blobs = [struct.pack('<d', step) + lzma.compress(np.ascontiguousarray(diff.T.astype(np.int32)).tobytes(),
                                                          preset=9),
                 lzma.compress(dump_value(extra_values_of(points[:, 3])), preset=9),
                 lzma.compress(dump_value(extra_values_of(points[:, 4])), preset=9)]
        blobs += [lzma.compress(dump_value((extra or {})[name]), preset=9) for name in names]
        payload = struct.pack('<BB', FORMAT_VERSION, GRID) + pack(blobs)
        self.last_flags, self.last_parts = [], []
        self.last_sizes = {'grid': 1, 'range_mask': len(blobs[0]), 'elevation': 0, 'azimuth': 0, 'fallback': 0,
                           'intensity': len(blobs[1]), 'laser': len(blobs[2]),
                           'extra': sum(len(b) for b in blobs[3:]), 'spindle_header': 2}
        for name, blob in zip(names, blobs[3:]):
            self.last_sizes['extra_' + name] = len(blob)
        return payload

    def _decode_grid(self, payload: bytes) -> np.ndarray:
        """ The inverse of _encode_grid(). """
        _, blobs = unpack(payload[2:])
        step = struct.unpack('<d', blobs[0][:8])[0]
        diff = np.frombuffer(lzma.decompress(blobs[0][8:]), dtype=np.int32).reshape(3, -1).T
        points = np.empty((len(diff), 5), dtype=np.float32)
        points[:, :3] = np.cumsum(diff.astype(np.int64), axis=0) * step
        points[:, 3] = load_value(lzma.decompress(blobs[1]))
        points[:, 4] = load_value(lzma.decompress(blobs[2]))
        self.last_extra = {name: load_value(lzma.decompress(blob))
                           for name, blob in zip(self.config.extra_channels, blobs[3:])}
        self.last_flags, self.last_tol = [], step * np.sqrt(3.0) / 2.0 / GRID_SHARE
        return points

    def _decode_plain(self, payload: bytes) -> np.ndarray:
        """ The inverse of _encode_plain(). """
        _, blobs = unpack(payload[2:])
        g = np.frombuffer(zlib.decompress(blobs[0]), dtype=np.float32).reshape(-1, 4)
        points = np.empty((len(g), 5), dtype=np.float32)
        points[:, :3], points[:, 4] = g[:, :3], g[:, 3]
        points[:, 3] = np.frombuffer(zlib.decompress(blobs[1]), dtype=np.float32)
        self.last_extra = {name: load_value(zlib.decompress(blob))
                           for name, blob in zip(self.config.extra_channels, blobs[2:])}
        self.last_flags = []
        return points

    def _encode_rdo(self, points: np.ndarray, column: Optional[np.ndarray] = None,
                    extra: Optional[Dict[str, object]] = None) -> bytes:
        """ The payload of a sweep before it is checked (see encode()). """
        if self.intensity_rdo is None or (self.parts is None and self.config.get('lidars', 1) <= 1):
            return self._encode_file(points, column, extra)
        # With several lidars the intensity RDO keeps its target per lidar, but the rule holds for the whole file. If
        # the file misses the target, the encoder codes it again with a higher target per lidar.
        target = self.intensity_rdo
        try:
            while True:
                payload = self._encode_file(points, column, extra)
                decoded = SpindleCodec(self.config, self.tol, self.lidar_poses, threads=self.threads).decode(payload)
                if scan.spearman(points[:, 3], decoded[:, 3]) >= target or self.intensity_rdo >= RDO_MAX_TARGET:
                    return payload
                self._set_rdo(self.intensity_rdo + RDO_TARGET_STEP)
        finally:
            self._set_rdo(target)

    def _set_rdo(self, target: float) -> None:
        """ Set the target of the intensity RDO, also of the parts. """
        self.intensity_rdo = target
        for codec, _, _ in self.parts or []:
            codec._set_rdo(target)

    def _encode_file(self, points: np.ndarray, column: Optional[np.ndarray] = None,
                     extra: Optional[Dict[str, object]] = None) -> bytes:
        """ See encode(). """
        if self.parts is not None:
            return self._encode_parts(points, column, extra or {})
        names = self.config.extra_channels
        if not names:
            return self._encode_core(points, column)
        # A file with lossless times: the order may follow from the times. The encoder keeps the smaller payload. Both
        # payloads have the same core, which is coded only once (_one_core()).
        first = None
        # Fixed per lidar (choices.py): the order from the times or not.
        fix = choices.fixed('time_order', 'off') if self.time_first() else None
        if self.time_first() and fix != 'off':
            self._memo = []
            try:
                first = self._encode_time_first(points, column, extra or {})
                if first is not None:
                    first_sizes, first_flags = dict(self.last_sizes), list(self.last_flags)
                    if fix == 'on':
                        self.last_sizes, self.last_flags = first_sizes, first_flags
                        choices.record('time_order', 'on')
                        return first
                payload = self._encode_extra_after_core(points, column, extra)
            finally:
                self._memo = None
        else:
            payload = self._encode_extra_after_core(points, column, extra)
        if first is not None:
            choices.record('time_order', 'on' if len(first) < len(payload) else 'off',
                           {'on': len(first), 'off': len(payload)} if fix is None else None)
        elif self.time_first() and fix is not None:
            choices.record('time_order', 'off')       # The core does not give every point its own cell.
        if first is not None and len(first) < len(payload):
            self.last_sizes, self.last_flags = first_sizes, first_flags
            return first
        return payload

    def _encode_extra_after_core(self, points: np.ndarray, column: Optional[np.ndarray] = None,
                                 extra: Optional[Dict[str, object]] = None) -> bytes:
        """ The core with its order, then every extra channel in the order of the file (see encode()). """
        names = self.config.extra_channels
        core = self._encode_core(points, column)
        sizes, flags = dict(self.last_sizes), self.last_flags
        known = self._known_firing(points) if choices.setting('no_decode', False) else None
        if known is not None:
            # spindle-fast: no channel reads the decoded points, and the laser and the firing of every point are those
            # the encoder put in the grid: the core is not decoded.
            cx = channels.Context(points[:, 4].astype(np.int64), known, None, self.tol, self.threads)
        else:
            decoded, firing = self._decode_core(core)
            cx = channels.Context(decoded[:, 4].astype(np.int64), firing, decoded, self.tol, self.threads)
        blobs = self._encode_extra(names, extra or {}, cx)
        version, core_flags = struct.unpack('<BB', core[:2])
        payload = struct.pack('<BB', version, core_flags | EXTRA) + pack([core[2:]] + blobs)
        self.last_sizes, self.last_flags = sizes, flags
        for name, blob in zip(names, blobs):
            self.last_sizes['extra_' + name] = len(blob)
        self.last_sizes['extra'] = len(payload) - len(core)
        return payload

    def _known_firing(self, points: np.ndarray) -> Optional[np.ndarray]:
        """
        The firing of every point as the decoder of the core finds it, without decoding: for one lidar without
        placeholders or repeated firings, the firing in the grid of the encoder, where no extra channel reads the decoded
        points (side contexts, the prediction from the range, second returns).
        :return: <np.int64: N> the firings, or None (then the core must be decoded).
        """
        codec = getattr(self, '_last_core', None)
        if self.fast and codec is not None and not isinstance(codec, SweepCoder):
            # spindle-fast: the encoder returns the firings that the decoder finds, also for several lidars.
            for spec in self.config.extra_specs.values():
                if spec.get('coder') == 'return2' or spec.get('context') or spec.get('predict'):
                    return None
            return codec.last_firing if len(codec.last_firing) == len(points) else None
        if (codec is None or self.config.get('lidars', 1) > 1 or self.setup.placeholders
                or self.config['grid'].get('repeated_firings', False) or codec.last_firing is None
                or len(codec.last_firing) != len(points)):
            return None
        for spec in self.config.extra_specs.values():
            if spec.get('coder') == 'return2' or spec.get('context') or spec.get('predict'):
                return None
        return np.asarray(codec.last_firing, dtype=np.int64)

    def _encode_core(self, points: np.ndarray, column: Optional[np.ndarray] = None) -> bytes:
        """ The payload of x, y, z, intensity and laser (see encode()). """
        self._last_core = None
        if self.config['grid']['source'] != 'column':
            column = None
        if self.config['grid'].get('repeated_firings', False):
            from . import readers
            index, firing, lens = readers.unique_firings(points, self.setup.num_lasers)
            if column is not None:
                column = column[index]
            self.config = copy_config(self.config, grid=dict(self.config['grid'], repeated_firings=False))
            self.setup = self.config.to_setup()
            try:
                core = self._encode_core(points[index], column)
            finally:
                self.config = copy_config(self.config, grid=dict(self.config['grid'], repeated_firings=True))
            blob = struct.pack('<I', len(lens)) + encode_ints_ctx(np.diff(np.r_[0, lens]),
                                                                  np.zeros(len(lens), dtype=np.int64), 1)
            self.last_sizes['repeat'] = len(blob) + 9
            return struct.pack('<BB', core[0], REPEAT) + pack([core[2:], blob])
        if self.fast:
            core = self._encode_fast_core(points)
            if core is not None:
                return core
        flags = 0
        if self.config.get('lidars', 1) > 1:
            poses_blob = b''
            if self.poses_in_payload:
                if not self.lidar_poses:
                    raise ValueError('{}: the encoder needs the poses of the lidars'.format(self.config.name))
                poses_blob = poses_to_bytes(self.lidar_poses)
                self.lidar_poses = poses_from_bytes(poses_blob)     # The poses the decoder will read.
            codec = MultiLidar(self.setup, self.tol, self.lidar_poses, self.intensity_rdo, self.blocks, self.threads,
                               self.sectors, self.exact_from, self.min_levels)
            core = codec.encode(points)
            self.last_flags = list(codec.last_flags)
            if self.poses_in_payload:
                core, flags = pack([poses_blob, core]), POSES
        else:
            codec, core = self._one_core(points, column, True)
            self._last_core = codec
            self.last_flags = [int(codec.last_flags)]
        self.last_sizes = dict(codec.last_sizes)
        self.last_sizes['spindle_header'] = 2
        if flags & POSES:
            self.last_sizes['poses'] = len(poses_blob)
        return struct.pack('<BB', FORMAT_VERSION, flags) + core

    def _encode_fast_core(self, points: np.ndarray) -> Optional[bytes]:
        """
        The payload of x, y, z, intensity and laser with the core of spindle-fast (format version 6, see fast.py).
        :return: The payload, or None if the fast core cannot code the sweep (then the core of Spindle codes it).
        """
        from . import fast
        flags, poses_blob, poses = 0, b'', None
        if self.config.get('lidars', 1) > 1:
            if self.poses_in_payload:
                if not self.lidar_poses:
                    raise ValueError('{}: the encoder needs the poses of the lidars'.format(self.config.name))
                poses_blob = poses_to_bytes(self.lidar_poses)
                self.lidar_poses = poses_from_bytes(poses_blob)     # The poses the decoder will read.
            poses = self.lidar_poses
        coder = fast.FastCoder(self.setup, self.tol, poses, self.threads, self.exact_from)
        try:
            core = coder.encode(points)
        except fast.FastError as e:
            self.last_fallback.append(str(e))
            return None
        self._last_core = coder
        if poses_blob:
            core, flags = pack([poses_blob, core]), POSES
        self.last_flags = list(coder.last_flags)
        self.last_sizes = dict(coder.last_sizes)
        self.last_sizes['spindle_header'] = 2
        if poses_blob:
            self.last_sizes['poses'] = len(poses_blob)
        return struct.pack('<BB', fast.FAST_VERSION, flags) + core

    def _one_core(self, points: np.ndarray, column: Optional[np.ndarray], order: bool) -> tuple:
        """
        SweepCoder.encode() of a sweep of one lidar. While _encode_file() codes a file with lossless times, both of its
        payloads use the same core, ordered by time without its order stream and in the order of the file with it.
        The core is then coded once with its order. Without the order it is the same payload with an empty order
        stream, the last one (the bytes of SweepCoder.encode(order=False)).
        :param points: <np.float32: N, 5>. The sweep.
        :param column: <np.int64: N>. The firing of every point, or None.
        :param order: Whether the core codes the order.
        :return: (the SweepCoder after the encode, the payload).
        """
        memo = self._memo
        if memo:
            same_input = memo[0] is points and memo[1] is column
        if memo and same_input:
            codec, payload, sizes = memo[2:]
        else:
            codec = SweepCoder(self.setup, self.tol, self.intensity_rdo, self.blocks, self.threads, self.sectors,
                                self.exact_from, self.min_levels)
            if memo is None:
                return codec, codec.encode(points, column, order)
            payload = codec.encode(points, column, True)
            sizes = dict(codec.last_sizes)
            memo[:] = [points, column, codec, payload, sizes]
        codec.last_sizes = dict(sizes)
        if order:
            return codec, payload
        header, blobs = unpack(payload, 18)
        codec.last_sizes['order'] = 0
        return codec, pack(blobs[:-1] + [b''], header)

    # -----------------------------------------------------------------------------------------------------------------
    # The order from the lossless times (TIME_ORDER).
    # -----------------------------------------------------------------------------------------------------------------

    def time_first(self) -> bool:
        """ Whether the order of a sweep may follow from its times: the file has lossless times (one lidar model). """
        spec = self.config.extra_specs.get('time', {})
        return (self.parts is None and not self.fast and 'time' in self.config.extra_channels and spec.get('coder') == 'time'
                and float(spec.get('bound', 0.0)) == 0.0 and not self.config['grid'].get('repeated_firings', False))

    def _time_order(self, laser: np.ndarray, time_: np.ndarray) -> tuple:
        """
        The order of the points by (time, lidar, row), the tie break of the order rule (readers.apply_order_rule()).
        :param laser: <np.int64: N>. The laser index of every point in the file (all lidars).
        :param time_: <np.int64: N>. The time of every point.
        :return: (<np.int64: N> the points in this order, <np.int64: N> the tie group of every position: equal time and
                  lidar).
        """
        ring_of_row = np.asarray(self.setup.ring_of_row, dtype=np.int64)
        num_lasers = len(ring_of_row)
        row_of = np.zeros(int(ring_of_row.max()) + 1, dtype=np.int64)
        row_of[ring_of_row] = np.arange(num_lasers)
        laser = np.asarray(laser).astype(np.int64)
        lidar, row = laser // num_lasers, row_of[laser % num_lasers]
        time_ = np.asarray(time_, dtype=np.int64)
        if not len(time_):
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        # One key (time, lidar, row) and a stable sort: the order of np.lexsort((row, lidar, time)), but much faster on
        # times that are nearly sorted (lidar after lidar, each in the order of its firings).
        lo, span = int(time_.min()), int(time_.max()) - int(time_.min()) + 1
        num_lidars = int(lidar.max()) + 1
        if span * num_lidars * num_lasers < 2 ** 62 and lidar.min() >= 0:
            key = ((time_ - lo) * num_lidars + lidar) * num_lasers + row
            canon = laser_blocks.argsort_stable(key, self.threads)
            return canon, _tie_groups(laser_blocks.take(key, canon, self.threads) // num_lasers)
        canon = np.lexsort((row, lidar, time_))
        change = (np.diff(time_[canon]) != 0) | (np.diff(lidar[canon]) != 0)
        return canon, np.r_[0, np.cumsum(change)].astype(np.int64)

    def _encode_cells(self, points: np.ndarray, column: Optional[np.ndarray]) -> tuple:
        """
        The core without its order.
        :return: (the flags of the core, the core payload, <np.int64: N> the index in the file of every point in the
                  order of the cells, as the decoder writes them).
        """
        if self.config['grid']['source'] != 'column':
            column = None
        num_lasers = self.setup.num_lasers
        flags = 0
        if self.config.get('lidars', 1) > 1:
            poses_blob = b''
            if self.poses_in_payload:
                if not self.lidar_poses:
                    raise ValueError('{}: the encoder needs the poses of the lidars'.format(self.config.name))
                poses_blob = poses_to_bytes(self.lidar_poses)
                self.lidar_poses = poses_from_bytes(poses_blob)
            codec = MultiLidar(self.setup, self.tol, self.lidar_poses, self.intensity_rdo, self.blocks, self.threads,
                               self.sectors, self.exact_from, self.min_levels)
            core, index = codec.encode_cells(points)
            self.last_flags = list(codec.last_flags)
            if self.poses_in_payload:
                core, flags = pack([poses_blob, core]), POSES
        else:
            codec, core = self._one_core(points, column, False)
            cell = np.asarray(codec.last_firing, dtype=np.int64) * num_lasers + np.asarray(codec.last_rows)
            index = np.argsort(cell, kind='stable')
            self.last_flags = [int(codec.last_flags)]
        self.last_sizes = dict(codec.last_sizes)
        self.last_sizes['spindle_header'] = 2
        if flags & POSES:
            self.last_sizes['poses'] = len(poses_blob)
        return flags, core, index

    def _decode_cells(self, flags: int, core: bytes) -> tuple:
        """ The inverse of _encode_cells(): (<np.float32: N, 5> the points, <np.int64: N> their firings). """
        if flags & POSES:
            _, (blob, core) = unpack(core)
            self.lidar_poses = poses_from_bytes(blob)
        if self.config.get('lidars', 1) > 1:
            codec = MultiLidar(self.setup, self.tol, self.lidar_poses, threads=self.threads)
            points, firing = codec.decode_cells(core)
            self.last_flags, self.last_tol = list(codec.last_flags), codec.last_tol
            return points, firing
        codec = SweepCoder(self.setup, self.tol, threads=self.threads)
        points, cells, _ = codec.decode_cells(core)
        self.last_flags, self.last_tol = [int(codec.last_flags)], codec.last_tol
        return points, np.asarray(cells // self.setup.num_lasers, dtype=np.int64)

    def _encode_time_first(self, points: np.ndarray, column: Optional[np.ndarray],
                           extra: Dict[str, object]) -> Optional[bytes]:
        """
        The payload with TIME_ORDER (see the module docstring), or None if the core does not give every point its own
        cell.
        """
        flags, core, index = self._encode_cells(points, column)
        sizes, core_flags = dict(self.last_sizes), list(self.last_flags)
        decoded, firing = self._decode_cells(flags, core)
        if len(decoded) != len(points) or not np.array_equal(decoded[:, 4], points[index, 4]):
            return None
        specs, names = self.config.extra_specs, [n for n in self.config.extra_channels if n != 'time']
        time_cells = np.asarray(extra['time'], dtype=np.int64)[index]
        cx = channels.Context(decoded[:, 4].astype(np.int64), firing, decoded, self.tol, self.threads)
        # The choices of this payload after its core (the core is that of the other payload) have their own names.
        with choices.scope('time_order'):
            with choices.scope('time'):
                time_blob = channels.make_coder(specs['time']).encode(time_cells, cx)
            canon, groups = self._time_order(decoded[:, 4], time_cells)
            order_blob = laser_blocks.encode_positions(index[canon], groups)
            # The other channels in the order of the file, with the decoded points as their context.
            in_file, firing_file = np.empty_like(decoded), np.empty_like(firing)
            in_file[index], firing_file[index] = decoded, firing
            cx = channels.Context(in_file[:, 4].astype(np.int64), firing_file, in_file, self.tol, self.threads)
            blobs = self._encode_extra(names, extra, cx)
        payload = struct.pack('<BB', FORMAT_VERSION, flags | EXTRA | TIME_ORDER) + pack(
            [core, time_blob, order_blob] + blobs)
        self.last_sizes, self.last_flags = sizes, core_flags
        self.last_sizes['order'] = self.last_sizes.get('order', 0) + len(order_blob)
        self.last_sizes['extra_time'] = len(time_blob)
        for name, blob in zip(names, blobs):
            self.last_sizes['extra_' + name] = len(blob)
        self.last_sizes['extra'] = len(time_blob) + sum(len(b) for b in blobs)
        self.last_sizes['time_order'] = 1
        return payload

    def _decode_time_first(self, payload: bytes) -> np.ndarray:
        """ The inverse of _encode_time_first(). """
        flags = payload[1]
        _, blobs = unpack(payload[2:])
        points, firing = self._decode_cells(flags, blobs[0])
        specs, names = self.config.extra_specs, [n for n in self.config.extra_channels if n != 'time']
        laser = points[:, 4].astype(np.int64)
        tol = self.last_tol                       # The bound of the payload (the header of the core).
        cx = channels.Context(laser, firing, points, tol, self.threads)
        time_ = channels.make_coder(specs['time']).decode(blobs[1], cx)
        canon, groups = self._time_order(laser, time_)
        positions = laser_blocks.decode_positions(blobs[2], len(points), groups, self.threads)
        if positions is not None:
            canon = laser_blocks.take(canon, positions, self.threads)   # Ordering by canon, then by positions.
        th = self.threads
        points, firing = laser_blocks.take(points, canon, th), laser_blocks.take(firing, canon, th)
        time_, laser = laser_blocks.take(time_, canon, th), laser_blocks.take(laser, canon, th)
        cx = channels.Context(laser, firing, points, tol, self.threads)
        decoded = {'time': time_}
        decoded.update(self._decode_extra(names, blobs[3:], cx))
        self.last_extra = {name: decoded[name] for name in self.config.extra_channels}
        return points

    def _encode_parts(self, points: np.ndarray, column: Optional[np.ndarray], extra: Dict[str, object]) -> bytes:
        """
        A file with lidars of several models: every part (a model, its lasers lo to hi - 1 of the file) is coded with
        its own configuration. If every part has a time channel and the file is the merge of its parts by (time,
        part) (the order rule 'file_up_to_equal_times' sorts the reference so, ZOD), the decoder merges them by time.
        Else one more stream holds the part of every run of points in the order of the file.
        A part with the key 'lidar' (nuPlan, nuReasoning: five lidars of the car in one cloud, without their poses) is
        one lidar, coded in its own frame: the pose with that index of the poses that the reader fitted. The poses
        are then stored after the parts (6 float32 each, the flag POSES).
        """
        ring = points[:, 4].astype(np.int64)
        part = np.full(len(points), -1, dtype=np.int64)
        for k, (_, lo, hi) in enumerate(self.parts):
            part[(ring >= lo) & (ring < hi)] = k
        if np.any(part < 0):
            raise ValueError('{}: a point is in no part'.format(self.config.name))
        runs = None
        if not ('time' in extra and all('time' in c.config.extra_channels for c, _, _ in self.parts)
                and not np.any(np.diff(np.lexsort((np.arange(len(part)), part,
                                                   np.asarray(extra['time'], dtype=np.int64)))) != 1)):
            start = np.flatnonzero(np.r_[True, part[1:] != part[:-1]])
            runs = packing.encode_ints(np.column_stack([part[start], np.diff(np.r_[start, len(part)])]).ravel())
        payloads = []
        self.last_sizes, self.last_flags, self.last_parts = {}, [], []
        poses_blob = b''
        if any(i is not None for i in self.part_lidars):
            if not self.lidar_poses:
                raise ValueError('{}: the encoder needs the poses of the lidars'.format(self.config.name))
            poses_blob = poses_to_bytes(self.lidar_poses)
            poses = poses_from_bytes(poses_blob)          # The poses the decoder will read.
        for k, (codec, lo, hi) in enumerate(self.parts):
            m = part == k
            sub = points[m].copy()
            sub[:, 4] -= lo
            if self.part_lidars[k] is not None:
                rot, trans = poses[self.part_lidars[k]]
                sub[:, :3] = ((sub[:, :3].astype(np.float64) - trans) @ rot).astype(np.float32)
            sub_extra = {name: np.asarray(extra[name])[m] for name in codec.config.extra_channels}
            if codec.config.get('lidars', 1) > 1 and self.lidar_poses:
                codec.lidar_poses = self.lidar_poses
            # Not encode(): the requirements are checked for the whole file, by the encode() of the file.
            with choices.scope('part{}'.format(k)):
                payloads.append(codec._encode_rdo(sub, None if column is None else column[m], sub_extra))
            self.last_flags += codec.last_flags
            self.last_parts.append({'name': codec.config.name, 'points': int(m.sum()), 'bytes': len(payloads[-1]),
                                    'sizes': dict(codec.last_sizes), 'flags': list(codec.last_flags)})
            for key, value in codec.last_sizes.items():
                self.last_sizes[key] = self.last_sizes.get(key, 0) + value
        flags = (PARTS if runs is None else PARTS | PART_RUNS) | (POSES if poses_blob else 0)
        payload = struct.pack('<BB', FORMAT_VERSION, flags) + pack(payloads + ([runs] if runs is not None else []) +
                                                                   ([poses_blob] if poses_blob else []))
        self.last_sizes['parts'] = len(payload) - sum(len(p) for p in payloads)
        return payload

    def decode(self, payload: bytes) -> np.ndarray:
        """
        :param payload: The payload of encode().
        :return: <np.float32: N, 5>. The points in the order of the file (with placeholders: the grid). The extra
                 channels are in self.last_extra.
        """
        version, flags = struct.unpack('<BB', payload[:2])
        if version not in READABLE_VERSIONS:
            raise ValueError('Spindle format {} is not supported'.format(version))
        if (flags & ~(PART_RUNS | EXTRA | REPEAT | PARTS | POSES | TIME_ORDER | PLAIN | GRID)
                or (flags & PLAIN and flags != PLAIN) or (flags & GRID and flags != GRID)
                or (flags & PART_RUNS and not flags & PARTS)):
            raise ValueError('Spindle flags {} are not part of the format'.format(flags))
        self.last_extra = {}
        if flags & PLAIN:
            return self._decode_plain(payload)
        if flags & GRID:
            return self._decode_grid(payload)
        if flags & PARTS:
            return self._decode_parts(payload)
        if flags & TIME_ORDER:
            return self._decode_time_first(payload)
        if not flags & EXTRA:
            return self._decode_core(payload)[0]
        _, blobs = unpack(payload[2:])
        points, firing = self._decode_core(struct.pack('<BB', version, flags & ~EXTRA) + blobs[0])
        # The bound of the extra channels is that of the payload (the header of the core), not that of this object.
        cx = channels.Context(points[:, 4].astype(np.int64), firing, points, self.last_tol, self.threads)
        self.last_extra = self._decode_extra(self.config.extra_channels, blobs[1:], cx)
        return points

    def _encode_extra(self, names: List[str], extra: Dict[str, object], cx: channels.Context) -> List[bytes]:
        """
        channels.encode_extra() with the channels side by side on the threads, in the groups of _decode_extra(): the
        context of a field of the second return is the decoded second return. Every channel gets the same stream as
        one after the other.
        :param names: The extra channels.
        :param extra: The value of every channel.
        :param cx: The context of the sweep.
        :return: The stream of every channel, in the order of names.
        """
        specs = self.config.extra_specs
        if self.threads.count == 1:
            return channels.encode_extra(names, specs, extra, cx)[0]
        for name in names:
            if name not in extra:
                raise ValueError('The sweep has no channel {}'.format(name))
        saved = choices.current()
        decoded, blobs = {}, {}

        def one(name):
            coder = channels.make_coder(specs[name])
            c = channels._context_of(name, specs[name], cx, decoded)
            with choices.inherit(saved), choices.scope(name):
                blob = coder.encode(extra[name], c)
            return blob, coder.decode(blob, c)      # The later channels see what the decoder sees.
        for second in (False, True):
            group = [name for name in names if name.startswith('return2_') == second]
            for name, (blob, value) in zip(group, self.threads.map(one, group)):
                blobs[name], decoded[name] = blob, value
        return [blobs[name] for name in names]

    def _decode_extra(self, names: List[str], blobs: List[bytes], cx: channels.Context) -> Dict[str, object]:
        """
        channels.decode_extra() with the channels side by side on the threads: first every channel but the fields of
        the second return, then those (they need the second return as their context).
        :param names: The extra channels, in the order of their streams.
        :param blobs: Their streams.
        :param cx: The context of the sweep.
        :return: The decoded value of every channel.
        """
        specs = self.config.extra_specs
        if self.threads.count == 1:
            return channels.decode_extra(names, specs, blobs, cx)
        decoded = {}

        def one(i):
            return channels.make_coder(specs[names[i]]).decode(
                blobs[i], channels._context_of(names[i], specs[names[i]], cx, decoded))
        for second in (False, True):
            group = [i for i, name in enumerate(names) if name.startswith('return2_') == second]
            for i, value in zip(group, self.threads.map(one, group, [len(blobs[i]) for i in group])):
                decoded[names[i]] = value
        return {name: decoded[name] for name in names}

    def _decode_parts(self, payload: bytes) -> np.ndarray:
        """ The inverse of _encode_parts(): every part, merged by its runs or by (time, part, position in the part). """
        _, blobs = unpack(payload[2:])
        runs = blobs[len(self.parts)] if payload[1] & PART_RUNS else None
        poses = poses_from_bytes(blobs[-1]) if payload[1] & POSES else None
        blobs = blobs[:len(self.parts)]
        points, extras = [], []
        self.last_flags = []
        # The parts side by side (each on the same threads).
        decoded = self.threads.together([lambda c=codec, b=blob: c.decode(b) for (codec, _, _), blob in
                                         zip(self.parts, blobs)])
        for k, ((codec, lo, _), p) in enumerate(zip(self.parts, decoded)):
            p[:, 4] += lo
            if poses is not None and self.part_lidars[k] is not None:
                # A lidar coded in its frame: back to the frame of the file, in float64, rounded to float32 once.
                rot, trans = poses[self.part_lidars[k]]
                p[:, :3] = p[:, :3].astype(np.float64) @ rot.T + trans
            points.append(np.ascontiguousarray(p, dtype=np.float32))
            extras.append(codec.last_extra)
            self.last_flags += codec.last_flags
        if runs is not None:
            # The parts in the order of the file: the k-th point of part p goes where part p has its k-th point.
            pairs = packing.decode_ints(runs).reshape(-1, 2)
            seq = np.repeat(pairs[:, 0], pairs[:, 1])
            offsets = np.cumsum([0] + [len(p) for p in points])
            order = np.empty(len(seq), dtype=np.int64)
            for k in range(len(points)):
                m = seq == k
                if m.sum() != len(points[k]):
                    raise ValueError('The runs of the parts do not match their points')
                order[m] = offsets[k] + np.arange(len(points[k]))
            self.last_extra = {name: np.concatenate([np.asarray(e[name]) for e in extras])[order] for name in extras[0]}
            return np.concatenate(points)[order]
        times = tuple(np.ascontiguousarray(e['time'], dtype=np.int64) for e in extras)
        if all(np.asarray(e['time']).dtype == np.int64 for e in extras) and all(_is_sorted(t) for t in times):
            # The common case: the times of every part are sorted, and the parts are merged in one pass.
            out, time_, order = merge_parts_threads(times, tuple(points), self.threads)
            self.last_extra = {name: time_ if name == 'time' else np.concatenate([e[name] for e in extras])[order]
                               for name in extras[0]}
            return out
        merged = {name: np.concatenate([e[name] for e in extras]) for name in extras[0]}
        order = merge_order(np.ascontiguousarray(merged['time'], dtype=np.int64),
                            np.array([len(p) for p in points], dtype=np.int64))
        self.last_extra = {name: v[order] for name, v in merged.items()}
        return np.concatenate(points)[order]

    def _decode_core(self, payload: bytes) -> tuple:
        """
        Decode the core of a payload without extra streams.
        :return: (<np.float32: N, 5> the points, <np.int64: N> the firing of every point in the grid, or None).
        """
        version, flags = struct.unpack('<BB', payload[:2])
        core = payload[2:]
        if flags & REPEAT:
            _, (core, blob) = unpack(core)
            unique = self._decode_core(struct.pack('<BB', version, flags & ~REPEAT) + core)[0]
            (count,) = struct.unpack('<I', blob[:4])
            lens = np.cumsum(decode_ints_ctx(blob[4:], np.zeros(count, dtype=np.int64), 1))
            return repeat_firings(unique, lens), None
        if flags & POSES:
            _, (blob, core) = unpack(core)
            self.lidar_poses = poses_from_bytes(blob)
        if version == 6:
            from . import fast
            several = self.config.get('lidars', 1) > 1
            codec = fast.FastCoder(self.setup, self.tol, self.lidar_poses if several else None, self.threads,
                                   self.config['intensity'].get('exact_from'))
            points = codec.decode(core)
            self.last_flags = list(codec.last_flags)
        elif self.config.get('lidars', 1) > 1:
            codec = MultiLidar(self.setup, self.tol, self.lidar_poses, threads=self.threads)
            points = codec.decode(core)
            self.last_flags = list(codec.last_flags)
        else:
            codec = SweepCoder(self.setup, self.tol, threads=self.threads)
            points = codec.decode(core)
            self.last_flags = [int(codec.last_flags)]
        self.last_tol = codec.last_tol
        return points, codec.last_firing


@njit(cache=True, nogil=True)
def merge_order(time_, sizes):
    """
    The order of the points of several parts by (time, part, position in the part), as np.lexsort((position, part,
    time)): a merge when the times of every part are sorted (the decoded parts of a file always are), else the sort.
    :param time_: <np.int64: N>. The times of the points, part after part.
    :param sizes: <np.int64: P>. The number of points of every part.
    :return: <np.int64: N>. The order.
    """
    num = len(sizes)
    start = np.zeros(num + 1, np.int64)
    for k in range(num):
        start[k + 1] = start[k] + sizes[k]
    for k in range(num):
        for i in range(start[k] + 1, start[k + 1]):
            if time_[i] < time_[i - 1]:
                return np.argsort(time_ * (num + 1) + np.repeat(np.arange(num), sizes), kind='mergesort')
    pos = start[:num].copy()
    order = np.empty(start[num], np.int64)
    for n in range(start[num]):
        best = -1
        for k in range(num):
            if pos[k] < start[k + 1] and (best < 0 or time_[pos[k]] < time_[pos[best]]):
                best = k
        order[n] = pos[best]
        pos[best] += 1
    return order


@njit(cache=True, nogil=True)
def _tie_groups(key):
    """
    The group of every position of sorted keys: 0 for the first, one more at every change of the key.
    :param key: <np.int64: N>. The keys, sorted.
    :return: <np.int64: N>. The groups.
    """
    out = np.empty(len(key), np.int64)
    g = 0
    for i in range(len(key)):
        if i > 0 and key[i] != key[i - 1]:
            g += 1
        out[i] = g
    return out


@njit(cache=True, nogil=True)
def _is_sorted(values):
    """ Whether the values are sorted (not decreasing). """
    for i in range(1, len(values)):
        if values[i] < values[i - 1]:
            return False
    return True


@njit(cache=True, nogil=True)
def merge_parts(times, points):
    """
    Merge the points of several parts by (time, part, position in the part), in one pass: the same order as
    merge_order() when the times of every part are sorted.
    :param times: The times of the points of every part (a tuple of <np.int64: N_k>), each sorted.
    :param points: The points of every part (a tuple of <np.float32: N_k, C>).
    :return: (<np.float32: N, C> the merged points, <np.int64: N> their times, <np.int64: N> the order as indices
              into the points of all parts, part after part).
    """
    num = len(times)
    start = np.zeros(num + 1, np.int64)
    for k in range(num):
        start[k + 1] = start[k] + len(times[k])
    total = start[num]
    width = points[0].shape[1]
    out = np.empty((total, width), np.float32)
    time_ = np.empty(total, np.int64)
    order = np.empty(total, np.int64)
    pos = np.zeros(num, np.int64)
    for n in range(total):
        best = -1
        best_time = 0
        for k in range(num):
            if pos[k] < len(times[k]):
                t = times[k][pos[k]]
                if best < 0 or t < best_time:
                    best = k
                    best_time = t
        i = pos[best]
        src = points[best]
        for d in range(width):
            out[n, d] = src[i, d]
        time_[n] = best_time
        order[n] = start[best] + i
        pos[best] = i + 1
    return out, time_, order


@njit(cache=True, nogil=True)
def merge_range(times, points, lo, hi, out, time_, order, n0):
    """
    merge_parts() for the points lo[k] to hi[k] - 1 of every part k, written from the output position n0 on: a piece
    of the merge (merge_parts_threads()).
    :param times: The times of the points of every part (a tuple of <np.int64: N_k>), each sorted.
    :param points: The points of every part (a tuple of <np.float32: N_k, C>).
    :param lo: <np.int64: P>. The first point of every part in the piece.
    :param hi: <np.int64: P>. The point after the last of every part in the piece.
    :param out: <np.float32: N, C>. The merged points, filled in.
    :param time_: <np.int64: N>. Their times, filled in.
    :param order: <np.int64: N>. The order as indices into the points of all parts, part after part, filled in.
    :param n0: The first position of the piece in the output.
    """
    num = len(times)
    start = np.zeros(num + 1, np.int64)
    for k in range(num):
        start[k + 1] = start[k] + len(times[k])
    width = out.shape[1]
    pos = lo.copy()
    total = 0
    for k in range(num):
        total += hi[k] - lo[k]
    for n in range(n0, n0 + total):
        best = -1
        best_time = 0
        for k in range(num):
            if pos[k] < hi[k]:
                t = times[k][pos[k]]
                if best < 0 or t < best_time:
                    best = k
                    best_time = t
        i = pos[best]
        src = points[best]
        for d in range(width):
            out[n, d] = src[i, d]
        time_[n] = best_time
        order[n] = start[best] + i
        pos[best] = i + 1


def merge_parts_threads(times: tuple, points: tuple, threads: Threads) -> tuple:
    """
    merge_parts() in pieces on the threads: the output is cut at a few times (the quantiles of the largest part). All
    points before such a time come first in the merge, so every piece is merged by itself. The same output.
    :param times: The times of the points of every part (a tuple of <np.int64: N_k>), each sorted.
    :param points: The points of every part (a tuple of <np.float32: N_k, C>).
    :param threads: The threads.
    :return: As merge_parts().
    """
    total = sum(len(t) for t in times)
    pieces = threads.pieces(total, 16384)
    if pieces <= 1:
        return merge_parts(times, points)
    big = times[int(np.argmax([len(t) for t in times]))]
    cuts = big[(np.arange(1, pieces) * len(big)) // pieces]
    # The first point of every part at or after every cut time: its points before a cut time come before the cut.
    bounds = np.array([np.r_[0, np.searchsorted(t, cuts, side='left'), len(t)] for t in times], dtype=np.int64)
    start = bounds.sum(axis=0)
    out = np.empty((total, points[0].shape[1]), dtype=np.float32)
    time_ = np.empty(total, dtype=np.int64)
    order = np.empty(total, dtype=np.int64)
    threads.map(lambda p: merge_range(times, points, np.ascontiguousarray(bounds[:, p]),
                                      np.ascontiguousarray(bounds[:, p + 1]), out, time_, order, int(start[p])),
                list(range(pieces)))
    return out, time_, order


@njit(cache=True, nogil=True)
def to_file(pts, cells, rot, trans, laser_offset, num_lasers, out, count, rows):
    """
    The points of one lidar of a file (MultiLidar) in the frame of the file, in one pass: x, y, z rotated and moved in
    float64 (rot @ p + trans, the sum in the order of the axes) and rounded to float32 once, the intensity, the laser
    index of the file. Also the count of the firing of every point among the firings with points, and its row.
    :param pts: <np.float32: M, 5>. The points in the frame of the lidar, in the order of their cells.
    :param cells: <np.int64: M>. Their cells.
    :param rot: <np.float64: 3, 3>. The rotation of the lidar.
    :param trans: <np.float64: 3>. Its translation.
    :param laser_offset: The laser index of its first laser in the file.
    :param num_lasers: The lasers L of the lidar.
    :param out: <np.float32: M, 5>. The points in the frame of the file, filled in.
    :param count: <np.int64: M>. The count of the firing of every point, filled in.
    :param rows: <np.int64: M>. The row of every point, filled in.
    """
    c = 0
    for i in range(len(cells)):
        x, y, z = np.float64(pts[i, 0]), np.float64(pts[i, 1]), np.float64(pts[i, 2])
        for d in range(3):
            out[i, d] = np.float32(x * rot[d, 0] + y * rot[d, 1] + z * rot[d, 2] + trans[d])
        out[i, 3] = pts[i, 3]
        out[i, 4] = pts[i, 4] + laser_offset
        if i > 0 and cells[i] // num_lasers != cells[i - 1] // num_lasers:
            c += 1
        count[i] = c
        rows[i] = cells[i] % num_lasers


@njit(cache=True, nogil=True)
def firing_times(count, ahead, rows, key, phase):
    """
    The time of every point of a lidar of a file (MultiLidarCoder._times()): count + ahead[count] + key[row] + phase, in
    firings of the first lidar.
    :param count: <np.int64: M>. The count of the firing of every point among the firings with points.
    :param ahead: <np.int64>. The firings ahead of every count.
    :param rows: <np.int64: M>. The row of every point.
    :param key: <np.float64: L>. The order key of every row.
    :param phase: The phase of the lidar.
    :return: <np.float64: M>. The times.
    """
    out = np.empty(len(count), np.float64)
    for i in range(len(count)):
        out[i] = np.float64(count[i] + ahead[count[i]]) + key[rows[i]] + phase
    return out


@njit(cache=True, nogil=True)
def firings_in_order(count, order, by_time):
    """
    The points of a lidar firing by firing in the order by_time, every firing in its canonical order.
    :param count: <np.int64: M>. The count of the firing of every point (not decreasing, in the order of the cells).
    :param order: <np.int64: M>. The canonical order (firing by firing), as positions in the order of the cells.
    :param by_time: <np.int64: C>. The firings (counts) in the order of their times.
    :return: <np.int64: M>. The order.
    """
    num = len(by_time)
    start = np.zeros(num + 1, np.int64)
    for i in range(len(count)):
        start[count[i] + 1] += 1
    for c in range(num):
        start[c + 1] += start[c]
    out = np.empty(len(order), np.int64)
    i = 0
    for c in by_time:
        for v in range(start[c], start[c + 1]):
            out[i] = order[v]
            i += 1
    return out


@njit(cache=True, nogil=True)
def merge_sorted(t0, o0, t1, o1):
    """
    The canonical order of the points of two lidars and its tie groups, as MultiLidarCoder._merge() (kernels_decode.py
    merge_two() of the times of every lidar in its order by time), in one pass without copies.
    :param t0: <np.float64: A>. The time of every point of the first lidar.
    :param o0: <np.int64: A>. Its points in the order by time.
    :param t1: <np.float64: B>. The time of every point of the second lidar.
    :param o1: <np.int64: B>. Its points in the order by time.
    :return: (<np.int64: A + B> the order as indices into the points of both lidars, <np.int64: A + B> the groups: a new
              group where the time or the lidar changes).
    """
    n0, n1 = len(o0), len(o1)
    out = np.empty(n0 + n1, dtype=np.int64)
    groups = np.empty(n0 + n1, dtype=np.int64)
    i = 0
    j = 0
    g = -1
    last_t = 0.0
    last_l = -1
    for p in range(n0 + n1):
        if j >= n1 or (i < n0 and t0[o0[i]] <= t1[o1[j]]):
            t = t0[o0[i]]
            lidar = 0
            idx = o0[i]
            i += 1
        else:
            t = t1[o1[j]]
            lidar = 1
            idx = n0 + o1[j]
            j += 1
        if lidar != last_l or t != last_t:
            g += 1
            last_t = t
            last_l = lidar
        out[p] = idx
        groups[p] = g
    return out, groups


@njit(cache=True, nogil=True)
def gather_two(pts0, cells0, pts1, cells1, canon, num_lasers, base1, a, b, out, firing):
    """
    The points a to b - 1 of the output of two lidars: out[i] = the point canon[i] of both lidars (the first, then the
    second), and its firing (those of the second lidar after the base1 firings of the first).
    """
    n0 = len(cells0)
    for i in range(a, b):
        c = canon[i]
        if c < n0:
            for d in range(5):
                out[i, d] = pts0[c, d]
            firing[i] = cells0[c] // num_lasers
        else:
            c -= n0
            for d in range(5):
                out[i, d] = pts1[c, d]
            firing[i] = cells1[c] // num_lasers + base1


def real_cells(points: np.ndarray) -> np.ndarray:
    """
    Which cells of a nuScenes grid are real points: a placeholder is a cell closer than PLACEHOLDER_DISTANCE to the
    sensor position of its firing. The sensor positions are fitted to the grid. Both steps are compiled
    (kernels_encode.fit_origins() and placeholder_distance()).
    :param points: <np.float32: N, 5>. A grid with placeholders, 32 points per firing.
    :return: <bool: N>. True for a real point, False for a placeholder (all True if N is not a multiple of 32).
    """
    NUM_RINGS, PLACEHOLDER_DISTANCE = 32, 0.01
    from .direction import origins
    from .kernels_encode import fit_origins, placeholder_distance
    if len(points) % NUM_RINGS != 0:
        return np.ones(len(points), dtype=bool)
    num_firings = len(points) // NUM_RINGS
    grid = points[:, :3].reshape(num_firings, NUM_RINGS, 3).astype(np.float32)
    sensor = origins(fit_origins(grid), num_firings)
    distance = placeholder_distance(np.ascontiguousarray(grid), np.ascontiguousarray(sensor, dtype=np.float64))
    return distance >= PLACEHOLDER_DISTANCE


def from_grid(points: np.ndarray) -> np.ndarray:
    """
    The points of a nuScenes grid without its placeholders (see real_cells()).
    :param points: <np.float32: N, 5>. A grid with placeholders, 32 points per firing.
    :return: <np.float32: M, 5>. The points without the placeholders.
    """
    if len(points) % 32 != 0:
        return points
    return points[real_cells(points)]


def real_points(points: np.ndarray, num_lasers: int) -> np.ndarray:
    """
    The points of a grid with placeholders (nuScenes) that are returns: a placeholder is a point at the sensor position of
    its firing, which several lasers of the firing share.
    :param points: <np.float32: K * L, >= 3>. The grid, firing by firing.
    :param num_lasers: The number of lasers L.
    :return: <bool: K * L>. True for a return.
    """
    # A compiled loop over the pairs of lasers of every firing: it avoids the temporary array of K x L x L x 3 values
    # that a comparison of all pairs with numpy broadcasting needs.
    grid = np.ascontiguousarray(points[:, :3], dtype=np.float32).reshape(-1, num_lasers, 3)
    return _real_points(grid)


@njit(cache=True, nogil=True)
def _real_points(grid):
    """
    The loop of real_points(): a cell is a placeholder if another cell of its firing has the same x, y and z.
    :param grid: <np.float32: K, L, 3>. The grid.
    :return: <bool: K * L>. True for a return.
    """
    count, lasers = grid.shape[0], grid.shape[1]
    real = np.ones(count * lasers, dtype=np.bool_)
    for k in range(count):
        for a in range(lasers):
            for b in range(lasers):
                if a != b and grid[k, a, 0] == grid[k, b, 0] and grid[k, a, 1] == grid[k, b, 1] \
                        and grid[k, a, 2] == grid[k, b, 2]:
                    real[k * lasers + a] = False
                    break
    return real


def quantizer_of(setup: scan.SensorSetup, levels: int) -> scan.HistogramQuantizer:
    """
    The intensity quantizer of a lidar for a number of levels, made once. With MAX_LEVELS every value (0 to 255) is its
    own level (the quantizer of a flat histogram), else the levels are those of the histogram of the dataset.
    The quantizers are kept by the histogram, not by id(setup): an id can be reused by the setup of another lidar (a
    file with two models), which would then get the wrong quantizer.
    :param setup: The lidar.
    :param levels: The number of levels.
    :return: The quantizer.
    """
    histogram = np.ones(256) if levels >= MAX_LEVELS else np.asarray(setup.histogram, dtype=np.float64)
    key = (setup.name, histogram.tobytes(), levels)
    if key not in _QUANTIZERS:
        _QUANTIZERS[key] = scan.HistogramQuantizer(histogram, levels)
    return _QUANTIZERS[key]


def decoded_intensity(setup: scan.SensorSetup, levels: int, intensity: np.ndarray,
                      exact_from: Optional[int]) -> np.ndarray:
    """
    The intensity of the points as the decoder writes it when the encoder codes the levels of the quantizer (no
    intensity RDO): the value of the level, the exact value of a bright point, and at most the threshold - 1 for a
    candidate that is not bright (bright_intensity.py).
    :param setup: The lidar.
    :param levels: The number of levels.
    :param intensity: <N>. The original intensities.
    :param exact_from: The intensity from which a point is bright and coded exactly, None: never.
    :return: <np.float32: N>. The decoded intensities.
    """
    quantizer = quantizer_of(setup, levels)
    value = quantizer.values(quantizer.indices(intensity))
    if exact_from is None or levels >= MAX_LEVELS:
        return value
    v_t = bright.candidate_value(quantizer, int(exact_from))
    if setup.placeholders and v_t <= float(quantizer.value_of_index[0]):
        return value            # As SweepCoder._exact_streams(): no exact stream.
    original = np.clip(np.round(intensity), 0, 255)
    value = np.where(value >= v_t, np.minimum(value, exact_from - 1), value)
    return np.where(original >= exact_from, original, value).astype(np.float32)


def intensity_levels(setup: scan.SensorSetup, intensity: np.ndarray, exact_from: Optional[int] = None,
                     floor: int = 0) -> int:
    """
    The number of intensity levels of a sweep of one lidar: the levels of the configuration, doubled while the rank
    correlation of the decoded intensity is too small. With 8 and 16 levels the test is on the values of the levels
    only: below scan.MIN_RHO for 8 levels, below RULE_RHO for 16. From 32 levels on it is RULE_RHO on the intensity as
    the decoder writes it, with the exact bright returns (decoded_intensity()). With MAX_LEVELS the intensity is exact,
    so the requirement always holds.
    :param setup: The lidar.
    :param intensity: <N>. The original intensities of the points of the file (without placeholders).
    :param exact_from: The intensity from which a point is coded exactly, None: never.
    :param floor: The fewest levels (0: those of the configuration).
    :return: The number of levels: a power of two times the levels of the configuration, MAX_LEVELS at most.
    """
    levels = max(int(setup.intensity_levels), int(floor))
    while levels < MAX_LEVELS:
        if levels < 32:
            quantizer = quantizer_of(setup, levels)
            decoded, enough = quantizer.values(quantizer.indices(intensity)), scan.MIN_RHO if levels < 16 else RULE_RHO
        else:
            decoded, enough = decoded_intensity(setup, levels, intensity, exact_from), RULE_RHO
        if scan.spearman(intensity, decoded) >= enough:
            break
        levels *= 2
    return min(levels, MAX_LEVELS)


class SweepCoder(one_pass.OnePassCoder):
    """
    The core codec of Spindle for one lidar: OnePassCoder with the fast streams of one_pass.py (FastCoders: the low bits
    of a range residual read at once, the intensity of the cells with a point only, without a mixer) and all standard
    tricks (see STANDARD_TRICKS). Its decoder is the one-pass decoder of OnePassCoder (decode_pass()). It also returns
    the firing of every point in the grid (self.last_firing, the context of the extra channels), and with decode_cells()
    the points in the order of the cells (for MultiLidar). With the intensity RDO the encoder codes other levels with
    the same coder (RdoContextCoders).
    With the flag CHUNKS the geometry streams are coded in chunks and the order in pieces (laser_blocks.py). The threads
    decode the chunks side by side, each with decode_pass(), and put their points together.
    With the flag EXACT the exact intensity of the bright points follows the chunk table, a stream per chunk
    (bright_intensity.py). Every thread writes it into the points of its chunk.
    """

    def __init__(self, setup: scan.SensorSetup, tol: float, intensity_rdo: Optional[float] = None,
                 blocks: Optional[int] = None, threads: Optional[Threads] = None, sectors: Optional[int] = None,
                 exact_from: Optional[int] = None, min_levels: int = 0):
        """
        :param setup: The lidar and its fixed tables.
        :param tol: The maximum error of every point, in meters.
        :param intensity_rdo: None (off), or the rank correlation that the intensity RDO keeps, see SpindleCodec.
        :param blocks: The number of blocks of lasers the encoder uses (None: laser_blocks.layout()).
        :param sectors: The number of sectors (runs of firings) the encoder uses (None: laser_blocks.layout()).
        :param threads: The threads of the decoder (None: one).
        :param exact_from: The encoder: the intensity from which it is coded exactly (bright_intensity.py), None: never.
                           The decoder reads it from the payload.
        :param min_levels: The encoder: the fewest intensity levels (0: those of the configuration).
        """
        super().__init__(setup, tol, fast_format=True)
        self.exact_from = exact_from
        self.min_levels = min_levels
        self.last_tol = tol                       # The bound of the last decoded payload (read from its header).
        self.blocks = blocks
        self.chosen_sectors = sectors
        self.sectors = 1                      # StreamCoder: the prediction of the angles starts again per sector.
        self.threads = threads or Threads(1)
        if self.allowed != STANDARD_TRICKS or type(self.coders) is not one_pass.FastCoders:
            raise RuntimeError('{}: a standard trick is not available'.format(setup.name))
        if intensity_rdo is not None:
            self.coders = RdoContextCoders(self, intensity_rdo)
        self.last_firing = None
        self.last_rho = None                      # The rank correlation of the coded levels (with the intensity RDO).
        self._intensity = None
        self.reuse_streams = True                 # _in_blocks(): one chunk takes the streams of the whole sweep.
        self.choice_scope = None                  # The prefix of its choices (choices.py): its lidar in a file.

    def encode(self, points: np.ndarray, column: Optional[np.ndarray] = None, order: bool = True) -> bytes:
        """
        StreamCoder.encode() with the number of intensity levels chosen per sweep (intensity_levels()): the levels of
        the configuration, doubled while the rank correlation of the decoded intensity is too small. The levels are
        those of the histogram of the dataset, so a sweep that differs from it needs more of them: in a dark sweep of
        the side lidars of ZOD, three of four points have the intensity 0 or 1, which 32 levels do not tell apart. With
        MAX_LEVELS (256) every value has its own level, so the intensity is exact and the rule always holds.
        :param points: <np.float32: N, 5>. The sweep in the order of the file.
        :param column: <np.int64: N>. The firing of every point in an organized cloud, or None.
        :param order: Whether to code the order.
        :return: The payload.
        """
        with choices.scope(self.choice_scope):
            return self._encode(points, column, order)

    def _encode(self, points: np.ndarray, column: Optional[np.ndarray] = None, order: bool = True) -> bytes:
        """ See encode(). """
        setup = self.setup
        if column is not None and len(points):
            # The grid from the columns of the file holds one point per cell (firing, laser). A sweep with two points in
            # one cell does not have the layout of the configuration (a sweep of another lidar): the encoder stops here,
            # and SpindleCodec.encode() stores the sweep as it is.
            col = np.asarray(column, dtype=np.int64)
            laser = points[:, 4].astype(np.int64)
            cell = (col - col.min()) * (int(laser.max()) + 1) + laser
            shared = len(cell) - int(np.count_nonzero(np.bincount(cell)))
            if shared:
                raise ValueError('{}: {} points share a cell (column, laser) with another point; the sweep does not '
                                 'have the layout of the configuration (a sweep of another lidar: see '
                                 'LidarConfig.for_sweep())'.format(setup.name, shared))
        self._intensity = points[:, 3].astype(np.float64)
        # The rank correlation is that of the points of the file: with placeholders (nuScenes), the points that several
        # lasers of a firing share are left out (real_points()).
        real = real_points(points, setup.num_lasers) if setup.placeholders else slice(None)
        # The chunks: the sectors must be known before the angle corrections are quantized.
        self._layout = laser_blocks.layout(setup.num_lasers, int(real.sum()) if setup.placeholders else len(points))
        self.sectors = self.chosen_sectors or self._layout[1]
        levels = intensity_levels(setup, points[real, 3], self.exact_from, self.min_levels)
        self._set_levels(levels)
        if levels == setup.intensity_levels:
            return self._in_blocks(super().encode(points, column, order))
        self.setup = copy.copy(setup)
        self.setup.intensity_levels = levels
        try:
            return self._in_blocks(super().encode(points, column, order))
        finally:
            self.setup = setup

    def _in_blocks(self, payload: bytes) -> bytes:
        """
        The payload with its geometry streams in chunks (see laser_blocks.py): the five streams of the payload (gaps,
        range, elevation, azimuth, intensity) are replaced by the chunk table and the streams of every chunk, coded from
        the grids of the encoder.
        :param payload: The payload of OnePassCoder.encode() with the fast streams.
        :return: The payload with the flag CHUNKS.
        """
        header, blobs = unpack(payload, 18)
        grids = self.last_grids
        present = np.ones(grids['qr'].shape, dtype=bool) if self.setup.placeholders else grids['qr'] > 0
        bounds = laser_blocks.block_bounds(present, self.blocks or self._layout[0])
        sectors = coding.sector_of_firings(len(present), self.sectors)[0]
        if len(bounds) == 2 and len(sectors) == 2 and self.reuse_streams and blobs[5]:
            # One chunk, the whole grid (a nuScenes sweep): its streams are those of the whole sweep that
            # StreamCoder.encode() coded with the same coders from the same grids, so they are not coded again.
            streams = [list(blobs[4:9])]
        else:
            # The chunks are coded side by side on the threads (each on its own, the same bytes in any order).
            chunks = [(int(k0), int(k1), int(j0), int(j1))
                      for k0, k1 in zip(sectors[:-1], sectors[1:]) for j0, j1 in zip(bounds[:-1], bounds[1:])]
            streams = self.threads.map(lambda c: laser_blocks.encode_block(grids, c[2], c[3], self.num_bits, c[0], c[1]),
                                       chunks, [(c[1] - c[0]) * (c[3] - c[2]) for c in chunks])
        table = laser_blocks.write_blocks(sectors, bounds, streams)
        self.last_flags |= CHUNKS
        exact = self._exact_streams(grids, sectors, bounds)
        if exact is not None:
            self.last_flags |= EXACT
        sizes = [sum(len(row[s]) for row in streams) for s in range(laser_blocks.NUM_STREAMS)]
        self.last_sizes.update({'mask': sizes[0], 'range_mask': sizes[0] + sizes[1], 'elevation': sizes[2],
                                'azimuth': sizes[3], 'angles': sizes[2] + sizes[3],
                                'intensity': sizes[4] + (len(exact) if exact is not None else 0),
                                'intensity_exact': len(exact) if exact is not None else 0,
                                'chunks': len(table) - sum(sizes), 'blocks': len(bounds) - 1,
                                'sectors': len(sectors) - 1})
        return pack(blobs[:4] + [table] + ([exact] if exact is not None else []) + blobs[9:],
                    header[:17] + bytes([header[17] | CHUNKS | (EXACT if exact is not None else 0)]))

    def bright_cells(self, shape: tuple) -> Optional[np.ndarray]:
        """
        :param shape: The shape of the grid (K, L).
        :return: <np.int64: K, L> the rounded original intensity of every cell (0 to 255, -1 without a point), or None
                 without a threshold. A cell is bright if this is at least self.exact_from.
        """
        if self.exact_from is None:
            return None
        orig = np.full(shape[0] * shape[1], -1, dtype=np.int64)
        cell = np.asarray(self.last_firing, dtype=np.int64) * shape[1] + np.asarray(self.last_rows, dtype=np.int64)
        orig[cell] = np.clip(np.round(self._intensity), 0, 255).astype(np.int64)
        return orig.reshape(shape)

    def _exact_streams(self, grids: dict, sectors: np.ndarray, bounds: np.ndarray) -> Optional[bytes]:
        """
        The exact intensity of the bright points (bright_intensity.py), a stream per chunk.
        :param grids: The grids of the encoder (the levels as coded).
        :param sectors: The firings of the sectors.
        :param bounds: The rows of the blocks.
        :return: The blob, or None without a threshold (or where a placeholder could not be told from a candidate).
        """
        orig = self.bright_cells(grids['levels'].shape)
        if orig is None or self.levels >= MAX_LEVELS:
            return None         # No threshold, or every value has its own level: the intensity is exact already.
        threshold = int(self.exact_from)
        v_t = bright.candidate_value(self.quantizer, threshold)
        values = self.quantizer.value_of_index
        if self.setup.placeholders and v_t <= float(values[0]):
            return None         # The placeholders decode to the value of level 0: they would be candidates.
        qr = np.asarray(grids['qr'], dtype=np.int64)
        value = values[grids['levels']].astype(np.float64)
        is_bright = (orig >= threshold) & (qr > 0)
        if np.any(value[is_bright] < v_t):
            raise RuntimeError('{}: a bright point is not at a level of the threshold'.format(self.setup.name))
        chunks = [(k0, k1, j0, j1) for k0, k1 in zip(sectors[:-1], sectors[1:]) for j0, j1 in zip(bounds[:-1], bounds[1:])]
        streams = self.threads.map(lambda c: bright.encode_chunk(value[c[0]:c[1], c[2]:c[3]], qr[c[0]:c[1], c[2]:c[3]],
                                                                 orig[c[0]:c[1], c[2]:c[3]], threshold, v_t), chunks)
        return bright.write_streams(threshold, streams)

    def _encode_order(self, firing: np.ndarray, rows: np.ndarray, xyz_dec: Optional[np.ndarray] = None) -> bytes:
        """ scan.ScanCoder._encode_order() with the exceptions in pieces (laser_blocks.encode_positions()). """
        header, groups = b'', None
        if self.setup.order_mode == 'azimuth':
            az = np.unwrap(np.arctan2(xyz_dec[:, 1], xyz_dec[:, 0]))
            direction = 1 if np.median(np.diff(az)) >= 0 else -1
            start = int(direction * scan.azimuth_key(firing[:1], rows[:1], self.coded_model)[0])
            header = struct.pack('<bq', direction, start)
            canon = scan.azimuth_order(firing, rows, self.coded_model, direction, start)
        else:
            canon = scan.canonical_order(firing, rows, self.setup.order_key)
            if self.setup.order_mode == 'sequence':
                groups = scan.tie_groups((firing + self.setup.order_key[rows])[canon])
        return header + laser_blocks.encode_positions(canon, groups)

    def _order(self, order_blob: bytes, valid: np.ndarray, cells: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """ OnePassCoder._order() with the exceptions in pieces, decoded by the threads. """
        setup = self.setup
        if setup.placeholders:
            return np.arange(len(pts))
        groups = None
        if setup.order_mode == 'azimuth':
            direction, start = struct.unpack('<bq', order_blob[:9])
            order_blob = order_blob[9:]
            perm = scan.azimuth_order(cells // setup.num_lasers, cells % setup.num_lasers, self.coded_model, direction,
                                      start)
        else:
            perm, groups = self._canonical(valid, cells, None)
            if setup.order_mode != 'sequence':
                groups = None
        positions = laser_blocks.decode_positions(order_blob, len(cells), groups, self.threads)
        return perm if positions is None else laser_blocks.take(perm, positions, self.threads)

    def _canonical(self, valid: np.ndarray, firing: np.ndarray, rows: Optional[np.ndarray]) -> tuple:
        """
        ScanCoder._canonical() with the walks of the grid in pieces on the threads (laser_blocks.canonical()).
        :param valid: <K, L>. The cells with a point (bool or uint8).
        :param firing: <np.int64: M>. The firing of every point, or with rows None: the cell of every point.
        :param rows: <np.int64: M>. The row of every point, or None.
        """
        key = self.setup.order_key
        row_order = np.lexsort((np.arange(len(key)), key))
        if np.all((key >= 0) & (key < 1)):
            return laser_blocks.canonical(valid, row_order, np.asarray(key, dtype=np.float64), False, self.threads)
        if np.all(key == np.round(key / scan.LASER_LAYOUT_KEY) * scan.LASER_LAYOUT_KEY) and                 len(np.unique(key)) == len(key) and valid.shape[0] < scan.LASER_LAYOUT_KEY:
            return laser_blocks.canonical(valid, row_order, np.asarray(key, dtype=np.float64), True, self.threads)
        if rows is None:
            firing, rows = firing // self.setup.num_lasers, firing % self.setup.num_lasers
        return super()._canonical(valid.astype(bool), firing, rows)

    def _set_levels(self, levels: int) -> None:
        # As OnePassCoder._set_levels(), with the quantizers of quantizer_of().
        self.levels = levels
        self.quantizer = quantizer_of(self.setup, levels)
        self.num_bits = int(np.ceil(np.log2(levels)))

    def _pass(self, payload: bytes, canonical: bool) -> tuple:
        """
        The one-pass decode of a payload (decode_pass()) and the fallback points.
        :param payload: The payload of StreamCoder.encode().
        :param canonical: Whether the pass may write the canonical order of the lidar (else the order of the cells).
        :return: (<np.float32: M, 5> the points, <np.int64: M> their cells, <np.int64> the order of ORDER_LASERS
                  (None: the points are in this order), <np.uint8: K, L> the cells with a return, whether the pass
                  wrote the order, the order stream).
        """
        p3 = one_pass
        setup = self.setup
        num_lasers = setup.num_lasers
        self._clock = time.perf_counter()
        header, blobs = unpack(payload, 18)
        tol, num_firings, share, levels, flags = struct.unpack('<dIfBB', header)
        if not flags & p3.FAST_FORMAT:
            raise ValueError('A payload without the fast streams is not Spindle')
        self.last_flags = int(flags)
        self.last_tol = float(tol)
        self._set_levels(levels or MAX_LEVELS)       # The byte of the header holds 256 levels as 0.
        b_r, b_t = direction.split_budget(tol, float(np.float32(share)))
        coef = np.frombuffer(blobs[0], dtype=np.float32).reshape(3, 3).astype(np.float64)
        model = scan.model_from_bytes(blobs[1:4], num_firings, setup.laser_tables)
        tilt0, tilt1 = float(model.tilt[0]), float(model.tilt[1])
        self.coded_model = model          # For the order by the coded azimuth (_order()).
        origin = direction.origins(coef, num_firings) if coef.any() else np.zeros((num_firings, 3))
        gap = bool(flags & coding.GAP_MASK)
        if flags & CHUNKS:
            sectors, bounds, streams = laser_blocks.read_blocks(blobs[4])
            rest = blobs[5:]
        else:
            sectors, bounds = np.array([0, num_firings], dtype=np.int64), np.array([0, num_lasers], dtype=np.int64)
            streams, rest = [blobs[4:9]], blobs[9:]
        exact = None
        if flags & EXACT:
            # The exact intensity of the bright points, a stream per chunk (bright_intensity.py).
            threshold, exact = bright.read_streams(rest[0], len(streams))
            v_t = bright.candidate_value(self.quantizer, threshold)
            rest = rest[1:]
        num_blocks = len(bounds) - 1
        order_blob = rest[-1]
        simple = canonical and self.order >= 0 and order_blob[:1] == b'\x00'
        order = self.order if simple else p3.ORDER_CELLS
        q_offset, q_elev = model.q_offset.astype(np.int64), model.q_elev.astype(np.int64)
        q_firing = model.q_firing.astype(np.int64)
        level_values = self.quantizer.value_of_index.astype(np.float32)
        has_tilt_wave = bool(tilt0 != 0 or tilt1 != 0 or self.wave.any())
        one = len(streams) == 1

        def block(c):
            # A chunk is decoded like a sweep of a lidar with its firings and rows only (the whole sweep if there is
            # one chunk).
            k0, k1 = int(sectors[c // num_blocks]), int(sectors[c // num_blocks + 1])
            j0, j1 = int(bounds[c % num_blocks]), int(bounds[c % num_blocks + 1])
            rows = j1 - j0
            s = streams[c]
            if gap:
                mask = p3.decode_gaps(p3._padded(s[0]), k1 - k0, rows, j0, num_lasers)
            else:
                mask = np.zeros((1, 1), dtype=np.uint8)
            # The laser groups of the contexts are those of the rows in the lidar (the arguments after the order).
            groups = () if one else (j0, num_lasers)
            out = p3.decode_pass(
                k1 - k0, rows, gap, mask, bool(flags & coding.BEST_OF), bool(flags & coding.PREDICT_EL),
                bool(flags & coding.PREDICT_AZ), setup.placeholders, p3._padded(s[1]), p3._padded(s[2]), p3._padded(s[3]),
                p3._padded(s[4]), self.num_bits, scan.LEARNING_SHIFT, level_values, self.ring[j0:j1],
                q_firing[k0:k1], float(model.firing_offset), q_offset[j0:j1], q_elev[j0:j1], tilt0, tilt1,
                self.wave[j0:j1], has_tilt_wave, origin[k0:k1], self.offsets[j0:j1], b_r, b_t,
                order if one else p3.ORDER_CELLS, self.row_order if one else np.arange(rows, dtype=np.int64), True,
                *groups)
            if exact is not None:
                bright.decode_chunk(out[0], out[1], rows, exact[c], threshold, v_t)
            if merge:
                # The first step of the merge in the thread of the chunk: its points per firing, its cells with a return.
                laser_blocks.chunk_firings(out[1], out[3], valid_all, k0, j0, counts[c % num_blocks])
            return out
        merge = not one and order != p3.ORDER_LASERS
        if merge:
            counts = np.zeros((num_blocks, num_firings), dtype=np.int64)
            valid_all = np.empty((num_firings, num_lasers), dtype=np.uint8)
        parts = self.threads.map(block, list(range(len(streams))), [len(s[1]) + len(s[4]) for s in streams])
        if one:
            pts, cells, perm, valid = parts[0]
        elif merge:
            pts, cells, perm, valid = laser_blocks.merge_chunks(parts, sectors, bounds, num_lasers, setup.placeholders, order,
                                                          self.row_order, self.threads, counts, valid_all)
        else:
            pts, cells, perm, valid = laser_blocks.merge_blocks(parts, sectors, bounds, num_firings, num_lasers,
                                                          setup.placeholders, order, self.row_order, self.threads)
        blobs = rest
        idx = packing.decode_ints(blobs[0])
        if len(idx) > 0:
            where = np.full(num_firings * num_lasers, -1, dtype=np.int64)
            where[cells] = np.arange(len(cells))
            pts[where[idx], :3] = packing.decode_ints(blobs[1]).reshape(-1, 3) * tol
        return pts, cells, perm, valid, simple, order_blob

    def decode(self, payload: bytes) -> np.ndarray:
        """
        :param payload: The payload of StreamCoder.encode().
        :return: <np.float32: N, 5>. The points in the order of the file. The firings are in self.last_firing.
        """
        pts, cells, perm, valid, simple, order_blob = self._pass(payload, True)
        firing = cells // self.setup.num_lasers
        if not simple:
            perm = self._order(order_blob, valid, cells, pts)
            pts, firing = laser_blocks.take(pts, perm, self.threads), laser_blocks.take(firing, perm, self.threads)
        elif self.order == one_pass.ORDER_LASERS and perm is not None:       # (None: the blocks wrote this order.)
            pts, firing = laser_blocks.take(pts, perm, self.threads), laser_blocks.take(firing, perm, self.threads)
        self.last_firing = np.asarray(firing, dtype=np.int64)
        return pts

    def decode_cells(self, payload: bytes) -> tuple:
        """
        Decode the points of a payload without its order (MultiLidar codes the order of all lidars together).
        :param payload: The payload of StreamCoder.encode(order=False).
        :return: (<np.float32: M, 5> the points in the order of the cells, <np.int64: M> their cells,
                  <bool: K, L> the cells with a return).
        """
        pts, cells, _, valid, _, _ = self._pass(payload, False)
        return pts, cells, valid.astype(bool)


class RdoContextCoders(one_pass.FastCoders):
    """
    The coders of Spindle with the intensity RDO in the encoder (intensity_rdo.py): before the levels are coded, the
    encoder may move a level by one where that is cheaper, as long as the rank correlation of the sweep stays at the
    target. The coder itself, and so the payload and the decoder, are those of FastCoders.
    """

    def __init__(self, codec: 'SweepCoder', target: float):
        """
        :param codec: The codec that codes with these coders. Its encoder has set the cells of the points and the
                      quantizer when the intensity is coded.
        :param target: The rank correlation to keep.
        """
        self.codec = codec
        self.target = target

    def code_intensity(self, levels: np.ndarray, qr: np.ndarray, num_bits: int, decode: bool, state, buf) -> None:
        if not decode:
            self._rdo(levels, qr, num_bits)
        super().code_intensity(levels, qr, num_bits, decode, state, buf)

    def intensity_bytes(self, levels: np.ndarray, qr: np.ndarray, num_bits: int) -> bytes:
        """ The stream of code_intensity() when encoding, with the faster coder: the same bytes. """
        self._rdo(levels, qr, num_bits)
        return super().intensity_bytes(levels, qr, num_bits)

    def _rdo(self, levels: np.ndarray, qr: np.ndarray, num_bits: int) -> None:
        """ The intensity RDO of the encoder: moves the levels in place (see the class docstring). """
        if self.codec.levels >= MAX_LEVELS:
            self.codec.last_rho = 1.0         # Every value has its own level: the intensity stays exact, no RDO.
        else:
            from . import intensity_rdo as intensity_rdo
            codec = self.codec
            num_lasers = codec.setup.num_lasers
            cell = np.asarray(codec.last_firing) * num_lasers + np.asarray(codec.last_rows)
            intensity = np.zeros(levels.size)
            intensity[cell] = codec._intensity
            present = qr > 0
            orig = codec.bright_cells(levels.shape)
            fixed = None if orig is None else present & (orig >= int(codec.exact_from))
            chosen, codec.last_rho = intensity_rdo.intensity_rdo(
                levels, qr, intensity.reshape(levels.shape), present, int(codec.levels), num_bits, self.target, fixed,
                codec.threads)
            levels[...] = chosen


class MultiLidar(scan.MultiLidarCoder):
    """
    scan.MultiLidarCoder (a file with several lidars of one model, merged by their firing times) with the core codec of
    Spindle (SweepCoder) for every lidar: the same standard tricks and the same one-pass decoder as a single lidar. The
    encoder is that of MultiLidarCoder. The decoder is that of MultiLidarCoder.decode() with SweepCoder.decode_cells()
    for every lidar.
    """

    def __init__(self, setup: scan.SensorSetup, tol: float, lidars: List[tuple], intensity_rdo: Optional[float] = None,
                 blocks: Optional[int] = None, threads: Optional[Threads] = None, sectors: Optional[int] = None,
                 exact_from: Optional[int] = None, min_levels: int = 0):
        """
        :param setup: The setup of the lidar model.
        :param tol: The maximum error of every point, in meters.
        :param lidars: The pose of every lidar in the frame of the file, as (rotation, translation).
        :param intensity_rdo: None (off), or the rank correlation that the intensity RDO keeps, see SpindleCodec.
        :param blocks: The number of blocks of lasers the encoder uses (None: laser_blocks.layout()).
        :param threads: The threads of the decoder (None: one). The lidars are decoded side by side.
        :param sectors: The number of sectors the encoder uses (None: laser_blocks.layout()).
        :param exact_from: The encoder: the intensity from which it is coded exactly (bright_intensity.py), None: never.
        :param min_levels: The encoder: the fewest intensity levels (0: those of the configuration).
        """
        super().__init__(setup, tol, lidars)
        self.intensity_rdo = intensity_rdo
        self.exact_from = exact_from
        self.min_levels = min_levels
        self.last_tol = tol                       # The bound of the last decoded payload (read from its header).
        self.blocks = blocks
        self.sectors = sectors
        self.threads = threads or Threads(1)
        self.last_flags: List[int] = []
        self.last_firing: Optional[np.ndarray] = None

    def encode(self, points: np.ndarray) -> bytes:
        made = []

        def make(setup, tol):
            made.append(SweepCoder(setup, tol, self.intensity_rdo, self.blocks, self.threads, self.sectors,
                                    self.exact_from, self.min_levels))
            made[-1].choice_scope = 'lidar{}'.format(len(made) - 1)     # Its own choices (choices.py).
            return made[-1]
        saved = scan.ScanCoder, scan.encode_positions
        try:
            # The encoder of MultiLidarCoder with the core codec of Spindle and the order in pieces.
            scan.ScanCoder, scan.encode_positions = make, laser_blocks.encode_positions
            payload = super().encode(points)
        finally:
            scan.ScanCoder, scan.encode_positions = saved
        self.last_flags = [int(c.last_flags) for c in made]
        return payload

    def _decode_lidars(self, blobs: List[bytes], side: Optional[list] = None) -> list:
        """
        Decode the lidars of a file side by side, each in the order of its cells and in the frame of the file.
        :param blobs: The core payload of every lidar.
        :param side: For the merge of decode() (two lidars): the phase of every lidar and the stream of the firings
                     ahead of every lidar but the first. Each lidar finds its firing times and its order by time in its
                     thread.
        :return: Per lidar (<np.float32: M, 5> the points, <np.int64: M> their cells, <bool: K, L> the cells with a
                 return, its flags, and with side: <np.float64: M> the time of every point, <np.int64: M> the order of
                 its points by (time, row)). The values of the points are those of the transform in float64, rounded to
                 float32 once.
        """
        num_lasers = self.setup.num_lasers
        key = np.asarray(self.setup.order_key, dtype=np.float64)
        row_order = np.lexsort((np.arange(num_lasers), key))

        def one(i):
            codec = SweepCoder(self.setup, self.tol, threads=self.threads)
            pts, cells, valid = codec.decode_cells(blobs[i])
            self.last_tol = codec.last_tol        # The same for every lidar of the file.
            rot, trans = self.lidars[i]
            out = np.empty((len(pts), 5), dtype=np.float32)
            count, rows = np.empty(len(pts), dtype=np.int64), np.empty(len(pts), dtype=np.int64)
            to_file(pts, cells, np.ascontiguousarray(rot, dtype=np.float64),
                    np.ascontiguousarray(trans, dtype=np.float64).reshape(3), i * num_lasers, num_lasers, out, count,
                    rows)
            if side is None:
                return out, cells, valid, codec.last_flags
            # The firings ahead of every firing (with points) of this lidar, its firing times and its order by time.
            phases, streams = side
            num = int(count[-1]) + 1 if len(count) else 1
            ahead = np.zeros(num, dtype=np.int64)
            if i > 0:
                ahead[1:] = np.cumsum(decode_ints_ctx(streams[i - 1], np.zeros(num - 1, dtype=np.int64), 1))
            times = firing_times(count, ahead, rows, key, float(phases[i]))
            order = None
            if np.all((key >= 0) & (key < 1)):
                order = laser_blocks.canonical(valid, row_order, key, False, self.threads)[0]
                if not np.all(np.diff(ahead) >= 0):
                    order = self._fast_lidar_order(count, ahead, order)
            if order is None:
                order = self._lidar_order(count, ahead, rows)
            return out, cells, valid, codec.last_flags, times, order
        return self.threads.together([lambda i=i: one(i) for i in range(len(self.lidars))])

    def _fast_lidar_order(self, counts: np.ndarray, ahead: np.ndarray, order: np.ndarray) -> Optional[np.ndarray]:
        """
        MultiLidarCoder._lidar_order() (the order of the points of a lidar by time, then row) without a sort of the
        points: if the firing times count + ahead[count] of its firings differ, the firings are sorted by their time
        and the points of every firing keep their order by (key, row) (order, the canonical order of the lidar), else
        None.
        """
        num = len(ahead)
        firing_time = np.arange(num) + ahead
        by_time = np.argsort(firing_time, kind='stable')
        if np.any(np.diff(firing_time[by_time]) == 0):
            return None
        return firings_in_order(counts, order, by_time)

    def decode(self, payload: bytes) -> np.ndarray:
        """
        :param payload: The payload of encode().
        :return: <np.float32: N, 5>. The file in its order and frame. The firing of every point (numbered over all
                 lidars: lidar i starts after the firings of the lidars before it) is in self.last_firing.
        """
        _, blobs = unpack(payload)
        num_lasers = self.setup.num_lasers
        count = len(self.lidars)
        if count != 2:
            return self._decode_many(blobs)
        side = blobs[-1]
        phases = np.array([0.0] + list(struct.unpack('<{}f'.format(count - 1), side[:4 * (count - 1)])),
                          dtype=np.float32)
        offset = 4 * (count - 1)
        streams = []
        for i in range(1, count):
            (size,) = struct.unpack('<I', side[offset:offset + 4])
            streams.append(side[offset + 4:offset + 4 + size])
            offset += 4 + size
        (pts0, cells0, valid0, flags0, t0, o0), (pts1, cells1, _, flags1, t1, o1) = \
            self._decode_lidars(blobs, (phases, streams))
        self.last_flags = [flags0, flags1]
        canon, groups = merge_sorted(t0, o0, t1, o1)
        positions = laser_blocks.decode_positions(side[offset:], len(canon), groups, self.threads)
        if positions is not None:
            canon = laser_blocks.take(canon, positions, self.threads)   # Ordering by canon, then by positions.
        out = np.empty((len(canon), 5), dtype=np.float32)
        firing = np.empty(len(canon), dtype=np.int64)
        pieces = self.threads.pieces(len(canon), 16384)
        cuts = (np.arange(pieces + 1) * len(canon)) // pieces
        self.threads.map(lambda p: gather_two(pts0, cells0, pts1, cells1, canon, num_lasers, valid0.shape[0],
                                              int(cuts[p]), int(cuts[p + 1]), out, firing), list(range(pieces)))
        self.last_firing = firing
        return out

    def _decode_many(self, blobs: List[bytes]) -> np.ndarray:
        """ decode() for a file with more than two lidars: the merge of MultiLidarCoder (all points sorted). """
        num_lasers = self.setup.num_lasers
        count = len(self.lidars)
        side = blobs[-1]
        phases = np.array([0.0] + list(struct.unpack('<{}f'.format(count - 1), side[:4 * (count - 1)])),
                          dtype=np.float32)
        offset = 4 * (count - 1)
        points, counts, rows, firings = [], [], [], []
        base = 0
        self.last_flags = []
        for pts, cells, valid, flags in self._decode_lidars(blobs):
            self.last_flags.append(flags)
            firing = cells // num_lasers
            counts.append(np.cumsum(np.r_[0, np.diff(firing) != 0]).astype(np.int64))
            rows.append(cells % num_lasers)
            points.append(pts)
            firings.append(firing + base)
            base += valid.shape[0]
        ahead = [np.zeros(int(counts[0].max()) + 1, dtype=np.int64)]
        for i in range(1, count):
            (size,) = struct.unpack('<I', side[offset:offset + 4])
            num = int(counts[i].max()) + 1
            diffs = decode_ints_ctx(side[offset + 4:offset + 4 + size], np.zeros(num - 1, dtype=np.int64), 1)
            ahead.append(np.r_[0, np.cumsum(diffs)].astype(np.int64))
            offset += 4 + size
        canon, groups = self._merge(counts, rows, phases, ahead)
        positions = laser_blocks.decode_positions(side[offset:], len(canon), groups, self.threads)
        if positions is not None:
            canon = canon[positions]
        self.last_firing = np.concatenate(firings)[canon].astype(np.int64)
        return np.concatenate(points)[canon]

    def encode_cells(self, points: np.ndarray) -> tuple:
        """
        The lidars of the file without the order (TIME_ORDER, the order follows from the times): every lidar in its own
        frame, as in encode().
        :param points: <np.float32: N, 5>. The file: x, y, z in its frame, intensity, laser index (0 to 2 L - 1).
        :return: (the payload, <np.int64: N> the index in the file of every point in the order of decode_cells()).
        """
        num_lasers = self.setup.num_lasers
        lidar_of = points[:, 4].astype(np.int64) // num_lasers
        payloads, index = [], []
        self.last_sizes, self.last_flags = {}, []
        saved = choices.current()

        def one(i: int) -> tuple:
            # A lidar in its own frame, coded by its own coder (the lidars side by side on the threads).
            rot, trans = self.lidars[i]
            m = np.flatnonzero(lidar_of == i)
            local = points[m].copy()
            local[:, :3] = ((points[m, :3].astype(np.float64) - trans) @ rot).astype(np.float32)
            local[:, 4] = points[m, 4] - i * num_lasers
            codec = SweepCoder(self.setup, self.tol, self.intensity_rdo, self.blocks, self.threads, self.sectors,
                                self.exact_from, self.min_levels)
            # Its own choices (choices.py): this core belongs to the payload with the order from the times only.
            codec.choice_scope = 'time_order/lidar{}'.format(i)
            with choices.inherit(saved):
                return m, codec, codec.encode(local, order=False)
        for m, codec, payload in self.threads.map(one, list(range(len(self.lidars)))):
            payloads.append(payload)
            cell = np.asarray(codec.last_firing, dtype=np.int64) * num_lasers + np.asarray(codec.last_rows)
            index.append(m[np.argsort(cell, kind='stable')])
            self.last_flags.append(int(codec.last_flags))
            for k, v in codec.last_sizes.items():
                self.last_sizes[k] = self.last_sizes.get(k, 0) + v
        payload = pack(payloads)
        self.last_sizes['container'] = self.last_sizes.get('container', 0) + len(payload) - sum(map(len, payloads))
        return payload, np.concatenate(index)

    def decode_cells(self, payload: bytes) -> tuple:
        """
        The inverse of encode_cells().
        :return: (<np.float32: N, 5> the points of every lidar in the order of its cells, lidar after lidar, in the frame
                  of the file, <np.int64: N> the firing of every point, numbered over all lidars as in decode()).
        """
        _, blobs = unpack(payload)
        num_lasers = self.setup.num_lasers
        decoded = self._decode_lidars(blobs)
        self.last_flags = [d[3] for d in decoded]
        points = np.concatenate([d[0] for d in decoded]) if len(decoded) > 1 else decoded[0][0]
        firing = np.empty(len(points), dtype=np.int64)
        start, base = 0, 0
        for _, cells, valid, _ in decoded:
            end = start + len(cells)
            np.floor_divide(cells, num_lasers, out=firing[start:end])
            firing[start:end] += base
            start, base = end, base + valid.shape[0]
        return points, firing


def rotation_of(rotvec: np.ndarray) -> np.ndarray:
    """ The rotation matrix of a rotation vector (the formula of Rodrigues). """
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3)
    kx, ky, kz = np.asarray(rotvec, dtype=np.float64) / theta
    k = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    return np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * (k @ k)


def poses_to_bytes(poses: List[tuple]) -> bytes:
    """ The poses of the lidars as 6 float32 each: the rotation vector and the translation. """
    from scipy.spatial.transform import Rotation
    values = [np.r_[Rotation.from_matrix(np.asarray(rot)).as_rotvec(), np.asarray(trans)] for rot, trans in poses]
    return np.array(values, dtype=np.float32).tobytes()


def poses_from_bytes(blob: bytes) -> List[tuple]:
    """ The inverse of poses_to_bytes(). """
    values = np.frombuffer(blob, dtype=np.float32).reshape(-1, 6).astype(np.float64)
    return [(rotation_of(v[:3]), v[3:].copy()) for v in values]


def repeat_firings(points: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """
    Write every firing twice: the points of the firing, then the same points again.
    :param points: <np.float32: M, 5>. The points, firing by firing.
    :param lens: <np.int64: F>. The number of points of every firing.
    :return: <np.float32: 2 M, 5>. The points of the file.
    """
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    block = np.repeat(np.arange(len(lens)), lens)
    pos = np.arange(len(points)) + starts[block]          # Where the first copy goes: after all earlier copies.
    out = np.empty((2 * len(points), points.shape[1]), dtype=points.dtype)
    out[pos] = points
    out[pos + lens[block]] = points
    return out


def dump_value(value) -> bytes:
    """
    An extra channel, or a dictionary of them, as bytes (for a plain sweep): arrays as numpy stores them, lossless.
    :param value: An array, or a dictionary of values.
    :return: The bytes, read by load_value().
    """
    if isinstance(value, dict):
        return b'D' + pack([json.dumps(list(value)).encode()] + [dump_value(v) for v in value.values()])
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(value), allow_pickle=False)
    return b'A' + buffer.getvalue()


def extra_values_of(values: np.ndarray) -> np.ndarray:
    """ Values as the smallest integer type that holds them if they are integers, else as they are (lossless). """
    v = np.asarray(values)
    if len(v) and np.all(np.isfinite(v)) and np.all(v == np.round(v)):
        lo, hi = v.min(), v.max()
        for t in (np.uint8, np.int16, np.int32):
            if np.iinfo(t).min <= lo and hi <= np.iinfo(t).max:
                return v.astype(t)
    return v


def load_value(blob: bytes):
    """ The inverse of dump_value(). """
    if blob[:1] == b'D':
        _, blobs = unpack(blob[1:])
        return {name: load_value(b) for name, b in zip(json.loads(blobs[0].decode()), blobs[1:])}
    return np.load(io.BytesIO(blob[1:]), allow_pickle=False)


def copy_config(config: LidarConfig, **changes) -> LidarConfig:
    """ A copy of a configuration with some top-level values changed. """
    data = copy.deepcopy(config.data)
    data.update(changes)
    return LidarConfig(data)
