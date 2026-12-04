# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The command line of Spindle.

    spindle lidars                                            # The lidars with a tested configuration.
    spindle encode <lidar> <sweep> [-o out.spdl] [--bound 0.02] [--root <folder of the dataset>]
    spindle decode <file.spdl> [-o out.npy]                   # The points x, y, z, intensity, laser as a npy file.
    spindle plot <lidar> <sweep> [-o out.png] [--bound 0.02] [--root <folder of the dataset>]
    spindle fit <folders, files or glob patterns of the sweeps> --name <name>   # A configuration for a new lidar.

<lidar> is the name of a shipped configuration or the path of a configuration file. 'python -m spindle_lidar' works
as well as 'spindle'.
"""

import argparse
import os
import sys
import time

import numpy as np

from . import api


def _read(args) -> tuple:
    """ Read the sweep of the arguments with the reader of its configuration. """
    config = api.load_config(args.lidar)
    sweep = api.read_sweep(config, args.sweep, args.root)
    if sweep is None:
        sys.exit('Cannot read {}'.format(args.sweep))
    return config, sweep


def _encode(args) -> None:
    config, sweep = _read(args)
    start = time.perf_counter()
    data = api.encode(config, sweep, args.bound)
    seconds = time.perf_counter() - start
    out = args.out or os.path.splitext(os.path.basename(args.sweep.split('#')[0]))[0] + '.spdl'
    with open(out, 'wb') as f:
        f.write(data)
    count = len(sweep.get('original', sweep['points']))
    print('Wrote {}: {} points, {} bytes, {:.2f} bits per point, encoded in {:.2f} s'.format(
        out, count, len(data), 8 * len(data) / count, seconds))


def _decode(args) -> None:
    with open(args.file, 'rb') as f:
        data = f.read()
    start = time.perf_counter()
    out = api.decode(data, args.config)
    seconds = time.perf_counter() - start
    path = args.out or os.path.splitext(args.file)[0] + '.npy'
    np.save(path, out['points'])
    print('Wrote {}: {} points of {} within {} m, decoded in {:.3f} s'.format(
        path, len(out['points']), out['lidar'], out['bound'], seconds))
    if out['extra']:
        print('Other channels: {} (in the payload, see api.decode())'.format(', '.join(sorted(out['extra']))))


def _plot(args) -> None:
    from .plot import plot_sweep
    config, sweep = _read(args)
    data = api.encode(config, sweep, args.bound)
    decoded = api.decode(data)['points']
    original = sweep.get('original', sweep['points'])
    plot_sweep(original, decoded, args.bound, 8 * len(data) / len(original), config.name, args.out)
    if args.out:
        print('Wrote {}'.format(args.out))


def main() -> None:
    """ Run the command line (see the module docstring). """
    if len(sys.argv) > 1 and sys.argv[1] == 'fit':
        from . import fit
        sys.argv = ['spindle fit'] + sys.argv[2:]
        fit.main()
        return
    parser = argparse.ArgumentParser(prog='spindle', description='Spindle, a lidar codec for spinning lidars.')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('lidars', help='List the lidars with a tested configuration.')
    commands.add_parser('fit', help='Make a configuration for a new lidar (see spindle fit --help).')
    for name, text in (('encode', 'Encode a sweep into a Spindle file.'),
                       ('plot', 'Plot a sweep before and after coding.')):
        sub = commands.add_parser(name, help=text)
        sub.add_argument('lidar', help='The name of a configuration (see spindle lidars) or a configuration file.')
        sub.add_argument('sweep', help='The sweep: a file of the dataset (Waymo: <segment file>#<frame>).')
        sub.add_argument('--bound', type=float, default=0.02, help='The largest error of every point in meters.')
        sub.add_argument('--root', default=None, help='The folder of the dataset, if the reader needs it.')
        sub.add_argument('-o', '--out', default=None, help='The output file.')
    sub = commands.add_parser('decode', help='Decode a Spindle file into a npy file.')
    sub.add_argument('file', help='The Spindle file.')
    sub.add_argument('--config', default=None, help='The configuration file, if it is not a shipped one.')
    sub.add_argument('-o', '--out', default=None, help='The output file.')
    args = parser.parse_args()
    if args.command == 'lidars':
        for name in api.lidars():
            print('{:24s} {}'.format(name, api.load_config(name).get('lidar', '')))
    else:
        {'encode': _encode, 'decode': _decode, 'plot': _plot}[args.command](args)


if __name__ == '__main__':
    main()
