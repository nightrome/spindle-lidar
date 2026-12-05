# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
Reproduce the bits per point of the paper at 2 cm: code the sweeps that the paper measured and count the bytes of the
payload, as the paper does (without the small header of a Spindle file).

    python tools/reproduce_paper.py --lidar kitti_hdl64e --root /data/kitti/dataset/sequences
    python tools/reproduce_paper.py --max-sweeps 20        # The folders from SPINDLE_DATA_<CONFIGURATION>.

The sweeps are in paper_sweeps.json.gz: for every lidar 1,000 sweeps drawn at random and spread evenly over the
sequences of the dataset, and for nuScenes all 6,008 keyframes of its test split. For every sweep the file also holds
the payload size and the number of points that the paper measured, so each sweep is compared on its own. The folder of
a dataset is the one in the table of lidars of the README.

Our copy of ZOD shows its files by short names (their real names hold the time, with ':'), so the paper took the first
of these in each frame. The order of short names is not stable: the script codes the first file of each frame as it
is listed on your machine, which can be another sweep of the same frame than in the paper.
"""

import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from spindle_lidar import api, codec  # noqa: E402

BOUND = 0.02


def code_sweep(name: str, path: str, root: str) -> tuple:
    """
    Read and code one sweep as the paper did.
    :param name: The name of the configuration.
    :param path: The sweep (a path, with '#' and a member or frame for some datasets).
    :param root: The folder of the dataset.
    :return: (the payload size in bytes, the number of points), or (None, None) if the sweep cannot be read.
    """
    config = api.load_config(name)
    sweep = api.read_sweep(config, path, root)
    if sweep is None:
        return None, None
    payload = codec.SpindleCodec(config, BOUND, sweep.get('lidars')).encode(sweep['points'], sweep.get('column'),
                                                                            sweep.get('extra'))
    return len(payload), len(sweep.get('original', sweep['points']))


def full_path(root: str, sweep: str) -> str:
    """ The path of a listed sweep: the part before '#' is relative to the folder of the dataset. """
    head, sep, tail = sweep.partition('#')
    return os.path.join(root, head) + sep + tail


def reproduce(name: str, entry: dict, root: str, max_sweeps: int, workers: int) -> None:
    """
    Code the listed sweeps of one lidar and print the result next to the number of the paper.
    :param name: The name of the configuration.
    :param entry: The entry of the lidar in paper_sweeps.json.gz.
    :param root: The folder of the dataset.
    :param max_sweeps: Code only the first this many sweeps (0: all).
    :param workers: The number of processes.
    """
    sweeps = entry['sweeps'][:max_sweeps] if max_sweeps else entry['sweeps']
    start = time.time()
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(code_sweep, [name] * len(sweeps), [full_path(root, s) for s in sweeps],
                                [root] * len(sweeps)))
    read = [(b, p) for b, p in results if b is not None]
    if not read:
        print('{}: no sweep could be read in {}'.format(name, root))
        return
    bits = 8 * sum(b for b, _ in read) / sum(p for _, p in read)
    text = '{}: {} of {} sweeps, {:.2f} bits per point'.format(name, len(read), len(entry['sweeps']), bits)
    if 'payload_bytes' in entry:
        same = sum(1 for (b, p), pb, pp in zip(results, entry['payload_bytes'], entry['points']) if (b, p) == (pb, pp))
        paper = 8 * sum(entry['payload_bytes'][:len(sweeps)]) / sum(entry['points'][:len(sweeps)])
        text += ' (paper on these sweeps {:.2f}, {} sweeps with the same bytes)'.format(paper, same)
    if len(read) == len(entry['sweeps']):
        text += ', paper {:.2f}'.format(entry['paper_bpp'])
    print(text + ' [{:.0f} s]'.format(time.time() - start), flush=True)


def main() -> None:
    """ Reproduce the numbers of the paper (see the module docstring). """
    parser = argparse.ArgumentParser(description='Reproduce the bits per point of the paper at 2 cm.')
    parser.add_argument('--lidar', default=None, help='One configuration (default: every lidar with a folder).')
    parser.add_argument('--root', default=None, help='The folder of its dataset (default: SPINDLE_DATA_<LIDAR>).')
    parser.add_argument('--max-sweeps', type=int, default=0, help='Code only the first this many sweeps per lidar.')
    parser.add_argument('--workers', type=int, default=os.cpu_count(), help='The number of processes.')
    args = parser.parse_args()
    with gzip.open(os.path.join(HERE, 'paper_sweeps.json.gz'), 'rt', encoding='utf-8') as f:
        lists = json.load(f)
    names = [args.lidar] if args.lidar else list(lists)
    if args.lidar and args.lidar not in lists:
        sys.exit('Error: the paper has no number for {} (lidars: {})'.format(args.lidar, ', '.join(lists)))
    for name in names:
        root = args.root if args.lidar and args.root else os.environ.get('SPINDLE_DATA_' + name.upper())
        if not root:
            print('{}: left out, set SPINDLE_DATA_{} or --root ({})'.format(name, name.upper(), lists[name]['folder']))
            continue
        reproduce(name, lists[name], root, args.max_sweeps, args.workers)


if __name__ == '__main__':
    main()
