# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
The figures of the README, made from real sweeps of the datasets. It needs matplotlib.

    python -m spindle_lidar.figures --out docs/figures

The folder of every dataset comes from the environment variable SPINDLE_DATA_<CONFIGURATION> (as in the tests, e.g.
SPINDLE_DATA_KITTI_HDL64E=/data/kitti/dataset/sequences). Lidars without a folder are left out. The measurements are
written to <out>/results.json and the figures are drawn from it, so --plot-only draws them again without coding:
- bits_per_point.png: the size of a Spindle file per lidar at 2 cm, in bits per point.
- bits_vs_bound.png: the size against the bound for a few lidars.
- errors.png: the error of every point at 2 cm, relative to the bound.
- gallery.png: decoded sweeps of six lidars, seen from above.
"""

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np

from . import api
from .sweeps import spread

# The name of the dataset of a configuration, by the start of its name.
DATASETS = [('kitti360', 'KITTI-360'), ('kitti', 'KITTI'), ('nuscenes', 'nuScenes'), ('waymo', 'Waymo'),
            ('av2', 'Argoverse 2'), ('once', 'ONCE'), ('vod', 'View-of-Delft'), ('zod', 'ZOD'),
            ('truckscenes', 'TruckScenes'), ('kitscenes', 'KITScenes')]
BOUNDS = [0.005, 0.01, 0.02, 0.05, 0.1]
BOUND = 0.02
CURVE_LIDARS = ['kitti_hdl64e', 'nuscenes_hdl32e', 'waymo_top', 'kitscenes_ot128']
GALLERY_LIDARS = ['kitti_hdl64e', 'nuscenes_hdl32e', 'waymo_top', 'av2_vlp32c', 'zod_vls128', 'kitscenes_ot128']

# The colors: a categorical order, a sequential blue ramp, and the text and surface.
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
BLUE_RAMP = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
TEXT, TEXT_SECONDARY, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'


def label(name: str) -> str:
    """ The label of a lidar: its dataset and the name of the lidar. """
    dataset = next((d for prefix, d in DATASETS if name.startswith(prefix)), name)
    lidar = api.load_config(name).get('lidar', name).split(' (')[0].split(':')[0]
    if lidar.startswith(dataset + ' '):
        lidar = lidar[len(dataset) + 1:]
    return '{}, {}'.format(dataset, lidar)


def roots() -> Dict[str, str]:
    """ The folders of the datasets, from SPINDLE_DATA_<CONFIGURATION>. """
    return {name: os.environ['SPINDLE_DATA_' + name.upper()] for name in api.lidars()
            if os.environ.get('SPINDLE_DATA_' + name.upper())}


def measure(name: str, root: str, num_sweeps: int, bounds: List[float], keep: Optional[str] = None) -> dict:
    """
    Code sweeps spread over a dataset at several bounds.
    :param name: The configuration.
    :param root: The folder of the dataset.
    :param num_sweeps: The number of sweeps.
    :param bounds: The bounds in meters.
    :param keep: If given, the decoded first sweep at 2 cm is saved there (npz), for the gallery.
    :return: {'sweeps', 'points', 'bits': {bound: bits per point}, 'max_error': {bound: m}, 'error_hist'}.
    """
    config = api.load_config(name)
    paths = api.list_sweeps(config, root)
    paths = spread(paths, num_sweeps) if len(paths) > num_sweeps else paths
    total_points, total_bytes = 0, {b: 0 for b in bounds}
    max_error = {b: 0.0 for b in bounds}
    edges = np.linspace(0, 1, 41)
    hist = np.zeros(len(edges) - 1, dtype=np.int64)
    num_read = 0
    for i, path in enumerate(paths):
        try:
            sweep = api.read_sweep(config, path, root)
        except OSError as e:         # A file that cannot be read (e.g. a network folder that drops out).
            print('{}: cannot read {} ({})'.format(name, path, e), flush=True)
            sweep = None
        if sweep is None or sweep.get('config', name) != name:
            continue                 # Missing, or a sweep of the other lidar of the dataset (KITScenes).
        original = sweep.get('original', sweep['points'])
        total_points += len(original)
        num_read += 1
        for bound in bounds:
            data = api.encode(config, sweep, bound)
            decoded = api.decode(data)['points']
            error = np.linalg.norm(decoded[:, :3].astype(np.float64) - original[:, :3].astype(np.float64), axis=1)
            total_bytes[bound] += len(data)
            max_error[bound] = max(max_error[bound], float(error.max()))
            if bound == BOUND:
                hist += np.histogram(np.minimum(error / bound, 1), bins=edges)[0]
                if keep and not os.path.exists(keep):
                    np.savez_compressed(keep, points=decoded[:, :4], bits=8 * len(data) / len(original))
        print('{}: {} ({} points)'.format(name, os.path.basename(str(path)), len(original)), flush=True)
    return {'sweeps': num_read, 'points': total_points, 'lidar': label(name),
            'bits': {str(b): 8 * total_bytes[b] / max(total_points, 1) for b in bounds},
            'max_error': {str(b): max_error[b] for b in bounds}, 'error_hist': hist.tolist()}


def _style(ax, grid_axis: str = 'x') -> None:
    """ Recessive axes: no top and right spines, a light grid behind the marks. """
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)


def plot_bits(results: dict, out: str) -> None:
    """ The size per lidar at 2 cm, sorted, as horizontal bars with the value at the end of each bar. """
    import matplotlib.pyplot as plt
    names = sorted(results, key=lambda n: results[n]['bits'][str(BOUND)])
    bits = [results[n]['bits'][str(BOUND)] for n in names]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(names) + 1.2), facecolor=SURFACE)
    ax.barh(range(len(names)), bits, height=0.62, color=SERIES[0])
    for i, value in enumerate(bits):
        ax.text(value + 0.15, i, '{:.1f}'.format(value), va='center', color=TEXT, fontsize=9)
    ax.set_yticks(range(len(names)), [label(n) for n in names], color=TEXT, fontsize=9)
    ax.set_xlabel('Bits per point at a bound of 2 cm (five float32 values take 128 bits)',
                  color=TEXT_SECONDARY, fontsize=9)
    ax.set_xlim(0, max(bits) * 1.12)
    _style(ax)
    ax.set_title('Size of a Spindle file per lidar', loc='left', color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'bits_per_point.png'), dpi=160, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


def plot_bounds(results: dict, out: str) -> None:
    """ The size against the bound for a few lidars, with a label at the end of every line. """
    import matplotlib.pyplot as plt
    names = [n for n in CURVE_LIDARS if n in results]
    if not names:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SURFACE)
    ends = []
    for k, name in enumerate(names):
        bounds = sorted(float(b) for b in results[name]['bits'])
        bits = [results[name]['bits'][str(b)] for b in bounds]
        ax.plot([100 * b for b in bounds], bits, color=SERIES[k], linewidth=2, marker='o', markersize=5,
                label=label(name))
        ends.append([bits[-1], label(name), 100 * bounds[-1]])
    # The labels at the ends of the lines, moved apart where they would overlap.
    ends.sort()
    gap = 0.045 * max(max(results[n]['bits'].values()) for n in names)
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
    for y, text, x in ends:
        ax.text(x * 1.08, y, text, color=TEXT, va='center', fontsize=9)
    ax.set_xscale('log')
    ax.set_xticks([100 * b for b in BOUNDS], ['{:g}'.format(100 * b) for b in BOUNDS])
    ax.set_xlim(100 * BOUNDS[0] * 0.85, 100 * BOUNDS[-1] * 4.5)
    ax.set_ylim(0, None)
    ax.set_xlabel('Bound: the largest error of every point (cm)', color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel('Bits per point', color=TEXT_SECONDARY, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc='upper right', labelcolor=TEXT)
    _style(ax, 'y')
    ax.set_title('Size against the bound', loc='left', color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'bits_vs_bound.png'), dpi=160, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


def plot_errors(results: dict, out: str) -> None:
    """ The error of every point at 2 cm, relative to the bound, over all lidars. """
    import matplotlib.pyplot as plt
    hist = np.sum([results[n]['error_hist'] for n in results], axis=0)
    edges = np.linspace(0, 1, len(hist) + 1)
    total = int(hist.sum())
    largest = max(results[n]['max_error'][str(BOUND)] for n in results)
    fig, ax = plt.subplots(figsize=(8, 3.8), facecolor=SURFACE)
    ax.bar(100 * BOUND * edges[:-1], 100 * hist / total, width=100 * BOUND / len(hist) * 0.9, align='edge',
           color=SERIES[0])
    ax.axvline(100 * BOUND, color=TEXT_SECONDARY, linewidth=1, linestyle='--')
    ax.text(100 * BOUND * 0.99, ax.get_ylim()[1] * 0.95, 'bound', color=TEXT_SECONDARY, ha='right', va='top',
            fontsize=9)
    ax.set_xlabel('Error of a point (cm). The largest of {:,} points: {:.2f} cm'.format(total, 100 * largest),
                  color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel('Share of the points (%)', color=TEXT_SECONDARY, fontsize=9)
    _style(ax, 'y')
    ax.set_title('Every point is within the bound (2 cm, all lidars)', loc='left', color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'errors.png'), dpi=160, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


PIPELINE = [
    ('Firing grid', 'Every point is a cell of\nfirings x lasers. Order and\nlaser index cost no bits.'),
    ('Sensor model', 'Laser angles and rotation\ngive the direction of a cell.\nLeft: range, 2 corrections.'),
    ('Bounded quantization', 'Steps follow from the bound.\nEvery rule is checked on\nthe decoded sweep.'),
    ('Prediction', 'From the previous firing\nof the same laser, or one of\n7 adaptive predictors.'),
    ('Intensity', '8 levels of equal count,\nthe brightest returns exact.\nThe ranking is kept.'),
    ('Entropy coding', 'Adaptive arithmetic coder.\nChunks of lasers decode\nin parallel.'),
]


def plot_pipeline(out: str) -> None:
    """ How Spindle codes a sweep: the six steps, the configuration of the lidar and the extra channels. """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11.8, 5.6), facecolor=SURFACE)
    ax.set_xlim(0, 118)
    ax.set_ylim(0, 56)
    ax.axis('off')
    width, height, gap, x0 = 27.0, 13.0, 7.0, 13.0
    rows = [31.0, 8.5]                       # The bottom of the boxes of the first and the second row.

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=12, color=TEXT_SECONDARY, linewidth=1.3,
                                     shrinkA=0, shrinkB=0))

    for k, (title, text) in enumerate(PIPELINE):
        x, y = x0 + (k % 3) * (width + gap), rows[k // 3]
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle='round,pad=0,rounding_size=1.2',
                                    facecolor=BLUE_RAMP[0], edgecolor=BLUE_RAMP[3], linewidth=1.3))
        ax.text(x + width / 2, y + height - 2.4, '{}. {}'.format(k + 1, title), ha='center', va='center',
                fontsize=10.5, color=TEXT, weight='bold')
        ax.text(x + width / 2, y + height - 4.6, text, ha='center', va='top', fontsize=9, color=TEXT,
                linespacing=1.4)
        if k % 3:
            arrow((x - gap + 0.4, y + height / 2), (x - 0.4, y + height / 2))
    # From the third step down to the fourth.
    x3, x4 = x0 + 2 * (width + gap) + width / 2, x0 + width / 2
    middle = (rows[0] + rows[1] + height) / 2
    ax.plot([x3, x3, x4], [rows[0] - 0.4, middle, middle], color=TEXT_SECONDARY, linewidth=1.3)
    arrow((x4, middle), (x4, rows[1] + height + 0.4))
    # In and out.
    y_in = rows[0] + height / 2
    ax.text(5.6, y_in + 1.2, 'Sweep', ha='center', va='bottom', fontsize=10.5, color=TEXT, weight='bold')
    ax.text(5.6, y_in - 0.8, 'x, y, z,\nintensity,\nlaser, ...', ha='center', va='top', fontsize=8.5,
            color=TEXT_SECONDARY)
    arrow((1.5, y_in), (x0 - 0.4, y_in))
    end, y_out = x0 + 3 * width + 2 * gap, rows[1] + height / 2
    arrow((end + 0.4, y_out), (end + 4.0, y_out))
    ax.text(end + 4.6, y_out, 'Payload', ha='left', va='center', fontsize=10.5, color=TEXT, weight='bold')
    # The configuration of the lidar feeds the grid and the sensor model.
    top = rows[0] + height + 4.0
    ax.add_patch(FancyBboxPatch((x0, top), 2 * width + gap, 5.0, boxstyle='round,pad=0,rounding_size=1.0',
                                facecolor=SURFACE, edgecolor=TEXT_SECONDARY, linewidth=1.0, linestyle=(0, (3, 2))))
    ax.text(x0 + width + gap / 2, top + 2.5, 'Configuration of the lidar: layout, laser tables, intensity histogram',
            ha='center', va='center', fontsize=9, color=TEXT)
    for k in (0, 1):
        x = x0 + k * (width + gap) + width / 2
        arrow((x, top - 0.2), (x, rows[0] + height + 0.4))
    ax.text(x0, rows[1] - 4.0, 'Other channels (timestamps, second returns, flags, ...) are coded as extra streams, '
            'with the decoded points as context.\nThe encoder decodes its own payload and checks the bound and all '
            'other rules before it returns.', ha='left', va='top', fontsize=9, color=TEXT_SECONDARY,
            linespacing=1.4)
    fig.savefig(os.path.join(out, 'pipeline.png'), dpi=160, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


def plot_gallery(results: dict, out: str, cache: str) -> None:
    """ Decoded sweeps of six lidars from above, colored by the rank of their intensity. """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    names = [n for n in GALLERY_LIDARS if os.path.exists(os.path.join(cache, n + '.npz'))]
    if not names:
        return
    cmap = LinearSegmentedColormap.from_list('blue', BLUE_RAMP[2:])
    columns = 3
    rows = (len(names) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 4.4 * rows), facecolor=SURFACE)
    for ax in np.ravel(axes):
        ax.axis('off')
    for ax, name in zip(np.ravel(axes), names):
        d = np.load(os.path.join(cache, name + '.npz'))
        p = d['points']
        rank = np.argsort(np.argsort(p[:, 3])) / max(1, len(p) - 1)
        ax.scatter(p[:, 0], p[:, 1], c=rank, s=0.05, cmap=cmap, linewidths=0, rasterized=True)
        ax.set_xlim(-40, 40)
        ax.set_ylim(-40, 40)
        ax.set_aspect('equal')
        ax.set_title('{}\n{:.1f} bits per point, {:,} points'.format(label(name), float(d['bits']), len(p)),
                     color=TEXT, fontsize=9)
    fig.suptitle('Decoded sweeps at a bound of 2 cm, seen from above (80 m x 80 m)', color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'gallery.png'), dpi=150, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    """ Measure and draw the figures (see the module docstring). """
    parser = argparse.ArgumentParser(description='Make the figures of the README from real sweeps.')
    parser.add_argument('--out', default='docs/figures', help='The folder of the figures.')
    parser.add_argument('--sweeps', type=int, default=5, help='Sweeps per lidar, spread over the dataset.')
    parser.add_argument('--plot-only', action='store_true', help='Draw the figures from <out>/results.json.')
    parser.add_argument('--again', action='store_true', help='Measure every lidar again, also those in results.json.')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    os.makedirs(args.out, exist_ok=True)
    cache = os.path.join(args.out, 'sweeps')
    path = os.path.join(args.out, 'results.json')
    if args.plot_only:
        with open(path) as f:
            results = json.load(f)
    else:
        os.makedirs(cache, exist_ok=True)
        results = {}
        if os.path.exists(path) and not args.again:
            with open(path) as f:
                results = json.load(f)          # Lidars measured before are kept (see --again).
        for name, root in sorted(roots().items()):
            if name in results:
                continue
            bounds = BOUNDS if name in CURVE_LIDARS else [BOUND]
            keep = os.path.join(cache, name + '.npz') if name in GALLERY_LIDARS else None
            result = measure(name, root, args.sweeps, bounds, keep)
            if result['points'] == 0:
                print('{}: no sweep could be read in {}, left out'.format(name, root))
                continue
            results[name] = result
            with open(path, 'w') as f:
                json.dump(results, f, indent=1)
    plot_bits(results, args.out)
    plot_bounds(results, args.out)
    plot_errors(results, args.out)
    plot_gallery(results, args.out, cache)
    plot_pipeline(args.out)
    print('Wrote the figures to {}'.format(args.out))


if __name__ == '__main__':
    main()
