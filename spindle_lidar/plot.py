# Copyright 2026 Holger Caesar. Licensed under the Apache License 2.0, see LICENSE.

"""
A picture of what Spindle does to a sweep: the original sweep from above, colored by intensity, and the decoded sweep,
colored by the error of every point. It needs matplotlib.
"""

from typing import Optional

import numpy as np


def plot_sweep(original: np.ndarray, decoded: np.ndarray, bound: float, bits_per_point: float, title: str = '',
               out: Optional[str] = None, extent: float = 50.0) -> None:
    """
    Plot a sweep before and after coding, seen from above.
    :param original: <np.float32: N, 5>. The original points: x, y, z, intensity, laser.
    :param decoded: <np.float32: N, 5>. The decoded points, in the same order.
    :param bound: The bound in meters.
    :param bits_per_point: The size of the payload in bits per point.
    :param title: The title of the figure, e.g. the name of the lidar.
    :param out: Where to save the figure (e.g. sweep.png). If None, the figure is shown.
    :param extent: Half the width of the plotted area in meters.
    """
    import matplotlib
    if out is not None:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    error = np.linalg.norm(decoded[:, :3].astype(np.float64) - original[:, :3].astype(np.float64), axis=1)
    rank = np.argsort(np.argsort(original[:, 3])) / max(1, len(original) - 1)       # Intensity as a rank, 0 to 1.
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    left = axes[0].scatter(original[:, 0], original[:, 1], c=rank, s=0.2, cmap='viridis', linewidths=0)
    axes[0].set_title('Original: {} points'.format(len(original)))
    fig.colorbar(left, ax=axes[0], label='Intensity (rank)', fraction=0.046)
    scatter = axes[1].scatter(decoded[:, 0], decoded[:, 1], c=100 * error, s=0.2, cmap='magma', vmin=0,
                              vmax=100 * bound, linewidths=0)
    axes[1].set_title('Decoded: {:.2f} bits per point, largest error {:.1f} cm'.format(bits_per_point,
                                                                                         100 * error.max()))
    fig.colorbar(scatter, ax=axes[1], label='Error (cm)', fraction=0.046)
    for ax in axes:
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_aspect('equal')
        ax.set_xlabel('x (m)')
    axes[0].set_ylabel('y (m)')
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if out is None:
        plt.show()
    else:
        fig.savefig(out, dpi=150)
        plt.close(fig)
