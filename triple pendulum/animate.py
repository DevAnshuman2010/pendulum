"""
animate.py
----------
Real-time matplotlib animation of the triple pendulum.

Key performance decisions vs. the naive approach:
  • ALL Cartesian positions are pre-computed into numpy arrays before the
    animation starts.  The update() callback does zero trigonometry —
    it only indexes into those arrays.  This eliminates the #1 source of
    frame-rate jitter.
  • The fading trail is drawn with a LineCollection whose segment colours
    ramp from transparent to opaque.  Rebuilding a short (~100 segment)
    LineCollection is cheap; it gives a much richer look than a plain line.
  • Frame stride is chosen so the animation plays at exactly 1× real time.
  • deque is used for the trail window so append/pop are O(1).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.collections import LineCollection
from collections import deque
import config


# ── Coordinate helpers ────────────────────────────────────────────────────────

def _precompute_cartesian(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorised conversion of the full state trajectory to Cartesian coords.

    Returns
    -------
    xs : ndarray (N, 4)  — x positions of [pivot, m1, m2, m3] for every frame
    ys : ndarray (N, 4)  — y positions
    """
    l = config.LENGTHS
    theta1 = states[:, 0]
    theta2 = states[:, 1]
    theta3 = states[:, 2]

    x0 = np.zeros(len(states))
    y0 = np.zeros(len(states))

    x1 = x0 + l[0] * np.sin(theta1)
    y1 = y0 - l[0] * np.cos(theta1)

    x2 = x1 + l[1] * np.sin(theta2)
    y2 = y1 - l[1] * np.cos(theta2)

    x3 = x2 + l[2] * np.sin(theta3)
    y3 = y2 - l[2] * np.cos(theta3)

    xs = np.column_stack([x0, x1, x2, x3])
    ys = np.column_stack([y0, y1, y2, y3])
    return xs, ys


def _make_fading_collection(ax, color: str) -> LineCollection:
    """
    Create a LineCollection for the fading trail.
    Segments and colours are replaced each frame in update().
    """
    lc = LineCollection([], linewidths=1.5, zorder=3)
    ax.add_collection(lc)
    return lc


def _build_trail_rgba(trail_x: deque, trail_y: deque,
                      color: str, max_alpha: float):
    """
    Build the segment array and per-segment RGBA colours for one trail.

    Returns (segments, rgba_array) or ([], []) if trail is too short.
    """
    n = len(trail_x)
    if n < 2:
        return [], []

    pts     = np.column_stack([list(trail_x), list(trail_y)])   # (n, 2)
    segments = np.stack([pts[:-1], pts[1:]], axis=1)             # (n-1, 2, 2)

    # Alpha ramps from 0 at the oldest point to max_alpha at the newest
    alphas  = np.linspace(0.0, max_alpha, len(segments))
    r, g, b = plt.matplotlib.colors.to_rgb(color)
    rgba    = np.column_stack([
        np.full(len(segments), r),
        np.full(len(segments), g),
        np.full(len(segments), b),
        alphas,
    ])
    return segments, rgba


# ── Main animation function ───────────────────────────────────────────────────

def animate_pendulum(times: np.ndarray, states: np.ndarray) -> None:
    """
    Animate the pre-computed triple-pendulum trajectory in real time.

    Parameters
    ----------
    times  : ndarray (N,)   — simulation time stamps
    states : ndarray (N, 6) — [theta1, theta2, theta3, w1, w2, w3] at each step
    """

    # ── 1. Pre-compute everything before the animation loop ──────────────────
    print("  Pre-computing Cartesian positions ...", end="", flush=True)
    all_xs, all_ys = _precompute_cartesian(states)
    print(" done.")

    # Frame stride: interval_ms is the target ms per displayed frame.
    # stride = how many simulation steps to skip per displayed frame,
    # so that animation wall-clock time matches simulation time.
    interval_ms = 16                                     # ~60 fps ceiling
    stride      = max(1, int((interval_ms / 1000.0) / config.DT))
    frame_idx   = np.arange(0, len(times), stride)

    print(f"  Animation: {len(frame_idx)} frames, stride={stride}, "
          f"~{1000/interval_ms:.0f} fps target")

    # ── 2. Figure & axes ─────────────────────────────────────────────────────
    total_length = sum(config.LENGTHS)
    axis_lim     = total_length * 1.12

    fig, ax = plt.subplots(figsize=config.FIGURE_SIZE)
    ax.set_xlim(-axis_lim, axis_lim)
    ax.set_ylim(-axis_lim, axis_lim)
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor('#0a0a12')
    fig.patch.set_facecolor('#0a0a12')
    ax.set_xticks([]); ax.set_yticks([])

    # Subtle grid lines
    for v in np.linspace(-total_length, total_length, 7):
        ax.axhline(v, color='white', alpha=0.04, linewidth=0.4)
        ax.axvline(v, color='white', alpha=0.04, linewidth=0.4)

    ax.set_title('Triple Pendulum  —  Lagrangian / RK4',
                 color='#ccccdd', fontsize=12, pad=12, fontweight='normal')

    # Fixed pivot pin
    ax.plot(0, 0, 's', color='#cccccc', markersize=7, zorder=10,
            markeredgecolor='white', markeredgewidth=0.8)

    # ── 3. Graphic elements ───────────────────────────────────────────────────
    mass_colors = ['#7F77DD', '#1D9E75', '#E8593C']   # purple / teal / coral

    # Shadow rod (drawn first, gives depth illusion)
    rod_shadow, = ax.plot([], [], '-', color='#1a1a2e', linewidth=5.0,
                          alpha=0.7, zorder=3, solid_capstyle='round')

    # Main rods
    rod_line, = ax.plot([], [], '-', color='#9999bb', linewidth=2.2,
                        alpha=0.9, zorder=4, solid_capstyle='round')

    # Glow halos behind each mass
    glow_plots = [
        ax.plot([], [], 'o', color=mass_colors[k],
                markersize=[26, 30, 34][k], alpha=0.10, zorder=5)[0]
        for k in range(3)
    ]

    # Mass circles
    mass_plots = [
        ax.plot([], [], 'o', color=mass_colors[k],
                markersize=[13, 15, 17][k], zorder=7,
                markeredgecolor='white', markeredgewidth=0.6)[0]
        for k in range(3)
    ]

    # Fading trail LineCollections (one per mass; m3 most opaque)
    trail_max_alpha = [0.30, 0.45, 0.90]
    trail_collections = [
        _make_fading_collection(ax, mass_colors[k]) for k in range(3)
    ]

    # O(1) circular trail buffers
    trail_x = [deque(maxlen=config.TRAIL_LENGTH) for _ in range(3)]
    trail_y = [deque(maxlen=config.TRAIL_LENGTH) for _ in range(3)]

    # Time readout
    time_text = ax.text(
        0.02, 0.97, '', transform=ax.transAxes,
        color='#9999bb', fontsize=9, verticalalignment='top',
        family='monospace'
    )

    # ── 4. Animation callbacks ────────────────────────────────────────────────

    def init():
        rod_line.set_data([], [])
        rod_shadow.set_data([], [])
        for mp in mass_plots:  mp.set_data([], [])
        for gp in glow_plots:  gp.set_data([], [])
        for lc in trail_collections: lc.set_segments([])
        time_text.set_text('')
        return [rod_line, rod_shadow, *mass_plots, *glow_plots,
                *trail_collections, time_text]

    def update(f: int):
        i  = frame_idx[f]
        xs = all_xs[i]    # shape (4,) — pre-computed, zero cost
        ys = all_ys[i]

        rod_line.set_data(xs, ys)
        rod_shadow.set_data(xs, ys)

        for k in range(3):
            mass_plots[k].set_data([xs[k+1]], [ys[k+1]])
            glow_plots[k].set_data([xs[k+1]], [ys[k+1]])

            trail_x[k].append(xs[k+1])
            trail_y[k].append(ys[k+1])
            segs, rgba = _build_trail_rgba(
                trail_x[k], trail_y[k], mass_colors[k], trail_max_alpha[k]
            )
            if len(segs):
                trail_collections[k].set_segments(segs)
                trail_collections[k].set_color(rgba)

        time_text.set_text(f't = {times[i]:.2f} s')

        return [rod_line, rod_shadow, *mass_plots, *glow_plots,
                *trail_collections, time_text]

    # ── 5. Launch ─────────────────────────────────────────────────────────────
    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(frame_idx),
        init_func=init,
        interval=interval_ms,
        blit=True,
        cache_frame_data=False,   # avoids memory spike; each frame redrawn live
    )

    fig.tight_layout(pad=0.5)
    plt.show()
