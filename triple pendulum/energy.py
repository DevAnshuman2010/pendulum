"""
energy.py
---------
Energy analysis for the triple pendulum.

Computes kinetic (T), potential (V), and total (E = T + V) energy at
every time step and plots them.  In an ideal undamped system E is
exactly conserved; small drift in the plot is the RK4 truncation error —
a useful numerical accuracy check.

Energy formulas derived from the Lagrangian:

  T = ½(m₁+m₂+m₃)l₁²ω₁²
    + ½(m₂+m₃)l₂²ω₂²
    + ½m₃l₃²ω₃²
    + (m₂+m₃)l₁l₂ω₁ω₂cos(θ₁−θ₂)
    + m₃l₁l₃ω₁ω₃cos(θ₁−θ₃)
    + m₃l₂l₃ω₂ω₃cos(θ₂−θ₃)

  V = −(m₁+m₂+m₃)gl₁cosθ₁
    − (m₂+m₃)gl₂cosθ₂
    − m₃gl₃cosθ₃
"""

import numpy as np
import matplotlib.pyplot as plt
import config


def kinetic_energy(q: np.ndarray, qdot: np.ndarray) -> float:
    """
    Compute kinetic energy T for a single state.

    Parameters
    ----------
    q    : array (3,) — angles [θ1, θ2, θ3]
    qdot : array (3,) — angular velocities [ω1, ω2, ω3]

    Returns
    -------
    T : float  (joules)
    """
    m = config.MASSES
    l = config.LENGTHS

    M1 = m[0] + m[1] + m[2]
    M2 = m[1] + m[2]
    M3 = m[2]

    θ1, θ2, θ3 = q
    ω1, ω2, ω3 = qdot

    T = (0.5 * M1 * l[0]**2 * ω1**2
       + 0.5 * M2 * l[1]**2 * ω2**2
       + 0.5 * M3 * l[2]**2 * ω3**2
       + M2 * l[0]*l[1] * ω1*ω2 * np.cos(θ1 - θ2)
       + M3 * l[0]*l[2] * ω1*ω3 * np.cos(θ1 - θ3)
       + M3 * l[1]*l[2] * ω2*ω3 * np.cos(θ2 - θ3))

    return T


def potential_energy(q: np.ndarray) -> float:
    """
    Compute potential energy V for a single state.
    Reference level is the pivot (y = 0 at pivot, positive downward).

    Parameters
    ----------
    q : array (3,) — angles [θ1, θ2, θ3]

    Returns
    -------
    V : float  (joules)
    """
    m = config.MASSES
    l = config.LENGTHS
    g = config.GRAVITY

    M1 = m[0] + m[1] + m[2]
    M2 = m[1] + m[2]
    M3 = m[2]

    θ1, θ2, θ3 = q

    # y-positions are negative (hanging down), cosine convention gives V < 0
    V = (- M1 * g * l[0] * np.cos(θ1)
         - M2 * g * l[1] * np.cos(θ2)
         - M3 * g * l[2] * np.cos(θ3))

    return V


def compute_energies(states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute T, V, E arrays over the full trajectory.

    Parameters
    ----------
    states : ndarray (N, 6) — full simulation output

    Returns
    -------
    T_arr, V_arr, E_arr : each ndarray of shape (N,)
    """
    n = len(states)
    T_arr = np.empty(n)
    V_arr = np.empty(n)

    for i, state in enumerate(states):
        q    = state[:3]
        qdot = state[3:]
        T_arr[i] = kinetic_energy(q, qdot)
        V_arr[i] = potential_energy(q)

    E_arr = T_arr + V_arr
    return T_arr, V_arr, E_arr


def plot_energy(times: np.ndarray, states: np.ndarray) -> None:
    """
    Plot kinetic, potential, and total energy vs time.

    A flat total-energy line confirms numerical accuracy.
    Drift indicates the time step is too large.

    Parameters
    ----------
    times  : ndarray (N,)
    states : ndarray (N, 6)
    """
    T_arr, V_arr, E_arr = compute_energies(states)

    fig, ax = plt.subplots(figsize=config.ENERGY_FIGURE_SIZE)

    ax.plot(times, T_arr, color='#E8593C', linewidth=1.2, label='Kinetic  T')
    ax.plot(times, V_arr, color='#378ADD', linewidth=1.2, label='Potential  V')
    ax.plot(times, E_arr, color='#1D9E75', linewidth=2.0, label='Total  E = T + V', zorder=5)

    # Annotate the drift
    drift = E_arr[-1] - E_arr[0]
    ax.set_title(
        f'Energy conservation  —  drift over {times[-1]:.0f} s: {drift:+.4f} J',
        fontsize=13
    )
    ax.set_xlabel('Time (s)', fontsize=11)
    ax.set_ylabel('Energy (J)', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()
