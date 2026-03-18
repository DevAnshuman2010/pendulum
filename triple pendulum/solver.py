"""
solver.py
---------
Runge-Kutta 4th-order (RK4) numerical integrator for the triple pendulum.

State vector layout (length 6):
    state = [θ1, θ2, θ3, ω1, ω2, ω3]

The ODE system is first-order:
    dθᵢ/dt = ωᵢ
    dωᵢ/dt = αᵢ   (from physics.acceleration)

RK4 achieves O(h⁵) local error per step — well suited for conservative
mechanical systems where energy conservation is our accuracy benchmark.
"""

import numpy as np
import physics


def derivatives(state: np.ndarray, t: float) -> np.ndarray:
    """
    Compute the time derivative of the full state vector.

    Parameters
    ----------
    state : array of shape (6,)
        [θ1, θ2, θ3, ω1, ω2, ω3]
    t : float
        Current time (unused here — system is autonomous — but kept for
        compatibility with general ODE integrators).

    Returns
    -------
    dstate/dt : ndarray of shape (6,)
        [ω1, ω2, ω3, α1, α2, α3]
    """
    q    = state[:3]   # angles
    qdot = state[3:]   # angular velocities

    qddot = physics.acceleration(q, qdot)   # angular accelerations from M⁻¹F

    # d/dt [θ, ω] = [ω, α]
    return np.concatenate([qdot, qddot])


def rk4_step(state: np.ndarray, t: float, dt: float) -> np.ndarray:
    """
    Advance the state by one RK4 step of size dt.

    Classic four-stage scheme:
        k1 = f(t,       y)
        k2 = f(t+dt/2,  y + dt/2 · k1)
        k3 = f(t+dt/2,  y + dt/2 · k2)
        k4 = f(t+dt,    y + dt   · k3)
        y_new = y + dt/6 · (k1 + 2k2 + 2k3 + k4)

    Parameters
    ----------
    state : array of shape (6,)   — current state
    t     : float                 — current time
    dt    : float                 — time step

    Returns
    -------
    new_state : ndarray of shape (6,)
    """
    k1 = derivatives(state,                t        )
    k2 = derivatives(state + 0.5*dt * k1, t + 0.5*dt)
    k3 = derivatives(state + 0.5*dt * k2, t + 0.5*dt)
    k4 = derivatives(state +     dt * k3, t +     dt)

    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def run_simulation(initial_state: np.ndarray,
                   t_max: float,
                   dt: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Integrate the full trajectory from t=0 to t=t_max.

    Parameters
    ----------
    initial_state : array of shape (6,)
    t_max         : float  — end time in seconds
    dt            : float  — time step in seconds

    Returns
    -------
    times  : ndarray of shape (N,)    — time stamps
    states : ndarray of shape (N, 6)  — state at each time stamp
    """
    times  = np.arange(0.0, t_max, dt)
    n      = len(times)
    states = np.empty((n, 6), dtype=float)

    states[0] = initial_state

    for i in range(1, n):
        states[i] = rk4_step(states[i-1], times[i-1], dt)

    return times, states
