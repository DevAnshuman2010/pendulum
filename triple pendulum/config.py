"""
config.py
---------
Central configuration for the triple pendulum simulation.
All physical parameters, initial conditions, and numerical settings live here.
Nothing is hardcoded elsewhere — every function pulls from this module.
"""

import numpy as np

# ── Physical parameters ───────────────────────────────────────────────────────

MASSES = [1.0, 1.0, 1.0]       # kg  — m1, m2, m3
LENGTHS = [1.0, 1.0, 1.0]      # m   — l1, l2, l3
GRAVITY = 9.81                  # m/s²

# ── Initial conditions ────────────────────────────────────────────────────────
# State vector: [θ1, θ2, θ3, ω1, ω2, ω3]
# Angles in radians measured from the downward vertical.
# Start with a modest offset to get interesting (chaotic) motion without blowing up.

INITIAL_ANGLES = [
    np.radians(120),   # θ1 — first bob, measured from vertical
    np.radians(150),   # θ2 — second bob
    np.radians(175),   # θ3 — third bob (nearly inverted — chaos trigger)
]

INITIAL_VELOCITIES = [0.0, 0.0, 0.0]   # ω1, ω2, ω3  (rad/s) — released from rest

INITIAL_STATE = np.array(INITIAL_ANGLES + INITIAL_VELOCITIES, dtype=float)

# ── Numerical integration settings ───────────────────────────────────────────

DT = 0.005          # s  — RK4 time step (smaller = more accurate, more compute)
T_MAX = 30.0        # s  — total simulation time

# ── Animation settings ───────────────────────────────────────────────────────

TRAIL_LENGTH = 120         # number of past positions per trail (longer = more history)
FIGURE_SIZE = (8, 8)       # inches

# ── Energy plot settings ──────────────────────────────────────────────────────

ENERGY_FIGURE_SIZE = (10, 5)
