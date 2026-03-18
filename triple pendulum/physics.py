"""
physics.py
----------
Lagrangian mechanics for the triple pendulum.

Derives the equations of motion in matrix form:

    M(q) · q̈ = F(q, q̇)

where q = [θ1, θ2, θ3] are the generalised coordinates and
      q̇ = [ω1, ω2, ω3] are their time derivatives.

The mass matrix M and force vector F are computed from the kinetic and
potential energy expressions derived via the Euler-Lagrange equations.

Reference derivation:
  T = ½ Σ mᵢ vᵢ²
  V = −g Σ mᵢ yᵢ  (y measured downward from pivot)
  L = T − V  →  d/dt(∂L/∂ωᵢ) − ∂L/∂θᵢ = 0
"""

import numpy as np
import config


def mass_matrix(q: np.ndarray) -> np.ndarray:
    """
    Build the 3×3 symmetric mass matrix M(q).

    M is positive-definite, so np.linalg.solve(M, F) is always stable.

    Parameters
    ----------
    q : array of shape (3,)
        Current angles [θ1, θ2, θ3] in radians.

    Returns
    -------
    M : ndarray of shape (3, 3)
    """
    m = config.MASSES
    l = config.LENGTHS

    # Convenience: total masses hanging at each joint
    M1 = m[0] + m[1] + m[2]   # total mass above and including m1
    M2 = m[1] + m[2]           # total mass above and including m2
    M3 = m[2]

    θ1, θ2, θ3 = q

    # Cosines of angle differences — appear in the inertial coupling terms
    c12 = np.cos(θ1 - θ2)
    c13 = np.cos(θ1 - θ3)
    c23 = np.cos(θ2 - θ3)

    M = np.array([
        [M1 * l[0]**2,          M2 * l[0]*l[1] * c12,   M3 * l[0]*l[2] * c13],
        [M2 * l[0]*l[1] * c12,  M2 * l[1]**2,           M3 * l[1]*l[2] * c23],
        [M3 * l[0]*l[2] * c13,  M3 * l[1]*l[2] * c23,   M3 * l[2]**2        ],
    ])

    return M


def force_vector(q: np.ndarray, qdot: np.ndarray) -> np.ndarray:
    """
    Build the right-hand-side force vector F(q, q̇).

    Contains:
      • Coriolis-like terms  — ωᵢ² · sin(θᵢ − θⱼ)  from the moving constraints
      • Gravity terms        — g · sin θᵢ            from ∂V/∂θᵢ

    Parameters
    ----------
    q    : array of shape (3,)  — angles [θ1, θ2, θ3]
    qdot : array of shape (3,)  — angular velocities [ω1, ω2, ω3]

    Returns
    -------
    F : ndarray of shape (3,)
    """
    m = config.MASSES
    l = config.LENGTHS
    g = config.GRAVITY

    M1 = m[0] + m[1] + m[2]
    M2 = m[1] + m[2]
    M3 = m[2]

    θ1, θ2, θ3 = q
    ω1, ω2, ω3 = qdot

    # Sines of angle differences — centripetal / Coriolis coupling
    s12 = np.sin(θ1 - θ2)
    s13 = np.sin(θ1 - θ3)
    s23 = np.sin(θ2 - θ3)

    # F1: right-hand side for the θ1 equation
    # The signs here come carefully from d/dt(∂L/∂ω1) − ∂L/∂θ1 = 0
    F1 = (- M2 * l[0]*l[1] * ω2**2 * s12
          - M3 * l[0]*l[2] * ω3**2 * s13
          - M1 * g * l[0] * np.sin(θ1))

    # F2: right-hand side for the θ2 equation
    F2 = (+ M2 * l[0]*l[1] * ω1**2 * s12
          - M3 * l[1]*l[2] * ω3**2 * s23
          - M2 * g * l[1] * np.sin(θ2))

    # F3: right-hand side for the θ3 equation
    F3 = (+ M3 * l[0]*l[2] * ω1**2 * s13
          + M3 * l[1]*l[2] * ω2**2 * s23
          - M3 * g * l[2] * np.sin(θ3))

    return np.array([F1, F2, F3])


def acceleration(q: np.ndarray, qdot: np.ndarray) -> np.ndarray:
    """
    Solve M(q) · q̈ = F(q, q̇) for the angular accelerations q̈.

    Parameters
    ----------
    q    : array of shape (3,)  — angles
    qdot : array of shape (3,)  — angular velocities

    Returns
    -------
    qddot : ndarray of shape (3,)  — angular accelerations [α1, α2, α3]
    """
    M = mass_matrix(q)
    F = force_vector(q, qdot)

    # np.linalg.solve uses LU decomposition — more stable than inverting M
    return np.linalg.solve(M, F)
