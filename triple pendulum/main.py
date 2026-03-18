"""
main.py
-------
Entry point for the triple pendulum simulation.

Execution order:
  1. Print configuration summary.
  2. Run the full RK4 simulation and store all states.
  3. Launch the real-time animation (blocking until window closed).
  4. Plot the energy graph.

Run with:
    python main.py
"""

import time
import numpy as np

import config
import solver
import animate
import energy


def print_config() -> None:
    """Print a human-readable summary of the simulation parameters."""
    print("=" * 52)
    print("  Triple Pendulum Simulation")
    print("=" * 52)
    print(f"  Masses   : {config.MASSES}  kg")
    print(f"  Lengths  : {config.LENGTHS}  m")
    print(f"  Gravity  : {config.GRAVITY}  m/s²")
    print(f"  θ₀  (deg): {[round(np.degrees(a), 1) for a in config.INITIAL_ANGLES]}")
    print(f"  ω₀       : {config.INITIAL_VELOCITIES}  rad/s")
    print(f"  dt       : {config.DT}  s")
    print(f"  T_max    : {config.T_MAX}  s")
    n_steps = int(config.T_MAX / config.DT)
    print(f"  Steps    : {n_steps:,}")
    print("=" * 52)


def main() -> None:
    print_config()

    # ── 1. Run simulation ─────────────────────────────────────────────────────
    print("\nRunning RK4 integration ...", end="", flush=True)
    t_start = time.perf_counter()

    times, states = solver.run_simulation(
        initial_state = config.INITIAL_STATE,
        t_max         = config.T_MAX,
        dt            = config.DT,
    )

    elapsed = time.perf_counter() - t_start
    print(f"  done in {elapsed:.2f} s  ({len(times):,} steps)")

    # ── 2. Quick energy sanity check ─────────────────────────────────────────
    T_arr, V_arr, E_arr = energy.compute_energies(states)
    drift = abs(E_arr[-1] - E_arr[0])
    print(f"  Initial energy : {E_arr[0]:.4f} J")
    print(f"  Final energy   : {E_arr[-1]:.4f} J")
    print(f"  Drift          : {drift:.2e} J  ", end="")
    print("✓ good" if drift < 0.1 else "⚠ consider reducing dt")

    # ── 3. Animation (blocks until window closed) ─────────────────────────────
    print("\nLaunching animation  (close window to continue) ...")
    animate.animate_pendulum(times, states)

    # ── 4. Energy plot ────────────────────────────────────────────────────────
    print("Plotting energy graph ...")
    energy.plot_energy(times, states)


if __name__ == "__main__":
    main()
