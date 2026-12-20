"""
Main solver for the AAT1 NACA 0012 2-D Incompressible Viscous CFD Solver.

This module integrates all components and implements the complete solver loop
following the conceptual chain:

    MODULE III: TIME-MARCHING NUMERICAL SOLUTION
    ─────────────────────────────────────────────
    Initialize u, v, p
    ↓
    Compute stable dt           (Module III: stability)
    ↓
    Predictor step              (Module III: explicit time marching)
    ↓
    Apply V* boundary conditions (Module I: physical BCs)
    ↓
    Pressure-Poisson RHS        (Module II: incompressibility → elliptic eqn)
    ↓
    Solve pressure via SOR      (Module III: iterative relaxation)
    ↓
    Velocity correction         (Module III: projection)
    ↓
    Apply V^(n+1) BCs           (Module I: physical BCs)
    ↓
    Convergence check           (Module III: iterative convergence)
    ↓
    Repeat / Save

Paper basis:
    Chorin (1968)    — primitive-variable FD incompressible NS
    Kim & Moin (1985) — fractional-step method
    Young (1954)     — SOR iterative solution
"""

import sys
import time
import argparse
import numpy as np
from pathlib import Path

from config import (
    RHO, NU, CFL, SOR_OMEGA,
    MAX_OUTER_ITER, DEV_OUTER_ITER,
    MAX_PRESSURE_ITER, PRESSURE_TOL,
    MOMENTUM_TOL, CONTINUITY_TOL,
    MASS_IMBALANCE_TOL, CP_MONITOR_TOL, CP_MONITOR_WINDOW,
    GEOMETRY_FILE, RESULTS_DIR,
    VELOCITY_EPSILON,
)
from cases import get_case, get_result_dir_name, ALL_CASES
from geometry import load_airfoil, classify_cells
from grid import create_grid, get_index
from finite_difference import divergence
from boundary_conditions import (
    apply_all_velocity_bc,
    apply_intermediate_velocity_bc,
    apply_pressure_bcs,
)
from time_marching import compute_dt, predictor_step, velocity_correction
from pressure_solver import poisson_rhs, solve_pressure_sor
from convergence import ConvergenceMonitor
from surface_data import get_surface_cp_data
from postprocess import generate_all_figures, plot_convergence_history
from io_utils import (
    setup_logging, save_solution, save_case_config,
    save_convergence_history, save_cp_surface, save_summary,
    ensure_result_dir,
)


def run_case(case_id: str,
             grid_level: str = 'medium',
             max_iter: int = None,
             log_interval: int = 100,
             save_interval: int = 1000) -> dict:
    """Run a complete CFD simulation for one case.

    This function implements the complete time-marching fractional-step solver.

    Parameters
    ----------
    case_id : str
        Case identifier, e.g. 'C1', 'C5'.
    grid_level : str
        Grid refinement level: 'coarse', 'medium', or 'fine'.
    max_iter : int or None
        Override for maximum outer iterations.  If None, uses MAX_OUTER_ITER.
    log_interval : int
        Print diagnostics every this many iterations.
    save_interval : int
        Save intermediate checkpoint every this many iterations.

    Returns
    -------
    result : dict
        Contains u, v, p, velocity_magnitude, cp_data, convergence_info,
        residual_history, case metadata, and convergence status.
    """

    # ── Setup ────────────────────────────────────────────────────────────
    case = get_case(case_id)
    if max_iter is None:
        max_iter = MAX_OUTER_ITER

    result_dir = ensure_result_dir(case_id, grid_level)
    logger = setup_logging(case_id, grid_level)
    logger.info("=" * 70)
    logger.info(f"AAT1 CFD SOLVER — Case {case_id}  grid={grid_level}  max_iter={max_iter}")
    logger.info(f"  M={case.mach}  alpha={case.alpha_deg}°  "
                f"U_inf={case.U_inf} m/s  Re_c={case.Re_c:.0f}")
    logger.info("=" * 70)

    # ── Geometry ─────────────────────────────────────────────────────────
    airfoil = load_airfoil(str(GEOMETRY_FILE))
    logger.info(f"Airfoil loaded: chord={airfoil.chord:.4f} m, "
                f"LE={airfoil.le_pos}, TE={airfoil.te_pos}")

    # ── Grid ─────────────────────────────────────────────────────────────
    grid = create_grid(grid_level)
    logger.info(f"Grid: Nx={grid.Nx}, Ny={grid.Ny}, dx={grid.dx}, dy={grid.dy}")

    # ── AAT1-SPECIFIC: Cell classification ───────────────────────────────
    is_fluid, is_solid, near_wall = classify_cells(grid.x, grid.y, airfoil)
    n_solid = int(np.sum(is_solid))
    n_fluid = int(np.sum(is_fluid))
    logger.info(f"Cell classification: {n_fluid} fluid, {n_solid} solid, "
                f"{int(np.sum(near_wall))} near-wall")

    # ── Initial conditions (Part O) ──────────────────────────────────────
    # Initialize: u = u_inf, v = v_inf, p_gauge = 0 everywhere in the fluid.
    u = np.full((grid.Nx, grid.Ny), case.u_inf)
    v = np.full((grid.Nx, grid.Ny), case.v_inf)
    p = np.zeros((grid.Nx, grid.Ny))

    # Apply no-slip on solid cells
    u[is_solid] = 0.0
    v[is_solid] = 0.0

    # Apply all boundary conditions to initial field
    apply_all_velocity_bc(u, v, case.u_inf, case.v_inf, is_solid)
    apply_pressure_bcs(p, is_fluid, grid.dx, grid.dy)

    logger.info("Initial conditions set: u=u_inf, v=v_inf, p_gauge=0")

    # ── Convergence monitor ──────────────────────────────────────────────
    monitor = ConvergenceMonitor(
        grid=grid, airfoil=airfoil,
        rho=RHO, U_inf=case.U_inf,
        dx=grid.dx, dy=grid.dy,
        u_inf=case.u_inf, v_inf=case.v_inf,
        momentum_tol=MOMENTUM_TOL,
        continuity_tol=CONTINUITY_TOL,
        pressure_tol=PRESSURE_TOL,
        mass_tol=MASS_IMBALANCE_TOL,
        cp_tol=CP_MONITOR_TOL,
        cp_window=CP_MONITOR_WINDOW,
    )

    # ── Save case configuration ──────────────────────────────────────────
    save_case_config(case_id, case, grid_level, result_dir)

    # ══════════════════════════════════════════════════════════════════════
    # MODULE III: TIME-MARCHING LOOP
    # ══════════════════════════════════════════════════════════════════════
    converged = False
    wall_time_start = time.time()

    for iteration in range(1, max_iter + 1):

        # Store old velocity for residual calculation
        u_old = u.copy()
        v_old = v.copy()

        # ── Step 1: Compute stable dt (Module III: stability) ────────
        dt, dt_diag = compute_dt(u, v, grid.dx, grid.dy, NU, CFL)

        # ── Step 2: Predictor step (Module III: explicit time marching) ─
        # Fractional-step velocity prediction (Chorin 1968, Kim & Moin 1985)
        u_star, v_star = predictor_step(u, v, dt, grid.dx, grid.dy, NU)

        # ── Step 3: Apply V* BCs (Module I + Kim & Moin 1985) ────────
        apply_intermediate_velocity_bc(u_star, v_star,
                                       case.u_inf, case.v_inf, is_solid)

        # ── Step 4: Pressure-Poisson RHS (Module II: incompressibility) ─
        rhs = poisson_rhs(u_star, v_star, RHO, dt, grid.dx, grid.dy)

        # ── Step 5: Solve pressure via SOR (Module III: relaxation) ──
        p, p_iters, p_residual, p_converged = solve_pressure_sor(
            rhs, p, grid.dx, grid.dy, is_fluid,
            omega=SOR_OMEGA,
            max_iter=MAX_PRESSURE_ITER,
            tol=PRESSURE_TOL,
        )

        # ── Step 6: Velocity correction (Module III: projection) ─────
        u, v = velocity_correction(u_star, v_star, p, dt, RHO,
                                   grid.dx, grid.dy)

        # ── Step 7: Apply V^(n+1) BCs (Module I: physical BCs) ──────
        apply_all_velocity_bc(u, v, case.u_inf, case.v_inf, is_solid)

        # ── Step 8: Convergence monitoring ───────────────────────────
        residuals = monitor.update(
            iteration=iteration, dt=dt,
            u_new=u, u_old=u_old,
            v_new=v, v_old=v_old,
            p=p,
            pressure_residual=p_residual,
            pressure_iters=p_iters,
        )

        # ── Numerical failure detection ──────────────────────────────
        failed, fail_msg = monitor.detect_numerical_failure(u, v, p)
        if failed:
            logger.error(f"NUMERICAL FAILURE at iteration {iteration}: {fail_msg}")
            print(f"\n*** NUMERICAL FAILURE at iteration {iteration}: {fail_msg}")
            break

        # ── Logging ──────────────────────────────────────────────────
        if iteration % log_interval == 0 or iteration == 1:
            elapsed = time.time() - wall_time_start
            logger.info(
                f"iter={iteration:6d}  dt={dt:.3e}  "
                f"Vmax={dt_diag['max_velocity']:.3f}  "
                f"CFL={dt_diag['cfl_value']:.4f}  "
                f"D#={dt_diag['diffusion_number']:.4f}  "
                f"p_res={p_residual:.3e}({p_iters})  "
                f"mom_res={residuals.get('momentum', 0):.3e}  "
                f"cont_res={residuals.get('continuity', 0):.3e}  "
                f"[{elapsed:.1f}s]"
            )

        # ── Convergence check ────────────────────────────────────────
        conv_status = monitor.check_convergence()
        if conv_status['overall']:
            converged = True
            logger.info(f"CONVERGED at iteration {iteration}")
            logger.info(f"  Convergence status: {conv_status}")
            break

    # ══════════════════════════════════════════════════════════════════════
    # END OF TIME-MARCHING LOOP
    # ══════════════════════════════════════════════════════════════════════
    wall_time = time.time() - wall_time_start

    if not converged and not failed:
        logger.warning(f"NOT CONVERGED after {max_iter} iterations")
        conv_status = monitor.check_convergence()
        logger.warning(f"  Final convergence status: {conv_status}")

    # ── Post-processing ──────────────────────────────────────────────────
    velocity_magnitude = np.sqrt(u**2 + v**2)

    # Extract surface Cp data
    try:
        cp_data = get_surface_cp_data(p, grid, airfoil, RHO, case.U_inf,
                                        is_fluid=is_fluid)
    except Exception as e:
        logger.error(f"Surface Cp extraction failed: {e}")
        cp_data = None

    # ── Save results ─────────────────────────────────────────────────────
    save_solution(case_id, grid_level, grid.x, grid.y, u, v, p,
                  velocity_magnitude)

    if monitor.residual_history:
        save_convergence_history(monitor.residual_history, result_dir)

    if cp_data is not None:
        save_cp_surface(cp_data, result_dir)

    # Summary
    final_status = 'CONVERGED' if converged else ('FAILED' if failed else 'NOT CONVERGED')
    summary = {
        'case_id': case_id,
        'grid_level': grid_level,
        'mach': case.mach,
        'alpha_deg': case.alpha_deg,
        'U_inf': case.U_inf,
        'Re_c': case.Re_c,
        'status': final_status,
        'iterations': iteration,
        'max_iter_setting': max_iter,
        'wall_time_seconds': wall_time,
        'final_pressure_residual': float(p_residual),
        'final_momentum_residual': float(residuals.get('momentum', -1)),
        'final_continuity_residual': float(residuals.get('continuity', -1)),
        'convergence_details': conv_status,
    }
    if cp_data is not None and 'cp_025' in residuals:
        summary['Cp_025'] = float(residuals.get('cp_025', 0))
        summary['Cp_075'] = float(residuals.get('cp_075', 0))

    save_summary(summary, result_dir)
    logger.info(f"Results saved to {result_dir}")

    # ── Generate figures ─────────────────────────────────────────────────
    try:
        generate_all_figures(
            grid.x, grid.y, u, v, p, cp_data,
            monitor.residual_history, case, result_dir, is_fluid, airfoil
        )
        logger.info("Figures generated")
    except Exception as e:
        logger.error(f"Figure generation failed: {e}")

    # ── Return result ────────────────────────────────────────────────────
    result = {
        'u': u, 'v': v, 'p': p,
        'velocity_magnitude': velocity_magnitude,
        'cp_data': cp_data,
        'convergence_info': conv_status,
        'residual_history': monitor.residual_history,
        'summary': summary,
        'grid': grid,
        'case': case,
        'is_fluid': is_fluid,
    }

    print(f"\n{'='*60}")
    print(f"Case {case_id} ({grid_level}): {final_status}")
    print(f"  Iterations: {iteration}  Wall time: {wall_time:.1f}s")
    print(f"  Pressure residual: {p_residual:.3e}")
    print(f"  Momentum residual: {residuals.get('momentum', -1):.3e}")
    print(f"  Continuity residual: {residuals.get('continuity', -1):.3e}")
    print(f"{'='*60}\n")

    return result


# ──────────────────────────────────────────────────────────────────────────
# CLI interface
# ──────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='AAT1 NACA 0012 2-D Incompressible Viscous CFD Solver'
    )
    parser.add_argument('--case', type=str, default='C1',
                        help='Case ID (C1-C9) or "all" for all cases')
    parser.add_argument('--grid', type=str, default='medium',
                        choices=['coarse', 'medium', 'fine'],
                        help='Grid refinement level')
    parser.add_argument('--max-iter', type=int, default=None,
                        help='Override max outer iterations')
    parser.add_argument('--dev', action='store_true',
                        help=f'Development mode: limit to {DEV_OUTER_ITER} iterations')
    parser.add_argument('--log-interval', type=int, default=100,
                        help='Print diagnostics every N iterations')
    parser.add_argument('--grid-study', action='store_true',
                        help='Run C5 coarse/medium/fine grid study')
    args = parser.parse_args()

    if args.dev and args.max_iter is None:
        args.max_iter = DEV_OUTER_ITER
        print(f"*** DEVELOPMENT MODE: max_iter = {DEV_OUTER_ITER} ***")
        print(f"*** This does NOT establish AAT1 convergence. ***")
        print(f"*** Final results require max_iter = {MAX_OUTER_ITER}. ***\n")

    if args.grid_study:
        print("=" * 60)
        print("C5 THREE-GRID REFINEMENT STUDY")
        print("=" * 60)
        results = {}
        for level in ['coarse', 'medium', 'fine']:
            print(f"\n--- Running C5 on {level} grid ---")
            results[level] = run_case('C5', grid_level=level,
                                      max_iter=args.max_iter,
                                      log_interval=args.log_interval)
        # Grid study comparison would be done in verification.py
        return

    if args.case.lower() == 'all':
        for cid in ALL_CASES:
            print(f"\n{'#'*60}")
            print(f"# Running Case {cid}")
            print(f"{'#'*60}")
            run_case(cid, grid_level=args.grid,
                     max_iter=args.max_iter,
                     log_interval=args.log_interval)
    else:
        run_case(args.case, grid_level=args.grid,
                 max_iter=args.max_iter,
                 log_interval=args.log_interval)


if __name__ == '__main__':
    main()
