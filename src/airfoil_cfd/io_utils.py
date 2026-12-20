"""
File I/O utilities for the AAT1 NACA 0012 solver.
"""

import numpy as np
import json
import csv
import logging
from pathlib import Path
from dataclasses import asdict

from config import RESULTS_DIR, LOGS_DIR
from cases import get_result_dir_name


def setup_logging(case_id: str, grid_level: str = 'medium') -> logging.Logger:
    """Configure logging for a case run.

    Creates log file at LOGS_DIR / '{case_id}_{grid_level}.log'.
    Returns a configured Logger instance.
    """
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOGS_DIR / f"{case_id}_{grid_level}.log"

    logger = logging.getLogger(f"aat1_{case_id}_{grid_level}")
    logger.setLevel(logging.DEBUG)

    # Remove any existing handlers to avoid duplication on re-runs
    logger.handlers.clear()

    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.DEBUG)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s',
                            datefmt='%H:%M:%S')
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


def ensure_result_dir(case_id: str, grid_level: str = 'medium') -> Path:
    """Create results/<case_dir>/ and results/<case_dir>/figures/.

    Returns the result directory Path.
    """
    dir_name = get_result_dir_name(case_id)
    if grid_level != 'medium':
        dir_name = f"{dir_name}_{grid_level}"
    result_dir = RESULTS_DIR / dir_name
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / 'figures').mkdir(parents=True, exist_ok=True)
    return result_dir


def save_solution(case_id: str, grid_level: str,
                  x, y, u, v, p, velocity_magnitude) -> None:
    """Save solution.npz containing all field data."""
    result_dir = ensure_result_dir(case_id, grid_level)
    np.savez_compressed(
        result_dir / 'solution.npz',
        x=x, y=y, u=u, v=v, p=p,
        velocity_magnitude=velocity_magnitude,
    )


def save_case_config(case_id: str, case_def, grid_level: str,
                     result_dir: Path) -> None:
    """Save case_config.json with all case parameters."""
    # case_def is a CaseDefinition dataclass
    config = {
        'case_id': case_id,
        'grid_level': grid_level,
    }
    try:
        config.update(asdict(case_def))
    except Exception:
        # Fallback: manually extract attributes
        for attr in ['mach', 'alpha_deg', 'U_inf', 'u_inf', 'v_inf', 'Re_c']:
            config[attr] = getattr(case_def, attr, None)

    with open(result_dir / 'case_config.json', 'w') as f:
        json.dump(config, f, indent=4, default=str)


def save_convergence_history(convergence_records: list, result_dir: Path) -> None:
    """Save convergence.csv.

    Columns: iteration, dt, max_velocity, pressure_residual,
    momentum_residual, continuity_residual, Cp_monitor_025, Cp_monitor_075
    """
    if not convergence_records:
        return

    csv_file = result_dir / 'convergence.csv'

    fieldnames = [
        'iteration', 'dt', 'max_velocity',
        'pressure_residual', 'momentum_residual', 'continuity_residual',
        'Cp_monitor_025', 'Cp_monitor_075',
    ]

    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for rec in convergence_records:
            writer.writerow([
                rec.get('iteration', ''),
                rec.get('dt', ''),
                rec.get('max_velocity', ''),
                rec.get('pressure', ''),
                rec.get('momentum', ''),
                rec.get('continuity', ''),
                rec.get('cp_025', ''),
                rec.get('cp_075', ''),
            ])


def save_cp_surface(cp_data: dict, result_dir: Path) -> None:
    """Save cp_surface.csv.

    Columns: x, y, x_over_c, Cp, surface_side
    """
    csv_file = result_dir / 'cp_surface.csv'

    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x', 'y', 'x_over_c', 'Cp', 'surface_side'])

        # Upper surface
        for i in range(len(cp_data['x_upper'])):
            writer.writerow([
                cp_data['x_upper'][i],
                cp_data['y_upper'][i],
                cp_data['x_over_c_upper'][i],
                cp_data['cp_upper'][i],
                'upper',
            ])

        # Lower surface
        for i in range(len(cp_data['x_lower'])):
            writer.writerow([
                cp_data['x_lower'][i],
                cp_data['y_lower'][i],
                cp_data['x_over_c_lower'][i],
                cp_data['cp_lower'][i],
                'lower',
            ])


def save_summary(summary_dict: dict, result_dir: Path) -> None:
    """Save summary.json with convergence status, iteration count, etc."""
    with open(result_dir / 'summary.json', 'w') as f:
        json.dump(summary_dict, f, indent=4, default=str)
