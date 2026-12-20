"""
Geometry module for reading, scaling, and processing the NACA 0012 airfoil.
"""

import numpy as np
import scipy.interpolate
from dataclasses import dataclass
from typing import Tuple
from config import GEOMETRY_SCALE, CHORD


@dataclass
class AirfoilGeometry:
    """
    Data structure containing airfoil geometry information.
    """
    x_raw: np.ndarray
    y_raw: np.ndarray
    x_phys: np.ndarray
    y_phys: np.ndarray
    x_upper: np.ndarray
    y_upper: np.ndarray
    x_lower: np.ndarray
    y_lower: np.ndarray
    chord: float
    le_pos: Tuple[float, float]
    te_pos: Tuple[float, float]
    upper_interp: scipy.interpolate.interp1d
    lower_interp: scipy.interpolate.interp1d


def load_airfoil(filepath: str) -> AirfoilGeometry:
    """
    Reads the NACA 0012 geometry from file, scales it, and creates interpolators.
    """
    # Read raw data, ignoring comments starting with '#'
    data = np.loadtxt(filepath, comments='#')
    
    # Extract x and y coordinates (3rd and 4th columns)
    x_raw = data[:, 2]
    y_raw = data[:, 3]
    
    # Scale coordinates
    x_phys = x_raw * GEOMETRY_SCALE
    y_phys = y_raw * GEOMETRY_SCALE
    
    # Detect Leading Edge (LE) and Trailing Edge (TE) geometrically
    le_idx = np.argmin(x_phys)
    te_idx = np.argmax(x_phys)
    
    le_pos = (x_phys[le_idx], y_phys[le_idx])
    te_pos = (x_phys[te_idx], y_phys[te_idx])
    
    chord_length = te_pos[0] - le_pos[0]
    
    # Split upper and lower surfaces
    # The airfoil data goes from LE along the upper surface to TE, then back along the lower surface to LE.
    # We walk from LE, upper is y >= 0 toward max x, lower is y <= 0 from max x back to LE.
    
    # It might be safer to split by the LE and TE indices.
    # Assuming standard format: starts at LE, goes to TE (upper), goes back to LE (lower)
    
    if le_idx < te_idx:
        part1_x = x_phys[le_idx:te_idx+1]
        part1_y = y_phys[le_idx:te_idx+1]
        part2_x = np.concatenate((x_phys[te_idx:], x_phys[:le_idx+1]))
        part2_y = np.concatenate((y_phys[te_idx:], y_phys[:le_idx+1]))
    else:
        part1_x = x_phys[te_idx:le_idx+1]
        part1_y = y_phys[te_idx:le_idx+1]
        part2_x = np.concatenate((x_phys[le_idx:], x_phys[:te_idx+1]))
        part2_y = np.concatenate((y_phys[le_idx:], y_phys[:te_idx+1]))

    # Identify which is upper and which is lower
    if np.mean(part1_y) > np.mean(part2_y):
        x_upper, y_upper = part1_x, part1_y
        x_lower, y_lower = part2_x, part2_y
    else:
        x_upper, y_upper = part2_x, part2_y
        x_lower, y_lower = part1_x, part1_y
        
    # Sort for interpolation (x must be strictly increasing)
    sort_upper = np.argsort(x_upper)
    x_upper = x_upper[sort_upper]
    y_upper = y_upper[sort_upper]
    
    # Ensure unique x for interpolation
    x_upper, unique_idx_upper = np.unique(x_upper, return_index=True)
    y_upper = y_upper[unique_idx_upper]
    
    sort_lower = np.argsort(x_lower)
    x_lower = x_lower[sort_lower]
    y_lower = y_lower[sort_lower]

    x_lower, unique_idx_lower = np.unique(x_lower, return_index=True)
    y_lower = y_lower[unique_idx_lower]

    # Create interpolators
    upper_interp = scipy.interpolate.interp1d(x_upper, y_upper, kind='linear', bounds_error=False, fill_value=0.0)
    lower_interp = scipy.interpolate.interp1d(x_lower, y_lower, kind='linear', bounds_error=False, fill_value=0.0)
    
    return AirfoilGeometry(
        x_raw=x_raw, y_raw=y_raw,
        x_phys=x_phys, y_phys=y_phys,
        x_upper=x_upper, y_upper=y_upper,
        x_lower=x_lower, y_lower=y_lower,
        chord=chord_length,
        le_pos=le_pos, te_pos=te_pos,
        upper_interp=upper_interp, lower_interp=lower_interp
    )


def classify_cells(x_1d: np.ndarray, y_1d: np.ndarray, airfoil: AirfoilGeometry) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    AAT1 ASSIGNMENT-SPECIFIC: curved-wall treatment on Cartesian grid
    Determines is_fluid, is_solid, and near_wall boolean masks.
    
    Args:
        x_1d: 1D array of x coordinates (Nx,)
        y_1d: 1D array of y coordinates (Ny,)
        airfoil: AirfoilGeometry object
        
    Returns:
        is_fluid: (Nx, Ny) boolean mask, True for fluid cells
        is_solid: (Nx, Ny) boolean mask, True for solid cells inside the airfoil
        near_wall: (Nx, Ny) boolean mask, True for fluid cells adjacent to solid cells
    """
    Nx = len(x_1d)
    Ny = len(y_1d)
    
    # Create 2D meshgrid (ij indexing corresponds to x_1d[i], y_1d[j])
    X, Y = np.meshgrid(x_1d, y_1d, indexing='ij')
    
    is_solid = np.zeros((Nx, Ny), dtype=bool)
    
    # A point (x,y) is inside the airfoil if: x_le <= x <= x_te AND y_lower(x) <= y <= y_upper(x)
    x_le = airfoil.le_pos[0]
    x_te = airfoil.te_pos[0]
    
    # We evaluate upper and lower surfaces only within the chord range
    in_x_range = (X >= x_le) & (X <= x_te)
    
    # Calculate interpolated bounds for the points in range
    y_up = airfoil.upper_interp(X[in_x_range])
    y_low = airfoil.lower_interp(X[in_x_range])
    
    # Check y range
    y_in_range = (Y[in_x_range] >= y_low) & (Y[in_x_range] <= y_up)
    
    # Update is_solid
    is_solid[in_x_range] = y_in_range
    
    is_fluid = ~is_solid
    
    # Identify near_wall cells (fluid cells adjacent to solid cells)
    near_wall = np.zeros((Nx, Ny), dtype=bool)
    
    # We check the 4 neighbors (i+1, i-1, j+1, j-1)
    # A fluid cell is near a wall if it is fluid and at least one neighbor is solid
    
    # Shift arrays to find neighbors
    solid_left = np.roll(is_solid, 1, axis=0)
    solid_left[0, :] = False  # Boundary
    
    solid_right = np.roll(is_solid, -1, axis=0)
    solid_right[-1, :] = False
    
    solid_down = np.roll(is_solid, 1, axis=1)
    solid_down[:, 0] = False
    
    solid_up = np.roll(is_solid, -1, axis=1)
    solid_up[:, -1] = False
    
    adjacent_to_solid = solid_left | solid_right | solid_down | solid_up
    
    near_wall = is_fluid & adjacent_to_solid
    
    return is_fluid, is_solid, near_wall
