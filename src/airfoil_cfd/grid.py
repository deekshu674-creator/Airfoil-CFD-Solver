"""
grid.py - Uniform Cartesian Computational Grid Generator for 2D Incompressible CFD.

Grid Convention:
----------------
- i indexes the x-direction (streamwise coordinate), j indexes the y-direction (transverse coordinate).
- Discrete 1D coordinate vectors:
    x[i] = X_MIN + i * dx  for i = 0, 1, ..., Nx - 1
    y[j] = Y_MIN + j * dy  for j = 0, 1, ..., Ny - 1
- Field arrays have shape (Nx, Ny):
    phi[i, j] = value of field phi at physical position (x[i], y[j])
- Meshgrid arrays for plotting and spatial evaluation:
    X[i, j] = x[i]
    Y[i, j] = y[j]
  Constructed via np.meshgrid(x, y, indexing='ij') such that shapes are strictly (Nx, Ny).

Course Concepts vs. AAT1 Specification:
---------------------------------------
- Course Concepts (Module I: Discretization on Structured Cartesian Grids):
  * Continuous physical domain [X_MIN, X_MAX] x [Y_MIN, Y_MAX] is discretized into a uniform
    node-centered Cartesian lattice.
  * Uniform grid spacings dx and dy enable second-order central difference operators:
      d(phi)/dx |_{i,j} = (phi[i+1, j] - phi[i-1, j]) / (2 * dx) + O(dx^2)
      d(phi)/dy |_{i,j} = (phi[i, j+1] - phi[i, j-1]) / (2 * dy) + O(dy^2)
      Laplacian(phi)    = (phi[i+1, j] - 2*phi[i, j] + phi[i-1, j]) / dx^2
                        + (phi[i, j+1] - 2*phi[i, j] + phi[i, j-1]) / dy^2 + O(dx^2, dy^2)
  * Strict matrix-style indexing ('ij') ensures index i maps to x and j maps to y, preventing
    transposition errors common in standard image-based Cartesian ('xy') plotting.
- AAT1-Specific Requirements:
  * Domain boundaries: X_MIN = -0.300 m, X_MAX = 0.600 m, Y_MIN = -0.300 m, Y_MAX = 0.300 m.
  * Refinement levels: 'coarse' (451 x 301), 'medium' (901 x 601), 'fine' (1801 x 1201).
  * Validations verifying exact endpoint placement and dimensional consistency.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Robust import handling for direct module execution and package-level imports
try:
    from config import X_MIN, X_MAX, Y_MIN, Y_MAX, GRID_LEVELS
except ImportError:
    try:
        from .config import X_MIN, X_MAX, Y_MIN, Y_MAX, GRID_LEVELS
    except (ImportError, ValueError):
        from AAT1_NACA0012.config import X_MIN, X_MAX, Y_MIN, Y_MAX, GRID_LEVELS

__all__ = ["Grid", "create_grid", "get_index"]


@dataclass(frozen=True)
class Grid:
    """Computational grid container for 2D Cartesian domain.

    Attributes:
        x: 1D array of node x-coordinates, shape (Nx,).
        y: 1D array of node y-coordinates, shape (Ny,).
        X: 2D meshgrid array of x-coordinates (indexing='ij'), shape (Nx, Ny).
        Y: 2D meshgrid array of y-coordinates (indexing='ij'), shape (Nx, Ny).
        dx: Uniform grid cell spacing in x-direction [m].
        dy: Uniform grid cell spacing in y-direction [m].
        Nx: Number of grid points along x-direction.
        Ny: Number of grid points along y-direction.
    """

    x: np.ndarray
    y: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    dx: float
    dy: float
    Nx: int
    Ny: int


def create_grid(grid_level: str = "medium") -> Grid:
    """Create the uniform Cartesian computational grid for a specified refinement level.

    Parameters:
        grid_level: Resolution tier, one of ('coarse', 'medium', 'fine').
                    Default is 'medium'.

    Returns:
        Grid dataclass instance containing 1D coordinate arrays, 2D meshgrids,
        cell spacings (dx, dy), and point counts (Nx, Ny).

    Raises:
        ValueError: If grid_level is unrecognized, if grid endpoints deviate from
                    domain boundaries beyond floating-point tolerance, or if
                    array sizes deviate from specified parameters.
    """
    if grid_level not in GRID_LEVELS:
        valid_keys = list(GRID_LEVELS.keys())
        raise ValueError(
            f"Invalid grid level '{grid_level}'. Valid options are: {valid_keys}"
        )

    params = GRID_LEVELS[grid_level]
    expected_Nx: int = int(params["Nx"])
    expected_Ny: int = int(params["Ny"])
    expected_dx: float = float(params["dx"])
    expected_dy: float = float(params["dy"])

    # --- Numerical Formula & Grid Generation (Module I Course Concepts) ---
    # Discretization of the 1-D coordinate lines into uniform intervals:
    # dx = (X_MAX - X_MIN) / (Nx - 1)
    # dy = (Y_MAX - Y_MIN) / (Ny - 1)
    # np.linspace satisfies:
    #   x[i] = X_MIN + i * dx  for i in {0, ..., Nx - 1}
    #   y[j] = Y_MIN + j * dy  for j in {0, ..., Ny - 1}
    x: np.ndarray = np.linspace(X_MIN, X_MAX, expected_Nx, dtype=np.float64)
    y: np.ndarray = np.linspace(Y_MIN, Y_MAX, expected_Ny, dtype=np.float64)

    # Spacings calculated directly from generated node arrays
    dx: float = float(x[1] - x[0])
    dy: float = float(y[1] - y[0])

    # --- Validation Requirements (AAT1 Specification) ---
    # 1. Validate point counts
    if len(x) != expected_Nx:
        raise ValueError(f"Generated Nx={len(x)} does not match expected Nx={expected_Nx}")
    if len(y) != expected_Ny:
        raise ValueError(f"Generated Ny={len(y)} does not match expected Ny={expected_Ny}")

    # 2. Validate domain boundaries within floating-point tolerance (tol = 1e-12)
    boundary_tol = 1e-12
    if not np.isclose(x[0], X_MIN, atol=boundary_tol):
        raise ValueError(f"Grid x[0] ({x[0]:.14e}) does not match X_MIN ({X_MIN:.14e})")
    if not np.isclose(x[-1], X_MAX, atol=boundary_tol):
        raise ValueError(f"Grid x[-1] ({x[-1]:.14e}) does not match X_MAX ({X_MAX:.14e})")
    if not np.isclose(y[0], Y_MIN, atol=boundary_tol):
        raise ValueError(f"Grid y[0] ({y[0]:.14e}) does not match Y_MIN ({Y_MIN:.14e})")
    if not np.isclose(y[-1], Y_MAX, atol=boundary_tol):
        raise ValueError(f"Grid y[-1] ({y[-1]:.14e}) does not match Y_MAX ({Y_MAX:.14e})")

    # 3. Validate calculated cell spacings against config values
    if not np.isclose(dx, expected_dx, atol=boundary_tol):
        raise ValueError(f"Calculated dx ({dx:.14e}) does not match config dx ({expected_dx:.14e})")
    if not np.isclose(dy, expected_dy, atol=boundary_tol):
        raise ValueError(f"Calculated dy ({dy:.14e}) does not match config dy ({expected_dy:.14e})")

    # --- Meshgrid Construction (Course Indexing Convention) ---
    # Using indexing='ij' ensures:
    #   X has shape (Nx, Ny) with X[i, j] = x[i]
    #   Y has shape (Nx, Ny) with Y[i, j] = y[j]
    X, Y = np.meshgrid(x, y, indexing="ij")

    return Grid(
        x=x,
        y=y,
        X=X,
        Y=Y,
        dx=dx,
        dy=dy,
        Nx=expected_Nx,
        Ny=expected_Ny,
    )


def get_index(x_val: float, x_array: np.ndarray) -> int:
    """Find the nearest grid index for a physical coordinate.

    Determines the integer index i that minimizes the Euclidean distance:
        |x_array[i] - x_val|

    Parameters:
        x_val: Physical coordinate to locate along the 1D grid.
        x_array: 1D array of grid coordinates, shape (N,).

    Returns:
        Nearest grid index as an integer.

    Raises:
        ValueError: If x_array is not a non-empty 1D array.
    """
    if x_array.ndim != 1 or len(x_array) == 0:
        raise ValueError("x_array must be a non-empty 1D numpy array.")

    # argmin of absolute difference yields nearest node index
    nearest_idx = int(np.argmin(np.abs(x_array - float(x_val))))
    return nearest_idx
