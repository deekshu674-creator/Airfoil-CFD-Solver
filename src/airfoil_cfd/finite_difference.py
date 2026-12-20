"""
Spatial Finite-Difference Discretization Operators for 2-D Incompressible Navier-Stokes Solver.

====================================================================================================
COURSE CONCEPTS VS. AAT1 IMPLEMENTATION SPECIFICATION
====================================================================================================
[Module III Course Concept: Spatial Finite-Difference Formulations]
- Governed by Taylor series expansion of continuous field variables on uniform Cartesian grids.
- All spatial derivatives employ pure SECOND-ORDER CENTRAL DIFFERENCES:
    Truncation error: O(dx^2) in x, O(dy^2) in y.
- Non-dissipative formulation: Central differencing possesses zero numerical diffusion (unlike
  first-order upwind schemes). No artificial viscosity or upwind stabilization is introduced;
  fluid dissipation is strictly governed by physical viscous diffusion (nu = 1/Re).

[AAT1 Solver Architecture Specification]
- Grid Indexing Convention:
    2-D arrays are structured as phi[i, j], where index i corresponds to the x-coordinate (axis 0)
    and index j corresponds to the y-coordinate (axis 1).
    Full domain array shape: (Nx, Ny).
- Common Interior Domain Convention:
    Every operator in this module evaluates spatial derivatives exclusively on the interior nodes:
        i in [1, Nx - 2]  (Python slice: 1:-1)
        j in [1, Ny - 2]  (Python slice: 1:-1)
    All operators return arrays of uniform shape: (Nx - 2, Ny - 2).
    This design allows direct algebraic combination of convection, diffusion, and pressure gradient
    terms across the momentum predictor and projection stages without index or shape mismatch.
- Boundary Value Handling:
    Boundary nodes (i = 0, i = Nx - 1, j = 0, j = Ny - 1) serve as Dirichlet/Neumann stencils
    for interior evaluations. Boundary values are updated and enforced separately by boundary
    condition routines; they are never modified or synthesized within these operators.
====================================================================================================
"""

import numpy as np


def ddx(phi: np.ndarray, dx: float) -> np.ndarray:
    """Compute the second-order central difference d(phi)/dx on the interior grid.

    [Course Concept - Module III]:
    Derived from subtracting the backward Taylor series expansion from the forward expansion:
        phi(x + dx, y) = phi(x, y) + dx * dphi/dx + (dx^2 / 2) * d2phi/dx2 + O(dx^3)
        phi(x - dx, y) = phi(x, y) - dx * dphi/dx + (dx^2 / 2) * d2phi/dx2 - O(dx^3)
    Subtracting yields:
        dphi/dx|_{i,j} = (phi[i+1, j] - phi[i-1, j]) / (2 * dx) + O(dx^2)

    [Governing Equations]:
    Represents the spatial gradient in the x-direction:
    - Non-linear momentum advection terms: u * du/dx, v * du/dx.
    - Continuity equation for incompressibility: du/dx + dv/dy = 0.

    [AAT1 Implementation]:
    Operates on full grid array of shape (Nx, Ny) and returns the common interior
    representation of shape (Nx-2, Ny-2) matching coordinates [1:Nx-1, 1:Ny-1].

    Parameters
    ----------
    phi : np.ndarray
        2-D scalar or velocity field of shape (Nx, Ny) with phi[i, j] at (x[i], y[j]).
    dx : float
        Uniform grid spacing in the x-direction (dx > 0).

    Returns
    -------
    np.ndarray
        Second-order central difference d(phi)/dx on the interior domain, shape (Nx-2, Ny-2).
    """
    # Second-order central difference along axis 0 (x-direction) on interior j in [1, Ny-2]
    # phi[2:, 1:-1] corresponds to phi[i+1, j]
    # phi[:-2, 1:-1] corresponds to phi[i-1, j]
    return (phi[2:, 1:-1] - phi[:-2, 1:-1]) / (2.0 * dx)


def ddy(phi: np.ndarray, dy: float) -> np.ndarray:
    """Compute the second-order central difference d(phi)/dy on the interior grid.

    [Course Concept - Module III]:
    Derived from subtracting the backward Taylor series expansion from the forward expansion:
        phi(x, y + dy) = phi(x, y) + dy * dphi/dy + (dy^2 / 2) * d2phi/dy2 + O(dy^3)
        phi(x, y - dy) = phi(x, y) - dy * dphi/dy + (dy^2 / 2) * d2phi/dy2 - O(dy^3)
    Subtracting yields:
        dphi/dy|_{i,j} = (phi[i, j+1] - phi[i, j-1]) / (2 * dy) + O(dy^2)

    [Governing Equations]:
    Represents the spatial gradient in the y-direction:
    - Non-linear momentum advection terms: u * dv/dy, v * dv/dy.
    - Continuity equation for incompressibility: du/dx + dv/dy = 0.

    [AAT1 Implementation]:
    Operates on full grid array of shape (Nx, Ny) and returns the common interior
    representation of shape (Nx-2, Ny-2) matching coordinates [1:Nx-1, 1:Ny-1].

    Parameters
    ----------
    phi : np.ndarray
        2-D scalar or velocity field of shape (Nx, Ny) with phi[i, j] at (x[i], y[j]).
    dy : float
        Uniform grid spacing in the y-direction (dy > 0).

    Returns
    -------
    np.ndarray
        Second-order central difference d(phi)/dy on the interior domain, shape (Nx-2, Ny-2).
    """
    # Second-order central difference along axis 1 (y-direction) on interior i in [1, Nx-2]
    # phi[1:-1, 2:] corresponds to phi[i, j+1]
    # phi[1:-1, :-2] corresponds to phi[i, j-1]
    return (phi[1:-1, 2:] - phi[1:-1, :-2]) / (2.0 * dy)


def d2dx2(phi: np.ndarray, dx: float) -> np.ndarray:
    """Compute the second-order central difference d^2(phi)/dx^2 on the interior grid.

    [Course Concept - Module III]:
    Derived by summing the forward and backward Taylor series expansions:
        phi(x + dx, y) = phi(x, y) + dx * dphi/dx + (dx^2 / 2) * d2phi/dx2 + (dx^3 / 6) * d3phi/dx3 + O(dx^4)
        phi(x - dx, y) = phi(x, y) - dx * dphi/dx + (dx^2 / 2) * d2phi/dx2 - (dx^3 / 6) * d3phi/dx3 + O(dx^4)
    Adding the expansions cancels odd-order derivatives:
        phi(x + dx, y) + phi(x - dx, y) = 2 * phi(x, y) + dx^2 * d2phi/dx2 + O(dx^4)
    Rearranging yields the 3-point central second derivative stencil:
        d2phi/dx2|_{i,j} = (phi[i+1, j] - 2 * phi[i, j] + phi[i-1, j]) / (dx^2) + O(dx^2)

    [Governing Equations]:
    Represents 1-D curvature and viscous diffusion along x:
    - Viscous stress component in momentum: nu * d2u/dx2, nu * d2v/dx2.
    - x-component of the pressure Poisson equation: d2p/dx2.

    [AAT1 Implementation]:
    Operates on full grid array of shape (Nx, Ny) and returns the common interior
    representation of shape (Nx-2, Ny-2) matching coordinates [1:Nx-1, 1:Ny-1].

    Parameters
    ----------
    phi : np.ndarray
        2-D scalar or velocity field of shape (Nx, Ny) with phi[i, j] at (x[i], y[j]).
    dx : float
        Uniform grid spacing in the x-direction (dx > 0).

    Returns
    -------
    np.ndarray
        Second-order central difference d^2(phi)/dx^2 on the interior domain, shape (Nx-2, Ny-2).
    """
    # 3-point central second derivative stencil along axis 0
    # phi[2:, 1:-1]   corresponds to phi[i+1, j]
    # phi[1:-1, 1:-1] corresponds to phi[i, j]
    # phi[:-2, 1:-1]  corresponds to phi[i-1, j]
    return (phi[2:, 1:-1] - 2.0 * phi[1:-1, 1:-1] + phi[:-2, 1:-1]) / (dx**2)


def d2dy2(phi: np.ndarray, dy: float) -> np.ndarray:
    """Compute the second-order central difference d^2(phi)/dy^2 on the interior grid.

    [Course Concept - Module III]:
    Derived by summing the forward and backward Taylor series expansions in y:
        phi(x, y + dy) = phi(x, y) + dy * dphi/dy + (dy^2 / 2) * d2phi/dy2 + (dy^3 / 6) * d3phi/dy3 + O(dy^4)
        phi(x, y - dy) = phi(x, y) - dy * dphi/dy + (dy^2 / 2) * d2phi/dy2 - (dy^3 / 6) * d3phi/dy3 + O(dy^4)
    Adding the expansions cancels odd-order derivatives:
        phi(x, y + dy) + phi(x, y - dy) = 2 * phi(x, y) + dy^2 * d2phi/dy2 + O(dy^4)
    Rearranging yields the 3-point central second derivative stencil:
        d2phi/dy2|_{i,j} = (phi[i, j+1] - 2 * phi[i, j] + phi[i, j-1]) / (dy^2) + O(dy^2)

    [Governing Equations]:
    Represents 1-D curvature and viscous diffusion along y:
    - Viscous stress component in momentum: nu * d2u/dy2, nu * d2v/dy2.
    - y-component of the pressure Poisson equation: d2p/dy2.

    [AAT1 Implementation]:
    Operates on full grid array of shape (Nx, Ny) and returns the common interior
    representation of shape (Nx-2, Ny-2) matching coordinates [1:Nx-1, 1:Ny-1].

    Parameters
    ----------
    phi : np.ndarray
        2-D scalar or velocity field of shape (Nx, Ny) with phi[i, j] at (x[i], y[j]).
    dy : float
        Uniform grid spacing in the y-direction (dy > 0).

    Returns
    -------
    np.ndarray
        Second-order central difference d^2(phi)/dy^2 on the interior domain, shape (Nx-2, Ny-2).
    """
    # 3-point central second derivative stencil along axis 1
    # phi[1:-1, 2:]   corresponds to phi[i, j+1]
    # phi[1:-1, 1:-1] corresponds to phi[i, j]
    # phi[1:-1, :-2]  corresponds to phi[i, j-1]
    return (phi[1:-1, 2:] - 2.0 * phi[1:-1, 1:-1] + phi[1:-1, :-2]) / (dy**2)


def laplacian(phi: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Compute the 2-D Laplacian operator nabla^2(phi) on the interior grid.

    [Course Concept - Module III]:
    The 2-D Laplacian is the sum of unmixed second spatial derivatives:
        nabla^2(phi) = d2phi/dx2 + d2phi/dy2
    Combining the second-order central difference stencils produces the standard 5-point star stencil:
        nabla^2(phi)|_{i,j} = (phi[i+1, j] - 2*phi[i, j] + phi[i-1, j]) / dx^2
                            + (phi[i, j+1] - 2*phi[i, j] + phi[i, j-1]) / dy^2 + O(dx^2, dy^2)

    [Governing Equations]:
    - Viscous diffusion in the incompressible Navier-Stokes momentum equations:
        nu * nabla^2(u) = nu * (d2u/dx2 + d2u/dy2)
        nu * nabla^2(v) = nu * (d2v/dx2 + d2v/dy2)
      where nu = 1 / Re is the kinematic viscosity.
    - Elliptic pressure Poisson equation enforcing zero velocity divergence:
        nabla^2(p) = S_p

    [AAT1 Implementation]:
    Combines d2dx2 and d2dy2. Both return (Nx-2, Ny-2) arrays; the sum inherits
    identical interior domain dimensions without padding or trimming.

    Parameters
    ----------
    phi : np.ndarray
        2-D scalar or velocity field of shape (Nx, Ny) with phi[i, j] at (x[i], y[j]).
    dx : float
        Uniform grid spacing in the x-direction (dx > 0).
    dy : float
        Uniform grid spacing in the y-direction (dy > 0).

    Returns
    -------
    np.ndarray
        Evaluated Laplacian nabla^2(phi) on the interior domain, shape (Nx-2, Ny-2).
    """
    # Sum of second-order unmixed derivatives: d2phi/dx2 + d2phi/dy2
    return d2dx2(phi, dx) + d2dy2(phi, dy)


def divergence(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Compute the 2-D velocity divergence div(u) = du/dx + dv/dy on the interior grid.

    [Course Concept - Module III]:
    Evaluated using second-order central differences on the interior grid:
        div(u)|_{i,j} = (u[i+1, j] - u[i-1, j]) / (2 * dx)
                      + (v[i, j+1] - v[i, j-1]) / (2 * dy) + O(dx^2, dy^2)

    [Governing Equations]:
    - Incompressible continuity equation:
        nabla . u = du/dx + dv/dy = 0
    - Projection / Fractional-Step method:
        The divergence of the intermediate predicted velocity field u* acts as the volumetric
        source term driving the pressure Poisson equation:
            nabla^2(p^{n+1}) = (rho / dt) * nabla . u*

    [AAT1 Implementation]:
    Computes ddx(u, dx) + ddy(v, dy), yielding shape (Nx-2, Ny-2).

    Parameters
    ----------
    u : np.ndarray
        x-velocity component array of shape (Nx, Ny).
    v : np.ndarray
        y-velocity component array of shape (Nx, Ny).
    dx : float
        Uniform grid spacing in the x-direction (dx > 0).
    dy : float
        Uniform grid spacing in the y-direction (dy > 0).

    Returns
    -------
    np.ndarray
        Velocity field divergence on the interior domain, shape (Nx-2, Ny-2).
    """
    # Exact incompressibility constraint: du/dx + dv/dy
    return ddx(u, dx) + ddy(v, dy)


def gradient_x(p: np.ndarray, dx: float) -> np.ndarray:
    """Compute the x-component of the pressure gradient dp/dx on the interior grid.

    [Course Concept - Module III]:
    Second-order central difference along x:
        dp/dx|_{i,j} = (p[i+1, j] - p[i-1, j]) / (2 * dx) + O(dx^2)

    [Governing Equations]:
    - Momentum equation driving acceleration along x:
        -(1 / rho) * dp/dx
    - Velocity projection update step:
        u^{n+1} = u* - (dt / rho) * dp/dx

    [AAT1 Implementation]:
    Equivalent to ddx(p, dx), returning shape (Nx-2, Ny-2).

    Parameters
    ----------
    p : np.ndarray
        Pressure field array of shape (Nx, Ny).
    dx : float
        Uniform grid spacing in the x-direction (dx > 0).

    Returns
    -------
    np.ndarray
        x-component of the pressure gradient dp/dx on the interior domain, shape (Nx-2, Ny-2).
    """
    # Pressure gradient along x driving momentum balance
    return ddx(p, dx)


def gradient_y(p: np.ndarray, dy: float) -> np.ndarray:
    """Compute the y-component of the pressure gradient dp/dy on the interior grid.

    [Course Concept - Module III]:
    Second-order central difference along y:
        dp/dy|_{i,j} = (p[i, j+1] - p[i, j-1]) / (2 * dy) + O(dy^2)

    [Governing Equations]:
    - Momentum equation driving acceleration along y:
        -(1 / rho) * dp/dy
    - Velocity projection update step:
        v^{n+1} = v* - (dt / rho) * dp/dy

    [AAT1 Implementation]:
    Equivalent to ddy(p, dy), returning shape (Nx-2, Ny-2).

    Parameters
    ----------
    p : np.ndarray
        Pressure field array of shape (Nx, Ny).
    dy : float
        Uniform grid spacing in the y-direction (dy > 0).

    Returns
    -------
    np.ndarray
        y-component of the pressure gradient dp/dy on the interior domain, shape (Nx-2, Ny-2).
    """
    # Pressure gradient along y driving momentum balance
    return ddy(p, dy)
