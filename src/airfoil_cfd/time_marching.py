import numpy as np
from typing import Tuple, Dict

# Module III: Time-marching / fractional-step method.
# AAT1-specific requirements are handled in the main solver and BC modules.

from finite_difference import (
    ddx,
    ddy,
    laplacian,
    gradient_x,
    gradient_y,
)
from config import VELOCITY_EPSILON

def compute_dt(u: np.ndarray, v: np.ndarray, dx: float, dy: float, nu: float, cfl: float = 0.25) -> Tuple[float, Dict[str, float]]:
    """
    Computes the adaptive time step based on CFL and diffusion criteria.
    Module III: Stability — adaptive time step.
    
    Args:
        u: Velocity in x-direction, shape (Nx, Ny).
        v: Velocity in y-direction, shape (Nx, Ny).
        dx: Grid spacing in x.
        dy: Grid spacing in y.
        nu: Kinematic viscosity.
        cfl: Desired Courant-Friedrichs-Lewy (CFL) number.
        
    Returns:
        dt: The computed time step.
        diagnostics: A dictionary containing max_velocity, cfl_value, and diffusion_number.
    """
    # Compute the magnitude of the velocity vector |V| = sqrt(u^2 + v^2)
    # Use VELOCITY_EPSILON to avoid division by zero.
    V_mag = np.sqrt(u**2 + v**2)
    max_velocity = np.max(V_mag)
    
    # Module III: Convective stability limit.
    # dt_conv = cfl * min(dx, dy) / max(|V|, epsilon)
    dt_conv = cfl * min(dx, dy) / max(max_velocity, VELOCITY_EPSILON)
    
    # Module III: Diffusive stability limit.
    # dt_diff = cfl * min(dx^2, dy^2) / nu
    dt_diff = cfl * min(dx**2, dy**2) / nu
    
    # The actual time step is the minimum of convective and diffusive limits.
    dt = min(dt_conv, dt_diff)
    
    # Compute diagnostic information
    # cfl_value = max_velocity * dt / min(dx, dy)
    cfl_value = max_velocity * dt / min(dx, dy)
    
    # diffusion_number = nu * dt / min(dx^2, dy^2)
    diffusion_number = nu * dt / min(dx**2, dy**2)
    
    diagnostics = {
        'max_velocity': float(max_velocity),
        'cfl_value': float(cfl_value),
        'diffusion_number': float(diffusion_number)
    }
    
    return dt, diagnostics


def predictor_step(u: np.ndarray, v: np.ndarray, dt: float, dx: float, dy: float, nu: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the intermediate predicted velocity field (u_star, v_star) before pressure projection.
    Module III: Explicit time marching with central differences.
    Fractional-step velocity prediction (Chorin 1968, Kim & Moin 1985).
    
    Args:
        u: Velocity in x-direction at time step n, shape (Nx, Ny).
        v: Velocity in y-direction at time step n, shape (Nx, Ny).
        dt: Time step size.
        dx: Grid spacing in x.
        dy: Grid spacing in y.
        nu: Kinematic viscosity.
        
    Returns:
        u_star: Predicted velocity in x-direction, shape (Nx, Ny).
        v_star: Predicted velocity in y-direction, shape (Nx, Ny).
    """
    # Create copies for the predicted velocities to not modify originals
    u_star = u.copy()
    v_star = v.copy()
    
    # Extract interior velocities for the advecting velocity field
    u_interior = u[1:-1, 1:-1]
    v_interior = v[1:-1, 1:-1]
    
    # Module III: Convection (second-order central differences):
    # conv_u = u * du/dx + v * du/dy
    conv_u = u_interior * ddx(u, dx) + v_interior * ddy(u, dy)
    
    # conv_v = u * dv/dx + v * dv/dy
    conv_v = u_interior * ddx(v, dx) + v_interior * ddy(v, dy)
    
    # Module III: Diffusion (second-order central differences):
    # diff_u = nu * laplacian(u)
    diff_u = nu * laplacian(u, dx, dy)
    
    # diff_v = nu * laplacian(v)
    diff_v = nu * laplacian(v, dx, dy)
    
    # Module III: Forward Euler (explicit time marching):
    # u_star[interior] = u[interior] + dt * (-conv_u + diff_u)
    u_star[1:-1, 1:-1] = u_interior + dt * (-conv_u + diff_u)
    
    # v_star[interior] = v[interior] + dt * (-conv_v + diff_v)
    v_star[1:-1, 1:-1] = v_interior + dt * (-conv_v + diff_v)
    
    return u_star, v_star


def velocity_correction(u_star: np.ndarray, v_star: np.ndarray, p_new: np.ndarray, dt: float, rho: float, dx: float, dy: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Corrects the predicted velocity field using the pressure gradient.
    Module III: Velocity correction from projection.
    
    Args:
        u_star: Predicted velocity in x-direction, shape (Nx, Ny).
        v_star: Predicted velocity in y-direction, shape (Nx, Ny).
        p_new: New pressure field obtained from solving the Poisson equation, shape (Nx, Ny).
        dt: Time step size.
        rho: Fluid density.
        dx: Grid spacing in x.
        dy: Grid spacing in y.
        
    Returns:
        u_new: Corrected velocity in x-direction at time step n+1, shape (Nx, Ny).
        v_new: Corrected velocity in y-direction at time step n+1, shape (Nx, Ny).
    """
    # Create copies for the new velocities
    u_new = u_star.copy()
    v_new = v_star.copy()
    
    # Module III: Velocity correction from projection.
    # u^(n+1)[interior] = u*[interior] - (dt/rho) * dp/dx[interior]
    u_new[1:-1, 1:-1] = u_star[1:-1, 1:-1] - (dt / rho) * gradient_x(p_new, dx)
    
    # v^(n+1)[interior] = v*[interior] - (dt/rho) * dp/dy[interior]
    v_new[1:-1, 1:-1] = v_star[1:-1, 1:-1] - (dt / rho) * gradient_y(p_new, dy)
    
    return u_new, v_new
