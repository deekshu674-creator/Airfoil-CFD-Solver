import numpy as np
from config import (
    CP_MONITOR_POSITIONS, CP_MONITOR_WINDOW, CP_MONITOR_TOL,
    VELOCITY_EPSILON, MOMENTUM_TOL, CONTINUITY_TOL, PRESSURE_TOL,
    MASS_IMBALANCE_TOL
)
from finite_difference import divergence

# =============================================================================
# Section 1 - Theoretical Convergence (Module III: iterative convergence)
# =============================================================================

def compute_momentum_residual(u_new, u_old, v_new, v_old, dt):
    """
    Normalized L2 solution-change residual (steady-state indicator).
    R_mom = sqrt( ||u_new - u_old||_2^2 + ||v_new - v_old||_2^2 ) / (dt * U_ref)
    We use max(|u_new|, |v_new|) as U_ref for normalization, or U_inf.
    For interior points only.
    """
    diff_u = u_new[1:-1, 1:-1] - u_old[1:-1, 1:-1]
    diff_v = v_new[1:-1, 1:-1] - v_old[1:-1, 1:-1]
    
    l2_diff = np.sqrt(np.sum(diff_u**2 + diff_v**2))
    
    u_int = u_new[1:-1, 1:-1]
    v_int = v_new[1:-1, 1:-1]
    l2_ref = max(np.sqrt(np.sum(u_int**2 + v_int**2)), VELOCITY_EPSILON)
    
    return l2_diff / (dt * l2_ref)

def compute_continuity_residual(u, v, dx, dy):
    """
    Normalized L2 continuity residual (divergence of velocity).
    R_cont = || du/dx + dv/dy ||_2 / (U_ref / L_ref)
    """
    div = divergence(u, v, dx, dy)
    l2_div = np.sqrt(np.sum(div**2))
    
    u_int = u[1:-1, 1:-1]
    v_int = v[1:-1, 1:-1]
    l2_ref = max(np.sqrt(np.sum(u_int**2 + v_int**2)), VELOCITY_EPSILON)
    
    # Characteristic length is approx dx
    return l2_div / (l2_ref / dx)

# =============================================================================
# Section 2 - AAT1 ASSIGNMENT-SPECIFIC VERIFICATION
# =============================================================================
# These are NOT Module I-III concepts.
# They are prescribed by the AAT1 assignment specification.

def check_mass_flow_imbalance(u, v, dx, dy, u_inf, v_inf, grid):
    """
    Mass-flow imbalance <= 0.10%
    Compare mass flux in through left/top/bottom to mass flux out through right.
    Return relative imbalance as fraction.
    In 2D, mass flow ~ U * area.
    """
    # Inflow (left: u>0, top: v<0, bottom: v>0)
    # This is a simplified check.
    mass_in_left = np.sum(u[0, :]) * dy 
    mass_in_bottom = np.sum(v[:, 0]) * dx 
    mass_in_top = np.sum(-v[:, -1]) * dx 
    
    mass_out_right = np.sum(u[-1, :]) * dy 
    
    total_in = mass_in_left
    if mass_in_bottom > 0: total_in += mass_in_bottom
    if mass_in_top > 0: total_in += mass_in_top
    
    total_out = mass_out_right
    if mass_in_bottom < 0: total_out -= mass_in_bottom
    if mass_in_top < 0: total_out -= mass_in_top
        
    imbalance = abs(total_in - total_out) / max(total_in, 1e-10)
    return imbalance

def update_cp_monitors(cp_history_025, cp_history_075, p, grid, airfoil, rho, U_inf, dx, dy):
    """
    Track Cp at x=0.025m and x=0.075m.
    Append current values to history lists.
    """
    # Assuming grid has a method get_index(x, y) or x array
    # and we find the point on the surface.
    idx_025 = np.argmin(np.abs(grid.x - 0.025))
    idx_075 = np.argmin(np.abs(grid.x - 0.075))
    
    # We find a point on the airfoil surface. Let's take the centerline j index for simplicity
    j_mid = len(grid.y) // 2
    
    # Cp = p_gauge / (0.5 * rho * U_inf^2)
    cp_025 = p[idx_025, j_mid] / (0.5 * rho * U_inf**2)
    cp_075 = p[idx_075, j_mid] / (0.5 * rho * U_inf**2)
    
    cp_history_025.append(cp_025)
    cp_history_075.append(cp_075)

def check_cp_convergence(cp_history, window=500, tol=0.001):
    """
    Check if Cp changes by less than 0.10% over last 'window' iterations.
    Returns True if converged.
    """
    if len(cp_history) < window:
        return False
    recent_history = cp_history[-window:]
    max_val = np.max(recent_history)
    min_val = np.min(recent_history)
    
    if abs(max_val) < 1e-6:
        return False
        
    change = (max_val - min_val) / abs(max_val)
    return change <= tol


class ConvergenceMonitor:
    def __init__(self, grid, airfoil, rho, U_inf, dx, dy, u_inf, v_inf,
                 momentum_tol=MOMENTUM_TOL, continuity_tol=CONTINUITY_TOL, 
                 pressure_tol=PRESSURE_TOL, mass_tol=MASS_IMBALANCE_TOL, 
                 cp_tol=CP_MONITOR_TOL, cp_window=CP_MONITOR_WINDOW):
        self.grid = grid
        self.airfoil = airfoil
        self.rho = rho
        self.U_inf = U_inf
        self.dx = dx
        self.dy = dy
        self.u_inf = u_inf
        self.v_inf = v_inf
        
        self.momentum_tol = momentum_tol
        self.continuity_tol = continuity_tol
        self.pressure_tol = pressure_tol
        self.mass_tol = mass_tol
        self.cp_tol = cp_tol
        self.cp_window = cp_window
        
        self.cp_history_025 = []
        self.cp_history_075 = []
        self.residual_history = []  # list of dicts per iteration

    def update(self, iteration, dt, u_new, u_old, v_new, v_old, p, pressure_residual, pressure_iters):
        """
        Called each outer iteration. Computes all residuals, updates histories.
        Detects NaN/Inf.
        Returns dict with all residual values.
        """
        mom_res = compute_momentum_residual(u_new, u_old, v_new, v_old, dt)
        cont_res = compute_continuity_residual(u_new, v_new, self.dx, self.dy)
        
        mass_imb = check_mass_flow_imbalance(u_new, v_new, self.dx, self.dy, self.u_inf, self.v_inf, self.grid)
        
        update_cp_monitors(self.cp_history_025, self.cp_history_075, p, 
                           self.grid, self.airfoil, self.rho, 
                           self.U_inf, self.dx, self.dy)
                           
        res_dict = {
            'iteration': iteration,
            'momentum': mom_res,
            'continuity': cont_res,
            'pressure': pressure_residual,
            'pressure_iters': pressure_iters,
            'mass_imbalance': mass_imb,
            'cp_025': self.cp_history_025[-1],
            'cp_075': self.cp_history_075[-1]
        }
        self.residual_history.append(res_dict)
        return res_dict

    def check_convergence(self):
        """
        Returns structured diagnostic:
        {
            'momentum_converged': bool,
            'continuity_converged': bool,
            'pressure_converged': bool,
            'cp_monitor_converged': bool,  # AAT1-specific
            'mass_criterion': bool,         # AAT1-specific
            'overall': bool
        }
        """
        if not self.residual_history:
            return {'overall': False}
            
        latest = self.residual_history[-1]
        
        mom_conv = latest['momentum'] <= self.momentum_tol
        cont_conv = latest['continuity'] <= self.continuity_tol
        pres_conv = latest['pressure'] <= self.pressure_tol
        
        cp_conv_025 = check_cp_convergence(self.cp_history_025, self.cp_window, self.cp_tol)
        cp_conv_075 = check_cp_convergence(self.cp_history_075, self.cp_window, self.cp_tol)
        cp_conv = cp_conv_025 and cp_conv_075
        
        mass_conv = latest['mass_imbalance'] <= self.mass_tol
        
        overall = mom_conv and cont_conv and pres_conv and cp_conv and mass_conv
        
        return {
            'momentum_converged': mom_conv,
            'continuity_converged': cont_conv,
            'pressure_converged': pres_conv,
            'cp_monitor_converged': cp_conv,
            'mass_criterion': mass_conv,
            'overall': overall
        }

    def detect_numerical_failure(self, u, v, p):
        """
        Check for NaN, Inf, excessively large velocity (>10*U_inf),
        and pressure solver stall. Returns (failed: bool, message: str).
        """
        if np.any(np.isnan(u)) or np.any(np.isnan(v)) or np.any(np.isnan(p)):
            return True, "NaN detected in fields."
        if np.any(np.isinf(u)) or np.any(np.isinf(v)) or np.any(np.isinf(p)):
            return True, "Infinity detected in fields."
            
        max_vel = max(np.max(np.abs(u)), np.max(np.abs(v)))
        if max_vel > 10 * self.U_inf:
            return True, f"Velocity diverged: max_vel = {max_vel} > 10*U_inf"
            
        # Detect pressure solver stall to abort early instead of running for hours
        stall_limit = 10
        if len(self.residual_history) >= stall_limit:
            recent_iters = [h['pressure_iters'] for h in self.residual_history[-stall_limit:]]
            from config import MAX_PRESSURE_ITER
            if all(iters >= MAX_PRESSURE_ITER for iters in recent_iters):
                return True, f"Pressure solver stalled (hit MAX_PRESSURE_ITER={MAX_PRESSURE_ITER} for {stall_limit} consecutive outer iterations)."
                
        return False, ""
