import numpy as np
from scipy.interpolate import interp1d

# Module I-III course concept: Verification and Validation (V&V) procedures for CFD solvers.
# AAT1-specific: Specific metric formulations and grid study positions.

def compute_symmetry_metric(cp_data, chord):
    """C1 symmetry verification for alpha=0.
    E_sym = ||Cp_upper - Cp_lower||_2 / sqrt(||Cp_upper||_2^2 + ||Cp_lower||_2^2)
    
    Uses scipy.interpolate to evaluate both surfaces at matching x/c positions.
    Returns E_sym value.
    """
    x_up = np.array(cp_data['x_over_c_upper'])
    cp_up = np.array(cp_data['cp_upper'])
    
    x_low = np.array(cp_data['x_over_c_lower'])
    cp_low = np.array(cp_data['cp_lower'])
    
    # Create common evaluation points within the overlapping domain
    x_min = max(np.min(x_up), np.min(x_low))
    x_max = min(np.max(x_up), np.max(x_low))
    
    # Set 200 interpolation points
    common_x = np.linspace(x_min, x_max, 200)
    
    # Interpolate Cp onto the common grid
    interp_up = interp1d(x_up, cp_up, kind='linear', bounds_error=False, fill_value="extrapolate")
    interp_low = interp1d(x_low, cp_low, kind='linear', bounds_error=False, fill_value="extrapolate")
    
    cp_up_interp = interp_up(common_x)
    cp_low_interp = interp_low(common_x)
    
    # Compute L2 norms
    diff_norm = np.linalg.norm(cp_up_interp - cp_low_interp)
    up_norm = np.linalg.norm(cp_up_interp)
    low_norm = np.linalg.norm(cp_low_interp)
    
    # Compute E_sym
    e_sym = diff_norm / np.sqrt(up_norm**2 + low_norm**2)
    return float(e_sym)

def grid_study_comparison(results_coarse, results_medium, results_fine, chord):
    """C5 three-grid study.
    Extract Cp at x=0.025m, x=0.075m for each grid level.
    Create comparison table.
    Returns dict with comparison data.
    """
    # AAT1 requirement: x=0.025m, x=0.075m.
    target_x = [0.025, 0.075]
    
    comparison_data = {
        'x_m': target_x,
        'cp_coarse': [],
        'cp_medium': [],
        'cp_fine': []
    }
    
    def extract_cp_at_x(cp_dict, target_x_val, chord_len):
        if not cp_dict:
            return np.nan
        # AAT1 specific: extraction at physical x coordinate
        # we interpolate x_upper or x_lower. We will use the upper surface Cp.
        x_phys_up = np.array(cp_dict['x_over_c_upper']) * chord_len
        cp_up = np.array(cp_dict['cp_upper'])
        
        f = interp1d(x_phys_up, cp_up, kind='linear', bounds_error=False, fill_value=np.nan)
        return float(f(target_x_val))
    
    for tx in target_x:
        comparison_data['cp_coarse'].append(extract_cp_at_x(results_coarse.get('cp_data', {}), tx, chord) if results_coarse else np.nan)
        comparison_data['cp_medium'].append(extract_cp_at_x(results_medium.get('cp_data', {}), tx, chord) if results_medium else np.nan)
        comparison_data['cp_fine'].append(extract_cp_at_x(results_fine.get('cp_data', {}), tx, chord) if results_fine else np.nan)
    
    return comparison_data

def generate_grid_study_table(grid_data):
    """Format grid study results as printable table."""
    table = "Grid Study Comparison (C5)\n"
    table += "-" * 60 + "\n"
    table += f"{'x (m)':<12} | {'Cp (Coarse)':<14} | {'Cp (Medium)':<14} | {'Cp (Fine)':<14}\n"
    table += "-" * 60 + "\n"
    
    for i in range(len(grid_data['x_m'])):
        x_val = grid_data['x_m'][i]
        c_c = grid_data['cp_coarse'][i]
        c_m = grid_data['cp_medium'][i]
        c_f = grid_data['cp_fine'][i]
        table += f"{x_val:<12.4f} | {c_c:<14.4f} | {c_m:<14.4f} | {c_f:<14.4f}\n"
    
    table += "-" * 60 + "\n"
    return table

def generate_summary_table(all_case_results):
    """Create summary_all_cases.csv data.
    Columns: Case, Mach, alpha, Uinf, Re, converged, iterations,
    final_pressure_residual, final_momentum_residual, final_continuity_residual,
    Cp_025, Cp_075, symmetry_metric_if_applicable
    """
    header = "Case,Mach,alpha,Uinf,Re,converged,iterations,final_pressure_residual,final_momentum_residual,final_continuity_residual,Cp_025,Cp_075,symmetry_metric"
    lines = [header]
    
    for case, results in all_case_results.items():
        mach = case.mach
        alpha = case.alpha_deg
        uinf = case.U_inf
        re = case.Re_c
        
        conv = results.get('converged', False)
        iters = results.get('iterations', 0)
        p_res = results.get('final_pressure_residual', np.nan)
        m_res = results.get('final_momentum_residual', np.nan)
        c_res = results.get('final_continuity_residual', np.nan)
        
        cp_025 = results.get('Cp_025', np.nan)
        cp_075 = results.get('Cp_075', np.nan)
        sym_metric = results.get('symmetry_metric', np.nan)
        
        line = f"{case.case_id},{mach},{alpha},{uinf},{re},{conv},{iters},{p_res},{m_res},{c_res},{cp_025},{cp_075},{sym_metric}"
        lines.append(line)
        
    return "\n".join(lines)
