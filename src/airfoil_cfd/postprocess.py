"""
Post-processing and visualization for the AAT1 NACA 0012 CFD solver.

Generates all required figures with professional styling.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt


# Professional dark style
plt.rcParams.update({
    'figure.facecolor': '#1a1a2e',
    'axes.facecolor': '#16213e',
    'axes.edgecolor': '#e0e0e0',
    'axes.labelcolor': '#e0e0e0',
    'text.color': '#e0e0e0',
    'xtick.color': '#c0c0c0',
    'ytick.color': '#c0c0c0',
    'grid.color': '#2a2a4a',
    'grid.alpha': 0.5,
    'legend.facecolor': '#1a1a2e',
    'legend.edgecolor': '#555555',
    'font.size': 11,
})


def _get_zoomed_bounds():
    """Returns zoomed bounds for the airfoil region."""
    return [-0.05, 0.20], [-0.10, 0.10]


def _mask_solid(field, is_fluid):
    """Mask solid cells for plotting."""
    if is_fluid is not None:
        return np.ma.masked_where(~is_fluid, field)
    return field


def plot_pressure_contour(x, y, p, case, result_dir, is_fluid=None, airfoil=None):
    """Gauge/static pressure contour plot. Mask out solid cells.

    Parameters: x, y are 1-D arrays; p is (Nx, Ny); is_fluid is (Nx, Ny).
    """
    fig_dir = os.path.join(result_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    # Matplotlib contourf with 1-D x, y needs Z to be (Ny, Nx)
    p_plot = _mask_solid(p, is_fluid).T  # (Ny, Nx) for contourf

    for view in ['full', 'zoom']:
        fig, ax = plt.subplots(figsize=(12, 7))
        cf = ax.contourf(x, y, p_plot, levels=50, cmap='jet')
        fig.colorbar(cf, ax=ax, label='Pressure (Pa)', shrink=0.8)
        if airfoil is not None:
            ax.fill(airfoil.x_phys, airfoil.y_phys, color='black', zorder=10)

        ax.set_title(
            f"Case {case.case_id}: Pressure | M={case.mach}, "
            f"α={case.alpha_deg}°\nU∞={case.U_inf:.1f} m/s, "
            f"Re_c={case.Re_c:.0f}",
            fontsize=12
        )
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')

        if view == 'zoom':
            xlim, ylim = _get_zoomed_bounds()
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

        ax.set_aspect('equal')
        fig.tight_layout()
        fig.savefig(
            os.path.join(fig_dir, f"{case.case_id}_pressure_{view}.png"),
            dpi=200, bbox_inches='tight'
        )
        plt.close(fig)


def plot_velocity_contour(x, y, u, v, case, result_dir, is_fluid=None, airfoil=None):
    """Velocity magnitude contour plot."""
    fig_dir = os.path.join(result_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    vel_mag = np.sqrt(u**2 + v**2)
    vel_plot = _mask_solid(vel_mag, is_fluid).T  # (Ny, Nx)

    for view in ['full', 'zoom']:
        fig, ax = plt.subplots(figsize=(12, 7))
        cf = ax.contourf(x, y, vel_plot, levels=50, cmap='jet')
        fig.colorbar(cf, ax=ax, label='|V| (m/s)', shrink=0.8)
        if airfoil is not None:
            ax.fill(airfoil.x_phys, airfoil.y_phys, color='black', zorder=10)

        ax.set_title(
            f"Case {case.case_id}: Velocity Magnitude | M={case.mach}, "
            f"α={case.alpha_deg}°\nU∞={case.U_inf:.1f} m/s",
            fontsize=12
        )
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')

        if view == 'zoom':
            xlim, ylim = _get_zoomed_bounds()
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

        ax.set_aspect('equal')
        fig.tight_layout()
        fig.savefig(
            os.path.join(fig_dir, f"{case.case_id}_velocity_{view}.png"),
            dpi=200, bbox_inches='tight'
        )
        plt.close(fig)


def plot_streamlines(x, y, u, v, case, result_dir, is_fluid=None, airfoil=None):
    """Streamline plot coloured by velocity magnitude."""
    fig_dir = os.path.join(result_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    # streamplot needs u(Ny, Nx), v(Ny, Nx) when called with 1-D x, y
    u_plot = _mask_solid(u, is_fluid).T
    v_plot = _mask_solid(v, is_fluid).T
    vel_mag = np.sqrt(u**2 + v**2).T

    for view in ['full', 'zoom']:
        fig, ax = plt.subplots(figsize=(12, 7))

        density = 2.5 if view == 'zoom' else 1.2
        try:
            st = ax.streamplot(
                x, y, u_plot, v_plot,
                color=vel_mag, cmap='jet',
                density=density, linewidth=0.8, arrowsize=0.8,
            )
            fig.colorbar(st.lines, ax=ax, label='|V| (m/s)', shrink=0.8)
            if airfoil is not None:
                ax.fill(airfoil.x_phys, airfoil.y_phys, color='black', zorder=10)
        except Exception:
            # Fallback if streamplot fails with masked data
            ax.text(0.5, 0.5, 'Streamline plot failed',
                    transform=ax.transAxes, ha='center', va='center')

        ax.set_title(
            f"Case {case.case_id}: Streamlines | M={case.mach}, "
            f"α={case.alpha_deg}°",
            fontsize=12
        )
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')

        if view == 'zoom':
            xlim, ylim = _get_zoomed_bounds()
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

        ax.set_aspect('equal')
        fig.tight_layout()
        fig.savefig(
            os.path.join(fig_dir, f"{case.case_id}_streamlines_{view}.png"),
            dpi=200, bbox_inches='tight'
        )
        plt.close(fig)


def plot_cp_surface(cp_data, case, result_dir):
    """Upper and lower Cp vs x/c. Convention: Cp axis inverted (negative up)."""
    fig_dir = os.path.join(result_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(cp_data['x_over_c_upper'], cp_data['cp_upper'],
            '-o', label='Upper Surface', color='#00d4ff',
            markersize=2, linewidth=1.5)
    ax.plot(cp_data['x_over_c_lower'], cp_data['cp_lower'],
            '-s', label='Lower Surface', color='#ff6b9d',
            markersize=2, linewidth=1.5)

    ax.invert_yaxis()

    ax.set_title(
        f"Case {case.case_id}: Surface Cp | M={case.mach}, "
        f"α={case.alpha_deg}°\nU∞={case.U_inf:.1f} m/s, "
        f"Re_c={case.Re_c:.0f}",
        fontsize=12
    )
    ax.set_xlabel('x / c')
    ax.set_ylabel('Cp')
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        os.path.join(fig_dir, f"{case.case_id}_Cp_surface.png"),
        dpi=200, bbox_inches='tight'
    )
    plt.close(fig)


def plot_cp_combined(cp_data, case, result_dir):
    """Combined upper+lower Cp plot."""
    # Identical to plot_cp_surface for now; can be extended for multi-case overlay
    plot_cp_surface(cp_data, case, result_dir)


def plot_convergence_history(convergence_records, case, result_dir):
    """Plot residual histories vs iteration.

    convergence_records : list of dicts, each with keys:
        iteration, momentum, continuity, pressure, cp_025, cp_075
    """
    fig_dir = os.path.join(result_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    if not convergence_records or not isinstance(convergence_records, list):
        return

    iters = [r['iteration'] for r in convergence_records]
    mom = [r.get('momentum', 1.0) for r in convergence_records]
    cont = [r.get('continuity', 1.0) for r in convergence_records]
    pres = [r.get('pressure', 1.0) for r in convergence_records]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(iters, mom, label='Momentum', color='#00d4ff', linewidth=1.5)
    ax.semilogy(iters, cont, label='Continuity', color='#ff6b9d', linewidth=1.5)
    ax.semilogy(iters, pres, label='Pressure', color='#a8ff78', linewidth=1.5)

    ax.set_title(
        f"Case {case.case_id}: Convergence History | M={case.mach}, "
        f"α={case.alpha_deg}°",
        fontsize=12
    )
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Residual')
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        os.path.join(fig_dir, f"{case.case_id}_convergence.png"),
        dpi=200, bbox_inches='tight'
    )
    plt.close(fig)

    # Also plot Cp monitor convergence
    cp025 = [r.get('cp_025', 0) for r in convergence_records]
    cp075 = [r.get('cp_075', 0) for r in convergence_records]

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(iters, cp025, label='Cp at x=0.025 m', color='#00d4ff', linewidth=1.5)
    ax2.plot(iters, cp075, label='Cp at x=0.075 m', color='#ff6b9d', linewidth=1.5)
    ax2.set_title(f"Case {case.case_id}: Cp Monitor History")
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Cp')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(
        os.path.join(fig_dir, f"{case.case_id}_cp_monitors.png"),
        dpi=200, bbox_inches='tight'
    )
    plt.close(fig2)


def generate_all_figures(x, y, u, v, p, cp_data, convergence_records,
                         case, result_dir, is_fluid=None, airfoil=None):
    """Generate all figures for a case."""
    plot_pressure_contour(x, y, p, case, result_dir, is_fluid, airfoil)
    plot_velocity_contour(x, y, u, v, case, result_dir, is_fluid, airfoil)
    plot_streamlines(x, y, u, v, case, result_dir, is_fluid, airfoil)
    if cp_data is not None:
        plot_cp_surface(cp_data, case, result_dir)
    if convergence_records:
        plot_convergence_history(convergence_records, case, result_dir)
