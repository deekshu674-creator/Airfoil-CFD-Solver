"""
Configuration parameters for the AAT1 NACA 0012 CFD solver project.

Note:
DEV_OUTER_ITER=5000 is for development only.
The AAT1 specification requires MAX_OUTER_ITER=50000 for final results.
"""

from pathlib import Path

# Physical constants (given by assignment)
RHO = 1.225012         # kg/m^3
MU = 1.7894e-5         # Pa.s
NU = 1.46072e-5        # m^2/s
P_INF = 101325.0       # Pa absolute
T_INF = 288.15         # K
GAMMA = 1.400
R_GAS = 287.05         # J/(kg.K)
A_INF = 340.292        # m/s

# Geometry
CHORD = 0.100          # m
S_REF = CHORD * 1.0    # m^2
GEOMETRY_SCALE = 0.100 # x_phys = GEOMETRY_SCALE * x_file

# Domain
X_MIN = -0.300
X_MAX = 0.600
Y_MIN = -0.300
Y_MAX = 0.300

# Grid levels
GRID_LEVELS = {
    'coarse': {'dx': 0.002, 'dy': 0.002, 'Nx': 451, 'Ny': 301},
    'medium': {'dx': 0.001, 'dy': 0.001, 'Nx': 901, 'Ny': 601},
    'fine': {'dx': 0.0005, 'dy': 0.0005, 'Nx': 1801, 'Ny': 1201},
}

# Solver
CFL = 0.25
SOR_OMEGA = 1.70
MAX_OUTER_ITER = 50000
DEV_OUTER_ITER = 5000  # Development mode only, NOT for AAT1 final results
# Pressure solver: approximate solve per time step is sufficient for the
# fractional-step method since the pressure field is warm-started.  The overall
# projection converges across outer iterations.
MAX_PRESSURE_ITER = 20000
PRESSURE_TOL = 1e-8
MOMENTUM_TOL = 1e-6
CONTINUITY_TOL = 1e-6
MASS_IMBALANCE_TOL = 0.001
CP_MONITOR_TOL = 0.001
CP_MONITOR_WINDOW = 500
CP_MONITOR_POSITIONS = [0.025, 0.075]  # in meters
VELOCITY_EPSILON = 1e-10

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
RESULTS_DIR = BASE_DIR / 'results'
FIGURES_DIR = BASE_DIR / 'figures'
LOGS_DIR = BASE_DIR / 'logs'
DOCS_DIR = BASE_DIR / 'docs'
GEOMETRY_FILE = DATA_DIR / 'naca0012coords_ansys.txt'
