import os
import numpy as np
from config import RESULTS_DIR, GEOMETRY_FILE, RHO
from cases import ALL_CASES
from geometry import load_airfoil, classify_cells
from postprocess import generate_all_figures
from grid import create_grid

airfoil = load_airfoil(str(GEOMETRY_FILE))
grid = create_grid('medium')
is_fluid, _, _ = classify_cells(grid.x, grid.y, airfoil)

for cid, case in ALL_CASES.items():
    mach_str = f"{case.mach:.2f}".replace('.', 'p')
    alpha_str = f"{case.alpha_deg:g}"
    dir_name = f"{cid}_M{mach_str}_A{alpha_str}"
    result_dir = os.path.join(RESULTS_DIR, dir_name)
    
    data_path = os.path.join(result_dir, 'solution.npz')
    if not os.path.exists(data_path):
        print(f"Skipping {cid}: No solution.npz found in {result_dir}")
        continue
        
    print(f"Regenerating figures for {cid}...")
    data = np.load(data_path)
    u = data['u']
    v = data['v']
    p = data['p']
    
    conv_records = None
    cp_data = None
        
    try:
        generate_all_figures(grid.x, grid.y, u, v, p, cp_data, conv_records, case, result_dir, is_fluid, airfoil)
        print(f"Successfully generated figures for {cid}")
    except Exception as e:
        print(f"Error generating figures for {cid}: {e}")
