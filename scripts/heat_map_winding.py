"""
Winding-number heatmaps W(eps=0) and W(eps=hbar*omega/2) in the (z, hbar*omega/t) plane.

Reproduces the kind of map shown in Fig. 4 of Perez-Piskunow et al.,
Phys. Rev. A 91, 043625 (2015), using plotting.plot_winding_number_heatmap.

    z = e * A_0 * a / hbar          (dimensionless drive intensity, x axis)
    hbar*omega / t                  (frequency in units of the hopping, y axis)

Run from the project root with:
    python scripts/heat_map_winding.py

IMPORTANT: the full map is slow (see the runtime table in the chat / README).
Leave QUICK_TEST = True for a first run (a few minutes), and set it to False
only when you are ready for the long run.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from floquet_graphene.constants import HOPPING, POLARIZATION, LATTICE_CONSTANT
from floquet_graphene.plotting import plot_winding_number_heatmap


# ----------------------------------------------------------------------
# Settings -- edit these, not the package.
# ----------------------------------------------------------------------
QUICK_TEST = False        # True: tiny 3x3 map to check everything works. False: full map.

# Full-resolution settings (used when QUICK_TEST = False)
FULL_NUM_Z = 100          # number of z samples (x axis, columns)
FULL_NUM_FREQUENCY = 100  # number of hbar*omega/t samples (y axis, rows)

# Axis ranges (same as the paper's Fig. 4)
Z_MIN, Z_MAX = 0.1, 2.5
OMEGA_OVER_T_MIN, OMEGA_OVER_T_MAX = 1, 6.0

# Physics / numerics
M = 5                    # Floquet replicas -M..+M (the paper uses M = 5)
MAX_GRID = 180           # upper bound of the adaptive k-grid in the Chern solver
MAX_ORDER = 5         # None -> 2*M (all photon-coupling orders inside the truncation)


if __name__ == "__main__":
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    if QUICK_TEST:
        num_z, num_frequency = 20, 20
        output_name = "winding_number_heatmap_QUICKTEST.png"
    else:
        num_z, num_frequency = FULL_NUM_Z, FULL_NUM_FREQUENCY
        output_name = f"winding_number_heatmap_{num_z}x{num_frequency}_M{M}.png"

    results = plot_winding_number_heatmap(
        z_min=Z_MIN,
        z_max=Z_MAX,
        omega_over_t_min=OMEGA_OVER_T_MIN,
        omega_over_t_max=OMEGA_OVER_T_MAX,
        num_z=num_z,
        num_frequency=num_frequency,
        M=M,
        t=HOPPING,
        pol=POLARIZATION,
        a=LATTICE_CONSTANT,
        max_order=MAX_ORDER,
        max_grid=MAX_GRID,
        save_plot=True,
        output_filename=str(results_dir / output_name),
        save_data=True,
        show_plot=True,
    )