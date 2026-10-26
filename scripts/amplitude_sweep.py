"""
Sweep the drive amplitude A_0 at fixed omega and plot gaps + winding vs z.

z = e A_0 a / hbar is the intensity axis of Perez-Piskunow et al.,
Phys. Rev. A 91, 043625 (2015), Fig. 4. This script is a 1D slice of that
map (omega held fixed). Pass a different A_0 range or omega here; do not
edit constants.AMPLITUDE.

Default omega = 1.8 * t matches ħΩ = 1.8 γ in that paper's Fig. 3.

Run from the project root with:
    python scripts/amplitude_sweep.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from floquet_graphene.constants import HOPPING, POLARIZATION
from floquet_graphene.runners import run_amplitude_sweep
from floquet_graphene.plotting import plot_winding_and_gaps_vs_amplitude


if __name__ == "__main__":
    omega = 1.8 * HOPPING
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    scan = run_amplitude_sweep(
        A_min=0.2,
        A_max=2.2,
        num_points=8,
        omega=omega,
        pol=POLARIZATION,
    )
    plot_winding_and_gaps_vs_amplitude(
        scan,
        t=HOPPING,
        pol=POLARIZATION,
        save_plot=True,
        output_filename=str(results_dir / "winding_gaps_vs_amplitude.png"),
    )
