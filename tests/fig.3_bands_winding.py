"""
Check the fast invariants against the published numbers of Fig. 3 in
Perez-Piskunow, Foa Torres, Usaj, Phys. Rev. A 91, 043625 (2015):

    hbar*Omega = 1.8*gamma, z = 1.2   ->   W(0) = 0,  W(hbar*Omega/2) = -4
    band Chern numbers at the edges of the truncated spectrum (M = 5):
        lowest bands : -1, +3, -2, -4
        highest bands: +2, -3, +1
    and the Chern numbers of all bands must add up to 0.

Run from the project root with:
    python scripts/validate_fig3.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from floquet_graphene.constants import HOPPING, POLARIZATION
from floquet_graphene.topology import compute_all_chern_numbers_fast, compute_windings_fast

M = 5
Z = 1.2                       # z = e*A_0*a/hbar  (= A_0 here, since hbar = e = a = 1)
OMEGA = 1.8 * HOPPING         # hbar*Omega = 1.8*gamma, with gamma = t

if __name__ == "__main__":
    chern = compute_all_chern_numbers_fast(omega=OMEGA, M=M, A_0=Z, t=HOPPING, pol=POLARIZATION)
    wind = compute_windings_fast(omega=OMEGA, M=M, A_0=Z, t=HOPPING, pol=POLARIZATION)

    values = [chern[b].value for b in range(2 * (2 * M + 1))]
    print("Chern number of every band:")
    print("  ", values)

    w0 = wind[2 * M].value
    w_half = wind[2 * M + 1].value
    print(f"W(0)              = {w0}      (paper: 0)")
    print(f"W(hbar*Omega/2)   = {w_half}      (paper: -4)")

    checks = {
        "lowest four bands  == [-1, 3, -2, -4]": values[:4] == [-1, 3, -2, -4],
        "highest three bands == [2, -3, 1]": values[-3:] == [2, -3, 1],
        "sum of all Chern numbers == 0": None not in values and sum(values) == 0,
        "W(0) == 0": w0 == 0,
        "W(hbar*Omega/2) == -4": w_half == -4,
    }
    print()
    for name, ok in checks.items():
        print(("PASS  " if ok else "FAIL  ") + name)

    if not all(checks.values()):
        print("\nSome checks failed. If only the signs are flipped, check POLARIZATION in constants.py.")