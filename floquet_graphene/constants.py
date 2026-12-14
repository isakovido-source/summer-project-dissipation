"""
Physical constants and default parameters for the driven-graphene Floquet model.

This is the ONLY place default values should be defined. Every other module
imports from here instead of hard-coding a number, so changing a default
means changing it in exactly one place.
"""

import numpy as np

# ----------------------------------------------------------------------
# Units: we choose hbar = 1 and e = 1, so energies/frequencies/times are
# all expressed in the same (dimensionless) units.
# ----------------------------------------------------------------------
H_BAR = 1.0
ELECTRON_CHARGE = 1.0

# ----------------------------------------------------------------------
# Default physical parameters of the driven graphene model.
# These are just DEFAULTS: every physics function takes A_0, t, pol, a as
# keyword arguments. To sweep amplitude, pass A_0 from a script
# (see scripts/amplitude_sweep.py). Do not treat AMPLITUDE as the only
# allowed value — it is the fallback when a caller omits A_0.
# ----------------------------------------------------------------------
POLARIZATION = 1          # +1 = left circular, -1 = right circular
AMPLITUDE = 1.2            # default drive amplitude A_0 (override per run)
HOPPING = 0.2              # nearest-neighbor hopping t  (paper's gamma)
LATTICE_CONSTANT = 1.0     # nearest-neighbor distance a

# Derived quantities (kept here so they always stay consistent with the
# defaults above; a script using different A_0/t/a should recompute these
# itself rather than reuse the module-level values).
FERMI_VELOCITY = 3 * HOPPING * LATTICE_CONSTANT / (2 * H_BAR)   # v_F = 3ta/(2*hbar)


def z_from_amplitude(A_0, a=LATTICE_CONSTANT):
    """
    Dimensionless drive intensity used in the Floquet Bessel couplings.

    With hbar = e = 1 this is z = A_0 * a. Perez-Piskunow et al., Phys. Rev. A
    91, 043625 (2015) write z = A_0 a_c 2 pi / Phi_0; that is the same
    quantity (Phi_0 = 2 pi hbar / e). Their Fig. 4 maps winding vs (Omega, z).
    The first zero of J_0(z) is at z ~ 2.4048, where intra-replica hopping
    vanishes.
    """
    return (ELECTRON_CHARGE * A_0 * a) / H_BAR

# ----------------------------------------------------------------------
# Numerical thresholds used by the adaptive Chern-number solver.
# ----------------------------------------------------------------------
FLUX_THRESHOLD = 0.90 * np.pi   # FHS admissibility: max plaquette flux must stay below this
MIN_RESOLVABLE_GAP = 1e-4       # gaps smaller than this are treated as "closed"


# -------------------------------
#           Pauly matricies
# -------------------------------

# Pauli-X (σ_x or X)
sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)

# Pauli-Y (σ_y or Y)
sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)

# Pauli-Z (σ_z or Z)
sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)

# Identity matrix (I or σ_0)
sigma_0 = np.array([[1, 0], [0, 1]], dtype=complex)