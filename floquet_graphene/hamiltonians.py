"""
Construction of Floquet (Sambe-space) Hamiltonians for graphene driven by a
circularly polarized laser.

Includes optimized, strictly Hermitian implementations:
  - build_floquet_hamiltonian         : exact Bessel-function blocks (main model)
  - build_floquet_hamiltonian_taylor  : first-order Taylor expansion (for comparison)
  - build_dirac_floquet_hamiltonian   : low-energy Dirac-cone approximation
"""

import numpy as np  # pyright: ignore[reportMissingImports]
from scipy.special import jv  # pyright: ignore[reportMissingImports]

from .constants import (
    H_BAR,
    ELECTRON_CHARGE,
    POLARIZATION,
    AMPLITUDE,
    HOPPING,
    LATTICE_CONSTANT,
    FERMI_VELOCITY,
    z_from_amplitude,
)
from .lattice import get_lattice_vectors




# comutes terms in the Hamiltonian
def compute_lattice_phases(KX, KY, a=LATTICE_CONSTANT):
    """
    Precomputes the nearest-neighbor exponential phase factors for all k-points.
    This avoids redundant trigonometric/exponential evaluations across Floquet sectors.
    """
    a1, a2, _, _ = get_lattice_vectors(a=a)

    k_dot_a1 = KX * a1[0] + KY * a1[1]
    k_dot_a2 = KX * a2[0] + KY * a2[1]

    phase_a1 = np.exp(1j * k_dot_a1)
    phase_a2 = np.exp(1j * k_dot_a2)

    # Exponentials for the three nearest neighbor vectors
    exp_pos = (np.ones_like(phase_a1, dtype=complex), phase_a1, phase_a2)
    exp_neg = (np.ones_like(phase_a1, dtype=complex), np.conj(phase_a1), np.conj(phase_a2))

    return exp_pos, exp_neg

# coputes the of digaonal term in the standart Graphene hamiltonian 
def gamma_of_k_t(
    KX,
    KY,
    t_time,
    omega,
    A_0=AMPLITUDE,
    t=HOPPING,
    pol=POLARIZATION,
    a=LATTICE_CONSTANT,
    h_bar=H_BAR,
):
    """
    Computes the instantaneous hopping term gamma(k, t) for driven graphene
    under a circularly polarized laser using Peierls substitution:
      gamma(k, t) = -t * sum_{j=1}^3 exp(i * k . delta_j) * exp(i * z * sin(omega * t - pol * phi_j))

    Parameters
    ----------
    KX, KY : ndarray
        Momentum grid arrays of shape (*k_shape,).
    t_time : float or ndarray
        Scalar time or 1D time grid of shape (N_t,).
    omega : float
        Drive angular frequency.
    A_0, t, pol, a, h_bar : float
        Drive amplitude, hopping, polarization (+1/-1), lattice constant, hbar.

    Returns
    -------
    gamma_inst : ndarray
        Complex hopping term of shape (*k_shape,) if t_time is scalar,
        or (*k_shape, N_t) if t_time is a 1D array.
    """
    KX = np.asarray(KX, dtype=float)
    KY = np.asarray(KY, dtype=float)
    t_arr = np.asarray(t_time, dtype=float)

    if t_arr.ndim > 1:
        raise ValueError("t_time must be a scalar or a 1D array.")

    z_param = (ELECTRON_CHARGE * A_0 * a) / h_bar
    phi_list = (-np.pi / 2.0, np.pi / 6.0, 5.0 * np.pi / 6.0)
    exp_pos, _ = compute_lattice_phases(KX, KY, a=a)

    is_time_array = t_arr.ndim == 1
    out_shape = (*KX.shape, t_arr.shape[0]) if is_time_array else KX.shape
    gamma_inst = np.zeros(out_shape, dtype=complex)

    for j in range(3):
        peierls_phase = z_param * np.sin(omega * t_arr - pol * phi_list[j])
        if is_time_array:
            # Broadcast (*k_shape, 1) * (N_t,) -> (*k_shape, N_t)
            gamma_inst += exp_pos[j][..., None] * np.exp(1j * peierls_phase)
        else:
            gamma_inst += exp_pos[j] * np.exp(1j * peierls_phase)

    return -t * gamma_inst

# takse the standart time-dependent Graphene hamiltonian
def time_dependent_hamiltonian(
    KX,
    KY,
    t_time,
    omega,
    A_0=AMPLITUDE,
    t=HOPPING,
    pol=POLARIZATION,
    a=LATTICE_CONSTANT,
    h_bar=H_BAR,
):
    """
    Builds the 2x2 instantaneous time-dependent graphene Hamiltonian H(k, t)
    in the sublattice basis {A, B}.

    Parameters
    ----------
    KX, KY : ndarray
        Momentum grid arrays of shape (*k_shape,).
    t_time : float or ndarray
        Scalar time or 1D time grid of shape (N_t,).

    Returns
    -------
    H_k_t : ndarray
        Hermitian Hamiltonian of shape (*k_shape, 2, 2) for scalar t_time,
        or (*k_shape, N_t, 2, 2) for 1D t_time.
    """
    gamma_k_t = gamma_of_k_t(
        KX=KX,
        KY=KY,
        t_time=t_time,
        omega=omega,
        A_0=A_0,
        t=t,
        pol=pol,
        a=a,
        h_bar=h_bar,
    )

    H_k_t = np.zeros((*gamma_k_t.shape, 2, 2), dtype=complex)
    H_k_t[..., 0, 1] = gamma_k_t
    H_k_t[..., 1, 0] = np.conj(gamma_k_t)

    return H_k_t

# comute the forier coefficients for H_n,H_-n. 
def compute_gamma_n_fast(exp_pos, exp_neg, n, z, t, pol):
    """
    Evaluates the 2x2 Floquet coupling block elements H_n(k) using precomputed phases:
      H_n(k) = [[ 0,              Gamma_n(k) ],
                [ Gamma_n_lower,  0          ]]
    where Gamma_n_lower(k) = (-1)^n * Gamma_n(-k).
    """
    phi_list = (-np.pi / 2.0, np.pi / 6.0, 5.0 * np.pi / 6.0)
    jn_val = jv(n, z)

    # Fast sum over the 3 nearest neighbors
    phase_sum_pos = sum(
        exp_pos[j] * np.exp(-1j * pol * n * phi_list[j]) for j in range(3)
    )
    gamma_n = -t * jn_val * phase_sum_pos

    if n == 0:
        # Strictly enforce zero-photon block Hermiticity
        gamma_n_lower = np.conj(gamma_n)
    else:
        phase_sum_neg = sum(
            exp_neg[j] * np.exp(-1j * pol * n * phi_list[j]) for j in range(3)
        )
        gamma_n_lower = ((-1.0) ** n) * (-t * jn_val * phase_sum_neg)

    return gamma_n, gamma_n_lower


#------------------------------------
#        Floquet Hamiltonians
#------------------------------------

# Builds the full bulk hamiltonian H_F, time independent of order 2*(2M+1) M number of replicas. 
def build_floquet_hamiltonian(
    KX, 
    KY, 
    N, 
    omega, 
    A_0=AMPLITUDE, 
    t=HOPPING,
    pol=POLARIZATION, 
    a=LATTICE_CONSTANT, 
    max_order=1, 
    h_bar=H_BAR,
):
    dim = 2 * (2 * N + 1)
    grid_shape = KX.shape
    H_F = np.zeros((*grid_shape, dim, dim), dtype=complex)

    z_param = z_from_amplitude(A_0, a)
    exp_pos, exp_neg = compute_lattice_phases(KX, KY, a=a)

    blocks = {}
    for n in range(max_order + 1):
        g_up, g_down = compute_gamma_n_fast(
            exp_pos, exp_neg, n, z_param, t, pol
        )
        blocks[n] = (g_up, g_down)

    num_blocks = 2 * N + 1
    photon_energy = h_bar * omega

    g0_up, g0_down = blocks[0]
    for i in range(num_blocks):
        m_index = i - N
        r = 2 * i
        H_F[..., r, r + 1] = g0_up
        H_F[..., r + 1, r] = g0_down
        H_F[..., r, r] += m_index * photon_energy
        H_F[..., r + 1, r + 1] += m_index * photon_energy

    for n in range(1, max_order + 1):
        gn_up, gn_down = blocks[n]
        for i in range(num_blocks - n):
            r = 2 * i
            c = 2 * (i + n)

            # Upper block: H_n^\dagger
            H_F[..., r, c + 1] = np.conj(gn_down)
            H_F[..., r + 1, c] = np.conj(gn_up)

            # Lower block: H_n
            H_F[..., c, r + 1] = gn_up
            H_F[..., c + 1, r] = gn_down

    return H_F

# Hamiltonian near the Dirac points
def build_dirac_floquet_hamiltonian(
    KX,
    KY,
    N,
    omega,
    A_0=AMPLITUDE,
    v_F=FERMI_VELOCITY,
    pol=POLARIZATION,
    valley=+1,
    h_bar=H_BAR,
    e=ELECTRON_CHARGE,
):
    """
    Constructs the Sambe Floquet matrix for low-energy Dirac electrons.
    KX, KY represent relative momentum q = k - K.
    """
    dim = 2 * (2 * N + 1)
    grid_shape = KX.shape
    H_F = np.zeros((*grid_shape, dim, dim), dtype=complex)

    if valley == +1:
        h0_12 = h_bar * v_F * (KX - 1j * KY)
        h0_21 = h_bar * v_F * (KX + 1j * KY)
    else:
        h0_12 = h_bar * v_F * (KX + 1j * KY)
        h0_21 = h_bar * v_F * (KX - 1j * KY)

    coupling = e * v_F * A_0
    xi = valley * pol
    num_blocks = 2 * N + 1
    photon_energy = h_bar * omega

    for i in range(num_blocks):
        m_index = i - N
        r = 2 * i

        # Diagonal block
        H_F[..., r, r + 1] = h0_12
        H_F[..., r + 1, r] = h0_21
        H_F[..., r, r] += m_index * photon_energy
        H_F[..., r + 1, r + 1] += m_index * photon_energy

        # Absorption (i -> i+1)
        if i + 1 < num_blocks:
            c = 2 * (i + 1)
            if xi == +1:
                H_F[..., r + 1, c] = coupling
                H_F[..., c, r + 1] = np.conj(coupling)
            else:
                H_F[..., r, c + 1] = coupling
                H_F[..., c + 1, r] = np.conj(coupling)

    return H_F