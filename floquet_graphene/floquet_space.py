"""
Floquet-space (Sambe space) diagonalization and time-domain state reconstruction
for periodically driven graphene.
"""

import numpy as np  # type: ignore[import-not-found]


def get_first_zone_floquet_states(
    H_F: np.ndarray,
    N: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Diagonalizes the Sambe-space Floquet Hamiltonian H_F and extracts the two
    physical Floquet bands in the first Floquet Brillouin zone [-hbar*omega/2, hbar*omega/2).

    Parameters
    ----------
    H_F : ndarray
        Hermitian Floquet Hamiltonian of shape (*k_shape, dim, dim),
        where dim = 2 * (2 * N + 1).
    N : int
        Floquet truncation order (harmonics m = -N, ..., +N).

    Returns
    -------
    quasienergies : ndarray
        Quasienergies of the two central bands, shape (*k_shape, 2).
    floquet_modes : ndarray
        Fourier components |u_m^alpha(k)> of the two central Floquet states,
        shape (*k_shape, 2*N + 1, 2, 2), with axes:
          - axis -3: harmonic index m in [-N, ..., +N]
          - axis -2: sublattice index {A, B}
          - axis -1: band index alpha in {0, 1}
    """
    H_F = np.asarray(H_F, dtype=complex)
    num_harmonics = 2 * N + 1
    dim = 2 * num_harmonics

    if H_F.shape[-2:] != (dim, dim):
        raise ValueError(
            f"Expected H_F trailing shape ({dim}, {dim}) for N={N}, got {H_F.shape[-2:]}."
        )

    # Batched Hermitian diagonalization over all k-points simultaneously.
    # eigvals are sorted ascending; eigvecs[..., :, idx] is the idx-th eigenvector.
    eigvals, eigvecs = np.linalg.eigh(H_F)

    # Extract the two central bands corresponding to the first Floquet zone.
    center = dim // 2
    band_indices = slice(center - 1, center + 1)

    quasienergies = eigvals[..., band_indices]          # (*k_shape, 2)
    central_vecs = eigvecs[..., :, band_indices]        # (*k_shape, dim, 2)

    # Reshape Sambe vector into (harmonic m, sublattice {A, B}, band alpha)
    k_shape = H_F.shape[:-2]
    floquet_modes = central_vecs.reshape(*k_shape, num_harmonics, 2, 2)

    # Sanity check: Sambe-space normalization sum_m <u_m^alpha | u_m^alpha> == 1
    norms = np.sum(np.abs(floquet_modes) ** 2, axis=(-3, -2))
    assert np.allclose(norms, 1.0, atol=1e-10), "Floquet modes are not normalized!"

    return quasienergies, floquet_modes


def reconstruct_floquet_states_in_time(
    floquet_modes: np.ndarray,
    t_grid: np.ndarray,
    omega: float,
) -> np.ndarray:
    """
    Reconstructs the time-periodic Floquet states |phi_alpha(k, t)> from their
    Sambe-space Fourier components:

        |phi_alpha(k, t)> = sum_{m=-N}^{N} exp(+i * m * omega * t) |u_m^alpha(k)>

    Parameters
    ----------
    floquet_modes : ndarray
        Fourier components |u_m^alpha(k)> of shape (*k_shape, 2*N + 1, 2, 2).
    t_grid : ndarray
        1D array of time points of shape (N_t,).
    omega : float
        Drive angular frequency.

    Returns
    -------
    phi_t : ndarray
        Time-dependent Floquet basis matrix of shape (*k_shape, N_t, 2, 2),
        where phi_t[..., t, :, alpha] is the 2-component spinor |phi_alpha(k, t)>.
    """
    floquet_modes = np.asarray(floquet_modes, dtype=complex)
    t_grid = np.asarray(t_grid, dtype=float)

    if t_grid.ndim != 1:
        raise ValueError(f"t_grid must be 1D, got shape {t_grid.shape}.")

    num_harmonics = floquet_modes.shape[-3]
    if num_harmonics % 2 == 0:
        raise ValueError(f"Number of harmonics must be odd (2*N + 1), got {num_harmonics}.")

    N = (num_harmonics - 1) // 2
    m_vals = np.arange(-N, N + 1, dtype=float)

    # Phase matrix exp(+i * m * omega * t) of shape (N_t, 2*N + 1)
    exp_imwt = np.exp(1j * omega * np.outer(t_grid, m_vals))

    # Vectorized Fourier synthesis: (*k_shape, N_t, sublattice, band)
    phi_t = np.einsum("tm,...msa->...tsa", exp_imwt, floquet_modes)

    return phi_t


def transform_to_floquet_basis(
    operator_t: np.ndarray,
    phi_t: np.ndarray,
) -> np.ndarray:
    """
    Transforms a time-dependent 2x2 operator from the sublattice basis {A, B}
    into the instantaneous Floquet basis {|phi_alpha(k, t)>}:

        O_floquet(t) = phi_t^dagger(t) @ O_lattice(t) @ phi_t(t)

    Parameters
    ----------
    operator_t : ndarray
        Operator in the lattice basis, shape (*k_shape, N_t, 2, 2).
    phi_t : ndarray
        Floquet basis matrix from reconstruct_floquet_states_in_time,
        shape (*k_shape, N_t, 2, 2).

    Returns
    -------
    operator_floquet_t : ndarray
        Operator in the Floquet basis, shape (*k_shape, N_t, 2, 2).
    """
    phi_dag = np.swapaxes(phi_t.conj(), -1, -2)
    return phi_dag @ operator_t @ phi_t


def transform_to_lattice_basis(
    operator_floquet_t: np.ndarray,
    phi_t: np.ndarray,
) -> np.ndarray:
    """
    Transforms a time-dependent 2x2 operator from the Floquet basis back into
    the sublattice basis {A, B}:

        O_lattice(t) = phi_t(t) @ O_floquet(t) @ phi_t^dagger(t)

    Parameters
    ----------
    operator_floquet_t : ndarray
        Operator in the Floquet basis, shape (*k_shape, N_t, 2, 2).
    phi_t : ndarray
        Floquet basis matrix, shape (*k_shape, N_t, 2, 2).

    Returns
    -------
    operator_lattice_t : ndarray
        Operator in the lattice basis, shape (*k_shape, N_t, 2, 2).
    """
    phi_dag = np.swapaxes(phi_t.conj(), -1, -2)
    return phi_t @ operator_floquet_t @ phi_dag