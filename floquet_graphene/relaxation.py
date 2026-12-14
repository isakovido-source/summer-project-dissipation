
"""
Here there are the operators relevant for the relaxation master equstion:

    (d/dt) rho(k,t) = -i[H,rho] - (rho - rho_0) / tau

with:
    - rho(t) the density matrix of the problem
    -rho_0 the refrence matrix determaned by the Fermi Dirac distrebution.

we use the problem time periodic Hamiltonian H(t+T)=H(t) to get rho_0 (analiticly) and from it get rho(t)
via FFT in the Floquet basis.

"""

try:
    import numpy as np  # pyright: ignore[reportMissingImports]
except ImportError as exc:
    raise ImportError(
        "NumPy is required for relaxation calculations. Install it with 'pip install numpy'."
    ) from exc

from .floquet_space import (
    transform_to_floquet_basis,
    transform_to_lattice_basis,
)

from .lattice import get_lattice_vectors
from .constants import (
    H_BAR,
    ELECTRON_CHARGE,
    POLARIZATION,
    AMPLITUDE,
    HOPPING,
    LATTICE_CONSTANT,
    FERMI_VELOCITY,
    sigma_x
)

from .hamiltonians import (
    build_floquet_hamiltonian,
    compute_lattice_phases,
    gamma_of_k_t
)


# the reference density operator rho_0 in the lattice basis {A,B}, 2*2 matrix
#still need to be colpeted
def reference_density_matrix(H, beta):
    """
    Compute the equilibrium reference density matrix for a
    two-band Hamiltonian with chemical potential mu = 0.

    Parameters
    ----------
    H : ndarray
        Hermitian Hamiltonian, shape (..., 2, 2).
    beta : float
        Inverse temperature. Assumes k_B = 1.

    Returns
    -------
    rho_0 : ndarray
        Reference density matrix, shape (..., 2, 2).
    """
    H = np.asarray(H, dtype=complex)

    if H.shape[-2:] != (2, 2):
        raise ValueError("H must have shape (..., 2, 2).")

    energies = np.linalg.eigvalsh(H)

    # For a traceless two-band Hamiltonian, the energies are ±E.
    E = np.max(np.abs(energies), axis=-1)

    # Evaluate tanh(beta*E/2)/E, including its limit at E=0.
    factor = np.empty_like(E, dtype=float)

    mask = E > 1e-12

    factor[mask] = np.tanh(beta * E[mask] / 2.0) / E[mask]
    factor[~mask] = beta / 2.0

    identity = np.eye(2, dtype=complex)

    rho_0 = 0.5 * (
        identity - factor[..., None, None] * H
    )

    return rho_0


def compute_fourier_coefficients(
    matrix_t: np.ndarray,
    time_axis: int = -3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes Fourier coefficients M^(n) on a uniform single-period grid
    t_j = j * T / N_t (j = 0, ..., N_t - 1) using the convention:

        M(t) = sum_n M^(n) * exp(-i * n * omega * t)
        M^(n) = (1 / N_t) * sum_j M(t_j) * exp(+i * 2*pi * n * j / N_t)

    Parameters
    ----------
    matrix_t : ndarray
        Time-periodic array of shape (*k_shape, N_t, 2, 2).
    time_axis : int, optional
        Axis corresponding to time (default: -3).

    Returns
    -------
    coeffs : ndarray
        Fourier coefficients M^(n), same shape as matrix_t.
    n_vals : ndarray
        Integer harmonic indices matching the FFT ordering, shape (N_t,).
    """
    matrix_t = np.asarray(matrix_t, dtype=complex)
    n_t = matrix_t.shape[time_axis]

    # np.fft.ifft computes (1/N_t) * sum_j x_j * exp(+i * 2*pi * n * j / N_t)
    coeffs = np.fft.ifft(matrix_t, axis=time_axis)
    n_vals = np.round(np.fft.fftfreq(n_t, d=1.0 / n_t)).astype(int)

    return coeffs, n_vals


def reconstruct_from_fourier_coefficients(
    coeffs: np.ndarray,
    time_axis: int = -3,
) -> np.ndarray:
    """
    Reconstructs a time-periodic matrix M(t_j) from its Fourier coefficients M^(n):

        M(t_j) = sum_n M^(n) * exp(-i * 2*pi * n * j / N_t)
    """
    return np.fft.fft(coeffs, axis=time_axis)


def solve_rta_fourier_coefficients(
    rho_0_fourier: np.ndarray,
    quasienergies: np.ndarray,
    n_vals: np.ndarray,
    omega: float,
    tau: float,
) -> np.ndarray:
    """
    Solves the steady-state RTA master equation in the Floquet-Fourier basis:

        rho_{alpha,beta}^(n) = rho_{0,alpha,beta}^(n) / (1 + i * tau * (omega_{alpha,beta} - n * omega))

    where omega_{alpha,beta} = epsilon_alpha - epsilon_beta.

    Parameters
    ----------
    rho_0_fourier : ndarray
        Fourier coefficients of rho_0 in the Floquet basis, shape (*k_shape, N_t, 2, 2).
    quasienergies : ndarray
        First-zone Floquet quasienergies, shape (*k_shape, 2).
    n_vals : ndarray
        Integer harmonic indices of shape (N_t,).
    omega : float
        Drive angular frequency.
    tau : float
        Relaxation time (tau >= 0).

    Returns
    -------
    rho_fourier : ndarray
        Steady-state Fourier coefficients rho_{alpha,beta}^(n), shape (*k_shape, N_t, 2, 2).
    """
    if tau < 0:
        raise ValueError(f"Relaxation time tau must be non-negative, got {tau}.")

    # omega_ab[..., alpha, beta] = epsilon_alpha - epsilon_beta, shape (*k_shape, 2, 2)
    omega_ab = quasienergies[..., :, None] - quasienergies[..., None, :]

    # Broadcast denominator to (*k_shape, N_t, 2, 2)
    n_omega = (n_vals * omega)[:, None, None]
    denom = 1.0 + 1j * tau * (omega_ab[..., None, :, :] - n_omega)

    return rho_0_fourier / denom


def compute_steady_state_density_matrix(
    H_t: np.ndarray,
    phi_t: np.ndarray,
    quasienergies: np.ndarray,
    omega: float,
    beta: float,
    tau: float,
) -> dict[str, np.ndarray]:
    """
    End-to-end RTA steady-state solver:
      1. Computes instantaneous equilibrium rho_0(k, t) in the lattice basis.
      2. Transforms rho_0(k, t) into the Floquet basis.
      3. Computes Fourier harmonics rho_{0,alpha,beta}^(n) via FFT.
      4. Applies the analytical RTA formula to obtain rho_{alpha,beta}^(n).
      5. Reconstructs rho(k, t) in both Floquet and lattice bases.

    Returns
    -------
    result : dict
        Keys:
          - 'n_vals'              : (N_t,) integer harmonic indices
          - 'rho_0_floquet_fourier': (*k_shape, N_t, 2, 2)
          - 'rho_floquet_fourier' : (*k_shape, N_t, 2, 2)
          - 'rho_floquet_t'       : (*k_shape, N_t, 2, 2)
          - 'rho_lattice_t'       : (*k_shape, N_t, 2, 2)
    """
    rho_0_lattice_t = reference_density_matrix(H_t, beta=beta)
    rho_0_floquet_t = transform_to_floquet_basis(rho_0_lattice_t, phi_t)

    rho_0_fourier, n_vals = compute_fourier_coefficients(rho_0_floquet_t)
    rho_fourier = solve_rta_fourier_coefficients(
        rho_0_fourier, quasienergies, n_vals, omega=omega, tau=tau
    )

    rho_floquet_t = reconstruct_from_fourier_coefficients(rho_fourier)
    rho_lattice_t = transform_to_lattice_basis(rho_floquet_t, phi_t)

    return {
        "n_vals": n_vals,
        "rho_0_floquet_fourier": rho_0_fourier,
        "rho_floquet_fourier": rho_fourier,
        "rho_floquet_t": rho_floquet_t,
        "rho_lattice_t": rho_lattice_t,
    }

