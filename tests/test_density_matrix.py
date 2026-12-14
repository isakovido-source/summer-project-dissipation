import numpy as np
from floquet_graphene.lattice import build_bz_grid
from floquet_graphene.hamiltonians import (
    build_floquet_hamiltonian,
    time_dependent_hamiltonian,
)
from floquet_graphene.floquet_space import (
    get_first_zone_floquet_states,
    reconstruct_floquet_states_in_time,
)
from floquet_graphene.relaxation import (
    compute_steady_state_density_matrix,
    reconstruct_from_fourier_coefficients,
)


def test_density_matrix_comprehensive():
    """
    Comprehensive physical and numerical verification of the RTA steady-state
    density matrix solver in Floquet-Fourier space.
    """
    n_grid = 8
    n_t = 65
    N = 8
    max_order = 8
    omega = 0.36
    A_0 = 1.2
    beta = 10.0
    tau = 5.0

    KX, KY = build_bz_grid(n_grid=n_grid)
    T = 2.0 * np.pi / omega
    t_grid = np.linspace(0.0, T, n_t, endpoint=False)

    # Build Floquet states and time-dependent Hamiltonian
    H_F = build_floquet_hamiltonian(
        KX, KY, N=N, omega=omega, A_0=A_0, max_order=max_order
    )
    quasienergies, floquet_modes = get_first_zone_floquet_states(H_F, N=N)
    phi_t = reconstruct_floquet_states_in_time(floquet_modes, t_grid, omega=omega)
    H_t = time_dependent_hamiltonian(KX, KY, t_grid, omega=omega, A_0=A_0)

    res = compute_steady_state_density_matrix(
        H_t=H_t,
        phi_t=phi_t,
        quasienergies=quasienergies,
        omega=omega,
        beta=beta,
        tau=tau,
    )

    n_vals = res["n_vals"]
    rho_0_fourier = res["rho_0_floquet_fourier"]
    rho_fourier = res["rho_floquet_fourier"]
    rho_flq_t = res["rho_floquet_t"]
    rho_lat_t = res["rho_lattice_t"]

    # 1. Exact Hermiticity in time (both bases) -> should be machine precision (~1e-14)
    herm_err_flq = np.max(np.abs(rho_flq_t - np.swapaxes(rho_flq_t.conj(), -1, -2)))
    herm_err_lat = np.max(np.abs(rho_lat_t - np.swapaxes(rho_lat_t.conj(), -1, -2)))
    assert herm_err_flq < 1e-12, f"Floquet-basis Hermiticity failed: {herm_err_flq:.2e}"
    assert herm_err_lat < 1e-12, f"Lattice-basis Hermiticity failed: {herm_err_lat:.2e}"

    # 2. Fourier-space Hermiticity: rho^(n) == (rho^(-n))^dagger
    # Exclude the Nyquist frequency (-N_t/2) which has no +N_t/2 partner for even N_t
    fourier_herm_err = 0.0
    for idx, n in enumerate(n_vals):
        if n == -n_t // 2:
            continue
        neg_idx = np.where(n_vals == -n)[0][0]
        diff = rho_fourier[..., idx, :, :] - np.swapaxes(
            rho_fourier[..., neg_idx, :, :].conj(), -1, -2
        )
        fourier_herm_err = max(fourier_herm_err, float(np.max(np.abs(diff))))
    assert fourier_herm_err < 1e-12, f"Fourier Hermiticity failed: {fourier_herm_err:.2e}"

    # 3. Trace conservation in time & Fourier space
    tr_flq_err = np.max(np.abs(np.trace(rho_flq_t, axis1=-2, axis2=-1) - 1.0))
    tr_lat_err = np.max(np.abs(np.trace(rho_lat_t, axis1=-2, axis2=-1) - 1.0))
    tr_n0_err = np.max(np.abs(np.trace(rho_fourier[..., 0, :, :], axis1=-2, axis2=-1) - 1.0))
    tr_nonzero_err = np.max(np.abs(np.trace(rho_fourier[..., 1:, :, :], axis1=-2, axis2=-1)))
    assert tr_flq_err < 1e-4, f"Tr(rho_floquet) != 1: {tr_flq_err:.2e}"
    assert tr_lat_err < 1e-4, f"Tr(rho_lattice) != 1: {tr_lat_err:.2e}"
    assert tr_n0_err < 1e-4, f"Tr(rho^(0)) != 1: {tr_n0_err:.2e}"
    assert tr_nonzero_err < 1e-4, f"Tr(rho^(n!=0)) != 0: {tr_nonzero_err:.2e}"

    # 4. Positivity: eigenvalues of rho(t) must lie in [0, 1]
    eigs_flq = np.linalg.eigvalsh(rho_flq_t)
    eigs_lat = np.linalg.eigvalsh(rho_lat_t)
    min_eig = min(float(np.min(eigs_flq)), float(np.min(eigs_lat)))
    max_eig = max(float(np.max(eigs_flq)), float(np.max(eigs_lat)))
    assert min_eig >= -1e-4, f"Negative eigenvalue detected: {min_eig:.2e}"
    assert max_eig <= 1.0 + 1e-4, f"Eigenvalue > 1 detected: {max_eig:.2e}"

    # 5. Aliasing / FFT convergence check: magnitude of highest harmonics
    high_freq_mask = np.abs(n_vals) >= (n_t // 2 - 2)
    nyquist_amp_rho0 = float(np.max(np.abs(rho_0_fourier[..., high_freq_mask, :, :])))
    nyquist_amp_rho = float(np.max(np.abs(rho_fourier[..., high_freq_mask, :, :])))
    assert nyquist_amp_rho0 < 1e-5, f"Aliasing in rho_0 FFT (increase N_t): {nyquist_amp_rho0:.2e}"
    assert nyquist_amp_rho < 1e-6, f"Aliasing in rho FFT (increase N_t): {nyquist_amp_rho:.2e}"

    # 6. Master equation residual check in time domain:
    #    d/dt rho_{ab}(t) + i * omega_{ab} * rho_{ab}(t) + (rho_{ab}(t) - rho_{0,ab}(t)) / tau == 0
    drho_dt_fourier = (-1j * n_vals * omega)[:, None, None] * rho_fourier
    drho_dt = reconstruct_from_fourier_coefficients(drho_dt_fourier)
    rho_0_flq_t = reconstruct_from_fourier_coefficients(rho_0_fourier)
    omega_ab = quasienergies[..., :, None] - quasienergies[..., None, :]
    residual = (
        drho_dt
        + 1j * omega_ab[..., None, :, :] * rho_flq_t
        + (rho_flq_t - rho_0_flq_t) / tau
    )
    master_eq_err = float(np.max(np.abs(residual)))
    assert master_eq_err < 1e-12, f"Master equation residual too large: {master_eq_err:.2e}"

    # 7. Analytical limits: tau = 0 and tau -> inf
    res_fast = compute_steady_state_density_matrix(
        H_t=H_t, phi_t=phi_t, quasienergies=quasienergies, omega=omega, beta=beta, tau=0.0
    )
    fast_limit_err = float(
        np.max(np.abs(res_fast["rho_floquet_fourier"] - res_fast["rho_0_floquet_fourier"]))
    )
    assert fast_limit_err < 1e-14, f"tau=0 limit failed: {fast_limit_err:.2e}"

    res_slow = compute_steady_state_density_matrix(
        H_t=H_t, phi_t=phi_t, quasienergies=quasienergies, omega=omega, beta=beta, tau=1e6
    )
    slow_offdiag_err = float(np.max(np.abs(res_slow["rho_floquet_fourier"][..., 0, 0, 1])))
    slow_nonzero_err = float(np.max(np.abs(res_slow["rho_floquet_fourier"][..., 1:, :, :])))
    assert slow_offdiag_err < 1e-3, f"tau->inf off-diagonal did not vanish: {slow_offdiag_err:.2e}"
    assert slow_nonzero_err < 1e-3, f"tau->inf n!=0 harmonics did not vanish: {slow_nonzero_err:.2e}"

    # Print diagnostic summary
    print("=== Comprehensive Density Matrix Test Passed ===")
    print(f"1. Hermiticity (Floquet / Lattice) : {herm_err_flq:.2e} / {herm_err_lat:.2e}")
    print(f"2. Fourier Hermiticity             : {fourier_herm_err:.2e}")
    print(f"3. Trace error (Floquet / Lattice) : {tr_flq_err:.2e} / {tr_lat_err:.2e}")
    print(f"4. Eigenvalues range [min, max]    : [{min_eig:.6f}, {max_eig:.6f}]")
    print(f"5. High-freq aliasing (rho_0 / rho): {nyquist_amp_rho0:.2e} / {nyquist_amp_rho:.2e}")
    print(f"6. Master equation residual        : {master_eq_err:.2e}")
    print(f"7. Limits (tau=0 / tau=1e6 offdiag): {fast_limit_err:.2e} / {slow_offdiag_err:.2e}")


if __name__ == "__main__":
    test_density_matrix_comprehensive()