import numpy as np  # pyright: ignore[reportMissingImports]
from floquet_graphene.lattice import build_bz_grid
from floquet_graphene.hamiltonians import build_floquet_hamiltonian
from floquet_graphene.floquet_space import (
    get_first_zone_floquet_states,
    reconstruct_floquet_states_in_time,
)


def test_floquet_space_reconstruction():
    n_grid = 8
    n_t = 64
    N = 8
    max_order = 5
    omega = 0.36
    A_0 = 1.2

    KX, KY = build_bz_grid(n_grid=n_grid)
    T = 2.0 * np.pi / omega
    t_grid = np.linspace(0.0, T, n_t, endpoint=False)

    # 1. Build H_F and extract first-zone states
    H_F = build_floquet_hamiltonian(
        KX, KY, N=N, omega=omega, A_0=A_0, max_order=max_order
    )
    quasienergies, floquet_modes = get_first_zone_floquet_states(H_F, N=N)

    assert quasienergies.shape == (n_grid, n_grid, 2)
    assert floquet_modes.shape == (n_grid, n_grid, 2 * N + 1, 2, 2)
    assert np.all(np.abs(quasienergies) <= omega / 2.0 + 1e-10), (
        "Quasienergies outside first Floquet zone!"
    )

    # 2. Reconstruct |phi_alpha(k, t)> in time
    phi_t = reconstruct_floquet_states_in_time(floquet_modes, t_grid, omega=omega)
    assert phi_t.shape == (n_grid, n_grid, n_t, 2, 2)

    # 3. Instantaneous orthonormality: <phi_alpha(t) | phi_beta(t)> == delta_{alpha, beta}
    overlap = np.matmul(np.swapaxes(phi_t.conj(), -1, -2), phi_t)
    identity = np.eye(2, dtype=complex)
    max_err = np.max(np.abs(overlap - identity))
    assert np.allclose(overlap, identity, atol=1e-4), (
        f"Instantaneous orthonormality failed! max_err={max_err:.2e}"
    )

    # 4. Time periodicity: |phi_alpha(t=T)> == |phi_alpha(t=0)>
    phi_0_and_T = reconstruct_floquet_states_in_time(
        floquet_modes, np.array([0.0, T]), omega=omega
    )
    assert np.allclose(phi_0_and_T[..., 0, :, :], phi_0_and_T[..., 1, :, :], atol=1e-12), (
        "Floquet states are not T-periodic!"
    )

    print(f"floquet_space passed! (max orthonormality error = {max_err:.2e})")


if __name__ == "__main__":
    test_floquet_space_reconstruction()