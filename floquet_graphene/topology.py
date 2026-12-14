"""
Topological invariants: Berry-flux / Chern number via the Fukui-Hatsugai-Suzuki
(FHS) lattice method, and the winding number of a quasienergy gap.
"""

# hello future me or another tring to use the code. 
# this section of it, "topology" is probely by far the worst and most convoluted. 
# the first part is some initial functions that calculate a chern number for a spesific band.
# the other part is with the non-abelian methos wich does a lot at once. It may give unacuurate results and for 
# that there are changing grid resulution and checks and such, but it is quite shaky.
#
# currntly, those function seem to provide good results but all should be taken with caution. 
# 

import math
from dataclasses import dataclass

import numpy as np  # type: ignore[import-not-found]

from .constants import (
    AMPLITUDE,
    HOPPING,
    POLARIZATION,
    LATTICE_CONSTANT,
    FLUX_THRESHOLD,
    MIN_RESOLVABLE_GAP,
    ELECTRON_CHARGE,
    H_BAR,
    z_from_amplitude,
)
from .lattice import build_bz_grid
from .hamiltonians import build_floquet_hamiltonian
from .gaps import compute_band_gaps_spectrum, compute_band_isolation_gap_from_evals

# ======================================================================
# The initial calculation functions
# ----------------------------------------------------------------------
#  Those are the first function we built to calculate the topological
#  Invariant for a signle band. Those seem to work but somewhat slow, 
#  and cant do many at once.
# ======================================================================


# Chern naive calculation, FHS method. 
# Outputs: chen num, raw chern num, max_flux, bandgap between niegboor bands (we need it to be nonzero)
# Has a runtime of about 
def evaluate_fhs_on_grid(
    w,                                     # frequency omega
    N_rep,                                 # the number of Floquet replicas, H_F is 2(2N+1)*2(2N+1)
    band_idx,                              # the band we calculate the chern number for
    N_grid,                                # the grid resulution of the BZ
    A_0=AMPLITUDE,                         # the Amp in the hamiltonian H_F
    t=HOPPING,                             # the hopping
    pol=POLARIZATION,                      # the polariozation
    a=LATTICE_CONSTANT,                    # lattice constant
    max_order=1,                           # the number of Forier term H_n,H_-n in H_F
    hamiltonian_builder = build_floquet_hamiltonian 
):
    """
    Evaluates Berry flux and Chern number for 'band_idx' on a fixed N_grid x N_grid mesh.

    Parameters
    ----------
    w : float
        Drive frequency omega.
    N_rep : int
        Floquet sector truncation order.
    band_idx : int
        Index of the target Floquet band.
    N_grid : int
        Discretization size per BZ reciprocal vector direction.
    A_0 : float
        Vector potential amplitude.
    t : float
        Nearest-neighbor hopping parameter.
    pol : str
        Polarization type ("circular", etc.).
    a : float
        Carbon-carbon distance.
    max_order : int
        Maximum photon coupling order retained in the Floquet Hamiltonian.

    Returns
    -------
    chern_number : int
        Quantized Chern number.
    chern_sum : float
        Raw unrounded Chern sum (Berry flux / 2*pi).
    max_flux : float
        Maximum Berry flux per plaquette |F12|.
    isolation_gap : float
        Minimum direct gap isolating band_idx from its adjacent bands across the BZ.
    """
    KX, KY = build_bz_grid(N_grid, a=a)

    H_F_all = hamiltonian_builder(
        KX, KY, N=N_rep, omega=w, A_0=A_0, t=t, pol=pol, a=a, max_order=max_order
    )
    evals_all, evecs_all = np.linalg.eigh(H_F_all)

    # Direct isolation gap from both neighboring bands
    isolation_gap, _, _ = compute_band_isolation_gap_from_evals(evals_all, band_idx)

    # Link variables and Berry flux calculation
    u_grid = evecs_all[..., band_idx]
    u_next_x = np.roll(u_grid, shift=-1, axis=0)
    u_next_y = np.roll(u_grid, shift=-1, axis=1)

    overlap_x = np.sum(np.conj(u_grid) * u_next_x, axis=-1)
    overlap_y = np.sum(np.conj(u_grid) * u_next_y, axis=-1)

    Ux = overlap_x / (np.abs(overlap_x) + 1e-12)
    Uy = overlap_y / (np.abs(overlap_y) + 1e-12)

    Ux_next_y = np.roll(Ux, shift=-1, axis=1)
    Uy_next_x = np.roll(Uy, shift=-1, axis=0)
    W_plaq = Ux * Uy_next_x * np.conj(Ux_next_y) * np.conj(Uy)

    F12 = np.angle(W_plaq)
    max_flux = float(np.max(np.abs(F12)))

    chern_sum = float(np.sum(F12) / (2.0 * np.pi))
    chern_number = int(np.round(chern_sum))

    return chern_number, chern_sum, max_flux, isolation_gap


def compute_floquet_chern_adaptive(
    N,
    band_idx,
    omega,
    A_0=AMPLITUDE,
    t=HOPPING,
    pol=POLARIZATION,
    a=LATTICE_CONSTANT,
    flux_threshold=FLUX_THRESHOLD,
    gap_threshold=MIN_RESOLVABLE_GAP,
    max_grid=360,
    max_order=1,
    hamiltonian_builder = build_floquet_hamiltonian
):
    """
    Computes the Chern number of 'band_idx' adaptively.
    Initial grid size scales inversely with frequency to resolve narrow avoided crossings.
    Returns (None, 0.0, isolation_gap, max_flux, N_grid) if:
      1. The band touches an adjacent band (isolation_gap < gap_threshold).
      2. The grid reaches max_grid without achieving stability and max_flux < flux_threshold.
    """
    if N == 0:
        return None, 0.0, 0.0, 0.0, 60

    z_param = (ELECTRON_CHARGE * A_0 * a) / H_BAR
    energy_drive = max(H_BAR * omega, 1e-4)
    energy_hop = max(t, 1e-4)

    # Initial grid scaling heuristic: lower frequency requires finer k-space sampling
    n_freq_heuristic = int(np.ceil(60.0 * (energy_hop / energy_drive)))
    n_driving_heuristic = int(np.ceil((2.0 * np.pi) / max(z_param, 1e-3)))

    estimated_n = max(n_freq_heuristic, n_driving_heuristic)
    N_grid = int(np.clip(estimated_n, 60, 200))
    step_increase = 30

    prev_c_num = None
    c_num, c_sum, max_flux, isolation_gap = 0, 0.0, 0.0, 0.0

    while N_grid <= max_grid:
        c_num, c_sum, max_flux, isolation_gap = evaluate_fhs_on_grid(
            w=omega,
            N_rep=N,
            band_idx=band_idx,
            N_grid=N_grid,
            A_0=A_0,
            t=t,
            pol=pol,
            a=a,
            max_order=max_order,
            hamiltonian_builder = hamiltonian_builder 
        )

        # Abort if band is degenerate or unisolated
        if isolation_gap < gap_threshold:
            print(
                f"    [FHS Abort] band={band_idx}: gap is closed or unresolvable "
                f"({isolation_gap:.2e} < {gap_threshold:.2e}) on {N_grid}x{N_grid}."
            )
            return None, 0.0, isolation_gap, max_flux, N_grid

        flux_ok = max_flux < flux_threshold
        stable_ok = (prev_c_num is not None) and (prev_c_num == c_num)

        # Successfully converged
        if flux_ok and stable_ok:
            return c_num, c_sum, isolation_gap, max_flux, N_grid

        if not flux_ok:
            print(
                f"    [FHS Refinement] band={band_idx}: max_flux={max_flux:.2f} rad >= "
                f"{flux_threshold:.2f} rad on {N_grid}x{N_grid}. Increasing grid..."
            )
        elif not stable_ok and prev_c_num is not None:
            print(
                f"    [FHS Refinement] band={band_idx}: Chern number changed "
                f"{prev_c_num:+d} -> {c_num:+d} between grids. Refining..."
            )

        prev_c_num = c_num
        N_grid += step_increase

    # If the loop completes without meeting the convergence criteria, reject the result
    print(
        f"    [Warning] band={band_idx}: reached max_grid={max_grid} without convergence. "
        f"Last candidate C={c_num}, max_flux={max_flux:.2f} rad, isolation_gap={isolation_gap:.2e}. "
        f"Returning None to prevent unphysical topological numbers."
    )
    return None, 0.0, isolation_gap, max_flux, max_grid


def compute_winding_number_for_band(
    target_band,
    omega,
    A_0=AMPLITUDE,
    t=HOPPING,
    pol=POLARIZATION,
    a=LATTICE_CONSTANT,
    M=None,
    max_grid=300,
    max_order=1,
    hamiltonian_builder = build_floquet_hamiltonian
):
    """
    Computes the winding number W above band 'target_band':
      W = sum_{beta = 0}^{target_band} C_{beta}
    Verifies that the target gap is open using compute_band_gaps_spectrum.
    """
    if M is None:
        M = max(2, int(math.ceil(6.0 * t / omega)))

    total_bands = 2 * (2 * M + 1)
    if target_band < 0 or target_band >= total_bands:
        raise ValueError(
            f"target_band {target_band} is invalid for M={M} (total bands available: 0 to {total_bands - 1})"
        )

    # 1. Verify that the target gap above target_band is open across the entire BZ
    _, target_gap, _, _ = compute_band_gaps_spectrum(
        omega=omega,
        M=M,
        target_band=target_band,
        A_0=A_0,
        t=t,
        pol=pol,
        a=a,
        max_order=max_order,
        N_k=80,
        hamiltonian_builder = hamiltonian_builder
    )

    if target_gap is None or target_gap < MIN_RESOLVABLE_GAP:
        gap_str = f"{target_gap:.2e}" if target_gap is not None else "None"
        print(
            f"    [!] Target gap above band {target_band} is closed ({gap_str}). "
            f"Winding number undefined."
        )
        return None

    # 2. Sum Chern numbers of all isolated bands below the open gap
    W_sum = 0
    for beta in range(target_band + 1):
        c_beta, _, _, _, _ = compute_floquet_chern_adaptive(
            N=M,
            band_idx=beta,
            omega=omega,
            A_0=A_0,
            t=t,
            pol=pol,
            a=a,
            gap_threshold=MIN_RESOLVABLE_GAP,
            max_grid=max_grid,
            max_order=max_order,
            hamiltonian_builder = hamiltonian_builder
        )

        if c_beta is None:
            print(
                f"    [!] Band {beta} could not be resolved reliably. "
                f"Aborting winding number computation."
            )
            return None

        W_sum += c_beta

    return W_sum


def compute_winding_and_gaps_at_drive(
    omega,
    A_0=AMPLITUDE,
    t=HOPPING,
    pol=POLARIZATION,
    a=LATTICE_CONSTANT,
    max_order=1,
    N_k=70,
    hamiltonian_builder=build_floquet_hamiltonian,
):
    """
    Direct gaps at ε≈0 and ε≈±ħω/2, plus winding numbers W(0) and W(ħω/2),
    at one drive point (omega, A_0). Replica cutoff M = ceil(6 t / omega),
    same rule as the existing frequency sweep.
    """
    current_M = max(2, int(math.ceil(6.0 * t / omega)))
    band_val_0 = 2 * current_M
    band_cond_0 = 2 * current_M + 1

    gap_lower, gap_0, _, _ = compute_band_gaps_spectrum(
        omega=omega, M=current_M, target_band=band_val_0, A_0=A_0, t=t, pol=pol,
        a=a, max_order=max_order, N_k=N_k, hamiltonian_builder=hamiltonian_builder,
    )
    _, gap_upper, _, _ = compute_band_gaps_spectrum(
        omega=omega, M=current_M, target_band=band_cond_0, A_0=A_0, t=t, pol=pol,
        a=a, max_order=max_order, N_k=N_k, hamiltonian_builder=hamiltonian_builder,
    )

    w0 = compute_winding_number_for_band(
        target_band=band_val_0, omega=omega, A_0=A_0, t=t, pol=pol,
        a=a, M=current_M, max_order=max_order, hamiltonian_builder=hamiltonian_builder,
    )
    wh = compute_winding_number_for_band(
        target_band=band_cond_0, omega=omega, A_0=A_0, t=t, pol=pol,
        a=a, M=current_M, max_order=max_order, hamiltonian_builder=hamiltonian_builder,
    )

    return {
        "omega": float(omega),
        "A_0": float(A_0),
        "z": float(z_from_amplitude(A_0, a=a)),
        "M": current_M,
        "gap_0": gap_0,
        "gap_plus": gap_upper,
        "gap_minus": gap_lower,
        "W_0": w0,
        "W_half": wh,
    }



# ======================================================================
# FAST MULTI-BAND / MULTIPLET INVARIANTS - An potimaized version
# ----------------------------------------------------------------------
# Same Fukui-Hatsugai-Suzuki (FHS) lattice method as above, but organised so
# that ONE diagonalisation per k-grid is shared by every band / gap we want.
#
# Why this is faster
#   The older functions (compute_floquet_chern_adaptive ->
#   compute_winding_number_for_band) rebuild H_F and diagonalise it again for
#   every single band below the gap: ~11 bands x >=2 grids x 2 gaps per point
#   of the heat-map. Here H_F is built and diagonalised once per grid and the
#   link variables of all bands are read from the same eigenvectors.
#
# Why this is more robust
#   W(gap above band alpha) = sum of the Chern numbers of bands 0..alpha.
#   FHS (Eq. 16 of the paper you sent) gives this sum DIRECTLY as the
#   non-Abelian Chern number of the multiplet {0..alpha}, using the link
#   variable  U = det[ psi^dagger(k) psi(k+mu) ] / |det[...]|.
#   It only needs the gap ABOVE alpha to be open. The older route required
#   every individual band below to be isolated, and returned None (a white
#   cell in the heat-map) as soon as two bands inside the multiplet touched.
# ======================================================================

@dataclass
class InvariantResult:
    """Outcome of one invariant (a winding number or a Chern number)."""
    value: "int | None"   # the integer invariant, or None if it is not defined/reliable
    status: str           # "ok" | "gap_closed" | "not_converged"
    gap: float            # smallest direct gap relevant for this invariant
    max_flux: float       # largest |plaquette flux| on the last grid used (rad)
    grid: int             # N of the N x N grid on which the result was obtained


def _unit_modulus(z):
    """z/|z|, with 0 mapped to 0 (a singular link variable gives zero flux)."""
    mag = np.abs(z)
    return z / np.where(mag > 1e-300, mag, 1.0)


def _plaquette_flux(Ux, Uy):
    """
    FHS lattice field strength  F = arg( U1(k) U2(k+1) U1(k+2)^-1 U2(k)^-1 ).
    Ux, Uy: unit-modulus link variables, axes 0/1 = the two BZ directions
    (extra trailing axes, e.g. a band axis, are allowed).
    """
    Ux_next_y = np.roll(Ux, -1, axis=1)
    Uy_next_x = np.roll(Uy, -1, axis=0)
    return np.angle(Ux * Uy_next_x * np.conj(Ux_next_y) * np.conj(Uy))


def multiplet_plaquette_flux(evecs, n_bands):
    """
    Plaquette fluxes of the multiplet made of the lowest `n_bands` bands
    (non-Abelian FHS link, Eq. 16). Sum(F)/(2 pi) = sum of their Chern numbers.

    evecs : (Nx, Ny, D, D) eigenvectors as columns, sorted by energy.
    """
    V = evecs[..., :n_bands]                          # (Nx, Ny, D, n)
    Vh = np.conj(V).swapaxes(-1, -2)                  # (Nx, Ny, n, D)
    det_x = np.linalg.det(Vh @ np.roll(V, -1, axis=0))
    det_y = np.linalg.det(Vh @ np.roll(V, -1, axis=1))
    return _plaquette_flux(_unit_modulus(det_x), _unit_modulus(det_y))


def band_plaquette_flux_all(evecs):
    """
    Abelian plaquette flux of EVERY band at once -> array (Nx, Ny, D).
    (One einsum instead of one full calculation per band.)
    """
    ox = np.einsum("xyib,xyib->xyb", np.conj(evecs), np.roll(evecs, -1, axis=0))
    oy = np.einsum("xyib,xyib->xyb", np.conj(evecs), np.roll(evecs, -1, axis=1))
    return _plaquette_flux(_unit_modulus(ox), _unit_modulus(oy))


def diagonalize_floquet_on_grid(
    omega, M, N_grid, A_0, t, pol, a, max_order,
    hamiltonian_builder=build_floquet_hamiltonian,
):
    """Build H_F on an N_grid x N_grid BZ mesh and diagonalise it ONCE."""
    KX, KY = build_bz_grid(N_grid, a=a)
    H_F = hamiltonian_builder(
        KX, KY, N=M, omega=omega, A_0=A_0, t=t, pol=pol, a=a, max_order=max_order
    )
    return np.linalg.eigh(H_F)


def _initial_grid_estimate(omega, A_0, t, a):
    """Same starting-grid heuristic as compute_floquet_chern_adaptive."""
    z_param = (ELECTRON_CHARGE * A_0 * a) / H_BAR
    energy_drive = max(H_BAR * omega, 1e-4)
    energy_hop = max(t, 1e-4)
    n_freq = int(np.ceil(60.0 * (energy_hop / energy_drive)))
    n_drive = int(np.ceil((2.0 * np.pi) / max(z_param, 1e-3)))
    return int(np.clip(max(n_freq, n_drive), 60, 200))


def _adaptive_invariants(
    keys, evaluate, omega, M, A_0, t, pol, a, max_order, hamiltonian_builder,
    flux_threshold, max_grid, initial_grid, grid_step, verbose,
):
    """
    Shared grid-refinement loop. For each key (a gap or a band) an invariant is
    accepted only when
        (i)  its largest plaquette flux is below flux_threshold, and
        (ii) the same integer was obtained on the previous (coarser) grid.
    A key whose gap is closed is finished immediately ("gap_closed").
    Keys that are still unresolved at max_grid get value None ("not_converged")
    instead of a number we cannot trust.

    evaluate(active_keys, evals, evecs) -> {key: (value_or_None, gap, max_flux)}
    """
    if initial_grid is None:
        initial_grid = _initial_grid_estimate(omega, A_0, t, a)
    N_grid = min(initial_grid, max_grid)

    results, previous, last = {}, {}, {}
    active = list(keys)

    while active and N_grid <= max_grid:
        evals, evecs = diagonalize_floquet_on_grid(
            omega, M, N_grid, A_0, t, pol, a, max_order, hamiltonian_builder
        )
        current = evaluate(active, evals, evecs)

        for key in list(active):
            value, gap, max_flux = current[key]
            last[key] = (gap, max_flux, N_grid)

            if value is None:
                results[key] = InvariantResult(None, "gap_closed", gap, max_flux, N_grid)
                active.remove(key)
            elif max_flux < flux_threshold and previous.get(key) == value:
                results[key] = InvariantResult(value, "ok", gap, max_flux, N_grid)
                active.remove(key)
            else:
                if verbose and previous.get(key) not in (None, value):
                    print(f"    [refine] {key}: {previous[key]:+d} -> {value:+d} on {N_grid}x{N_grid}")
                previous[key] = value

        N_grid += grid_step

    for key in active:
        gap, max_flux, grid = last.get(key, (0.0, 0.0, N_grid))
        if verbose:
            print(f"    [not converged] {key}: max_grid={max_grid} reached (max_flux={max_flux:.2f} rad)")
        results[key] = InvariantResult(None, "not_converged", gap, max_flux, grid)

    return results


def compute_windings_fast(
    omega,
    target_bands=None,
    M=5,
    A_0=AMPLITUDE,
    t=HOPPING,
    pol=POLARIZATION,
    a=LATTICE_CONSTANT,
    max_order=None,
    flux_threshold=FLUX_THRESHOLD,
    gap_threshold=MIN_RESOLVABLE_GAP,
    max_grid=180,
    initial_grid=None,
    grid_step=30,
    hamiltonian_builder=build_floquet_hamiltonian,
    verbose=False,
):
    """
    Winding numbers of several quasienergy gaps from ONE diagonalisation per grid.

    W(gap above band alpha) = sum of the Chern numbers of bands 0..alpha, computed
    directly as the non-Abelian Chern number of that multiplet. Only the gap above
    alpha has to be open.

    Parameters
    ----------
    target_bands : iterable of int or None
        Band indices alpha. None -> (2M, 2M+1): the gaps at eps = 0 and
        eps = hbar*omega/2 (the two panels of Fig. 4 in Perez-Piskunow et al.).
    M : int
        Floquet replicas -M..+M (D = 2(2M+1) bands).
    max_order : int or None
        Photon-coupling order kept in H_F. None -> 2*M.

    Returns
    -------
    dict {alpha: InvariantResult}. result.value is the integer W, or None when
    result.status is "gap_closed" or "not_converged".
    """
    if max_order is None:
        max_order = 2 * M
    total_bands = 2 * (2 * M + 1)
    if target_bands is None:
        target_bands = (2 * M, 2 * M + 1)
    target_bands = list(target_bands)
    for alpha in target_bands:
        if not 0 <= alpha < total_bands - 1:
            raise ValueError(f"target band {alpha} has no gap above it for M={M} (valid: 0..{total_bands - 2})")

    def evaluate(active, evals, evecs):
        out = {}
        for alpha in active:
            gap = float(np.min(evals[..., alpha + 1] - evals[..., alpha]))
            if gap < gap_threshold:
                out[alpha] = (None, gap, 0.0)
                continue
            flux = multiplet_plaquette_flux(evecs, alpha + 1)
            out[alpha] = (int(np.round(flux.sum() / (2.0 * np.pi))), gap, float(np.abs(flux).max()))
        return out

    return _adaptive_invariants(
        target_bands, evaluate, omega, M, A_0, t, pol, a, max_order, hamiltonian_builder,
        flux_threshold, max_grid, initial_grid, grid_step, verbose,
    )


def compute_all_chern_numbers_fast(
    omega,
    M=5,
    A_0=AMPLITUDE,
    t=HOPPING,
    pol=POLARIZATION,
    a=LATTICE_CONSTANT,
    max_order=None,
    flux_threshold=FLUX_THRESHOLD,
    gap_threshold=MIN_RESOLVABLE_GAP,
    max_grid=180,
    initial_grid=None,
    grid_step=30,
    hamiltonian_builder=build_floquet_hamiltonian,
    verbose=False,
):
    """
    Chern number of EVERY Floquet band from one diagonalisation per grid.

    A band's Chern number is defined only if it is separated from both of its
    neighbours (the lowest/highest band of the truncation have one neighbour).
    Otherwise result.status == "gap_closed" and result.value is None.

    Returns dict {band_index: InvariantResult}.
    """
    if max_order is None:
        max_order = 2 * M
    total_bands = 2 * (2 * M + 1)

    def evaluate(active, evals, evecs):
        flux_all = band_plaquette_flux_all(evecs)              # (Nx, Ny, D)
        out = {}
        for n in active:
            gaps = []
            if n > 0:
                gaps.append(float(np.min(evals[..., n] - evals[..., n - 1])))
            if n < total_bands - 1:
                gaps.append(float(np.min(evals[..., n + 1] - evals[..., n])))
            gap = min(gaps)
            if gap < gap_threshold:
                out[n] = (None, gap, 0.0)
                continue
            flux = flux_all[..., n]
            out[n] = (int(np.round(flux.sum() / (2.0 * np.pi))), gap, float(np.abs(flux).max()))
        return out

    return _adaptive_invariants(
        range(total_bands), evaluate, omega, M, A_0, t, pol, a, max_order, hamiltonian_builder,
        flux_threshold, max_grid, initial_grid, grid_step, verbose,
    )