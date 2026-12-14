"""
Plotting routines for Floquet bands, Dirac cuts, and topological invariant sweeps.
"""

import os
import math

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from .constants import AMPLITUDE, HOPPING, POLARIZATION, LATTICE_CONSTANT, MIN_RESOLVABLE_GAP
from .lattice import get_lattice_vectors, build_bz_grid, dirac_cut_grid
from .hamiltonians import build_floquet_hamiltonian
from .gaps import compute_band_gaps_spectrum
from .topology import (
    compute_floquet_chern_adaptive,
    compute_winding_and_gaps_at_drive,
    compute_windings_fast
)



# HTML plot of energy bands - not very important
def compute_and_save_interactive_plotly(
    N,
    omega,
    output_folder,
    c_lower,
    c_upper,
    A_0=AMPLITUDE,
    t=HOPPING,
    pol=POLARIZATION,
    a=LATTICE_CONSTANT,
    max_order=1,
    grid_size=60,
    save_html=False,
    hamiltonian_builder = build_floquet_hamiltonian
):
    """
    Generates and saves a 3D interactive Plotly surface of the central Floquet bands.
    """
    KX, KY = build_bz_grid(grid_size, a=a)

    H_F_all = hamiltonian_builder(
        KX, KY, N=N, omega=omega, A_0=A_0, t=t, pol=pol, a=a, max_order=max_order
    )
    bands = np.linalg.eigvalsh(H_F_all)

    fig = go.Figure()
    c_lower_str = f"{c_lower:+d}" if c_lower is not None else "Undef"
    c_upper_str = f"{c_upper:+d}" if c_upper is not None else "Undef"

    band_lower = 2 * N
    band_upper = 2 * N + 1

    fig.add_trace(go.Surface(
        x=KX, y=KY, z=bands[:, :, band_lower],
        name=f'Central Valence Band {band_lower} (C = {c_lower_str})',
        showscale=False, colorscale='Blues', opacity=0.85
    ))

    fig.add_trace(go.Surface(
        x=KX, y=KY, z=bands[:, :, band_upper],
        name=f'Central Conduction Band {band_upper} (C = {c_upper_str})',
        showscale=False, colorscale='Reds', opacity=0.85
    ))

    title_text = (
        f'Floquet Bands (N={N}, A0={A_0}, w={omega}, t={t}, pol={pol:+d})<br>'
        f'<b>C_val = {c_lower_str}, C_cond = {c_upper_str}</b>'
    )
    fig.update_layout(
        title=title_text,
        scene=dict(xaxis_title='kx', yaxis_title='ky', zaxis_title='Quasienergy'),
        width=950,
        height=750,
    )

    img_name = f"floquet_3D_N={N}_A0={A_0}_w={omega}_pol={pol}_C_upper={c_upper_str}.png"
    img_path = os.path.join(output_folder, img_name)
    fig.write_image(img_path, scale=3)
    print(f"    Saved static 3D image: {img_path}")

    if save_html:
        file_name = f"floquet_3D_N={N}_A0={A_0}_w={omega}_pol={pol}_C_upper={c_upper_str}.html"
        file_path = os.path.join(output_folder, file_name)
        fig.write_html(file_path)
        print(f"    Saved interactive HTML: {file_path}")


# a 2D cut along the dirac points of the 2 central Floquet bands with their Chern number
#already given the relevant chern nubers and just plots a graph of the bands 
def compute_and_save_2d_dirac_cut(
    N,
    omega,
    output_folder,
    c_lower,
    c_upper,
    A_0=AMPLITUDE,
    t=HOPPING,
    pol=POLARIZATION,
    a=LATTICE_CONSTANT,
    max_order=1,
    num_pts=500,
    hamiltonian_builder = build_floquet_hamiltonian
):
    """
    Plots the 2D quasienergy slice across the K - K' Dirac cut against the static spectrum.
    """
    a1, a2, _, _ = get_lattice_vectors(a=a)
    KX, KY, ky_min, ky_max = dirac_cut_grid(a=a, num_pts=num_pts)
    ky_vals = KY[:, 0]

    H_F = hamiltonian_builder(
        KX, KY, N=N, omega=omega, A_0=A_0, t=t, pol=pol, a=a, max_order=max_order
    )
    evals = np.linalg.eigvalsh(H_F)[:, 0, :]

    band_lower = 2 * N
    band_upper = 2 * N + 1
    val_floq = evals[:, band_lower]
    cond_floq = evals[:, band_upper]

    k_dot_a1 = KX * a1[0] + KY * a1[1]
    k_dot_a2 = KX * a2[0] + KY * a2[1]
    gamma_0 = -t * (1.0 + np.exp(1j * k_dot_a1) + np.exp(1j * k_dot_a2))[:, 0]
    e_stat = np.abs(gamma_0)

    c_lower_str = f"{c_lower:+d}" if c_lower is not None else "Undef"
    c_upper_str = f"{c_upper:+d}" if c_upper is not None else "Undef"

    plt.figure(figsize=(9, 5.5))
    plt.plot(ky_vals, e_stat, 'k--', alpha=0.45, label="Static Conduction ($A_0=0$)")
    plt.plot(ky_vals, -e_stat, 'k--', alpha=0.45, label="Static Valence ($A_0=0$)")
    plt.plot(ky_vals, cond_floq, 'r-', linewidth=2.0, label=f"Central Conduction (C = {c_upper_str})")
    plt.plot(ky_vals, val_floq, 'b-', linewidth=2.0, label=f"Central Valence (C = {c_lower_str})")

    ky_K_prime = -2.0 * np.pi / (3.0 * np.sqrt(3.0) * a)
    ky_K = +2.0 * np.pi / (3.0 * np.sqrt(3.0) * a)
    plt.axvline(ky_K_prime, color='darkgreen', linestyle=':', linewidth=1.5, label=r"Dirac Point $K'$")
    plt.axvline(ky_K, color='purple', linestyle=':', linewidth=1.5, label=r"Dirac Point $K$")
    plt.axhline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.7)

    plt.title(
        f"2D Cut Through Dirac Points ($k_x = 2\\pi/3$)\n"
        f"Floquet Replica Order: N = {N}  |  $A_0={A_0},\\ \\omega={omega},\\ t={t},\\ \\sigma={pol:+d}$\n"
        f"Chern Numbers: $C_{{val}}={c_lower_str},\\ C_{{cond}}={c_upper_str}$",
        fontsize=11
    )
    plt.xlabel(r"$k_y$", fontsize=12)
    plt.ylabel(r"Quasienergy $\varepsilon$", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='best', framealpha=0.9)
    plt.tight_layout()

    cut_img_name = f"floquet_2D_cut_N={N}_A0={A_0}_w={omega}_pol={pol}_C_upper={c_upper_str}.png"
    cut_img_path = os.path.join(output_folder, cut_img_name)
    plt.savefig(cut_img_path, dpi=300)
    plt.close()
    print(f"    Saved 2D cut image: {cut_img_path}")


def _draw_winding_and_gaps_panels(
    x,
    gap_0,
    gap_plus,
    gap_minus,
    W_0,
    W_half,
    xlabel,
    title,
    save_plot,
    output_filename,
):
    """Shared two-panel figure: direct gaps (top) and winding numbers (bottom)."""
    w0_arr = np.array([np.nan if v is None else float(v) for v in W_0])
    wh_arr = np.array([np.nan if v is None else float(v) for v in W_half])

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 8.5), sharex=True,
        gridspec_kw={'height_ratios': [1.1, 1.0]}
    )

    ax1.plot(x, gap_0, color='navy', linestyle='-', linewidth=1.6, label=r'Central Gap $\Delta_0$ ($\varepsilon \approx 0$)')
    ax1.plot(x, gap_plus, color='crimson', linestyle='--', linewidth=1.5, label=r'Upper Gap $\Delta_{+}$ ($\varepsilon \approx +\hbar\Omega/2$)')
    ax1.plot(x, gap_minus, color='forestgreen', linestyle=':', linewidth=1.3, alpha=0.8, label=r'Lower Gap $\Delta_{-}$ ($\varepsilon \approx -\hbar\Omega/2$)')
    ax1.axhline(MIN_RESOLVABLE_GAP, color='gray', linestyle=':', label='Threshold')
    ax1.set_ylabel(r"Direct Bandgap $\Delta$", fontsize=12)
    ax1.set_title(title, fontsize=13)
    ax1.grid(True, linestyle=':', alpha=0.55)
    ax1.legend(loc='upper right', framealpha=0.9)

    ax2.step(x, w0_arr, where='mid', color='navy', linewidth=1.8, label=r'$W(\varepsilon = 0)$')
    ax2.step(x, wh_arr, where='mid', color='crimson', linewidth=1.8, label=r'$W(\varepsilon = \hbar\Omega/2)$')
    ax2.set_xlabel(xlabel, fontsize=12)
    ax2.set_ylabel(r"Winding Number $W$", fontsize=12)
    ax2.grid(True, linestyle=':', alpha=0.55)
    ax2.legend(loc='best', framealpha=0.9)

    plt.tight_layout()
    if save_plot:
        plt.savefig(output_filename, dpi=300)
        print(f"[\u2713] Saved adaptive sweep figure to: {output_filename}")
    plt.show()


def plot_winding_and_gaps_sweep(
    omega_min,
    omega_max,
    num_points,
    pol=POLARIZATION,
    A_0=AMPLITUDE,
    t=HOPPING,
    max_order=1,
    N_k=70,
    save_plot=True,
    output_filename="floquet_adaptive_sweep.png",
    hamiltonian_builder=build_floquet_hamiltonian,
):
    """
    Executes an adaptive-M frequency sweep and plots direct gaps and winding numbers.
    """
    omega_array = np.linspace(omega_min, omega_max, num_points)
    points = []

    print("=" * 95)
    print(f" ADAPTIVE SWEEP: omega in [{omega_min:.3f}, {omega_max:.3f}] ({num_points} pts)")
    print(f" Parameters: A_0={A_0:.3f}, t={t:.3f}, pol={pol:+d}, max_order={max_order}")
    print("=" * 95)
    print(f"{'Idx':>3} | {'omega':>7} | {'M':>2} | {'Gap(0)':>10} | {'W(0)':>7} | {'Gap(w/2)':>10} | {'W(w/2)':>7}")
    print("-" * 95)

    for idx, w in enumerate(omega_array):
        pt = compute_winding_and_gaps_at_drive(
            omega=w, A_0=A_0, t=t, pol=pol, a=LATTICE_CONSTANT,
            max_order=max_order, N_k=N_k, hamiltonian_builder=hamiltonian_builder,
        )
        points.append(pt)
        s_w0 = f"{pt['W_0']:+d}" if pt['W_0'] is not None else "Closed"
        s_wh = f"{pt['W_half']:+d}" if pt['W_half'] is not None else "Closed"
        if (idx + 1) % 5 == 0 or idx == 0 or idx == num_points - 1:
            print(
                f"{idx+1:3d} | {w:7.4f} | {pt['M']:2d} | {pt['gap_0']:10.2e} | "
                f"{s_w0:>7} | {pt['gap_plus']:10.2e} | {s_wh:>7}"
            )

    title = (
        f"Adaptive Floquet Topological Transitions vs $\\omega$\n"
        f"($M(\\omega) = \\lceil 6t/\\omega \\rceil,\\ A_0 = {A_0},\\ t = {t},\\ \\sigma = {pol:+d}$)"
    )
    _draw_winding_and_gaps_panels(
        x=omega_array,
        gap_0=[p["gap_0"] for p in points],
        gap_plus=[p["gap_plus"] for p in points],
        gap_minus=[p["gap_minus"] for p in points],
        W_0=[p["W_0"] for p in points],
        W_half=[p["W_half"] for p in points],
        xlabel=r"Driving Frequency $\omega$",
        title=title,
        save_plot=save_plot,
        output_filename=output_filename,
    )


def plot_winding_and_gaps_vs_amplitude(
    scan_results,
    t=HOPPING,
    pol=POLARIZATION,
    save_plot=True,
    output_filename="results/winding_gaps_vs_amplitude.png",
):
    """
    Two-panel figure vs dimensionless intensity z = e A_0 a / hbar
    (Perez-Piskunow et al. Fig. 4 uses this z-axis; here omega is held fixed).
    """
    z = np.asarray(scan_results["z"])
    omega = scan_results["omega"]
    omega_val = float(np.asarray(omega).ravel()[0])
    title = (
        f"Gaps and winding vs drive intensity $z=e A_0 a/\\hbar$\n"
        f"($\\omega={omega_val:g},\\ t={t},\\ \\sigma={pol:+d}$; "
        r"$J_0$ first zero $z\simeq 2.40$)"
    )
    _draw_winding_and_gaps_panels(
        x=z,
        gap_0=scan_results["gap_0"],
        gap_plus=scan_results["gap_plus"],
        gap_minus=scan_results["gap_minus"],
        W_0=scan_results["W_0"],
        W_half=scan_results["W_half"],
        xlabel=r"Drive intensity $z = e A_0 a / \hbar$",
        title=title,
        save_plot=save_plot,
        output_filename=output_filename,
    )


def plot_gap_and_chern_scan(scan_results, pol=POLARIZATION, save_plot=False, output_filename="floquet_gap_chern_scan.png"):
    """
    Plots direct gaps alongside valence-band Chern number from scan_results.
    """
    omega_array = np.asarray(scan_results['omega'])
    chern_arr = np.array([np.nan if c is None else float(c) for c in scan_results['chern']])
    gap_below_arr = np.array(scan_results['gap_below'])
    gap_central_arr = np.array(scan_results['gap_central'])
    gap_above_arr = np.array(scan_results['gap_above'])
    is_undefined = np.isnan(chern_arr)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={'height_ratios': [1.2, 1.0]})

    ax1.plot(omega_array, gap_central_arr, 'k.-', markersize=4, alpha=0.85, label=r'Central Gap $\Delta_0$ ($\varepsilon \approx 0$)')
    ax1.plot(omega_array, gap_below_arr, 'b.-', markersize=4, alpha=0.65, label=r'Gap Below $\Delta_{-}$ ($\varepsilon \approx -\omega/2$)')
    ax1.plot(omega_array, gap_above_arr, 'r--', markersize=3, alpha=0.55, label=r'Gap Above $\Delta_{+}$ ($\varepsilon \approx +\omega/2$)')
    ax1.axhline(MIN_RESOLVABLE_GAP, color='gray', linestyle=':', label=f'Min Resolvable Gap ({MIN_RESOLVABLE_GAP:.1e})')

    ax1.set_ylabel(r'Direct Gap $\Delta$', fontsize=12)
    ax1.set_title(fr'Floquet Band Gaps and Chern Invariant $\sigma={pol:+d}$ (Valence Band) $C(\omega)$', fontsize=12)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper right', framealpha=0.9)

    ax2.plot(omega_array, chern_arr, 'o-', color='navy', markersize=5, linewidth=1.4, label=r'Computed $C_{\text{val}}$')
    nan_omegas = omega_array[is_undefined]
    if len(nan_omegas) > 0:
        ax2.scatter(nan_omegas, np.zeros_like(nan_omegas), color='crimson', marker='x', s=50, zorder=5, label='Undefined / Unresolved')

    ax2.set_xlabel(r'Driving Frequency $\omega$', fontsize=12)
    ax2.set_ylabel(r'Chern Number $C$', fontsize=12)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='lower right', framealpha=0.9)

    plt.tight_layout()
    if save_plot:
        plt.savefig(output_filename, dpi=300)
        print(f"[\u2713] Saved gap/Chern scan figure to: {output_filename}")
    plt.show()


def plot_floquet_spectrum_with_invariants(
    omega,
    pol=POLARIZATION,
    A_0=AMPLITUDE,
    t=HOPPING,
    max_order=1,
    num_k_pts=500,
    save_plot=True,
    output_filename=None
):
    """
    Plots the full 2D band spectrum along the K - K' Dirac cut for a given omega.
    Cutoff M is automatically computed adaptively: M = ceil(6*t / omega).
    Displays Chern numbers for each subband and winding numbers for each gap.
    """
    a = LATTICE_CONSTANT
    M = max(2, int(math.ceil(6.0 * t / omega)))
    total_bands = 2 * (2 * M + 1)

    if output_filename is None:
        output_filename = f"floquet_bands_annotated_w={omega:.3f}_M={M}.png"

    print("=" * 80)
    print(f" COMPUTING ANNOTATED 2D SPECTRUM: omega = {omega:.3f} | Adaptive M = {M} ({total_bands} bands)")
    print("=" * 80)

    KX, KY, ky_min, ky_max = dirac_cut_grid(a=a, num_pts=num_k_pts)
    ky_vals = KY[:, 0]

    H_F = build_floquet_hamiltonian(
        KX, KY, N=M, omega=omega, A_0=A_0, t=t, pol=pol, a=a, max_order=max_order
    )
    evals = np.linalg.eigvalsh(H_F)[:, 0, :]

    chern_list = []
    w_running = 0
    winding_list = []

    for beta in range(total_bands):
        c_val, _, _, _, _ = compute_floquet_chern_adaptive(
            N=M,
            band_idx=beta, omega=omega, 
            A_0=A_0, 
            t=t, 
            pol=pol, 
            a=a, 
            max_grid=300, 
            max_order=max_order, 
            hamiltonian_builder = build_floquet_hamiltonian
        )
        c_num = c_val if c_val is not None else 0
        chern_list.append(c_num)
        w_running += c_num
        winding_list.append(w_running)
        print(f"Band {beta:2d}: Chern C = {c_num:+2d} | Gap above: W = {w_running:+2d}")

    plt.figure(figsize=(10.5, 7.5))

    a1, a2, _, _ = get_lattice_vectors(a=a)
    k_dot_a1 = KX * a1[0] + KY * a1[1]
    k_dot_a2 = KX * a2[0] + KY * a2[1]
    gamma_0 = -t * (1.0 + np.exp(1j * k_dot_a1) + np.exp(1j * k_dot_a2))[:, 0]
    e_stat = np.abs(gamma_0)
    plt.plot(ky_vals, e_stat, 'k--', alpha=0.35, label="Static Graphene ($A_0=0$)")
    plt.plot(ky_vals, -e_stat, 'k--', alpha=0.35)

    colors = plt.cm.plasma(np.linspace(0.1, 0.9, total_bands))
    for b in range(total_bands):
        lbl = f"Band {b} (C={chern_list[b]:+d})" if (b == 2*M or b == 2*M+1) else None
        plt.plot(ky_vals, evals[:, b], color=colors[b], linewidth=1.8, label=lbl)

        e_end = evals[-1, b]
        plt.text(ky_max * 1.02, e_end, f"C={chern_list[b]:+d}", verticalalignment='center', fontsize=9, color=colors[b], fontweight='bold')

        if b < total_bands - 1:
            e_gap = 0.5 * (evals[-1, b] + evals[-1, b + 1])
            is_central = (b == 2 * M)
            tag = f" W={winding_list[b]:+d}" + (" (eps=0)" if is_central else "")
            plt.text(ky_max * 1.15, e_gap, tag, verticalalignment='center', fontsize=9, color='black')

    ky_K_prime = -2.0 * np.pi / (3.0 * np.sqrt(3.0) * a)
    ky_K = +2.0 * np.pi / (3.0 * np.sqrt(3.0) * a)
    plt.axvline(ky_K_prime, color='green', linestyle=':', label=r"Dirac $K'$")
    plt.axvline(ky_K, color='purple', linestyle=':', label=r"Dirac $K$")
    plt.axhline(0, color='gray', linestyle='-', linewidth=0.6, alpha=0.7)

    plt.xlabel(r"Momentum $k_y$", fontsize=12)
    plt.ylabel(r"Quasienergy $\varepsilon$", fontsize=12)
    plt.title(f"Floquet Spectrum & Topological Invariants ($K-K'$ Cut)\n($\\omega={omega},\\ M={M},\\ A_0={A_0},\\ t={t},\\ \\sigma={pol:+d}$)", fontsize=12)
    plt.xlim(ky_min, ky_max * 1.35)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper left', framealpha=0.9)
    plt.tight_layout()

    if save_plot:
        plt.savefig(output_filename, dpi=300)
        print(f"[\u2713] Saved annotated spectrum to: {output_filename}")
    plt.show()


def plot_winding_number_heatmap(
    z_min=0.1,
    z_max=2.5,
    omega_over_t_min=0.6,
    omega_over_t_max=6.0,
    num_z=5,
    num_frequency=5,
    M=5,
    t=HOPPING,
    pol=POLARIZATION,
    a=LATTICE_CONSTANT,
    max_order=None,
    max_grid=180,
    save_plot=True,
    output_filename="results/winding_number_heatmap.png",
    save_data=True,
    show_plot=True,
    hamiltonian_builder=build_floquet_hamiltonian,
):
    """
    Plot the Floquet winding-number maps W(0) and W(hbar*omega/2).

    The axes and intensity range follow Fig. 4 of
    Perez-Piskunow et al., Phys. Rev. A 91, 043625 (2015).

    Parameters
    ----------
    z_min, z_max : float
        Range of dimensionless drive intensity z = e*A_0*a/hbar.
    omega_over_t_min, omega_over_t_max : float
        Range of hbar*omega/t on the vertical axis.
    num_z, num_frequency : int
        Number of amplitude and frequency samples.
        Keep these small for an initial test.
    M : int
        Floquet truncation: replicas run from -M to +M.
        Fig. 4 uses M = 5.
    t, pol, a : float
        Model parameters.
    max_order : int or None
        Maximum Floquet photon-coupling order.
        If None, use 2*M, including all replica separations
        available within the truncated Floquet matrix.
    max_grid : int
        Maximum momentum-grid size passed to the existing
        adaptive Chern solver through the winding-number function.
    save_plot : bool
        Save the generated figure.
    output_filename : str
        Path of the output figure.
    save_data : bool
        Save the computed numerical maps in a compressed NPZ file.
    show_plot : bool
        Display the figure after computation.
    hamiltonian_builder : callable
        Hamiltonian constructor passed to the existing solver.

    Returns
    -------
    dict
        The sampled z and frequency axes, both winding-number maps,
        and the physical parameters used.
        Undefined results are represented by NaN.
    """
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from .constants import H_BAR, ELECTRON_CHARGE
    from .topology import compute_windings_fast

    # ------------------------------------------------------------
    # 1. Validate inputs
    # ------------------------------------------------------------
    if M < 1:
        raise ValueError("M must be >= 1.")

    if num_z < 2 or num_frequency < 2:
        raise ValueError("Use at least 2 samples along each axis.")

    if t <= 0 or a <= 0:
        raise ValueError("t and a must be positive.")

    if z_min < 0 or z_max <= z_min:
        raise ValueError("Require 0 <= z_min < z_max.")

    if omega_over_t_min <= 0 or omega_over_t_max <= omega_over_t_min:
        raise ValueError("Invalid frequency-ratio range.")

    if max_order is None:
        max_order = 2 * M

    if not isinstance(max_order, (int, np.integer)):
        raise TypeError("max_order must be an integer or None.")

    if not 0 <= max_order <= 2 * M:
        raise ValueError("Require 0 <= max_order <= 2*M.")

    # ------------------------------------------------------------
    # 2. Build the parameter grid
    # ------------------------------------------------------------
    z_values = np.linspace(z_min, z_max, num_z)

    # Vertical axis: hbar*omega/t, equivalent to hbar*Omega/gamma
    # when t = gamma, as in the paper.
    omega_over_t_values = np.linspace(
        omega_over_t_min, omega_over_t_max, num_frequency
    )

    # Convert the dimensionless plotting coordinates to the
    # parameters expected by the existing physics functions.
    A_values = z_values * H_BAR / (ELECTRON_CHARGE * a)
    omega_values = omega_over_t_values * t / H_BAR

    # Rows correspond to frequency; columns correspond to z.
    W_0 = np.full((num_frequency, num_z), np.nan)
    W_half = np.full((num_frequency, num_z), np.nan)

    total_points = num_frequency * num_z
    point_count = 0

    # These are the band indices already used by the project:
    # the central gap and the gap at hbar*omega/2.
    band_0 = 2 * M
    band_half = 2 * M + 1

    print("=" * 72)
    print("FLOQUET WINDING-NUMBER HEATMAP")
    print(f"M = {M}, max_order = {max_order}")
    print(f"z range: {z_min} to {z_max} ({num_z} points)")
    print(
        f"hbar*omega/t range: {omega_over_t_min} to "
        f"{omega_over_t_max} ({num_frequency} points)"
    )
    print(f"Internal maximum momentum grid: {max_grid}")
    print("=" * 72)

    # ------------------------------------------------------------
    # 3. Calculate the two winding numbers at every parameter point
    # ------------------------------------------------------------
    # One call per (z, omega) point: H_F is built and diagonalised once per
    # k-grid and BOTH gaps (eps = 0 and eps = hbar*omega/2) are read from the
    # same eigenvectors (topology.compute_windings_fast).
    status_0 = np.full((num_frequency, num_z), "", dtype=object)
    status_half = np.full((num_frequency, num_z), "", dtype=object)

    def _format_w(result):
        if result.value is not None:
            return f"{result.value:+d}"
        return "gap closed" if result.status == "gap_closed" else "not converged"

    for i_omega, omega in enumerate(omega_values):
        for i_z, (z, A_0) in enumerate(zip(z_values, A_values)):
            point_count += 1

            results = compute_windings_fast(
                omega=omega,
                target_bands=(band_0, band_half),
                M=M,
                A_0=A_0,
                t=t,
                pol=pol,
                a=a,
                max_order=max_order,
                max_grid=max_grid,
                hamiltonian_builder=hamiltonian_builder,
            )
            res_0, res_half = results[band_0], results[band_half]

            # Undefined results stay NaN so they show up as blank cells.
            W_0[i_omega, i_z] = np.nan if res_0.value is None else res_0.value
            W_half[i_omega, i_z] = np.nan if res_half.value is None else res_half.value
            status_0[i_omega, i_z] = res_0.status
            status_half[i_omega, i_z] = res_half.status

            print(
                f"[{point_count:3d}/{total_points}] "
                f"z={z:.3f}, hbar*omega/t={omega_over_t_values[i_omega]:.3f} | "
                f"W(0)={_format_w(res_0)}, "
                f"W(omega/2)={_format_w(res_half)}"
            )


    # ------------------------------------------------------------
    # 4. Set up discrete winding-number colors
    # ------------------------------------------------------------
    # Approximate the discrete color scale in Fig. 4:
    # negative values are blue/green, zero is yellow, and
    # positive values progress through orange to red.
    winding_values = np.arange(-9, 5)
    boundaries = np.arange(-9.5, 5.5, 1.0)

    colors = plt.get_cmap("jet")(
        np.linspace(0.0, 1.0, len(winding_values))
    )
    cmap = ListedColormap(colors)
    cmap.set_bad("white")

    norm = BoundaryNorm(
        boundaries,
        ncolors=cmap.N,
        clip=True,
    )

    z_mesh, omega_mesh = np.meshgrid(z_values, omega_over_t_values)

    # ------------------------------------------------------------
    # 5. Draw the two-panel heatmap
    # ------------------------------------------------------------
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5.2),
        sharey=True,
        constrained_layout=True,
    )

    panels = [
        (axes[0], W_0, "(a)", r"$W(\varepsilon_0)$"),
        (axes[1], W_half, "(b)", r"$W(\varepsilon_{1/2})$"),
    ]

    for ax, winding_map, panel_label, colorbar_label in panels:
        data = np.ma.masked_invalid(winding_map)

        image = ax.pcolormesh(
            z_mesh,
            omega_mesh,
            data,
            cmap=cmap,
            norm=norm,
            shading="nearest",
        )

        ax.set_title(panel_label, loc="left", fontsize=13)
        ax.set_xlabel(r"$z$", fontsize=12)
        ax.set_xlim(z_min, z_max)
        ax.set_ylim(omega_over_t_min, omega_over_t_max)

        ax.set_xticks([0.1, 0.5, 1.0, 1.5, 2.0, 2.5])
        ax.set_yticks([0.6, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])

        colorbar = fig.colorbar(
            image,
            ax=ax,
            ticks=winding_values,
            boundaries=boundaries,
            pad=0.02,
        )
        colorbar.set_label(colorbar_label, fontsize=11)
        colorbar.ax.tick_params(labelsize=8)

    axes[0].set_ylabel(r"$\hbar\Omega/\gamma\;(=\hbar\omega/t)$", fontsize=12)
    axes[1].set_ylabel(r"$\hbar\Omega/\gamma$", fontsize=12)

    fig.suptitle(
        f"Floquet winding numbers (M={M}, max_order={max_order})",
        fontsize=13,
    )

    # ------------------------------------------------------------
    # 6. Save the figure and numerical data
    # ------------------------------------------------------------
    output_dir = os.path.dirname(os.path.abspath(output_filename))
    os.makedirs(output_dir, exist_ok=True)

    if save_plot:
        fig.savefig(output_filename, dpi=300, bbox_inches="tight")
        print(f"\nSaved heatmap to: {output_filename}")

    if save_data:
        data_filename = os.path.splitext(output_filename)[0] + "_data.npz"

        np.savez_compressed(
            data_filename,
            z=z_values,
            omega_over_t=omega_over_t_values,
            omega=omega_values,
            A_0=A_values,
            W_0=W_0,
            W_half=W_half,
            status_0=status_0.astype(str),
            status_half=status_half.astype(str),
            M=M,
            max_order=max_order,
            t=t,
            pol=pol,
            a=a,
        )

        print(f"Saved numerical data to: {data_filename}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return {
        "z": z_values,
        "omega_over_t": omega_over_t_values,
        "omega": omega_values,
        "A_0": A_values,
        "W_0": W_0,
        "W_half": W_half,
        "status_0": status_0,
        "status_half": status_half,
        "M": M,
        "max_order": max_order,
    }


#=======================================
#               DISSIPATION
#=======================================

def plot_bz_occupation_and_coherence(
    omega,
    beta=10.0,
    tau=5.0,
    A_0=AMPLITUDE,
    t=HOPPING,
    pol=POLARIZATION,
    a=LATTICE_CONSTANT,
    N=None,
    max_order=None,
    n_grid=60,
    n_t=65,
    save_plot=True,
    output_filename=None,
    show_plot=True,
):
    """
    Computes and plots 2D Brillouin-zone heatmaps of the time-averaged
    steady-state Floquet band occupation f_0(k) = Re[rho_{00}^(0)(k)] and
    interband coherence |rho_{01}^(0)(k)| under the RTA master equation.
    """
    from .hamiltonians import time_dependent_hamiltonian
    from .floquet_space import (
        get_first_zone_floquet_states,
        reconstruct_floquet_states_in_time,
    )
    from .relaxation import compute_steady_state_density_matrix

    # Adaptive Floquet cutoff if not specified
    if N is None:
        N = max(4, int(math.ceil(6.0 * t / omega)) + 2)
    if max_order is None:
        max_order = N

    KX, KY = build_bz_grid(n_grid=n_grid, a=a)
    T = 2.0 * np.pi / omega
    t_grid = np.linspace(0.0, T, n_t, endpoint=False)

    f_lower = np.empty((n_grid, n_grid), dtype=float)
    coherence_dc = np.empty((n_grid, n_grid), dtype=float)

    # Row-by-row evaluation keeps RAM usage minimal even for dense BZ grids
    for i in range(n_grid):
        kx_row = KX[i]
        ky_row = KY[i]

        H_F = build_floquet_hamiltonian(
            kx_row, ky_row, N=N, omega=omega, A_0=A_0, t=t, pol=pol, a=a, max_order=max_order
        )
        quasienergies, floquet_modes = get_first_zone_floquet_states(H_F, N=N)
        phi_t = reconstruct_floquet_states_in_time(floquet_modes, t_grid, omega=omega)
        H_t = time_dependent_hamiltonian(
            kx_row, ky_row, t_grid, omega=omega, A_0=A_0, t=t, pol=pol, a=a
        )

        res = compute_steady_state_density_matrix(
            H_t=H_t,
            phi_t=phi_t,
            quasienergies=quasienergies,
            omega=omega,
            beta=beta,
            tau=tau,
        )

        rho_n0 = res["rho_floquet_fourier"][..., 0, :, :]
        f_lower[i] = np.real(rho_n0[:, 0, 0])
        coherence_dc[i] = np.abs(rho_n0[:, 0, 1])

    # Build two-panel BZ heatmap
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)

    # Panel 1: Lower Floquet band occupation f_0(k) in [0, 1]
    im0 = axes[0].pcolormesh(
        KX, KY, f_lower, cmap="RdBu_r", vmin=0.0, vmax=1.0, shading="auto"
    )
    axes[0].set_title(r"Lower Band Occupation $f_0(\mathbf{k}) = \mathrm{Re}[\rho_{00}^{(0)}]$", fontsize=11)
    axes[0].set_xlabel(r"$k_x$", fontsize=11)
    axes[0].set_ylabel(r"$k_y$", fontsize=11)
    axes[0].set_aspect("equal")
    cb0 = fig.colorbar(im0, ax=axes[0], pad=0.02)
    cb0.set_label(r"$f_0(\mathbf{k})$", fontsize=11)

    # Panel 2: Time-averaged interband coherence |rho_{01}^(0)(k)|
    im1 = axes[1].pcolormesh(
        KX, KY, coherence_dc, cmap="inferno", vmin=0.0, shading="auto"
    )
    axes[1].set_title(r"DC Interband Coherence $|\rho_{01}^{(0)}(\mathbf{k})|$", fontsize=11)
    axes[1].set_xlabel(r"$k_x$", fontsize=11)
    axes[1].set_ylabel(r"$k_y$", fontsize=11)
    axes[1].set_aspect("equal")
    cb1 = fig.colorbar(im1, ax=axes[1], pad=0.02)
    cb1.set_label(r"$|\rho_{01}^{(0)}(\mathbf{k})|$", fontsize=11)

    fig.suptitle(
        f"RTA Steady-State Density Matrix over BZ "
        f"($\\omega={omega},\\ A_0={A_0},\\ \\beta={beta},\\ \\tau={tau},\\ N={N}$)",
        fontsize=12,
    )

    if save_plot:
        if output_filename is None:
            output_filename = (
                f"results/bz_occupation_w={omega}_A0={A_0}_beta={beta}_tau={tau}.png"
            )
        output_dir = os.path.dirname(os.path.abspath(output_filename))
        os.makedirs(output_dir, exist_ok=True)
        fig.savefig(output_filename, dpi=300, bbox_inches="tight")
        print(f"Saved BZ occupation heatmap to: {output_filename}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return {
        "KX": KX,
        "KY": KY,
        "f_lower": f_lower,
        "f_upper": 1.0 - f_lower,
        "coherence_dc": coherence_dc,
    }