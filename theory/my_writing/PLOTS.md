# Plot catalog

Fill one **Wanted** row (or reply in chat with the same fields) before we
add a plotting function. Point at a paper figure when you can:
`@theory/papers/...pdf` + “like Fig. 2a”.

## Already in the code

| Function (`plotting.py`) | What you see | Typical script |
|--------------------------|--------------|----------------|
| `compute_and_save_interactive_plotly` | 3D Floquet bands over the BZ | `make_figures.py` |
| `compute_and_save_2d_dirac_cut` | 2D cut through the Dirac point | `make_figures.py` |
| `plot_winding_and_gaps_sweep` | Winding + gaps vs a sweep parameter | `omega_sweep.py` |
| `plot_gap_and_chern_scan` | Gap and Chern vs scan | `gap_and_chern_scan.py` |
| `plot_floquet_spectrum_with_invariants` | Spectrum annotated with invariants | `annotated_spectrum.py` |
| `plot_winding_and_gaps_vs_amplitude` | Gaps + \(W(0),W(\hbar\omega/2)\) vs \(z\) at fixed \(\omega\) | `amplitude_sweep.py` |

## Wanted (add rows here)

### Plot: winding map vs \((\omega, z)\) — later

- **Physics question:** full topological phase diagram of \(W(0)\) and \(W(\hbar\Omega/2)\).
- **Paper to match:** `theory/papers/Hierarchy_winding_gaps.pdf` Fig. 4 (two panels).
- **Axes:** \(x=z\), \(y=\hbar\Omega/\gamma\), color \(=W\).
- **Quantity computed:** winding in the two principal gaps.
- **Parameters held fixed / swept:** \(t\), polarization fixed; \(\omega\) and \(A_0\) both swept.
- **Priority:** later (2D grid of winding numbers is heavy).
- **Notes:** `amplitude_sweep.py` is a 1D slice of this figure.

## Wanted (more)

Copy the block below for each new graph.

### Plot: (short name)

- **Physics question:** what should this figure make obvious?
- **Paper to match:** file + figure number (or “original, not in a paper”)
- **Axes:** x, y, (z / color)
- **Quantity computed:** gap, Chern, winding, occupation, … (name from `MODEL.md`)
- **Parameters held fixed / swept:**
- **Priority:** now / later
- **Notes:**

### Plot:

- **Physics question:**
- **Paper to match:**
- **Axes:**
- **Quantity computed:**
- **Parameters held fixed / swept:**
- **Priority:**
- **Notes:**
---
