# Working theoretical model

Ido: fill this in and keep it updated. The agent should treat this file as
the source of truth for symbols and what to compute.

## Physical system

- Lattice / material:
- Drive (Floquet): frequency \(\omega\), amplitude, polarization:
- Dissipation: jump operators / bath / Lindblad form (or other):

## Symbols (code name → meaning → units or dimensionless)

| Symbol | Meaning | Code name | Notes |
|--------|---------|-----------|-------|
| \(\omega\) | drive frequency | `omega` | default in scripts often `1.8 * t` |
| \(A_0\) | drive vector-potential amplitude | `A_0` (default `AMPLITUDE`) | **sweep variable**; override in the script |
| \(z\) | dimensionless intensity \(e A_0 a/\hbar\) | `z_from_amplitude(A_0)` | paper Fig. 4 axis; \(J_0(z)=0\) at \(z\simeq 2.40\) |
| \(t\) | nearest-neighbor hopping | `HOPPING` | paper's \(\gamma\) |

## What we compute

List each numerical target in plain language, then the formula.

1. **Name:**
   - Formula:
   - Inputs:
   - Expected checks (limits, symmetries):

## Dissipation and topology (this project's focus)

- How dissipation enters the equations:
- Which topological quantities we still compute, and how they change:
- Open questions / approximations:

## Mapping onto this repo

- Hamiltonian builders: `floquet_graphene/hamiltonians.py`
- Gaps: `floquet_graphene/gaps.py`
- Topology: `floquet_graphene/topology.py`
- Dissipation (when added): `floquet_graphene/dissipation.py` (planned)

## Change log

- 2026-10-22: moved this file from `theory/MODEL.md` to `theory/my_writing/`.
---
