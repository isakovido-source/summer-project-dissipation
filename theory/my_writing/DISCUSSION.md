# How we go deep (three planes)

Work **one plane per stretch of chat**. Start the message with the tag
and `@` the files that matter. Do not mix “new physics”, “new figure”,
and “make it faster” in the same request unless you say that is the goal.

| Tag | Plane | Goal of that discussion |
|-----|--------|-------------------------|
| `[PHYSICS]` | Model | Hamiltonian, grids, dissipation, master equation, approaches |
| `[PLOTS]` | Figures | New graphs, what they show, which paper figure they match |
| `[EFFICIENCY]` | Numerics cost | Speed/memory — **only when you explicitly open this plane** |

Cursor **Plan mode** is for choosing an approach (no code yet).
**Agent mode** is for implementing after we agree.

## Depth recipe (use this every time)

1. **Question** — one sentence: what should we understand or produce?
2. **Sources** — `@` your note and/or a paper PDF (name the figure/equation).
3. **Options** — I list 2–3 approaches with trade-offs (physics or plot design).
4. **Decision** — you pick. We write it into `MODEL.md` or `PLOTS.md`.
5. **Build** — only then: function in `floquet_graphene/`, thin `scripts/` file,
   and a check if there is a known limit.

Efficiency stays off until you write `[EFFICIENCY]` or “now we optimize”.

## First task (in progress)

1. Treat \(A_0\) as a **run-time variable**. `constants.AMPLITUDE` stays only as the
   default when a caller omits `A_0`. Sweep from `scripts/amplitude_sweep.py`.
2. Graph: gaps + winding vs dimensionless intensity \(z=e A_0 a/\hbar\), matching
   the **intensity axis** of Perez-Piskunow et al. Fig. 4
   (`theory/papers/Hierarchy_winding_gaps.pdf`). Full 2D \((\omega,z)\) map later.
---


# Adding new functions to the code

Here I want to say what I want to calculate. In the papre @thery/papers/hiercy_winding_gaps we see in later sections a 2D heat map of the winding number of the 2 central Floquet band of the model in relation to the drive amplitude (with z as they defined it) and the differnt drive frequencies. I want to preduce a siimilar graphs to see if my model says the same thing. this will be mostly in the 'floquet_graphene/plotting' section but maybe it will have to include changes to all the code becuas A the amplitued and by that z will be a changing parameter and not a constant anymore. 

I want to start with that goal


