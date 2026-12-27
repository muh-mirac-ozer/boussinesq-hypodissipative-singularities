# boussinesq-hypodissipative-singularities

Unregularized polar spectral continuation, row-scaled Balakrishnan fractional operators, singular-weighted resolvent bounds, bistable separatrix dynamics, and finite-curvature 3D axisymmetric comparisons for unforced ($\mathbf{f} \equiv 0$) hypodissipative self-similar fluid singularities.

Companion repository to the manuscript:

> Muhammed Miraç Özer, *Unregularized Polar Spectral Continuation, Weighted Resolvent Bounds, and Boundary-Driven Bifurcations in 2D/3D Hypodissipative Fluid Singularities*, submitted to *Physica D: Nonlinear Phenomena* (2026).

A separate companion study addressing the unbounded 1D viscous generalized Constantin–Lax–Majda (gCLM) equation is hosted at [`muh-mirac-ozer/viscous-gclm-banach-cap`](https://github.com/muh-mirac-ozer/viscous-gclm-banach-cap).

## Repository Structure

```text
boussinesq-hypodissipative-singularities/
├── src/
│   ├── spectral_maps.py              # Boyd rational, p=6 radial, KTE+sinh, beta-graded angular maps
│   ├── fractional_operators.py       # 5D Hankel-Fourier and 2D row-scaled Balakrishnan (-Delta)^alpha
│   ├── boussinesq_2d_polar.py        # 2D Boussinesq half-plane gradient system, Schur Poisson
│   ├── boussinesq_2d_graded.py       # Regime II-A beta-graded map and L2(d phi) Galerkin projection
│   ├── continuation_fgmres.py        # Complex-step JFNK, 2x-MGS block-LU FGMRES, Keller continuation
│   ├── weighted_cap_2d.py            # Singular Chen-Hou L2_w resolvent and direct Y0/Z2 bounds
│   ├── axisym_3d_freespace.py        # 3D axisymmetric free-space 5D Poisson, IMEX ARS(2,2,2), deflation
│   ├── axisym_3d_cylinder.py         # 3D cylindrical-wall curvature homotopy and solid-cylinder IMEX
│   └── io_provenance.py              # Deterministic JSON/NPZ output helpers
├── benchmarks/                       # Independent operator, adjoint, MMS, and IMEX tests (pytest)
├── experiments/                      # Reproducible continuation, IMEX, CAP, and figure drivers
├── lean_proofs/                      # Standalone Mathlib-free Lean 4 (v4.14.0) algebraic checks
├── data/                             # Machine-readable JSON/NPZ archives and summary_metrics.csv
├── figures/                          # Vector PDF and 300-DPI PNG figures + graphical abstract
├── manuscript/                       # LaTeX sources, bibliography, supplementary, highlights, DOCX/PDF
├── pyproject.toml
├── CITATION.cff
└── LICENSE                           # MIT
```

## Numerical Standards

- All classical PDE, continuation, adjoint, and IMEX solves run in IEEE-754 `float64`/`complex128` arithmetic.
- Interval enclosures and bistable-window separations use 50-digit `python-flint` Arb ball arithmetic.
- Locked equilibria satisfy $\|F\|_\infty < 10^{-12}$ with zero artificial viscosity, zero spectral filtering, and zero amplitude clipping.
- Results are cross-checked across multiple grid resolutions, radial domain scales $L_r$, angular clustering parameters, and time-step refinements.

## Installation and Verification

Requires Python 3.11+ (`numpy`, `scipy`, `mpmath`, `python-flint`, `matplotlib`, and `pytest`).

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest benchmarks/ -v
```

### Regenerating Figures

All manuscript figures and the graphical abstract can be regenerated deterministically from the archived JSON/NPZ outputs in `data/`:

```bash
python3 experiments/generate_paper_figures.py
python3 experiments/generate_graphical_abstract.py
```

### Auxiliary Lean 4 Verification

The standalone, Mathlib-free Lean `v4.14.0` package verifies exact rational scaling exclusions, corridor bounds, and quadratic Radii-Polynomial discriminant algebra:

```bash
cd lean_proofs && lake build
```

## Key Verified Results

- **2D Euler base (`80x56`, `L_r=20`):** $c_l^{\mathrm{Euler}} = 2.9205613 \pm 7.8\times 10^{-7}$, $\alpha_{\mathrm{inv}} = 0.1712000 \pm 4.5\times 10^{-8}$.
- **2D Regime I (`kappa=0`):** Interior fold ceiling at $\alpha_{\max} = 0.17214458$ ($\tau_* = 0.966022$, $1.1988\%$ of $(\alpha_{\mathrm{inv}}, 0.25]$), terminating at a stable $\tau=1$ fractional Stokes–Boussinesq limit $\alpha_{\mathrm{SB}} = 0.1721390 \pm 1.31\times 10^{-6}$; 50-digit Arb bistable gap $\Delta\alpha = (5.622 \pm 0.891)\times 10^{-6} > 0$.
- **2D IMEX blowup & bistable separatrix:** Physical-space ARS(2,2,2) matches exact self-similar blowup at $\tau=0.50$ to $2.53\times 10^{-8}$. At fixed $\alpha_{\mathrm{bi}} = 0.17215295$ (`48x32`), SDIRK2 dynamic-rescaling trajectories initialized at $U_{\mathrm{upper}} \pm \varepsilon v_{\mathrm{dil}}$ separate relaxation to $U_{\mathrm{lower}}$ ($M_{\mathrm{phys}}=0$) from departure toward $\tau\to 1$ ($\Delta t/2$ relative error $9.16\times 10^{-8}$).
- **2D Regime II-A (`kappa>0`, insulated wall):** Subcritical exit with $\phi^{2\alpha}$ wall layer smoothed by $\beta = 2.0$ angular grading and $L^2(\mathrm{d}\phi)$ Galerkin projection. Adaptive radial scaling $L_r(\hat{\kappa})\in[20, 120]$ completes continuation to $\hat{\kappa}=10$ on `64x48` and lowers the spurious $\mathrm{Pr}=1$ rebound by $43\times$ (to $+5.48\times 10^{-5}$).
- **2D weighted $L^2_w$ direct two-inverse bounds (`96x68`, $r\le 25$):** $\kappa_{\mathrm{dir}} = 2.18\times 10^{-3}$ (Euler), $1.33\times 10^{-3}$ (Viscous $\tau=0.50$), and $5.53\times 10^{-2}$ (Stokes–Boussinesq $\tau=1.0$).
- **3D axisymmetric contrast:** Free space $\mathbb{R}^3$ shows $2.27\times\text{--}8.02\times$ core broadening and $0/48$ classical deflated JFNK roots over $\alpha\in[0.10, 0.35]$. Solid cylindrical-wall curvature ($\varepsilon\in[0, 0.025]$) yields $d\alpha_{\mathrm{Eul}}/d\varepsilon|_0 = -0.4327$ vs. $d\alpha_{\mathrm{SB}}/d\varepsilon|_0 = +0.2299$, transferring the global ceiling to $\tau=1$ with linear $O(\varepsilon_0)$ short-time physical 3D–2D core deviation.

## Citation

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata.

## License

MIT License. See [`LICENSE`](LICENSE).
