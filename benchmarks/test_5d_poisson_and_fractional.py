"""5D axisymmetric Biot-Savart Poisson and Hankel-Fourier fractional Laplacian benchmarks."""

from __future__ import annotations

import numpy as np

from src import (
    Axisymmetric5DPoissonSolver,
    FractionalLaplacian5D,
    HankelFourier5DReference,
    assert_float64,
)


def test_5d_biot_savart_poisson_spectral_convergence() -> None:
    """Verify spectral convergence of 5D axisymmetric Biot-Savart solver on Gaussian and algebraic tails."""
    # Gaussian MMS: psi1 = Z * exp(-(R^2 + Z^2)), -Delta_5 psi1 = (14 - 4(R^2+Z^2)) * Z * exp(-(R^2+Z^2))
    errs = []
    for n in (20, 32, 40):
        solver = Axisymmetric5DPoissonSolver(N_r=n, N_z=n, L_r=2.2, L_z=2.2, build_dense=False, map_type="rational")
        r2z2 = solver.RR**2 + solver.ZZ**2
        psi_ex = assert_float64(solver.ZZ * np.exp(-r2z2), "psi_ex")
        rhs = assert_float64((14.0 - 4.0 * r2z2) * psi_ex, "rhs")
        psi_num, res = solver.solve(rhs, method="sylvester", refine_steps=2)
        errs.append(float(np.max(np.abs(psi_num - psi_ex))))
        assert res < 1e-12
    assert errs[-1] < 1e-9
    assert errs[-1] < errs[0]

    # Algebraic tail: psi1 = Z / (1 + R^2 + Z^2)^2
    alg_errs = []
    for n in (24, 40):
        solver = Axisymmetric5DPoissonSolver(N_r=n, N_z=n, L_r=1.5, L_z=1.5, build_dense=False, map_type="rational")
        s = 1.0 + solver.RR**2 + solver.ZZ**2
        psi_ex = assert_float64(solver.ZZ / (s**2), "psi_alg")
        rhs = assert_float64(4.0 * solver.ZZ * (s + 6.0) / (s**4), "rhs_alg")
        psi_num, res = solver.solve(rhs, method="sylvester", refine_steps=2)
        alg_errs.append(float(np.max(np.abs(psi_num - psi_ex))))
        assert res < 1e-12
    assert alg_errs[-1] < 1e-8
    assert alg_errs[-1] < alg_errs[0]


def test_5d_fractional_laplacian_hankel_cross_check() -> None:
    """Cross-validate Chebyshev Balakrishnan (-Delta_5)^alpha against independent Hankel-Fourier J_1 integral."""
    ref = HankelFourier5DReference(z_parity="odd", r_max=10.0, z_max=10.0, k_max=18.0, n_phys_panels=12, n_freq_panels=40, n_gl_pts=16)
    n, L = 40, 2.5
    op = FractionalLaplacian5D(N_r=n, N_z=n, L_r=L, L_z=L, z_parity="odd", map_type="rational")
    f_fn = lambda R, Z: Z * np.exp(-(R**2 + Z**2))
    f_grid = assert_float64(f_fn(op.RR, op.ZZ), "f_grid")
    fhat = ref.transform_forward(f_fn)
    mask = (op.RR <= 10.0) & (np.abs(op.ZZ) <= 10.0)
    for alpha in (0.35, 0.50, 0.75):
        out_spec = op.apply(f_grid, alpha=alpha)
        out_ref = ref.invert_with_symbol(fhat, op.R, op.Z, alpha=alpha)
        err = float(np.max(np.abs(out_spec[mask] - out_ref[mask])))
        assert err < 1e-6, f"(-Delta_5)^{alpha} Hankel mismatch={err:.3e}"
    # Integer limit alpha=1 vs exact analytical -Delta_5 f
    lap_ex = (14.0 - 4.0 * (op.RR**2 + op.ZZ**2)) * f_grid
    err_1 = float(np.max(np.abs(op.apply(f_grid, alpha=1.0)[mask] - lap_ex[mask])))
    assert err_1 < 5e-8
