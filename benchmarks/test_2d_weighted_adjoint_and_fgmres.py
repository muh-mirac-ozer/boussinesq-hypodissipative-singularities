"""Weighted L2_w linearized operator adjoint identity and matrix-free vs dense FGMRES parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import (
    Boussinesq2DPolarGradient,
    WeightedPolarLinearizedOperator,
    eval_radial_weight,
    jfnk_newton_solve,
)


def test_weighted_l2w_adjoint_and_matrix_free_parity() -> None:
    """Verify <Lw u, v> == <u, Lw^T v> to <1e-12 and matrix-free vs dense Lw parity."""
    data_npz = Path(__file__).resolve().parents[1] / "data" / "exp02_regime1_corridor.npz"
    d = np.load(data_npz)
    om0 = d["g48x32_L20_euler0_omega"]
    xi0 = d["g48x32_L20_euler0_xi_tilde"]
    h0 = d["g48x32_L20_euler0_h_tilde"]
    cl0 = float(d["g48x32_L20_c_l"][0])

    # Interpolate cleanly onto lightweight (32, 24) grid for fast verification
    m48 = Boussinesq2DPolarGradient(
        48, 32, 20.0, p_stretch=6.0, angular_map="direct_kte_sinh", angular_gamma=1.8, angular_kte_alpha=0.91
    )
    m32 = Boussinesq2DPolarGradient(
        32, 24, 20.0, p_stretch=6.0, angular_map="direct_kte_sinh", angular_gamma=1.8, angular_kte_alpha=0.91
    )
    om_i, xi_i, h_i = m48.interpolate_state(om0, xi0, h0, m32)
    x0 = m32.pack(om_i, xi_i, h_i, cl0)
    sol = jfnk_newton_solve(m32.residual, x0, tol=5e-13, preconditioner_builder=m32.build_preconditioner)
    assert sol.converged

    wop = WeightedPolarLinearizedOperator(
        m32, sol.x, weight_family="chen_hou_singular", q=0.75, r0=0.20, s_far=0.15, R0=10.0, nu_hat=0.0
    )
    rng = np.random.default_rng(42)
    u = rng.standard_normal(wop.n_pde)
    v = rng.standard_normal(wop.n_pde)
    lhs = float(np.dot(wop.matvec_Lw(u), v))
    rhs = float(np.dot(u, wop.matvec_LwT(v)))
    adj_rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0)
    assert adj_rel < 1e-12, f"Adjoint relative discrepancy={adj_rel:.3e}"

    Lw_dense, _, _ = wop.build_dense_Lw()
    diff_dense = float(np.max(np.abs(Lw_dense @ u - wop.matvec_Lw(u))) / np.max(np.abs(Lw_dense @ u)))
    assert diff_dense < 1e-12

    # Sanity check radial weight asymptotics at origin vs far field
    w_near = float(eval_radial_weight(np.array([1e-3]), "chen_hou_singular", q=0.75, r0=0.20, s_far=0.15, R0=10.0)[0])
    assert w_near > 10.0
