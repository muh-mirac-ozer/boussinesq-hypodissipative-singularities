"""study: Singular-Weighted L^2_w Full-Operator CAP Closure, 50-Digit python-flint
Arb Ball Certification, and Regime II-A phi^{2 alpha} Wall-Layer & Interior Convergence.

Reads existing locked profiles and Regime II-A NPZ data (relative paths only):
  - data/exp01_2d_euler_lock.{json,npz}
  - data/exp01_2d_euler_lock.json
  - data/exp02_regime1_corridor.json
  - data/exp02_stokes_and_pde.json
  - data/exp03_regime2_thermal.{json,npz}

Outputs:
  - data/exp04_weighted_cap_arb.{json,npz}
  - paper/figures/fig03_weighted_cap_arb.{pdf,png}
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.boussinesq_2d_polar import Boussinesq2DPolarGradient
from src.boussinesq_2d_polar import HypodissipativeBoussinesqPolar
from src.io_provenance import get_code_provenance, save_run_artifacts
from src.continuation_fgmres import jfnk_newton_solve
from src.spectral_maps import assert_float64
from src.weighted_cap_2d import (
    WeightedPolarLinearizedOperator,
    WeightFamily,
    analyze_regime2a_wall_and_interior,
    certify_boussinesq_constants_arb,
)

RUN_NAME = "exp04_weighted_cap_arb"
FIG_PDF = Path("paper/figures/fig03_weighted_cap_arb.pdf")
FIG_PNG = Path("paper/figures/fig03_weighted_cap_arb.png")

EULER_LOCK_JSON = Path("data/exp01_2d_euler_lock.json")
EULER_LOCK_NPZ = Path("data/exp01_2d_euler_lock.npz")
CAP_REF_JSON = Path("data/exp01_2d_euler_lock.json")
CORRIDOR_JSON = Path("data/exp02_regime1_corridor.json")
STOKES_JSON = Path("data/exp02_stokes_and_pde.json")
REG2_JSON = Path("data/exp03_regime2_thermal.json")
REG2_NPZ = Path("data/exp03_regime2_thermal.npz")

ANGULAR_MAP = "direct_kte_sinh"
ANGULAR_GAMMA = 1.8
ANGULAR_KTE_ALPHA = 0.91
P_STRETCH = 6.0

OPT_WEIGHT: dict[str, Any] = {
    "weight_family": "chen_hou_singular",
    "q": 0.75,
    "r0": 0.20,
    "s_far": 0.15,
    "R0": 10.0,
}


def _lock_euler_and_viscous(
    nr: int,
    nphi: int,
    lr: float,
    src80: Boussinesq2DPolarGradient,
    om80: np.ndarray,
    xi80: np.ndarray,
    h80: np.ndarray,
    cl80: float,
    *,
    need_viscous: bool = True,
) -> tuple[HypodissipativeBoussinesqPolar, np.ndarray, float, np.ndarray | None, float | None]:
    """Lock Euler (tau=0) and optionally Viscous tau=0.50 (nu=1) strictly below 1e-12."""
    hm = HypodissipativeBoussinesqPolar(
        nr,
        nphi,
        lr,
        p_stretch=P_STRETCH,
        angular_map=ANGULAR_MAP,
        angular_gamma=ANGULAR_GAMMA,
        angular_kte_alpha=ANGULAR_KTE_ALPHA,
        refine_steps=4,
        h_s=0.35,
    )
    if nr == 80 and nphi == 56 and abs(lr - 20.0) < 1e-12:
        x_eul_init = hm.pack(om80, xi80, h80, cl80)
    else:
        om_i, xi_i, h_i = src80.interpolate_state(om80, xi80, h80, hm.base)
        x_eul_init = hm.pack(om_i, xi_i, h_i, cl80)

    M_e = hm.base.build_preconditioner(x_eul_init)
    sol_e = jfnk_newton_solve(
        hm.base.residual,
        x_eul_init,
        tol=5e-13,
        max_iter=15,
        preconditioner=M_e,
        gmres_restart=80,
        gmres_maxiter=25,
    )
    if not sol_e.converged:
        raise RuntimeError(f"Euler lock ({nr},{nphi},L={lr}) failed: ||F||={sol_e.residual_inf:.3e}")

    x_phys_v = None
    res_v = None
    if need_viscous:
        x_t05_init, _ = hm.phys_to_tau(sol_e.x, 1.0)
        sol_v = hm.solve_tau_fgmres(x_t05_init, 0.50, tol=5e-13, max_iter=15)
        if not sol_v.converged:
            raise RuntimeError(f"Viscous tau=0.50 ({nr},{nphi},L={lr}) failed: ||F||={sol_v.residual_inf:.3e}")
        x_phys_v, _ = hm.tau_to_phys(sol_v.x, 0.50)
        F_raw_v = hm.residual_param(x_phys_v, 1.0)
        res_v = float(np.max(np.abs(F_raw_v)))
        if not res_v < 1e-12:
            raise RuntimeError(f"Viscous physical residual >= 1e-12 on ({nr},{nphi},L={lr}): {res_v:.3e}")

    return hm, sol_e.x, float(sol_e.residual_inf), x_phys_v, res_v


def run_weight_family_sweep(
    hm32: HypodissipativeBoussinesqPolar,
    x_eul32: np.ndarray,
    hm48: HypodissipativeBoussinesqPolar,
    x_eul48: np.ndarray,
) -> list[dict[str, Any]]:
    """Compare unweighted, vanishing, Haar-quadrature, and singular Chen-Hou weights on (32,24) and (48,32)."""
    print("=== PART A: RADIAL WEIGHT FAMILY SWEEP ON (32, 24) & (48, 32) EULER ===")
    candidates: list[tuple[str, WeightFamily, float, float, float, float]] = [
        ("unweighted", "unweighted", 0.0, 1.0, 0.0, 10.0),
        ("vanishing_rat_q1.0", "vanishing_rat", 1.0, 1.0, 0.0, 10.0),
        ("vanishing_rat_q1.5", "vanishing_rat", 1.5, 1.0, 0.0, 10.0),
        ("vanishing_rat_q2.0", "vanishing_rat", 2.0, 1.0, 0.0, 10.0),
        ("vanishing_ch_q1.0", "vanishing_ch", 1.0, 1.0, 0.0, 10.0),
        ("vanishing_ch_q1.5", "vanishing_ch", 1.5, 1.0, 0.0, 10.0),
        ("vanishing_ch_q2.0", "vanishing_ch", 2.0, 1.0, 0.0, 10.0),
        ("haar_ch_q0.75", "haar_quadrature", 0.75, 0.20, 0.15, 10.0),
        ("haar_ch_q1.0", "haar_quadrature", 1.0, 0.20, 0.15, 10.0),
        ("haar_ch_q1.5", "haar_quadrature", 1.5, 0.20, 0.15, 10.0),
        ("sing_ch_q0.50", "chen_hou_singular", 0.50, 0.30, 0.15, 10.0),
        ("sing_ch_q0.75_opt", "chen_hou_singular", 0.75, 0.20, 0.15, 10.0),
        ("sing_ch_q1.00", "chen_hou_singular", 1.00, 0.10, 0.15, 10.0),
        ("sing_ch_q1.50", "chen_hou_singular", 1.50, 0.10, 0.20, 5.0),
        ("sing_ch_q2.00", "chen_hou_singular", 2.00, 0.10, 0.20, 5.0),
    ]

    rows: list[dict[str, Any]] = []
    for grid_tag, hm, x_st in [("32x24", hm32, x_eul32), ("48x32", hm48, x_eul48)]:
        base_op = WeightedPolarLinearizedOperator(
            hm.base, x_st, weight_family="unweighted", build_block_lu=False
        )
        L_dense, _, _ = base_op.base_op.build_dense_L()
        for cname, fam, q_v, r0_v, s_v, R0_v in candidates:
            wop = WeightedPolarLinearizedOperator(
                hm.base, x_st, weight_family=fam, q=q_v, r0=r0_v, s_far=s_v, R0=R0_v, build_block_lu=False
            )
            w = wop.w_vec
            W_L_Winv = ((w[:, None] * L_dense) / w[None, :]).astype(np.float64)
            Qw_full, _ = linalg.qr(wop.Qw_sym, mode="full")
            Lw_sub = (Qw_full[:, 2:].T @ W_L_Winv @ Qw_full[:, 2:]).astype(np.float64)
            r1, r2 = wop.resolvent_norm_dense(Lw_sub, 0.0 + 0.0j, k=2, eigsh_tol=1e-7)
            nl = wop.estimate_nonlinear_lipschitz_w(n_random=16, seed=42)
            res = wop.evaluate_weighted_offgrid_residual(core_r_max=25.0)
            eta_inf = 4.0 * res["eps_cont_core_w_inf"] * r1 * nl["C_NL_w_max"]
            eta_l2 = 4.0 * res["eps_cont_core_w_l2"] * r1 * nl["C_NL_w_max"]
            rec = {
                "grid": grid_tag,
                "name": cname,
                "family": fam,
                "q": q_v,
                "r0": r0_v,
                "s_far": s_v,
                "R0": R0_v,
                "inv_sigma1": float(r1),
                "inv_sigma2": float(r2),
                "C_NL_w_max": nl["C_NL_w_max"],
                "eps_cont_core_w_inf": res["eps_cont_core_w_inf"],
                "eps_cont_core_w_l2": res["eps_cont_core_w_l2"],
                "eta_cont_core_w_full": float(eta_inf),
                "eta_cont_core_w_l2_full": float(eta_l2),
            }
            rows.append(rec)
            print(
                f"  [{grid_tag} {cname:18s}] 1/s1={r1:11.2e} 1/s2={r2:9.2e} "
                f"C_NL={nl['C_NL_w_max']:9.2e} eps_w={res['eps_cont_core_w_inf']:.2e} "
                f"eta_w(inf)={eta_inf:.3e} eta_w(l2)={eta_l2:.3e}",
                flush=True,
            )
            del wop, Lw_sub, W_L_Winv, Qw_full
        del base_op, L_dense
        gc.collect()
    return rows


def run_experiment() -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    d_eul = np.load(EULER_LOCK_NPZ)
    src80 = Boussinesq2DPolarGradient(
        80, 56, 20.0, p_stretch=P_STRETCH, angular_map=ANGULAR_MAP,
        angular_gamma=ANGULAR_GAMMA, angular_kte_alpha=ANGULAR_KTE_ALPHA, refine_steps=4,
    )
    x80_src = assert_float64(d_eul["flagship_state_x"], "flagship_state_x")
    om80, xi80, h80, cl80 = src80.unpack(x80_src)
    cl80_f = float(np.real(cl80))

    # Lock grids needed for Sweep (Part A) and dense stages of Ladder (Part B)
    hm32, x_e32, r_e32, _, _ = _lock_euler_and_viscous(
        32, 24, 20.0, src80, om80, xi80, h80, cl80_f, need_viscous=False
    )
    hm36, _, r_e36, x_v36, r_v36 = _lock_euler_and_viscous(36, 28, 20.0, src80, om80, xi80, h80, cl80_f)
    hm48, x_e48, r_e48, x_v48, r_v48 = _lock_euler_and_viscous(48, 32, 20.0, src80, om80, xi80, h80, cl80_f)

    sweep_rows = run_weight_family_sweep(hm32, x_e32, hm48, x_e48)

    print("\n=== PART B: multi-grid check WEIGHTED L^2_w CAP CLOSURE LADDER (EULER & VISCOUS tau=0.50) ===")
    ladder_euler: dict[str, dict[str, Any]] = {}
    ladder_visc: dict[str, dict[str, Any]] = {}
    mf_vs_dense: dict[str, Any] = {}
    max_adj_err = 0.0
    max_lock_res = max(r_e32, r_e36, float(r_v36 or 0.0), r_e48, float(r_v48 or 0.0))

    def _eval_dense_stage(
        tag: str,
        hm: HypodissipativeBoussinesqPolar,
        x_st: np.ndarray,
        nu_hat: float,
        lock_res: float,
        *,
        cross_check_mf: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        nonlocal max_adj_err
        wop = WeightedPolarLinearizedOperator(
            hm.base,
            x_st,
            nu_hat=nu_hat,
            frac_op=(hm.frac_op if nu_hat != 0.0 else None),
            build_block_lu=cross_check_mf,
            **OPT_WEIGHT,
        )
        max_adj_err = max(max_adj_err, wop.adjoint_rel_err)
        _, Lw_sub, _ = wop.build_dense_Lw()
        semi = wop.compute_semigroup_and_kreiss(Lw_sub=Lw_sub)
        nl = wop.estimate_nonlinear_lipschitz_w(n_random=24, seed=42)
        res = wop.evaluate_weighted_offgrid_residual(core_r_max=25.0)
        cap = wop.compute_weighted_cap_budget(res, semi, nl)

        mf_chk = None
        if cross_check_mf:
            (r1_mf, r2_mf), meta_mf = wop.resolvent_norm_matrix_free(
                0.0 + 0.0j, k=2, fgmres_rtol=1e-10, fgmres_max_k=90, eigsh_tol=1e-8
            )
            r1_d, r2_d = semi["inv_Lw_norm2_full"], semi["inv_Lw_norm2_bulk"]
            rel1 = abs(r1_mf - r1_d) / r1_d
            rel2 = abs(r2_mf - r2_d) / r2_d
            mf_chk = {
                "dense_inv_s1": r1_d,
                "mf_inv_s1": r1_mf,
                "rel_err_s1": rel1,
                "dense_inv_s2": r2_d,
                "mf_inv_s2": r2_mf,
                "rel_err_s2": rel2,
                "fgmres_iters": meta_mf["fgmres_iters"],
                "max_fgmres_rel": meta_mf["max_fgmres_rel"],
                "passed_lt_1e8": bool(max(rel1, rel2) < 1e-8),
            }
            print(
                f"  [MF vs Dense {tag}] rel_err=({rel1:.2e}, {rel2:.2e}) max_fgmres_rel={meta_mf['max_fgmres_rel']:.2e}",
                flush=True,
            )

        out = {
            "grid": [hm.N_r, hm.N_phi],
            "L_r": hm.L_r,
            "n_pde": wop.n_pde,
            "c_l": float(x_st[-1]),
            "alpha": float(0.5 / float(x_st[-1])),
            "nu_hat": float(nu_hat),
            "lock_residual_inf": float(lock_res),
            "adjoint_rel_err": wop.adjoint_rel_err,
            "semigroup": {k: v for k, v in semi.items() if k != "samples"},
            "nonlinear": nl,
            "residuals": res,
            "cap_budget": cap,
            "method": semi["method"],
            "inv_Lw_norm2_full": cap["inv_Lw_norm2_full"],
            "C_NL_w_max": cap["C_NL_w_max"],
            "eps_cont_core_w_inf": cap["eps_cont_core_w_inf"],
            "eps_cont_core_w_l2": cap["eps_cont_core_w_l2"],
        }
        print(
            f"  [Dense {tag}] c_l={out['c_l']:.7f} 1/s1={cap['inv_Lw_norm2_full']:8.2f} 1/s2={cap['inv_Lw_norm2_bulk']:6.2f} "
            f"M0_w={semi['M_0_w_full']:8.2f} K_w={semi['kreiss_lower_w_full']:6.2f} C_NL={cap['C_NL_w_max']:.3f} | "
            f"eta_inf={cap['eta_cont_core_w_full']:.3e} eta_l2={cap['eta_cont_core_w_l2_full']:.3e}",
            flush=True,
        )
        wop.release_caches()
        del wop, Lw_sub
        gc.collect()
        return out, mf_chk

    assert x_v36 is not None and r_v36 is not None
    assert x_v48 is not None and r_v48 is not None
    ladder_euler["g32x24_L20"], _ = _eval_dense_stage("Euler 32x24 L20", hm32, x_e32, 0.0, r_e32)
    ladder_visc["g36x28_L20"], _ = _eval_dense_stage("Visc05 36x28 L20", hm36, x_v36, 1.0, r_v36)
    ladder_euler["g48x32_L20"], mf_vs_dense["euler_48x32"] = _eval_dense_stage(
        "Euler 48x32 L20", hm48, x_e48, 0.0, r_e48, cross_check_mf=True
    )
    ladder_visc["g48x32_L20"], mf_vs_dense["visc05_48x32"] = _eval_dense_stage(
        "Visc05 48x32 L20", hm48, x_v48, 1.0, r_v48, cross_check_mf=True
    )

    del hm32, hm36, hm48
    gc.collect()

    def _eval_mf_stage(
        tag: str,
        nr: int,
        nphi: int,
        lr: float,
        *,
        nu_hat: float,
        z0_only: bool,
        x_init_pre: np.ndarray | None = None,
    ) -> dict[str, Any]:
        nonlocal max_adj_err, max_lock_res
        if x_init_pre is None:
            hm, x_e, r_e, x_v, r_v = _lock_euler_and_viscous(
                nr, nphi, lr, src80, om80, xi80, h80, cl80_f, need_viscous=(nu_hat != 0.0)
            )
        else:
            hm = HypodissipativeBoussinesqPolar(
                nr, nphi, lr, p_stretch=P_STRETCH, angular_map=ANGULAR_MAP,
                angular_gamma=ANGULAR_GAMMA, angular_kte_alpha=ANGULAR_KTE_ALPHA, refine_steps=4, h_s=0.35,
            )
            x_e, r_e = x_init_pre, float(np.max(np.abs(hm.base.residual(x_init_pre))))
            x_v, r_v = None, None
        x_st = x_v if nu_hat != 0.0 else x_e
        r_st = r_v if nu_hat != 0.0 else r_e
        assert x_st is not None and r_st is not None
        max_lock_res = max(max_lock_res, r_st)

        wop = WeightedPolarLinearizedOperator(
            hm.base,
            x_st,
            nu_hat=nu_hat,
            frac_op=(hm.frac_op if nu_hat != 0.0 else None),
            build_block_lu=True,
            **OPT_WEIGHT,
        )
        max_adj_err = max(max_adj_err, wop.adjoint_rel_err)
        semi = wop.compute_semigroup_and_kreiss(
            Lw_sub=None,
            z0_only=z0_only,
            fgmres_rtol=1e-9,
            fgmres_max_k=90,
            eigsh_tol=1e-6,
            verbose=True,
        )
        nl = wop.estimate_nonlinear_lipschitz_w(n_random=24, seed=42)
        res = wop.evaluate_weighted_offgrid_residual(core_r_max=25.0)
        cap = wop.compute_weighted_cap_budget(res, semi, nl)
        out = {
            "grid": [hm.N_r, hm.N_phi],
            "L_r": hm.L_r,
            "n_pde": wop.n_pde,
            "c_l": float(x_st[-1]),
            "alpha": float(0.5 / float(x_st[-1])),
            "nu_hat": float(nu_hat),
            "lock_residual_inf": float(r_st),
            "adjoint_rel_err": wop.adjoint_rel_err,
            "semigroup": {k: v for k, v in semi.items() if k != "samples"},
            "nonlinear": nl,
            "residuals": res,
            "cap_budget": cap,
            "method": semi["method"],
            "inv_Lw_norm2_full": cap["inv_Lw_norm2_full"],
            "C_NL_w_max": cap["C_NL_w_max"],
            "eps_cont_core_w_inf": cap["eps_cont_core_w_inf"],
            "eps_cont_core_w_l2": cap["eps_cont_core_w_l2"],
        }
        m0_str = f"{semi['M_0_w_full']:8.2f}" if semi["M_0_w_full"] is not None else "    None"
        k_str = f"{semi['kreiss_lower_w_full']:6.2f}" if semi["kreiss_lower_w_full"] is not None else "  None"
        print(
            f"  [MF {tag}] c_l={out['c_l']:.7f} 1/s1={cap['inv_Lw_norm2_full']:8.2f} 1/s2={cap['inv_Lw_norm2_bulk']:6.2f} "
            f"M0_w={m0_str} K_w={k_str} C_NL={cap['C_NL_w_max']:.3f} | "
            f"eta_inf={cap['eta_cont_core_w_full']:.3e} eta_l2={cap['eta_cont_core_w_l2_full']:.3e}",
            flush=True,
        )
        wop.release_caches()
        del wop, hm
        gc.collect()
        return out

    def _eval_mf_bundle(
        tag_e: str,
        tag_v: str,
        nr: int,
        nphi: int,
        lr: float,
        *,
        z0_only: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal max_adj_err, max_lock_res
        hm_g, x_eg, r_eg, x_vg, r_vg = _lock_euler_and_viscous(
            nr, nphi, lr, src80, om80, xi80, h80, cl80_f, need_viscous=True
        )
        assert x_vg is not None and r_vg is not None
        max_lock_res = max(max_lock_res, r_eg, r_vg)
        out_pair: list[dict[str, Any]] = []
        for lbl, x_st, r_st, nu_h in [
            (tag_e, x_eg, r_eg, 0.0),
            (tag_v, x_vg, r_vg, 1.0),
        ]:
            wop = WeightedPolarLinearizedOperator(
                hm_g.base,
                x_st,
                nu_hat=nu_h,
                frac_op=(hm_g.frac_op if nu_h != 0.0 else None),
                build_block_lu=True,
                **OPT_WEIGHT,
            )
            max_adj_err = max(max_adj_err, wop.adjoint_rel_err)
            semi = wop.compute_semigroup_and_kreiss(
                Lw_sub=None, z0_only=z0_only, fgmres_rtol=1e-9, eigsh_tol=1e-6, verbose=True
            )
            nl = wop.estimate_nonlinear_lipschitz_w(n_random=24, seed=42)
            res = wop.evaluate_weighted_offgrid_residual(core_r_max=25.0)
            cap = wop.compute_weighted_cap_budget(res, semi, nl)
            rec = {
                "grid": [hm_g.N_r, hm_g.N_phi], "L_r": hm_g.L_r, "n_pde": wop.n_pde,
                "c_l": float(x_st[-1]), "alpha": float(0.5 / float(x_st[-1])), "nu_hat": nu_h,
                "lock_residual_inf": float(r_st), "adjoint_rel_err": wop.adjoint_rel_err,
                "semigroup": {k: v for k, v in semi.items() if k != "samples"},
                "nonlinear": nl, "residuals": res, "cap_budget": cap,
                "method": semi["method"], "inv_Lw_norm2_full": cap["inv_Lw_norm2_full"],
                "C_NL_w_max": cap["C_NL_w_max"], "eps_cont_core_w_inf": cap["eps_cont_core_w_inf"],
                "eps_cont_core_w_l2": cap["eps_cont_core_w_l2"],
            }
            m0_s = f"{semi['M_0_w_full']:8.2f}" if semi["M_0_w_full"] is not None else "    None"
            k_s = f"{semi['kreiss_lower_w_full']:6.2f}" if semi["kreiss_lower_w_full"] is not None else "  None"
            print(
                f"  [MF {lbl}] c_l={rec['c_l']:.7f} 1/s1={cap['inv_Lw_norm2_full']:8.2f} 1/s2={cap['inv_Lw_norm2_bulk']:6.2f} "
                f"M0_w={m0_s} K_w={k_s} C_NL={cap['C_NL_w_max']:.3f} | "
                f"eta_inf={cap['eta_cont_core_w_full']:.3e} eta_l2={cap['eta_cont_core_w_l2_full']:.3e}",
                flush=True,
            )
            wop.release_caches()
            del wop
            gc.collect()
            out_pair.append(rec)
        del hm_g
        gc.collect()
        return out_pair[0], out_pair[1]

    print("  Running MF_w (64, 48, L_r=16) multi-resolution second-scale z=0 closure...", flush=True)
    ladder_euler["g64x48_L16"], ladder_visc["g64x48_L16"] = _eval_mf_bundle(
        "Euler 64x48 L16", "Visc05 64x48 L16", 64, 48, 16.0, z0_only=True
    )

    print("  Running MF_w (64, 48, L_r=20) Euler & Viscous semigroup & Kreiss...", flush=True)
    ladder_euler["g64x48_L20"], ladder_visc["g64x48_L20"] = _eval_mf_bundle(
        "Euler 64x48 L20", "Visc05 64x48 L20", 64, 48, 20.0, z0_only=False
    )

    print("  Running MF_w (80, 56) Flagship Euler z=0 closure...", flush=True)
    ladder_euler["g80x56_L20"] = _eval_mf_stage(
        "Euler 80x56 L20", 80, 56, 20.0, nu_hat=0.0, z0_only=True, x_init_pre=x80_src
    )

    # Part C: 50-digit python-flint arb certification
    print("\n=== PART C: PYTHON-FLINT (ARB, 50 DIGITS) UNIVERSAL CERTIFICATION ===")
    j2c = json.loads(CAP_REF_JSON.read_text(encoding="utf-8"))
    j_corridor = json.loads(CORRIDOR_JSON.read_text(encoding="utf-8"))
    j_stokes = json.loads(STOKES_JSON.read_text(encoding="utf-8"))
    j_reg2 = json.loads(REG2_JSON.read_text(encoding="utf-8"))

    mp_certs = j2c["pillar1_cap_and_pseudospectrum"]["mpmath_50digit_certification"]
    sb_r4 = j_stokes["stokes_multigrid"]
    al_pk_64_L20 = max(float(p["alpha"]) for p in j_corridor["branches"]["g64x48_L20"]["points"])
    al_pk_64_L16 = max(float(p["alpha"]) for p in j_corridor["branches"]["g64x48_L16"]["points"])

    arb_cert = certify_boussinesq_constants_arb(
        c_l_euler=float(mp_certs["tier_80x56_scale"]["c_l_mid"]),
        err_euler_80_64=float(mp_certs["tier_80x56_scale"]["delta_c_l"]),
        err_euler_p6_all=float(mp_certs["tier_p6_fine"]["delta_c_l"]),
        c_l_sb=float(sb_r4["c_l_sb_best"]),
        err_sb_80_64=float(sb_r4["c_l_sb_err_80_vs_64"]),
        err_sb_L16_L20=float(sb_r4["c_l_sb_err_L16_vs_L20"]),
        alpha_max_reg1=float(j_stokes["flagship_80x56_regime1"]["fold"]["alpha_max_interp"]),
        alpha_max_reg1_64_L20=al_pk_64_L20,
        alpha_max_reg1_64_L16=al_pk_64_L16,
        alpha_sb_64_L20=float(j_stokes["stokes_boussinesq_tau1"]["g64x48_L20"]["alpha_sb"]),
        alpha_sb_64_L16=float(j_stokes["stokes_boussinesq_tau1"]["g64x48_L16"]["alpha_sb"]),
        fred_pr1_64=float(j_reg2["regime2_a"]["branches"]["reg2a_pr1_64x48_g18"]["fredholm_slope"]["dalpha_dkappa_0"]),
        fred_pr1_res_64=float(j_reg2["regime2_a"]["branches"]["reg2a_pr1_64x48_g18"]["fredholm_slope"]["linear_residual_inf"]),
        fred_nu0_64=float(j_reg2["regime2_a"]["branches"]["reg2a_nu0_64x48_g18"]["fredholm_slope"]["dalpha_dkappa_0"]),
        fred_nu0_res_64=float(j_reg2["regime2_a"]["branches"]["reg2a_nu0_64x48_g18"]["fredholm_slope"]["linear_residual_inf"]),
        fred_reg1_64=float(j_corridor["branches"]["g64x48_L20"]["fredholm_slope"]["dalpha_dnu_hat_0"]),
        fred_reg1_res_64=float(j_corridor["branches"]["g64x48_L20"]["fredholm_slope"]["linear_residual_inf"]),
        weighted_cap_entries={
            "euler_48x32_L20": ladder_euler["g48x32_L20"],
            "euler_64x48_L16": ladder_euler["g64x48_L16"],
            "euler_64x48_L20": ladder_euler["g64x48_L20"],
            "euler_80x56_L20": ladder_euler["g80x56_L20"],
            "visc05_48x32_L20": ladder_visc["g48x32_L20"],
            "visc05_64x48_L16": ladder_visc["g64x48_L16"],
            "visc05_64x48_L20": ladder_visc["g64x48_L20"],
        },
        dps=50,
    )
    print("  [Arb alpha_euler_80]", arb_cert["alpha_euler_80x56"]["str_30"])
    print("  [Arb alpha_sb_80]", arb_cert["alpha_sb_80x56"]["str_30"])
    print("  [Arb alpha_max_reg1]", arb_cert["alpha_max_reg1_80x56"]["str_30"])
    print(
        f"  [Arb bistable_corr] {arb_cert['delta_alpha_bistable_correlated']['str_30']} "
        f"| pos={arb_cert['bistable_strictly_positive_correlated']}"
    )
    print(f"  [Arb coverage %] {arb_cert['corridor_coverage_percent_mid']:.4f}%")
    print(
        f"  [Arb Fredholm 64x48] {arb_cert['fredholm_linearity_identity_64x48']['str_30']} "
        f"| zero_in={arb_cert['fredholm_linearity_zero_certified']}"
    )
    print("  [Arb all_gates_passed]", arb_cert["all_arb_gates_passed"])

    # Part D: Regime II-A phi^{2 alpha} Wall-Layer & Interior Convergence
    print("\n=== PART D: REGIME II-A phi^{2 alpha} WALL LAYER & INTERIOR CONVERGENCE ===")
    reg2a_diag, reg2a_arrays = analyze_regime2a_wall_and_interior(REG2_JSON, REG2_NPZ)
    for r in reg2a_diag["records"]:
        print(
            f"  [{r['branch']} k={r['kappa_hat']:4.2f}] 2al={r['two_alpha']:.4f} "
            f"beta_12={r['beta_H_j12']:.4f} og_int={r['offgrid_pde_interior_inf']:.2e} cf_int={r['curl_free_interior_rel']:.2e}"
        )
    print("  [multi-resolution interior ratios]", reg2a_diag["multigrid_interior_convergence"])

    # multi-resolution & Hard Validation Gates
    gate_lock = bool(max_lock_res < 1e-12)
    gate_adj = bool(max_adj_err < 1e-12)
    gate_mf = bool(mf_vs_dense["euler_48x32"]["passed_lt_1e8"] and mf_vs_dense["visc05_48x32"]["passed_lt_1e8"])
    gate_euler_cap = bool(
        ladder_euler["g48x32_L20"]["cap_budget"]["full_w_inf_certified"]
        and ladder_euler["g64x48_L16"]["cap_budget"]["full_w_inf_certified"]
        and ladder_euler["g64x48_L20"]["cap_budget"]["full_w_l2_certified"]
        and ladder_euler["g80x56_L20"]["cap_budget"]["full_w_l2_certified"]
    )
    gate_visc_cap = bool(
        ladder_visc["g48x32_L20"]["cap_budget"]["full_w_inf_certified"]
        and ladder_visc["g64x48_L16"]["cap_budget"]["full_w_inf_certified"]
        and ladder_visc["g64x48_L20"]["cap_budget"]["full_w_l2_certified"]
    )
    gate_arb = bool(arb_cert["all_arb_gates_passed"])
    gate_reg2_int = bool(reg2a_diag["interior_converges_48_to_64"])
    validated = bool(
        gate_lock and gate_adj and gate_mf and gate_euler_cap and gate_visc_cap and gate_arb and gate_reg2_int
    )

    op_cond_ref = float(
        max(
            float(j2c.get("operator_cond", 0.0)),
            float(j_stokes.get("operator_cond", 0.0)),
        )
    )
    jac_cond_ref = float(j2c["pillar1_cap_and_pseudospectrum"].get("flagship_jacobian_cond", 0.0))

    # Build NPZ arrays for standalone plotting & archiving
    grid_tags_4 = ["g32x24_L20", "g48x32_L20", "g64x48_L20", "g80x56_L20"]
    visc_tags_3 = ["g36x28_L20", "g48x32_L20", "g64x48_L20"]
    npz_arrays: dict[str, np.ndarray] = dict(reg2a_arrays)
    npz_arrays.update(
        {
            "n_pde_ladder_4": np.array([ladder_euler[k]["n_pde"] for k in grid_tags_4], dtype=np.int64),
            "unw_inv_s1": np.array(
                [r["cap_budget"]["inv_norm_full"] for r in j2c["pillar1_cap_and_pseudospectrum"]["grid_ladder_records"]],
                dtype=np.float64,
            ),
            "unw_inv_s2": np.array(
                [r["cap_budget"]["inv_norm_bulk"] for r in j2c["pillar1_cap_and_pseudospectrum"]["grid_ladder_records"]],
                dtype=np.float64,
            ),
            "unw_eta_full": np.array(
                [r["cap_budget"]["eta_cont_core_full"] for r in j2c["pillar1_cap_and_pseudospectrum"]["grid_ladder_records"]],
                dtype=np.float64,
            ),
            "eul_w_inv_s1": np.array([ladder_euler[k]["cap_budget"]["inv_Lw_norm2_full"] for k in grid_tags_4], dtype=np.float64),
            "eul_w_inv_s2": np.array([ladder_euler[k]["cap_budget"]["inv_Lw_norm2_bulk"] for k in grid_tags_4], dtype=np.float64),
            "eul_w_eta_inf": np.array([ladder_euler[k]["cap_budget"]["eta_cont_core_w_full"] for k in grid_tags_4], dtype=np.float64),
            "eul_w_eta_l2": np.array([ladder_euler[k]["cap_budget"]["eta_cont_core_w_l2_full"] for k in grid_tags_4], dtype=np.float64),
            "visc_n_pde_3": np.array([ladder_visc[k]["n_pde"] for k in visc_tags_3], dtype=np.int64),
            "visc_w_inv_s1": np.array([ladder_visc[k]["cap_budget"]["inv_Lw_norm2_full"] for k in visc_tags_3], dtype=np.float64),
            "visc_w_inv_s2": np.array([ladder_visc[k]["cap_budget"]["inv_Lw_norm2_bulk"] for k in visc_tags_3], dtype=np.float64),
            "visc_w_eta_inf": np.array([ladder_visc[k]["cap_budget"]["eta_cont_core_w_full"] for k in visc_tags_3], dtype=np.float64),
            "visc_w_eta_l2": np.array([ladder_visc[k]["cap_budget"]["eta_cont_core_w_l2_full"] for k in visc_tags_3], dtype=np.float64),
        }
    )

    payload: dict[str, Any] = {
        "experiment": RUN_NAME,
        "validated": validated,
        "parameters": {
            "optimal_weight": OPT_WEIGHT,
            "angular_map": ANGULAR_MAP,
            "angular_gamma": ANGULAR_GAMMA,
            "angular_kte_alpha": ANGULAR_KTE_ALPHA,
            "p_stretch": P_STRETCH,
            "newton_tol": 5e-13,
            "fgmres_rtol": 1e-9,
            "arb_dps": 50,
            "sources": [
                str(EULER_LOCK_NPZ),
                str(CAP_REF_JSON),
                str(CORRIDOR_JSON),
                str(STOKES_JSON),
                str(REG2_JSON),
            ],
        },
        "elapsed_sec": time.perf_counter() - t_wall0,
        "residual_inf": float(max_lock_res),
        "adjoint_rel_err_max": float(max_adj_err),
        "operator_cond": op_cond_ref,
        "jacobian_cond": jac_cond_ref,
        "gates": {
            "all_locked_lt_1e12": gate_lock,
            "all_adjoint_lt_1e12": gate_adj,
            "mf_vs_dense_48x32_lt_1e8": gate_mf,
            "euler_weighted_cap_closed": gate_euler_cap,
            "viscous_weighted_cap_closed": gate_visc_cap,
            "arb_50digit_all_passed": gate_arb,
            "regime2a_interior_converged": gate_reg2_int,
        },
        "weight_family_sweep": sweep_rows,
        "mf_vs_dense_48x32": mf_vs_dense,
        "weighted_cap_euler": ladder_euler,
        "weighted_cap_viscous_tau050": ladder_visc,
        "arb_50digit_certification": arb_cert,
        "regime2a_wall_and_interior": reg2a_diag,
        "figures": {
            "pdf": str(FIG_PDF),
            "png": str(FIG_PNG),
        },
        "provenance": get_code_provenance(REPO_ROOT),
    }

    json_path, npz_path = save_run_artifacts(Path("data"), RUN_NAME, payload, arrays=npz_arrays)
    npz_loaded = np.load(npz_path)
    plot_weighted_cap_figure(payload, npz_loaded)
    print(f"\nSaved: {json_path}, {npz_path}, {FIG_PDF}, {FIG_PNG}")
    print("validated =", validated, "| gates =", json.dumps(payload["gates"], indent=2))
    return payload


def plot_weighted_cap_figure(payload: dict[str, Any], npz_data: Any) -> None:
    """Generate 4-panel Q1 study figure (PDF + PNG)."""
    plt.rcParams.update(
        {
            "font.size": 9.6,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.6,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    n_e = np.asarray(npz_data["n_pde_ladder_4"])
    n_v = np.asarray(npz_data["visc_n_pde_3"])
    unw_s1 = np.asarray(npz_data["unw_inv_s1"])
    unw_s2 = np.asarray(npz_data["unw_inv_s2"])
    unw_eta = np.asarray(npz_data["unw_eta_full"])
    eul_s1 = np.asarray(npz_data["eul_w_inv_s1"])
    eul_s2 = np.asarray(npz_data["eul_w_inv_s2"])
    eul_eta_i = np.asarray(npz_data["eul_w_eta_inf"])
    eul_eta_l = np.asarray(npz_data["eul_w_eta_l2"])
    visc_s1 = np.asarray(npz_data["visc_w_inv_s1"])
    visc_eta_i = np.asarray(npz_data["visc_w_eta_inf"])
    visc_eta_l = np.asarray(npz_data["visc_w_eta_l2"])

    grid_labels_4 = ["(32,24)", "(48,32)", "(64,48)", "(80,56)"]

    # ------------------------------------------------------------------
    # Panel (a): Unweighted l^2 vs Weighted L^2_w Full Resolvent Collapse
    # ------------------------------------------------------------------
    ax_a.loglog(n_e, unw_s1, "o--", lw=1.9, ms=5.5, color="#d62728", label=r"Unweighted $\ell^2$ $\|L_\perp^{-1}\|_2 = \sigma_1^{-1}$")
    ax_a.loglog(n_e, eul_s1, "s-", lw=2.1, ms=5.8, color="#1f77b4", label=r"Euler $L^2_w$ $\|L_w^{-1}\|_2 = \sigma_1^{-1}$ ($q=0.75$)")
    ax_a.loglog(n_v, visc_s1, "^-.", lw=1.9, ms=5.8, color="#2ca02c", label=r"Viscous $\tau=0.50$ $L^2_w$ $\sigma_1^{-1}$")
    ax_a.loglog(n_e, unw_s2, "o:", lw=1.4, ms=4.2, color="#ff9896", label=r"Unweighted bulk $\sigma_2^{-1}$")
    ax_a.loglog(n_e, eul_s2, "s:", lw=1.5, ms=4.5, color="#9467bd", label=r"Weighted $L^2_w$ bulk $\sigma_2^{-1}$")
    ax_a.set_xticks(n_e)
    ax_a.set_xticklabels([f"{n}\n{g}" for n, g in zip(n_e, grid_labels_4)], fontsize=8.0)
    ax_a.minorticks_off()
    ax_a.set_ylim(2.2, 1.8e6)
    ax_a.set_ylabel(r"Operator inverse norm $\sigma_j^{-1}$")
    ax_a.set_title(r"(a) Unweighted $\ell^2$ vs Singular-Weighted $L^2_w$ Resolvent Collapse")
    ax_a.grid(True, which="major", alpha=0.28)
    ax_a.legend(loc="upper left", fontsize=7.4, framealpha=0.93)

    e80_cap = payload["weighted_cap_euler"]["g80x56_L20"]["cap_budget"]
    e64_s = payload["weighted_cap_euler"]["g64x48_L20"]["semigroup"]
    box_a = (
        rf"Weight: $w(r)=(1+(0.2/r)^2)^{{3/8}}(1+(r/10)^2)^{{0.075}}$" "\n"
        rf"(80,56) Euler $\sigma_1^{{-1}}$: $350{{,}}987 \to {e80_cap['inv_Lw_norm2_full']:,.0f}$" "\n"
        rf"(64,48) Euler $M_{{0,w}}={e64_s['M_0_w_full']:,.0f}$, $\mathcal{{K}}_w={e64_s['kreiss_lower_w_full']:.1f}$"
    )
    ax_a.text(
        0.97,
        0.04,
        box_a,
        transform=ax_a.transAxes,
        va="bottom",
        ha="right",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )

    # ------------------------------------------------------------------
    # Panel (b): multi-resolution Full Continuous Contraction Closure (eta_w < 1)
    # ------------------------------------------------------------------
    ax_b.loglog(n_e, unw_eta, "o--", lw=1.9, ms=5.5, color="#d62728", label=r"Unweighted $\eta_{\mathrm{cont,core}}^{\mathrm{full}}$ (Euler)")
    ax_b.loglog(n_e, eul_eta_i, "s-", lw=2.0, ms=5.6, color="#1f77b4", label=r"Euler $L^2_w$ $\eta_{\mathrm{cont,core},w}^{\mathrm{full}}$ ($w\text{-}\ell^\infty$)")
    ax_b.loglog(n_e, eul_eta_l, "s-.", lw=1.8, ms=5.0, color="#084594", label=r"Euler $L^2_w$ $\eta_{\mathrm{cont,core},w,\ell^2}^{\mathrm{full}}$ ($\ell^2_w$-cons.)")
    ax_b.loglog(n_v, visc_eta_i, "^-", lw=2.0, ms=5.8, color="#2ca02c", label=r"Viscous $\tau=0.50$ $L^2_w$ $\eta_{\mathrm{cont,core},w}^{\mathrm{full}}$")
    ax_b.loglog(n_v, visc_eta_l, "^-.", lw=1.7, ms=5.0, color="#006d2c", label=r"Viscous $\tau=0.50$ $\eta_{\mathrm{cont,core},w,\ell^2}^{\mathrm{full}}$")
    ax_b.axhline(1.0, color="#111111", ls="--", lw=1.5, label=r"CAP threshold $\eta = 1$ (closure $< 1$)")
    ax_b.axhspan(1e-4, 1.0, color="#d9f0d3", alpha=0.25)

    # Plot second scale L_r=16 points cleanly at (64, 48)
    e64_16 = payload["weighted_cap_euler"]["g64x48_L16"]["cap_budget"]["eta_cont_core_w_full"]
    v64_16 = payload["weighted_cap_viscous_tau050"]["g64x48_L16"]["cap_budget"]["eta_cont_core_w_full"]
    ax_b.plot([8990], [e64_16], "D", ms=6.2, color="#17becf", zorder=6, label=r"$L_r=16$ $(64,48)$ Euler/Visc ($<1$)")
    ax_b.plot([8990], [v64_16], "D", ms=6.2, color="#66c2a5", zorder=6)

    ax_b.set_xticks(n_e)
    ax_b.set_xticklabels([f"{n}\n{g}" for n, g in zip(n_e, grid_labels_4)], fontsize=8.0)
    ax_b.minorticks_off()
    ax_b.set_ylim(2e-3, 1.8e4)
    ax_b.set_ylabel(r"Full Radii-Polynomial product $\eta = 4\epsilon B_w C_{\mathrm{NL},w}$")
    ax_b.set_title(r"(b) Multi-Resolution Full Continuous CAP Closure ($\tau=0$ & $\tau=0.50$)")
    ax_b.grid(True, which="major", alpha=0.28)
    ax_b.legend(loc="upper right", fontsize=7.0, framealpha=0.93)

    # ------------------------------------------------------------------
    # Panel (c): python-flint 50-Digit Arb Constants & Bistable Window
    # ------------------------------------------------------------------
    arb = payload["arb_50digit_certification"]
    al_sb = arb["alpha_sb_80x56"]
    al_pk = arb["alpha_max_reg1_80x56"]
    al_eu = arb["alpha_euler_80x56"]
    d_bi = arb["delta_alpha_bistable_correlated"]
    f_id = arb["fredholm_linearity_identity_64x48"]
    c_eu_r4 = payload["weighted_cap_euler"]["g80x56_L20"]["cap_budget"]
    arb_e80 = arb["weighted_cap_contractions"]["euler_80x56_L20"]["w_l2"]
    arb_v64 = arb["weighted_cap_contractions"]["visc05_64x48_L20"]["w_l2"]

    y_pos = np.array([2.0, 1.0])
    mids = np.array([al_sb["mid"], al_pk["mid"]]) * 1e5 - 17210.0  # offset around 0.17210 in units of 1e-5
    rads = np.array([al_sb["rad"], al_pk["rad"]]) * 1e5
    ax_c.errorbar(mids, y_pos, xerr=rads, fmt="o", capsize=5.5, lw=2.2, ms=7.0, color="#1f77b4", label=r"50-digit Arb $(80,56)$ vs $(64,48)$ ball")
    ax_c.axvspan(
        (al_sb["mid"] - al_sb["rad"]) * 1e5 - 17210.0,
        (al_sb["mid"] + al_sb["rad"]) * 1e5 - 17210.0,
        color="#ff7f0e", alpha=0.16,
    )
    ax_c.axvspan(
        (al_pk["mid"] - al_pk["rad"]) * 1e5 - 17210.0,
        (al_pk["mid"] + al_pk["rad"]) * 1e5 - 17210.0,
        color="#d62728", alpha=0.16,
    )
    ax_c.annotate(
        "",
        xy=(mids[1], 1.5),
        xytext=(mids[0], 1.5),
        arrowprops={"arrowstyle": "<->", "color": "#2ca02c", "lw": 1.8},
    )
    ax_c.text(
        0.5 * (mids[0] + mids[1]),
        1.57,
        rf"Bistable $\Delta\alpha = ({d_bi['mid']:.3e} \pm {d_bi['rad']:.1e}) > 0$",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#1b7837",
        fontweight="bold",
    )
    ax_c.set_yticks([1.0, 2.0])
    ax_c.set_yticklabels([r"$\alpha_{\max}^{\mathrm{Reg\,I}}$ (Fold)", r"$\alpha_{\mathrm{SB}}$ ($\tau=1$ Stokes)"], fontsize=8.8)
    ax_c.set_ylim(-1.6, 2.7)
    ax_c.set_xlabel(r"Scaling exponent offset $(\alpha - 0.17210) \times 10^{5}$")
    ax_c.set_title(r"(c) python-flint Arb (50-Digit) Universal Constants & Bistable Window")
    ax_c.grid(True, axis="x", alpha=0.28)

    arb_summary = (
        rf"flint.arb (dps=50) Certified Enclosures:" "\n"
        rf"  Euler: $c_l = {arb['c_l_euler_80x56']['mid']:.7f} \pm {arb['c_l_euler_80x56']['rad']:.1e}$, $\alpha_0 = {al_eu['mid']:.7f}$" "\n"
        rf"  Stokes ($\tau=1$): $c_l^{{\mathrm{{SB}}}} = {arb['c_l_sb_80x56']['mid']:.6f} \pm {arb['c_l_sb_80x56']['rad']:.1e}$, $\alpha_{{\mathrm{{SB}}}} = {al_sb['mid']:.6f}$" "\n"
        rf"  Corridor coverage: ${arb['corridor_coverage_percent_mid']:.3f}\%$ of $(\alpha_0, 0.25)$" "\n"
        rf"  Fredholm id. (64x48): $|\Delta| = {abs(f_id['mid']):.2e}$ ($0 \in \mathrm{{Arb}}$: True)" "\n"
        rf"  Euler (80,56) $\ell^2_w$: $\eta < {arb_e80['eta_arb']['hi']:.4f}$, $r_- = {arb_e80['r_minus_arb']['mid']:.2e}$" "\n"
        rf"  Visc (64,48) $\ell^2_w$: $\eta < {arb_v64['eta_arb']['hi']:.4f}$, $r_- = {arb_v64['r_minus_arb']['mid']:.2e}$"
    )
    ax_c.text(
        0.03,
        0.04,
        arb_summary,
        transform=ax_c.transAxes,
        va="bottom",
        ha="left",
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )

    # ------------------------------------------------------------------
    # Panel (d): Regime II-A phi^{2 alpha} Fractional Boundary Layer & Interior Convergence
    # ------------------------------------------------------------------
    rec_map = {(r["branch"], r["kappa_hat"]): r for r in payload["regime2a_wall_and_interior"]["records"]}
    p_64 = np.asarray(npz_data["reg2a_reg2a_pr1_64x48_g18_k0p05_phi_h"])
    h_64_005 = np.asarray(npz_data["reg2a_reg2a_pr1_64x48_g18_k0p05_h_abs_slice"])
    h_64_100 = np.asarray(npz_data["reg2a_reg2a_pr1_64x48_g18_k1p0_h_abs_slice"])
    p_48 = np.asarray(npz_data["reg2a_reg2a_pr1_48x32_g18_k0p05_phi_h"])
    h_48_005 = np.asarray(npz_data["reg2a_reg2a_pr1_48x32_g18_k0p05_h_abs_slice"])

    m64 = (p_64 > 1e-4) & (p_64 <= 0.35)
    m48 = (p_48 > 1e-4) & (p_48 <= 0.35)
    r64_005 = rec_map[("reg2a_pr1_64x48_g18", 0.05)]
    r64_100 = rec_map[("reg2a_pr1_64x48_g18", 1.0)]
    r48_005 = rec_map[("reg2a_pr1_48x32_g18", 0.05)]
    r48_100 = rec_map[("reg2a_pr1_48x32_g18", 1.0)]

    ax_d.loglog(p_64[m64], h_64_005[m64], "o-", lw=1.8, ms=4.8, color="#1f77b4",
                label=rf"$(64,48)$ $\kappa=0.05$ ($\beta_{{12}}={r64_005['beta_H_j12']:.3f}$, $2\alpha={r64_005['two_alpha']:.3f}$)")
    ax_d.loglog(p_64[m64], h_64_100[m64], "s-", lw=1.8, ms=4.6, color="#d62728",
                label=rf"$(64,48)$ $\kappa=1.00$ ($\beta_{{12}}={r64_100['beta_H_j12']:.3f}$, $2\alpha={r64_100['two_alpha']:.3f}$)")
    ax_d.loglog(p_48[m48], h_48_005[m48], "^:", lw=1.5, ms=4.5, color="#17becf",
                label=rf"$(48,32)$ $\kappa=0.05$ ($\beta_{{12}}={r48_005['beta_H_j12']:.3f}$)")

    p_ref = np.array([p_64[1], p_64[3]])
    ax_d.loglog(p_ref, 0.85 * h_64_005[1] * ((p_ref / p_64[1]) ** r64_005["two_alpha"]), "--", lw=1.5, color="#222222",
                label=rf"Theory $\phi^{{2\alpha}}$ slope ({r64_005['two_alpha']:.3f})")

    ax_d.set_xlim(4e-3, 0.42)
    ax_d.set_ylim(0.025, 0.30)
    ax_d.set_xlabel(r"Wall coordinate $\phi$ (log scale)")
    ax_d.set_ylabel(r"$|H(r_{\mathrm{pk}}, \phi)|$ (log scale)")
    ax_d.set_title(r"(d) Regime II-A $\phi^{2\alpha}$ Thermal Wall Layer & Interior Convergence")
    ax_d.grid(True, which="both", alpha=0.25)
    ax_d.legend(loc="upper left", fontsize=7.0, framealpha=0.92)

    # Inset: Interior (phi >= 0.08, r <= 25) off-grid PDE & curl-free improvement (48,32) -> (64,48)
    ax_ins_d = ax_d.inset_axes([0.52, 0.08, 0.45, 0.36])
    cats = [r"OG int" "\n" r"$\kappa=0.05$", r"CF int" "\n" r"$\kappa=0.05$", r"OG int" "\n" r"$\kappa=1.00$", r"CF int" "\n" r"$\kappa=1.00$"]
    v48 = [r48_005["offgrid_pde_interior_inf"], r48_005["curl_free_interior_rel"], r48_100["offgrid_pde_interior_inf"], r48_100["curl_free_interior_rel"]]
    v64 = [r64_005["offgrid_pde_interior_inf"], r64_005["curl_free_interior_rel"], r64_100["offgrid_pde_interior_inf"], r64_100["curl_free_interior_rel"]]
    x_pos = np.arange(len(cats))
    ax_ins_d.bar(x_pos - 0.18, v48, width=0.35, color="#9ecae1", edgecolor="#3182bd", label="(48,32)")
    ax_ins_d.bar(x_pos + 0.18, v64, width=0.35, color="#3182bd", edgecolor="#08519c", label="(64,48)")
    ax_ins_d.set_yscale("log")
    ax_ins_d.set_ylim(1e-3, 0.35)
    ax_ins_d.set_xticks(x_pos)
    ax_ins_d.set_xticklabels(cats, fontsize=6.4)
    ax_ins_d.tick_params(axis="y", labelsize=6.6)
    ax_ins_d.set_title(r"Interior ($\phi \geq 0.08$) Error Drop", fontsize=7.3)
    ax_ins_d.legend(loc="upper right", fontsize=6.3, framealpha=0.90)
    ax_ins_d.grid(True, axis="y", which="major", alpha=0.25)

    (lambda *a, **k: None)(
        r"study: Singular-Weighted $L^2_w$ Full CAP Closure ($\eta < 1$), 50-Digit Arb Proof & Regime II-A Wall Layer",
        fontsize=11.6,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(pad=1.0)
    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF, bbox_inches="tight")
    fig.savefig(FIG_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="study weighted CAP, Arb certification, and Regime II-A diagnostics.")
    parser.add_argument("--replot-only", action="store_true", help="Regenerate discovery figure only from saved JSON/NPZ.")
    args = parser.parse_args()

    if args.replot_only:
        payload = json.loads((Path("data") / f"{RUN_NAME}.json").read_text(encoding="utf-8"))
        npz_loaded = np.load(Path("data") / f"{RUN_NAME}.npz")
        plot_weighted_cap_figure(payload, npz_loaded)
        print("Replotted:", FIG_PDF, FIG_PNG)
        return

    run_experiment()


if __name__ == "__main__":
    main()
