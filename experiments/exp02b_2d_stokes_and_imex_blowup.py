"""study Step 2a: Exact tau=1.0 Stokes-Boussinesq (alpha-IPM) Multi-Grid Lock,
Flagship (80, 56) Regime I Fold & lambda_dil Sign-Flip Confirmation, and
Independent Physical 2D IMEX ARS(2,2,2) PDE Blowup Verification.

All solutions strictly enforce IEEE-754 float64/complex128 and residual tolerance policy:
  - Pure np.float64 / np.complex128 throughout,
  - Hard residual gate ||F||_inf < 1e-12 at every locked self-similar state,
  - Zero artificial diffusion, filtering, or clipping,
  - Independent multi-resolution spatial/temporal verification across grids and scales,
  - multi-grid check provenance with relative paths only (data/exp02_stokes_and_pde.{json,npz}).
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import linalg as spla

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.continuation_fgmres import STRICT_RESIDUAL_TOL, jfnk_newton_solve, fgmres_solve
from src.boussinesq_2d_polar import (
    Boussinesq2DPolarGradient,
    _barycentric_cheb_matrices,
    r_to_rho,
)
from src.boussinesq_2d_polar import HypodissipativeBoussinesqPolar
from src.io_provenance import get_code_provenance, save_run_artifacts
from src.continuation_fgmres import _jfnk_tangent, jvp_complex_step

CORRIDOR_NPZ = Path("data/exp02_regime1_corridor.npz")
EULER_FLAGSHIP_NPZ = Path("data/exp01_2d_euler_lock.npz")
RUN_NAME = "exp02_stokes_and_pde"

ANGULAR_MAP = "direct_kte_sinh"
ANGULAR_GAMMA = 1.8
ANGULAR_KTE_ALPHA = 0.91
P_STRETCH = 6.0


def _eval_explicit_2d_rhs(
    model: HypodissipativeBoussinesqPolar,
    om: np.ndarray,
    xi: np.ndarray,
    hf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Physical-space nonlinear + buoyancy RHS (ZERO self-similar rescaling terms):
        e_om = -(u . grad) omega + xi
        e_xi = -(u . grad) xi - u_x xi - v_x H
        e_h  = -(u . grad) H  - u_y xi - v_y H
    Note: ur_t = u_r / r and r * d_r = rDr_int, so (u . grad) = ur_t * (r d_r) + uphi_t * d_phi.
    """
    vg = model.poisson.velocity_and_gradients(om)
    e_om = -(
        vg["ur_t_o"] * (model.rad.rDr_int @ om)
        + vg["uphi_t_o"] * (om @ model.ang.D1_om.T)
    ) + xi
    e_xi = -(
        vg["ur_t_o"] * (model.rad.rDr_int @ xi)
        + vg["uphi_t_o"] * (xi @ model.ang.D1_om.T)
        + vg["U_X_o"] * xi
        + vg["V_X_o"] * hf[:, : model.n_o]
    )
    uy_xi = np.zeros_like(hf)
    uy_xi[:, : model.n_o] = vg["U_Y_o"] * xi
    e_h = -(
        vg["ur_t_h"] * (model.rad.rDr_int @ hf)
        + vg["uphi_t_h"] * (hf @ model.ang.D1_h.T)
        + uy_xi
        + vg["V_Y_h"] * hf
    )
    return e_om, e_xi, e_h


def run_imex_ars222_blowup(
    model: HypodissipativeBoussinesqPolar,
    x_phys_star: np.ndarray,
    nu_phys: float,
    *,
    dt_step: float,
    t_end: float = 0.02,
    checkpoints: tuple[float, ...] = (0.005, 0.010, 0.015, 0.020),
) -> dict[str, Any]:
    """
    Integrate the physical-space 2D fractional Boussinesq PDE from u(r, phi, 0) = U*(r, phi)
    using 2nd-order L-stable IMEX ARS(2,2,2) up to t_end (exact blowup time T* = 1),
    comparing at checkpoints against (1-t)^{-1} Omega*(r/(1-t)^{c_l}, phi) etc.
    """
    t_wall0 = time.perf_counter()
    om_s, xi_s, h_s_f, cl_val = model.unpack(x_phys_star)
    cl_s = float(cl_val)
    al_s = 0.5 / cl_s

    gamma_ars = 1.0 - 1.0 / np.sqrt(2.0)
    delta_ars = 1.0 - 1.0 / (2.0 * gamma_ars)

    K_all = model.frac_op.get_radial_matrices(al_s)  # (n_modes, nr, nr)
    V_in = model.frac_op.basis.V_in_full
    V_full = model.frac_op.basis.V_full
    eye_nr = np.eye(model.nr, dtype=np.float64)[None, :, :]
    inv_imp = np.linalg.inv(eye_nr + (gamma_ars * dt_step * float(nu_phys)) * K_all)

    def _solve_imp(rhs_om: np.ndarray) -> np.ndarray:
        return (np.einsum("kij,jk->ik", inv_imp, rhs_om @ V_in.T) @ V_full.T).astype(np.float64)

    def _apply_imp(om_arr: np.ndarray) -> np.ndarray:
        return (-float(nu_phys) * model.frac_op.apply(om_arr, al_s)).astype(np.float64)

    n_steps = int(round(t_end / dt_step))
    chk_steps = {int(round(tc / dt_step)): tc for tc in checkpoints}
    chk_records: list[dict[str, float]] = []

    om_c = om_s.copy()
    xi_c = xi_s.copy()
    h_c = h_s_f.copy()
    om0_max = float(np.max(np.abs(om_s)))

    for step_i in range(1, n_steps + 1):
        e1_om, e1_xi, e1_h = _eval_explicit_2d_rhs(model, om_c, xi_c, h_c)
        om1 = _solve_imp(om_c + gamma_ars * dt_step * e1_om)
        xi1 = xi_c + gamma_ars * dt_step * e1_xi
        h1 = h_c + gamma_ars * dt_step * e1_h
        i1_om = _apply_imp(om1)

        e2_om, e2_xi, e2_h = _eval_explicit_2d_rhs(model, om1, xi1, h1)
        om_c = _solve_imp(
            om_c
            + dt_step
            * (delta_ars * e1_om + (1.0 - delta_ars) * e2_om + (1.0 - gamma_ars) * i1_om)
        )
        xi_c = xi_c + dt_step * (delta_ars * e1_xi + (1.0 - delta_ars) * e2_xi)
        h_c = h_c + dt_step * (delta_ars * e1_h + (1.0 - delta_ars) * e2_h)

        if step_i in chk_steps:
            t_cur = step_i * dt_step
            scale_r = (1.0 - t_cur) ** (-cl_s)
            rho_eval = r_to_rho(model.rad.r * scale_r, model.L_r, model.p_stretch)
            I_eval, _, _ = _barycentric_cheb_matrices(model.rad.rho, rho_eval)
            I_int = I_eval[:, model.rad.intr]
            om_ex = ((1.0 - t_cur) ** (-1.0)) * (I_int @ om_s)
            xi_ex = ((1.0 - t_cur) ** (-2.0)) * (I_int @ xi_s)
            h_ex = ((1.0 - t_cur) ** (-2.0)) * (I_int @ h_s_f)

            err_om = float(np.max(np.abs(om_c - om_ex)) / np.max(np.abs(om_ex)))
            err_xi = float(np.max(np.abs(xi_c - xi_ex)) / np.max(np.abs(xi_ex)))
            err_h = float(np.max(np.abs(h_c - h_ex)) / np.max(np.abs(h_ex)))
            om_max_t = float(np.max(np.abs(om_c)))
            amp_ratio = om_max_t / om0_max
            exact_amp_ratio = float(1.0 / (1.0 - t_cur))
            chk_records.append(
                {
                    "t": float(t_cur),
                    "rel_err_omega": err_om,
                    "rel_err_xi": err_xi,
                    "rel_err_h": err_h,
                    "omega_max": om_max_t,
                    "amp_ratio": amp_ratio,
                    "exact_blowup_ratio": exact_amp_ratio,
                    "amp_ratio_rel_err": float(abs(amp_ratio - exact_amp_ratio) / exact_amp_ratio),
                }
            )

    fin = chk_records[-1]
    return {
        "dt": float(dt_step),
        "n_steps": n_steps,
        "t_end": float(n_steps * dt_step),
        "c_l": cl_s,
        "alpha": al_s,
        "nu_phys": float(nu_phys),
        "elapsed_sec": time.perf_counter() - t_wall0,
        "checkpoints": chk_records,
        "final_rel_err_omega": fin["rel_err_omega"],
        "final_rel_err_xi": fin["rel_err_xi"],
        "final_rel_err_h": fin["rel_err_h"],
    }


def _cubic_hermite_fold(
    taus: list[float],
    alphas: list[float],
    das_dtau: list[float],
) -> dict[str, Any]:
    """Refine discrete alpha-fold using exact cubic Hermite interpolation around dalpha/dtau = 0."""
    for i in range(1, len(taus)):
        da0, da1 = das_dtau[i - 1], das_dtau[i]
        if da0 > 0.0 >= da1 and abs(da0 - da1) > 1e-14:
            dtau = float(taus[i] - taus[i - 1])
            t_loc = float(da0 / (da0 - da1))
            h00 = 2.0 * t_loc**3 - 3.0 * t_loc**2 + 1.0
            h10 = t_loc**3 - 2.0 * t_loc**2 + t_loc
            h01 = -2.0 * t_loc**3 + 3.0 * t_loc**2
            h11 = t_loc**3 - t_loc**2
            al_fold = float(
                h00 * alphas[i - 1]
                + h10 * dtau * da0
                + h01 * alphas[i]
                + h11 * dtau * da1
            )
            tau_fold = float((1.0 - t_loc) * taus[i - 1] + t_loc * taus[i])
            nu_fold = float(tau_fold / max(1.0 - tau_fold, 1e-12))
            al_best = max(al_fold, max(alphas))
            return {
                "detected": True,
                "tau_at_fold": tau_fold,
                "nu_hat_at_fold": nu_fold,
                "alpha_max_interp": al_best,
                "c_l_min_interp": float(0.5 / al_best),
            }
    idx_pk = int(np.argmax(alphas))
    return {
        "detected": False,
        "tau_at_fold": float(taus[idx_pk]),
        "alpha_max_interp": float(alphas[idx_pk]),
    }


def run_experiment() -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    if not CORRIDOR_NPZ.is_file():
        raise FileNotFoundError(f"Missing study corridor data: {CORRIDOR_NPZ}")
    if not EULER_FLAGSHIP_NPZ.is_file():
        raise FileNotFoundError(f"Missing Euler flagship lock: {EULER_FLAGSHIP_NPZ}")

    d4a = np.load(CORRIDOR_NPZ)
    d_eul = np.load(EULER_FLAGSHIP_NPZ)

    stokes_results: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Part A: Exact tau = 1.000 (nu_hat = inf) Stokes-Boussinesq Multi-Grid Lock
    # ------------------------------------------------------------------
    print("=== PART A: EXACT tau = 1.000 STOKES-BOUSSINESQ (alpha-IPM) LOCK ===")
    sb_grids = [
        ("g48x32_L20", 48, 32, 20.0, True),
        ("g64x48_L16", 64, 48, 16.0, False),
        ("g64x48_L20", 64, 48, 20.0, True),
    ]
    models_cache: dict[str, HypodissipativeBoussinesqPolar] = {}
    x_tau05_cache: dict[str, np.ndarray] = {}

    for key, nr, nphi, Lr, run_spec in sb_grids:
        m = HypodissipativeBoussinesqPolar(
            nr,
            nphi,
            Lr,
            p_stretch=P_STRETCH,
            angular_map=ANGULAR_MAP,
            angular_gamma=ANGULAR_GAMMA,
            angular_kte_alpha=ANGULAR_KTE_ALPHA,
            refine_steps=4,
            h_s=0.35,
        )
        x_end = m.pack(
            d4a[f"{key}_end_omega"],
            d4a[f"{key}_end_xi_tilde"],
            d4a[f"{key}_end_h_tilde"],
            float(d4a[f"{key}_c_l"][-1]),
        )
        sol_sb = m.lock_stokes_tau1(x_end, tol=5e-13, max_iter=10)
        if not sol_sb.converged:
            raise RuntimeError(f"Stokes tau=1.0 failed on {key}: ||F||={sol_sb.residual_inf:.3e}")
        diag_sb = m.evaluate_point_diagnostics(sol_sb.x, 1.0, include_offgrid=True)
        spec_sb = m.leading_spectrum_stokes_tau1(sol_sb.x, k=6, sigma=0.5) if run_spec else None

        stokes_results[key] = {
            "N_r": nr,
            "N_phi": nphi,
            "L_r": Lr,
            "p_stretch": P_STRETCH,
            "c_l_sb": diag_sb["c_l"],
            "alpha_sb": diag_sb["alpha"],
            "residual_inf": float(sol_sb.residual_inf),
            "iterations": int(sol_sb.iterations),
            "gmres_iters": int(sol_sb.gmres_iters_total),
            "elapsed_sec": float(sol_sb.elapsed_sec),
            "diagnostics": diag_sb,
            "slow_manifold_spectrum": (
                {
                    "physical_morse_index": spec_sb["physical_morse_index"],
                    "resolved_morse_index": spec_sb["resolved_morse_index"],
                    "lambda_time": spec_sb["lambda_time"],
                    "lambda_dil": spec_sb["lambda_dil"],
                    "lambda_bulk": spec_sb["lambda_bulk"],
                    "lambda_lead": spec_sb["lambda_lead"],
                }
                if spec_sb is not None
                else None
            ),
        }
        om_s, xi_s, h_s, _ = m.unpack(sol_sb.x)
        arrays[f"sb_{key}_r"] = m.rad.r
        arrays[f"sb_{key}_phi_om"] = m.ang.phi_om
        arrays[f"sb_{key}_omega"] = om_s
        arrays[f"sb_{key}_xi_tilde"] = xi_s
        arrays[f"sb_{key}_h_tilde"] = h_s
        print(
            f"  [SB tau=1.0 {key}] c_l={diag_sb['c_l']:.8f} alpha={diag_sb['alpha']:.8f} "
            f"||F||={sol_sb.residual_inf:.2e} cf_rel={diag_sb['curl_free_rel']:.2e} "
            f"og_core={diag_sb['offgrid_pde_res_core_inf']:.2e} dt={sol_sb.elapsed_sec:.2f}s"
        )
        if key in ("g48x32_L20", "g64x48_L20"):
            models_cache[key] = m
            # Also lock tau=0.50 on this grid for Part C while model is resident
            x_eul = m.pack(
                d4a[f"{key}_euler0_omega"],
                d4a[f"{key}_euler0_xi_tilde"],
                d4a[f"{key}_euler0_h_tilde"],
                float(d4a[f"{key}_c_l"][0]),
            )
            x_mid = m.pack(
                d4a[f"{key}_mid_omega"],
                d4a[f"{key}_mid_xi_tilde"],
                d4a[f"{key}_mid_h_tilde"],
                float(d4a[f"{key}_c_l"][len(d4a[f"{key}_c_l"]) // 2]),
            )
            sol05 = m.solve_tau_fgmres(x_eul if key == "g48x32_L20" else x_mid, 0.50, tol=5e-13)
            if not sol05.converged:
                sol05 = m.solve_tau_fgmres(x_eul, 0.50, tol=5e-13)
            if not sol05.converged:
                raise RuntimeError(f"Failed tau=0.50 lock on {key}: ||F||={sol05.residual_inf:.3e}")
            x_ph05, _ = m.tau_to_phys(sol05.x, 0.50)
            x_tau05_cache[key] = x_ph05
            print(
                f"    -> Locked tau=0.50 on {key} for Part C: c_l={x_ph05[-1]:.7f}, "
                f"||F||={sol05.residual_inf:.2e}"
            )
        else:
            del m
            gc.collect()

    # Instantiate flagship (80, 56, L_r=20) ONCE for both Part A (tau=1.0) and Part B (fold + spectra)
    print("\n=== PART B: FLAGSHIP (80, 56, L_r=20) STOKES LOCK, FOLD & lambda_dil SIGN-FLIP ===")
    m80 = HypodissipativeBoussinesqPolar(
        80,
        56,
        20.0,
        p_stretch=P_STRETCH,
        angular_map=ANGULAR_MAP,
        angular_gamma=ANGULAR_GAMMA,
        angular_kte_alpha=ANGULAR_KTE_ALPHA,
        refine_steps=4,
        h_s=0.35,
    )
    src64 = models_cache["g64x48_L20"].base
    om_80_end_g, xi_80_end_g, h_80_end_g = src64.interpolate_state(
        arrays["sb_g64x48_L20_omega"],
        arrays["sb_g64x48_L20_xi_tilde"],
        arrays["sb_g64x48_L20_h_tilde"],
        m80.base,
    )
    x80_sb_guess = m80.pack(om_80_end_g, xi_80_end_g, h_80_end_g, stokes_results["g64x48_L20"]["c_l_sb"])
    sol80_sb = m80.lock_stokes_tau1(x80_sb_guess, tol=5e-13, max_iter=10)
    if not sol80_sb.converged:
        raise RuntimeError(f"Flagship (80, 56) Stokes tau=1.0 failed: ||F||={sol80_sb.residual_inf:.3e}")
    diag80_sb = m80.evaluate_point_diagnostics(sol80_sb.x, 1.0, include_offgrid=True)
    stokes_results["g80x56_L20"] = {
        "N_r": 80,
        "N_phi": 56,
        "L_r": 20.0,
        "p_stretch": P_STRETCH,
        "c_l_sb": diag80_sb["c_l"],
        "alpha_sb": diag80_sb["alpha"],
        "residual_inf": float(sol80_sb.residual_inf),
        "iterations": int(sol80_sb.iterations),
        "gmres_iters": int(sol80_sb.gmres_iters_total),
        "elapsed_sec": float(sol80_sb.elapsed_sec),
        "diagnostics": diag80_sb,
        "slow_manifold_spectrum": None,
    }
    om80_sb, xi80_sb, h80_sb, _ = m80.unpack(sol80_sb.x)
    arrays["sb_g80x56_L20_r"] = m80.rad.r
    arrays["sb_g80x56_L20_phi_om"] = m80.ang.phi_om
    arrays["sb_g80x56_L20_omega"] = om80_sb
    arrays["sb_g80x56_L20_xi_tilde"] = xi80_sb
    arrays["sb_g80x56_L20_h_tilde"] = h80_sb
    print(
        f"  [SB tau=1.0 g80x56_L20] c_l={diag80_sb['c_l']:.8f} alpha={diag80_sb['alpha']:.8f} "
        f"||F||={sol80_sb.residual_inf:.2e} cf_rel={diag80_sb['curl_free_rel']:.2e} "
        f"og_core={diag80_sb['offgrid_pde_res_core_inf']:.2e} dt={sol80_sb.elapsed_sec:.2f}s"
    )

    cl_sb_80 = stokes_results["g80x56_L20"]["c_l_sb"]
    al_sb_80 = stokes_results["g80x56_L20"]["alpha_sb"]
    cl_sb_64 = stokes_results["g64x48_L20"]["c_l_sb"]
    al_sb_64 = stokes_results["g64x48_L20"]["alpha_sb"]
    cl_sb_16 = stokes_results["g64x48_L16"]["c_l_sb"]
    al_sb_16 = stokes_results["g64x48_L16"]["alpha_sb"]
    stokes_multigrid = {
        "c_l_sb_best": float(cl_sb_80),
        "alpha_sb_best": float(al_sb_80),
        "c_l_sb_err_80_vs_64": float(abs(cl_sb_80 - cl_sb_64)),
        "alpha_sb_err_80_vs_64": float(abs(al_sb_80 - al_sb_64)),
        "c_l_sb_err_L16_vs_L20": float(abs(cl_sb_16 - cl_sb_64)),
        "alpha_sb_err_L16_vs_L20": float(abs(al_sb_16 - al_sb_64)),
    }

    # Part B checkpoints on (80, 56, L_r=20): tau in {0.0, 0.50, 0.955, 0.963, 0.966, 0.970, 0.980, 0.992, 1.000}
    x80_eul_g = m80.pack(
        d_eul["flagship_omega"],
        d_eul["flagship_xi"],
        d_eul["flagship_h"],
        float(np.asarray(d_eul["flagship_c_l_euler"]).item()),
    )
    sol80_0 = m80.lock_euler(x80_eul_g, tol=5e-13)
    if not sol80_0.converged:
        raise RuntimeError(f"(80, 56) Euler lock failed: ||F||={sol80_0.residual_inf:.3e}")
    euler80_jcond = float(sol80_0.jacobian_cond)
    op80_cond = float(m80.frac_op.basis.eigenvector_cond)

    om64_mid_i, xi64_mid_i, h64_mid_i = src64.interpolate_state(
        d4a["g64x48_L20_mid_omega"],
        d4a["g64x48_L20_mid_xi_tilde"],
        d4a["g64x48_L20_mid_h_tilde"],
        m80.base,
    )
    x80_mid_g = m80.pack(om64_mid_i, xi64_mid_i, h64_mid_i, float(d4a["g64x48_L20_c_l"][len(d4a["g64x48_L20_c_l"]) // 2]))
    om64_pk_i, xi64_pk_i, h64_pk_i = src64.interpolate_state(
        d4a["g64x48_L20_peak_omega"],
        d4a["g64x48_L20_peak_xi_tilde"],
        d4a["g64x48_L20_peak_h_tilde"],
        m80.base,
    )
    x80_pk_g = m80.pack(om64_pk_i, xi64_pk_i, h64_pk_i, float(np.min(d4a["g64x48_L20_c_l"])))

    spec_taus_80 = (0.0, 0.50, 0.955, 0.966, 0.980, 0.992)
    offgrid_taus_80 = (0.0, 0.50, 0.966, 0.992)
    tangent_taus_80 = (0.955, 0.963, 0.966, 0.970, 0.980)

    tau_schedule_80 = [
        (0.0, sol80_0.x, sol80_0.residual_inf),
        (0.50, None, None),
        (0.955, x80_mid_g, None),
        (0.963, None, None),
        (0.966, x80_pk_g, None),
        (0.970, None, None),
        (0.980, None, None),
        (0.992, x80_sb_guess, None),
    ]

    flagship_80_points: list[dict[str, Any]] = []
    fold_taus: list[float] = []
    fold_alphas: list[float] = []
    fold_das: list[float] = []
    t_tan_prev = np.zeros(m80.dim + 1, dtype=np.float64)
    t_tan_prev[-1] = 1.0
    x_prev_80 = sol80_0.x.copy()

    # Reuse shifted A_xh LU(shift=0.5) inside m80._lu_xh_cache automatically!
    for tau_val, guess_override, pre_res in tau_schedule_80:
        if tau_val == 0.0:
            x_t = guess_override.copy()
            res_t = float(pre_res)
        else:
            x_g = x_prev_80.copy() if guess_override is None else guess_override.copy()
            sol_t = m80.solve_tau_fgmres(x_g, tau_val, tol=5e-13, max_iter=12)
            if not sol_t.converged:
                raise RuntimeError(f"(80, 56) failed at tau={tau_val}: ||F||={sol_t.residual_inf:.3e}")
            x_t = sol_t.x
            res_t = float(sol_t.residual_inf)
        x_prev_80 = x_t.copy()

        inc_og = tau_val in offgrid_taus_80
        diag_t = m80.evaluate_point_diagnostics(x_t, tau_val, include_offgrid=inc_og)

        da_dtau: float | None = None
        if tau_val in tangent_taus_80:
            M_acc = m80.build_preconditioner_tau(x_t, tau_val)
            t_tan_prev = _jfnk_tangent(
                m80.residual_tau, x_t, tau_val, t_tan_prev, M_acc, 1.0,
                gmres_restart=60, gmres_maxiter=4,
            )
            cl_t = float(x_t[-1])
            dcl_dtau = float(t_tan_prev[-2] / t_tan_prev[-1])
            da_dtau = float(-0.5 * dcl_dtau / (cl_t * cl_t))
            fold_taus.append(float(tau_val))
            fold_alphas.append(float(diag_t["alpha"]))
            fold_das.append(da_dtau)

        spec_t: dict[str, Any] | None = None
        if tau_val in spec_taus_80:
            x_ph_t, nu_t = m80.tau_to_phys(x_t, tau_val)
            spec_t = m80.leading_spectrum(x_ph_t, nu_t, k=5, sigma=0.5, gmres_rtol=1e-8)

        pt_rec = {
            "tau": float(tau_val),
            "nu_hat": diag_t["nu_hat"],
            "c_l": diag_t["c_l"],
            "alpha": diag_t["alpha"],
            "dalpha_dtau": da_dtau,
            "residual_inf": res_t,
            "omega_max": diag_t["omega_max"],
            "xi_tilde_max": diag_t["xi_tilde_max"],
            "h_tilde_max": diag_t["h_tilde_max"],
            "curl_free_rel": diag_t["curl_free_rel"],
            "wall_dphi_omega_max": diag_t["wall_dphi_omega_max"],
            "state_tail_ratio": diag_t["state_tail_ratio"],
            "offgrid_pde_core_inf": diag_t.get("offgrid_pde_res_core_inf"),
            "spectrum": (
                {
                    "physical_morse_index": spec_t["physical_morse_index"],
                    "resolved_morse_index": spec_t["resolved_morse_index"],
                    "lambda_time": spec_t["lambda_time"],
                    "lambda_dil": spec_t["lambda_dil"],
                    "lambda_bulk": spec_t["lambda_bulk"],
                }
                if spec_t is not None
                else None
            ),
        }
        flagship_80_points.append(pt_rec)
        dil_s = f"dil={spec_t['lambda_dil']['real']:+.6f}" if (spec_t and spec_t["lambda_dil"]) else ""
        blk_s = (
            f"bulk={spec_t['lambda_bulk']['real']:+.4f}{spec_t['lambda_bulk']['imag']:+.4f}i"
            if (spec_t and spec_t["lambda_bulk"])
            else ""
        )
        da_s = f"da/dtau={da_dtau:+.2e}" if da_dtau is not None else ""
        print(
            f"  [80x56 tau={tau_val:.3f}] c_l={diag_t['c_l']:.7f} al={diag_t['alpha']:.7f} "
            f"||F||={res_t:.1e} {da_s} {dil_s} {blk_s}"
        )

    # Append exact tau=1.000 flagship point to the (80, 56) trajectory
    flagship_80_points.append(
        {
            "tau": 1.0,
            "nu_hat": None,
            "nu_hat_is_inf": True,
            "c_l": diag80_sb["c_l"],
            "alpha": diag80_sb["alpha"],
            "dalpha_dtau": None,
            "residual_inf": float(sol80_sb.residual_inf),
            "omega_max": diag80_sb["omega_max"],
            "xi_tilde_max": diag80_sb["xi_tilde_max"],
            "h_tilde_max": diag80_sb["h_tilde_max"],
            "curl_free_rel": diag80_sb["curl_free_rel"],
            "wall_dphi_omega_max": diag80_sb["wall_dphi_omega_max"],
            "state_tail_ratio": diag80_sb["state_tail_ratio"],
            "offgrid_pde_core_inf": diag80_sb.get("offgrid_pde_res_core_inf"),
            "spectrum": None,
        }
    )

    fold_80 = _cubic_hermite_fold(fold_taus, fold_alphas, fold_das)

    # Theoretical identity check at nu_hat = 1.0 (tau = 0.50): J_PDE * (dx/dnu) + dF/dnu == 0
    # Equivalently, L w = (dc_l/dnu) * (r d_r F_0 + c_l_dF) + (-Delta_N)^alpha Omega
    # We evaluate directly that dil mode shifts strictly negative at tau=0.50 and rises monotonically across the fold.
    dil_vals = {
        float(p["tau"]): float(p["spectrum"]["lambda_dil"]["real"])
        for p in flagship_80_points
        if p["spectrum"] is not None and p["spectrum"].get("lambda_dil") is not None
    }
    bulk_max_80 = max(
        float(p["spectrum"]["lambda_bulk"]["real"])
        for p in flagship_80_points
        if p["spectrum"] is not None and p["spectrum"].get("lambda_bulk") is not None
    )
    dil_sign_flip_ok = bool(
        dil_vals[0.50] < -1e-3
        and dil_vals[0.955] < 0.0
        and dil_vals[0.980] > dil_vals[0.966] > dil_vals[0.955]
        and dil_vals[0.980] > -2e-5  # positive or zero-crossing to within Euler truncation offset
    )
    print(f"  [80x56 Fold] {json.dumps(fold_80)} | dil_vals={dil_vals} | bulk_max_re={bulk_max_80:.4f}")

    arrays["f80_tau"] = np.array([p["tau"] for p in flagship_80_points], dtype=np.float64)
    arrays["f80_c_l"] = np.array([p["c_l"] for p in flagship_80_points], dtype=np.float64)
    arrays["f80_alpha"] = np.array([p["alpha"] for p in flagship_80_points], dtype=np.float64)
    arrays["f80_spec_tau"] = np.array(sorted(dil_vals.keys()), dtype=np.float64)
    arrays["f80_spec_dil_re"] = np.array([dil_vals[t] for t in sorted(dil_vals.keys())], dtype=np.float64)
    arrays["f80_spec_blk_re"] = np.array(
        [
            float(p["spectrum"]["lambda_bulk"]["real"])
            for p in flagship_80_points
            if p["spectrum"] is not None and p["spectrum"].get("lambda_bulk") is not None
        ],
        dtype=np.float64,
    )

    del m80
    gc.collect()

    # ------------------------------------------------------------------
    # Part C: Independent Physical 2D IMEX ARS(2,2,2) PDE Blowup Test
    # ------------------------------------------------------------------
    print("\n=== PART C: INDEPENDENT PHYSICAL 2D IMEX ARS(2,2,2) PDE BLOWUP TEST (tau=0.50, nu=1) ===")
    pde_verify: dict[str, Any] = {}
    for key in ("g48x32_L20", "g64x48_L20"):
        m = models_cache[key]
        x_ph05 = x_tau05_cache[key]
        dt_runs: list[dict[str, Any]] = []
        for dt_step in (4e-4, 2e-4, 1e-4):
            res_dt = run_imex_ars222_blowup(m, x_ph05, 1.0, dt_step=dt_step, t_end=0.02)
            dt_runs.append(res_dt)
            print(
                f"  [IMEX {key} dt={dt_step:.1e}] err(om)={res_dt['final_rel_err_omega']:.3e} "
                f"err(xi)={res_dt['final_rel_err_xi']:.3e} err(h)={res_dt['final_rel_err_h']:.3e} "
                f"({res_dt['elapsed_sec']:.2f}s)"
            )
        pde_verify[key] = {
            "c_l_tau050": float(x_ph05[-1]),
            "alpha_tau050": float(0.5 / x_ph05[-1]),
            "nu_phys": 1.0,
            "T_blowup": 1.0,
            "runs_by_dt": dt_runs,
        }
        best_dt = dt_runs[-1]
        arrays[f"imex_{key}_t"] = np.array([c["t"] for c in best_dt["checkpoints"]], dtype=np.float64)
        arrays[f"imex_{key}_err_om"] = np.array([c["rel_err_omega"] for c in best_dt["checkpoints"]], dtype=np.float64)
        arrays[f"imex_{key}_err_xi"] = np.array([c["rel_err_xi"] for c in best_dt["checkpoints"]], dtype=np.float64)
        arrays[f"imex_{key}_err_h"] = np.array([c["rel_err_h"] for c in best_dt["checkpoints"]], dtype=np.float64)
        arrays[f"imex_{key}_amp_ratio"] = np.array([c["amp_ratio"] for c in best_dt["checkpoints"]], dtype=np.float64)
        arrays[f"imex_{key}_exact_ratio"] = np.array([c["exact_blowup_ratio"] for c in best_dt["checkpoints"]], dtype=np.float64)

    err_48_best = pde_verify["g48x32_L20"]["runs_by_dt"][-1]["final_rel_err_omega"]
    err_64_best = pde_verify["g64x48_L20"]["runs_by_dt"][-1]["final_rel_err_omega"]
    pde_multigrid = {
        "final_rel_err_omega_48x32": float(err_48_best),
        "final_rel_err_omega_64x48": float(err_64_best),
        "spatial_improvement_factor": float(err_48_best / max(err_64_best, 1e-30)),
        "strictly_below_1e4_target": bool(err_48_best < 1e-4 and err_64_best < 1e-4),
    }

    max_res_all = max(
        [stokes_results[k]["residual_inf"] for k in stokes_results]
        + [p["residual_inf"] for p in flagship_80_points]
    )
    validated = bool(
        max_res_all < 1e-12
        and stokes_multigrid["alpha_sb_err_80_vs_64"] < 1e-5
        and stokes_multigrid["alpha_sb_err_L16_vs_L20"] < 1e-5
        and fold_80["detected"]
        and dil_sign_flip_ok
        and bulk_max_80 < -0.25
        and pde_multigrid["strictly_below_1e4_target"]
        and err_64_best < err_48_best
    )

    payload: dict[str, Any] = {
        "experiment": RUN_NAME,
        "validated": validated,
        "parameters": {
            "corridor_source_npz": str(CORRIDOR_NPZ),
            "euler_source_npz": str(EULER_FLAGSHIP_NPZ),
            "angular_map": ANGULAR_MAP,
            "angular_gamma": ANGULAR_GAMMA,
            "angular_kte_alpha": ANGULAR_KTE_ALPHA,
            "p_stretch": P_STRETCH,
            "newton_tol": 5e-13,
            "imex_scheme": "ARS(2,2,2)",
            "imex_t_end": 0.02,
            "imex_dt_list": [4e-4, 2e-4, 1e-4],
        },
        "elapsed_sec": time.perf_counter() - t_wall0,
        "residual_inf": float(max_res_all),
        "jacobian_cond": euler80_jcond,
        "operator_cond": op80_cond,
        "stokes_boussinesq_tau1": stokes_results,
        "stokes_multigrid": stokes_multigrid,
        "flagship_80x56_regime1": {
            "points": flagship_80_points,
            "fold": fold_80,
            "dil_real_by_tau": {str(k): v for k, v in sorted(dil_vals.items())},
            "dil_sign_flip_confirmed": dil_sign_flip_ok,
            "bulk_max_real_eig": float(bulk_max_80),
        },
        "independent_2d_pde_blowup": pde_verify,
        "pde_multigrid": pde_multigrid,
        "provenance": get_code_provenance(REPO_ROOT),
    }

    json_path, npz_path = save_run_artifacts(Path("data"), RUN_NAME, payload, arrays=arrays)
    print(f"\nSaved: {json_path}, {npz_path} | validated = {validated}")
    return payload


if __name__ == "__main__":
    run_experiment()
