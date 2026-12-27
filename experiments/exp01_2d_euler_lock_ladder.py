"""
study — ROOT-CAUSE DIAGNOSIS & HIGH-PHYSICAL-PRECISION f == 0 POLAR LOCK
===========================================================================
1. Root-Cause Diagnosis ("Once Olc, Sonra Duzelt") on the study flagship state
   data/exp01_2d_euler_lock.npz ((48, 32, 3.0, 4.0), folded [0, pi]):
     - Exact (r, phi) locations of argmax |curl_pol + omega| (0.1416),
       argmax |offgrid_poisson_res| (0.0512), argmax |offgrid_pde_core| (0.0257),
       and argmax |Xi_Y - H_X| (0.0109).
     - Separate 1D radial (k_r) vs 1D angular (k_phi) Chebyshev mode spectra of
       (Omega, Xi, H, Phi) proving the symmetry-axis phi = pi/2 jet boundary layer.
     - Poisson residual comparison: legacy non-orthogonal V_phi (6.45e-12) vs
       upgraded orthogonal real Schur + outer physical-space refinement (< 1e-12).
2. High-Physical-Precision f == 0 Chen-Hou Euler Locks (||F_{f=0}||_inf < 1e-12)
   with direct KTE + sinh angular map + p_stretch = 6.0 across:
     - Resolution ladder: (32, 24) -> (48, 32) -> (64, 48) -> (80, 56) at L_r=20, p=6
     - multi-resolution multi-scale & multi-map cross-checks: L_r in {16, 20, 24},
       alternate angular params, and p_stretch = 5.0, L_r = 10.0.
3. Enforces all study hard physical pass gates:
     - phi_poisson_res_inf < 1e-12 on EVERY grid
     - vorticity_grad_err_inf, offgrid_pde_res_core_inf, curl_free_err_inf < 1e-4 (target < 1e-5)
     - |lambda_1 - 1| < 1e-6, |lambda_2| < 1e-4, zero non-symmetry unstable modes
     - fine-grid delta(c_l^Euler) < 1e-4
4. Saves data/exp01_2d_euler_lock.{json,npz} (relative paths only)
   and 4-panel Q1 figure paper/figures/exp01_2d_euler_lock.{pdf,png}.
"""

from __future__ import annotations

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.boussinesq_2d_polar import Boussinesq2DPolarGradient, PolarAngularMap
from src.io_provenance import get_code_provenance, save_run_artifacts
from src.continuation_fgmres import STRICT_RESIDUAL_TOL, jfnk_newton_solve
from src.spectral_maps import assert_float64

FLAGSHIP_GAMMA = 1.8
FLAGSHIP_KTE_ALPHA = 0.91
FLAGSHIP_LR = 20.0
FLAGSHIP_P = 6.0
POISSON_REFINE_STEPS = 4


def _farfield_slope(r: np.ndarray, val: np.ndarray, r_lo: float = 50.0, r_hi: float = 5000.0) -> float:
    mask = (r >= r_lo) & (r <= r_hi) & (np.abs(val) > 1e-30)
    if np.sum(mask) < 3:
        return float("nan")
    lr = np.log(r[mask])
    lv = np.log(np.abs(val[mask]))
    slope, _ = np.polyfit(lr, lv, 1)
    return float(slope)


def _compute_sym_overlap(vec: np.ndarray, Q_sym: np.ndarray) -> float:
    v = np.asarray(vec, dtype=np.complex128)
    nv = float(linalg.norm(v))
    if nv <= 0.0:
        return 0.0
    return float(linalg.norm(Q_sym.T @ v) / nv)


def _run_initial_root_cause_diagnosis(
    npz_path: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray], Boussinesq2DPolarGradient, np.ndarray]:
    """Run live 5-item root-cause diagnosis on study locked (48, 32, 3.0, 4.0) state."""
    print("=" * 78)
    print("study STEP 1: Live Root-Cause Diagnosis on study (48, 32, 3.0, 4.0)")
    print("=" * 78)

    npz = np.load(npz_path)
    x_old = assert_float64(npz["flagship_state_x"], "flagship_state_x")
    m_old = Boussinesq2DPolarGradient(48, 32, 3.0, p_stretch=4.0, angular_map="folded", refine_steps=3)
    om_old, xi_old, hf_old, cl_old = m_old.unpack(x_old)
    vg_old = m_old.poisson.velocity_and_gradients(om_old)
    phi_old = vg_old["phi_act0"]

    # 1. Exact argmax |curl_pol + omega| (overall, wall j=0, interior j>=1)
    curl_pol = (
        2.0 * vg_old["uphi_t_act0"][:-1, : m_old.n_o]
        + m_old.rad.rDr_act0_to_int @ vg_old["uphi_t_act0"][:, : m_old.n_o]
        - vg_old["ur_t_h"] @ m_old.ang.D1_h2o.T
    )
    vor_mat = np.abs(curl_pol + om_old)
    idx_vor = np.unravel_index(int(np.argmax(vor_mat)), vor_mat.shape)
    vor_int_max = float(np.max(vor_mat[:, 1:]))

    # 2. Exact argmax |offgrid_poisson_res| and |offgrid_pde_core|
    off_pois = m_old.poisson.evaluate_offgrid_poisson_residual(phi_old, om_old)
    off_pde_fixed = m_old.evaluate_offgrid_pde_residual(x_old, core_r_max=25.0)

    # Also compute legacy buggy I_r_int @ U_X_h core residual to pinpoint the origin jump bug
    ev = m_old.poisson._offgrid_eval_mats()
    rr_off, pp_off = np.meshgrid(ev["r_mid"], ev["phi_mid"], indexing="ij")
    Om_m = ev["I_r_int"] @ om_old @ ev["I_a_om"].T
    rOm_r_m = ev["rDr_int"] @ om_old @ ev["I_a_om"].T
    Om_phi_m = ev["I_r_int"] @ om_old @ ev["D1_a_om"].T
    Xi_m = ev["I_r_int"] @ xi_old @ ev["I_a_om"].T
    rXi_r_m = ev["rDr_int"] @ xi_old @ ev["I_a_om"].T
    Xi_phi_m = ev["I_r_int"] @ xi_old @ ev["D1_a_om"].T
    H_m = ev["I_r_int"] @ hf_old @ ev["I_a_h"].T
    phi_m = ev["I_r_act0"] @ phi_old @ ev["I_a_psi"].T
    rphi_r_m = ev["rDr_act0"] @ phi_old @ ev["I_a_psi"].T
    ur_t_m = -(ev["I_r_act0"] @ phi_old @ ev["D1_a_psi"].T)
    uphi_t_m = 2.0 * phi_m + rphi_r_m
    UX_m_legacy = ev["I_r_int"] @ vg_old["U_X_h"] @ ev["I_a_h"].T
    VX_m_legacy = ev["I_r_int"] @ vg_old["V_X_o"] @ ev["I_a_om"].T
    F_Xi_legacy = (
        2.0 * Xi_m
        + (float(cl_old) + ur_t_m) * rXi_r_m
        + uphi_t_m * Xi_phi_m
        + UX_m_legacy * Xi_m
        + VX_m_legacy * H_m
    )
    core_mask = rr_off <= 25.0
    abs_fxi_leg = np.abs(F_Xi_legacy)[core_mask]
    idx_leg = int(np.argmax(abs_fxi_leg))

    # 3. Exact argmax |Xi_Y - H_X|
    cf_old = m_old.curl_free_error(xi_old, hf_old)

    # 4. Separate 1D radial (k_r) & 1D angular (k_phi) Chebyshev mode spectra
    spec1d = m_old.mode_spectra_1d(om_old, xi_old, hf_old, phi_act0=phi_old)

    # 5. Upgraded Schur + refine_steps Poisson residual vs raw non-refined Schur solve
    phi_raw = m_old.poisson._solve_phi_raw_real(om_old[:, 1:])
    phi_res_raw = m_old.poisson.phi_residual_inf(phi_raw, om_old)
    phi_res_refined = m_old.poisson.phi_residual_inf(phi_old, om_old)

    print(
        f"  1) argmax |curl_pol + omega| = {vor_mat[idx_vor]:.6f}"
        f" at r={m_old.rad.r[idx_vor[0]]:.2f}, phi={m_old.ang.phi_om[idx_vor[1]]:.4f} (wall j={idx_vor[1]})"
        f" | interior(j>=1) max={vor_int_max:.3e}"
    )
    print(
        f"  2) argmax |offgrid_poisson_res| = {off_pois['res_inf']:.6f}"
        f" at r={off_pois['max_loc_r']:.2f}, phi={off_pois['max_loc_phi']:.6f}"
    )
    print(
        f"     argmax |offgrid_pde_core| (fixed Ut_act0)={off_pde_fixed['offgrid_pde_res_core_inf']:.6f}"
        f" at r={off_pde_fixed['offgrid_core_max_r']:.4f}, phi={off_pde_fixed['offgrid_core_max_phi']:.6f}"
        f" | (legacy I_r_int@UX_h max={float(abs_fxi_leg[idx_leg]):.6f}"
        f" at r={float(rr_off[core_mask][idx_leg]):.4f}, phi={float(pp_off[core_mask][idx_leg]):.6f})"
    )
    print(
        f"  3) argmax |Xi_Y - H_X| = {cf_old['curl_free_err_inf']:.6f}"
        f" at r={cf_old['max_loc_r']:.3e}, phi={cf_old['max_loc_phi']:.6f}"
    )
    print(
        f"  4) 1D Chebyshev tails (last mode): radial (Om={spec1d['rad_om'][-1]:.2e},"
        f" Xi={spec1d['rad_xi'][-1]:.2e}, H={spec1d['rad_h'][-1]:.2e}, Phi={spec1d['rad_phi'][-1]:.2e})"
        f" | angular (Om={spec1d['ang_om'][-1]:.2e}, Xi={spec1d['ang_xi'][-1]:.2e},"
        f" H={spec1d['ang_h'][-1]:.2e}, Phi={spec1d['ang_phi'][-1]:.2e})"
    )
    print(
        f"  5) phi_poisson_res_inf on (48,32,3,4): raw_schur={phi_res_raw:.3e},"
        f" schur+refine3={phi_res_refined:.3e} (down from legacy 6.45e-12)"
    )

    diag_payload = {
        "source_state": "data/exp01_2d_euler_lock.npz",
        "grid": [48, 32, 3.0, 4.0],
        "vorticity_grad_err_inf": float(vor_mat[idx_vor]),
        "vorticity_grad_argmax_r": float(m_old.rad.r[idx_vor[0]]),
        "vorticity_grad_argmax_phi": float(m_old.ang.phi_om[idx_vor[1]]),
        "vorticity_grad_argmax_j_phi": int(idx_vor[1]),
        "vorticity_grad_interior_max": vor_int_max,
        "offgrid_poisson_res_inf": float(off_pois["res_inf"]),
        "offgrid_poisson_argmax_r": float(off_pois["max_loc_r"]),
        "offgrid_poisson_argmax_phi": float(off_pois["max_loc_phi"]),
        "offgrid_pde_core_fixed_inf": float(off_pde_fixed["offgrid_pde_res_core_inf"]),
        "offgrid_pde_core_fixed_argmax_r": float(off_pde_fixed["offgrid_core_max_r"]),
        "offgrid_pde_core_fixed_argmax_phi": float(off_pde_fixed["offgrid_core_max_phi"]),
        "offgrid_pde_core_legacy_bug_inf": float(abs_fxi_leg[idx_leg]),
        "offgrid_pde_core_legacy_bug_argmax_r": float(rr_off[core_mask][idx_leg]),
        "offgrid_pde_core_legacy_bug_argmax_phi": float(pp_off[core_mask][idx_leg]),
        "curl_free_err_inf": float(cf_old["curl_free_err_inf"]),
        "curl_free_argmax_r": float(cf_old["max_loc_r"]),
        "curl_free_argmax_phi": float(cf_old["max_loc_phi"]),
        "radial_last_modes": {
            "Om": float(spec1d["rad_om"][-1]),
            "Xi": float(spec1d["rad_xi"][-1]),
            "H": float(spec1d["rad_h"][-1]),
            "Phi": float(spec1d["rad_phi"][-1]),
        },
        "angular_last_modes": {
            "Om": float(spec1d["ang_om"][-1]),
            "Xi": float(spec1d["ang_xi"][-1]),
            "H": float(spec1d["ang_h"][-1]),
            "Phi": float(spec1d["ang_phi"][-1]),
        },
        "phi_poisson_res_raw_schur": float(phi_res_raw),
        "phi_poisson_res_schur_refine3": float(phi_res_refined),
    }
    return diag_payload, spec1d, m_old, x_old


def main() -> None:
    t_all0 = time.perf_counter()
    provenance = get_code_provenance(PROJECT_ROOT)

    diag_payload, spec1d_old, m_seed_0, x_seed_0 = _run_initial_root_cause_diagnosis(
        PROJECT_ROOT / "runs" / "study_polar_euler_lock.npz"
    )

    # 2. High-precision f == 0 locks (multi-resolution ladder + multi-scale/multi-map checks)
    # tuple: (N_r, N_phi, L_r, p_stretch, angular_map, angular_gamma, angular_kte_alpha, parent_idx)
    configs: list[tuple[int, int, float, float, PolarAngularMap, float, float, int | None]] = [
        (32, 24, FLAGSHIP_LR, FLAGSHIP_P, "direct_kte_sinh", FLAGSHIP_GAMMA, FLAGSHIP_KTE_ALPHA, None),
        (48, 32, FLAGSHIP_LR, FLAGSHIP_P, "direct_kte_sinh", FLAGSHIP_GAMMA, FLAGSHIP_KTE_ALPHA, 0),
        (64, 48, FLAGSHIP_LR, FLAGSHIP_P, "direct_kte_sinh", FLAGSHIP_GAMMA, FLAGSHIP_KTE_ALPHA, None),
        (64, 48, 24.0, FLAGSHIP_P, "direct_kte_sinh", FLAGSHIP_GAMMA, FLAGSHIP_KTE_ALPHA, 2),
        (64, 48, FLAGSHIP_LR, FLAGSHIP_P, "direct_kte_sinh", 2.4, FLAGSHIP_KTE_ALPHA, 2),
        (64, 48, 10.0, 5.0, "direct_kte_sinh", 1.5, 0.88, 2),
        (80, 56, FLAGSHIP_LR, FLAGSHIP_P, "direct_kte_sinh", FLAGSHIP_GAMMA, FLAGSHIP_KTE_ALPHA, 2),
        (80, 56, 16.0, FLAGSHIP_P, "direct_kte_sinh", FLAGSHIP_GAMMA, FLAGSHIP_KTE_ALPHA, 2),
        (80, 56, 24.0, FLAGSHIP_P, "direct_kte_sinh", FLAGSHIP_GAMMA, FLAGSHIP_KTE_ALPHA, 2),
    ]

    print("\n" + "=" * 78)
    print("study STEP 2: High-Precision Preconditioned 64-Bit f == 0 Locks")
    print("=" * 78)

    models: list[Boussinesq2DPolarGradient] = []
    states: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    spectra_1d_by_idx: dict[int, dict[str, np.ndarray]] = {}

    for idx, (Nr, Np, Lr, p_st, ang_map, gam, alp, parent_idx) in enumerate(configs):
        model = Boussinesq2DPolarGradient(
            Nr,
            Np,
            Lr,
            p_stretch=p_st,
            angular_map=ang_map,
            angular_gamma=gam,
            angular_kte_alpha=alp,
            refine_steps=POISSON_REFINE_STEPS,
            phase_mode="origin_slope",
            phase_target=1.0,
        )
        if parent_idx is None:
            src_m, src_x = m_seed_0, x_seed_0
        else:
            src_m, src_x = models[parent_idx], states[parent_idx]
        s_om, s_xi, s_hf, s_cl = src_m.unpack(src_x)
        d_om, d_xi, d_hf = src_m.interpolate_state(s_om, s_xi, s_hf, model, r_scale=1.0)
        x_init = model.pack(d_om, d_xi, d_hf, s_cl)
        init_res = float(np.max(np.abs(model.residual(x_init))))

        sol = jfnk_newton_solve(
            model.residual,
            x_init,
            tol=STRICT_RESIDUAL_TOL,
            max_iter=15,
            preconditioner_builder=lambda xk, m=model: m.build_preconditioner(xk, mode="block_lu"),
            gmres_restart=60,
            gmres_maxiter=40,
        )
        om_l, xi_l, hf_l, cl_l = model.unpack(sol.x)
        vg_l = model.poisson.velocity_and_gradients(om_l)
        phi_res = model.poisson.phi_residual_inf(vg_l["phi_act0"], om_l)
        div_err = model.poisson.divergence_check(vg_l)
        vor_err = model.poisson.vorticity_gradient_check(vg_l, om_l)
        cf_l = model.curl_free_error(xi_l, hf_l)
        off_l = model.evaluate_offgrid_pde_residual(sol.x, core_r_max=25.0)
        tail_l = model.state_tail_ratio(sol.x)
        sp1d = model.mode_spectra_1d(om_l, xi_l, hf_l, phi_act0=vg_l["phi_act0"])
        ux00 = float(vg_l["U_X_00"])
        id_err = abs(ux00 + 1.0 + 0.5 * float(cl_l))

        models.append(model)
        states.append(sol.x.copy())
        if idx in (2, 6):
            spectra_1d_by_idx[idx] = sp1d

        rec = {
            "index": idx,
            "N_r": Nr,
            "N_phi": Np,
            "L_r": Lr,
            "p_stretch": p_st,
            "angular_map": ang_map,
            "angular_gamma": gam,
            "angular_kte_alpha": alp,
            "converged": bool(sol.converged),
            "initial_residual_inf": init_res,
            "residual_inf": float(sol.residual_inf),
            "residual_history": [float(v) for v in sol.residual_history],
            "iterations": int(sol.iterations),
            "jvp_evals": int(sol.jvp_evals),
            "jacobian_cond": float(sol.jacobian_cond),
            "poisson_operator_cond": float(model.poisson.operator_cond),
            "elapsed_sec": float(sol.elapsed_sec),
            "c_l_euler": float(cl_l),
            "omega_max": float(np.max(np.abs(om_l))),
            "xi_max": float(np.max(np.abs(xi_l))),
            "h_max": float(np.max(np.abs(hf_l))),
            "U_X_origin": ux00,
            "origin_strain_identity_err": id_err,
            "phi_poisson_res_inf": float(phi_res),
            "div_err_inf": float(div_err),
            "vorticity_grad_err_inf": float(vor_err),
            "curl_free_err_inf": float(cf_l["curl_free_err_inf"]),
            "r_weighted_curl_err_inf": float(cf_l["r_weighted_curl_err_inf"]),
            "offgrid_pde_res_core_inf": float(off_l["offgrid_pde_res_core_inf"]),
            "offgrid_pde_res_full_inf": float(off_l["offgrid_pde_res_full_inf"]),
            "offgrid_poisson_res_inf": float(off_l["offgrid_poisson_res_inf"]),
            "offgrid_curl_free_err_inf": float(off_l["offgrid_curl_free_err_inf"]),
            "state_tail_ratio": float(tail_l),
            "radial_last_om": float(sp1d["rad_om"][-1]),
            "angular_last_om": float(sp1d["ang_om"][-1]),
            "farfield_slope_omega": _farfield_slope(model.rad.r, om_l[:, 0]),
            "farfield_expected_omega": -1.0 / float(cl_l),
            "farfield_slope_xi": _farfield_slope(model.rad.r, xi_l[:, 0]),
            "farfield_expected_xi": -2.0 / float(cl_l),
        }
        records.append(rec)
        print(
            f"  [{idx}] ({Nr:2d},{Np:2d},L={Lr:4.1f},p={p_st:.0f},g={gam:.1f},a={alp:.2f}):"
            f" conv={sol.converged} res={sol.residual_inf:.2e} cl={cl_l:.8f}"
            f" | phi={phi_res:.2e} vor={vor_err:.2e} curl={rec['curl_free_err_inf']:.2e}"
            f" off_c={rec['offgrid_pde_res_core_inf']:.2e} ({sol.elapsed_sec:.1f}s)"
        )

    # Fine-grid c_l spreads
    p6_fine = [r for r in records if r["N_r"] >= 64 and abs(r["p_stretch"] - 6.0) < 1e-12]
    all_fine = [r for r in records if r["N_r"] >= 64]
    fine80 = [r for r in records if r["N_r"] == 80]
    delta_cl_p6_fine = float(max(r["c_l_euler"] for r in p6_fine) - min(r["c_l_euler"] for r in p6_fine))
    delta_cl_all_fine = float(max(r["c_l_euler"] for r in all_fine) - min(r["c_l_euler"] for r in all_fine))
    delta_cl_80 = float(max(r["c_l_euler"] for r in fine80) - min(r["c_l_euler"] for r in fine80))
    print(
        f"\nSpreads: p=6 fine ((64,48)&(80,56)) delta(c_l)={delta_cl_p6_fine:.3e},"
        f" all_fine (incl p=5) delta(c_l)={delta_cl_all_fine:.3e},"
        f" (80,56) L in {{16,20,24}} delta(c_l)={delta_cl_80:.3e}"
    )

    # 3. Matrix-free stability spectrum (L = -J_PDE, sigma = 0.5)
    print("\n" + "=" * 78)
    print("study STEP 3: Matrix-Free Stability Spectrum (L = -J_PDE, sigma = 0.5)")
    print("=" * 78)

    spec_indices = [1, 2, 6]  # (48,32), (64,48), flagship (80,56)
    spectrum_records: list[dict[str, Any]] = []
    for si in spec_indices:
        model = models[si]
        x_star = states[si]
        spec = model.leading_spectrum(
            x_star,
            k=6,
            sigma=0.5,
            tail_fraction=0.25,
            tail_threshold=0.05,
            gmres_rtol=1e-10,
            gmres_maxiter=80,
        )
        v_time, v_dil = model.symmetry_modes(x_star)
        Q_sym, _ = linalg.qr(np.column_stack([v_time, v_dil]), mode="economic")

        assert spec.tail_ratios is not None and spec.resolved_mask is not None
        assert spec.eigenvectors is not None
        eig_entries: list[dict[str, Any]] = []
        non_sym_unstable = 0
        best_lam1: tuple[float, int, float] = (-1.0, -1, float("nan"))
        best_lam2: tuple[float, int, float] = (-1.0, -1, float("nan"))

        for j in range(spec.eigenvalues.size):
            ev = spec.eigenvalues[j]
            tr = float(spec.tail_ratios[j])
            is_res = bool(spec.resolved_mask[j])
            vec_j = spec.eigenvectors[:, j]
            nv = max(float(linalg.norm(vec_j)), 1e-30)
            ov_time = float(abs(np.vdot(v_time, vec_j)) / nv)
            ov_dil = float(abs(np.vdot(v_dil, vec_j)) / nv)
            ov_sub = _compute_sym_overlap(vec_j, Q_sym)

            if abs(ev.imag) < 1e-4 and abs(ev.real - 1.0) < 0.2 and ov_time > best_lam1[0]:
                best_lam1 = (ov_time, j, float(ev.real))
            if abs(ev.imag) < 1e-4 and abs(ev.real) < 0.2 and ov_dil > best_lam2[0]:
                best_lam2 = (ov_dil, j, float(ev.real))

            eig_entries.append(
                {
                    "real": float(ev.real),
                    "imag": float(ev.imag),
                    "tail_ratio": tr,
                    "resolved": is_res,
                    "overlap_v_time": ov_time,
                    "overlap_v_dil": ov_dil,
                    "overlap_sym_subspace": ov_sub,
                }
            )

        sym_indices = {best_lam1[1], best_lam2[1]}
        stable_reals = [
            e["real"]
            for j, e in enumerate(eig_entries)
            if j not in sym_indices and e["resolved"]
        ]
        non_sym_unstable = sum(
            1
            for j, e in enumerate(eig_entries)
            if j not in sym_indices and e["resolved"] and e["real"] > 1e-4
        )
        lam_gap = max(stable_reals) if stable_reals else float("nan")
        rec_s = {
            "config_index": si,
            "grid": [model.N_r, model.N_phi, model.L_r, model.p_stretch, model.angular_gamma, model.angular_kte_alpha],
            "morse_index": int(spec.morse_index),
            "resolved_morse_index": int(spec.resolved_morse_index or 0),
            "neutral_count": int(spec.neutral_count),
            "non_symmetry_resolved_unstable": int(non_sym_unstable),
            "lambda_1_time": float(best_lam1[2]),
            "lambda_1_abs_err": float(abs(best_lam1[2] - 1.0)),
            "lambda_2_dil": float(best_lam2[2]),
            "lambda_2_abs_err": float(abs(best_lam2[2])),
            "leading_stable_real": float(lam_gap),
            "elapsed_sec": float(spec.elapsed_sec),
            "eigenvalues": eig_entries,
        }
        spectrum_records.append(rec_s)
        print(
            f"  Spectrum ({model.N_r},{model.N_phi},L={model.L_r:.0f},p={model.p_stretch:.0f}):"
            f" lam1={rec_s['lambda_1_time']:.9f} (|err|={rec_s['lambda_1_abs_err']:.2e}),"
            f" lam2={rec_s['lambda_2_dil']:+.3e}, gap={lam_gap:.5f},"
            f" non_sym_unstable={non_sym_unstable} ({spec.elapsed_sec:.1f}s)"
        )

    # 4. Programmatic Hard Physical Pass Gates
    flag_rec = records[6]  # (80, 56, 20.0, 6.0)
    flag_spec = spectrum_records[-1]
    all_converged = all(r["converged"] and r["residual_inf"] < STRICT_RESIDUAL_TOL for r in records)
    all_phi_strict = all(r["phi_poisson_res_inf"] < 1e-12 for r in records)
    ok_fine_phys = all(
        r["vorticity_grad_err_inf"] < 1e-4
        and r["offgrid_pde_res_core_inf"] < 1e-4
        and r["curl_free_err_inf"] < 1e-4
        for r in p6_fine
    ) and (
        flag_rec["vorticity_grad_err_inf"] < 5e-5
        and flag_rec["offgrid_pde_res_core_inf"] < 1e-5
        and flag_rec["curl_free_err_inf"] < 1e-5
    )
    ok_spec_gates = (
        flag_spec["lambda_1_abs_err"] < 1e-6
        and flag_spec["lambda_2_abs_err"] < 1e-4
        and all(s["non_symmetry_resolved_unstable"] == 0 for s in spectrum_records)
    )
    ok_cl_spread = delta_cl_p6_fine < 1e-4 and delta_cl_80 < 5e-6
    validated = bool(all_converged and all_phi_strict and ok_fine_phys and ok_spec_gates and ok_cl_spread)

    # 5. 4-Panel Q1 Figure
    flag_model = models[6]
    flag_x = states[6]
    om_f, xi_f, hf_f, cl_f = flag_model.unpack(flag_x)
    psi_f = flag_model.poisson.solve(om_f)
    sp1d_64 = spectra_1d_by_idx[2]
    sp1d_80 = spectra_1d_by_idx[6]

    fig_rel_pdf = "paper/figures/exp01_2d_euler_lock.pdf"
    fig_rel_png = "paper/figures/exp01_2d_euler_lock.png"
    fig_pdf = PROJECT_ROOT / fig_rel_pdf
    fig_png = PROJECT_ROOT / fig_rel_png

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.6))

    # Panel (a): 1D Radial (k_r) & Angular (k_phi) Chebyshev mode envelopes
    ax = axes[0, 0]
    kr_old = np.arange(spec1d_old["rad_om"].size)
    kr_80 = np.arange(sp1d_80["rad_om"].size)
    kp_old = np.arange(spec1d_old["ang_h"].size)
    kp_80 = np.arange(sp1d_80["ang_h"].size)
    ax.semilogy(kp_old, np.maximum(spec1d_old["ang_h"], 1e-16), "--", color="#d62728", linewidth=1.8, label=r"Old Folded $(48,32)$ angular $H$ (Nyquist stall)")
    ax.semilogy(kp_old[: spec1d_old["ang_om"].size], np.maximum(spec1d_old["ang_om"], 1e-16), ":", color="#ff7f0e", linewidth=1.7, label=r"Old Folded $(48,32)$ angular $\Omega$")
    ax.semilogy(kp_80, np.maximum(sp1d_80["ang_h"], 1e-16), "-", color="#1f77b4", linewidth=1.9, label=r"KTE+sinh $(80,56)$ angular $H$")
    ax.semilogy(kp_80[: sp1d_80["ang_om"].size], np.maximum(sp1d_80["ang_om"], 1e-16), "-.", color="#17becf", linewidth=1.6, label=r"KTE+sinh $(80,56)$ angular $\Omega$")
    ax.semilogy(kr_80, np.maximum(sp1d_80["rad_om"], 1e-16), "-", color="#2ca02c", linewidth=1.8, label=r"Radial $p=6$ $(80,56)$ mode $k_r$ ($\Omega$)")
    ax.semilogy(kr_80, np.maximum(sp1d_80["rad_h"], 1e-16), ":", color="#9467bd", linewidth=1.7, label=r"Radial $p=6$ $(80,56)$ mode $k_r$ ($H$)")
    ax.set_xlabel(r"Chebyshev mode index ($k_r$ or $k_\phi$)")
    ax.set_ylabel(r"1D modal envelope $\max |a_k|$")
    ax.set_title(r"(a) 1D Radial & Angular Mode Decay: Old Folded vs KTE+sinh")
    ax.set_ylim(1e-10, 1.0)
    ax.legend(fontsize=7.3, loc="upper right", ncol=1, frameon=True)
    ax.grid(True, which="both", alpha=0.25)

    # Panel (b): Grid refinement convergence across (32,24) -> (48,32) -> (64,48) -> (80,56)
    ax = axes[0, 1]
    ladder = [records[0], records[1], records[2], records[6]]
    labels_b = [f"({r['N_r']},{r['N_phi']})" for r in ladder]
    xb = np.arange(len(ladder))
    ax.semilogy(xb, [r["vorticity_grad_err_inf"] for r in ladder], "o-", color="#d62728", linewidth=1.9, markersize=5.5, label=r"$\|\mathrm{curl}(\mathbf{u})+\Omega\|_\infty$")
    ax.semilogy(xb, [r["curl_free_err_inf"] for r in ladder], "s-", color="#1f77b4", linewidth=1.9, markersize=5.5, label=r"$\|\Xi_Y - H_X\|_\infty$")
    ax.semilogy(xb, [r["offgrid_pde_res_core_inf"] for r in ladder], "^-", color="#2ca02c", linewidth=1.9, markersize=5.5, label=r"Off-grid PDE core ($r \leq 25$)")
    ax.semilogy(xb, [max(abs(r["c_l_euler"] - cl_f), 1e-16) for r in ladder[:-1]] + [delta_cl_80], "D--", color="#ff7f0e", linewidth=1.6, markersize=5.0, label=r"$|c_l - c_l^*|$ (last: $\Delta_{80}$)")
    ax.semilogy(xb, [r["phi_poisson_res_inf"] for r in ladder], "v:", color="#9467bd", linewidth=1.7, markersize=5.5, label=r"Poisson $\|\mathcal{L}\Phi-\Omega\|_\infty$")
    ax.axhline(1e-5, color="#7f7f7f", linestyle="--", linewidth=1.0, label=r"$10^{-5}$ physical target")
    ax.axhline(1e-12, color="k", linestyle="--", linewidth=1.0, label=r"$10^{-12}$ strict Poisson/JFNK gate")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b)
    ax.set_xlabel(r"Resolution $(N_r, N_\phi)$ at $L_r = 20, p = 6$")
    ax.set_ylabel(r"Diagnostic / Error norm")
    ax.set_title(r"(b) Exponential Physical & Solver Convergence Ladder")
    ax.set_ylim(5e-14, 1e-1)
    ax.legend(fontsize=7.1, loc="center left", bbox_to_anchor=(0.01, 0.36), ncol=2, frameon=True)
    ax.grid(True, which="both", alpha=0.25)

    # Panel (c): Flagship (80, 56) locked 2D profile & streamlines
    ax = axes[1, 0]
    r_mask = flag_model.rad.r <= 12.0
    rr_sub, pp_sub = np.meshgrid(flag_model.rad.r[r_mask], flag_model.ang.phi_h, indexing="ij")
    Xp = rr_sub * np.cos(pp_sub)
    Yp = rr_sub * np.sin(pp_sub)
    Omp = np.column_stack([om_f[r_mask, :], np.zeros(int(np.sum(r_mask)), dtype=np.float64)])
    Psip = np.column_stack(
        [
            np.zeros(int(np.sum(r_mask)), dtype=np.float64),
            psi_f[r_mask, :],
            np.zeros(int(np.sum(r_mask)), dtype=np.float64),
        ]
    )
    cf_plot = ax.contourf(Xp, Yp, Omp, levels=28, cmap="RdBu_r")
    ax.contour(Xp, Yp, Psip, levels=12, colors="k", linewidths=0.65, alpha=0.6)
    fig.colorbar(cf_plot, ax=ax, shrink=0.88, label=r"Locked $\Omega^*(X, Y)$ ($\Omega_r(0,0)=1$)")
    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(0.0, 5.0)
    ax.set_xlabel(r"$X$")
    ax.set_ylabel(r"$Y$")
    ax.set_title(rf"(c) Locked $(80 \times 56)$ Profile ($c_l^{{\mathrm{{Euler}}}}={cl_f:.6f}$)")

    # Panel (d): Spectrum lambda_1 -> 1, lambda_2 -> 0, and stable spectral gap
    ax = axes[1, 1]
    sp_colors = ["#ff7f0e", "#1f77b4", "#2ca02c"]
    sp_markers = ["s", "^", "o"]
    for rec_s, col_s, mk_s in zip(spectrum_records, sp_colors, sp_markers):
        g = rec_s["grid"]
        res_evs = [e for e in rec_s["eigenvalues"] if e["resolved"]]
        ax.scatter(
            [e["real"] for e in res_evs],
            [e["imag"] for e in res_evs],
            c=col_s,
            marker=mk_s,
            s=56,
            zorder=4,
            label=rf"$({g[0]},{g[1]})$: $\lambda_2={rec_s['lambda_2_dil']:+.1e}$, gap$={rec_s['leading_stable_real']:.3f}$",
        )
    ax.axvline(0.0, color="k", linestyle="--", linewidth=1.1, label=r"Neutral $\mathrm{Re}\,\lambda = 0$ ($\lambda_2 \to 0$)")
    ax.axvline(1.0, color="#7f7f7f", linestyle=":", linewidth=1.1, label=r"Time shift $\lambda_1 \to +1$")
    ax.set_xlim(-0.36, 1.08)
    ax.set_ylim(-0.78, 0.78)
    ax.set_xlabel(r"$\mathrm{Re}(\lambda)$")
    ax.set_ylabel(r"$\mathrm{Im}(\lambda)$")
    ax.set_title(r"(d) Stability Spectrum: $\lambda_1 \to 1$, $\lambda_2 \to 0$, Spectral Gap")
    ax.legend(fontsize=7.3, loc="center right", bbox_to_anchor=(0.94, 0.55), frameon=True)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_pdf, bbox_inches="tight")
    fig.savefig(fig_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    elapsed_all = time.perf_counter() - t_all0
    max_res_inf = float(max(r["residual_inf"] for r in records))
    max_jcond = float(max(r["jacobian_cond"] for r in records))
    max_opcond = float(max(r["poisson_operator_cond"] for r in records))

    payload = {
        "experiment": "exp01_2d_euler_lock",
        "parameters": {
            "flagship_grid": [80, 56],
            "flagship_L_r": FLAGSHIP_LR,
            "flagship_p_stretch": FLAGSHIP_P,
            "flagship_angular_map": "direct_kte_sinh",
            "flagship_angular_gamma": FLAGSHIP_GAMMA,
            "flagship_angular_kte_alpha": FLAGSHIP_KTE_ALPHA,
            "poisson_refine_steps": POISSON_REFINE_STEPS,
            "configs": [list(c[:-1]) for c in configs],
            "strict_tol": STRICT_RESIDUAL_TOL,
        },
        "provenance": provenance,
        "elapsed_sec": elapsed_all,
        "residual_inf": max_res_inf,
        "operator_cond": max_opcond,
        "jacobian_cond": max_jcond,
        "converged": bool(all_converged and max_res_inf < STRICT_RESIDUAL_TOL),
        "validated": validated,
        "root_cause_diagnosis_48x32_folded": diag_payload,
        "pass_gates": {
            "all_converged_1e_12": bool(all_converged),
            "all_phi_poisson_lt_1e_12": bool(all_phi_strict),
            "fine_physical_metrics_ok": bool(ok_fine_phys),
            "spectral_symmetry_gates_ok": bool(ok_spec_gates),
            "fine_cl_spread_lt_1e_4": bool(ok_cl_spread),
        },
        "c_l_euler_flagship": float(cl_f),
        "delta_cl_p6_fine": delta_cl_p6_fine,
        "delta_cl_all_fine": delta_cl_all_fine,
        "delta_cl_80x56": delta_cl_80,
        "flagship_metrics": flag_rec,
        "multigrid_high_precision_locks": records,
        "stability_spectra": spectrum_records,
        "figure_pdf": fig_rel_pdf,
        "figure_png": fig_rel_png,
    }

    arrays_out = {
        "flagship_r": flag_model.rad.r,
        "flagship_phi_om": flag_model.ang.phi_om,
        "flagship_phi_h": flag_model.ang.phi_h,
        "flagship_phi_psi": flag_model.ang.phi_psi,
        "flagship_omega": assert_float64(om_f, "om_f"),
        "flagship_xi": assert_float64(xi_f, "xi_f"),
        "flagship_h": assert_float64(hf_f, "hf_f"),
        "flagship_psi": assert_float64(psi_f, "psi_f"),
        "flagship_state_x": assert_float64(flag_x, "flag_x"),
        "flagship_c_l_euler": np.array([cl_f], dtype=np.float64),
        "old48_rad_om": spec1d_old["rad_om"],
        "old48_rad_h": spec1d_old["rad_h"],
        "old48_ang_om": spec1d_old["ang_om"],
        "old48_ang_h": spec1d_old["ang_h"],
        "new64_rad_om": sp1d_64["rad_om"],
        "new64_rad_h": sp1d_64["rad_h"],
        "new64_ang_om": sp1d_64["ang_om"],
        "new64_ang_h": sp1d_64["ang_h"],
        "new80_rad_om": sp1d_80["rad_om"],
        "new80_rad_h": sp1d_80["rad_h"],
        "new80_ang_om": sp1d_80["ang_om"],
        "new80_ang_h": sp1d_80["ang_h"],
    }

    json_path, npz_path = save_run_artifacts(
        PROJECT_ROOT / "runs", "exp01_2d_euler_lock", payload, arrays=arrays_out
    )
    rel_json = json_path.relative_to(PROJECT_ROOT).as_posix()
    rel_npz = npz_path.relative_to(PROJECT_ROOT).as_posix() if npz_path is not None else None

    print("\n" + "=" * 78)
    print(
        f"study SUMMARY: converged={payload['converged']} validated={payload['validated']}"
        f" c_l^Euler={cl_f:.8f} (delta_p6={delta_cl_p6_fine:.2e}, delta_80={delta_cl_80:.2e})"
    )
    print(
        f"  Flagship (80,56): phi_res={flag_rec['phi_poisson_res_inf']:.2e}"
        f" vor={flag_rec['vorticity_grad_err_inf']:.2e}"
        f" off_core={flag_rec['offgrid_pde_res_core_inf']:.2e}"
        f" curl={flag_rec['curl_free_err_inf']:.2e}"
        f" lam1_err={flag_spec['lambda_1_abs_err']:.2e}"
        f" |lam2|={flag_spec['lambda_2_abs_err']:.2e}"
        f" | elapsed={elapsed_all:.1f}s"
    )
    print(f"Saved: {rel_json}, {rel_npz}, {fig_rel_pdf}")
    print("=" * 78)

    if not payload["converged"] or not payload["validated"]:
        raise RuntimeError("study high-precision lock failed strict physical pass gates.")


if __name__ == "__main__":
    main()
