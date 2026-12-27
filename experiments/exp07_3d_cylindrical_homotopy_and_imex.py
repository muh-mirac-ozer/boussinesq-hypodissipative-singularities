"""study: Real 3D Cylindrical-Wall Axisymmetric (Luo-Hou) Curvature Homotopy
(eps = ell / R_cyl : 0 -> 0.025) & Physical 3D Solid-Cylinder (r in [0, 1]) IMEX Blowup Test.

Strictly follows IEEE-754 float64/complex128 and residual tolerance policy:
  - Pure np.float64 / np.complex128 throughout,
  - Zero artificial diffusion, filtering, or clipping,
  - Hard residual gate ||F||_inf < 1e-12 on every homotopy / fold lock,
  - Independent multi-resolution multi-grid (40x32 vs 48x36, 48x48 vs 64x64), domain-scale (R_dom in {15,20,30}),
    and timestep (dt vs dt/2) verification,
  - multi-grid check provenance with relative paths only (data/exp07_3d_cylindrical_homotopy.{json,npz}).
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.axisym_3d_cylinder import Cylindrical3DAxisymIMEX, CylindricalWallPolarModel
from src.boussinesq_2d_polar import Boussinesq2DPolarGradient
from src.boussinesq_2d_polar import HypodissipativeBoussinesqPolar
from src.io_provenance import get_code_provenance, save_run_artifacts
from src.continuation_fgmres import STRICT_RESIDUAL_TOL

RUN_NAME = "exp07_3d_cylindrical_homotopy"
RUN_JSON = Path("data") / f"{RUN_NAME}.json"
RUN_NPZ = Path("data") / f"{RUN_NAME}.npz"
FIG_PDF = Path("paper/figures/fig07_3d_cylindrical_wall.pdf")
FIG_PNG = Path("paper/figures/fig07_3d_cylindrical_wall.png")

CORRIDOR_NPZ = Path("data/exp02_regime1_corridor.npz")
STOKES_NPZ = Path("data/exp02_stokes_and_pde.npz")

L_R_FINITE = 4.0
P_STRETCH_FINITE = 3.0
ANGULAR_MAP = "direct_kte_sinh"
ANGULAR_GAMMA = 1.8
ANGULAR_KTE_ALPHA = 0.91
BETA_FAR = 1.0 / 2.9205613

EPS_HOMOTOPY = (0.0, 0.002, 0.005, 0.010, 0.015, 0.020, 0.025)
EPS_FOLD = (0.0, 0.005, 0.010, 0.015, 0.020)
TAU_FOLD_GRID = (0.0, 0.25, 0.50, 0.72, 0.85, 0.92, 0.96, 0.985, 1.0)


def _rss_mb() -> float:
    val = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return val / (1024.0 * 1024.0) if sys.platform == "darwin" else val / 1024.0


def _cubic_hermite_fold(
    taus: list[float],
    alphas: list[float],
    das_dtau: list[float],
) -> dict[str, Any]:
    """Locate interior Hermite extrema (fold maximum / convex minimum) and global ceiling on [0, 1]."""
    int_max_detected = False
    int_max_tau = None
    int_max_alpha = None
    int_min_detected = False
    int_min_tau = None
    int_min_alpha = None

    for i in range(1, len(taus)):
        da0, da1 = das_dtau[i - 1], das_dtau[i]
        dtau = float(taus[i] - taus[i - 1])
        if da0 > 0.0 >= da1 and abs(da0 - da1) > 1e-14 and not int_max_detected:
            t_loc = float(da0 / (da0 - da1))
            h00 = 2.0 * t_loc**3 - 3.0 * t_loc**2 + 1.0
            h10 = t_loc**3 - 2.0 * t_loc**2 + t_loc
            h01 = -2.0 * t_loc**3 + 3.0 * t_loc**2
            h11 = t_loc**3 - t_loc**2
            al_fold = float(
                h00 * alphas[i - 1] + h10 * dtau * da0 + h01 * alphas[i] + h11 * dtau * da1
            )
            int_max_detected = True
            int_max_tau = float((1.0 - t_loc) * taus[i - 1] + t_loc * taus[i])
            int_max_alpha = max(al_fold, float(alphas[i - 1]), float(alphas[i]))
        if da0 < 0.0 <= da1 and abs(da0 - da1) > 1e-14 and not int_min_detected:
            t_loc = float(da0 / (da0 - da1))
            h00 = 2.0 * t_loc**3 - 3.0 * t_loc**2 + 1.0
            h10 = t_loc**3 - 2.0 * t_loc**2 + t_loc
            h01 = -2.0 * t_loc**3 + 3.0 * t_loc**2
            h11 = t_loc**3 - t_loc**2
            al_min = float(
                h00 * alphas[i - 1] + h10 * dtau * da0 + h01 * alphas[i] + h11 * dtau * da1
            )
            int_min_detected = True
            int_min_tau = float((1.0 - t_loc) * taus[i - 1] + t_loc * taus[i])
            int_min_alpha = min(al_min, float(alphas[i - 1]), float(alphas[i]))

    idx_pk = int(np.argmax(alphas))
    al_end_best = float(alphas[idx_pk])
    tau_end_best = float(taus[idx_pk])
    if int_max_detected and int_max_alpha is not None and int_max_alpha >= al_end_best:
        al_global = float(int_max_alpha)
        tau_global = float(int_max_tau)
        ceiling_regime = "interior_fold"
    else:
        al_global = al_end_best
        tau_global = tau_end_best
        ceiling_regime = "stokes_tau1" if abs(tau_global - 1.0) < 1e-9 else (
            "euler_tau0" if abs(tau_global) < 1e-9 else "interior_fold"
        )

    return {
        "detected": bool(int_max_detected),
        "interior_fold_tau": int_max_tau,
        "interior_fold_alpha": int_max_alpha,
        "interior_min_detected": bool(int_min_detected),
        "tau_at_min": int_min_tau,
        "alpha_at_min": int_min_alpha,
        "ceiling_regime": ceiling_regime,
        "tau_at_fold": tau_global,
        "nu_hat_at_fold": float(tau_global / max(1.0 - tau_global, 1e-12)),
        "alpha_max": al_global,
        "c_l_min": float(0.5 / al_global),
    }


def _lock_point_record(
    model: CylindricalWallPolarModel,
    x_guess: np.ndarray,
    tau: float,
    *,
    tol: float = 9e-13,
) -> tuple[np.ndarray, dict[str, Any]]:
    sol = model.solve_tau(
        x_guess,
        tau,
        tol=tol,
        max_iter=18,
        gmres_maxiter=2,
        gmres_restart=50,
        ew_eta_min=1e-9,
        rebuild_every=3,
    )
    if not sol.converged or sol.residual_inf >= STRICT_RESIDUAL_TOL:
        raise RuntimeError(
            f"Lock failed at (N=({model.N_r},{model.N_phi}), R={model.R_dom}, eps={model.eps:.4f}, tau={tau:.3f}): "
            f"||F||={sol.residual_inf:.3e}, conv={sol.converged}"
        )
    om, _, _, cl_val = model.unpack(sol.x)
    vg = model.poisson.velocity_and_gradients(om)
    div_cyl = model.poisson.cylindrical_divergence_check(vg)
    curl_err = model.poisson.curl_check(vg, om)
    rec = {
        "eps": float(model.eps),
        "tau": float(tau),
        "c_l": float(cl_val),
        "alpha": float(0.5 / float(cl_val)),
        "residual_inf": float(sol.residual_inf),
        "cond_est": float(sol.jacobian_cond),
        "iterations": int(sol.iterations),
        "gmres_iters": int(sol.gmres_iters_total),
        "cyl_div_err": float(div_cyl),
        "curl_err": float(curl_err),
        "rhat_min": float(model.poisson.rhat_min),
    }
    return sol.x, rec


def _sweep_fold_for_model(
    model: CylindricalWallPolarModel,
    x_start: np.ndarray,
    tau_grid: tuple[float, ...] = TAU_FOLD_GRID,
    known: dict[float, tuple[np.ndarray, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Sweep tau across [0, 1] at fixed eps and extract interior extrema + global ceiling."""
    taus = list(tau_grid)
    alphas: list[float] = []
    c_ls: list[float] = []
    das: list[float] = []
    res_list: list[float] = []
    lin_res_list: list[float] = []
    known_map = known or {}
    x_cur = x_start.copy()
    for tau_v in taus:
        matched_key = next((k for k in known_map if abs(k - tau_v) < 1e-12), None)
        if matched_key is not None:
            x_cur, rec = known_map[matched_key]
        else:
            x_cur, rec = _lock_point_record(model, x_cur, tau_v)
        sens = model.dtau_sensitivity(x_cur, tau_v)
        alphas.append(float(sens["alpha"]))
        c_ls.append(float(sens["c_l"]))
        das.append(float(sens["dalpha_dtau"]))
        res_list.append(float(rec["residual_inf"]))
        lin_res_list.append(float(sens["linear_residual_inf"]))

    fold = _cubic_hermite_fold(taus, alphas, das)
    return {
        "eps": float(model.eps),
        "taus": taus,
        "alphas": alphas,
        "c_ls": c_ls,
        "dalpha_dtau": das,
        "max_residual_inf": float(max(res_list)),
        "max_dtau_lin_residual_inf": float(max(lin_res_list)),
        "fold": fold,
    }


def _load_locked_2d_reference() -> dict[str, Any]:
    """Load locked (64, 48, L_r=20, p=6) study/4A2 states and compute exact tau=0.50 state."""
    if not CORRIDOR_NPZ.is_file() or not STOKES_NPZ.is_file():
        raise FileNotFoundError("Required study / study NPZ inputs missing.")
    d4a = np.load(CORRIDOR_NPZ)
    d4a2 = np.load(STOKES_NPZ)

    m64_hyp = HypodissipativeBoussinesqPolar(
        64,
        48,
        20.0,
        p_stretch=6.0,
        angular_map=ANGULAR_MAP,
        angular_gamma=ANGULAR_GAMMA,
        angular_kte_alpha=ANGULAR_KTE_ALPHA,
        refine_steps=4,
    )
    cl_eul = float(d4a["g64x48_L20_c_l"][0])
    om_eul = d4a["g64x48_L20_euler0_omega"]
    xi_eul = d4a["g64x48_L20_euler0_xi_tilde"]
    h_eul = d4a["g64x48_L20_euler0_h_tilde"]
    x_eul = m64_hyp.pack(om_eul, xi_eul, h_eul, cl_eul)

    sol_05 = m64_hyp.solve_tau_fgmres(x_eul, 0.50, tol=5e-13)
    if not sol_05.converged:
        raise RuntimeError("Failed locking reference (64,48) tau=0.50 state.")
    x_tau05 = sol_05.x
    x_phys05, _ = m64_hyp.tau_to_phys(x_tau05, 0.50)
    om_05, xi_05_t, h_05_t, cl_05 = m64_hyp.unpack(x_tau05)
    _, xi_05_p, h_05_p, _ = m64_hyp.unpack(x_phys05)

    cl_mid = float(d4a["g64x48_L20_c_l"][len(d4a["g64x48_L20_tau"]) // 2])  # tau=0.955
    x_tau955 = m64_hyp.pack(
        d4a["g64x48_L20_mid_omega"],
        d4a["g64x48_L20_mid_xi_tilde"],
        d4a["g64x48_L20_mid_h_tilde"],
        cl_mid,
    )

    with open("data/exp02_stokes_and_pde.json", encoding="utf-8") as f:
        j42 = json.load(f)
    cl_sb = float(j42["stokes_boussinesq_tau1"]["g64x48_L20"]["c_l_sb"])
    x_sb = m64_hyp.pack(
        d4a2["sb_g64x48_L20_omega"],
        d4a2["sb_g64x48_L20_xi_tilde"],
        d4a2["sb_g64x48_L20_h_tilde"],
        cl_sb,
    )
    om_sb, xi_sb, h_sb, _ = m64_hyp.unpack(x_sb)
    return {
        "m64": m64_hyp.base,
        "om_eul": om_eul,
        "xi_eul": xi_eul,
        "h_eul": h_eul,
        "cl_eul": cl_eul,
        "om_tau05": om_05,
        "xi_tau05": xi_05_t,
        "h_tau05": h_05_t,
        "xi_phys05": xi_05_p,
        "h_phys05": h_05_p,
        "cl_05": float(cl_05),
        "om_955": d4a["g64x48_L20_mid_omega"],
        "xi_955": d4a["g64x48_L20_mid_xi_tilde"],
        "h_955": d4a["g64x48_L20_mid_h_tilde"],
        "cl_955": cl_mid,
        "om_sb": om_sb,
        "xi_sb": xi_sb,
        "h_sb": h_sb,
        "cl_sb": cl_sb,
    }


def run_part_a_homotopy(ref2d: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run Track A1 (homotopy), Track A2 (fold ceiling), and Track A3 (multi-resolution + R_dom scaling)."""
    print("=" * 74)
    print("PART A: 3D CYLINDRICAL-WALL CURVATURE HOMOTOPY & REGIME I FOLD CEILING")
    print("=" * 74)
    m64 = ref2d["m64"]
    arrays: dict[str, np.ndarray] = {}

    def _run_grid_sweep(
        nr: int,
        np_ang: int,
        R_dom: float,
        eps_vals: tuple[float, ...],
        fold_eps: tuple[float, ...],
        tag: str,
    ) -> dict[str, Any]:
        euler_recs: list[dict[str, Any]] = []
        visc_recs: list[dict[str, Any]] = []
        sb_recs: list[dict[str, Any]] = []
        fold_sweeps: list[dict[str, Any]] = []
        sens_zero: dict[str, Any] = {}

        x_eul_cur: np.ndarray | None = None
        x_visc_cur: np.ndarray | None = None
        x_sb_cur: np.ndarray | None = None

        for eps_v in eps_vals:
            mod = CylindricalWallPolarModel(
                nr,
                np_ang,
                L_R_FINITE,
                P_STRETCH_FINITE,
                R_dom=R_dom,
                eps=eps_v,
                beta_far=BETA_FAR,
                angular_map=ANGULAR_MAP,
                angular_gamma=ANGULAR_GAMMA,
                angular_kte_alpha=ANGULAR_KTE_ALPHA,
                refine_steps=3,
                need_fractional=True,
            )
            if x_eul_cur is None:
                x_eul_cur = mod.interpolate_from_unbounded(
                    m64, ref2d["om_eul"], ref2d["xi_eul"], ref2d["h_eul"], ref2d["cl_eul"]
                )
                x_visc_cur = mod.interpolate_from_unbounded(
                    m64, ref2d["om_tau05"], ref2d["xi_tau05"], ref2d["h_tau05"], ref2d["cl_05"]
                )
                x_sb_cur = mod.interpolate_from_unbounded(
                    m64, ref2d["om_sb"], ref2d["xi_sb"], ref2d["h_sb"], ref2d["cl_sb"]
                )

            x_eul_cur, rec_e = _lock_point_record(mod, x_eul_cur, 0.0)
            x_visc_cur, rec_v = _lock_point_record(mod, x_visc_cur, 0.50)
            x_sb_cur, rec_s = _lock_point_record(mod, x_sb_cur, 1.0)
            euler_recs.append(rec_e)
            visc_recs.append(rec_v)
            sb_recs.append(rec_s)

            if eps_v == 0.0:
                sens_zero["euler"] = mod.compute_eps_sensitivity(x_eul_cur, 0.0)
                sens_zero["visc_050"] = mod.compute_eps_sensitivity(x_visc_cur, 0.50)
                sens_zero["stokes_sb"] = mod.compute_eps_sensitivity(x_sb_cur, 1.0)

            msg = (
                f"  [{tag} eps={eps_v:.3f}] "
                f"Eul: cl={rec_e['c_l']:.6f} al={rec_e['alpha']:.6f} (||F||={rec_e['residual_inf']:.1e}) | "
                f"Visc: cl={rec_v['c_l']:.6f} al={rec_v['alpha']:.6f} | "
                f"SB: cl={rec_s['c_l']:.6f} al={rec_s['alpha']:.6f}"
            )
            if eps_v in fold_eps:
                fsw = _sweep_fold_for_model(
                    mod,
                    x_eul_cur,
                    TAU_FOLD_GRID,
                    known={
                        0.0: (x_eul_cur, rec_e),
                        0.50: (x_visc_cur, rec_v),
                        1.0: (x_sb_cur, rec_s),
                    },
                )
                fold_sweeps.append(fsw)
                msg += (
                    f" | Ceil: amax={fsw['fold']['alpha_max']:.6f}@tau={fsw['fold']['tau_at_fold']:.3f}"
                    f" ({fsw['fold']['ceiling_regime']})"
                )
            print(msg)

            del mod
            gc.collect()

        # Fold eps sensitivity via centered/forward FD from eps=0 -> next fold_eps
        d_amax_deps0 = None
        if len(fold_sweeps) >= 2:
            d_amax_deps0 = float(
                (fold_sweeps[1]["fold"]["alpha_max"] - fold_sweeps[0]["fold"]["alpha_max"])
                / (fold_sweeps[1]["eps"] - fold_sweeps[0]["eps"])
            )

        return {
            "tag": tag,
            "N_r": nr,
            "N_phi": np_ang,
            "R_dom": float(R_dom),
            "euler": euler_recs,
            "viscous_tau050": visc_recs,
            "stokes_tau1": sb_recs,
            "fold_sweeps": fold_sweeps,
            "sens_at_eps0": sens_zero,
            "dalpha_max_fold_deps0_fd": d_amax_deps0,
        }

    # Track A1 + A2: Primary (40, 32, R_dom=20.0)
    primary = _run_grid_sweep(40, 32, 20.0, EPS_HOMOTOPY, EPS_FOLD, "primary_40x32_R20")

    # Track A3a: multi-resolution finer resolution (48, 36, R_dom=20.0)
    multigrid_finer = _run_grid_sweep(
        48, 36, 20.0, (0.0, 0.010, 0.020), (0.0, 0.010), "multigrid_48x36_R20"
    )

    # Track A3b: Domain-radius scaling R_dom in {15.0, 20.0, 30.0} on (40, 32) for Euler eps=0 + dc_l/deps|_0
    rdom_scaling: list[dict[str, Any]] = []
    for Rd in (15.0, 20.0, 30.0):
        if Rd == 20.0:
            r0 = primary["euler"][0]
            s0 = primary["sens_at_eps0"]["euler"]
        else:
            mod_r = CylindricalWallPolarModel(
                40,
                32,
                L_R_FINITE,
                P_STRETCH_FINITE,
                R_dom=Rd,
                eps=0.0,
                beta_far=BETA_FAR,
                angular_map=ANGULAR_MAP,
                angular_gamma=ANGULAR_GAMMA,
                angular_kte_alpha=ANGULAR_KTE_ALPHA,
                need_fractional=False,
            )
            xg = mod_r.interpolate_from_unbounded(
                m64, ref2d["om_eul"], ref2d["xi_eul"], ref2d["h_eul"], ref2d["cl_eul"]
            )
            xs, r0 = _lock_point_record(mod_r, xg, 0.0)
            s0 = mod_r.compute_eps_sensitivity(xs, 0.0)
            del mod_r
            gc.collect()
        entry = {
            "R_dom": float(Rd),
            "c_l_0": float(r0["c_l"]),
            "alpha_0": float(r0["alpha"]),
            "residual_inf": float(r0["residual_inf"]),
            "dc_l_deps_0": float(s0["dc_l_deps"]),
            "dalpha_deps_0": float(s0["dalpha_deps"]),
            "cl_diff_vs_unbounded": float(abs(r0["c_l"] - ref2d["cl_eul"])),
        }
        rdom_scaling.append(entry)
        print(
            f"  [R_dom={Rd:4.1f}] c_l(0)={entry['c_l_0']:.7f} (delta={entry['cl_diff_vs_unbounded']:.3e}), "
            f"dc_l/deps|_0={entry['dc_l_deps_0']:+.5f}, dal/deps|_0={entry['dalpha_deps_0']:+.5f}"
        )

    # Power-law slope fit log|dc_l/deps|_0 vs log(R_dom)
    r_arr = np.array([e["R_dom"] for e in rdom_scaling], dtype=np.float64)
    s_arr = np.array([abs(e["dc_l_deps_0"]) for e in rdom_scaling], dtype=np.float64)
    gamma_dom, intercept_dom = np.polyfit(np.log(r_arr), np.log(s_arr), 1)
    theory_exp = 1.0 - 1.0 / float(ref2d["cl_eul"])
    print(f"  Matched-asymptotic scaling: |dc_l/deps|_0 ~ R_dom^{gamma_dom:.3f} (theory 1 - 1/c_l = {theory_exp:.3f})")

    # multi-resolution resolution comparisons (40,32) vs (48,36) at matched eps
    p_e_map = {r["eps"]: r for r in primary["euler"]}
    p_v_map = {r["eps"]: r for r in primary["viscous_tau050"]}
    p_s_map = {r["eps"]: r for r in primary["stokes_tau1"]}
    p_f_map = {r["eps"]: r["fold"]["alpha_max"] for r in primary["fold_sweeps"]}
    r4_diffs: list[dict[str, float]] = []
    for rec_e in multigrid_finer["euler"]:
        ep = rec_e["eps"]
        d_cl = abs(rec_e["c_l"] - p_e_map[ep]["c_l"])
        r4_diffs.append({"branch": "euler", "eps": ep, "diff_cl": d_cl, "rel_diff_cl": d_cl / rec_e["c_l"], "diff_alpha": abs(rec_e["alpha"] - p_e_map[ep]["alpha"])})
    for rec_v in multigrid_finer["viscous_tau050"]:
        ep = rec_v["eps"]
        d_cl = abs(rec_v["c_l"] - p_v_map[ep]["c_l"])
        r4_diffs.append({"branch": "visc_050", "eps": ep, "diff_cl": d_cl, "rel_diff_cl": d_cl / rec_v["c_l"], "diff_alpha": abs(rec_v["alpha"] - p_v_map[ep]["alpha"])})
    for rec_s in multigrid_finer["stokes_tau1"]:
        ep = rec_s["eps"]
        d_cl = abs(rec_s["c_l"] - p_s_map[ep]["c_l"])
        r4_diffs.append({"branch": "stokes_sb", "eps": ep, "diff_cl": d_cl, "rel_diff_cl": d_cl / rec_s["c_l"], "diff_alpha": abs(rec_s["alpha"] - p_s_map[ep]["alpha"])})
    for f_rec in multigrid_finer["fold_sweeps"]:
        ep = f_rec["eps"]
        da = abs(f_rec["fold"]["alpha_max"] - p_f_map[ep])
        r4_diffs.append({"branch": "fold_amax", "eps": ep, "diff_cl": 0.0, "rel_diff_cl": 0.0, "diff_alpha": da})

    # Track A3c: multi-resolution explicit mapping-scale cross-check (L_r = 5.0 vs L_r = 4.0) on (40, 32) at eps = 0.010
    mod_lr5 = CylindricalWallPolarModel(
        40,
        32,
        5.0,
        P_STRETCH_FINITE,
        R_dom=20.0,
        eps=0.010,
        beta_far=BETA_FAR,
        angular_map=ANGULAR_MAP,
        angular_gamma=ANGULAR_GAMMA,
        angular_kte_alpha=ANGULAR_KTE_ALPHA,
        refine_steps=3,
        need_fractional=True,
    )
    multigrid_map_scale_Lr5: list[dict[str, Any]] = []
    for br_name, tau_b, ref_map, om_g, xi_g, h_g, cl_g in (
        ("euler", 0.0, p_e_map, ref2d["om_eul"], ref2d["xi_eul"], ref2d["h_eul"], ref2d["cl_eul"]),
        ("visc_050", 0.50, p_v_map, ref2d["om_tau05"], ref2d["xi_tau05"], ref2d["h_tau05"], ref2d["cl_05"]),
        ("stokes_sb", 1.0, p_s_map, ref2d["om_sb"], ref2d["xi_sb"], ref2d["h_sb"], ref2d["cl_sb"]),
    ):
        xg_b = mod_lr5.interpolate_from_unbounded(m64, om_g, xi_g, h_g, cl_g)
        _, rec_b = _lock_point_record(mod_lr5, xg_b, tau_b)
        d_cl = abs(rec_b["c_l"] - ref_map[0.010]["c_l"])
        rel_cl = d_cl / rec_b["c_l"]
        d_al = abs(rec_b["alpha"] - ref_map[0.010]["alpha"])
        multigrid_map_scale_Lr5.append(
            {
                "branch": br_name,
                "eps": 0.010,
                "tau": tau_b,
                "c_l": rec_b["c_l"],
                "alpha": rec_b["alpha"],
                "residual_inf": rec_b["residual_inf"],
                "cond_est": rec_b["cond_est"],
                "diff_cl": float(d_cl),
                "rel_diff_cl": float(rel_cl),
                "diff_alpha": float(d_al),
            }
        )
        print(
            f"  [multi-resolution L_r=5.0 vs 4.0 | {br_name:9s} eps=0.010] cl={rec_b['c_l']:.6f} "
            f"(rel_d_cl={rel_cl:.2e}, d_alpha={d_al:.2e}, ||F||={rec_b['residual_inf']:.1e})"
        )
    del mod_lr5
    gc.collect()

    max_r4_cl = float(max(d["diff_cl"] for d in r4_diffs))
    max_r4_rel_cl = float(max(d["rel_diff_cl"] for d in r4_diffs))
    max_r4_al = float(max(d["diff_alpha"] for d in r4_diffs))
    max_map_scale_al = float(max(r["diff_alpha"] for r in multigrid_map_scale_Lr5))
    max_map_scale_rel_cl = float(max(r["rel_diff_cl"] for r in multigrid_map_scale_Lr5))
    all_pa_recs = (
        primary["euler"]
        + primary["viscous_tau050"]
        + primary["stokes_tau1"]
        + multigrid_finer["euler"]
        + multigrid_finer["viscous_tau050"]
        + multigrid_finer["stokes_tau1"]
        + multigrid_map_scale_Lr5
    )
    finite_conds = [float(r["cond_est"]) for r in all_pa_recs if np.isfinite(r["cond_est"])]
    max_jac_cond = float(max(finite_conds)) if finite_conds else float("nan")
    max_res_a = float(
        max(
            [r["residual_inf"] for r in all_pa_recs]
            + [r["max_residual_inf"] for r in primary["fold_sweeps"]]
            + [r["max_residual_inf"] for r in multigrid_finer["fold_sweeps"]]
            + [e["residual_inf"] for e in rdom_scaling]
        )
    )
    print(
        f"  Part A summary: max||F||={max_res_a:.2e}, max_cond={max_jac_cond:.2e}, "
        f"multi-resolution max|d_cl|={max_r4_cl:.3e} (rel={max_r4_rel_cl:.3e}), max|d_alpha|={max_r4_al:.3e}, "
        f"MapScale(L_r=5) max|d_alpha|={max_map_scale_al:.3e}"
    )

    # Store NPZ arrays for plotting
    arrays["pa_eps"] = np.array([r["eps"] for r in primary["euler"]], dtype=np.float64)
    arrays["pa_eul_alpha"] = np.array([r["alpha"] for r in primary["euler"]], dtype=np.float64)
    arrays["pa_eul_cl"] = np.array([r["c_l"] for r in primary["euler"]], dtype=np.float64)
    arrays["pa_visc_alpha"] = np.array([r["alpha"] for r in primary["viscous_tau050"]], dtype=np.float64)
    arrays["pa_visc_cl"] = np.array([r["c_l"] for r in primary["viscous_tau050"]], dtype=np.float64)
    arrays["pa_sb_alpha"] = np.array([r["alpha"] for r in primary["stokes_tau1"]], dtype=np.float64)
    arrays["pa_sb_cl"] = np.array([r["c_l"] for r in primary["stokes_tau1"]], dtype=np.float64)
    arrays["pa_fold_eps"] = np.array([f["eps"] for f in primary["fold_sweeps"]], dtype=np.float64)
    arrays["pa_fold_amax"] = np.array([f["fold"]["alpha_max"] for f in primary["fold_sweeps"]], dtype=np.float64)
    arrays["pa_fold_tau"] = np.array([f["fold"]["tau_at_fold"] for f in primary["fold_sweeps"]], dtype=np.float64)
    arrays["pa_rdom"] = r_arr
    arrays["pa_rdom_dcl_deps"] = s_arr

    part_a = {
        "primary": primary,
        "multigrid_finer": multigrid_finer,
        "multigrid_map_scale_Lr5": multigrid_map_scale_Lr5,
        "rdom_scaling": rdom_scaling,
        "rdom_powerlaw_fit": {
            "gamma_empirical": float(gamma_dom),
            "theory_one_minus_inv_cl": float(theory_exp),
            "prefactor": float(np.exp(intercept_dom)),
        },
        "multigrid_diffs": r4_diffs,
        "max_multigrid_diff_cl": max_r4_cl,
        "max_multigrid_rel_diff_cl": max_r4_rel_cl,
        "max_multigrid_diff_alpha": max_r4_al,
        "max_map_scale_diff_alpha": max_map_scale_al,
        "max_map_scale_rel_cl": max_map_scale_rel_cl,
        "max_jacobian_cond": max_jac_cond,
        "max_residual_inf": max_res_a,
    }
    return part_a, arrays


def run_part_b_3d_imex(ref2d: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run paired 3D cylindrical vs 2D flat-wall solid-cylinder IMEX ARS(2,2,2) blowup tests."""
    print("\n" + "=" * 74)
    print("PART B: PHYSICAL 3D SOLID-CYLINDER (r in [0, 1]) IMEX BLOWUP TEST")
    print("=" * 74)
    m64 = ref2d["m64"]
    t_frac_end = 0.12
    chks = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12)

    configs: list[tuple[str, int, int, float, str, float, bool]] = []
    # Primary (64, 64), dt_frac = 5e-4 (8 runs)
    for reg in ("viscous", "euler"):
        for eps0 in (0.02, 0.04):
            for cyl in (True, False):
                configs.append(("primary_64", 64, 64, 5e-4, reg, eps0, cyl))
    # multi-resolution spatial (48, 48), dt_frac = 5e-4 (5 runs)
    for eps0 in (0.02, 0.04):
        for cyl in (True, False):
            configs.append(("r4_spatial_48", 48, 48, 5e-4, "viscous", eps0, cyl))
    configs.append(("r4_spatial_48", 48, 48, 5e-4, "euler", 0.04, True))
    # multi-resolution temporal (64, 64), dt_frac = 2.5e-4 (1 run)
    configs.append(("r4_temporal_dt2", 64, 64, 2.5e-4, "viscous", 0.04, True))

    solvers: dict[tuple[int, bool], Cylindrical3DAxisymIMEX] = {}
    runs: list[dict[str, Any]] = []
    final_fields: dict[tuple[str, int, float, str, float, bool], tuple[np.ndarray, Cylindrical3DAxisymIMEX]] = {}

    for cfg_tag, nr, nz, dt_frac, reg, eps0, cyl in configs:
        key_s = (nr, cyl)
        if key_s not in solvers:
            solvers[key_s] = Cylindrical3DAxisymIMEX(
                N_r=nr, N_z=nz, Z_max=1.0, gamma_r=2.5, gamma_z=2.5, cylindrical=cyl
            )
        sim = solvers[key_s]
        if reg == "viscous":
            om_src, xi_src, h_src, cl_src = (
                ref2d["om_tau05"],
                ref2d["xi_phys05"],
                ref2d["h_phys05"],
                ref2d["cl_05"],
            )
            nu_phys = 1.0
        else:
            om_src, xi_src, h_src, cl_src = (
                ref2d["om_eul"],
                ref2d["xi_eul"],
                ref2d["h_eul"],
                ref2d["cl_eul"],
            )
            nu_phys = 0.0

        om0, s0, _, meta = sim.build_wall_localized_ic(m64, om_src, xi_src, h_src, cl_src, ell0=eps0)
        T0 = meta["T0"]
        al_phys = 0.5 / cl_src
        res = sim.integrate_imex(
            om0,
            s0,
            nu_phys=nu_phys,
            alpha=al_phys,
            dt=dt_frac * T0,
            t_end=t_frac_end * T0,
            T0=T0,
            ell0=eps0,
            checkpoints_frac=chks,
        )
        run_id = (cfg_tag, nr, dt_frac, reg, eps0, cyl)
        final_fields[run_id] = (res["om_theta_final"], sim)
        rec = {
            "config": cfg_tag,
            "N_r": nr,
            "N_z": nz,
            "dt_frac": dt_frac,
            "regime": reg,
            "eps0": eps0,
            "cylindrical": cyl,
            "T0": float(T0),
            "c_l_ref": float(cl_src),
            "alpha": float(al_phys),
            "nu_phys": float(nu_phys),
            "max_chi_at_axis_r0": meta["max_chi_at_axis_r0"],
            "max_chi_at_zmax": meta["max_chi_at_zmax"],
            "max_div_err": res["max_div_err"],
            "final_amp_ratio": res["final_amp_ratio"],
            "final_exact_2d_amp": res["final_exact_2d_amp"],
            "final_amp_rel_err_2d": res["final_amp_rel_err_2d"],
            "final_wall_slope_ratio": res["final_wall_slope_ratio"],
            "final_z_peak_ratio": res["final_z_peak_ratio"],
            "final_ell_eff_ratio": res["final_ell_eff_ratio"],
            "checkpoints": res["checkpoints"],
        }
        runs.append(rec)
        kind = "3D-Cyl" if cyl else "2D-Flat"
        print(
            f"  [{cfg_tag:15s} | {kind:7s} | {reg:7s} eps0={eps0:.2f}] "
            f"amp={rec['final_amp_ratio']:.5f} (2Dlaw={rec['final_exact_2d_amp']:.5f}, "
            f"rel={rec['final_amp_rel_err_2d']:.2e}) | slope={rec['final_wall_slope_ratio']:.4f} | "
            f"div={rec['max_div_err']:.2e}"
        )

    # Compute paired 3D-vs-2D core deviations on rho <= 3.0
    pairs: list[dict[str, Any]] = []
    for cfg_tag, nr, dt_frac, reg, eps0 in (
        ("primary_64", 64, 5e-4, "viscous", 0.02),
        ("primary_64", 64, 5e-4, "viscous", 0.04),
        ("primary_64", 64, 5e-4, "euler", 0.02),
        ("primary_64", 64, 5e-4, "euler", 0.04),
        ("r4_spatial_48", 48, 5e-4, "viscous", 0.02),
        ("r4_spatial_48", 48, 5e-4, "viscous", 0.04),
    ):
        f3, sim3 = final_fields[(cfg_tag, nr, dt_frac, reg, eps0, True)]
        f2, _ = final_fields[(cfg_tag, nr, dt_frac, reg, eps0, False)]
        rho_g = np.hypot(sim3.ZZ / eps0, (1.0 - sim3.RR) / eps0)
        core = rho_g <= 3.0
        dev_core = float(np.linalg.norm(f3[core] - f2[core]) / max(np.linalg.norm(f2[core]), 1e-30))
        dev_core_inf = float(np.max(np.abs(f3[core] - f2[core])) / max(np.max(np.abs(f2[core])), 1e-30))
        r3 = next(r for r in runs if (r["config"], r["N_r"], r["dt_frac"], r["regime"], r["eps0"], r["cylindrical"]) == (cfg_tag, nr, dt_frac, reg, eps0, True))
        r2 = next(r for r in runs if (r["config"], r["N_r"], r["dt_frac"], r["regime"], r["eps0"], r["cylindrical"]) == (cfg_tag, nr, dt_frac, reg, eps0, False))
        p_rec = {
            "config": cfg_tag,
            "N_r": nr,
            "regime": reg,
            "eps0": eps0,
            "core_dev_l2": dev_core,
            "core_dev_inf": dev_core_inf,
            "amp_3d": r3["final_amp_ratio"],
            "amp_2d": r2["final_amp_ratio"],
            "amp_diff_3d_2d": float(r3["final_amp_ratio"] - r2["final_amp_ratio"]),
            "slope_diff_3d_2d": float(r3["final_wall_slope_ratio"] - r2["final_wall_slope_ratio"]),
        }
        pairs.append(p_rec)
        print(
            f"  [Pair {cfg_tag:13s} | {reg:7s} eps0={eps0:.2f}] core_dev_L2={dev_core:.5f}, "
            f"amp(3D-2D)={p_rec['amp_diff_3d_2d']:+.5f}"
        )

    # Scaling & multi-resolution convergence checks
    def _get_pair(cfg: str, reg: str, ep: float) -> dict[str, Any]:
        return next(p for p in pairs if p["config"] == cfg and p["regime"] == reg and p["eps0"] == ep)

    def _get_run(cfg: str, reg: str, ep: float, cyl: bool) -> dict[str, Any]:
        return next(
            r
            for r in runs
            if r["config"] == cfg and r["regime"] == reg and r["eps0"] == ep and r["cylindrical"] == cyl
        )

    scale_visc = _get_pair("primary_64", "viscous", 0.04)["core_dev_l2"] / _get_pair("primary_64", "viscous", 0.02)["core_dev_l2"]
    scale_eul = _get_pair("primary_64", "euler", 0.04)["core_dev_l2"] / _get_pair("primary_64", "euler", 0.02)["core_dev_l2"]

    r4_spatial_amp_diff = max(
        abs(_get_run("primary_64", "viscous", 0.02, True)["final_amp_ratio"] - _get_run("r4_spatial_48", "viscous", 0.02, True)["final_amp_ratio"]),
        abs(_get_run("primary_64", "viscous", 0.04, True)["final_amp_ratio"] - _get_run("r4_spatial_48", "viscous", 0.04, True)["final_amp_ratio"]),
        abs(_get_run("primary_64", "euler", 0.04, True)["final_amp_ratio"] - _get_run("r4_spatial_48", "euler", 0.04, True)["final_amp_ratio"]),
    )
    r4_spatial_dev_diff = abs(
        _get_pair("primary_64", "viscous", 0.04)["core_dev_l2"] - _get_pair("r4_spatial_48", "viscous", 0.04)["core_dev_l2"]
    )
    r4_temporal_amp_diff = abs(
        _get_run("primary_64", "viscous", 0.04, True)["final_amp_ratio"]
        - _get_run("r4_temporal_dt2", "viscous", 0.04, True)["final_amp_ratio"]
    )
    print(
        f"  O(eps0) scaling dev(0.04)/dev(0.02): visc={scale_visc:.3f}, eul={scale_eul:.3f} | "
        f"multi-resolution max amp diff=(spatial:{r4_spatial_amp_diff:.2e}, dt:{r4_temporal_amp_diff:.2e}), dev diff={r4_spatial_dev_diff:.2e}"
    )

    arrays: dict[str, np.ndarray] = {
        "pb_chk_frac": np.array(chks, dtype=np.float64),
        "pb_exact_2d_amp": np.array([1.0 / (1.0 - f) for f in chks], dtype=np.float64),
    }
    for reg in ("viscous", "euler"):
        for ep in (0.02, 0.04):
            for cyl in (True, False):
                rr = _get_run("primary_64", reg, ep, cyl)
                tag = f"pb_{reg}_eps{int(round(ep*100)):02d}_{'3d' if cyl else '2d'}"
                arrays[f"{tag}_amp"] = np.array([c["amp_ratio"] for c in rr["checkpoints"]], dtype=np.float64)
                arrays[f"{tag}_slope"] = np.array([c["wall_slope_ratio"] for c in rr["checkpoints"]], dtype=np.float64)

    part_b = {
        "t_end_frac_T0": t_frac_end,
        "checkpoints_frac": list(chks),
        "runs": runs,
        "paired_core_deviations": pairs,
        "scaling_dev_004_over_002": {
            "viscous": float(scale_visc),
            "euler": float(scale_eul),
        },
        "multigrid_checks": {
            "max_spatial_amp_diff": float(r4_spatial_amp_diff),
            "spatial_core_dev_diff": float(r4_spatial_dev_diff),
            "temporal_amp_diff": float(r4_temporal_amp_diff),
        },
        "max_div_err_all": float(max(r["max_div_err"] for r in runs)),
        "max_div_err_64": float(max(r["max_div_err"] for r in runs if r["N_r"] == 64)),
    }
    return part_b, arrays


def make_figure(out: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    """Create 4-panel Q1 publication figure paper/figures/fig07_3d_cylindrical_wall.{pdf,png}."""
    pa = out["part_a"]
    pb = out["part_b"]
    plt.rcParams.update(
        {
            "font.size": 8.6,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.6,
            "legend.fontsize": 7.2,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), constrained_layout=True)

    # Panel (a): Curvature homotopy alpha(eps) across Euler, Viscous, SB, and Fold ceiling
    ax = axes[0, 0]
    eps_arr = arrays["pa_eps"]
    ax.plot(eps_arr, arrays["pa_eul_alpha"], "o-", color="#1b4f72", lw=2.0, ms=5.0, label=r"Euler ($\tau=0$)")
    ax.plot(eps_arr, arrays["pa_visc_alpha"], "s-", color="#117a65", lw=2.0, ms=5.0, label=r"Viscous ($\tau=0.50$)")
    ax.plot(eps_arr, arrays["pa_sb_alpha"], "^--", color="#7d3c98", lw=1.9, ms=5.2, label=r"Stokes-Boussinesq ($\tau=1$)")
    ax.plot(arrays["pa_fold_eps"], arrays["pa_fold_amax"], "D-", color="#c0392b", lw=2.1, ms=5.5, label=r"Global ceiling $\alpha_{\max}(\varepsilon) = \max_{\tau\in[0,1]}\alpha(\tau;\varepsilon)$")

    # multi-resolution (48, 36) open overlays
    r4 = pa["multigrid_finer"]
    ax.plot([r["eps"] for r in r4["euler"]], [r["alpha"] for r in r4["euler"]], "o", mfc="none", mec="#1b4f72", ms=8.5, mew=1.4, label=r"Multi-grid $(48\times 36)$")
    ax.plot([r["eps"] for r in r4["viscous_tau050"]], [r["alpha"] for r in r4["viscous_tau050"]], "s", mfc="none", mec="#117a65", ms=8.5, mew=1.4)
    ax.plot([f["eps"] for f in r4["fold_sweeps"]], [f["fold"]["alpha_max"] for f in r4["fold_sweeps"]], "D", mfc="none", mec="#c0392b", ms=8.5, mew=1.4)

    dal_e = pa["primary"]["sens_at_eps0"]["euler"]["dalpha_deps"]
    dal_s = pa["primary"]["sens_at_eps0"]["stokes_sb"]["dalpha_deps"]
    ax.text(
        0.04,
        0.06,
        f"$R_{{\\mathrm{{dom}}}}=20.0$, $\\|F\\|_\\infty < 10^{{-12}}$\n"
        f"$d\\alpha_{{\\mathrm{{Eul}}}}/d\\varepsilon|_0 = {dal_e:+.3f}$\n"
        f"$d\\alpha_{{\\mathrm{{SB}}}}/d\\varepsilon|_0 = {dal_s:+.3f}$\n"
        f"Max $|\\Delta\\alpha_{{40\\to 48}} \\leq {pa['max_multigrid_diff_alpha']:.1e}$",
        transform=ax.transAxes,
        fontsize=7.3,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.78", alpha=0.94),
    )
    ax.set_xlabel(r"Dimensionless wall curvature $\varepsilon = \ell / R_{\mathrm{cyl}}$")
    ax.set_ylabel(r"Self-similar exponent $\alpha = 1/(2c_l)$")
    ax.set_title(r"(a) 3D Cylindrical-Wall Curvature Homotopy ($\varepsilon : 0 \to 0.025$)")
    ax.set_ylim(0.1520, 0.1785)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.94)

    # Panel (b): Full homotopy curves alpha(tau; eps) for eps in [0, 0.020]
    ax = axes[0, 1]
    colors_b = ["#1b4f72", "#2874a6", "#117a65", "#d35400", "#c0392b"]
    for idx, fsw in enumerate(pa["primary"]["fold_sweeps"]):
        ep = fsw["eps"]
        ax.plot(fsw["taus"], fsw["alphas"], "o-", color=colors_b[idx % len(colors_b)], lw=1.7, ms=4.0, label=rf"$\varepsilon = {ep:.3f}$ ($\alpha_{{\max}}={fsw['fold']['alpha_max']:.5f}$)")
        ax.plot(fsw["fold"]["tau_at_fold"], fsw["fold"]["alpha_max"], "*", color=colors_b[idx % len(colors_b)], ms=10.5, mec="k", mew=0.6)
    ax.set_xlabel(r"Viscous homotopy $\tau = \hat{\nu}/(1+\hat{\nu})$")
    ax.set_ylabel(r"Exponent $\alpha(\tau; \varepsilon)$")
    ax.set_title(r"(b) Full Homotopy Curves $\alpha(\tau; \varepsilon)$ & Ceiling Transfer ($\tau \in [0, 1]$)")
    ax.set_ylim(0.1528, 0.1715)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="lower left", ncol=2, fontsize=6.7, framealpha=0.94)

    # Panel (c): Matched-Asymptotic Domain-Radius Scaling |dc_l/deps|_0 vs R_dom
    ax = axes[1, 0]
    r_doms = arrays["pa_rdom"]
    dcl_vals = arrays["pa_rdom_dcl_deps"]
    fit = pa["rdom_powerlaw_fit"]
    ax.loglog(r_doms, dcl_vals, "o", color="#1b4f72", ms=7.0, label=r"Exact sensitivity $|dc_l/d\varepsilon|_0|(R_{\mathrm{dom}})$")
    r_line = np.linspace(13.5, 33.0, 60)
    ax.loglog(r_line, fit["prefactor"] * (r_line ** fit["gamma_empirical"]), "-", color="#c0392b", lw=1.8, label=rf"Power-law fit $\propto R_{{\mathrm{{dom}}}}^{{{fit['gamma_empirical']:.3f}}}$")
    th_pref = dcl_vals[1] / (r_doms[1] ** fit["theory_one_minus_inv_cl"])
    ax.loglog(r_line, th_pref * (r_line ** fit["theory_one_minus_inv_cl"]), "--", color="0.35", lw=1.5, label=rf"Asymptotic slope $1 - 1/c_l = {fit['theory_one_minus_inv_cl']:.3f}$")
    for rd, dv in zip(r_doms, dcl_vals):
        ax.annotate(f"R={int(rd)}\n{dv:.2f}", (rd, dv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.2)
    ax.set_xlim(13.5, 33.5)
    ax.set_ylim(dcl_vals.min() * 0.80, dcl_vals.max() * 1.25)
    ax.set_xlabel(r"Outer cutoff radius $R_{\mathrm{dom}}$")
    ax.set_ylabel(r"Linear curvature sensitivity $|dc_l/d\varepsilon|_0|$")
    ax.set_title(r"(c) Matched-Asymptotic Scaling of Curvature Drift with $R_{\mathrm{dom}}$")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="lower right", framealpha=0.93)

    # Panel (d): Physical 3D Solid-Cylinder IMEX Blowup Test + Core Deviation Inset
    ax = axes[1, 1]
    t_ch = np.concatenate([[0.0], arrays["pb_chk_frac"]])
    ex_amp = np.concatenate([[1.0], arrays["pb_exact_2d_amp"]])
    ax.plot(t_ch, ex_amp, "k--", lw=2.0, label=r"Exact 2D blowup law $(1 - t/T_0)^{-1}$")
    ax.plot(t_ch, np.concatenate([[1.0], arrays["pb_viscous_eps02_2d_amp"]]), ":", color="#117a65", lw=1.8, label=r"2D flat wall ($\alpha=0.1717, \nu=1, \varepsilon_0=0.02$)")
    ax.plot(t_ch, np.concatenate([[1.0], arrays["pb_viscous_eps02_3d_amp"]]), "o-", color="#117a65", lw=1.8, ms=4.5, label=r"3D cylinder ($\alpha=0.1717, \nu=1, \varepsilon_0=0.02$)")
    ax.plot(t_ch, np.concatenate([[1.0], arrays["pb_viscous_eps04_3d_amp"]]), "s-", color="#c0392b", lw=1.8, ms=4.5, label=r"3D cylinder ($\alpha=0.1717, \nu=1, \varepsilon_0=0.04$)")
    ax.plot(t_ch, np.concatenate([[1.0], arrays["pb_euler_eps04_3d_amp"]]), "^--", color="#2874a6", lw=1.7, ms=4.5, label=r"3D cylinder Euler ($\nu=0, \varepsilon_0=0.04$)")

    ax.set_xlabel(r"Physical time $t / T_0$")
    ax.set_ylabel(r"Vorticity amplification $\max|\omega^\theta(t)| / \max|\omega^\theta(0)|$")
    ax.set_title(r"(d) Physical 3D Solid-Cylinder ($r \in [0, 1]$) IMEX ARS(2,2,2) Blowup Test")
    y_top = max(1.205, float(np.max(arrays["pb_viscous_eps04_3d_amp"])) * 1.02)
    ax.set_ylim(0.968, y_top)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper left", framealpha=0.94)

    # Clean inset in lower-right showing O(eps0) core curvature deviation (kept strictly below trajectories)
    ax_in = ax.inset_axes([0.52, 0.08, 0.45, 0.29])
    pairs = pb["paired_core_deviations"]
    p_v = [next(p["core_dev_l2"] for p in pairs if p["config"] == "primary_64" and p["regime"] == "viscous" and p["eps0"] == ep) for ep in (0.02, 0.04)]
    p_e = [next(p["core_dev_l2"] for p in pairs if p["config"] == "primary_64" and p["regime"] == "euler" and p["eps0"] == ep) for ep in (0.02, 0.04)]
    p_r4 = [next(p["core_dev_l2"] for p in pairs if p["config"] == "r4_spatial_48" and p["regime"] == "viscous" and p["eps0"] == ep) for ep in (0.02, 0.04)]
    ax_in.plot([0.0, 0.02, 0.04], [0.0] + p_v, "o-", color="#c0392b", ms=4.5, lw=1.5, label=r"Viscous ($\alpha=0.1717$)")
    ax_in.plot([0.0, 0.02, 0.04], [0.0] + p_e, "^--", color="#2874a6", ms=4.5, lw=1.3, label=r"Euler ($\nu=0$)")
    ax_in.plot([0.02, 0.04], p_r4, "s", mfc="none", mec="k", ms=6.5, label="48x48")
    ax_in.set_title(r"Core 3D$-$2D Dev ($\rho \leq 3$)", fontsize=7.3, pad=2.0)
    ax_in.set_xlabel(r"$\varepsilon_0 = \ell_0 / R_{\mathrm{cyl}}$", fontsize=7.0, labelpad=1.0)
    ax_in.set_ylabel(r"$\|\Delta \omega^\theta\|_2 / \|\omega^\theta_{\mathrm{2D}}\|_2$", fontsize=7.0, labelpad=1.0)
    ax_in.tick_params(labelsize=6.6)
    ax_in.grid(True, ls=":", alpha=0.45)
    ax_in.legend(loc="upper left", fontsize=6.0, framealpha=0.9)

    (lambda *a, **k: None)(
        "study: 3D Cylindrical-Wall Axisymmetric Luo-Hou Curvature Homotopy & Physical Solid-Cylinder IMEX Test",
        fontsize=10.6,
        fontweight="bold",
    )
    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF, bbox_inches="tight")
    fig.savefig(FIG_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {FIG_PDF} and {FIG_PNG}")


def run_experiment() -> None:
    t0 = time.perf_counter()
    ref2d = _load_locked_2d_reference()
    part_a, arrays_a = run_part_a_homotopy(ref2d)
    part_b, arrays_b = run_part_b_3d_imex(ref2d)

    all_pa_locked = bool(part_a["max_residual_inf"] < STRICT_RESIDUAL_TOL)
    r4_hom_ok = bool(
        part_a["max_multigrid_rel_diff_cl"] < 5e-3
        and part_a["max_multigrid_diff_alpha"] < 1e-3
        and part_a["max_map_scale_rel_cl"] < 5e-3
        and part_a["max_map_scale_diff_alpha"] < 1e-3
    )
    all_pb_done = bool(len(part_b["runs"]) == 14 and part_b["max_div_err_all"] < 5e-3 and part_b["max_div_err_64"] < 1e-3)
    pb_focus_ok = bool(
        all(
            r["final_amp_ratio"] > 1.05 and r["final_wall_slope_ratio"] > 1.20
            for r in part_b["runs"]
            if r["config"] == "primary_64"
        )
    )
    pb_r4_ok = bool(
        part_b["multigrid_checks"]["max_spatial_amp_diff"] < 5e-3
        and part_b["multigrid_checks"]["spatial_core_dev_diff"] < 5e-3
        and part_b["multigrid_checks"]["temporal_amp_diff"] < 5e-3
    )
    sc_v = part_b["scaling_dev_004_over_002"]["viscous"]
    sc_e = part_b["scaling_dev_004_over_002"]["euler"]
    pb_scale_ok = bool(1.4 <= sc_v <= 2.6 and 1.4 <= sc_e <= 2.6)

    validated = bool(all_pa_locked and r4_hom_ok and all_pb_done and pb_focus_ok and pb_r4_ok and pb_scale_ok)
    out: dict[str, Any] = {
        "experiment": RUN_NAME,
        "validated": validated,
        "parameters": {
            "eps_homotopy": list(EPS_HOMOTOPY),
            "eps_fold": list(EPS_FOLD),
            "tau_fold_grid": list(TAU_FOLD_GRID),
            "primary_polar_grid": [40, 32, 20.0],
            "multigrid_polar_grid": [48, 36, 20.0],
            "multigrid_map_scale_L_r": [4.0, 5.0],
            "rdom_values": [15.0, 20.0, 30.0],
            "imex_primary_grid": [64, 64],
            "imex_multigrid_grid": [48, 48],
            "imex_t_end_frac_T0": 0.12,
        },
        "elapsed_sec": float(time.perf_counter() - t0),
        "peak_rss_mb": _rss_mb(),
        "residual_inf": float(part_a["max_residual_inf"]),
        "jacobian_cond": float(part_a["max_jacobian_cond"]),
        "gates": {
            "all_part_a_locked_lt_1e12": all_pa_locked,
            "multigrid_homotopy_grid_converged": r4_hom_ok,
            "all_part_b_completed": all_pb_done,
            "part_b_focusing_amplification": pb_focus_ok,
            "part_b_multigrid_converged": pb_r4_ok,
            "part_b_eps_linear_scaling": pb_scale_ok,
        },
        "part_a": part_a,
        "part_b": part_b,
        "provenance": get_code_provenance(REPO_ROOT),
    }

    arrays_all = {**arrays_a, **arrays_b}
    save_run_artifacts(Path("data"), RUN_NAME, out, arrays_all)
    make_figure(out, arrays_all)
    print(f"\nDONE study in {out['elapsed_sec']:.1f}s (peak RSS {out['peak_rss_mb']:.0f} MB). validated={out['validated']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replot-only", action="store_true", help="Regenerate figures from saved JSON/NPZ.")
    args = parser.parse_args()
    if args.replot_only:
        out = json.loads(RUN_JSON.read_text(encoding="utf-8"))
        npz = np.load(RUN_NPZ)
        make_figure(out, npz)
        return
    run_experiment()


if __name__ == "__main__":
    main()
