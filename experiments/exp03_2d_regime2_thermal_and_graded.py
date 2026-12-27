"""study Step 2b: Regime II (kappa > 0 Thermal Dissipation) Open Corridor Discovery Scan
and Regime I vs Regime II Discovery Figure.

Investigates both curl-free-compatible thermal boundary conditions on R^2_+ (y >= 0):
  - Regime II-A (Insulated wall d_y theta|_{y=0} = 0 => H|_{y=0} = 0):
        F_Om + nu (-Delta_N)^a Omega, F_Xi + kappa (-Delta_N)^a Xi, F_H + kappa (-Delta_D)^a H
  - Regime II-B (Isothermal wall theta|_{y=0} = 0 => Xi|_{y=0} = 0):
        F_Om + nu (-Delta_N)^a Omega, F_Xi + kappa (-Delta_D)^a Xi, F_H + kappa (-Delta_N)^a H

along BOTH Pr = 1 (nu_hat = kappa_hat) and pure-thermal (nu_hat = 0, kappa_hat > 0) paths,
testing all 4 dynamical possibilities (Possibility 0 Fredholm slope, Possibility 1 fold,
Possibility 2 linearized spectrum/Hopf, Possibility 3 wall approach alpha -> 0.25^-)
across multi-resolution grids (48, 32) vs (64, 48) and angular wall-clustering gamma in {1.8, 2.4}.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.boussinesq_2d_polar import Boussinesq2DPolarGradient
from src.boussinesq_2d_polar import FullHypodissipativeBoussinesqPolar, fgmres_solve
from src.io_provenance import get_code_provenance, save_run_artifacts
from src.continuation_fgmres import jvp_complex_step

EULER_FLAGSHIP_NPZ = Path("data/exp01_2d_euler_lock.npz")
CORRIDOR_NPZ = Path("data/exp02_regime1_corridor.npz")
STOKES_PDE_JSON = Path("data/exp02_stokes_and_pde.json")
STOKES_PDE_NPZ = Path("data/exp02_stokes_and_pde.npz")
RUN_NAME = "exp03_regime2_thermal"
FIG_PDF = Path("paper/figures/fig02_regime1_vs_regime2_discovery.pdf")
FIG_PNG = Path("paper/figures/fig02_regime1_vs_regime2_discovery.png")

ANGULAR_MAP = "direct_kte_sinh"
ANGULAR_KTE_ALPHA = 0.91
P_STRETCH = 6.0


def _summarize_spectrum(spec: dict[str, Any]) -> dict[str, Any]:
    """Separate real broken dilation mode (even when > 0.08) from bulk/oscillatory modes."""
    modes = spec.get("modes", [])
    res_non_time = [m for m in modes if m.get("resolved") and not m.get("is_time_sym")]
    dil = spec.get("lambda_dil")
    if dil is None:
        real_cands = [m for m in res_non_time if abs(float(m["imag"])) < 1e-4]
        if real_cands:
            dil = max(real_cands, key=lambda m: float(m.get("sym_dil_overlap", 0.0)))
    bulk_cands = [
        m for m in res_non_time
        if (dil is None or m is not dil) and float(m["imag"]) >= -1e-9
    ]
    bulk = bulk_cands[0] if bulk_cands else None
    return {
        "physical_morse_index": spec["physical_morse_index"],
        "resolved_morse_index": spec["resolved_morse_index"],
        "lambda_time": spec["lambda_time"],
        "lambda_dil": dil,
        "lambda_bulk": bulk,
        "modes": modes,
    }


def _run_regime2a_branch(
    model: FullHypodissipativeBoussinesqPolar,
    x_euler: np.ndarray,
    *,
    pr_ratio: float,
    kappas: tuple[float, ...],
    spec_kappas: tuple[float, ...],
    offgrid_kappas: tuple[float, ...],
    label: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run Regime II-A continuation in kappa_hat >= 0 along nu_hat = pr_ratio * kappa_hat."""
    t0 = time.perf_counter()
    sol0 = model.solve_point(x_euler, 0.0, 0.0, beta_wall=0.0, tol=9e-13, max_iter=12)
    if not sol0.converged:
        raise RuntimeError(f"[{label}] Euler lock failed: ||F||={sol0.residual_inf:.3e}")

    fred = model.compute_fredholm_slope_regime2(sol0.x, pr_ratio=pr_ratio)
    dx_dk_cur = np.asarray(fred["dx_dkappa"], dtype=np.float64).copy()

    def _res_kap(x: np.ndarray, kap: float | complex) -> np.ndarray:
        bw = 1.0 if (np.iscomplexobj(kap) or float(np.real(kap)) > 0.0) else 0.0
        return model.residual_regime2(x, pr_ratio * kap, kap, beta_wall=bw)

    pts_out: list[dict[str, Any]] = []
    states_by_kap: dict[float, np.ndarray] = {}
    x_cur = sol0.x.copy()
    spec_set = set(float(k) for k in spec_kappas)
    og_set = set(float(k) for k in offgrid_kappas)

    for kap in kappas:
        kap_f = float(kap)
        nu_f = pr_ratio * kap_f
        bw = 1.0 if kap_f > 0.0 else 0.0

        if kap_f == 0.0:
            x_cur = sol0.x.copy()
            res_inf = float(sol0.residual_inf)
            it_cnt = sol0.iterations
            gm_cnt = sol0.gmres_iters_total
            da_dkap = float(fred["dalpha_dkappa_0"])
        else:
            x_pred = x_cur + (kap_f - pts_out[-1]["kappa_hat"]) * dx_dk_cur
            cl_p = float(x_pred[-1])
            if not (np.isfinite(cl_p) and 0.55 < cl_p < 25.0):
                x_pred = x_cur.copy()
            sol = model.solve_point(x_pred, nu_f, kap_f, beta_wall=bw, tol=9e-13, max_iter=15)
            if not sol.converged:
                sol = model.solve_point(x_cur, nu_f, kap_f, beta_wall=bw, tol=9e-13, max_iter=18)
            if not sol.converged:
                raise RuntimeError(f"[{label}] failed at kappa={kap_f}: ||F||={sol.residual_inf:.3e}")
            x_cur = sol.x.copy()
            res_inf = float(sol.residual_inf)
            it_cnt = sol.iterations
            gm_cnt = sol.gmres_iters_total

            M_k = model.build_preconditioner_regime2(x_cur, nu_f, kap_f, beta_wall=bw)
            h_cs = 1e-30
            f_p = (np.asarray(_res_kap(x_cur.astype(np.complex128), complex(kap_f, h_cs))).imag / h_cs).astype(
                np.float64
            )
            dx_dk_cur, _, _ = fgmres_solve(
                lambda v, xk=x_cur, kf=kap_f: jvp_complex_step(lambda xx: _res_kap(xx, kf), xk, v, h=h_cs),
                M_k.matvec,
                -f_p,
                rtol=1e-10,
                max_k=60,
            )
            cl_k = float(x_cur[-1])
            dcl_dk = float(dx_dk_cur[-1])
            da_dkap = float(-0.5 * dcl_dk / (cl_k * cl_k))

        states_by_kap[kap_f] = x_cur.copy()
        inc_og = kap_f in og_set
        diag = model.evaluate_diagnostics(x_cur, nu_f, kap_f, beta_wall=bw, include_offgrid=inc_og)
        spec_raw = (
            model.leading_spectrum_regime2(
                x_cur,
                nu_f,
                kap_f,
                beta_wall=bw,
                k=(6 if model.N_r >= 64 else 8),
                sigma=0.5,
                gmres_rtol=(1e-7 if model.N_r >= 64 else 1e-8),
            )
            if kap_f in spec_set
            else None
        )
        spec = _summarize_spectrum(spec_raw) if spec_raw is not None else None

        rec: dict[str, Any] = {
            "kappa_hat": kap_f,
            "nu_hat": nu_f,
            "c_l": diag["c_l"],
            "alpha": diag["alpha"],
            "dalpha_dkappa": da_dkap,
            "residual_inf": res_inf,
            "iterations": int(it_cnt),
            "gmres_iters": int(gm_cnt),
            "omega_max": diag["omega_max"],
            "xi_max": diag["xi_max"],
            "h_max": diag["h_max"],
            "wall_h_max": diag["wall_h_max"],
            "h_col1_max": diag["h_col1_max"],
            "curl_free_inf": diag["curl_free_inf"],
            "curl_free_rel": diag["curl_free_rel"],
            "curl_free_interior_rel": diag["curl_free_interior_rel"],
            "state_tail_ratio": diag["state_tail_ratio"],
            "offgrid_pde_res_core_inf": diag.get("offgrid_pde_res_core_inf"),
            "offgrid_poisson_res_inf": diag.get("offgrid_poisson_res_inf"),
            "spectrum": (
                {
                    "physical_morse_index": spec["physical_morse_index"],
                    "resolved_morse_index": spec["resolved_morse_index"],
                    "lambda_time": spec["lambda_time"],
                    "lambda_dil": spec["lambda_dil"],
                    "lambda_bulk": spec["lambda_bulk"],
                }
                if spec is not None
                else None
            ),
        }
        pts_out.append(rec)
        blk_s = (
            f"bulk={spec['lambda_bulk']['real']:+.4f}{spec['lambda_bulk']['imag']:+.4f}i"
            if (spec and spec["lambda_bulk"])
            else ""
        )
        dil_s = (
            f"dil={spec['lambda_dil']['real']:+.4e}"
            if (spec and spec["lambda_dil"])
            else ""
        )
        m_s = f"m={spec['physical_morse_index']}" if spec else ""
        print(
            f"  [{label}] kap={kap_f:5.3f} nu={nu_f:5.3f}: c_l={diag['c_l']:.7f} al={diag['alpha']:.7f} "
            f"||F||={res_inf:.1e} cf_int={diag['curl_free_interior_rel']:.2e} {m_s} {dil_s} {blk_s}"
        )

    alphas = np.array([p["alpha"] for p in pts_out], dtype=np.float64)
    das = np.array([p["dalpha_dkappa"] for p in pts_out], dtype=np.float64)
    spec_pts = [p for p in pts_out if p["spectrum"] is not None]
    hopf_crossings = []
    for a, b in zip(spec_pts[:-1], spec_pts[1:]):
        ba, bb = a["spectrum"].get("lambda_bulk"), b["spectrum"].get("lambda_bulk")
        if ba and bb:
            ra, rb = float(ba["real"]), float(bb["real"])
            if (ra <= 0.0 < rb) or (ra >= 0.0 > rb):
                hopf_crossings.append({"kap_a": a["kappa_hat"], "kap_b": b["kappa_hat"]})

    max_res = float(max(p["residual_inf"] for p in pts_out))
    fred_clean = {k: v for k, v in fred.items() if k != "dx_dkappa"}
    summary = {
        "thermal_regime": model.thermal_regime,
        "N_r": model.N_r,
        "N_phi": model.N_phi,
        "L_r": model.L_r,
        "angular_gamma": model.ang.gamma,
        "pr_ratio": float(pr_ratio),
        "elapsed_sec": time.perf_counter() - t0,
        "fredholm_slope": fred_clean,
        "all_strictly_converged_lt_1e12": bool(max_res < 1e-12),
        "max_residual_inf": max_res,
        "alpha_0": float(alphas[0]),
        "alpha_min": float(np.min(alphas)),
        "alpha_max": float(np.max(alphas)),
        "strictly_subcritical_monotonic": bool(
            fred["dalpha_dkappa_0"] < 0.0 and np.all(das < 0.0) and np.all(np.diff(alphas) < 0.0)
        ),
        "fold_detected": bool(np.any(das[:-1] * das[1:] <= 0.0)),
        "hopf_crossings": hopf_crossings,
        "morse_index_range": (
            [
                int(min(p["spectrum"]["physical_morse_index"] for p in spec_pts)),
                int(max(p["spectrum"]["physical_morse_index"] for p in spec_pts)),
            ]
            if spec_pts
            else None
        ),
        "points": pts_out,
    }

    arrs: dict[str, np.ndarray] = {
        f"{label}_r": model.rad.r,
        f"{label}_phi_om": model.ang.phi_om,
        f"{label}_phi_h": model.ang.phi_h,
        f"{label}_kappa": np.array([p["kappa_hat"] for p in pts_out], dtype=np.float64),
        f"{label}_nu": np.array([p["nu_hat"] for p in pts_out], dtype=np.float64),
        f"{label}_c_l": np.array([p["c_l"] for p in pts_out], dtype=np.float64),
        f"{label}_alpha": alphas,
        f"{label}_cf_rel": np.array([p["curl_free_rel"] for p in pts_out], dtype=np.float64),
        f"{label}_cf_int_rel": np.array([p["curl_free_interior_rel"] for p in pts_out], dtype=np.float64),
    }
    for kap_tag in (0.0, 0.05, 1.0):
        if kap_tag in states_by_kap:
            om_k, xi_k, h_k, _ = model.unpack(states_by_kap[kap_tag])
            tag = str(kap_tag).replace(".", "p")
            arrs[f"{label}_k{tag}_omega"] = om_k
            arrs[f"{label}_k{tag}_xi"] = xi_k
            arrs[f"{label}_k{tag}_h"] = h_k
    return summary, arrs


def _run_regime2b_diagnostics(
    src_euler: Boussinesq2DPolarGradient,
    om_80: np.ndarray,
    xi_80: np.ndarray,
    h_80: np.ndarray,
    cl_80: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """
    Quantify Regime II-B (isothermal wall Xi|_{y=0} = 0):
      1. Multi-grid / multi-gamma phi_1^{-2 alpha} wall Gibbs scaling diagnostic on Euler profile,
      2. Unconstrained (beta_wall=0) Fredholm slopes & small-kappa checks,
      3. Wall-clamping homotopy (beta_wall: 0 -> 1) at kappa_hat = 0.05 (Pr=1 and nu=0).
    """
    print("\n=== PART B: REGIME II-B (ISOTHERMAL WALL) SCALING & OBSTRUCTION DIAGNOSTIC ===")
    scaling_records: list[dict[str, Any]] = []
    homotopy_records: dict[str, Any] = {}

    for nr, nphi, gam in [(48, 32, 1.8), (48, 32, 2.4), (64, 48, 1.8), (64, 48, 2.4)]:
        tag = f"{nr}x{nphi}_g{int(round(10 * gam))}"
        m2b = FullHypodissipativeBoussinesqPolar(
            nr,
            nphi,
            20.0,
            p_stretch=P_STRETCH,
            thermal_regime="isothermal_2b",
            angular_map=ANGULAR_MAP,
            angular_gamma=gam,
            angular_kte_alpha=ANGULAR_KTE_ALPHA,
            refine_steps=4,
            h_s=0.35,
        )
        om_i, xi_i, h_i = src_euler.interpolate_state(om_80, xi_80, h_80, m2b.base)
        x_g = m2b.pack(om_i, xi_i, h_i, cl_80)
        sol0 = m2b.solve_point(x_g, 0.0, 0.0, beta_wall=0.0, tol=9e-13, max_iter=12)
        om0, xi0, h0, cl0 = m2b.unpack(sol0.x)
        al0 = 0.5 / float(cl0)
        f_xi_do = m2b.frac_xi.apply(xi0, al0)
        f_h_ne = m2b.frac_h.apply(h0, al0)
        imax_xi = int(np.unravel_index(np.argmax(np.abs(f_xi_do)), f_xi_do.shape)[1])

        sc_rec = {
            "tag": tag,
            "N_r": nr,
            "N_phi": nphi,
            "angular_gamma": gam,
            "phi_1": float(m2b.ang.phi_om[1]),
            "c_l_0": float(cl0),
            "alpha_0": float(al0),
            "frac_xi_dir_inf": float(np.max(np.abs(f_xi_do))),
            "frac_xi_dir_peak_col": imax_xi,
            "frac_h_neu_inf": float(np.max(np.abs(f_h_ne))),
        }
        scaling_records.append(sc_rec)
        print(
            f"  [II-B Scaling {tag}] phi_1={sc_rec['phi_1']:.4e} "
            f"||(-D_D)^a Xi_0||={sc_rec['frac_xi_dir_inf']:.4f} (col={imax_xi}) "
            f"||(-D_N)^a H_0||={sc_rec['frac_h_neu_inf']:.4f}"
        )

        # On gamma=1.8 grids, run Fredholm slopes + beta_wall=0 small-kappa + beta_wall: 0 -> 1 homotopy
        if abs(gam - 1.8) < 1e-9:
            fred_pr1 = m2b.compute_fredholm_slope_regime2(sol0.x, pr_ratio=1.0)
            fred_nu0 = m2b.compute_fredholm_slope_regime2(sol0.x, pr_ratio=0.0)
            fred_pr1.pop("dx_dkappa", None)
            fred_nu0.pop("dx_dkappa", None)

            grid_hom: dict[str, Any] = {
                "fredholm_pr1": fred_pr1,
                "fredholm_nu0": fred_nu0,
            }
            for path_name, pr_val in (("pr1", 1.0), ("nu0", 0.0)):
                # Unconstrained beta_wall=0 small-kappa test
                uncon_pts = []
                xc = sol0.x.copy()
                for kap in (0.001, 0.005, 0.02, 0.05):
                    sol = m2b.solve_point(xc, pr_val * kap, kap, beta_wall=0.0, tol=9e-13, max_iter=14)
                    if not sol.converged:
                        uncon_pts.append({"kappa_hat": kap, "converged": False, "residual_inf": float(sol.residual_inf)})
                        break
                    xc = sol.x.copy()
                    diag = m2b.evaluate_diagnostics(xc, pr_val * kap, kap, beta_wall=0.0, include_offgrid=(kap == 0.05))
                    uncon_pts.append(
                        {
                            "kappa_hat": kap,
                            "converged": True,
                            "residual_inf": float(sol.residual_inf),
                            "c_l": diag["c_l"],
                            "alpha": diag["alpha"],
                            "wall_xi_max": diag["wall_xi_max"],
                            "curl_free_rel": diag["curl_free_rel"],
                            "curl_free_interior_rel": diag["curl_free_interior_rel"],
                            "offgrid_pde_res_core_inf": diag.get("offgrid_pde_res_core_inf"),
                        }
                    )

                # Wall Dirichlet homotopy beta_wall: 0 -> 1 at kappa_hat = 0.05
                bw_pts = []
                if uncon_pts and uncon_pts[-1]["converged"] and abs(uncon_pts[-1]["kappa_hat"] - 0.05) < 1e-12:
                    xb = xc.copy()
                    bw_cur = 0.0
                    bw_targets = [0.10, 0.25, 0.50, 0.75, 0.90, 1.00]
                    q_i = 0
                    while q_i < len(bw_targets):
                        bw_tgt = bw_targets[q_i]
                        sol_b = m2b.solve_point(xb, pr_val * 0.05, 0.05, beta_wall=bw_tgt, tol=9e-13, max_iter=12)
                        if not sol_b.converged:
                            if bw_tgt - bw_cur < 0.05:
                                bw_pts.append(
                                    {
                                        "beta_wall": float(bw_tgt),
                                        "converged": False,
                                        "residual_inf": float(sol_b.residual_inf),
                                    }
                                )
                                break
                            bw_targets.insert(q_i, 0.5 * (bw_cur + bw_tgt))
                            continue
                        xb = sol_b.x.copy()
                        bw_cur = bw_tgt
                        q_i += 1
                        diag_b = m2b.evaluate_diagnostics(
                            xb, pr_val * 0.05, 0.05, beta_wall=bw_cur, include_offgrid=(bw_cur == 1.0)
                        )
                        bw_pts.append(
                            {
                                "beta_wall": float(bw_cur),
                                "converged": True,
                                "residual_inf": float(sol_b.residual_inf),
                                "c_l": diag_b["c_l"],
                                "alpha": diag_b["alpha"],
                                "wall_xi_max": diag_b["wall_xi_max"],
                                "curl_free_rel": diag_b["curl_free_rel"],
                                "curl_free_interior_rel": diag_b["curl_free_interior_rel"],
                                "offgrid_pde_res_core_inf": diag_b.get("offgrid_pde_res_core_inf"),
                            }
                        )

                last_bw = bw_pts[-1] if bw_pts else {}
                print(
                    f"    [{tag} {path_name}] fredholm_dal={grid_hom[f'fredholm_{path_name}']['dalpha_dkappa_0']:+.4e} | "
                    f"beta0 kap=0.05 al={uncon_pts[-1].get('alpha', float('nan')):.6f} cf_rel={uncon_pts[-1].get('curl_free_rel', float('nan')):.2e} | "
                    f"beta->end={last_bw.get('beta_wall', 0.0):.3f} conv={last_bw.get('converged')} cf_rel={last_bw.get('curl_free_rel', float('nan')):.2e}"
                )
                grid_hom[path_name] = {
                    "unconstrained_beta0": uncon_pts,
                    "wall_homotopy_kap005": bw_pts,
                }
            homotopy_records[tag] = grid_hom

        del m2b
        gc.collect()

    phi1_arr = np.array([r["phi_1"] for r in scaling_records], dtype=np.float64)
    spike_arr = np.array([r["frac_xi_dir_inf"] for r in scaling_records], dtype=np.float64)
    emp_slope = float(np.polyfit(np.log(phi1_arr), np.log(spike_arr), 1)[0])
    theo_slope = float(-2.0 * scaling_records[0]["alpha_0"])

    reg2b_summary = {
        "scaling_records": scaling_records,
        "empirical_log_spike_vs_log_phi1_slope": emp_slope,
        "theoretical_slope_minus_2alpha0": theo_slope,
        "homotopy_tests": homotopy_records,
    }
    arrs_2b = {
        "reg2b_phi1": phi1_arr,
        "reg2b_frac_xi_spike": spike_arr,
    }
    return reg2b_summary, arrs_2b


def plot_discovery_figure(
    reg2_payload: dict[str, Any],
    reg2_npz: Any,
) -> None:
    """Generate 4-panel Q1 Regime I vs Regime II discovery figure (PDF + PNG)."""
    if not STOKES_PDE_JSON.is_file() or not STOKES_PDE_NPZ.is_file() or not CORRIDOR_NPZ.is_file():
        raise FileNotFoundError("Missing study/4A2 NPZ or JSON inputs required for plotting.")
    st_json = json.loads(STOKES_PDE_JSON.read_text(encoding="utf-8"))
    st_npz = np.load(STOKES_PDE_NPZ)
    r1_npz = np.load(CORRIDOR_NPZ)

    plt.rcParams.update(
        {
            "font.size": 9.8,
            "axes.titlesize": 10.3,
            "axes.labelsize": 9.8,
            "legend.fontsize": 7.9,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # ------------------------------------------------------------------
    # Panel (a): Unified Regime I (kappa=0) vs Regime II-A (kappa>0) Map
    # ------------------------------------------------------------------
    tau_r1 = np.asarray(r1_npz["g64x48_L20_tau"])
    al_r1 = np.asarray(r1_npz["g64x48_L20_alpha"])
    tau_r1_80 = np.asarray(st_npz["f80_tau"])
    al_r1_80 = np.asarray(st_npz["f80_alpha"])

    def _to_tau(k_arr: np.ndarray) -> np.ndarray:
        return k_arr / (1.0 + k_arr)

    t_2a_pr1_48 = _to_tau(np.asarray(reg2_npz["reg2a_pr1_48x32_g18_kappa"]))
    a_2a_pr1_48 = np.asarray(reg2_npz["reg2a_pr1_48x32_g18_alpha"])
    t_2a_pr1_g24 = _to_tau(np.asarray(reg2_npz["reg2a_pr1_48x32_g24_kappa"]))
    a_2a_pr1_g24 = np.asarray(reg2_npz["reg2a_pr1_48x32_g24_alpha"])
    t_2a_pr1_64 = _to_tau(np.asarray(reg2_npz["reg2a_pr1_64x48_g18_kappa"]))
    a_2a_pr1_64 = np.asarray(reg2_npz["reg2a_pr1_64x48_g18_alpha"])
    t_2a_nu0_64 = _to_tau(np.asarray(reg2_npz["reg2a_nu0_64x48_g18_kappa"]))
    a_2a_nu0_64 = np.asarray(reg2_npz["reg2a_nu0_64x48_g18_alpha"])

    ax_a.plot(tau_r1, al_r1, "-", lw=2.0, color="#d62728", label=r"Regime I ($\kappa=0$, $(64,48)$)")
    ax_a.plot(tau_r1_80, al_r1_80, "o", ms=4.2, color="#99000d", label=r"Regime I Flagship $(80,56)$")
    ax_a.plot(
        [1.0],
        [al_r1_80[-1]],
        "*",
        ms=12,
        color="#ff7f0e",
        zorder=6,
        label=rf"Stokes $\alpha_{{\mathrm{{SB}}}} = {al_r1_80[-1]:.6f}$ ($\tau=1$)",
    )
    ax_a.plot(t_2a_pr1_48, a_2a_pr1_48, "o-", ms=3.5, lw=1.7, color="#1f77b4", label=r"Reg II-A $\mathrm{Pr}=1$ $(48,32, \gamma=1.8)$")
    ax_a.plot(t_2a_pr1_g24, a_2a_pr1_g24, "^:", ms=3.5, lw=1.6, color="#17becf", label=r"Reg II-A $\mathrm{Pr}=1$ $(48,32, \gamma=2.4)$")
    ax_a.plot(t_2a_pr1_64, a_2a_pr1_64, "s--", ms=3.6, lw=1.9, color="#084594", label=r"Reg II-A $\mathrm{Pr}=1$ $(64,48, \gamma=1.8)$")
    ax_a.plot(t_2a_nu0_64, a_2a_nu0_64, "d-.", ms=3.6, lw=1.8, color="#2ca02c", label=r"Reg II-A $\nu=0$ $(64,48, \gamma=1.8)$")
    ax_a.axhline(al_r1_80[0], color="#666666", ls=":", lw=1.1, label=rf"Euler $\alpha_0 = {al_r1_80[0]:.6f}$")

    ax_a.set_xlim(-0.02, 1.03)
    ax_a.set_ylim(float(np.min(a_2a_nu0_64)) - 0.005, 0.178)
    ax_a.set_xlabel(r"Compactified dissipation $\tau_{\mathrm{eff}} = \epsilon / (1 + \epsilon)$")
    ax_a.set_ylabel(r"Scaling exponent $\alpha = 1 / (2 c_l)$")
    ax_a.set_title(r"(a) Regime I Supercritical Ceiling vs Regime II-A Subcritical Drop")
    ax_a.grid(True, alpha=0.28)
    ax_a.legend(loc="lower left", fontsize=7.3, framealpha=0.93)

    ax_a_top = ax_a.twiny()
    eps_ticks = np.array([0.0, 0.1, 0.5, 2.0, 20.0])
    ax_a_top.set_xlim(ax_a.get_xlim())
    ax_a_top.set_xticks(eps_ticks / (1.0 + eps_ticks))
    ax_a_top.set_xticklabels(["0", "0.1", "0.5", "2", "20"], fontsize=8.0)
    ax_a_top.set_xlabel(r"Physical $\epsilon = \hat{\nu}$ (Reg I) or $\hat{\kappa}$ (Reg II-A)", fontsize=8.4)

    ax_ins_a = ax_a.inset_axes([0.52, 0.50, 0.44, 0.34])
    ax_ins_a.plot(tau_r1, al_r1, "-", lw=1.6, color="#d62728")
    ax_ins_a.plot(tau_r1_80, al_r1_80, "o", ms=3.4, color="#99000d")
    ax_ins_a.plot([1.0], [al_r1_80[-1]], "*", ms=9, color="#ff7f0e")
    ax_ins_a.axhline(al_r1_80[0], color="#666666", ls=":", lw=0.9)
    ax_ins_a.set_xlim(-0.02, 1.03)
    ax_ins_a.set_ylim(0.17105, 0.17235)
    ax_ins_a.yaxis.set_major_formatter(plt.FormatStrFormatter("%.4f"))
    ax_ins_a.set_title(r"Regime I Band ($0.17120 \to 0.17214$)", fontsize=7.6)
    ax_ins_a.tick_params(labelsize=6.8)
    ax_ins_a.grid(True, alpha=0.25)

    # ------------------------------------------------------------------
    # Panel (b): Flagship (80, 56) lambda_dil(tau) Sign-Flip & Stokes Convergence
    # ------------------------------------------------------------------
    s80_tau = np.asarray(st_npz["f80_spec_tau"])
    s80_dil = np.asarray(st_npz["f80_spec_dil_re"])
    s80_blk = np.asarray(st_npz["f80_spec_blk_re"])
    fold_80 = st_json["flagship_80x56_regime1"]["fold"]
    tau_fold = float(fold_80["tau_at_fold"])

    ax_b.plot(s80_tau, s80_dil, "o-", ms=5.0, lw=2.0, color="#1f77b4", label=r"$(80,56)$ $\lambda_{\mathrm{dil}}(\tau)$")
    ax_b.axhline(0.0, color="#111111", ls="--", lw=1.1)
    ax_b.axvline(tau_fold, color="#d62728", ls=":", lw=1.3, label=rf"Fold $\tau_* = {tau_fold:.4f}$")
    ax_b.set_xlim(-0.03, 1.02)
    ax_b.set_ylim(float(np.min(s80_dil)) - 0.0004, 0.0028)
    ax_b.set_xlabel(r"Compactified viscosity $\tau = \hat{\nu} / (1 + \hat{\nu})$")
    ax_b.set_ylabel(r"Broken dilation eigenvalue $\lambda_{\mathrm{dil}}(\tau)$")
    ax_b.set_title(r"(b) Flagship $(80,56)$ $\lambda_{\mathrm{dil}}$ Sign-Flip & Bulk Stability")
    ax_b.grid(True, alpha=0.28)
    ax_b.legend(loc="lower right", bbox_to_anchor=(0.99, 0.03), fontsize=7.8, framealpha=0.92)

    ax_ins_b = ax_b.inset_axes([0.45, 0.59, 0.50, 0.31])
    ax_ins_b.plot(s80_tau, s80_blk, "s--", ms=3.4, lw=1.5, color="#8c564b", label=r"$(80,56)$ $\mathrm{Re}(\lambda_{\mathrm{bulk}})$")
    ax_ins_b.set_ylim(-0.325, -0.285)
    ax_ins_b.set_title(r"Deeply Stable Bulk Spectrum ($\mathrm{Re} \leq -0.296$)", fontsize=7.5)
    ax_ins_b.tick_params(labelsize=6.8)
    ax_ins_b.grid(True, alpha=0.25)

    # Annotate exact Stokes tau=1.0 multi-resolution box cleanly in top-left blank region
    sb_r4 = st_json["stokes_multigrid"]
    sb_box = (
        rf"$\tau=1.0$ Stokes-Boussinesq:" "\n"
        rf"$c_l^{{\mathrm{{SB}}}} = {sb_r4['c_l_sb_best']:.6f} \pm {sb_r4['c_l_sb_err_80_vs_64']:.1e}$" "\n"
        rf"$\alpha_{{\mathrm{{SB}}}} = {sb_r4['alpha_sb_best']:.6f} \pm {sb_r4['alpha_sb_err_80_vs_64']:.1e}$"
    )
    ax_b.text(
        0.04,
        0.93,
        sb_box,
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
    )

    # ------------------------------------------------------------------
    # Panel (c): Independent Physical 2D IMEX ARS(2,2,2) Blowup Verification
    # ------------------------------------------------------------------
    t48 = np.asarray(st_npz["imex_g48x32_L20_t"])
    e48_om = np.asarray(st_npz["imex_g48x32_L20_err_om"])
    t64 = np.asarray(st_npz["imex_g64x48_L20_t"])
    e64_om = np.asarray(st_npz["imex_g64x48_L20_err_om"])
    e64_xi = np.asarray(st_npz["imex_g64x48_L20_err_xi"])
    e64_h = np.asarray(st_npz["imex_g64x48_L20_err_h"])
    amp64 = np.asarray(st_npz["imex_g64x48_L20_amp_ratio"])
    ex_amp64 = np.asarray(st_npz["imex_g64x48_L20_exact_ratio"])

    ax_c.semilogy(t48, e48_om, "o--", ms=4.5, lw=1.7, color="#1f77b4", label=r"$(48,32)$ rel. err $(\omega)$")
    ax_c.semilogy(t64, e64_om, "s-", ms=4.8, lw=2.0, color="#d62728", label=r"$(64,48)$ rel. err $(\omega)$")
    ax_c.semilogy(t64, e64_xi, "^-.", ms=4.4, lw=1.6, color="#ff7f0e", label=r"$(64,48)$ rel. err $(\xi)$")
    ax_c.semilogy(t64, e64_h, "v:", ms=4.4, lw=1.6, color="#2ca02c", label=r"$(64,48)$ rel. err $(\eta)$")
    ax_c.axhline(1e-4, color="#444444", ls="--", lw=1.1, label=r"Target threshold $10^{-4}$")
    ax_c.set_ylim(1e-9, 5e-4)
    ax_c.set_xlabel(r"Physical PDE time $t$ ($\nu=1.0, T^*=1.0$, $\Delta t=10^{-4}$)")
    ax_c.set_ylabel(r"Relative $L_\infty$ error vs self-similar law")
    ax_c.set_title(r"(c) Independent Physical 2D IMEX ARS(2,2,2) Blowup Test")
    ax_c.grid(True, which="both", alpha=0.25)
    ax_c.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    ax_ins_c = ax_c.inset_axes([0.51, 0.42, 0.45, 0.36])
    ax_ins_c.plot(t64, ex_amp64, "-", lw=2.0, color="#333333", label=r"$(1-t)^{-1}$")
    ax_ins_c.plot(t64, amp64, "o", ms=4.5, color="#d62728", label=r"IMEX $(64,48)$")
    ax_ins_c.set_title(r"Amplitude Blowup Ratio", fontsize=7.6)
    ax_ins_c.tick_params(labelsize=6.8)
    ax_ins_c.legend(loc="upper left", fontsize=6.6, framealpha=0.90)
    ax_ins_c.grid(True, alpha=0.25)

    # ------------------------------------------------------------------
    # Panel (d): Regime II Thermal Wall Layer & Regime II-B Scaling Obstruction
    # ------------------------------------------------------------------
    phi_h_48 = np.asarray(reg2_npz["reg2a_pr1_48x32_g18_phi_h"])
    h_eul_18 = np.asarray(reg2_npz["reg2a_pr1_48x32_g18_k0p0_h"])
    h_05_18 = np.asarray(reg2_npz["reg2a_pr1_48x32_g18_k0p05_h"])
    h_10_18 = np.asarray(reg2_npz["reg2a_pr1_48x32_g18_k1p0_h"])
    phi_h_24 = np.asarray(reg2_npz["reg2a_pr1_48x32_g24_phi_h"])
    h_10_24 = np.asarray(reg2_npz["reg2a_pr1_48x32_g24_k1p0_h"])

    j_row = int(np.argmax(np.max(np.abs(h_10_18), axis=1)))
    m_p18 = phi_h_48 <= 0.35
    m_p24 = phi_h_24 <= 0.35
    ax_d.plot(phi_h_48[m_p18], h_eul_18[j_row, m_p18], "-", lw=1.8, color="#7f7f7f", label=r"Euler ($\kappa=0$, $H|_{\phi=0} \neq 0$)")
    ax_d.plot(phi_h_48[m_p18], h_05_18[j_row, m_p18], "--", lw=1.8, color="#1f77b4", label=r"Reg II-A $\kappa=0.05$ ($\gamma=1.8$)")
    ax_d.plot(phi_h_48[m_p18], h_10_18[j_row, m_p18], "-.", lw=2.0, color="#d62728", label=r"Reg II-A $\kappa=1.00$ ($\gamma=1.8$)")
    ax_d.plot(phi_h_24[m_p24], h_10_24[j_row, m_p24], ":", lw=2.2, color="#2ca02c", label=r"Reg II-A $\kappa=1.00$ ($\gamma=2.4$)")
    ax_d.axhline(0.0, color="#222222", lw=0.8, alpha=0.5)
    ax_d.set_xlim(-0.005, 0.35)
    ax_d.set_ylim(-0.185, 0.032)
    ax_d.set_xlabel(r"Angular coordinate $\phi$ near wall ($\phi \leq 0.35$)")
    ax_d.set_ylabel(r"Insulated-wall gradient $H(r_{\mathrm{pk}}, \phi)$")
    ax_d.set_title(r"(d) Regime II-A $\phi^{2\alpha}$ Thermal Layer & II-B Wall Spike")
    ax_d.grid(True, alpha=0.28)
    ax_d.legend(loc="lower right", fontsize=7.4, framealpha=0.92)

    phi1_2b = np.asarray(reg2_npz["reg2b_phi1"])
    spk_2b = np.asarray(reg2_npz["reg2b_frac_xi_spike"])
    slope_2b = float(reg2_payload["regime2_b"]["empirical_log_spike_vs_log_phi1_slope"])
    theo_2b = float(reg2_payload["regime2_b"]["theoretical_slope_minus_2alpha0"])

    ax_ins_d = ax_d.inset_axes([0.52, 0.56, 0.44, 0.33])
    ord_idx = np.argsort(phi1_2b)
    p_s = phi1_2b[ord_idx]
    s_s = spk_2b[ord_idx]
    ax_ins_d.loglog(p_s, s_s, "o", ms=4.5, color="#9467bd", label=r"Data")
    ax_ins_d.loglog(p_s, s_s[-1] * ((p_s / p_s[-1]) ** theo_2b), "--", lw=1.4, color="#111111", label=rf"$\phi_1^{{{theo_2b:.3f}}}$")
    ax_ins_d.set_title(rf"II-B $\|(-\Delta_D)^\alpha \Xi_0\|_\infty$ (slope={slope_2b:.3f})", fontsize=7.4)
    ax_ins_d.set_xlabel(r"Wall spacing $\phi_1$", fontsize=7.3)
    ax_ins_d.tick_params(labelsize=6.8)
    ax_ins_d.legend(loc="upper right", fontsize=6.6, framealpha=0.90)
    ax_ins_d.grid(True, which="both", alpha=0.25)

    (lambda *a, **k: None)(
        r"study Step 2: Stokes-Boussinesq ($\tau=1$), 2D IMEX Blowup & Regime II ($\kappa>0$) Corridor Discovery",
        fontsize=11.8,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(pad=1.0)
    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF, bbox_inches="tight")
    fig.savefig(FIG_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_experiment() -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    if not EULER_FLAGSHIP_NPZ.is_file():
        raise FileNotFoundError(f"Missing Euler flagship NPZ: {EULER_FLAGSHIP_NPZ}")
    d_eul = np.load(EULER_FLAGSHIP_NPZ)
    om_80 = np.asarray(d_eul["flagship_omega"], dtype=np.float64)
    xi_80 = np.asarray(d_eul["flagship_xi"], dtype=np.float64)
    h_80 = np.asarray(d_eul["flagship_h"], dtype=np.float64)
    cl_80 = float(np.asarray(d_eul["flagship_c_l_euler"]).item())
    src_euler = Boussinesq2DPolarGradient(
        80,
        56,
        20.0,
        p_stretch=P_STRETCH,
        angular_map=ANGULAR_MAP,
        angular_gamma=1.8,
        angular_kte_alpha=ANGULAR_KTE_ALPHA,
        refine_steps=4,
    )

    print("=== PART A: REGIME II-A (INSULATED WALL H|_{y=0}=0) CONTINUATION SCANS ===")
    reg2a_branches: dict[str, Any] = {}
    all_arrays: dict[str, np.ndarray] = {}

    kaps_48 = (0.0, 0.005, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.00, 1.50)
    kaps_64 = (0.0, 0.005, 0.02, 0.05, 0.15, 0.40, 1.00, 1.50)

    # Reuse one model per (nr, nphi, gamma) across Pr=1 and nu=0 paths
    configs = [
        (
            48, 32, 1.8,
            [
                ("reg2a_pr1_48x32_g18", 1.0, kaps_48, (0.0, 0.05, 0.20, 0.70, 1.50), (0.0, 0.05, 0.40, 1.50)),
                ("reg2a_nu0_48x32_g18", 0.0, kaps_48, (0.0, 0.05, 0.40, 1.50), (0.0, 0.05, 0.40, 1.50)),
            ],
        ),
        (
            48, 32, 2.4,
            [
                ("reg2a_pr1_48x32_g24", 1.0, kaps_48, (0.0, 0.20, 1.00), (0.0, 0.05, 0.40, 1.50)),
            ],
        ),
        (
            64, 48, 1.8,
            [
                ("reg2a_pr1_64x48_g18", 1.0, kaps_64, (0.0, 0.05, 0.40), (0.0, 0.05, 0.40, 1.50)),
                ("reg2a_nu0_64x48_g18", 0.0, kaps_64, (0.0, 0.05, 0.40), (0.0, 0.05, 0.40, 1.50)),
            ],
        ),
    ]

    op_cond_max = 0.0
    for nr, nphi, gam, runs_list in configs:
        model = FullHypodissipativeBoussinesqPolar(
            nr,
            nphi,
            20.0,
            p_stretch=P_STRETCH,
            thermal_regime="insulated_2a",
            angular_map=ANGULAR_MAP,
            angular_gamma=gam,
            angular_kte_alpha=ANGULAR_KTE_ALPHA,
            refine_steps=4,
            h_s=0.35,
        )
        op_cond_max = max(
            op_cond_max,
            float(model.frac_om.basis.eigenvector_cond),
            float(model.frac_h.basis.eigenvector_cond),
        )
        om_i, xi_i, h_i = src_euler.interpolate_state(om_80, xi_80, h_80, model.base)
        x_eul = model.pack(om_i, xi_i, h_i, cl_80)
        for lbl, pr_val, k_list, sp_k, og_k in runs_list:
            print(f"\n--- Running {lbl} ({nr}x{nphi}, gamma={gam}, Pr_ratio={pr_val}) ---")
            br_sum, br_arr = _run_regime2a_branch(
                model,
                x_eul,
                pr_ratio=pr_val,
                kappas=k_list,
                spec_kappas=sp_k,
                offgrid_kappas=og_k,
                label=lbl,
            )
            reg2a_branches[lbl] = br_sum
            all_arrays.update(br_arr)
        del model
        gc.collect()

    # multi-resolution comparison on Regime II-A
    b48_pr1 = reg2a_branches["reg2a_pr1_48x32_g18"]
    b24_pr1 = reg2a_branches["reg2a_pr1_48x32_g24"]
    b64_pr1 = reg2a_branches["reg2a_pr1_64x48_g18"]
    b48_nu0 = reg2a_branches["reg2a_nu0_48x32_g18"]
    b64_nu0 = reg2a_branches["reg2a_nu0_64x48_g18"]

    f_pr1_48 = b48_pr1["fredholm_slope"]["dalpha_dkappa_0"]
    f_pr1_24 = b24_pr1["fredholm_slope"]["dalpha_dkappa_0"]
    f_pr1_64 = b64_pr1["fredholm_slope"]["dalpha_dkappa_0"]
    f_nu0_64 = b64_nu0["fredholm_slope"]["dalpha_dkappa_0"]

    reg2a_multigrid = {
        "fredholm_pr1_48_vs_64_rel_diff": float(abs(f_pr1_64 - f_pr1_48) / abs(f_pr1_64)),
        "fredholm_pr1_gamma18_vs_24_rel_diff": float(abs(f_pr1_48 - f_pr1_24) / abs(f_pr1_48)),
        "alpha_end_pr1_48_vs_64_diff": float(abs(b48_pr1["alpha_min"] - b64_pr1["alpha_min"])),
        "alpha_end_pr1_gamma18_vs_24_diff": float(abs(b48_pr1["alpha_min"] - b24_pr1["alpha_min"])),
        "alpha_end_nu0_48_vs_64_diff": float(abs(b48_nu0["alpha_min"] - b64_nu0["alpha_min"])),
        "fredholm_nu0_vs_pr1_diff_64": float(abs(f_nu0_64 - f_pr1_64)),
        "all_branches_strict_lt_1e12": bool(
            all(br["all_strictly_converged_lt_1e12"] for br in reg2a_branches.values())
        ),
        "all_strictly_subcritical": bool(
            all(br["strictly_subcritical_monotonic"] for br in reg2a_branches.values())
        ),
        "zero_hopf_across_all": bool(
            all(len(br["hopf_crossings"]) == 0 for br in reg2a_branches.values())
        ),
    }

    # Part B: Regime II-B diagnostics
    reg2b_summary, arrs_2b = _run_regime2b_diagnostics(src_euler, om_80, xi_80, h_80, cl_80)
    all_arrays.update(arrs_2b)

    max_res_2a = float(max(br["max_residual_inf"] for br in reg2a_branches.values()))
    validated = bool(
        reg2a_multigrid["all_branches_strict_lt_1e12"]
        and reg2a_multigrid["all_strictly_subcritical"]
        and reg2a_multigrid["zero_hopf_across_all"]
        and reg2a_multigrid["fredholm_pr1_48_vs_64_rel_diff"] < 0.05
        and reg2a_multigrid["fredholm_pr1_gamma18_vs_24_rel_diff"] < 0.02
        and reg2a_multigrid["alpha_end_pr1_48_vs_64_diff"] < 1e-3
        and abs(
            reg2b_summary["empirical_log_spike_vs_log_phi1_slope"]
            - reg2b_summary["theoretical_slope_minus_2alpha0"]
        )
        < 0.10
    )

    payload: dict[str, Any] = {
        "experiment": RUN_NAME,
        "validated": validated,
        "parameters": {
            "euler_source_npz": str(EULER_FLAGSHIP_NPZ),
            "angular_map": ANGULAR_MAP,
            "angular_gammas": [1.8, 2.4],
            "angular_kte_alpha": ANGULAR_KTE_ALPHA,
            "p_stretch": P_STRETCH,
            "balakrishnan_h_s": 0.35,
            "newton_tol": 9e-13,
            "kappa_grid_48": list(kaps_48),
            "kappa_grid_64": list(kaps_64),
        },
        "elapsed_sec": time.perf_counter() - t_wall0,
        "residual_inf": max_res_2a,
        "operator_cond": op_cond_max,
        "regime2_a": {
            "branches": reg2a_branches,
            "multigrid_comparison": reg2a_multigrid,
        },
        "regime2_b": reg2b_summary,
        "figures": {
            "pdf": str(FIG_PDF),
            "png": str(FIG_PNG),
        },
        "provenance": get_code_provenance(REPO_ROOT),
    }

    json_path, npz_path = save_run_artifacts(Path("data"), RUN_NAME, payload, arrays=all_arrays)
    npz_loaded = np.load(npz_path)
    plot_discovery_figure(payload, npz_loaded)
    print(f"\nSaved: {json_path}, {npz_path}, {FIG_PDF}, {FIG_PNG}")
    print("validated =", validated, "| multigrid_2a =", json.dumps(reg2a_multigrid, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="study Step 2b Regime II thermal scan.")
    parser.add_argument("--replot-only", action="store_true", help="Regenerate discovery figure only.")
    args = parser.parse_args()

    if args.replot_only:
        payload = json.loads((Path("data") / f"{RUN_NAME}.json").read_text(encoding="utf-8"))
        npz_loaded = np.load(Path("data") / f"{RUN_NAME}.npz")
        plot_discovery_figure(payload, npz_loaded)
        print("Replotted:", FIG_PDF, FIG_PNG)
        return

    run_experiment()


if __name__ == "__main__":
    main()
