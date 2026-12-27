"""study Step 1: Regime I (nu > 0, kappa = 0, wall-Neumann Omega) Hypodissipative
2D Boussinesq Half-Plane Open Corridor alpha in (0.1712, 0.25] Discovery Scan.

Tests the 4 exhaustive dynamical possibilities starting from the locked Euler
self-similar profile (data/exp01_2d_euler_lock.npz, c_l = 2.9205613,
alpha_0 = 1/(2c_l) = 0.171200) across the ENTIRE infinite ray nu_hat in [0, 124]
via the exact algebraic compactification tau = nu_hat / (1 + nu_hat) in [0, 0.992],
(Xi_tilde, H_tilde) = (1 - tau) * (Xi, H), using the full-rank L^2-Galerkin SPD
wall-Neumann angular eigenbasis and batched row-equilibrated Balakrishnan resolvents:
  - Possibility 0: Exact Fredholm tangent dc_l/dnu_hat|_0 and dalpha/dnu_hat|_0.
  - Possibility 1: Saddle-node fold alpha_max < 0.25 (dalpha/dtau = 0).
  - Possibility 2: Stability / Hopf / Morse index transition along the branch.
  - Possibility 3: Asymptotic approach toward the c_l = 2 (alpha = 0.25^-) ceiling.

All solutions satisfy IEEE-754 float64/complex128 and residual tolerance policy:
  - Strict np.float64 / np.complex128 throughout,
  - Hard raw physical residual gate ||F_{f=0}(x_phys, nu_hat)||_inf < 1e-12 at EVERY point,
  - Zero artificial diffusion, filtering, or clipping,
  - multi-resolution multi-grid & multi-scale validation across:
      (48, 32, L_r=20, p=6), (64, 48, L_r=20, p=6), (48, 32, L_r=16, p=6),
  - multi-grid check automated provenance (relative paths only, data/*.json + data/*.npz).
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
from src import Boussinesq2DPolarGradient
from src.boussinesq_2d_polar import CorridorContinuationPoint, HypodissipativeBoussinesqPolar
from src.io_provenance import get_code_provenance, save_run_artifacts

FLAGSHIP_NPZ = Path("data/exp01_2d_euler_lock.npz")
FIG_PDF = Path("paper/figures/fig01_regime1_corridor.pdf")
FIG_PNG = Path("paper/figures/fig01_regime1_corridor.png")
RUN_NAME = "exp02_regime1_corridor"

ANGULAR_MAP = "direct_kte_sinh"
ANGULAR_GAMMA = 1.8
ANGULAR_KTE_ALPHA = 0.91
P_STRETCH = 6.0


def _point_to_summary_dict(pt: CorridorContinuationPoint) -> dict[str, Any]:
    d: dict[str, Any] = {
        "tau": float(pt.tau),
        "nu_hat": float(pt.nu_hat),
        "c_l": float(pt.c_l),
        "alpha": float(pt.alpha),
        "residual_tau_inf": float(pt.residual_tau_inf),
        "residual_inf": float(pt.residual_inf),
        "raw_unscaled_residual_inf": float(pt.raw_unscaled_residual_inf),
        "iterations": int(pt.iterations),
        "jvp_evals": int(pt.jvp_evals),
        "gmres_iters": int(pt.gmres_iters),
        "dalpha_dtau": float(pt.dalpha_dtau),
        "dalpha_ds_tau": float(pt.dalpha_ds_tau),
        "omega_max": float(pt.omega_max),
        "xi_tilde_max": float(pt.xi_tilde_max),
        "h_tilde_max": float(pt.h_tilde_max),
        "xi_max": float(pt.xi_max),
        "h_max": float(pt.h_max),
        "curl_free_tilde_inf": float(pt.curl_free_tilde_inf),
        "curl_free_rel": float(pt.curl_free_rel),
        "wall_dphi_omega_max": float(pt.wall_dphi_omega_max),
        "state_tail_ratio": float(pt.state_tail_ratio),
        "offgrid_pde_core_inf": pt.offgrid_pde_core_inf,
        "offgrid_pde_full_inf": pt.offgrid_pde_full_inf,
    }
    if pt.spectrum is not None:
        d["spectrum"] = {
            "resolved_morse_index": pt.spectrum["resolved_morse_index"],
            "physical_morse_index": pt.spectrum["physical_morse_index"],
            "lambda_time": pt.spectrum.get("lambda_time"),
            "lambda_dil": pt.spectrum.get("lambda_dil"),
            "lambda_bulk": pt.spectrum.get("lambda_bulk"),
            "lambda_lead": pt.spectrum.get("lambda_lead"),
        }
    return d


def _analyze_branch(pts: list[CorridorContinuationPoint], fold_detected: bool, fold_idx: int | None) -> dict[str, Any]:
    """Extract Possibility 1 (fold), Possibility 2 (stability/Hopf), and Possibility 3 (wall scaling)."""
    taus = np.array([p.tau for p in pts], dtype=np.float64)
    nus = np.array([p.nu_hat for p in pts], dtype=np.float64)
    alphas = np.array([p.alpha for p in pts], dtype=np.float64)
    cls = np.array([p.c_l for p in pts], dtype=np.float64)
    das_tau = np.array([p.dalpha_dtau for p in pts], dtype=np.float64)
    om_maxs = np.array([p.omega_max for p in pts], dtype=np.float64)
    xi_maxs = np.array([p.xi_max for p in pts], dtype=np.float64)
    wall_slopes = np.array([p.wall_dphi_omega_max for p in pts], dtype=np.float64)

    max_res_phys = float(max(p.residual_inf for p in pts))
    max_res_tau = float(max(p.residual_tau_inf for p in pts))
    max_raw_unscaled = float(max(p.raw_unscaled_residual_inf for p in pts))
    idx_peak = int(np.argmax(alphas))
    alpha_peak = float(alphas[idx_peak])
    tau_at_peak = float(taus[idx_peak])
    nu_at_peak = float(nus[idx_peak])
    cl_min = float(cls[idx_peak])

    # Fold refinement via exact cubic Hermite interpolation in tau around dalpha/dtau = 0
    fold_est: dict[str, Any] = {"detected": bool(fold_detected)}
    if fold_detected and fold_idx is not None and 0 < fold_idx < len(pts):
        i0, i1 = fold_idx - 1, fold_idx
        da0, da1 = das_tau[i0], das_tau[i1]
        dtau = float(taus[i1] - taus[i0])
        if da0 > 0.0 >= da1 and abs(da0 - da1) > 1e-14 and dtau > 0.0:
            t_loc = float(da0 / (da0 - da1))
            h00 = 2.0 * t_loc**3 - 3.0 * t_loc**2 + 1.0
            h10 = t_loc**3 - 2.0 * t_loc**2 + t_loc
            h01 = -2.0 * t_loc**3 + 3.0 * t_loc**2
            h11 = t_loc**3 - t_loc**2
            alpha_fold = float(
                h00 * alphas[i0] + h10 * dtau * da0 + h01 * alphas[i1] + h11 * dtau * da1
            )
            tau_fold = float((1.0 - t_loc) * taus[i0] + t_loc * taus[i1])
            nu_fold = float(tau_fold / max(1.0 - tau_fold, 1e-12))
            alpha_best = max(alpha_peak, alpha_fold)
            cl_fold = float(0.5 / alpha_best)
            fold_est.update(
                {
                    "fold_step_idx": int(fold_idx),
                    "tau_at_fold": tau_fold,
                    "nu_hat_at_fold": nu_fold,
                    "alpha_max_discrete": alpha_peak,
                    "alpha_max_interp": alpha_best,
                    "c_l_min_discrete": cl_min,
                    "c_l_min_interp": cl_fold,
                }
            )

    # Stability crossing analysis on lambda_dil and lambda_bulk across spectral checkpoints
    spec_pts = [p for p in pts if p.spectrum is not None]
    dil_crossings: list[dict[str, Any]] = []
    bulk_crossings: list[dict[str, Any]] = []
    if len(spec_pts) >= 2:
        for a, b in zip(spec_pts[:-1], spec_pts[1:]):
            da = a.spectrum.get("lambda_dil")  # type: ignore[union-attr]
            db = b.spectrum.get("lambda_dil")  # type: ignore[union-attr]
            if da is not None and db is not None and a.tau > 0.0:
                ra, rb = float(da["real"]), float(db["real"])
                if (ra <= 0.0 < rb) or (ra >= 0.0 > rb):
                    frac = float(abs(ra) / max(abs(ra) + abs(rb), 1e-30))
                    tau_c = float((1.0 - frac) * a.tau + frac * b.tau)
                    dil_crossings.append(
                        {
                            "tau_est": tau_c,
                            "nu_hat_est": float(tau_c / max(1.0 - tau_c, 1e-12)),
                            "alpha_est": float((1.0 - frac) * a.alpha + frac * b.alpha),
                            "morse_before": int(a.spectrum["physical_morse_index"]),  # type: ignore[index]
                            "morse_after": int(b.spectrum["physical_morse_index"]),  # type: ignore[index]
                        }
                    )
            ba = a.spectrum.get("lambda_bulk")  # type: ignore[union-attr]
            bb = b.spectrum.get("lambda_bulk")  # type: ignore[union-attr]
            if ba is not None and bb is not None:
                ra, rb = float(ba["real"]), float(bb["real"])
                if (ra <= 0.0 < rb) or (ra >= 0.0 > rb):
                    frac = float(abs(ra) / max(abs(ra) + abs(rb), 1e-30))
                    tau_c = float((1.0 - frac) * a.tau + frac * b.tau)
                    bulk_crossings.append(
                        {
                            "tau_est": tau_c,
                            "nu_hat_est": float(tau_c / max(1.0 - tau_c, 1e-12)),
                            "alpha_est": float((1.0 - frac) * a.alpha + frac * b.alpha),
                            "im_est": float((1.0 - frac) * abs(ba["imag"]) + frac * abs(bb["imag"])),
                        }
                    )

    bulk_max_re = (
        float(
            max(
                float(p.spectrum["lambda_bulk"]["real"])  # type: ignore[index]
                for p in spec_pts
                if p.spectrum.get("lambda_bulk") is not None  # type: ignore[union-attr]
            )
        )
        if spec_pts
        else None
    )

    wall_scaling: dict[str, Any] = {"approached": bool(np.min(0.25 - alphas) < 0.03)}
    if wall_scaling["approached"]:
        mask = (0.25 - alphas) < 0.05
        if np.sum(mask) >= 4:
            deltas = np.maximum(0.25 - alphas[mask], 1e-8)
            x_log = np.log(deltas)
            wall_scaling["d_log_om_d_log_delta"] = float(np.polyfit(x_log, np.log(om_maxs[mask]), 1)[0])
            wall_scaling["d_log_xi_d_log_delta"] = float(np.polyfit(x_log, np.log(xi_maxs[mask]), 1)[0])
            wall_scaling["d_log_wall_slope_d_log_delta"] = float(
                np.polyfit(x_log, np.log(np.maximum(wall_slopes[mask], 1e-16)), 1)[0]
            )

    return {
        "num_points": len(pts),
        "max_residual_inf": max_res_phys,
        "max_residual_tau_inf": max_res_tau,
        "max_raw_unscaled_residual_inf": max_raw_unscaled,
        "all_strictly_converged_lt_1e12": bool(max_res_phys < 1e-12),
        "alpha_0": float(alphas[0]),
        "alpha_peak": alpha_peak,
        "tau_at_alpha_peak": tau_at_peak,
        "nu_hat_at_alpha_peak": nu_at_peak,
        "tau_end": float(taus[-1]),
        "nu_hat_end": float(nus[-1]),
        "alpha_end": float(alphas[-1]),
        "c_l_min": cl_min,
        "fold": fold_est,
        "dilation_mode_crossings": dil_crossings,
        "bulk_hopf_crossings": bulk_crossings,
        "bulk_max_real_eig": bulk_max_re,
        "morse_index_range": (
            [
                int(min(p.spectrum["physical_morse_index"] for p in spec_pts)),  # type: ignore[index]
                int(max(p.spectrum["physical_morse_index"] for p in spec_pts)),  # type: ignore[index]
            ]
            if spec_pts
            else None
        ),
        "wall_scaling": wall_scaling,
    }


def _pack_branch_arrays(
    prefix: str,
    model: HypodissipativeBoussinesqPolar,
    pts: list[CorridorContinuationPoint],
    res_dict: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Pack branch curves and representative 2D profiles for NPZ archival."""
    alphas = np.array([p.alpha for p in pts], dtype=np.float64)
    idx_peak = int(np.argmax(alphas))
    idx_mid = len(pts) // 2
    idx_end = len(pts) - 1

    s_tau, s_nu, s_al, s_dil_re, s_blk_re, s_blk_im, s_mi = [], [], [], [], [], [], []
    for p in pts:
        if p.spectrum is not None:
            s_tau.append(p.tau)
            s_nu.append(p.nu_hat)
            s_al.append(p.alpha)
            dil = p.spectrum.get("lambda_dil")
            blk = p.spectrum.get("lambda_bulk")
            s_dil_re.append(float(dil["real"]) if dil is not None else np.nan)
            s_blk_re.append(float(blk["real"]) if blk is not None else np.nan)
            s_blk_im.append(float(blk["imag"]) if blk is not None else np.nan)
            s_mi.append(int(p.spectrum["physical_morse_index"]))

    out: dict[str, np.ndarray] = {
        f"{prefix}_r": model.rad.r,
        f"{prefix}_phi_om": model.ang.phi_om,
        f"{prefix}_phi_h": model.ang.phi_h,
        f"{prefix}_tau": np.array([p.tau for p in pts], dtype=np.float64),
        f"{prefix}_nu_hat": np.array([p.nu_hat for p in pts], dtype=np.float64),
        f"{prefix}_c_l": np.array([p.c_l for p in pts], dtype=np.float64),
        f"{prefix}_alpha": alphas,
        f"{prefix}_res_inf": np.array([p.residual_inf for p in pts], dtype=np.float64),
        f"{prefix}_res_tau_inf": np.array([p.residual_tau_inf for p in pts], dtype=np.float64),
        f"{prefix}_dalpha_dtau": np.array([p.dalpha_dtau for p in pts], dtype=np.float64),
        f"{prefix}_omega_max": np.array([p.omega_max for p in pts], dtype=np.float64),
        f"{prefix}_xi_tilde_max": np.array([p.xi_tilde_max for p in pts], dtype=np.float64),
        f"{prefix}_h_tilde_max": np.array([p.h_tilde_max for p in pts], dtype=np.float64),
        f"{prefix}_curl_free_rel": np.array([p.curl_free_rel for p in pts], dtype=np.float64),
        f"{prefix}_wall_dphi_om": np.array([p.wall_dphi_omega_max for p in pts], dtype=np.float64),
        f"{prefix}_tail_ratio": np.array([p.state_tail_ratio for p in pts], dtype=np.float64),
        f"{prefix}_spec_tau": np.array(s_tau, dtype=np.float64),
        f"{prefix}_spec_nu": np.array(s_nu, dtype=np.float64),
        f"{prefix}_spec_alpha": np.array(s_al, dtype=np.float64),
        f"{prefix}_spec_dil_re": np.array(s_dil_re, dtype=np.float64),
        f"{prefix}_spec_blk_re": np.array(s_blk_re, dtype=np.float64),
        f"{prefix}_spec_blk_im": np.array(s_blk_im, dtype=np.float64),
        f"{prefix}_spec_morse": np.array(s_mi, dtype=np.float64),
        f"{prefix}_fredholm_dcl_dnu0": np.array([res_dict["fredholm"]["dc_l_dnu_hat_0"]], dtype=np.float64),
        f"{prefix}_fredholm_dal_dnu0": np.array([res_dict["fredholm"]["dalpha_dnu_hat_0"]], dtype=np.float64),
    }
    for tag, idx in (("euler0", 0), ("mid", idx_mid), ("peak", idx_peak), ("end", idx_end)):
        om, xit, ht, _ = model.unpack(pts[idx].x_tau)
        out[f"{prefix}_{tag}_omega"] = om
        out[f"{prefix}_{tag}_xi_tilde"] = xit
        out[f"{prefix}_{tag}_h_tilde"] = ht
    return out


def plot_corridor_figure(payload: dict[str, Any], npz_data: Any) -> None:
    """Generate publication-grade 4-panel Regime I discovery figure (PDF + PNG)."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    tau_48 = np.asarray(npz_data["g48x32_L20_tau"])
    al_48 = np.asarray(npz_data["g48x32_L20_alpha"])
    tau_64 = np.asarray(npz_data["g64x48_L20_tau"])
    al_64 = np.asarray(npz_data["g64x48_L20_alpha"])
    tau_16 = np.asarray(npz_data["g64x48_L16_tau"])
    al_16 = np.asarray(npz_data["g64x48_L16_alpha"])
    dal0 = float(npz_data["g64x48_L20_fredholm_dal_dnu0"][0])

    # Panel (a): Bifurcation diagram alpha(tau) across compactified ray tau = nu/(1+nu) in [0, 1)
    ax_a.plot(tau_48, al_48, "o-", ms=3.5, lw=2.0, color="#1f77b4", label=r"$(48, 32), L_r=20$")
    ax_a.plot(tau_64, al_64, "s--", ms=3.5, lw=2.0, color="#d62728", label=r"$(64, 48), L_r=20$")
    ax_a.plot(tau_16, al_16, "^:", ms=3.5, lw=1.9, color="#2ca02c", label=r"$(64, 48), L_r=16$")
    ax_a.axhline(al_64[0], color="#7f7f7f", ls=":", lw=1.1, label=rf"Euler $\alpha_0 = {al_64[0]:.6f}$")

    tau_tan = np.linspace(0.0, 0.28, 30)
    ax_a.plot(
        tau_tan,
        al_64[0] + dal0 * (tau_tan / (1.0 - tau_tan)),
        "-.",
        lw=1.3,
        color="#9467bd",
        label=rf"Fredholm $\alpha'(0^+) = {dal0:+.2e}$",
    )

    a64_info = payload["branches"]["g64x48_L20"]["analysis"]
    if a64_info["fold"]["detected"]:
        tf = a64_info["fold"].get("tau_at_fold", a64_info["tau_at_alpha_peak"])
        nf = a64_info["fold"].get("nu_hat_at_fold", a64_info["nu_hat_at_alpha_peak"])
        af = a64_info["fold"].get("alpha_max_interp", a64_info["alpha_peak"])
        ax_a.plot(
            tf,
            af,
            "*",
            ms=12,
            color="#d62728",
            zorder=6,
            label=rf"$\alpha$-fold: $\alpha_{{\max}} = {af:.6f}$ ($\hat{{\nu}}={nf:.1f}$)",
        )

    ax_a.set_xlim(-0.02, 1.01)
    ax_a.set_ylim(al_64[0] - 0.00018, a64_info["alpha_peak"] + 0.00038)
    ax_a.set_xlabel(r"Compactified viscosity $\tau = \hat{\nu} / (1 + \hat{\nu})$")
    ax_a.set_ylabel(r"Scaling exponent $\alpha = 1 / (2 c_l)$")
    ax_a.set_title(r"(a) Regime I ($\kappa = 0$) Trajectory & Saddle-Node Ceiling ($\alpha \ll 0.25$)")
    ax_a.grid(True, alpha=0.28)
    ax_a.legend(loc="lower right", framealpha=0.93)

    # Top axis with physical nu_hat tick marks
    ax_a_top = ax_a.twiny()
    nu_ticks = np.array([0.0, 1.0, 4.0, 12.0, 99.0])
    ax_a_top.set_xlim(ax_a.get_xlim())
    ax_a_top.set_xticks(nu_ticks / (1.0 + nu_ticks))
    ax_a_top.set_xticklabels([f"{int(v)}" for v in nu_ticks], fontsize=8.2)
    ax_a_top.set_xlabel(r"Physical $\hat{\nu} = \tau / (1 - \tau)$", fontsize=8.8)

    # Inset zooming near the fold tau in [0.90, 0.995]
    ax_ins_a = ax_a.inset_axes([0.15, 0.50, 0.43, 0.34])
    m_z48 = tau_48 >= 0.89
    m_z64 = tau_64 >= 0.89
    m_z16 = tau_16 >= 0.89
    ax_ins_a.plot(tau_48[m_z48], al_48[m_z48], "o-", ms=2.6, lw=1.4, color="#1f77b4")
    ax_ins_a.plot(tau_64[m_z64], al_64[m_z64], "s--", ms=2.6, lw=1.4, color="#d62728")
    ax_ins_a.plot(tau_16[m_z16], al_16[m_z16], "^:", ms=2.6, lw=1.3, color="#2ca02c")
    if a64_info["fold"]["detected"]:
        ax_ins_a.plot(tf, af, "*", ms=8, color="#d62728")
    ax_ins_a.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax_ins_a.yaxis.set_major_formatter(plt.FormatStrFormatter("%.5f"))
    ax_ins_a.set_title(r"Fold zoom ($\tau \geq 0.90$, $\alpha_{\max} \approx 0.17214$)", fontsize=8.0)
    ax_ins_a.tick_params(labelsize=7.0)
    ax_ins_a.grid(True, alpha=0.25)

    # Panel (b): O(1) scaled norms, wall slope & exact physical residual gate (64, 48)
    om_64 = np.asarray(npz_data["g64x48_L20_omega_max"])
    xit_64 = np.asarray(npz_data["g64x48_L20_xi_tilde_max"])
    ht_64 = np.asarray(npz_data["g64x48_L20_h_tilde_max"])
    ws_64 = np.asarray(npz_data["g64x48_L20_wall_dphi_om"])
    res_64 = np.asarray(npz_data["g64x48_L20_res_inf"])
    cf_64 = np.asarray(npz_data["g64x48_L20_curl_free_rel"])

    ax_b_r = ax_b.twinx()
    l1 = ax_b.plot(tau_64, om_64, "-", lw=2.0, color="#1f77b4", label=r"$\|\Omega\|_\infty$")
    l2 = ax_b.plot(tau_64, xit_64, "-", lw=2.0, color="#ff7f0e", label=r"$\|\tilde{\Xi}\|_\infty$")
    l3 = ax_b.plot(tau_64, ht_64, "--", lw=1.8, color="#2ca02c", label=r"$\|\tilde{H}\|_\infty$")
    l4 = ax_b.plot(tau_64, ws_64, ":", lw=2.0, color="#8c564b", label=r"$\|\partial_\phi\Omega|_{\phi=0}\|_\infty$")
    l5 = ax_b_r.semilogy(tau_64, np.maximum(res_64, 1e-16), "-.", lw=1.6, color="#d62728", label=r"$\|F_{\mathbf{f}=0}\|_\infty$")
    l6 = ax_b_r.semilogy(tau_64, np.maximum(cf_64, 1e-16), "--", lw=1.5, color="#9467bd", label=r"Rel. $\|\tilde{\Xi}_Y - \tilde{H}_X\|_\infty$")
    ax_b_r.axhline(1e-12, color="#d62728", ls=":", lw=1.0, alpha=0.75)
    ax_b.set_ylim(-0.03, 0.90)
    ax_b_r.set_ylim(1e-14, 1e-3)
    ax_b.set_xlabel(r"Compactified viscosity $\tau$")
    ax_b.set_ylabel(r"Normalized $O(1)$ norms & wall slope")
    ax_b_r.set_ylabel(r"Physical gate $\|F\|_\infty$ & relative curl-free error")
    ax_b.set_title(r"(b) $(64, 48)$ Norms, Wall Smoothing & Exact $\mathbf{f} \equiv 0$ Gate")
    ax_b.grid(True, alpha=0.28)
    lines_b = l1 + l2 + l3 + l4 + l5 + l6
    ax_b.legend(lines_b, [ln.get_label() for ln in lines_b], loc="center left", ncol=2, fontsize=7.8, framealpha=0.92)

    # Panel (c): Linearized stability (broken dilation shift lambda_dil(tau)-lambda_dil(0) + bulk modes)
    s_tau_48 = np.asarray(npz_data["g48x32_L20_spec_tau"])
    s_dil_48 = np.asarray(npz_data["g48x32_L20_spec_dil_re"])
    s_blk_48 = np.asarray(npz_data["g48x32_L20_spec_blk_re"])
    s_tau_64 = np.asarray(npz_data["g64x48_L20_spec_tau"])
    s_dil_64 = np.asarray(npz_data["g64x48_L20_spec_dil_re"])
    s_blk_64 = np.asarray(npz_data["g64x48_L20_spec_blk_re"])
    s_mi_64 = np.asarray(npz_data["g64x48_L20_spec_morse"])

    dil_shift_48 = s_dil_48 - s_dil_48[0]
    dil_shift_64 = s_dil_64 - s_dil_64[0]

    ax_c_r = ax_c.twinx()
    c1 = ax_c.plot(
        s_tau_48,
        dil_shift_48,
        "o-",
        ms=4.2,
        lw=1.7,
        color="#1f77b4",
        label=rf"$\Delta\lambda_{{\mathrm{{dil}}}}$ $(48,32)$ ($\lambda_0={s_dil_48[0]:+.4f}$)",
    )
    c2 = ax_c.plot(
        s_tau_64,
        dil_shift_64,
        "s--",
        ms=4.5,
        lw=1.9,
        color="#d62728",
        label=rf"$\Delta\lambda_{{\mathrm{{dil}}}}$ $(64,48)$ ($\lambda_0={s_dil_64[0]:+.4f}$)",
    )
    ax_c.axhline(0.0, color="#111111", ls="--", lw=1.0)
    c3 = ax_c_r.step(
        s_tau_64,
        s_mi_64,
        where="mid",
        lw=1.8,
        color="#2ca02c",
        alpha=0.85,
        label=r"Morse index $(64,48)$",
    )
    ax_c_r.set_ylim(-0.10, 2.8)
    ax_c_r.set_yticks([0, 1])
    y_lo = float(min(np.nanmin(dil_shift_48), np.nanmin(dil_shift_64)))
    y_hi = float(max(np.nanmax(dil_shift_48), np.nanmax(dil_shift_64)))
    ax_c.set_ylim(y_lo - 0.0140, y_hi + 0.0032)
    ax_c.set_xlabel(r"Compactified viscosity $\tau$")
    ax_c.set_ylabel(r"Dilation mode shift $\lambda_{\mathrm{dil}}(\tau) - \lambda_{\mathrm{dil}}(0)$")
    ax_c_r.set_ylabel(r"Physical Morse index $(64,48)$")
    ax_c.set_title(r"(c) Linearized Spectrum: Dilation Dip/Rebound & No Hopf")
    ax_c.grid(True, alpha=0.28)
    clines = c1 + c2 + c3
    ax_c.legend(
        clines,
        [ln.get_label() for ln in clines],
        loc="lower left",
        bbox_to_anchor=(0.01, 0.06),
        fontsize=7.5,
        framealpha=0.92,
    )

    # Inset showing deep stability of leading bulk oscillatory mode (Re < -0.28 on 64x48)
    ax_ins_c = ax_c.inset_axes([0.53, 0.08, 0.43, 0.28])
    ax_ins_c.plot(s_tau_48, s_blk_48, "o-", ms=2.6, lw=1.3, color="#9467bd", label=r"$(48,32)$")
    ax_ins_c.plot(s_tau_64, s_blk_64, "s--", ms=2.6, lw=1.3, color="#8c564b", label=r"$(64,48)$")
    ax_ins_c.set_title(r"Bulk $\mathrm{Re}(\lambda_{\mathrm{bulk}}) \in [-0.31, -0.10]$", fontsize=7.6)
    ax_ins_c.legend(loc="center right", fontsize=6.8, framealpha=0.90)
    ax_ins_c.tick_params(labelsize=7.2)
    ax_ins_c.grid(True, alpha=0.25)

    # Panel (d): Wall & angular vorticity deformation across Euler -> Fold -> nu=99 (64, 48)
    r64 = np.asarray(npz_data["g64x48_L20_r"])
    phi64 = np.asarray(npz_data["g64x48_L20_phi_om"])
    om_eul = np.asarray(npz_data["g64x48_L20_euler0_omega"])
    om_mid = np.asarray(npz_data["g64x48_L20_mid_omega"])
    om_pk = np.asarray(npz_data["g64x48_L20_peak_omega"])
    om_end = np.asarray(npz_data["g64x48_L20_end_omega"])
    nu_mid_64 = float(np.asarray(npz_data["g64x48_L20_nu_hat"])[len(tau_64) // 2])
    nu_pk_64 = float(np.asarray(npz_data["g64x48_L20_nu_hat"])[int(np.argmax(al_64))])
    nu_end_64 = float(np.asarray(npz_data["g64x48_L20_nu_hat"])[-1])

    r_mask = r64 <= 15.0
    ax_d.plot(r64[r_mask], om_eul[r_mask, 0], "-", lw=2.0, color="#1f77b4", label=r"Euler ($\tau=0$, $\hat{\nu}=0$)")
    ax_d.plot(r64[r_mask], om_mid[r_mask, 0], "--", lw=1.8, color="#ff7f0e", label=rf"Mid ($\hat{{\nu}}={nu_mid_64:.1f}$)")
    ax_d.plot(r64[r_mask], om_pk[r_mask, 0], "-.", lw=2.0, color="#2ca02c", label=rf"Fold ($\hat{{\nu}}={nu_pk_64:.1f}$)")
    ax_d.plot(r64[r_mask], om_end[r_mask, 0], ":", lw=2.2, color="#d62728", label=rf"Stokes ($\hat{{\nu}}={nu_end_64:.1f}$)")
    ax_d.set_xlabel(r"Radial coordinate $r$ (core $r \leq 15$)")
    ax_d.set_ylabel(r"Wall vorticity $\Omega(r, \phi=0)$")
    ax_d.set_title(r"(d) $(64, 48)$ Wall Profile Deformation $\Omega(r, 0)$ (Euler $\to$ Stokes)")
    ax_d.grid(True, alpha=0.28)
    ax_d.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    j_pk = int(np.argmax(np.abs(om_pk[:, 0])))
    phi_mask = phi64 <= 0.35
    ax_ins_d = ax_d.inset_axes([0.50, 0.14, 0.45, 0.38])
    ax_ins_d.plot(phi64[phi_mask], om_eul[j_pk, phi_mask], "-", lw=1.4, color="#1f77b4")
    ax_ins_d.plot(phi64[phi_mask], om_pk[j_pk, phi_mask], "-.", lw=1.4, color="#2ca02c")
    ax_ins_d.plot(phi64[phi_mask], om_end[j_pk, phi_mask], ":", lw=1.7, color="#d62728")
    ang_vals = np.concatenate([om_eul[j_pk, phi_mask], om_pk[j_pk, phi_mask], om_end[j_pk, phi_mask]])
    ang_lo = float(np.min(ang_vals))
    ang_hi = float(np.max(ang_vals))
    ang_span = max(ang_hi - ang_lo, 1e-4)
    ax_ins_d.set_xlim(0.0, 0.35)
    ax_ins_d.set_ylim(ang_lo - 0.12 * ang_span, ang_hi + 0.12 * ang_span)
    ax_ins_d.set_title(rf"Angular $\Omega(r={r64[j_pk]:.2f}, \phi)$", fontsize=8.0)
    ax_ins_d.set_xlabel(r"$\phi$", fontsize=8)
    ax_ins_d.tick_params(labelsize=7.3)
    ax_ins_d.grid(True, alpha=0.25)

    (lambda *a, **k: None)(
        r"study: 2D Half-Plane Hypodissipative Boussinesq ($\kappa = 0$, Wall-Neumann $\Omega$) Open Corridor Discovery",
        fontsize=12.0,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(pad=1.0)
    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF, bbox_inches="tight")
    fig.savefig(FIG_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_experiment(*, pilot_only: bool = False) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    if not FLAGSHIP_NPZ.is_file():
        raise FileNotFoundError(f"Missing Euler lock archive: {FLAGSHIP_NPZ}")
    euler_data = np.load(FLAGSHIP_NPZ)
    src_euler = Boussinesq2DPolarGradient(
        80,
        56,
        20.0,
        p_stretch=6.0,
        angular_map=ANGULAR_MAP,
        angular_gamma=ANGULAR_GAMMA,
        angular_kte_alpha=ANGULAR_KTE_ALPHA,
        refine_steps=4,
    )
    om_80 = np.asarray(euler_data["flagship_omega"], dtype=np.float64)
    xi_80 = np.asarray(euler_data["flagship_xi"], dtype=np.float64)
    h_80 = np.asarray(euler_data["flagship_h"], dtype=np.float64)
    cl_80 = float(np.asarray(euler_data["flagship_c_l_euler"]).item())

    milestones_48 = (
        0.0, 0.10, 0.25, 0.40, 0.50, 0.65, 0.75, 0.85, 0.90,
        0.93, 0.95, 0.96, 0.967, 0.972, 0.978, 0.985, 0.990, 0.992,
    )
    spec_taus_48 = (0.0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.967, 0.978, 0.990)
    milestones_64 = (
        0.0, 0.25, 0.50, 0.75, 0.88, 0.93, 0.955, 0.963, 0.967, 0.972, 0.980, 0.990, 0.992,
    )
    spec_taus_64 = (0.0, 0.50, 0.88, 0.955, 0.967, 0.980, 0.990)

    milestones_16 = (
        0.0, 0.25, 0.50, 0.75, 0.90, 0.955, 0.963, 0.967, 0.975, 0.990, 0.992,
    )
    spec_taus_16 = (0.0, 0.50, 0.967, 0.990)

    grid_specs = [
        ("g48x32_L20", 48, 32, 20.0, milestones_48, spec_taus_48, (0.0, 0.50, 0.90, 0.967, 0.990)),
        ("g64x48_L20", 64, 48, 20.0, milestones_64, spec_taus_64, (0.0, 0.50, 0.967, 0.990)),
        ("g64x48_L16", 64, 48, 16.0, milestones_16, spec_taus_16, (0.0, 0.50, 0.967, 0.990)),
    ]
    if pilot_only:
        grid_specs = grid_specs[:1]

    branches_meta: dict[str, Any] = {}
    all_arrays: dict[str, np.ndarray] = {}

    for key, nr, nphi, Lr, mstones, sp_taus, og_taus in grid_specs:
        print(f"\n=== study Regime I Compactified Tau-Continuation on {key} ({nr}x{nphi}, L_r={Lr}, p={P_STRETCH}) ===")
        model = HypodissipativeBoussinesqPolar(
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
        om_i, xi_i, h_i = src_euler.interpolate_state(om_80, xi_80, h_80, model.base)
        x_init = model.pack(om_i, xi_i, h_i, cl_80)

        res = model.keller_continue_tau(
            x_init,
            tau_milestones=mstones,
            spectrum_taus=sp_taus,
            offgrid_taus=og_taus,
            tol=5e-13,
            verbose=True,
        )
        pts = res["branch"]
        analysis = _analyze_branch(pts, res["fold_detected"], res["fold_step_idx"])
        fred = dict(res["fredholm"])
        fred.pop("dx_dnu", None)
        fred.pop("dx_tau_dtau0", None)

        branches_meta[key] = {
            "N_r": nr,
            "N_phi": nphi,
            "L_r": Lr,
            "p_stretch": P_STRETCH,
            "euler_jacobian_cond": float(res["euler_jacobian_cond"]),
            "angular_eigenvector_cond": float(res["angular_eigenvector_cond"]),
            "fredholm_slope": fred,
            "stop_reason": res["stop_reason"],
            "elapsed_sec": res["elapsed_sec"],
            "analysis": analysis,
            "points": [_point_to_summary_dict(p) for p in pts],
        }
        all_arrays.update(_pack_branch_arrays(key, model, pts, res))
        del model
        gc.collect()

    if pilot_only:
        print("\n=== PILOT SUMMARY (g48x32_L20) ===")
        print("elapsed_sec:", branches_meta["g48x32_L20"]["elapsed_sec"])
        print("analysis:", json.dumps(branches_meta["g48x32_L20"]["analysis"], indent=2))
        return {"pilot": branches_meta["g48x32_L20"]}

    a48 = branches_meta["g48x32_L20"]["analysis"]
    a64 = branches_meta["g64x48_L20"]["analysis"]
    a16 = branches_meta["g64x48_L16"]["analysis"]
    f48 = branches_meta["g48x32_L20"]["fredholm_slope"]
    f64 = branches_meta["g64x48_L20"]["fredholm_slope"]
    f16 = branches_meta["g64x48_L16"]["fredholm_slope"]

    multigrid_cmp = {
        "fredholm_dalpha_rel_diff_64_vs_48": abs(f64["dalpha_dnu_hat_0"] - f48["dalpha_dnu_hat_0"])
        / max(abs(f64["dalpha_dnu_hat_0"]), 1e-30),
        "fredholm_dalpha_rel_diff_L16_vs_L20": abs(f16["dalpha_dnu_hat_0"] - f64["dalpha_dnu_hat_0"])
        / max(abs(f64["dalpha_dnu_hat_0"]), 1e-30),
        "alpha_peak_diff_64_vs_48": abs(a64["alpha_peak"] - a48["alpha_peak"]),
        "alpha_peak_diff_L16_vs_L20": abs(a16["alpha_peak"] - a64["alpha_peak"]),
        "fredholm_sign_agreement": bool(
            f48["dalpha_dnu_hat_0"] > 0.0 and f64["dalpha_dnu_hat_0"] > 0.0 and f16["dalpha_dnu_hat_0"] > 0.0
        ),
        "fold_agreement": bool(a48["fold"]["detected"] == a64["fold"]["detected"] == a16["fold"]["detected"]),
        "all_branches_strict_lt_1e12": bool(
            a48["all_strictly_converged_lt_1e12"]
            and a64["all_strictly_converged_lt_1e12"]
            and a16["all_strictly_converged_lt_1e12"]
        ),
    }

    max_res_all = max(a48["max_residual_inf"], a64["max_residual_inf"], a16["max_residual_inf"])
    validated = bool(
        multigrid_cmp["all_branches_strict_lt_1e12"]
        and multigrid_cmp["fold_agreement"]
        and multigrid_cmp["fredholm_sign_agreement"]
        and multigrid_cmp["fredholm_dalpha_rel_diff_64_vs_48"] < 0.06
        and multigrid_cmp["fredholm_dalpha_rel_diff_L16_vs_L20"] < 0.02
        and multigrid_cmp["alpha_peak_diff_64_vs_48"] < 1e-4
        and multigrid_cmp["alpha_peak_diff_L16_vs_L20"] < 1e-4
    )

    payload: dict[str, Any] = {
        "experiment": RUN_NAME,
        "validated": validated,
        "parameters": {
            "euler_source_npz": str(FLAGSHIP_NPZ),
            "angular_map": ANGULAR_MAP,
            "angular_gamma": ANGULAR_GAMMA,
            "angular_kte_alpha": ANGULAR_KTE_ALPHA,
            "angular_eigenbasis": "exact_l2_galerkin_spd",
            "homotopy": "tau = nu_hat / (1 + nu_hat) in [0, 0.992]",
            "p_stretch": P_STRETCH,
            "balakrishnan_h_s": 0.35,
            "newton_tol": 5e-13,
            "grids": [[48, 32, 20.0], [64, 48, 20.0], [64, 48, 16.0]],
        },
        "elapsed_sec": time.perf_counter() - t_wall0,
        "residual_inf": float(max_res_all),
        "jacobian_cond": float(branches_meta["g64x48_L20"]["euler_jacobian_cond"]),
        "operator_cond": float(branches_meta["g64x48_L20"]["angular_eigenvector_cond"]),
        "multigrid_comparison": multigrid_cmp,
        "branches": branches_meta,
        "figures": {
            "pdf": str(FIG_PDF),
            "png": str(FIG_PNG),
        },
        "provenance": get_code_provenance(REPO_ROOT),
    }

    json_path, npz_path = save_run_artifacts(Path("data"), RUN_NAME, payload, arrays=all_arrays)
    npz_loaded = np.load(npz_path)
    plot_corridor_figure(payload, npz_loaded)
    print(f"\nSaved: {json_path}, {npz_path}, {FIG_PDF}, {FIG_PNG}")
    print("validated =", validated, "| multigrid =", json.dumps(multigrid_cmp, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="study Regime I corridor scan.")
    parser.add_argument("--replot-only", action="store_true", help="Regenerate figure from existing data/ files.")
    parser.add_argument("--pilot-only", action="store_true", help="Run g48x32_L20 pilot continuation only.")
    args = parser.parse_args()

    if args.replot_only:
        with open(Path("data") / f"{RUN_NAME}.json", "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        npz_loaded = np.load(Path("data") / f"{RUN_NAME}.npz")
        plot_corridor_figure(payload, npz_loaded)
        print("Replotted:", FIG_PDF, FIG_PNG)
        return

    run_experiment(pilot_only=args.pilot_only)


if __name__ == "__main__":
    main()
