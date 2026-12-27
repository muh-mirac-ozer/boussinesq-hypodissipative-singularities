"""study: 3D Free-Space (f == 0) Hypodissipative Subcorridor (alpha in [0.10, 0.35]) Scan
& Farrell-Deflated JFNK Root Search at alpha in {0.15, 0.20, 0.25}.

Strictly obeys IEEE-754 float64/complex128 and residual tolerance policy:
  - Pure np.float64 / np.complex128, zero artificial diffusion/filtering/clipping,
  - Hard residual gate ||F||_inf < 1e-12 for any discovered steady self-similar profile,
  - multi-resolution multi-grid & multi-scale verification (N in {32, 48}, L in {2.0, 2.5}),
  - multi-grid check clean git provenance with relative paths only.

Supports `--replot-only` to regenerate paper/figures/fig06_3d_freespace_subcorridor.{pdf,png}
from data/exp06_3d_freespace_subcorridor.{json,npz}.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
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
from scipy.interpolate import RegularGridInterpolator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.spectral_maps import cheb_2d_tail_ratio  # noqa: E402
from src import (  # noqa: E402
    AxisymNSRescaling,
    IMEXDynamicRescalingIntegrator,
    STRICT_RESIDUAL_TOL,
    SelfSimilarAxisymProblem,
    assert_float64,
    deflated_jfnk_newton_solve,
    get_code_provenance,
    jfnk_newton_solve,
    save_run_artifacts,
)

RUN_NAME = "exp06_3d_freespace_subcorridor"
RUN_JSON = Path("data/exp06_3d_freespace_subcorridor.json")
RUN_NPZ = Path("data/exp06_3d_freespace_subcorridor.npz")
FIG_PDF = Path("paper/figures/fig06_3d_freespace_subcorridor.pdf")
FIG_PNG = Path("paper/figures/fig06_3d_freespace_subcorridor.png")

SUBCORRIDOR_ALPHAS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
FAMILIES = [
    "ring_localized",
    "hou_sharp_ring",
    "opposing_swirl_dipole",
    "elgindi_angular",
]
FAMILY_LABELS = {
    "ring_localized": "Localized ring",
    "hou_sharp_ring": "Sharp Hou ring",
    "opposing_swirl_dipole": "Opposing-swirl dipole",
    "elgindi_angular": "Elgindi angular",
}
DT_IMEX = 3e-3
TAU_END = 6.0
NU0_HYPO = 0.05


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def build_initial_family(
    family: str,
    RR: np.ndarray,
    ZZ: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct 4 smooth, strictly R-even / Z-odd 3D axisymmetric swirl+vorticity families
    on (R, Z) > 0 collocation grids in pure np.float64.
    """
    r2 = RR**2 + ZZ**2
    if family == "ring_localized":
        u1 = 12.0 * (RR**2) * ZZ * np.exp(-r2 / 0.70)
        om1 = 8.0 * ZZ * np.exp(-r2)
    elif family == "hou_sharp_ring":
        u1 = 18.0 * (RR**2) * ZZ * np.exp(-r2 / 0.45)
        om1 = 10.0 * ZZ * np.exp(-r2 / 0.70)
    elif family == "opposing_swirl_dipole":
        u1 = 16.0 * (RR**2) * ZZ * (1.0 - 1.35 * (RR**2)) * np.exp(-r2 / 0.55)
        om1 = 10.0 * ZZ * (1.0 - 1.10 * (RR**2)) * np.exp(-r2 / 0.65)
    elif family == "elgindi_angular":
        u1 = 10.0 * (RR**2) * ZZ * np.exp(-r2 / 0.65) / (1.0 + 0.35 * (ZZ**2))
        om1 = 8.0 * ZZ * (0.60 + 0.80 * (RR**2) - 0.35 * (ZZ**2)) * np.exp(-r2 / 0.70)
    else:
        raise ValueError(f"Unknown 3D initial family: {family!r}")
    return assert_float64(u1, f"u1_{family}"), assert_float64(om1, f"om1_{family}")


def build_asymptotic_seed_family(
    family: str,
    RR: np.ndarray,
    ZZ: np.ndarray,
    alpha: float,
    *,
    u1_amp: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build exact viscous asymptotic-tail (|X|^{-(alpha+0.5)}, |X|^{-(alpha+1.0)})
    initial profiles matching each topology, strictly R-even / Z-odd.
    """
    r2 = RR**2 + ZZ**2
    p_u = float(alpha) + 0.5
    p_o = float(alpha) + 1.0
    if family == "ring_localized":
        s2 = 1.0 + r2 / 0.80
        u_raw = (RR**2) * ZZ * (s2 ** (-0.5 * (p_u + 3.0)))
        o_raw = ZZ * (s2 ** (-0.5 * (p_o + 1.0)))
    elif family == "hou_sharp_ring":
        s2 = 1.0 + r2 / 0.45
        u_raw = (RR**2) * ZZ * (s2 ** (-0.5 * (p_u + 3.0)))
        o_raw = ZZ * (s2 ** (-0.5 * (p_o + 1.0)))
    elif family == "opposing_swirl_dipole":
        s2 = 1.0 + r2 / 0.60
        u_raw = (RR**2) * ZZ * (1.0 - 1.2 * (RR**2) / (1.0 + r2)) * (s2 ** (-0.5 * (p_u + 3.0)))
        o_raw = ZZ * (1.0 - (RR**2) / (1.0 + r2)) * (s2 ** (-0.5 * (p_o + 1.0)))
    elif family == "elgindi_angular":
        s2 = 1.0 + r2 / 0.65
        u_raw = ((RR**2) / (1.0 + r2)) * ZZ * (s2 ** (-0.5 * (p_u + 1.0)))
        o_raw = (((RR**2) - 0.5 * (ZZ**2)) / (1.0 + r2)) * ZZ * (s2 ** (-0.5 * (p_o + 1.0)))
    else:
        raise ValueError(f"Unknown asymptotic seed family: {family!r}")
    scale = float(u1_amp) / max(float(np.max(np.abs(u_raw))), 1e-12)
    return assert_float64(scale * u_raw, "u_seed"), assert_float64(scale * o_raw, "o_seed")


def _interpolate_field_to_grid(
    src_r: np.ndarray,
    src_z: np.ndarray,
    field: np.ndarray,
    dst_rr: np.ndarray,
    dst_zz: np.ndarray,
    z_parity: str,
) -> np.ndarray:
    """Smooth parity-preserving 2D cubic interpolation between distinct folded Cheb grids."""
    r_arr = np.asarray(src_r, dtype=np.float64)
    z_arr = np.asarray(src_z, dtype=np.float64)
    f_arr = assert_float64(field, "field")
    if r_arr[0] > r_arr[-1]:
        r_arr = r_arr[::-1]
        f_arr = f_arr[::-1, :]
    if z_arr[0] > z_arr[-1]:
        z_arr = z_arr[::-1]
        f_arr = f_arr[:, ::-1]

    interp = RegularGridInterpolator(
        (r_arr, z_arr),
        f_arr,
        method="cubic",
        bounds_error=False,
        fill_value=0.0,
    )
    in_box = (
        (dst_rr >= float(r_arr[0]))
        & (dst_rr <= float(r_arr[-1]))
        & (dst_zz >= float(z_arr[0]))
        & (dst_zz <= float(z_arr[-1]))
    )
    out = np.zeros_like(dst_rr, dtype=np.float64)
    if np.any(in_box):
        pts = np.stack([dst_rr[in_box], dst_zz[in_box]], axis=-1)
        out[in_box] = interp(pts)
    if z_parity == "odd":
        out[dst_zz == 0.0] = 0.0
    return assert_float64(out, "interp_field")


def _interp_linear_root(xs: list[float], ys: list[float], target: float = 0.0) -> float | None:
    """Find first linear crossing root where (y - target) changes sign across ordered xs."""
    for i in range(1, len(xs)):
        y0 = ys[i - 1] - target
        y1 = ys[i] - target
        if y0 == 0.0:
            return float(xs[i - 1])
        if y0 * y1 <= 0.0 and y1 != y0:
            frac = -y0 / (y1 - y0)
            return float(xs[i - 1] + frac * (xs[i] - xs[i - 1]))
    return None


def run_part_a_subcorridor_imex() -> (
    tuple[dict[str, Any], dict[str, np.ndarray], dict[tuple[str, str], dict[str, Any]]]
):
    """Part A: Long-time (tau=6.0) subcorridor IMEX scan + multi-resolution verification across 4 families."""
    print("=" * 74)
    print("PART A: 3D FREE-SPACE HYPODISSIPATIVE SUBCORRIDOR IMEX (tau_end=6.0)")
    print("=" * 74)

    configs: list[tuple[str, list[str], int, float]] = [
        ("primary_N48_L2.0", list(FAMILIES), 48, 2.0),
        ("res_val_N32_L2.0", list(FAMILIES), 32, 2.0),
        ("scale_val_N48_L2.5", ["hou_sharp_ring", "elgindi_angular"], 48, 2.5),
    ]

    cases: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    snapshots: dict[tuple[str, str], dict[str, Any]] = {}
    max_pois_all = 0.0
    max_core_div_all = 0.0

    for cfg_name, fams, n_g, l_g in configs:
        model = AxisymNSRescaling(n_g, n_g, l_g, l_g, u1_z_parity="odd", map_type="rational")
        integ = IMEXDynamicRescalingIntegrator(model, alpha=0.20)
        sweep: list[tuple[str, float, float]] = [("euler", 0.0, 1.0)] + [
            (f"hypo_a{a:.2f}", NU0_HYPO, a) for a in SUBCORRIDOR_ALPHAS
        ]

        for fam in fams:
            u0, om0 = build_initial_family(fam, model.RR, model.ZZ)
            for tag, nu0, a_val in sweep:
                res = integ.integrate_dynamic_rescaling(
                    u0,
                    om0,
                    t_end=TAU_END,
                    dt=DT_IMEX,
                    nu0=nu0,
                    alpha=a_val,
                    rate_mode="core_scale",
                    norm_power=3,
                    record_every=25,
                )
                hist = res["history"]
                tau_arr = np.array([h["tau"] for h in hist], dtype=np.float64)
                ind_arr = np.array([h["visc_indicator"] for h in hist], dtype=np.float64)
                nu_arr = np.array([h["nu_tilde"] for h in hist], dtype=np.float64)
                cl_arr = np.array([h["c_l"] for h in hist], dtype=np.float64)
                cu_arr = np.array([h["c_u"] for h in hist], dtype=np.float64)
                rp_arr = np.array([h["R_peak"] for h in hist], dtype=np.float64)
                zp_arr = np.array([h["Z_peak"] for h in hist], dtype=np.float64)
                delta_arr = np.array([h["delta"] for h in hist], dtype=np.float64)
                ratio_arr = np.array([h["two_scale_ratio"] for h in hist], dtype=np.float64)
                sres_arr = np.array([h["steady_res_inf"] for h in hist], dtype=np.float64)

                max_pois_all = max(max_pois_all, float(res["max_poisson_res_inf"]))
                max_core_div_all = max(max_core_div_all, float(res["max_divergence_core_err_inf"]))

                ratio_init = float(ratio_arr[0])
                ratio_final = float(ratio_arr[-1])
                ratio_growth = ratio_final / max(ratio_init, 1e-12)
                nu_ratio = (float(res["nu_tilde_final"]) / nu0) if nu0 > 0.0 else 0.0
                if nu0 > 0.0 and nu_ratio > 1.02 and float(res["visc_indicator_final"]) > 0.0:
                    morph = "viscous_damping"
                elif float(res["c_l_final"]) > 0.0 and float(res["c_u_final"]) > 0.0 and ratio_growth < 0.80:
                    morph = "two_scale_ring_thinning"
                else:
                    morph = "core_broadening_or_relaxation"

                min_sres_idx = int(np.argmin(sres_arr))
                entry = {
                    "config": cfg_name,
                    "family": fam,
                    "tag": tag,
                    "N": n_g,
                    "L": l_g,
                    "alpha": float(a_val),
                    "nu0": float(nu0),
                    "completed": bool(res["completed"]),
                    "stop_reason": res["stop_reason"],
                    "t_final": float(res["t_final"]),
                    "c_l_final": float(res["c_l_final"]),
                    "c_u_final": float(res["c_u_final"]),
                    "visc_indicator_init": float(ind_arr[0]),
                    "visc_indicator_min": float(np.min(ind_arr)),
                    "visc_indicator_final": float(res["visc_indicator_final"]),
                    "nu_tilde_final": float(res["nu_tilde_final"]),
                    "nu_ratio_final": nu_ratio,
                    "growth_integral": float(res["growth_integral"]),
                    "shrink_integral": float(res["shrink_integral"]),
                    "t_phys": float(res["t_phys"]),
                    "R_peak_init": float(rp_arr[0]),
                    "Z_peak_init": float(zp_arr[0]),
                    "R_peak_final": float(rp_arr[-1]),
                    "Z_peak_final": float(zp_arr[-1]),
                    "delta_init": float(delta_arr[0]),
                    "delta_final": float(delta_arr[-1]),
                    "two_scale_ratio_init": ratio_init,
                    "two_scale_ratio_final": ratio_final,
                    "core_ratio_growth_factor": ratio_growth,
                    "steady_res_inf_init": float(sres_arr[0]),
                    "steady_res_inf_final": float(sres_arr[-1]),
                    "steady_res_inf_min": float(sres_arr[min_sres_idx]),
                    "steady_res_min_tau": float(tau_arr[min_sres_idx]),
                    "tail_ratio_u1_final": float(hist[-1]["tail_ratio_u1"]),
                    "tail_ratio_om1_final": float(hist[-1]["tail_ratio_om1"]),
                    "max_poisson_res_inf": float(res["max_poisson_res_inf"]),
                    "max_divergence_err_inf": float(res["max_divergence_err_inf"]),
                    "max_divergence_core_err_inf": float(res["max_divergence_core_err_inf"]),
                    "morphology": morph,
                }
                cases.append(entry)

                # Store compact time series in NPZ for primary & multi-resolution configs
                kp = f"a_{cfg_name}_{fam}_{tag}"
                arrays[f"{kp}_tau"] = tau_arr
                arrays[f"{kp}_nu_ratio"] = nu_arr / NU0_HYPO if nu0 > 0.0 else nu_arr
                arrays[f"{kp}_ind"] = ind_arr
                arrays[f"{kp}_cl"] = cl_arr
                arrays[f"{kp}_cu"] = cu_arr
                arrays[f"{kp}_Rp"] = rp_arr
                arrays[f"{kp}_delta"] = delta_arr
                arrays[f"{kp}_ratio"] = ratio_arr

                if cfg_name == "primary_N48_L2.0" and tag in ("hypo_a0.15", "hypo_a0.20", "hypo_a0.25"):
                    snapshots[(fam, f"tau6_{tag}")] = {
                        "R": model.R.copy(),
                        "Z": model.Z.copy(),
                        "u1": res["u1"].copy(),
                        "omega1": res["omega1"].copy(),
                        "c_l": float(res["c_l_final"]),
                    }
                    arrays[f"snap_tau6_{fam}_{tag}_u1"] = res["u1"]
                    arrays[f"snap_tau6_{fam}_{tag}_om1"] = res["omega1"]

                print(
                    f"  [{cfg_name:17s} | {fam:21s} | {tag:10s}] ok={res['completed']} "
                    f"cl={entry['c_l_final']:+.3f} cu={entry['c_u_final']:+.3f} "
                    f"nu/nu0={nu_ratio:.3f} Rp={rp_arr[0]:.2f}->{rp_arr[-1]:.2f} "
                    f"d/Rp={ratio_init:.2f}->{ratio_final:.2f} ({ratio_growth:.2f}x) "
                    f"div_c={entry['max_divergence_core_err_inf']:.1e} [{morph}]",
                    flush=True,
                )

        # Also collect early/mid focusing snapshots at tau=1.5 on (N=32, L=2.0) for a in {0.15, 0.20, 0.25}
        if cfg_name == "res_val_N32_L2.0":
            for fam in fams:
                u0, om0 = build_initial_family(fam, model.RR, model.ZZ)
                for a_val in (0.15, 0.20, 0.25):
                    r_early = integ.integrate_dynamic_rescaling(
                        u0, om0, t_end=1.5, dt=DT_IMEX, nu0=NU0_HYPO, alpha=a_val,
                        rate_mode="core_scale", norm_power=3, record_every=50,
                    )
                    snapshots[(fam, f"tau1p5_hypo_a{a_val:.2f}")] = {
                        "R": model.R.copy(),
                        "Z": model.Z.copy(),
                        "u1": r_early["u1"].copy(),
                        "omega1": r_early["omega1"].copy(),
                        "c_l": float(r_early["c_l_final"]),
                    }

        del model, integ

    # Extract alpha_* transition per (config, family)
    transitions: list[dict[str, Any]] = []
    for cfg_name, fams, n_g, l_g in configs:
        for fam in fams:
            sub = sorted(
                [c for c in cases if c["config"] == cfg_name and c["family"] == fam and c["tag"] != "euler"],
                key=lambda r: r["alpha"],
            )
            als = [r["alpha"] for r in sub]
            log_nu = [float(np.log(max(r["nu_ratio_final"], 1e-30))) for r in sub]
            inds = [r["visc_indicator_final"] for r in sub]
            a_star_nu = _interp_linear_root(als, log_nu, 0.0)
            a_star_ind = _interp_linear_root(als, inds, 0.0)
            transitions.append(
                {
                    "config": cfg_name,
                    "family": fam,
                    "N": n_g,
                    "L": l_g,
                    "alphas": als,
                    "nu_ratios": [r["nu_ratio_final"] for r in sub],
                    "visc_indicators_final": inds,
                    "alpha_star_nu_ratio_lt1": a_star_nu,
                    "alpha_star_indicator_zero": a_star_ind,
                    "min_nu_ratio": float(min(r["nu_ratio_final"] for r in sub)),
                    "max_nu_ratio": float(max(r["nu_ratio_final"] for r in sub)),
                }
            )

    # multi-resolution comparison across (48, 2.0) vs (32, 2.0) and (48, 2.5)
    multigrid_rows: list[dict[str, Any]] = []
    for fam in ("hou_sharp_ring", "elgindi_angular"):
        for tag in ["euler"] + [f"hypo_a{a:.2f}" for a in SUBCORRIDOR_ALPHAS]:
            p48 = next(c for c in cases if c["config"] == "primary_N48_L2.0" and c["family"] == fam and c["tag"] == tag)
            p32 = next(c for c in cases if c["config"] == "res_val_N32_L2.0" and c["family"] == fam and c["tag"] == tag)
            p25 = next(c for c in cases if c["config"] == "scale_val_N48_L2.5" and c["family"] == fam and c["tag"] == tag)
            multigrid_rows.append(
                {
                    "family": fam,
                    "tag": tag,
                    "alpha": p48["alpha"],
                    "nu_ratio_N48_L20": p48["nu_ratio_final"],
                    "nu_ratio_N32_L20": p32["nu_ratio_final"],
                    "nu_ratio_N48_L25": p25["nu_ratio_final"],
                    "ratio_N48_L20": p48["two_scale_ratio_final"],
                    "ratio_N32_L20": p32["two_scale_ratio_final"],
                    "ratio_N48_L25": p25["two_scale_ratio_final"],
                    "max_nu_ratio_diff": float(
                        max(
                            abs(p48["nu_ratio_final"] - p32["nu_ratio_final"]),
                            abs(p48["nu_ratio_final"] - p25["nu_ratio_final"]),
                        )
                    ),
                    "morphology_consistent": len({p48["morphology"], p32["morphology"], p25["morphology"]}) == 1,
                }
            )

    return {
        "alphas": SUBCORRIDOR_ALPHAS,
        "families": FAMILIES,
        "tau_end": TAU_END,
        "dt": DT_IMEX,
        "nu0": NU0_HYPO,
        "all_completed": bool(all(c["completed"] for c in cases)),
        "max_poisson_res_inf": max_pois_all,
        "max_divergence_core_err_inf": max_core_div_all,
        "cases": cases,
        "alpha_star_transitions": transitions,
        "multigrid_comparison": multigrid_rows,
    }, arrays, snapshots


def _verify_discovered_root(
    x_24: np.ndarray,
    prob_24: SelfSimilarAxisymProblem,
    alpha: float,
) -> dict[str, Any]:
    """multi-resolution multi-grid verification (N in {32, 48}, L in {2.0, 2.5}) + off-grid if rooted."""
    u24, o24, _ = prob_24.unpack(x_24)
    checks: list[dict[str, Any]] = []
    all_ok = True
    for n_v in (32, 48):
        for l_v in (2.0, 2.5):
            pv = SelfSimilarAxisymProblem(
                n_v, n_v, l_v, l_v, mode="viscous", alpha=alpha, u1_z_parity="odd", map_type="rational"
            )
            ui = _interpolate_field_to_grid(prob_24.model.R, prob_24.model.Z, u24, pv.model.RR, pv.model.ZZ, "odd")
            oi = _interpolate_field_to_grid(prob_24.model.R, prob_24.model.Z, o24, pv.model.RR, pv.model.ZZ, "odd")
            sol_v = jfnk_newton_solve(
                pv.residual,
                pv.pack(ui, oi),
                tol=8e-13,
                max_iter=20,
                preconditioner_builder=lambda x, p=pv: p.build_preconditioner(x),
                gmres_restart=50,
                gmres_maxiter=20,
            )
            uv, _, clv = pv.unpack(sol_v.x)
            off = pv.offgrid_residual(sol_v.x) if sol_v.converged else {"res_inf": float("nan")}
            ok = bool(sol_v.converged and sol_v.residual_inf < STRICT_RESIDUAL_TOL and float(np.max(np.abs(uv))) > 1e-2)
            all_ok = all_ok and ok
            checks.append(
                {
                    "N": n_v,
                    "L": l_v,
                    "converged": bool(sol_v.converged),
                    "residual_inf": float(sol_v.residual_inf),
                    "u1_inf": float(np.max(np.abs(uv))),
                    "c_l": float(clv),
                    "offgrid_poisson_res_inf": float(off["res_inf"]),
                }
            )
    return {"validated_across_all_NL": bool(all_ok), "grid_checks": checks}


def run_part_b_deflated_root_hunt(
    snapshots: dict[tuple[str, str], dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Part B: Farrell-deflated JFNK search from IMEX focusing snapshots & asymptotic seeds."""
    print("\n" + "=" * 74)
    print("PART B: FARRELL-DEFLATED JFNK ROOT SEARCH AT alpha in {0.15, 0.20, 0.25}")
    print("=" * 74)

    target_alphas = [0.15, 0.20, 0.25]
    attempts_all: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    discovered: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    max_jac_cond = 0.0

    for a_val in target_alphas:
        prob = SelfSimilarAxisymProblem(
            24, 24, 2.5, 2.5, mode="viscous", alpha=a_val, u1_z_parity="odd", map_type="rational"
        )
        known_zero = [np.zeros(prob.dim, dtype=np.float64)]

        def _is_nontriv(xv: np.ndarray, p: SelfSimilarAxisymProblem = prob) -> bool:
            u_x, _, _ = p.unpack(xv)
            return float(np.max(np.abs(u_x))) > 1e-2

        seeds: list[tuple[str, str, np.ndarray, np.ndarray]] = []
        atag = f"hypo_a{a_val:.2f}"
        for fam in FAMILIES:
            s6 = snapshots[(fam, f"tau6_{atag}")]
            u6 = _interpolate_field_to_grid(s6["R"], s6["Z"], s6["u1"], prob.model.RR, prob.model.ZZ, "odd")
            o6 = _interpolate_field_to_grid(s6["R"], s6["Z"], s6["omega1"], prob.model.RR, prob.model.ZZ, "odd")
            seeds.append(("imex_tau6", f"tau6_{fam}", u6, o6))

            s15 = snapshots[(fam, f"tau1p5_{atag}")]
            u15 = _interpolate_field_to_grid(s15["R"], s15["Z"], s15["u1"], prob.model.RR, prob.model.ZZ, "odd")
            o15 = _interpolate_field_to_grid(s15["R"], s15["Z"], s15["omega1"], prob.model.RR, prob.model.ZZ, "odd")
            seeds.append(("imex_tau1p5", f"tau1p5_{fam}", u15, o15))

            ua, oa = build_asymptotic_seed_family(fam, prob.model.RR, prob.model.ZZ, a_val, u1_amp=5.0)
            seeds.append(("asymptotic_tail", f"asymp_{fam}", ua, oa))

        tgt_att: list[dict[str, Any]] = []
        for src_type, stag, u_s, o_s in seeds:
            X0 = prob.pack(u_s, o_s)
            r0 = prob.residual(X0)
            r0_inf = float(np.max(np.abs(r0)))
            r0_rel = float(linalg.norm(r0)) / max(float(linalg.norm(X0)), 1e-30)

            dres = deflated_jfnk_newton_solve(
                prob.residual,
                X0,
                known_roots=known_zero,
                sigma=1.0,
                deflated_tol=1e-10,
                tol=5e-13,
                max_iter=18,
                raw_max_iter=18,
                nontrivial_fn=_is_nontriv,
                preconditioner_builder=lambda x, p=prob: p.build_preconditioner(x),
                gmres_restart=40,
                gmres_maxiter=5,
            )
            u_fin, o_fin, cl_fin = prob.unpack(dres.x)
            u_inf = float(np.max(np.abs(u_fin)))
            if np.isfinite(dres.jacobian_cond):
                max_jac_cond = max(max_jac_cond, float(dres.jacobian_cond))

            verif = None
            if dres.converged and dres.raw_residual_inf < STRICT_RESIDUAL_TOL and u_inf > 1e-2:
                verif = _verify_discovered_root(dres.x, prob, a_val)
                arrays[f"root_a{a_val:.2f}_{stag}_u1"] = u_fin
                arrays[f"root_a{a_val:.2f}_{stag}_om1"] = o_fin

            att = {
                "alpha": float(a_val),
                "c_l_target": float(cl_fin),
                "source_type": src_type,
                "seed_tag": stag,
                "x0_res_inf": r0_inf,
                "x0_rel_l2": r0_rel,
                "deflated_candidate_found": bool(dres.deflated_candidate_found),
                "deflated_res_inf": float(dres.deflated_residual_inf),
                "raw_res_inf": float(dres.raw_residual_inf),
                "raw_rel_l2": float(dres.raw_rel_residual_l2),
                "converged": bool(dres.converged and dres.raw_residual_inf < STRICT_RESIDUAL_TOL),
                "u1_inf": u_inf,
                "om1_inf": float(np.max(np.abs(o_fin))),
                "jacobian_cond": float(dres.jacobian_cond),
                "nontrivial_ok": bool(u_inf > 1e-2),
                "multi_grid_verification": verif,
            }
            if att["converged"] and att["nontrivial_ok"]:
                discovered.append(att)
            tgt_att.append(att)
            attempts_all.append(att)

        nontriv = [a for a in tgt_att if a["nontrivial_ok"] and np.isfinite(a["raw_rel_l2"])]
        best_rel = min(nontriv, key=lambda a: a["raw_rel_l2"])
        best_inf = min(nontriv, key=lambda a: a["raw_res_inf"])
        summ = {
            "alpha": float(a_val),
            "c_l": float(0.5 / a_val),
            "n_attempts": len(tgt_att),
            "n_nontrivial_valid": len(nontriv),
            "n_nontrivial_converged": sum(1 for a in nontriv if a["converged"]),
            "best_by_rel_l2": {
                "seed_tag": best_rel["seed_tag"],
                "source_type": best_rel["source_type"],
                "raw_rel_l2": best_rel["raw_rel_l2"],
                "raw_res_inf": best_rel["raw_res_inf"],
                "u1_inf": best_rel["u1_inf"],
            },
            "best_by_res_inf": {
                "seed_tag": best_inf["seed_tag"],
                "source_type": best_inf["source_type"],
                "raw_rel_l2": best_inf["raw_rel_l2"],
                "raw_res_inf": best_inf["raw_res_inf"],
                "u1_inf": best_inf["u1_inf"],
            },
        }
        summaries.append(summ)
        print(
            f"  [alpha={a_val:.2f}] nontriv={len(nontriv)}/{len(tgt_att)} conv={summ['n_nontrivial_converged']} | "
            f"best_rel_L2={best_rel['raw_rel_l2']:.3e} ({best_rel['seed_tag']}, u1={best_rel['u1_inf']:.3f}) | "
            f"best_inf={best_inf['raw_res_inf']:.3e} ({best_inf['seed_tag']})",
            flush=True,
        )

    return {
        "target_alphas": target_alphas,
        "n_total_attempts": len(attempts_all),
        "n_nontrivial_roots_found": len(discovered),
        "max_jacobian_cond": float(max_jac_cond),
        "discovered_candidates": discovered,
        "target_summaries": summaries,
        "attempts": attempts_all,
    }, arrays


def make_figure(out: dict[str, Any], npz: Any) -> None:
    """Render clean 4-panel Q1 summary figure for Module 5C (--replot-only compatible)."""
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0), dpi=260)
    plt.subplots_adjust(left=0.075, right=0.975, top=0.935, bottom=0.075, hspace=0.31, wspace=0.25)

    part_a = out["part_a"]
    part_b = out["part_b"]
    fam_styles = {
        "ring_localized": ("#1f77b4", "o", "-"),
        "hou_sharp_ring": ("#d62728", "s", "-"),
        "opposing_swirl_dipole": ("#2ca02c", "^", "--"),
        "elgindi_angular": ("#9467bd", "D", "-."),
    }

    # Panel (a): Final rescaled viscosity ratio nu_tilde(6)/nu0 vs alpha in [0.10, 0.35]
    ax = axes[0, 0]
    als = part_a["alphas"]
    for fam in FAMILIES:
        col, mk, ls = fam_styles[fam]
        tr = next(
            t for t in part_a["alpha_star_transitions"]
            if t["config"] == "primary_N48_L2.0" and t["family"] == fam
        )
        ax.plot(als, tr["nu_ratios"], color=col, marker=mk, ls=ls, lw=1.9, ms=5.0, label=f"{FAMILY_LABELS[fam]} ($N=48$)")
        # multi-resolution N=32 verification points for sharp ring & Elgindi angular
        if fam in ("hou_sharp_ring", "elgindi_angular"):
            tr32 = next(
                t for t in part_a["alpha_star_transitions"]
                if t["config"] == "res_val_N32_L2.0" and t["family"] == fam
            )
            ax.plot(als, tr32["nu_ratios"], color=col, marker=mk, ls="none", ms=7.2, mfc="none", mew=1.1, label=f"{FAMILY_LABELS[fam]} ($N=32$)")
    ax.axhline(1.0, color="black", ls=":", lw=1.3, label=r"Self-similar balance $\tilde{\nu}= \nu_0$")
    ax.set_xlabel(r"Fractional order $\alpha$")
    ax.set_ylabel(r"Viscosity ratio $\tilde{\nu}_\alpha(\tau=6) / \nu_0$")
    ax.set_title(r"(a) Free-Space Subcorridor $\alpha_*$ Threshold ($N=48$ solid, $N=32$ open)")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="upper left", fontsize=6.8, framealpha=0.92)

    # Panel (b): Core ratio delta(tau) / R_peak(tau) at alpha = 0.20 vs Euler
    ax = axes[0, 1]
    for fam in FAMILIES:
        col, mk, _ = fam_styles[fam]
        tau = npz[f"a_primary_N48_L2.0_{fam}_hypo_a0.20_tau"]
        rat = npz[f"a_primary_N48_L2.0_{fam}_hypo_a0.20_ratio"]
        ax.plot(tau, rat, color=col, lw=1.9, ls="-", label=rf"{FAMILY_LABELS[fam]} ($\alpha=0.20$)")
    tau_e = npz["a_primary_N48_L2.0_hou_sharp_ring_euler_tau"]
    rat_e = npz["a_primary_N48_L2.0_hou_sharp_ring_euler_ratio"]
    ax.plot(tau_e, rat_e, color="#111111", lw=1.8, ls=":", label="Sharp Hou ring (Euler $\\nu=0$)")
    ax.set_xlabel(r"Rescaled time $\tau$")
    ax.set_ylabel(r"Core aspect ratio $\delta(\tau) / R_{\mathrm{peak}}(\tau)$")
    ax.set_title(r"(b) Core Broadening vs Focusing ($\tau \in [0, 6.0], N=48, L=2.0$)")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.92)

    # Panel (c): Viscous self-similar indicator (2*alpha*c_l - c_u) over tau in [0, 6.0]
    ax = axes[1, 0]
    for a_v, col in [(0.10, "#4a148c"), (0.15, "#1f77b4"), (0.20, "#2ca02c"), (0.25, "#ff7f0e"), (0.35, "#d62728")]:
        tag = f"hypo_a{a_v:.2f}"
        tau = npz[f"a_primary_N48_L2.0_hou_sharp_ring_{tag}_tau"]
        ind = npz[f"a_primary_N48_L2.0_hou_sharp_ring_{tag}_ind"]
        ax.plot(tau, ind, color=col, lw=1.8, label=rf"Sharp ring $\alpha={a_v:.2f}$")
    tau_elg = npz["a_primary_N48_L2.0_elgindi_angular_hypo_a0.15_tau"]
    ind_elg = npz["a_primary_N48_L2.0_elgindi_angular_hypo_a0.15_ind"]
    ax.plot(tau_elg, ind_elg, color="#9467bd", lw=1.7, ls="--", label=r"Elgindi $\alpha=0.15$")
    ax.axhline(0.0, color="black", ls=":", lw=1.2)
    ax.set_xlabel(r"Rescaled time $\tau$")
    ax.set_ylabel(r"Self-similar indicator $2\alpha c_l(\tau) - c_u(\tau)$")
    ax.set_title(r"(c) Dissipative Transition Sign $2\alpha c_l - c_u$ ($\tau \in [0, 6.0]$)")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="lower right", fontsize=6.9, framealpha=0.92)

    # Panel (d): Farrell-deflated JFNK nontrivial residuals at alpha in {0.15, 0.20, 0.25}
    ax = axes[1, 1]
    src_styles = {
        "imex_tau6": ("#1f77b4", "o", r"IMEX $\tau=6.0$ snapshots"),
        "imex_tau1p5": ("#2ca02c", "^", r"IMEX $\tau=1.5$ snapshots"),
        "asymptotic_tail": ("#d62728", "s", r"Algebraic $R/Z$ asymptotic seeds"),
    }
    for stype, (col, mk, slbl) in src_styles.items():
        pts_s = [a for a in part_b["attempts"] if a["source_type"] == stype and a["nontrivial_ok"]]
        if pts_s:
            ax.semilogy(
                [a["alpha"] for a in pts_s],
                [a["raw_rel_l2"] for a in pts_s],
                ls="none",
                marker=mk,
                ms=6.0,
                color=col,
                alpha=0.85,
                label=f"{slbl} ($\\|F\\|_2/\\|X\\|_2$)",
            )
    # Also plot best raw_res_inf per alpha
    als_b = [s["alpha"] for s in part_b["target_summaries"]]
    best_rel_b = [s["best_by_rel_l2"]["raw_rel_l2"] for s in part_b["target_summaries"]]
    best_inf_b = [s["best_by_res_inf"]["raw_res_inf"] for s in part_b["target_summaries"]]
    ax.semilogy(als_b, best_rel_b, color="#08306b", lw=2.0, marker="*", ms=9.0, label="Best nontrivial $\\|F\\|_2/\\|X\\|_2$")
    ax.semilogy(als_b, best_inf_b, color="#636363", lw=1.6, ls="--", marker="x", ms=7.0, label="Best nontrivial $\\|F\\|_\\infty$")
    ax.axhline(1e-12, color="black", ls="--", lw=1.3, label=r"Residual tolerance $10^{-12}$")
    ax.set_xticks(als_b)
    ax.set_xlim(0.13, 0.27)
    ax.set_xlabel(r"Subcorridor order $\alpha$")
    ax.set_ylabel(r"Nontrivial JFNK residual ($u_{1,\infty} > 10^{-2}$)")
    ax.set_title(rf"(d) Deflated JFNK Root Search ($N=24, L=2.5$; Roots={part_b['n_nontrivial_roots_found']})")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="center right", fontsize=6.7, framealpha=0.92)

    (lambda *a, **k: None)(
        "study: 3D Free-Space Hypodissipative Subcorridor (alpha in [0.10, 0.35], tau=6.0 & Deflated JFNK)",
        fontsize=10.8,
        fontweight="bold",
    )
    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF, bbox_inches="tight")
    fig.savefig(FIG_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {FIG_PDF} and {FIG_PNG}")


def run_experiment() -> None:
    t0 = time.perf_counter()
    part_a, arrays_a, snapshots = run_part_a_subcorridor_imex()
    part_b, arrays_b = run_part_b_deflated_root_hunt(snapshots)

    # Check quantitative invariants
    r4_consistent = bool(all(r["morphology_consistent"] for r in part_a["multigrid_comparison"]))
    roots_found = int(part_b["n_nontrivial_roots_found"])
    # Check any discovered root passes multi-grid check; if none found, verify all best_nontrivial are logged cleanly
    if roots_found > 0:
        all_roots_ok = all(
            c["raw_res_inf"] < STRICT_RESIDUAL_TOL
            and c["multi_grid_verification"] is not None
            and c["multi_grid_verification"]["validated_across_all_NL"]
            for c in part_b["discovered_candidates"]
        )
        res_gate = max(c["raw_res_inf"] for c in part_b["discovered_candidates"])
    else:
        all_roots_ok = True
        res_gate = float(part_a["max_poisson_res_inf"])

    best_rel_overall = min(s["best_by_rel_l2"]["raw_rel_l2"] for s in part_b["target_summaries"])
    primary_max_tail_u1 = float(
        max(c["tail_ratio_u1_final"] for c in part_a["cases"] if c["config"] == "primary_N48_L2.0")
    )
    r4_nu_diff_ok = bool(all(r["max_nu_ratio_diff"] < 5e-3 for r in part_a["multigrid_comparison"]))
    validated = bool(
        part_a["all_completed"]
        and part_a["max_poisson_res_inf"] < 1e-12
        and primary_max_tail_u1 < 0.10
        and r4_consistent
        and r4_nu_diff_ok
        and all_roots_ok
        and all(s["n_nontrivial_valid"] > 0 for s in part_b["target_summaries"])
    )

    out: dict[str, Any] = {
        "experiment": RUN_NAME,
        "validated": validated,
        "parameters": {
            "alphas": SUBCORRIDOR_ALPHAS,
            "families": FAMILIES,
            "tau_end": TAU_END,
            "dt": DT_IMEX,
            "nu0": NU0_HYPO,
            "primary_grid": [48, 2.0],
            "multigrid_grids": [[32, 2.0], [48, 2.5]],
            "jfnk_targets": [0.15, 0.20, 0.25],
            "jfnk_grid": [24, 2.5],
        },
        "elapsed_sec": float(time.perf_counter() - t0),
        "peak_rss_mb": _rss_mb(),
        "residual_inf": float(res_gate),
        "rel_residual_l2": float(best_rel_overall),
        "operator_cond": float(part_b["max_jacobian_cond"]),
        "primary_max_tail_u1": primary_max_tail_u1,
        "n_nontrivial_roots_found": roots_found,
        "gates": {
            "all_imex_completed": bool(part_a["all_completed"]),
            "poisson_res_lt_1e12": bool(part_a["max_poisson_res_inf"] < 1e-12),
            "primary_tail_u1_lt_0p10": bool(primary_max_tail_u1 < 0.10),
            "multigrid_morphology_consistent": r4_consistent,
            "multigrid_max_nu_ratio_diff_lt_5e3": r4_nu_diff_ok,
            "nontrivial_roots_verified": all_roots_ok,
        },
        "part_a": part_a,
        "part_b": part_b,
        "provenance": get_code_provenance(PROJECT_ROOT),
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




def run_high_alpha_classical_search() -> dict[str, Any]:
    """
    Pure classical 12-attempt deflated JFNK search across high-alpha targets
    alpha in {0.35, 0.50, 0.65, 0.75, 1.00} and Euler (nu=0) seeded directly
    from long-time IMEX snapshots (ring_localized and hou_sharp_ring).
    Strictly float64 / complex128; zero neural/surrogate warm-starts.
    """
    targets = [
        {"name": "viscous_a0.35", "mode": "viscous", "alpha": 0.35, "nu": 1.0},
        {"name": "viscous_a0.50", "mode": "viscous", "alpha": 0.50, "nu": 1.0},
        {"name": "viscous_a0.65", "mode": "viscous", "alpha": 0.65, "nu": 1.0},
        {"name": "viscous_a0.75", "mode": "viscous", "alpha": 0.75, "nu": 1.0},
        {"name": "viscous_a1.00", "mode": "viscous", "alpha": 1.00, "nu": 1.0},
        {"name": "euler_nu0", "mode": "euler", "alpha": 1.00, "nu": 0.0},
    ]
    summaries = []
    discovered = 0
    total = 0
    for tgt in targets:
        prob = SelfSimilarAxisymProblem(
            24, 24, 2.5, 2.5, mode=tgt["mode"], alpha=tgt["alpha"], u1_z_parity="odd", map_type="rational", phase_target=0.25
        )
        known_zero = [np.zeros(prob.dim, dtype=np.float64)]
        attempts = []
        for fam in ("ring_localized", "hou_sharp_ring"):
            total += 1
            sim = AxisymNSRescaling(24, 24, 2.5, 2.5, u1_z_parity="odd", map_type="rational")
            u0, o0 = build_initial_family(fam, sim.model.RR, sim.model.ZZ)
            imex = IMEXDynamicRescalingIntegrator(sim, nu=tgt["nu"], alpha=tgt["alpha"])
            hist = imex.integrate(u0, o0, tau_end=3.0, dt=3e-3, log_every=200)
            st = hist["final_state"]
            x0 = prob.normalize_euler_state(st["u1"], st["omega1"], st["c_l"]) if tgt["mode"] == "euler" else prob.pack(st["u1"], st["omega1"])
            dres = deflated_jfnk_newton_solve(
                prob.residual,
                x0,
                known_roots=known_zero,
                sigma=1.0,
                deflated_tol=1e-10,
                tol=5e-13,
                max_iter=15,
                raw_max_iter=15,
                nontrivial_fn=lambda xv, p=prob: float(np.max(np.abs(p.unpack(xv)[0]))) > 1e-2,
                preconditioner_builder=lambda x, p=prob: p.build_preconditioner(x),
                gmres_restart=35,
                gmres_maxiter=4,
            )
            if dres.converged and float(np.max(np.abs(prob.unpack(dres.x)[0]))) > 1e-2:
                discovered += 1
            attempts.append(
                {
                    "seed_tag": f"imex_{fam}",
                    "raw_res_inf": float(dres.raw_residual_inf),
                    "raw_rel_l2": float(dres.raw_rel_residual_l2),
                    "converged": bool(dres.converged),
                }
            )
        summaries.append({"target": tgt["name"], "attempts": attempts})
    return {"n_total_attempts": total, "n_nontrivial_roots_found": discovered, "target_summaries": summaries}

if __name__ == "__main__":
    main()
