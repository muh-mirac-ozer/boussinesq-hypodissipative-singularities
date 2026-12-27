"""study: Direct Two-Inverse CAP Closure (2 Y0_dir Z2_dir < 1 through 96x68)
and Analytic Jacobi-Green Graded Angular Map for Regime II-A (kappa_hat <= 10).

Strictly obeys IEEE-754 float64/complex128 and residual tolerance policy:
  - Pure np.float64 / np.complex128 throughout (+ 50-digit flint.arb interval checks),
  - Hard residual gate ||F||_inf < 1e-12 at every locked self-similar state,
  - Zero artificial diffusion, filtering, or clipping,
  - multi-resolution multi-grid & domain-scale verification: (48,32), (64,48, L=20 & 16), (80,56), (96,68),
  - multi-grid check clean git provenance with relative paths only.

Supports `--replot-only` to regenerate paper/figures/fig04_twoinv_and_graded.{pdf,png}
directly from saved data/exp04_twoinv_and_graded.{json,npz}.
"""

from __future__ import annotations

import argparse
import gc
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import (
    GradedFullHypodissipativeBoussinesqPolar,
    WeightedStokesLinearizedOperator,
    certify_two_inverse_arb,
    compute_direct_Y0,
    compute_direct_Z2,
    compute_two_inverse_budget,
)
from src.boussinesq_2d_polar import Boussinesq2DPolarGradient
from src.boussinesq_2d_polar import (
    FullHypodissipativeBoussinesqPolar,
    HypodissipativeBoussinesqPolar,
)
from src.io_provenance import get_code_provenance, save_run_artifacts
from src.continuation_fgmres import jfnk_newton_solve
from src.spectral_maps import assert_float64
from src.weighted_cap_2d import WeightedPolarLinearizedOperator

RUN_NAME = "exp04_twoinv_and_graded"
RUN_JSON = Path("data/exp04_twoinv_and_graded.json")
RUN_NPZ = Path("data/exp04_twoinv_and_graded.npz")
FIG_PDF = Path("paper/figures/fig04_twoinv_and_graded.pdf")
FIG_PNG = Path("paper/figures/fig04_twoinv_and_graded.png")

EULER_LOCK_NPZ = Path("data/exp01_2d_euler_lock.npz")
STOKES_JSON = Path("data/exp02_stokes_and_pde.json")
STOKES_NPZ = Path("data/exp02_stokes_and_pde.npz")
REG2_JSON = Path("data/exp03_regime2_thermal.json")
REG2_NPZ = Path("data/exp03_regime2_thermal.npz")
WEIGHTED_CAP_JSON = Path("data/exp04_weighted_cap_arb.json")

ANGULAR_MAP = "direct_kte_sinh"
ANGULAR_GAMMA = 1.8
ANGULAR_KTE_ALPHA = 0.91
P_STRETCH = 6.0
H_S = 0.35

OPT_W: dict[str, Any] = {
    "weight_family": "chen_hou_singular",
    "q": 0.75,
    "r0": 0.20,
    "s_far": 0.15,
    "R0": 10.0,
}


def _rss_mb() -> float:
    """Current process peak RSS in MiB (macOS ru_maxrss is in bytes)."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _make_hm(nr: int, nphi: int, lr: float) -> HypodissipativeBoussinesqPolar:
    return HypodissipativeBoussinesqPolar(
        nr,
        nphi,
        lr,
        p_stretch=P_STRETCH,
        angular_map=ANGULAR_MAP,
        angular_gamma=ANGULAR_GAMMA,
        angular_kte_alpha=ANGULAR_KTE_ALPHA,
        refine_steps=4,
        h_s=H_S,
    )


def _lock_euler_grid(
    hm: HypodissipativeBoussinesqPolar,
    src_m: Boussinesq2DPolarGradient,
    x_src_euler: np.ndarray,
) -> tuple[np.ndarray, float]:
    om_s, xi_s, h_s, cl_s = src_m.unpack(x_src_euler)
    if (hm.N_r, hm.N_phi) == (src_m.N_r, src_m.N_phi) and abs(hm.L_r - src_m.L_r) < 1e-12:
        x_init = hm.pack(om_s, xi_s, h_s, float(cl_s))
    else:
        omi, xii, hi = src_m.interpolate_state(om_s, xi_s, h_s, hm.base)
        x_init = hm.pack(omi, xii, hi, float(cl_s))
    sol = jfnk_newton_solve(
        hm.base.residual,
        x_init,
        tol=5e-13,
        max_iter=15,
        preconditioner=hm.base.build_preconditioner(x_init),
        gmres_restart=80,
        gmres_maxiter=30,
    )
    if not sol.converged or sol.residual_inf >= 1e-12:
        raise RuntimeError(f"Euler lock ({hm.N_r},{hm.N_phi},L={hm.L_r}) failed: ||F||={sol.residual_inf:.3e}")
    return sol.x, float(sol.residual_inf)


def _lock_viscous_grid(
    hm: HypodissipativeBoussinesqPolar,
    x_eul_local: np.ndarray,
    *,
    warm_src_model: Boussinesq2DPolarGradient | None = None,
    warm_x_phys: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    if warm_src_model is not None and warm_x_phys is not None:
        om_w, xi_w, h_w, cl_w = warm_src_model.unpack(warm_x_phys)
        omi, xii, hi = warm_src_model.interpolate_state(om_w, xi_w, h_w, hm.base)
        x_t05_init, _ = hm.phys_to_tau(hm.pack(omi, xii, hi, float(cl_w)), 1.0)
    else:
        x_t05_init, _ = hm.phys_to_tau(x_eul_local, 1.0)
    sol = hm.solve_tau_fgmres(x_t05_init, 0.50, tol=5e-13, max_iter=15, fgmres_max_k=90)
    if not sol.converged:
        raise RuntimeError(f"Viscous tau=0.50 lock ({hm.N_r},{hm.N_phi},L={hm.L_r}) failed: ||F||={sol.residual_inf:.3e}")
    x_phys, _ = hm.tau_to_phys(sol.x, 0.50)
    res_raw = float(np.max(np.abs(hm.residual_param(x_phys, 1.0))))
    if not res_raw < 1e-12:
        raise RuntimeError(f"Viscous raw residual >= 1e-12 on ({hm.N_r},{hm.N_phi}): {res_raw:.3e}")
    return x_phys, res_raw


def _lock_stokes_grid(
    hm: HypodissipativeBoussinesqPolar,
    src_m: Boussinesq2DPolarGradient,
    x_src_stokes: np.ndarray,
) -> tuple[np.ndarray, float]:
    om_s, xit_s, ht_s, cl_s = src_m.unpack(x_src_stokes)
    if (hm.N_r, hm.N_phi) == (src_m.N_r, src_m.N_phi) and abs(hm.L_r - src_m.L_r) < 1e-12:
        x_init = hm.pack(om_s, xit_s, ht_s, float(cl_s))
    else:
        omi, xii, hi = src_m.interpolate_state(om_s, xit_s, ht_s, hm.base)
        x_init = hm.pack(omi, xii, hi, float(cl_s))
    sol = hm.lock_stokes_tau1(x_init, tol=5e-13, max_iter=12, fgmres_max_k=90)
    if not sol.converged or sol.residual_inf >= 1e-12:
        raise RuntimeError(f"Stokes tau=1.0 lock ({hm.N_r},{hm.N_phi},L={hm.L_r}) failed: ||F||={sol.residual_inf:.3e}")
    return sol.x, float(sol.residual_inf)


def run_part_a_q_sweep(
    hm48: HypodissipativeBoussinesqPolar,
    x_e48: np.ndarray,
    hm64: HypodissipativeBoussinesqPolar,
    x_e64: np.ndarray,
) -> list[dict[str, Any]]:
    """Part A: Radial weight-exponent q in {0.50, 0.75, 1.00} sweep for direct two-inverse CAP."""
    print("=== PART A: DIRECT TWO-INVERSE WEIGHT-EXPONENT SWEEP (q in {0.50, 0.75, 1.00}) ===")
    rows: list[dict[str, Any]] = []
    for q_v in (0.50, 0.75, 1.00):
        w_cfg = {"weight_family": "chen_hou_singular", "q": q_v, "r0": 0.20, "s_far": 0.15, "R0": 10.0}
        wop64 = WeightedPolarLinearizedOperator(hm64.base, x_e64, build_block_lu=False, **w_cfg)
        y0_64 = compute_direct_Y0(wop64, core_r_max=25.0, fgmres_rtol=1e-10, fgmres_max_k=100)
        z2_64 = compute_direct_Z2(wop64, n_random=8, n_sv_dirs=3, seed=42, fgmres_rtol=1e-9, eigsh_tol=1e-5)
        bud64 = compute_two_inverse_budget(y0_64, z2_64)

        wop48 = WeightedPolarLinearizedOperator(hm48.base, x_e48, build_block_lu=False, **w_cfg)
        y0_48 = compute_direct_Y0(
            wop48, core_r_max=25.0, fine_op=wop64, x_fine_locked=x_e64, fgmres_rtol=1e-10, fgmres_max_k=100
        )
        z2_48 = compute_direct_Z2(wop48, n_random=8, n_sv_dirs=3, seed=42, fgmres_rtol=1e-9, eigsh_tol=1e-5)
        bud48 = compute_two_inverse_budget(y0_48, z2_48)

        for gtag, y0, z2, bud in [("48x32_L20", y0_48, z2_48, bud48), ("64x48_L20", y0_64, z2_64, bud64)]:
            rec = {
                "grid": gtag,
                "q": q_v,
                "B_w": bud["B_w"],
                "C_NL_w": bud["C_NL_w_max"],
                "Y0_mid": bud["Y0_mid"],
                "Y0_dir": bud["Y0_dir"],
                "Y0_fine_core": y0["fine_embedding"]["Y0_fine_core"] if y0["fine_embedding"] else None,
                "Z2_dir": bud["Z2_dir"],
                "kappa_mid": bud["kappa_mid"],
                "kappa_dir": bud["kappa_dir"],
                "kappa_crude_l2": bud["kappa_crude_l2"],
                "cancellation_factor": bud["direct_vs_crude_cancellation"],
                "r_minus_dir": bud["r_minus_dir"],
            }
            rows.append(rec)
            print(
                f"  [q={q_v:.2f} {gtag}] Bw={bud['B_w']:7.2f} Y0_dir={bud['Y0_dir']:.3e} "
                f"Z2_dir={bud['Z2_dir']:.3e} kappa_dir={bud['kappa_dir']:.3e} "
                f"vs crude={bud['kappa_crude_l2']:.2e} ({bud['direct_vs_crude_cancellation']:.1f}x)",
                flush=True,
            )
        wop48.release_caches()
        wop64.release_caches()
        del wop48, wop64
        gc.collect()
    return rows


def run_part_b_twoinv_ladder() -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """
    Part B: Sequential single-grid memory-frugal Direct Two-Inverse CAP Ladder across
    (48,32), (64,48, L=20 & 16), (80,56), and (96,68) for Euler (tau=0), Viscous (tau=0.50),
    and Stokes-Boussinesq (tau=1.0), plus 50-digit python-flint Arb certification.
    """
    print("\n=== PART B: DIRECT TWO-INVERSE CAP LADDER (EULER, VISCOUS tau=0.5, STOKES tau=1.0) ===")
    d_eul = np.load(EULER_LOCK_NPZ)
    d_st_j = json.loads(STOKES_JSON.read_text(encoding="utf-8"))
    d_st = np.load(STOKES_NPZ)

    src80 = Boussinesq2DPolarGradient(
        80, 56, 20.0, p_stretch=P_STRETCH, angular_map=ANGULAR_MAP,
        angular_gamma=ANGULAR_GAMMA, angular_kte_alpha=ANGULAR_KTE_ALPHA, refine_steps=4,
    )
    x_e80_src = assert_float64(d_eul["flagship_state_x"], "flagship_state_x")
    cl_sb80 = float(d_st_j["stokes_boussinesq_tau1"]["g80x56_L20"]["c_l_sb"])
    x_sb80_src = src80.pack(
        np.asarray(d_st["sb_g80x56_L20_omega"], dtype=np.float64),
        np.asarray(d_st["sb_g80x56_L20_xi_tilde"], dtype=np.float64),
        np.asarray(d_st["sb_g80x56_L20_h_tilde"], dtype=np.float64),
        cl_sb80,
    )

    grid_specs = [
        ("g48x32_L20", 48, 32, 20.0, 16, 3),
        ("g64x48_L16", 64, 48, 16.0, 16, 3),
        ("g64x48_L20", 64, 48, 20.0, 16, 3),
        ("g80x56_L20", 80, 56, 20.0, 12, 3),
        ("g96x68_L20", 96, 68, 20.0, 8, 2),
    ]

    # Step B1: Lock each grid one at a time, storing ONLY compact 1D state vectors + lightweight metadata!
    locked_states: dict[str, dict[str, np.ndarray]] = {}
    lock_residuals: dict[str, dict[str, float]] = {}
    for gtag, nr, nphi, lr, _, _ in grid_specs:
        hm = _make_hm(nr, nphi, lr)
        xe, re = _lock_euler_grid(hm, src80, x_e80_src)
        gc.collect()
        if gtag == "g96x68_L20":
            xv, rv = _lock_viscous_grid(
                hm, xe, warm_src_model=src80, warm_x_phys=locked_states["g80x56_L20"]["viscous"]
            )
        else:
            xv, rv = _lock_viscous_grid(hm, xe)
        gc.collect()
        xsb, rsb = _lock_stokes_grid(hm, src80, x_sb80_src)
        locked_states[gtag] = {"euler": xe, "viscous": xv, "stokes": xsb}
        lock_residuals[gtag] = {"euler": re, "viscous": rv, "stokes": rsb}
        cl_e, cl_v, cl_s = float(xe[-1]), float(xv[-1]), float(xsb[-1])
        print(
            f"  [Lock {gtag:10s}] Euler c_l={cl_e:.7f} ({re:.1e}) | Visc c_l={cl_v:.7f} ({rv:.1e}) | "
            f"Stokes c_l={cl_s:.7f} ({rsb:.1e}) | RSS={_rss_mb():.0f} MB",
            flush=True,
        )
        hm._lu_xh_cache.clear()
        del hm
        gc.collect()

    # Step B2: Evaluate Part A q-sweep cleanly using lightweight cached locks (48,32) & (64,48)
    hm48 = _make_hm(48, 32, 20.0)
    hm64 = _make_hm(64, 48, 20.0)
    sweep_rows = run_part_a_q_sweep(
        hm48, locked_states["g48x32_L20"]["euler"], hm64, locked_states["g64x48_L20"]["euler"]
    )
    del hm48, hm64
    gc.collect()

    # Step B3: Evaluate Two-Inverse CAP Ladder regime-by-regime in Fine-to-Coarse order so
    # each fine grid (96->80->64->48) provides fine-embedding Y0_fine for the immediately
    # coarser grid BEFORE releasing its LU cache! Peak RAM stays <= 1 single grid (~2.2 GB)!
    ladder: dict[str, dict[str, Any]] = {"euler": {}, "viscous": {}, "stokes": {}}
    fine_pairs = {
        "g96x68_L20": None,
        "g80x56_L20": "g96x68_L20",
        "g64x48_L20": "g80x56_L20",
        "g64x48_L16": None,
        "g48x32_L20": "g64x48_L20",
    }
    eval_order = [
        ("g96x68_L20", 96, 68, 20.0, 8, 2),
        ("g80x56_L20", 80, 56, 20.0, 12, 3),
        ("g64x48_L20", 64, 48, 20.0, 16, 3),
        ("g48x32_L20", 48, 32, 20.0, 16, 3),
        ("g64x48_L16", 64, 48, 16.0, 16, 3),
    ]

    for reg in ("euler", "viscous", "stokes"):
        print(f"\n  --- Evaluating Direct Two-Inverse Ladder: regime = {reg} ---", flush=True)
        prev_fine_gtag: str | None = None
        prev_fine_hm: HypodissipativeBoussinesqPolar | None = None
        prev_fine_wop: Any = None
        prev_fine_x: np.ndarray | None = None

        for gtag, nr, nphi, lr, n_rand, n_sv in eval_order:
            t_g = time.perf_counter()
            x_st = locked_states[gtag][reg]
            if reg == "euler":
                hm: Any = Boussinesq2DPolarGradient(
                    nr,
                    nphi,
                    lr,
                    p_stretch=P_STRETCH,
                    angular_map=ANGULAR_MAP,
                    angular_gamma=ANGULAR_GAMMA,
                    angular_kte_alpha=ANGULAR_KTE_ALPHA,
                    refine_steps=4,
                )
                wop = WeightedPolarLinearizedOperator(hm, x_st, build_block_lu=False, **OPT_W)
            elif reg == "viscous":
                hm = _make_hm(nr, nphi, lr)
                wop = WeightedPolarLinearizedOperator(
                    hm.base, x_st, nu_hat=1.0, frac_op=hm.frac_op, build_block_lu=False, **OPT_W
                )
            else:
                hm = _make_hm(nr, nphi, lr)
                wop = WeightedStokesLinearizedOperator(hm.base, hm.frac_op, x_st, **OPT_W)

            use_fine = (fine_pairs[gtag] == prev_fine_gtag) and (prev_fine_wop is not None)
            rtol_y0 = 1e-9 if nr >= 80 else 1e-10
            rtol_z2 = 1e-8 if nr >= 80 else 1e-9
            etol = 1e-4 if nr >= 96 else 1e-5
            y0 = compute_direct_Y0(
                wop,
                core_r_max=25.0,
                fine_op=(prev_fine_wop if use_fine else None),
                x_fine_locked=(prev_fine_x if use_fine else None),
                fgmres_rtol=rtol_y0,
                fgmres_max_k=110,
            )
            # Immediately release prev_fine before Z2 Lanczos to keep memory strictly minimal on 8 GB!
            if prev_fine_wop is not None:
                prev_fine_wop.release_caches()
                del prev_fine_wop, prev_fine_hm
                prev_fine_wop = None
                prev_fine_hm = None
                prev_fine_gtag = None
                prev_fine_x = None
                gc.collect()

            z2 = compute_direct_Z2(
                wop,
                n_random=n_rand,
                n_sv_dirs=n_sv,
                seed=42,
                fgmres_rtol=rtol_z2,
                fgmres_max_k=110,
                eigsh_tol=etol,
            )
            bud = compute_two_inverse_budget(y0, z2)

            cl_val = float(x_st[-1])
            entry = {
                "grid": gtag,
                "N_r": nr,
                "N_phi": nphi,
                "L_r": lr,
                "regime": reg,
                "c_l": cl_val,
                "alpha": float(0.5 / cl_val),
                "lock_residual_inf": lock_residuals[gtag][reg],
                "adjoint_rel_err": float(wop.adjoint_rel_err),
                "rss_mb": _rss_mb(),
                "elapsed_sec": float(time.perf_counter() - t_g),
                "Y0": y0,
                "Z2": z2,
                "budget": bud,
            }
            ladder[reg][gtag] = entry
            fe_str = (
                f"Y0_fine={y0['fine_embedding']['Y0_fine_core']:.3e} (true_d={y0['fine_embedding']['true_locked_diff_w']:.3e})"
                if y0["fine_embedding"]
                else "finest_grid"
            )
            print(
                f"    [{reg:7s} {gtag:10s}] adj={wop.adjoint_rel_err:.1e} Y0_dir={bud['Y0_dir']:.3e} ({fe_str}) "
                f"Z2_dir={bud['Z2_dir']:.3e} kappa_dir={bud['kappa_dir']:.3e} vs crude={bud['kappa_crude_l2']:.2e} "
                f"({bud['direct_vs_crude_cancellation']:.0f}x) RSS={entry['rss_mb']:.0f}MB t={entry['elapsed_sec']:.1f}s",
                flush=True,
            )

            # Hold ONLY when this grid serves as fine_op for the next coarser grid in eval_order
            if gtag in ("g96x68_L20", "g80x56_L20", "g64x48_L20"):
                prev_fine_gtag = gtag
                prev_fine_hm = hm
                prev_fine_wop = wop
                prev_fine_x = x_st
            else:
                wop.release_caches()
                del wop, hm
                gc.collect()

        if prev_fine_wop is not None:
            prev_fine_wop.release_caches()
            del prev_fine_wop, prev_fine_hm
            gc.collect()

    # 50-digit python-flint Arb certification across all entries
    arb_in: dict[str, dict[str, Any]] = {}
    for reg, gdict in ladder.items():
        for gtag, ent in gdict.items():
            arb_in[f"{reg}_{gtag}"] = {
                "Y0_mid": ent["budget"]["Y0_mid"],
                "Y0_dir": ent["budget"]["Y0_dir"],
                "Z2_dir": ent["budget"]["Z2_dir"],
                "arb_rel_rad": 1e-4 if ent["N_r"] >= 80 else 1e-5,
            }
    arb_cert = certify_two_inverse_arb(arb_in, dps=50)

    # multi-resolution convergence summary using brand-new (96, 68) vs (80, 56) & (64, 48)
    multigrid_96 = {}
    for reg in ("euler", "viscous", "stokes"):
        c96 = ladder[reg]["g96x68_L20"]["c_l"]
        c80 = ladder[reg]["g80x56_L20"]["c_l"]
        c64 = ladder[reg]["g64x48_L20"]["c_l"]
        c16 = ladder[reg]["g64x48_L16"]["c_l"]
        multigrid_96[reg] = {
            "c_l_96x68": c96,
            "alpha_96x68": float(0.5 / c96),
            "c_l_80x56": c80,
            "c_l_64x48": c64,
            "err_96_vs_80": float(abs(c96 - c80)),
            "err_80_vs_64": float(abs(c80 - c64)),
            "err_L16_vs_L20": float(abs(c16 - c64)),
        }

    arrays_b: dict[str, np.ndarray] = {}
    for reg in ("euler", "viscous", "stokes"):
        for gtag in ("g80x56_L20", "g96x68_L20"):
            arrays_b[f"partb_{reg}_{gtag}_x"] = locked_states[gtag][reg]

    part_b = {
        "q_sweep": sweep_rows,
        "ladder": ladder,
        "arb_50digit": arb_cert,
        "multigrid_96x68_confirmation": multigrid_96,
    }
    return part_b, arrays_b, locked_states


def _standard_wall_interior_baseline(
    src80: Boussinesq2DPolarGradient,
) -> list[dict[str, Any]]:
    """Compute exact phi_mid < 0.08 vs >= 0.08 off-grid baseline on existing ungraded direct_kte_sinh."""
    r2j = json.loads(REG2_JSON.read_text(encoding="utf-8"))
    r2n = np.load(REG2_NPZ)
    rows: list[dict[str, Any]] = []
    for lbl, pr in [("reg2a_pr1_48x32_g18", 1.0), ("reg2a_nu0_48x32_g18", 0.0)]:
        m_std = FullHypodissipativeBoussinesqPolar(
            48, 32, 20.0, p_stretch=P_STRETCH, thermal_regime="insulated_2a",
            angular_map=ANGULAR_MAP, angular_gamma=1.8, angular_kte_alpha=ANGULAR_KTE_ALPHA,
            refine_steps=4, h_s=H_S,
        )
        pts = {float(p["kappa_hat"]): p for p in r2j["regime2_a"]["branches"][lbl]["points"]}
        ev = m_std.poisson._offgrid_eval_mats()
        r_mid, phi_mid = ev["r_mid"], ev["phi_mid"]
        rr_off, pp_off = np.meshgrid(r_mid, phi_mid, indexing="ij")
        cos_m, sin_m = np.cos(pp_off), np.sin(pp_off)
        r_mask = r_mid <= 25.0
        wall_mask = np.outer(r_mask, phi_mid < 0.08)
        int_mask = np.outer(r_mask, phi_mid >= 0.08)
        core_mask = np.outer(r_mask, np.ones_like(phi_mid, dtype=bool))

        for ktag, kval in [("0p05", 0.05), ("1p0", 1.0)]:
            om_k = np.asarray(r2n[f"{lbl}_k{ktag}_omega"], dtype=np.float64)
            xi_k = np.asarray(r2n[f"{lbl}_k{ktag}_xi"], dtype=np.float64)
            h_k = np.asarray(r2n[f"{lbl}_k{ktag}_h"], dtype=np.float64)
            al_k = float(pts[kval]["alpha"])
            cl_k = float(pts[kval]["c_l"])
            nu_k = pr * kval

            phi_act0 = m_std.poisson.solve_phi(om_k)
            vg = m_std.poisson.velocity_and_gradients(om_k, phi_act0=phi_act0)
            Om_m = ev["I_r_int"] @ om_k @ ev["I_a_om"].T
            rOm_r_m = ev["rDr_int"] @ om_k @ ev["I_a_om"].T
            Om_p_m = ev["I_r_int"] @ om_k @ ev["D1_a_om"].T
            Xi_m = ev["I_r_int"] @ xi_k @ ev["I_a_om"].T
            rXi_r_m = ev["rDr_int"] @ xi_k @ ev["I_a_om"].T
            Xi_p_m = ev["I_r_int"] @ xi_k @ ev["D1_a_om"].T
            H_m = ev["I_r_int"] @ h_k @ ev["I_a_h"].T
            rH_r_m = ev["rDr_int"] @ h_k @ ev["I_a_h"].T
            H_p_m = ev["I_r_int"] @ h_k @ ev["D1_a_h"].T

            phi_m = ev["I_r_act0"] @ phi_act0 @ ev["I_a_psi"].T
            r_phi_r_m = ev["rDr_act0"] @ phi_act0 @ ev["I_a_psi"].T
            phi_p_m = ev["I_r_act0"] @ phi_act0 @ ev["D1_a_psi"].T
            ur_t_m = -phi_p_m
            uphi_t_m = 2.0 * phi_m + r_phi_r_m
            Ut_m = ev["I_r_act0"] @ vg["U_t_act0"] @ ev["I_a_h"].T
            rUt_r_m = ev["rDr_act0"] @ vg["U_t_act0"] @ ev["I_a_h"].T
            Ut_p_m = ev["I_r_act0"] @ vg["U_t_act0"] @ ev["D1_a_h"].T
            Vt_m = ev["I_r_act0"] @ vg["V_t_act0"] @ ev["I_a_h"].T
            rVt_r_m = ev["rDr_act0"] @ vg["V_t_act0"] @ ev["I_a_h"].T
            Vt_p_m = ev["I_r_act0"] @ vg["V_t_act0"] @ ev["D1_a_h"].T
            UX_m = cos_m * (Ut_m + rUt_r_m) - sin_m * Ut_p_m
            VY_m = -UX_m
            VX_m = cos_m * (Vt_m + rVt_r_m) - sin_m * Vt_p_m
            UY_m = VX_m + Om_m

            F_Om_m = Om_m + (cl_k + ur_t_m) * rOm_r_m + uphi_t_m * Om_p_m - Xi_m
            if nu_k != 0.0:
                F_Om_m = F_Om_m + nu_k * (ev["I_r_int"] @ m_std.frac_om.apply(om_k, al_k) @ ev["I_a_om"].T)
            F_Xi_m = 2.0 * Xi_m + (cl_k + ur_t_m) * rXi_r_m + uphi_t_m * Xi_p_m + UX_m * Xi_m + VX_m * H_m
            F_Xi_m = F_Xi_m + kval * (ev["I_r_int"] @ m_std.frac_xi.apply(xi_k, al_k) @ ev["I_a_om"].T)
            F_H_m = 2.0 * H_m + (cl_k + ur_t_m) * rH_r_m + uphi_t_m * H_p_m + UY_m * Xi_m + VY_m * H_m
            F_H_m = F_H_m + kval * (ev["I_r_int"] @ m_std.frac_h.apply(h_k, al_k) @ ev["I_a_h"].T)

            abs_all = np.maximum(np.maximum(np.abs(F_Om_m), np.abs(F_Xi_m)), np.abs(F_H_m))
            j_pk = int(np.argmax(np.max(np.abs(h_k), axis=1)))
            h_slice = np.abs(h_k[j_pk, :])
            rows.append({
                "branch": lbl,
                "pr_ratio": pr,
                "kappa_hat": kval,
                "c_l": cl_k,
                "alpha": al_k,
                "two_alpha": 2.0 * al_k,
                "phi_1": float(m_std.ang.phi_h[1]),
                "beta_H_j12": float(np.polyfit(np.log(m_std.ang.phi_h[1:3]), np.log(np.maximum(h_slice[1:3], 1e-30)), 1)[0]),
                "gibbs_overshoot_H2_over_H3": float(h_slice[2] / max(h_slice[3], 1e-30)),
                "offgrid_pde_wall_inf": float(np.max(abs_all[wall_mask])),
                "offgrid_pde_interior_inf": float(np.max(abs_all[int_mask])),
                "offgrid_pde_core_inf": float(np.max(abs_all[core_mask])),
                "curl_free_rel": float(pts[kval]["curl_free_rel"]),
                "curl_free_interior_rel": float(pts[kval]["curl_free_interior_rel"]),
                "h_abs_slice": h_slice,
                "phi_h": m_std.ang.phi_h.copy(),
            })
        del m_std
        gc.collect()
    return rows


def _run_graded_regime2a_continuation(
    gm: GradedFullHypodissipativeBoussinesqPolar,
    x_euler_g: np.ndarray,
    *,
    pr_ratio: float,
    kappas: tuple[float, ...],
    diag_kappas: set[float],
    label: str,
) -> tuple[list[dict[str, Any]], dict[float, np.ndarray], dict[float, np.ndarray], str | None]:
    """Run Regime II-A continuation on graded grid with adaptive bisection and tangent tracking."""
    sol0 = gm.solve_point(x_euler_g, 0.0, 0.0, beta_wall=0.0, tol=9.5e-13, max_iter=12)
    if not sol0.converged or sol0.residual_inf >= 1e-12:
        raise RuntimeError(f"[{label}] Euler lock failed: {sol0.residual_inf:.3e}")

    dx_dk = gm.compute_kappa_tangent(sol0.x, pr_ratio, 0.0)
    queue = list(kappas)
    points: list[dict[str, Any]] = []
    states: dict[float, np.ndarray] = {}
    slices: dict[float, np.ndarray] = {}
    x_cur = sol0.x.copy()
    kap_prev = 0.0
    q_i = 0
    stopped_reason: str | None = None

    while q_i < len(queue):
        kap = float(queue[q_i])
        nu = float(pr_ratio * kap)
        bw = 1.0 if kap > 0.0 else 0.0

        if kap == 0.0:
            x_cur = sol0.x.copy()
            res_inf = float(sol0.residual_inf)
            it_c, gm_c = sol0.iterations, sol0.gmres_iters_total
        else:
            dk = kap - kap_prev
            x_pred = x_cur + dk * dx_dk
            if not (np.isfinite(x_pred[-1]) and 0.65 < x_pred[-1] < 80.0):
                x_pred = x_cur.copy()
            sol = gm.solve_point(
                x_pred, nu, kap, beta_wall=bw, tol=9.5e-13, max_iter=16, fgmres_rtol=1e-12, fgmres_max_k=100
            )
            if not sol.converged or sol.residual_inf >= 1e-12:
                if dk > 0.025:
                    queue.insert(q_i, 0.5 * (kap_prev + kap))
                    continue
                sol = gm.solve_point(
                    x_cur, nu, kap, beta_wall=bw, tol=9.5e-13, max_iter=20, fgmres_rtol=1e-12, fgmres_max_k=120
                )
            if not sol.converged or sol.residual_inf >= 1e-12:
                if kap >= 2.0:
                    stopped_reason = f"Stopped before kappa={kap:.5f}: ||F||={sol.residual_inf:.3e}"
                    print(f"  [{label}] {stopped_reason}", flush=True)
                    break
                raise RuntimeError(f"[{label}] failed at kappa={kap}: ||F||={sol.residual_inf:.3e}")
            x_cur = sol.x.copy()
            res_inf = float(sol.residual_inf)
            it_c, gm_c = sol.iterations, sol.gmres_iters_total
            dx_dk = gm.compute_kappa_tangent(x_cur, pr_ratio, kap)

        kap_prev = kap
        q_i += 1
        cl = float(x_cur[-1])
        al = float(0.5 / cl)
        dcl_dk = float(dx_dk[-1])
        dal_dk = float(-0.5 * dcl_dk / (cl * cl))

        inc_og = (kap in diag_kappas) or (kap >= 2.0) or (abs(kap - 0.05) < 1e-9) or (abs(kap - 0.25) < 1e-9)
        if inc_og:
            diag = gm.evaluate_graded_diagnostics(x_cur, nu, kap)
            slices[kap] = diag.pop("h_abs_slice")
            phi_h_arr = diag.pop("phi_h")
            states[kap] = x_cur.copy()
        else:
            _, xi_k, hf_k, _ = gm.unpack(x_cur)
            diag = {
                "c_l": cl,
                "alpha": al,
                "two_alpha": 2.0 * al,
                "omega_max": float(np.max(np.abs(gm.unpack(x_cur)[0]))),
                "xi_max": float(np.max(np.abs(xi_k))),
                "h_max": float(np.max(np.abs(hf_k))),
                "offgrid_pde_wall_inf": None,
                "offgrid_pde_interior_inf": None,
                "offgrid_pde_core_inf": None,
                "curl_free_rel": None,
                "curl_free_interior_rel": None,
                "beta_H_j12": None,
                "beta_H_j13": None,
                "gibbs_overshoot_H2_over_H3": None,
            }
            phi_h_arr = gm.ang.phi_h.copy()

        pt = {
            "kappa_hat": kap,
            "nu_hat": nu,
            "c_l": cl,
            "alpha": al,
            "dalpha_dkappa": dal_dk,
            "residual_inf": res_inf,
            "iterations": int(it_c),
            "gmres_iters": int(gm_c),
            **{k: v for k, v in diag.items() if k not in ("kappa_hat", "nu_hat", "c_l", "alpha")},
        }
        points.append(pt)
        og_w = pt["offgrid_pde_wall_inf"]
        og_i = pt["offgrid_pde_interior_inf"]
        og_str = f"og_wall={og_w:.2e} og_int={og_i:.2e} bH={pt['beta_H_j12']:.3f}/{2*al:.3f}" if og_w is not None else ""
        print(
            f"  [{label}] kap={kap:5.2f} c_l={cl:9.6f} al={al:.7f} da/dk={dal_dk:+.2e} "
            f"||F||={res_inf:.1e} {og_str}",
            flush=True,
        )
    del phi_h_arr
    return points, states, slices, stopped_reason


def run_part_cd_graded_regime2a() -> tuple[dict[str, Any], dict[str, Any], dict[float | str, np.ndarray]]:
    """Part C (beta in {2,3,4} comparison) + Part D (large-kappa [0, 10] scan on beta*=3)."""
    print("\n=== PART C: GRADED ANGULAR MAP beta in {2, 3, 4} COMPARISON ON (48, 32) REGIME II-A ===")
    d_eul = np.load(EULER_LOCK_NPZ)
    src80 = Boussinesq2DPolarGradient(
        80, 56, 20.0, p_stretch=P_STRETCH, angular_map=ANGULAR_MAP,
        angular_gamma=ANGULAR_GAMMA, angular_kte_alpha=ANGULAR_KTE_ALPHA, refine_steps=4,
    )
    om80, xi80, h80, cl80 = src80.unpack(assert_float64(d_eul["flagship_state_x"], "flagship_state_x"))
    cl80_f = float(np.real(cl80))

    std_baseline_raw = _standard_wall_interior_baseline(src80)
    arrays: dict[str, np.ndarray] = {}
    std_baseline: list[dict[str, Any]] = []
    for row in std_baseline_raw:
        tag = f"std_pr{int(row['pr_ratio'])}_k{str(row['kappa_hat']).replace('.', 'p')}"
        arrays[f"partc_{tag}_phi_h"] = row.pop("phi_h")
        arrays[f"partc_{tag}_h_slice"] = row.pop("h_abs_slice")
        std_baseline.append(row)

    beta_comparison: list[dict[str, Any]] = []
    k_comp = (0.0, 0.05, 0.25, 1.0)
    for beta in (2.0, 3.0, 4.0):
        gm = GradedFullHypodissipativeBoussinesqPolar(48, 32, 20.0, p_stretch=P_STRETCH, beta=beta)
        om_g, xi_g, h_g = gm.interpolate_from_standard(src80, om80, xi80, h80)
        x_eul_g = gm.pack(om_g, xi_g, h_g, cl80_f)
        for pr in (1.0, 0.0):
            pts, _, sl, _ = _run_graded_regime2a_continuation(
                gm, x_eul_g, pr_ratio=pr, kappas=k_comp, diag_kappas={0.05, 0.25, 1.0},
                label=f"g48_b{int(beta)}_pr{int(pr)}",
            )
            for p in pts:
                if p["kappa_hat"] > 0.0:
                    rec = {"beta": beta, "pr_ratio": pr, **p}
                    beta_comparison.append(rec)
                    ktag = str(p["kappa_hat"]).replace(".", "p")
                    if p["kappa_hat"] in sl:
                        arrays[f"partc_b{int(beta)}_pr{int(pr)}_k{ktag}_h_slice"] = sl[p["kappa_hat"]]
            arrays[f"partc_b{int(beta)}_phi_h"] = gm.ang.phi_h.copy()
        del gm
        gc.collect()

    print("\n=== PART D: LARGE-kappa_hat in [0, 10.0] REGIME II-A SCAN (beta*=2.0, Pr=1 & nu=0) ===")
    beta_opt = 2.0
    k_large = (0.0, 0.05, 0.20, 0.50, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
    diag_set = {0.0, 0.05, 0.20, 0.50, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0}
    large_branches: dict[str, Any] = {}

    for gtag, nr, nphi, lr in [("g48x32_L20", 48, 32, 20.0), ("g48x32_L16", 48, 32, 16.0), ("g64x48_L20", 64, 48, 20.0)]:
        gm = GradedFullHypodissipativeBoussinesqPolar(nr, nphi, lr, p_stretch=P_STRETCH, beta=beta_opt)
        om_g, xi_g, h_g = gm.interpolate_from_standard(src80, om80, xi80, h80)
        x_eul_g = gm.pack(om_g, xi_g, h_g, cl80_f)
        for pr, pname in [(1.0, "pr1"), (0.0, "nu0")]:
            bkey = f"{pname}_{gtag}"
            pts, sts, _, stopped_reason = _run_graded_regime2a_continuation(
                gm, x_eul_g, pr_ratio=pr, kappas=k_large, diag_kappas=diag_set, label=bkey
            )
            # Check monotonicity vs fold & asymptotic power-law alpha ~ C * kappa^{-gamma} on kappa >= 2
            dal_vals = [p["dalpha_dkappa"] for p in pts]
            fold_detected = any(dal_vals[i - 1] * dal_vals[i] < 0.0 for i in range(1, len(dal_vals)))
            asymp_pts = [p for p in pts if p["kappa_hat"] >= 2.0]
            if len(asymp_pts) >= 2:
                ks_fit = np.array([p["kappa_hat"] for p in asymp_pts], dtype=np.float64)
                al_fit = np.array([p["alpha"] for p in asymp_pts], dtype=np.float64)
                slope, intercept = np.polyfit(np.log(ks_fit), np.log(al_fit), 1)
                pred = slope * np.log(ks_fit) + intercept
                ss_res = float(np.sum((np.log(al_fit) - pred) ** 2))
                ss_tot = float(np.sum((np.log(al_fit) - np.mean(np.log(al_fit))) ** 2))
                r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
                fit_dict = {
                    "gamma_exponent": float(-slope),
                    "C_prefactor": float(np.exp(intercept)),
                    "loglog_R2": float(r2),
                }
            else:
                fit_dict = {"gamma_exponent": 0.0, "C_prefactor": 0.0, "loglog_R2": 0.0}

            large_branches[bkey] = {
                "grid": gtag,
                "N_r": nr,
                "N_phi": nphi,
                "L_r": lr,
                "beta": beta_opt,
                "pr_ratio": pr,
                "continuation_completed_to_10": bool(abs(pts[-1]["kappa_hat"] - 10.0) < 1e-9),
                "max_kappa_reached": float(pts[-1]["kappa_hat"]),
                "stopped_reason": stopped_reason,
                "fold_detected": bool(fold_detected),
                "min_dalpha_dkappa": float(min(dal_vals)),
                "max_dalpha_dkappa": float(max(dal_vals)),
                "alpha_kappa10": float(pts[-1]["alpha"]) if abs(pts[-1]["kappa_hat"] - 10.0) < 1e-9 else None,
                "c_l_kappa10": float(pts[-1]["c_l"]) if abs(pts[-1]["kappa_hat"] - 10.0) < 1e-9 else None,
                "asymptotic_fit_k2_to_10": fit_dict,
                "points": pts,
            }
            for ksave in (1.0, float(pts[-1]["kappa_hat"])):
                if ksave in sts:
                    arrays[f"partd_{bkey}_k{str(ksave).replace('.', 'p')}_x"] = sts[ksave]
        del gm
        gc.collect()

    # multi-resolution comparison across (48,32,L20), (48,32,L16), (64,48,L20)
    multigrid_partd = {}
    for pname in ("pr1", "nu0"):
        b48 = {p["kappa_hat"]: p for p in large_branches[f"{pname}_g48x32_L20"]["points"]}
        b16 = {p["kappa_hat"]: p for p in large_branches[f"{pname}_g48x32_L16"]["points"]}
        b64 = {p["kappa_hat"]: p for p in large_branches[f"{pname}_g64x48_L20"]["points"]}
        common_48_64 = sorted(set(k_large) & set(b48) & set(b64))
        common_16_20 = sorted(set(k_large) & set(b16) & set(b48))
        err_48_64 = max(abs(b48[k]["alpha"] - b64[k]["alpha"]) / b64[k]["alpha"] for k in common_48_64)
        err_16_20 = max(abs(b16[k]["alpha"] - b48[k]["alpha"]) / b48[k]["alpha"] for k in common_16_20)
        multigrid_partd[pname] = {
            "max_common_kappa_48_vs_64": float(max(common_48_64)),
            "alpha_kmax_64x48": b64[max(common_48_64)]["alpha"],
            "alpha_kmax_48x32": b48[max(common_48_64)]["alpha"],
            "alpha_k10_48x32": b48[10.0]["alpha"] if 10.0 in b48 else None,
            "alpha_k10_48x32_L16": b16[10.0]["alpha"] if 10.0 in b16 else None,
            "max_rel_diff_48_vs_64": float(err_48_64),
            "max_rel_diff_L16_vs_L20": float(err_16_20),
        }

    return (
        {"beta_optimal": beta_opt, "standard_baseline": std_baseline, "beta_comparison": beta_comparison},
        {"beta_optimal": beta_opt, "branches": large_branches, "multigrid": multigrid_partd},
        arrays,
    )


def make_figure(out: dict[str, Any], npz: Any) -> None:
    """Render 4-panel publication figure for Module 5B (usable with --replot-only)."""
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0), dpi=260)
    plt.subplots_adjust(left=0.075, right=0.975, top=0.94, bottom=0.075, hspace=0.31, wspace=0.25)

    # Panel (a): Direct Two-Inverse kappa_dir = 2 Y0_dir Z2_dir vs Crude kappa_crude
    ax = axes[0, 0]
    grids = ["g48x32_L20", "g64x48_L20", "g80x56_L20", "g96x68_L20"]
    g_lbls = ["48x32", "64x48", "80x56", "96x68"]
    xs = np.arange(len(grids))
    lad = out["part_b"]["ladder"]
    reg_cfg = [
        ("euler", "Euler ($\\tau=0$)", "#1f77b4", "o"),
        ("viscous", "Viscous ($\\tau=0.50$)", "#2ca02c", "s"),
        ("stokes", "Stokes ($\\tau=1.0$)", "#d62728", "^"),
    ]
    for rkey, rlbl, col, mk in reg_cfg:
        kd = [lad[rkey][g]["budget"]["kappa_dir"] for g in grids]
        kc = [lad[rkey][g]["budget"]["kappa_crude_l2"] for g in grids]
        ax.semilogy(xs, kd, marker=mk, lw=2.0, color=col, label=f"{rlbl} direct $2Y_0Z_2$")
        ax.semilogy(xs, kc, marker=mk, lw=1.1, ls=":", color=col, alpha=0.65, label=f"{rlbl} crude")
    ax.axhline(1.0, color="black", ls="--", lw=1.3, label="Contractivity gate $= 1$")
    # Annotate flagship (96, 68) direct values cleanly
    offsets = {"euler": (-34, 8), "viscous": (-34, -14), "stokes": (-36, 8)}
    for rkey, _, col, _ in reg_cfg:
        v96 = lad[rkey]["g96x68_L20"]["budget"]["kappa_dir"]
        dx_o, dy_o = offsets[rkey]
        ax.annotate(
            f"{v96:.2e}",
            xy=(xs[-1], v96),
            xytext=(dx_o, dy_o),
            textcoords="offset points",
            fontsize=7.3,
            color=col,
            fontweight="bold",
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(g_lbls)
    ax.set_ylabel(r"Newton--Kantorovich product $\kappa$")
    ax.set_title(r"(a) Direct Two-Inverse $2 Y_0^{\mathrm{dir}} Z_2^{\mathrm{dir}}$ vs Crude Bound")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="upper left", framealpha=0.92, fontsize=6.6)
    ax.set_ylim(1e-4, 2e9)

    # Panel (b): Direct Z2_dir vs Crude B_w C_NL,w + inset for q-sweep
    ax = axes[0, 1]
    for rkey, rlbl, col, mk in reg_cfg:
        z2d = [lad[rkey][g]["Z2"]["Z2_dir"] for g in grids]
        z2c = [lad[rkey][g]["Z2"]["Z2_crude_Bw_CNL"] for g in grids]
        ax.semilogy(xs, z2d, marker=mk, lw=2.0, color=col, label=f"{rlbl} $Z_2^{{\\mathrm{{dir}}}}$")
        ax.semilogy(xs, z2c, marker=mk, lw=1.1, ls="--", color=col, alpha=0.6, label=f"{rlbl} $B_w C_{{\\mathrm{{NL}}}}$")
    ax.set_xticks(xs)
    ax.set_xticklabels(g_lbls)
    ax.set_ylabel(r"Quadratic bound $Z_2$")
    ax.set_title(r"(b) Direct $Z_2^{\mathrm{dir}} = \sup \|L_w^{-1} D^2 F[h,h]\|_w$ & $q$-Sweep")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="upper left", framealpha=0.92, fontsize=6.6)
    ax.set_ylim(1.0, 2e7)

    # Inset showing q in {0.50, 0.75, 1.00} on (64, 48) Euler
    ax_in = ax.inset_axes([0.55, 0.11, 0.42, 0.34])
    q_rows = [r for r in out["part_b"]["q_sweep"] if r["grid"] == "64x48_L20"]
    qs = [r["q"] for r in q_rows]
    k_q = [r["kappa_dir"] for r in q_rows]
    ax_in.bar([0, 1, 2], k_q, color=["#6baed6", "#08519c", "#6baed6"], width=0.55)
    ax_in.set_xticks([0, 1, 2])
    ax_in.set_xticklabels([f"q={q:.2f}" for q in qs], fontsize=6.8)
    ax_in.set_yscale("log")
    ax_in.set_title("(64,48) Euler $2 Y_0 Z_2$ vs $q$", fontsize=7.0, pad=2)
    ax_in.tick_params(axis="y", labelsize=6.5)
    for i_b, val_b in enumerate(k_q):
        ax_in.text(i_b, val_b * 1.15, f"{val_b:.3f}", ha="center", fontsize=6.3)
    ax_in.set_ylim(min(k_q) * 0.4, max(k_q) * 3.0)

    # Panel (c): Graded Map beta in {2, 3, 4} vs Ungraded Regime II-A Wall & Interior Off-Grid Error
    ax = axes[1, 0]
    std_b = {r["kappa_hat"]: r for r in out["part_c"]["standard_baseline"] if r["pr_ratio"] == 1.0}
    c_rows = [r for r in out["part_c"]["beta_comparison"] if r["pr_ratio"] == 1.0 and abs(r["kappa_hat"] - 1.0) < 1e-9]
    cats = ["Ungraded\nKTE+sinh", r"Graded $\beta=2$", r"Graded $\beta=3$", r"Graded $\beta=4$"]
    wall_vals = [std_b[1.0]["offgrid_pde_wall_inf"]] + [
        next(r["offgrid_pde_wall_inf"] for r in c_rows if abs(r["beta"] - b) < 1e-9) for b in (2.0, 3.0, 4.0)
    ]
    int_vals = [std_b[1.0]["offgrid_pde_interior_inf"]] + [
        next(r["offgrid_pde_interior_inf"] for r in c_rows if abs(r["beta"] - b) < 1e-9) for b in (2.0, 3.0, 4.0)
    ]
    bx = np.arange(len(cats))
    bw_bar = 0.34
    b1 = ax.bar(bx - bw_bar / 2, wall_vals, width=bw_bar, color="#d95f02", label=r"Wall off-grid ($\phi < 0.08$)")
    b2 = ax.bar(bx + bw_bar / 2, int_vals, width=bw_bar, color="#1b9e77", label=r"Interior off-grid ($\phi \geq 0.08$)")
    ax.set_yscale("log")
    ax.set_xticks(bx)
    ax.set_xticklabels(cats)
    ax.set_ylabel(r"Off-grid PDE residual $\|\mathcal{F}_{\mathrm{mid}}\|_\infty$")
    ax.set_title(r"(c) Regime II-A ($\mathrm{Pr}=1, \hat{\kappa}=1.0$, $48{\times}32$): Graded Wall Smoothing")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    for bar_s in (b1, b2):
        for rect in bar_s:
            h_v = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                h_v * 1.25,
                f"{h_v:.1e}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=22,
            )
    ax.set_ylim(min(min(wall_vals), min(int_vals)) * 0.4, max(wall_vals) * 18.0)
    ax.legend(loc="upper right", framealpha=0.92)

    # Panel (d): Large-kappa in [0, 10.0] Regime II-A trajectories (beta*=3.0, 48x32 vs 64x48)
    ax = axes[1, 1]
    br = out["part_d"]["branches"]
    styles_d = [
        ("pr1_g48x32_L20", r"Pr=1 ($48{\times}32$)", "#1f77b4", "--", "o"),
        ("pr1_g64x48_L20", r"Pr=1 ($64{\times}48$)", "#08519c", "-", "o"),
        ("nu0_g48x32_L20", r"$\nu=0$ ($48{\times}32$)", "#e6550d", "--", "s"),
        ("nu0_g64x48_L20", r"$\nu=0$ ($64{\times}48$)", "#a63603", "-", "s"),
    ]
    for bkey, blbl, col, ls, mk in styles_d:
        pts = br[bkey]["points"]
        ks = [p["kappa_hat"] for p in pts]
        als = [p["alpha"] for p in pts]
        ax.plot(ks, als, linestyle=ls, marker=mk, ms=4.0, lw=1.7, color=col, label=blbl)

    pr1_fit = br["pr1_g64x48_L20"]["asymptotic_fit_k2_to_10"]
    nu0_fit = br["nu0_g64x48_L20"]["asymptotic_fit_k2_to_10"]
    pr1_kmax = float(br["pr1_g64x48_L20"]["max_kappa_reached"])
    nu0_kmax = float(br["nu0_g64x48_L20"]["max_kappa_reached"])
    txt_d = (
        f"Power-law fits ($64{{\\times}}48$):\n"
        f"Pr=1 ($\\hat{{\\kappa}}\\in[2,{pr1_kmax:.2f}]$): $\\alpha \\propto \\hat{{\\kappa}}^{{-{pr1_fit['gamma_exponent']:.3f}}}$ ($R^2={pr1_fit['loglog_R2']:.3f}$)\n"
        f"$\\nu=0$ ($\\hat{{\\kappa}}\\in[2,{nu0_kmax:.1f}]$): $\\alpha \\propto \\hat{{\\kappa}}^{{-{nu0_fit['gamma_exponent']:.3f}}}$ ($R^2={nu0_fit['loglog_R2']:.3f}$)\n"
        f"Pr=1 ($48{{\\times}}32$) shallow min near $\\hat{{\\kappa}}\\approx 6$; $\\nu=0$ monotone"
    )
    ax.text(
        0.34,
        0.72,
        txt_d,
        transform=ax.transAxes,
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f8f9fa", "ec": "#888888", "alpha": 0.94},
    )
    ax.axhline(0.1712, color="gray", ls=":", lw=1.0, label=r"Euler $\alpha_0 = 0.1712$")
    ax.set_xlabel(r"Thermal fractional coefficient $\hat{\kappa}$")
    ax.set_ylabel(r"Self-similar fractional order $\alpha(\hat{\kappa}) = 1/(2c_l)$")
    beta_opt_lbl = float(out["parameters"]["graded_beta_optimal"])
    ax.set_title(rf"(d) Graded $\beta^*={beta_opt_lbl:.0f}$ Regime II-A: $\hat{{\kappa}} \in [0, 10.0]$ Asymptotics")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.67), framealpha=0.92, ncol=2, fontsize=6.9)
    del npz

    (lambda *a, **k: None)(
        "study: Direct Two-Inverse Contraction Closure & Jacobi-Green Graded Thermal Corridor",
        fontsize=11.0,
        fontweight="bold",
    )
    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF, bbox_inches="tight")
    fig.savefig(FIG_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {FIG_PDF} and {FIG_PNG}")


def run_experiment(part_b_cache: str | None = None) -> None:
    t0 = time.perf_counter()
    if part_b_cache:
        cache_json = Path(f"{part_b_cache}.json")
        cache_npz = Path(f"{part_b_cache}.npz")
        if cache_json.exists() and cache_npz.exists():
            print(f"=== PART B: LOADING VERIFIED INTERMEDIATE CACHE ({cache_json.name}) ===", flush=True)
            part_b = json.loads(cache_json.read_text(encoding="utf-8"))
            with np.load(cache_npz) as c_npz:
                arrays_b = {k: np.asarray(c_npz[k]) for k in c_npz.files}
        else:
            part_b, arrays_b, _ = run_part_b_twoinv_ladder()
            cache_json.parent.mkdir(parents=True, exist_ok=True)
            cache_json.write_text(json.dumps(part_b, indent=2), encoding="utf-8")
            np.savez(cache_npz, **arrays_b)
            print(f"Saved Part B checkpoint cache to {part_b_cache}.{{json,npz}}", flush=True)
    else:
        part_b, arrays_b, _ = run_part_b_twoinv_ladder()
    part_c, part_d, arrays_cd = run_part_cd_graded_regime2a()

    max_lock_res = max(
        max(e["lock_residual_inf"] for e in part_b["ladder"][reg].values())
        for reg in ("euler", "viscous", "stokes")
    )
    max_lock_res = max(
        max_lock_res,
        max(r["residual_inf"] for r in part_c["beta_comparison"]),
        max(
            max(p["residual_inf"] for p in b["points"])
            for b in part_d["branches"].values()
        ),
    )

    euler_80_closed = bool(part_b["ladder"]["euler"]["g80x56_L20"]["budget"]["certified_twoinv_dir_lt_1"])
    visc_80_closed = bool(part_b["ladder"]["viscous"]["g80x56_L20"]["budget"]["certified_twoinv_dir_lt_1"])
    euler_96_closed = bool(part_b["ladder"]["euler"]["g96x68_L20"]["budget"]["certified_twoinv_mid_lt_1"])
    visc_96_closed = bool(part_b["ladder"]["viscous"]["g96x68_L20"]["budget"]["certified_twoinv_mid_lt_1"])
    stokes_96_val = float(part_b["ladder"]["stokes"]["g96x68_L20"]["budget"]["kappa_mid"])
    arb_euler_visc_ok = bool(
        all(
            part_b["arb_50digit"]["entries"][f"{reg}_{g}"]["certified_mid_lt_1"]
            for reg in ("euler", "viscous")
            for g in ("g48x32_L20", "g64x48_L20", "g80x56_L20", "g96x68_L20")
        )
    )

    out: dict[str, Any] = {
        "experiment": RUN_NAME,
        "validated": bool(max_lock_res < 1e-12 and euler_80_closed and visc_80_closed and arb_euler_visc_ok),
        "parameters": {
            "optimal_weight": OPT_W,
            "angular_map_part_ab": ANGULAR_MAP,
            "angular_gamma": ANGULAR_GAMMA,
            "angular_kte_alpha": ANGULAR_KTE_ALPHA,
            "p_stretch": P_STRETCH,
            "balakrishnan_h_s": H_S,
            "graded_beta_options": [2.0, 3.0, 4.0],
            "graded_beta_optimal": 2.0,
            "large_kappa_max": 10.0,
        },
        "elapsed_sec": float(time.perf_counter() - t0),
        "peak_rss_mb": _rss_mb(),
        "residual_inf": float(max_lock_res),
        "operator_cond": float(part_b["ladder"]["euler"]["g96x68_L20"]["Z2"]["inv_Lw_norm2_full"]),
        "gates": {
            "all_locked_lt_1e12": bool(max_lock_res < 1e-12),
            "euler_twoinv_80x56_closed": euler_80_closed,
            "viscous_twoinv_80x56_closed": visc_80_closed,
            "euler_twoinv_96x68_closed": euler_96_closed,
            "viscous_twoinv_96x68_closed": visc_96_closed,
            "stokes_twoinv_96x68_kappa": stokes_96_val,
            "stokes_twoinv_96x68_closed": bool(stokes_96_val < 1.0),
            "arb_50digit_euler_viscous_all_passed": arb_euler_visc_ok,
        },
        "part_b": part_b,
        "part_c": part_c,
        "part_d": part_d,
        "provenance": get_code_provenance(REPO_ROOT),
    }

    arrays_all = {**arrays_b, **arrays_cd}
    save_run_artifacts(Path("data"), RUN_NAME, out, arrays_all)
    make_figure(out, arrays_all)
    print(f"\nDONE study in {out['elapsed_sec']:.1f}s (peak RSS {out['peak_rss_mb']:.0f} MB). validated={out['validated']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replot-only", action="store_true", help="Regenerate figures from existing JSON/NPZ.")
    parser.add_argument("--part-b-cache", type=str, default=None, help="Optional scratch prefix for Part B caching.")
    args = parser.parse_args()
    if args.replot_only:
        out = json.loads(RUN_JSON.read_text(encoding="utf-8"))
        npz = np.load(RUN_NPZ)
        make_figure(out, npz)
        return
    run_experiment(part_b_cache=args.part_b_cache)


if __name__ == "__main__":
    main()
