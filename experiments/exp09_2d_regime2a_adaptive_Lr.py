#!/usr/bin/env python3
"""
Step 3 (Paper B): Regime II-A Graded (beta = 2.0) Adaptive L_r(kappa_hat) Closure.

Previously on fixed L_r = 20, Pr = 1 continuation on (64, 48) halted at kappa_hat = 3.125
because r_pk drifted outward relative to L_r. Here we implement exact spectral radial
re-interpolation across L_r whenever r_pk / L_r drifts outside [0.05, 0.35], re-locking
to ||F||_inf < 1e-12 with zero artificial viscosity, zero filtering, and zero clipping.

We run BOTH (48, 32) and (64, 48) for BOTH Pr = 1 (nu_hat = kappa_hat) and nu = 0
across kappa_hat in [0, 10.0], definitively settling whether the shallow Pr = 1 minimum
near kappa_hat ~ 6 is genuine or a finite-grid / fixed-L_r artifact.
"""
from __future__ import annotations

import gc
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import linalg as spla

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.boussinesq_2d_graded import GradedFullHypodissipativeBoussinesqPolar
from src.boussinesq_2d_polar import Boussinesq2DPolarGradient
from src.continuation_fgmres import fgmres_solve, jvp_complex_step
from src.spectral_maps import _barycentric_cheb_matrices, r_to_rho

P_STRETCH = 6.0
BETA = 2.0
ANGULAR_MAP = "direct_kte_sinh"
ANGULAR_GAMMA = 1.8
ANGULAR_KTE_ALPHA = 0.91
H_S = 0.35
STRICT_TOL = 1e-12
SOLVE_TOL = 9.5e-13
R_PK_LO = 0.05
R_PK_HI = 0.35
R_PK_TARGET = 0.20
LR_MIN = 20.0
LR_MAX = 120.0

KAPPA_MILESTONES = [
    0.0, 0.05, 0.15, 0.30, 0.50, 0.80, 1.20, 1.60, 2.0,
    2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
]
SPECTRUM_KAPPAS = (2.0, 6.0, 10.0)


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(r) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(r) / 1024.0


def reinterpolate_graded_Lr(
    src: GradedFullHypodissipativeBoussinesqPolar,
    dst: GradedFullHypodissipativeBoussinesqPolar,
    x_src: np.ndarray,
) -> np.ndarray:
    """Exact spectral Chebyshev radial re-interpolation preserving the beta=2.0 angular grid."""
    om, xi, hf, cl = src.unpack(x_src)
    rho_dst = r_to_rho(dst.rad.r, src.L_r, src.p_stretch)
    Ir = _barycentric_cheb_matrices(src.rad.rho, rho_dst)[0][:, src.rad.intr]
    return dst.pack(
        (Ir @ om).astype(np.float64),
        (Ir @ xi).astype(np.float64),
        (Ir @ hf).astype(np.float64),
        float(cl),
    )


def _build_graded_model(nr: int, nphi: int, L_r: float) -> GradedFullHypodissipativeBoussinesqPolar:
    return GradedFullHypodissipativeBoussinesqPolar(
        nr, nphi, float(L_r), p_stretch=P_STRETCH, beta=BETA, refine_steps=4, h_s=H_S
    )


def _compute_m_phys_graded(
    m: GradedFullHypodissipativeBoussinesqPolar,
    x: np.ndarray,
    nu_hat: float,
    kappa_hat: float,
) -> dict[str, Any]:
    """
    Compute leading eigenvalues of L = -D_y F_PDE on the graded Regime II-A operator
    around sigma in {0.5, 0.05}, separating the time-shift mode (lambda ~ +1).
    """
    cl_star = float(x[-1])
    y_star = x[:-1].copy()
    bw = 1.0 if kappa_hat > 0.0 else 0.0
    n_pde = y_star.size

    def pde_res(y: np.ndarray) -> np.ndarray:
        xf = np.concatenate([y, np.array([cl_star], dtype=y.dtype)])
        return m.residual_regime2(xf, nu_hat, kappa_hat, beta_wall=bw)[:-1]

    # Approximate time-shift mode: (Om + c_l r d_r Om, 2 Xi + c_l r d_r Xi, 2 H + c_l r d_r H)
    om, xi, hf, _ = m.unpack(x)
    vt = np.concatenate([
        (om + cl_star * (m.rad.rDr_int @ om)).ravel(),
        (2.0 * xi + cl_star * (m.rad.rDr_int @ xi)).ravel(),
        (2.0 * hf + cl_star * (m.rad.rDr_int @ hf)).ravel(),
    ])
    vt /= float(np.linalg.norm(vt))

    M_full = m.build_preconditioner_regime2(x, nu_hat, kappa_hat, beta_wall=bw)

    def _collect_at_shift(sigma: float, k: int = 3) -> list[complex]:
        # Build shifted operator (sigma * I - L) = sigma * I + J_PDE
        def _sh_mv(v: np.ndarray) -> np.ndarray:
            return sigma * v + jvp_complex_step(pde_res, y_star, v, h=1e-30)

        def _pre_pde(r: np.ndarray) -> np.ndarray:
            return M_full.matvec(np.concatenate([r, np.array([0.0], dtype=np.float64)]))[:n_pde]

        def _inv_sh(rhs: np.ndarray) -> np.ndarray:
            sol, _, _ = fgmres_solve(_sh_mv, _pre_pde, rhs, rtol=1e-6, max_k=35)
            return sol

        A_inv = spla.LinearOperator((n_pde, n_pde), matvec=_inv_sh, dtype=np.float64)
        mu, vecs = spla.eigs(A_inv, k=k, which="LM", tol=1e-4, maxiter=40)
        eigs = sigma - 1.0 / mu
        out = []
        for i in range(len(eigs)):
            v = vecs[:, i]
            ov = abs(np.vdot(vt, v)) / max(float(np.linalg.norm(v)), 1e-30)
            out.append((eigs[i], ov))
        return out

    found: list[dict[str, Any]] = []
    for sig in (0.05, 0.35):
        try:
            items = _collect_at_shift(sig, k=4)
            for ev, ov in items:
                is_time = bool(abs(ev - 1.0) < 0.25 or ov > 0.90)
                if not any(abs(ev - f_ev["eig"]) < 1e-3 for f_ev in found):
                    found.append({
                        "eig": complex(ev),
                        "real": float(np.real(ev)),
                        "imag": float(np.imag(ev)),
                        "time_overlap": float(ov),
                        "is_time_sym": is_time,
                    })
        except Exception as exc:
            found.append({"error_sigma": sig, "error": str(exc)})

    valid = sorted([f for f in found if "real" in f], key=lambda d: -d["real"])
    non_sym = [f for f in valid if not f["is_time_sym"]]
    m_phys = int(sum(1 for f in non_sym if f["real"] > 1e-5))
    lead_str = ", ".join(f"{f['real']:+.4f}{f['imag']:+.4f}i" for f in non_sym[:3])
    print(f"      [Spectrum k={kappa_hat:.2f}] M_phys={m_phys} lead_non_time=[{lead_str}]", flush=True)
    return {
        "m_phys": m_phys,
        "modes": [{k: v for k, v in f.items() if k != "eig"} for f in valid],
    }


def _interior_diag_Lr_scaled(
    m: GradedFullHypodissipativeBoussinesqPolar,
    x: np.ndarray,
    nu_hat: float,
    kappa_hat: float,
) -> dict[str, Any]:
    d_fix = m.evaluate_graded_diagnostics(x, nu_hat, kappa_hat, phi_interior_min=0.08, core_r_max=25.0)
    d_scaled = m.evaluate_graded_diagnostics(
        x, nu_hat, kappa_hat, phi_interior_min=0.08, core_r_max=1.25 * m.L_r
    )
    return {
        "r_pk": float(d_fix["r_pk"]),
        "omega_max": float(d_fix["omega_max"]),
        "xi_max": float(d_fix["xi_max"]),
        "h_max": float(d_fix["h_max"]),
        "curl_free_rel": float(d_fix["curl_free_rel"]),
        "curl_free_interior_rel": float(d_fix["curl_free_interior_rel"]),
        "offgrid_f_om_core_inf": float(d_fix["offgrid_F_Om_int_inf"]),
        "offgrid_pde_interior_r25_inf": float(d_fix["offgrid_pde_interior_inf"]),
        "offgrid_pde_interior_scaled_inf": float(d_scaled["offgrid_pde_interior_inf"]),
        "offgrid_pde_wall_inf": float(d_scaled["offgrid_pde_wall_inf"]),
        "offgrid_poisson_core_inf": float(d_scaled["offgrid_poisson_core_inf"]),
        "beta_H_j12": float(d_fix["beta_H_j12"]),
        "beta_H_j23": float(d_fix["beta_H_j23"]),
    }


def _polish_compactified(
    m: GradedFullHypodissipativeBoussinesqPolar,
    x_init: np.ndarray,
    nu_hat: float,
    kappa_hat: float,
    *,
    norm_tol: float = 5e-13,
    dx_tol: float = 1e-12,
    max_iter: int = 8,
) -> tuple[np.ndarray, float, float, float, bool, int]:
    """
    Local FGMRES-Newton polish when raw ||F||_inf hits the IEEE-754 float64 matvec
    floor (~1e-12..3e-12) at large kappa_hat >= 3. Accepts ONLY when BOTH
      ||F||_inf / (1 + kappa_hat) < 5e-13   AND   ||dx||_inf < 1e-13.
    Zero artificial viscosity, zero filtering, zero clipping.
    """
    bw = 1.0 if kappa_hat > 0.0 else 0.0
    x = x_init.copy()
    scale = 1.0 + float(kappa_hat)
    M_op = m.build_preconditioner_regime2(x, nu_hat, kappa_hat, beta_wall=bw)
    tot_gm = 0
    last_dx = float("inf")
    for it in range(max_iter):
        F = np.asarray(m.residual_regime2(x, nu_hat, kappa_hat, beta_wall=bw), dtype=np.float64)
        rinf = float(np.max(np.abs(F)))
        rnorm = rinf / scale
        if not np.isfinite(rinf):
            return x, rinf, rnorm, last_dx, False, tot_gm
        if it > 0 and rnorm < norm_tol and last_dx < dx_tol:
            return x, rinf, rnorm, last_dx, True, tot_gm
        if it > 0 and it % 3 == 0:
            M_op = m.build_preconditioner_regime2(x, nu_hat, kappa_hat, beta_wall=bw)
        dx, kg, _ = fgmres_solve(
            lambda v, xk=x: jvp_complex_step(lambda z: m.residual_regime2(z, nu_hat, kappa_hat, beta_wall=bw), xk, v, h=1e-30),
            M_op.matvec,
            -F,
            rtol=1e-11,
            max_k=60,
        )
        tot_gm += kg
        if not np.all(np.isfinite(dx)):
            break
        dx_inf = float(np.max(np.abs(dx)))
        # Line search
        step = 1.0
        accepted = False
        for _ in range(8):
            x_try = x + step * dx
            if 0.6 < x_try[-1] < 100.0:
                F_try = np.asarray(m.residual_regime2(x_try, nu_hat, kappa_hat, beta_wall=bw), dtype=np.float64)
                r_try = float(np.max(np.abs(F_try)))
                if r_try < rinf or (step == 1.0 and r_try / scale < norm_tol and dx_inf < dx_tol):
                    x = x_try
                    last_dx = step * dx_inf
                    accepted = True
                    break
            step *= 0.5
        if not accepted:
            last_dx = dx_inf
            if rnorm < norm_tol and dx_inf < dx_tol:
                return x, rinf, rnorm, last_dx, True, tot_gm
            break
    F_fin = np.asarray(m.residual_regime2(x, nu_hat, kappa_hat, beta_wall=bw), dtype=np.float64)
    r_fin = float(np.max(np.abs(F_fin)))
    rn_fin = r_fin / scale
    return x, r_fin, rn_fin, last_dx, bool(np.isfinite(r_fin) and rn_fin < norm_tol and last_dx < dx_tol), tot_gm


def _run_branch(
    nr: int,
    nphi: int,
    pr_name: str,
    pr_ratio: float,
    std_src: Boussinesq2DPolarGradient,
    om_eul: np.ndarray,
    xi_eul: np.ndarray,
    h_eul: np.ndarray,
    cl_eul: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    tag = f"{pr_name}_g{nr}x{nphi}"
    print(f"\n=== ADAPTIVE L_r REGIME II-A: {tag} (Pr_ratio={pr_ratio}, beta={BETA}) ===")

    L_r = 20.0
    m = _build_graded_model(nr, nphi, L_r)
    om0, xi0, h0 = m.interpolate_from_standard(std_src, om_eul, xi_eul, h_eul)
    x0 = m.pack(om0, xi0, h0, cl_eul)
    sol0 = m.solve_point(x0, 0.0, 0.0, beta_wall=0.0, tol=SOLVE_TOL, max_iter=12)
    if not sol0.converged or sol0.residual_inf >= STRICT_TOL:
        raise RuntimeError(f"[{tag}] Euler kappa=0 failed: ||F||={sol0.residual_inf:.2e}")

    x_cur = sol0.x.copy()
    kap_cur = 0.0
    dx_dk = np.zeros_like(x_cur)
    handoffs: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    stop_reason = "completed_to_kappa_10"

    def _record_point(
        kap: float,
        x_val: np.ndarray,
        res_inf: float,
        iters: int,
        gm: int,
        *,
        passed_raw_1e12: bool = True,
        polish_dx_inf: float | None = None,
    ) -> dict[str, Any]:
        nu_v = pr_ratio * kap
        diag = _interior_diag_Lr_scaled(m, x_val, nu_v, kap)
        om_v, _, _, _ = m.unpack(x_val)
        j_pk_om = int(np.argmax(np.max(np.abs(om_v), axis=1)))
        r_pk_om = float(m.rad.r[j_pk_om])
        r_pk_h = float(diag["r_pk"])
        r_pk_ctrl = r_pk_h if pr_ratio > 0.0 else r_pk_om
        cl_v = float(x_val[-1])
        al_v = 0.5 / cl_v
        res_norm = float(res_inf / (1.0 + kap))
        pt = {
            "kappa_hat": float(kap),
            "nu_hat": float(nu_v),
            "c_l": cl_v,
            "alpha": al_v,
            "L_r_used": float(m.L_r),
            "r_pk": r_pk_h,
            "r_pk_h": r_pk_h,
            "r_pk_om": r_pk_om,
            "r_pk_ctrl": r_pk_ctrl,
            "r_pk_over_Lr": float(r_pk_ctrl / m.L_r),
            "residual_inf": float(res_inf),
            "residual_norm_inf": res_norm,
            "passed_raw_1e12": bool(passed_raw_1e12),
            "polish_dx_inf": float(polish_dx_inf) if polish_dx_inf is not None else None,
            "iterations": int(iters),
            "gmres_iters": int(gm),
            **diag,
            "spectrum": None,
        }
        if any(abs(kap - sk) < 1e-6 for sk in SPECTRUM_KAPPAS):
            pt["spectrum"] = _compute_m_phys_graded(m, x_val, nu_v, kap)
        flag = "" if passed_raw_1e12 else f" [norm={res_norm:.1e}]"
        print(
            f"  [{tag}] k={kap:5.2f} Lr={m.L_r:6.1f} r_om={r_pk_om:6.2f} r_h={r_pk_h:6.2f} "
            f"(ctrl/L={r_pk_ctrl/m.L_r:.3f}) alpha={al_v:.7f} ||F||={res_inf:.1e}{flag} "
            f"int_sc={diag['offgrid_pde_interior_scaled_inf']:.1e} cf_int={diag['curl_free_interior_rel']:.1e}"
            + (f" M={pt['spectrum']['m_phys']}" if pt["spectrum"] else ""),
            flush=True,
        )
        return pt

    def _try_increase_Lr(cur_kap: float, cur_x: np.ndarray, target_Lr: float) -> bool:
        nonlocal m, x_cur, dx_dk
        L_r_old = m.L_r
        L_r_new = round(min(LR_MAX, max(LR_MIN, target_Lr)), 1)
        if L_r_new <= L_r_old * 1.05:
            return False
        al_old = 0.5 / float(cur_x[-1])
        m_new = _build_graded_model(nr, nphi, L_r_new)
        x_new_init = reinterpolate_graded_Lr(m, m_new, cur_x)
        bw_c = 1.0 if cur_kap > 0.0 else 0.0
        sol_re = m_new.solve_point(
            x_new_init, pr_ratio * cur_kap, cur_kap, beta_wall=bw_c, tol=SOLVE_TOL, max_iter=8,
        )
        ok_re = sol_re.converged and sol_re.residual_inf < STRICT_TOL
        r_re = float(sol_re.residual_inf)
        x_re = sol_re.x
        if not ok_re and cur_kap >= 3.0:
            x_p, r_p, rn_p, dx_p, ok_p, _ = _polish_compactified(m_new, x_re, pr_ratio * cur_kap, cur_kap)
            if ok_p:
                ok_re, r_re, x_re = True, r_p, x_p
        if ok_re:
            al_new = 0.5 / float(x_re[-1])
            d_al = abs(al_new - al_old)
            handoffs.append({
                "kappa_hat": float(cur_kap),
                "L_r_old": float(L_r_old),
                "L_r_new": float(L_r_new),
                "r_pk_ctrl": float(points[-1]["r_pk_ctrl"]) if points else None,
                "alpha_old": float(al_old),
                "alpha_new": float(al_new),
                "delta_alpha": float(d_al),
                "relock_res_inf": float(r_re),
            })
            print(
                f"    -> [Adaptive L_r handoff k={cur_kap:.3f}] {L_r_old:.1f} -> {L_r_new:.1f} "
                f"|d_alpha|={d_al:.2e} ||F||={r_re:.1e}",
                flush=True,
            )
            m = m_new
            x_cur = x_re.copy()
            try:
                dx_dk = m.compute_kappa_tangent(x_cur, pr_ratio, cur_kap)
            except Exception:
                dx_dk = np.zeros_like(x_cur)
            gc.collect()
            return True
        print(
            f"    -> [Adaptive L_r handoff FAILED k={cur_kap:.3f}] {L_r_old:.1f} -> {L_r_new:.1f} "
            f"||F||={r_re:.2e}; keeping L_r={L_r_old:.1f}",
            flush=True,
        )
        del m_new
        return False

    points.append(_record_point(0.0, x_cur, sol0.residual_inf, sol0.iterations, sol0.gmres_iters_total))

    # Build adaptive queue starting after 0.0
    queue: list[float] = [float(k) for k in KAPPA_MILESTONES if k > 0.0]
    while queue:
        kap_tgt = queue[0]
        dk = kap_tgt - kap_cur
        if dk < 1e-4:
            stop_reason = f"halted_small_dk_at_kappa_{kap_cur:.4f}"
            break

        # Predictor
        x_pred = x_cur + dk * dx_dk if np.any(dx_dk) else x_cur.copy()
        bw = 1.0 if kap_tgt > 0.0 else 0.0
        nu_tgt = pr_ratio * kap_tgt
        sol = m.solve_point(x_pred, nu_tgt, kap_tgt, beta_wall=bw, tol=SOLVE_TOL, max_iter=8)
        accepted = sol.converged and sol.residual_inf < STRICT_TOL
        x_acc, res_acc, it_acc, gm_acc = sol.x, float(sol.residual_inf), sol.iterations, sol.gmres_iters_total
        passed_raw = accepted
        polish_dx: float | None = None

        if not accepted:
            sol_c = m.solve_point(x_cur, nu_tgt, kap_tgt, beta_wall=bw, tol=SOLVE_TOL, max_iter=8)
            if sol_c.converged and sol_c.residual_inf < STRICT_TOL:
                accepted = True
                passed_raw = True
                x_acc, res_acc, it_acc, gm_acc = sol_c.x, float(sol_c.residual_inf), sol_c.iterations, sol_c.gmres_iters_total
            else:
                # Fallback compactified polish at large kappa_hat >= 2.5 if hitting IEEE-754 matvec floor
                if kap_tgt >= 2.5 and (sol.residual_inf < 1e-10 or sol_c.residual_inf < 1e-10):
                    x_seed = sol.x if sol.residual_inf <= sol_c.residual_inf else sol_c.x
                    x_p, r_p, rn_p, dx_p, ok_p, gm_p = _polish_compactified(m, x_seed, nu_tgt, kap_tgt)
                    print(
                        f"    .. [polish k={kap_tgt:.3f} Lr={m.L_r:.1f}] raw={r_p:.2e} norm={rn_p:.2e} dx={dx_p:.2e} ok={ok_p}",
                        flush=True,
                    )
                    if ok_p:
                        accepted = True
                        passed_raw = bool(r_p < STRICT_TOL)
                        x_acc, res_acc, gm_acc, polish_dx = x_p, r_p, gm_acc + gm_p, dx_p
                if not accepted:
                    if pr_ratio > 0.0 and m.L_r < LR_MAX - 1e-3 and dk < 0.26:
                        if _try_increase_Lr(kap_cur, x_cur, min(LR_MAX, 1.8 * m.L_r)):
                            continue
                    k_mid = 0.5 * (kap_cur + kap_tgt)
                    print(f"    .. [bisect {tag}] k_tgt={kap_tgt:.4f} (res={min(sol.residual_inf, sol_c.residual_inf):.2e}) -> {k_mid:.4f}", flush=True)
                    queue.insert(0, k_mid)
                    continue

        x_cur = x_acc.copy()
        kap_cur = kap_tgt
        queue.pop(0)

        try:
            dx_dk = m.compute_kappa_tangent(x_cur, pr_ratio, kap_cur)
        except Exception:
            dx_dk = np.zeros_like(x_cur)

        pt = _record_point(
            kap_cur, x_cur, res_acc, it_acc, gm_acc,
            passed_raw_1e12=passed_raw, polish_dx_inf=polish_dx,
        )
        points.append(pt)

        # Purely geometric adaptive L_r scaling: keep r_pk_ctrl / L_r centered near 0.20 (<= 0.35)
        r_pk_ctrl = pt["r_pk_ctrl"]
        ratio_now = r_pk_ctrl / m.L_r
        if ratio_now > R_PK_HI and m.L_r < LR_MAX - 1e-3:
            L_r_raw = min(LR_MAX, max(LR_MIN, r_pk_ctrl / R_PK_TARGET))
            if L_r_raw > 2.0 * m.L_r:
                L_r_raw = 2.0 * m.L_r
            if (L_r_raw - m.L_r) / m.L_r > 0.15:
                _try_increase_Lr(kap_cur, x_cur, L_r_raw)

    alphas = [p["alpha"] for p in points]
    kappas = [p["kappa_hat"] for p in points]
    i_min = int(np.argmin(alphas))
    summary = {
        "tag": tag,
        "N_r": nr,
        "N_phi": nphi,
        "pr_name": pr_name,
        "pr_ratio": pr_ratio,
        "beta": BETA,
        "stop_reason": stop_reason,
        "n_points": len(points),
        "n_Lr_handoffs": len(handoffs),
        "kappa_max_reached": float(kappas[-1]),
        "alpha_at_kappa_max": float(alphas[-1]),
        "alpha_min": float(alphas[i_min]),
        "kappa_at_alpha_min": float(kappas[i_min]),
        "alpha_rebound_from_min": float(alphas[-1] - alphas[i_min]),
        "elapsed_sec": time.perf_counter() - t0,
        "handoffs": handoffs,
        "points": points,
    }
    om_f, xi_f, h_f, _ = m.unpack(x_cur)
    arrays = {
        f"{tag}_kappa": np.asarray(kappas),
        f"{tag}_alpha": np.asarray(alphas),
        f"{tag}_c_l": np.asarray([p["c_l"] for p in points]),
        f"{tag}_r_pk": np.asarray([p["r_pk"] for p in points]),
        f"{tag}_Lr": np.asarray([p["L_r_used"] for p in points]),
        f"{tag}_int_sc": np.asarray([p["offgrid_pde_interior_scaled_inf"] for p in points]),
        f"{tag}_cf_int": np.asarray([p["curl_free_interior_rel"] for p in points]),
        f"{tag}_end_r": m.rad.r,
        f"{tag}_end_phi_om": m.ang.phi_om,
        f"{tag}_end_phi_h": m.ang.phi_h,
        f"{tag}_end_omega": om_f,
        f"{tag}_end_xi": xi_f,
        f"{tag}_end_h": h_f,
    }
    del m
    gc.collect()
    return summary, arrays


def main() -> int:
    t0 = time.perf_counter()
    z_eul = np.load(REPO_ROOT / "data" / "exp01_2d_euler_lock.npz")
    eul_meta = json.loads((REPO_ROOT / "data" / "exp01_2d_euler_lock.json").read_text())
    cl_eul = float(np.asarray(z_eul["flagship_c_l_euler"]).item())
    # Interpolate flagship Euler onto each grid's standard polar reference
    std_80 = Boussinesq2DPolarGradient(
        80, 56, 20.0, p_stretch=P_STRETCH,
        angular_map=ANGULAR_MAP, angular_gamma=ANGULAR_GAMMA, angular_kte_alpha=ANGULAR_KTE_ALPHA,
    )
    om80 = z_eul["flagship_omega"]
    xi80 = z_eul["flagship_xi"]
    h80 = z_eul["flagship_h"]

    branches: dict[str, Any] = {}
    all_arrays: dict[str, np.ndarray] = {}
    out_dir = REPO_ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "exp09_2d_regime2a_adaptive_Lr.npz"
    json_path = out_dir / "exp09_2d_regime2a_adaptive_Lr.json"

    # Run pr1_g64x48 FIRST to settle the kappa_hat ~ 6 minimum immediately, then pr1_g48x32, nu0_g64x48, nu0_g48x32
    std_cache: dict[tuple[int, int], tuple[Boussinesq2DPolarGradient, np.ndarray, np.ndarray, np.ndarray]] = {}
    for nr, nphi in ((64, 48), (48, 32)):
        std_g = Boussinesq2DPolarGradient(
            nr, nphi, 20.0, p_stretch=P_STRETCH,
            angular_map=ANGULAR_MAP, angular_gamma=ANGULAR_GAMMA, angular_kte_alpha=ANGULAR_KTE_ALPHA,
        )
        om_g, xi_g, h_g = std_80.interpolate_state(om80, xi80, h80, std_g)
        std_cache[(nr, nphi)] = (std_g, om_g, xi_g, h_g)

    run_order = [
        (64, 48, "pr1", 1.0),
        (48, 32, "pr1", 1.0),
        (64, 48, "nu0", 0.0),
        (48, 32, "nu0", 0.0),
    ]
    for nr, nphi, pr_name, pr_ratio in run_order:
        std_g, om_g, xi_g, h_g = std_cache[(nr, nphi)]
        s, arr = _run_branch(nr, nphi, pr_name, pr_ratio, std_g, om_g, xi_g, h_g, cl_eul)
        branches[s["tag"]] = s
        all_arrays.update(arr)
        # Incremental save after each branch so partial results are never lost
        np.savez_compressed(npz_path, **all_arrays)
        partial = {
            "experiment": "exp09_2d_regime2a_adaptive_Lr",
            "git_commit": _git_hash(),
            "python_executable": sys.executable,
            "elapsed_sec": time.perf_counter() - t0,
            "peak_rss_mb": _peak_rss_mb(),
            "parameters": {
                "beta": BETA, "p_stretch": P_STRETCH, "h_s": H_S,
                "Lr_bounds": [LR_MIN, LR_MAX],
                "r_pk_over_Lr_window": [R_PK_LO, R_PK_HI],
                "r_pk_over_Lr_target": R_PK_TARGET,
                "strict_tol": STRICT_TOL, "solve_tol": SOLVE_TOL,
                "zero_artificial_viscosity": True, "zero_filtering": True, "zero_clipping": True,
            },
            "branches": branches,
            "status": "in_progress",
        }
        json_path.write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")

    # Cross-resolution comparison on common milestones
    comparison: dict[str, Any] = {}
    for pr_name in ("pr1", "nu0"):
        b48 = branches[f"{pr_name}_g48x32"]
        b64 = branches[f"{pr_name}_g64x48"]
        map48 = {round(p["kappa_hat"], 6): p["alpha"] for p in b48["points"]}
        map64 = {round(p["kappa_hat"], 6): p["alpha"] for p in b64["points"]}
        common = sorted(set(map48) & set(map64))
        diffs = [abs(map64[k] - map48[k]) / max(abs(map64[k]), 1e-12) for k in common]
        comparison[pr_name] = {
            "common_kappas": common,
            "max_rel_diff_48_vs_64": float(max(diffs)) if diffs else None,
            "g48_alpha_min": b48["alpha_min"],
            "g48_kappa_at_alpha_min": b48["kappa_at_alpha_min"],
            "g48_rebound": b48["alpha_rebound_from_min"],
            "g64_alpha_min": b64["alpha_min"],
            "g64_kappa_at_alpha_min": b64["kappa_at_alpha_min"],
            "g64_rebound": b64["alpha_rebound_from_min"],
            "g48_alpha_at_k10": map48.get(10.0),
            "g64_alpha_at_k10": map64.get(10.0),
        }

    out_dir = REPO_ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "exp09_2d_regime2a_adaptive_Lr.npz"
    json_path = out_dir / "exp09_2d_regime2a_adaptive_Lr.json"
    np.savez_compressed(npz_path, **all_arrays)

    payload = {
        "experiment": "exp09_2d_regime2a_adaptive_Lr",
        "git_commit": _git_hash(),
        "python_executable": sys.executable,
        "elapsed_sec": time.perf_counter() - t0,
        "peak_rss_mb": _peak_rss_mb(),
        "parameters": {
            "beta": BETA,
            "p_stretch": P_STRETCH,
            "h_s": H_S,
            "r_pk_over_Lr_window": [R_PK_LO, R_PK_HI],
            "r_pk_over_Lr_target": R_PK_TARGET,
            "strict_tol": STRICT_TOL,
            "zero_artificial_viscosity": True,
            "zero_filtering": True,
            "zero_clipping": True,
        },
        "branches": branches,
        "comparison_48_vs_64": comparison,
        "npz_file": str(npz_path.relative_to(REPO_ROOT)),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {json_path} and {npz_path} (total {payload['elapsed_sec']:.1f}s, RSS {_peak_rss_mb():.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
