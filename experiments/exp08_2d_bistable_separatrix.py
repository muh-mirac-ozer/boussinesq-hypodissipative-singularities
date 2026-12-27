#!/usr/bin/env python3
"""
Step 2 (Paper B): Regime I Bistable Window Separatrix 2D Dynamic-Rescaling Test.

Inside the Regime I bistable window alpha in (alpha_SB, alpha_max), two distinct
viscous self-similar equilibria coexist at the SAME fixed fractional order alpha_bi:
  - Lower-branch attractor (tau_1 < tau_*, M_phys = 0, lambda_slow < 0)
  - Upper-branch saddle    (tau_2 > tau_*, M_phys = 1, lambda_slow > 0)

Formulation:
  Exact 2-constraint compactified dynamic-rescaling ODE d_s U = G(U) for
  U = [Om, Xi_tilde, H_tilde, tau] at fixed alpha = alpha_bi:
    - p_1(Om) = d_r Om(0, 0) = 1.0,  p_2(Om) = Om(r_ref, 0) = C_2 := Om_upper(r_ref, 0)
    - d_s tau = tau * (1 - tau) * (2 * alpha_bi * c_l(s) - c_omega(s)).
  Solver:
    Exact dense Jacobian D_U G(U) (complex-step dG/dOm + analytical dG/d(Xi,H) with
    exact rank-2 gauge coupling + complex-step dG/dtau, unit-verified < 1e-11 against
    independent complex-step JVP) powering:
      - Exact projected dense-LU Newton equilibrium locking (||G||_inf < 1e-12),
      - Exact shift-invert ARPACK spectrum & eigenvector v_dil (~1e-14 accuracy),
      - L-stable 2nd-order Modified-Newton SDIRK2 (gamma = 1 - 1/sqrt(2)),
      - Independent explicit-convection 2D IMEX ARS(2,2,2) short-window cross-check,
      - Full-trajectory dt vs dt/2 convergence check.
  Zero artificial viscosity, zero spectral filtering, zero amplitude clipping.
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
from scipy import linalg, optimize
from scipy.sparse import linalg as spla

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import flint
from src.boussinesq_2d_polar import HypodissipativeBoussinesqPolar
from src.continuation_fgmres import jvp_complex_step
from src.spectral_maps import _barycentric_cheb_matrices, assert_core_dtype, assert_float64, r_to_rho

P_STRETCH = 6.0
ANGULAR_MAP = "direct_kte_sinh"
ANGULAR_GAMMA = 1.8
ANGULAR_KTE_ALPHA = 0.91
H_S = 0.35
STRICT_TOL = 1e-12
SOLVE_TOL = 5e-13
SDIRK_GAMMA = 1.0 - 1.0 / np.sqrt(2.0)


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


def _arb_enclosure_str(val: float, radius: float = 0.0) -> dict[str, Any]:
    flint.ctx.dps = 50
    b = flint.arb(val, radius) if radius > 0 else flint.arb(str(repr(float(val))))
    return {"mid": str(b.mid()), "rad": str(b.rad()), "str_30": b.str(30)}


def _rescale_x_tau_to_p2(
    m: HypodissipativeBoussinesqPolar,
    x_tau: np.ndarray,
    tau: float,
    i_ref: int,
    C_2: float,
) -> tuple[np.ndarray, float, float]:
    """
    Exact scaling transformation preserving p_1(Om) = 1.0 (a = 1/b) and enforcing p_2(Om) = C_2.
    """
    om, xit, ht, cl = m.unpack(assert_float64(x_tau, "x_tau"))
    al = 0.5 / float(cl)
    r_ref = float(m.rad.r[i_ref])
    nu_old = float(tau) / (1.0 - float(tau))
    om_wall = om[:, 0]

    def _eval_wall(r_pt: float) -> float:
        rho_pt = r_to_rho(np.array([r_pt], dtype=np.float64), m.L_r, m.p_stretch)
        I_pt = _barycentric_cheb_matrices(m.rad.rho, rho_pt)[0][:, m.rad.intr]
        return float((I_pt @ om_wall)[0])

    def _obj(b: float) -> float:
        return _eval_wall(b * r_ref) / b - C_2

    if abs(_obj(1.0)) < 1e-13:
        return x_tau.copy(), float(tau), 1.0

    b_star = optimize.brentq(_obj, 0.5, 2.0, xtol=1e-14, rtol=1e-14, maxiter=100)
    a_star = 1.0 / b_star
    rho_new = r_to_rho(b_star * m.rad.r, m.L_r, m.p_stretch)
    I_r = _barycentric_cheb_matrices(m.rad.rho, rho_new)[0][:, m.rad.intr]
    om_new = a_star * (I_r @ om)
    nu_new = nu_old * a_star * (b_star ** (-2.0 * al))
    tau_new = nu_new / (1.0 + nu_new)
    scale_xh = (a_star * a_star) * ((1.0 - tau_new) / (1.0 - float(tau)))
    xit_new = scale_xh * (I_r @ xit)
    ht_new = scale_xh * (I_r @ ht)
    return m.pack(om_new, xit_new, ht_new, float(cl)), float(tau_new), float(b_star)


def _find_fold_and_lock_bistable_pair(
    m: HypodissipativeBoussinesqPolar,
    grid_key: str,
    z_corr: Any,
) -> dict[str, Any]:
    """Trace tau in [0.94, 0.992], locate exact fold, and lock both branches at alpha_bi."""
    x_init_mid = m.pack(
        z_corr[f"{grid_key}_mid_omega"],
        z_corr[f"{grid_key}_mid_xi_tilde"],
        z_corr[f"{grid_key}_mid_h_tilde"],
        float(z_corr[f"{grid_key}_c_l"][len(z_corr[f"{grid_key}_c_l"]) // 2]),
    )
    x_init_end = m.pack(
        z_corr[f"{grid_key}_end_omega"],
        z_corr[f"{grid_key}_end_xi_tilde"],
        z_corr[f"{grid_key}_end_h_tilde"],
        float(z_corr[f"{grid_key}_c_l"][-1]),
    )
    tau_grid = [0.940, 0.950, 0.958, 0.964, 0.967, 0.970, 0.974, 0.978, 0.984, 0.989, 0.992]
    branch_pts: list[dict[str, Any]] = []
    x_cur = x_init_mid.copy()
    sol_j = None
    for t_jump in (0.75, 0.88, 0.940):
        sol_j = m.solve_tau_fgmres(x_cur, t_jump, tol=SOLVE_TOL, max_iter=12)
        if sol_j.converged:
            x_cur = sol_j.x.copy()
    if sol_j is None or not sol_j.converged:
        x_cur = x_init_end.copy()

    for t in tau_grid:
        sol = m.solve_tau_fgmres(x_cur, t, tol=SOLVE_TOL, max_iter=12)
        if not sol.converged:
            sol = m.solve_tau_fgmres(x_init_end, t, tol=SOLVE_TOL, max_iter=12)
        if not sol.converged:
            raise RuntimeError(f"[{grid_key}] Failed tau={t}: ||F||={sol.residual_inf:.2e}")
        x_cur = sol.x.copy()
        cl = float(x_cur[-1])
        branch_pts.append({"tau": t, "c_l": cl, "alpha": 0.5 / cl, "x": x_cur.copy(), "res": sol.residual_inf})

    alphas = np.array([p["alpha"] for p in branch_pts])
    taus = np.array([p["tau"] for p in branch_pts])
    i_max = int(np.argmax(alphas))
    if i_max == 0 or i_max == len(alphas) - 1:
        raise RuntimeError(f"[{grid_key}] No interior fold in tau_grid: i_max={i_max}")

    def _alpha_of_tau(t_val: float, x_hint: np.ndarray) -> tuple[float, np.ndarray]:
        s = m.solve_tau_fgmres(x_hint, t_val, tol=1e-13, max_iter=12)
        if not s.converged:
            raise RuntimeError(f"alpha_of_tau failed at tau={t_val}: {s.residual_inf:.2e}")
        return 0.5 / float(s.x[-1]), s.x.copy()

    x_fold_hint = branch_pts[i_max]["x"].copy()
    opt_res = optimize.minimize_scalar(
        lambda tv: -_alpha_of_tau(float(tv), x_fold_hint)[0],
        bounds=(float(taus[i_max - 1]), float(taus[i_max + 1])),
        method="bounded",
        options={"xatol": 1e-6},
    )
    tau_star = float(opt_res.x)
    alpha_max, _ = _alpha_of_tau(tau_star, x_fold_hint)
    alpha_end = float(alphas[-1])
    tau_end = float(taus[-1])
    alpha_bi = 0.55 * alpha_max + 0.45 * alpha_end
    c_l_star = 0.5 / alpha_bi

    def _lock_alpha_on_side(t_a: float, t_b: float, x_hint: np.ndarray, label: str) -> dict[str, Any]:
        cache_x = {"x": x_hint.copy()}

        def _f(tv: float) -> float:
            al_v, xv = _alpha_of_tau(float(tv), cache_x["x"])
            cache_x["x"] = xv
            return al_v - alpha_bi

        t_root = optimize.brentq(_f, t_a, t_b, xtol=1e-13, rtol=1e-13, maxiter=40)
        sol_r = m.solve_tau_fgmres(cache_x["x"], float(t_root), tol=1e-13, max_iter=12)
        if not sol_r.converged or sol_r.residual_inf >= STRICT_TOL:
            raise RuntimeError(f"[{grid_key}] {label} lock failed: {sol_r.residual_inf:.2e}")
        x_phys, nu_hat = m.tau_to_phys(sol_r.x, float(t_root))
        f_phys_inf = float(np.max(np.abs(m.residual_param(x_phys, nu_hat))))
        if f_phys_inf >= 1e-11:
            raise RuntimeError(f"[{grid_key}] {label} raw phys res too large: {f_phys_inf:.2e}")
        al_r = 0.5 / float(sol_r.x[-1])
        return {
            "tau": float(t_root),
            "nu_hat": float(nu_hat),
            "c_l": float(sol_r.x[-1]),
            "alpha": float(al_r),
            "alpha_err": float(abs(al_r - alpha_bi)),
            "x_tau": sol_r.x.copy(),
            "residual_tau_inf": float(sol_r.residual_inf),
            "residual_phys_inf": f_phys_inf,
        }

    lo_a, lo_b = 0.940, tau_star - 1e-4
    for j in range(len(branch_pts) - 1):
        if branch_pts[j]["tau"] < tau_star and branch_pts[j]["alpha"] < alpha_bi <= branch_pts[min(j + 1, i_max)]["alpha"]:
            lo_a = float(branch_pts[j]["tau"])
            lo_b = float(min(branch_pts[j + 1]["tau"], tau_star - 1e-4))
            break
    lower = _lock_alpha_on_side(lo_a, lo_b, branch_pts[0]["x"], "lower")
    upper = _lock_alpha_on_side(tau_star + 1e-4, tau_end, branch_pts[-1]["x"], "upper")
    print(
        f"[{grid_key}] Fold: tau_*={tau_star:.6f}, alpha_max={alpha_max:.8f}; "
        f"alpha(0.992)={alpha_end:.8f}; alpha_bi={alpha_bi:.8f}\n"
        f"  Lower: tau_1={lower['tau']:.8f} (nu_1={lower['nu_hat']:.4f}) "
        f"||F_tau||={lower['residual_tau_inf']:.2e} ||F_ph||={lower['residual_phys_inf']:.2e}\n"
        f"  Upper: tau_2={upper['tau']:.8f} (nu_2={upper['nu_hat']:.4f}) "
        f"||F_tau||={upper['residual_tau_inf']:.2e} ||F_ph||={upper['residual_phys_inf']:.2e}",
        flush=True,
    )
    return {
        "tau_star": tau_star,
        "alpha_max": alpha_max,
        "tau_end": tau_end,
        "alpha_end": alpha_end,
        "alpha_bi": float(alpha_bi),
        "c_l_star": float(c_l_star),
        "branch_scan": [{"tau": p["tau"], "alpha": p["alpha"], "c_l": p["c_l"]} for p in branch_pts],
        "lower": lower,
        "upper": upper,
    }


class CompactifiedDynamicRescaling2D:
    """
    Exact 2-constraint compactified dynamic-rescaling system d_s U = G(U) at fixed alpha = alpha_bi
    for U = [Om, Xi_tilde, H_tilde, tau] (length m.dim).
    """

    def __init__(
        self,
        m: HypodissipativeBoussinesqPolar,
        alpha_bi: float,
        i_ref: int,
        C_2: float,
    ) -> None:
        self.m = m
        self.alpha_bi = float(alpha_bi)
        self.i_ref = int(i_ref)
        self.C_2 = float(C_2)
        self.n_om = m.n_om
        self.n_hf = m.n_hf
        self.n_pde = 2 * m.n_om + m.n_hf
        self.dim = m.dim
        self.frac_mat = m.frac_op.dense_matrix(self.alpha_bi).astype(np.float64)
        self.r_ref = float(m.rad.r[self.i_ref])

        self.p1_vec = np.zeros(m.shape_om, dtype=np.float64)
        self.p1_vec[:, 0] = m.rad.Dr_origin
        self.p1_vec = self.p1_vec.ravel()
        self.p2_vec = np.zeros(m.shape_om, dtype=np.float64)
        self.p2_vec[self.i_ref, 0] = 1.0
        self.p2_vec = self.p2_vec.ravel()
        # Two gauge-redundant row indices in Om block: use largest |p1| pivot (near r=0) and i_ref
        self.row_p1 = int(np.argmax(np.abs(self.p1_vec)))
        self.row_p2 = int(self.i_ref * m.n_o)
        if self.row_p1 == self.row_p2:
            order = np.argsort(-np.abs(self.p1_vec))
            self.row_p1 = int(order[1])

    def unpack(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
        s1, s2, s3 = self.n_om, 2 * self.n_om, self.n_pde
        return (
            U[:s1].reshape(self.m.shape_om),
            U[s1:s2].reshape(self.m.shape_om),
            U[s2:s3].reshape(self.m.shape_h),
            U[s3],
        )

    def gauge_values(self, U: np.ndarray) -> tuple[float, float]:
        om_flat = np.real(U[: self.n_om])
        return float(np.dot(self.p1_vec, om_flat)), float(np.dot(self.p2_vec, om_flat))

    def rhs_and_rates(self, U: np.ndarray) -> tuple[np.ndarray, Any, Any, Any]:
        U = assert_core_dtype(U, "U_dyn")
        om, xit, ht, tau = self.unpack(U)
        dt = np.result_type(om.dtype, xit.dtype, ht.dtype, np.asarray(tau).dtype)
        m = self.m

        vg = m.poisson.velocity_and_gradients(om)
        rOm_r = m.rad.rDr_int @ om
        Om_phi = om @ m.ang.D1_om.T
        frac_om = (self.frac_mat @ om.ravel()).reshape(m.shape_om)
        inv_omt = 1.0 / (1.0 - tau)
        nu_hat = tau * inv_omt

        R_0 = vg["ur_t_o"] * rOm_r + vg["uphi_t_o"] * Om_phi + nu_hat * frac_om - inv_omt * xit

        a11 = np.dot(self.p1_vec, om.ravel())
        a12 = np.dot(self.p1_vec, rOm_r.ravel())
        a21 = om[self.i_ref, 0]
        a22 = rOm_r[self.i_ref, 0]
        b1 = -np.dot(self.p1_vec, R_0.ravel())
        b2 = -R_0[self.i_ref, 0]
        det = a11 * a22 - a12 * a21
        c_omega = (b1 * a22 - a12 * b2) / det
        c_l = (a11 * b2 - b1 * a21) / det

        sigma_nu = 2.0 * self.alpha_bi * c_l - c_omega
        G_Om = -(c_omega * om + c_l * rOm_r + R_0)

        rXi_r = m.rad.rDr_int @ xit
        Xi_phi = xit @ m.ang.D1_om.T
        G_Xi = (
            -(
                2.0 * c_omega * xit
                + (c_l + vg["ur_t_o"]) * rXi_r
                + vg["uphi_t_o"] * Xi_phi
                + vg["U_X_o"] * xit
                + vg["V_X_o"] * ht[:, : m.n_o]
            )
            - tau * sigma_nu * xit
        )

        rH_r = m.rad.rDr_int @ ht
        H_phi = ht @ m.ang.D1_h.T
        uy_xi = np.zeros(m.shape_h, dtype=dt)
        uy_xi[:, : m.n_o] = vg["U_Y_o"] * xit
        G_H = (
            -(
                2.0 * c_omega * ht
                + (c_l + vg["ur_t_h"]) * rH_r
                + vg["uphi_t_h"] * H_phi
                + uy_xi
                + vg["V_Y_h"] * ht
            )
            - tau * sigma_nu * ht
        )

        G_tau = tau * (1.0 - tau) * sigma_nu
        G = np.concatenate(
            [G_Om.ravel().astype(dt), G_Xi.ravel().astype(dt), G_H.ravel().astype(dt), np.array([G_tau], dtype=dt)]
        )
        return G, c_omega, c_l, sigma_nu

    def rhs(self, U: np.ndarray) -> np.ndarray:
        return self.rhs_and_rates(U)[0]

    def nu_inv_and_tau_eff(self, U: np.ndarray) -> tuple[float, float, float, float]:
        _, cw, cl, _ = self.rhs_and_rates(U)
        cw_f = float(np.real(cw))
        cl_f = float(np.real(cl))
        tau_f = float(np.real(U[-1]))
        nu_hat = tau_f / (1.0 - tau_f)
        nu_inv = nu_hat * (cw_f ** (-(1.0 + 2.0 * self.alpha_bi)))
        tau_eff = nu_inv / (1.0 + nu_inv)
        return float(nu_inv), float(tau_eff), float(cl_f / cw_f), cw_f

    def assemble_dense_jacobian(self, U: np.ndarray, *, label: str = "J") -> tuple[np.ndarray, float]:
        """
        Assemble the exact dim x dim Jacobian J = D_U G(U):
          - cols 0 : n_om       : exact complex-step JVP (full Biot-Savart + gauge derivatives)
          - cols n_om : n_pde   : 100% analytical (frozen velocity + exact rank-2 gauge coupling)
          - col  n_pde          : exact complex-step JVP
        Unit-verifies ||J v - JVP(v)||_inf / ||v||_inf < 1e-11 on a deterministic random vector.
        """
        t0 = time.perf_counter()
        U_r = assert_float64(U, "U_jac")
        m = self.m
        n_om, n_hf, n_pde, dim = self.n_om, self.n_hf, self.n_pde, self.dim
        al = self.alpha_bi

        J = np.zeros((dim, dim), dtype=np.float64)

        # 1) Columns 0 : n_om via exact complex-step JVP
        e_vec = np.zeros(dim, dtype=np.float64)
        for j in range(n_om):
            e_vec[j] = 1.0
            J[:, j] = jvp_complex_step(self.rhs, U_r, e_vec, h=1e-30)
            e_vec[j] = 0.0

        # 2) Columns n_om : n_pde analytically (< 0.05s, zero extra RHS calls)
        om_r, xit_r, ht_r, tau_v = self.unpack(U_r)
        tau_f = float(tau_v)
        _, cw_v, cl_v, sig_v = self.rhs_and_rates(U_r)
        cw_f, cl_f, sig_f = float(cw_v), float(cl_v), float(sig_v)
        inv_omt = 1.0 / (1.0 - tau_f)

        vg = m.poisson.velocity_and_gradients(om_r)
        ur_o = np.real(vg["ur_t_o"]).ravel()
        up_o = np.real(vg["uphi_t_o"]).ravel()
        ur_h = np.real(vg["ur_t_h"]).ravel()
        up_h = np.real(vg["uphi_t_h"]).ravel()
        Adv_o = m.base.assemble_advection_om(cl_f, ur_o, up_o)
        Adv_h = m.base.assemble_advection_h(cl_f, ur_h, up_h)

        # Frozen-(cw, cl) PDE block: J[n_om:n_pde, n_om:n_pde] = -A_xh
        A_xh = np.zeros((n_om + n_hf, n_om + n_hf), dtype=np.float64)
        A_xh[:n_om, :n_om] = Adv_o
        A_xh[np.arange(n_om), np.arange(n_om)] += 2.0 * cw_f + tau_f * sig_f + np.real(vg["U_X_o"]).ravel()
        A_xh[np.arange(n_om), n_om + m.base._idx_om_in_h] = np.real(vg["V_X_o"]).ravel()
        A_xh[n_om + m.base._idx_om_in_h, np.arange(n_om)] = np.real(vg["U_Y_o"]).ravel()
        A_xh[n_om:, n_om:] = Adv_h
        A_xh[np.arange(n_om, n_om + n_hf), np.arange(n_om, n_om + n_hf)] += (
            2.0 * cw_f + tau_f * sig_f + np.real(vg["V_Y_h"]).ravel()
        )
        J[n_om:n_pde, n_om:n_pde] = -A_xh
        del A_xh, Adv_o, Adv_h

        # Direct dG_Om / dXi_tilde = +inv_omt * I
        idx_om = np.arange(n_om)
        J[idx_om, n_om + idx_om] = inv_omt

        # Exact rank-2 gauge coupling induced by dR_0 / dXi_tilde = -inv_omt * I
        rOm_r = m.rad.rDr_int @ om_r
        rXi_r = m.rad.rDr_int @ xit_r
        rH_r = m.rad.rDr_int @ ht_r
        M2 = np.array([
            [float(np.dot(self.p1_vec, om_r.ravel())), float(np.dot(self.p1_vec, rOm_r.ravel()))],
            [float(om_r[self.i_ref, 0]), float(rOm_r[self.i_ref, 0])],
        ], dtype=np.float64)
        rhs_2 = inv_omt * np.vstack([self.p1_vec, self.p2_vec])
        D_rates_xi = linalg.solve(M2, rhs_2)

        e_cw = np.concatenate([om_r.ravel(), (2.0 - tau_f) * xit_r.ravel(), (2.0 - tau_f) * ht_r.ravel()])
        e_cl = np.concatenate([
            rOm_r.ravel(),
            rXi_r.ravel() + (2.0 * al * tau_f) * xit_r.ravel(),
            rH_r.ravel() + (2.0 * al * tau_f) * ht_r.ravel(),
        ])
        J[:n_pde, n_om:2 * n_om] -= np.outer(e_cw, D_rates_xi[0]) + np.outer(e_cl, D_rates_xi[1])
        J[n_pde, n_om:2 * n_om] = tau_f * (1.0 - tau_f) * (2.0 * al * D_rates_xi[1] - D_rates_xi[0])

        # 3) Column n_pde (dG / dtau)
        e_vec[n_pde] = 1.0
        J[:, n_pde] = jvp_complex_step(self.rhs, U_r, e_vec, h=1e-30)

        # 4) Mandatory random-vector unit verification
        rng = np.random.default_rng(20261226)
        v_rand = rng.standard_normal(dim)
        jv_exact = jvp_complex_step(self.rhs, U_r, v_rand, h=1e-30)
        jv_mat = J @ v_rand
        rel_err = float(np.max(np.abs(jv_mat - jv_exact)) / max(float(np.max(np.abs(jv_exact))), 1e-30))
        elapsed = time.perf_counter() - t0
        print(f"    [Dense J {label} {dim}x{dim}] assembled in {elapsed:.2f}s, rand-vec rel_err={rel_err:.2e}", flush=True)
        if rel_err >= 1e-11:
            raise RuntimeError(f"Dense Jacobian verification failed ({label}): rel_err={rel_err:.3e} >= 1e-11")
        return J, rel_err

    def lock_equilibrium_dense(
        self,
        U_init: np.ndarray,
        J_init: np.ndarray | None = None,
        *,
        tol: float = 5e-13,
        max_secant: int = 24,
        label: str = "eq",
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """
        Decoupled 2-step equilibrium lock avoiding ill-conditioned tau-coupling:
          1) Fast-exit if ||G(U)||_inf < tol and gauge error < 1e-12.
          2) Build fixed-tau Jacobian (replace row_p1 -> p1_vec, row_p2 -> p2_vec,
             row n_pde -> e_tau^T), solve G_PDE(U; tau) = 0 with Modified Newton, and
             converge the scalar 1D secant equation sigma_nu(tau) = 0.
        """
        U = assert_float64(U_init, "U_eq").copy()
        G0 = self.rhs(U)
        r0 = float(np.max(np.abs(G0)))
        p1_0, p2_0 = self.gauge_values(U)
        g0_err = max(abs(p1_0 - 1.0), abs(p2_0 - self.C_2))
        J = J_init if J_init is not None else self.assemble_dense_jacobian(U, label=label)[0]
        if r0 < tol and g0_err < 1e-12:
            print(f"    [lock {label}] already converged at entry: ||G||={r0:.2e}, g_err={g0_err:.2e}", flush=True)
            return U, r0, J

        Ja = J.copy()
        Ja[self.row_p1, :] = 0.0
        Ja[self.row_p1, : self.n_om] = self.p1_vec
        Ja[self.row_p2, :] = 0.0
        Ja[self.row_p2, : self.n_om] = self.p2_vec
        Ja[self.n_pde, :] = 0.0
        Ja[self.n_pde, self.n_pde] = 1.0
        lu_ft = linalg.lu_factor(Ja, overwrite_a=True)

        def _solve_fixed_tau(U_guess: np.ndarray, tau_val: float) -> tuple[np.ndarray, float, float]:
            Uv = U_guess.copy()
            Uv[self.n_pde] = float(tau_val)
            for _ in range(8):
                G, _, _, sig = self.rhs_and_rates(Uv)
                p1_v, p2_v = self.gauge_values(Uv)
                gp_err = max(abs(p1_v - 1.0), abs(p2_v - self.C_2))
                rp = float(np.max(np.abs(G[: self.n_pde])))
                if rp < 2e-13 and gp_err < 1e-13:
                    return Uv, float(np.real(sig)), float(np.max(np.abs(G)))
                rhs = -G.copy()
                rhs[self.row_p1] = 1.0 - p1_v
                rhs[self.row_p2] = self.C_2 - p2_v
                rhs[self.n_pde] = 0.0
                dU = linalg.lu_solve(lu_ft, rhs, check_finite=False)
                Uv = Uv + dU
            G, _, _, sig = self.rhs_and_rates(Uv)
            return Uv, float(np.real(sig)), float(np.max(np.abs(G)))

        t_a = float(U[self.n_pde])
        U_a, f_a, r_a = _solve_fixed_tau(U, t_a)
        print(f"    [lock {label}] secant 0: tau={t_a:.8f} sig={f_a:+.3e} ||G||={r_a:.2e}", flush=True)
        if r_a < tol:
            return U_a, r_a, J

        t_b = max(0.5, min(0.999, t_a - 2e-4))
        U_b, f_b, r_b = _solve_fixed_tau(U_a, t_b)
        print(f"    [lock {label}] secant 1: tau={t_b:.8f} sig={f_b:+.3e} ||G||={r_b:.2e}", flush=True)
        if r_b < tol:
            return U_b, r_b, J

        best_U, best_r = (U_a, r_a) if r_a <= r_b else (U_b, r_b)
        # Track sign-change bracket for guaranteed convergence once crossed
        br_lo = (t_a, f_a, U_a) if f_a > 0 else ((t_b, f_b, U_b) if f_b > 0 else None)
        br_hi = (t_a, f_a, U_a) if f_a < 0 else ((t_b, f_b, U_b) if f_b < 0 else None)
        for it in range(2, max_secant + 2):
            if br_lo is not None and br_hi is not None:
                # Hand directly to Brent's method for guaranteed superlinear convergence to < 1e-13
                t_1, t_2 = min(br_lo[0], br_hi[0]), max(br_lo[0], br_hi[0])
                state_cache = {"U": br_hi[2], "best_U": best_U, "best_r": best_r, "best_f": 0.0}

                def _brent_obj(tv: float) -> float:
                    Uv, fv, rv = _solve_fixed_tau(state_cache["U"], float(tv))
                    state_cache["U"] = Uv
                    if rv < state_cache["best_r"]:
                        state_cache["best_U"], state_cache["best_r"], state_cache["best_f"] = Uv, rv, fv
                    return fv

                f_1 = _brent_obj(t_1)
                f_2 = _brent_obj(t_2)
                if f_1 * f_2 < 0.0:
                    t_root = optimize.brentq(_brent_obj, t_1, t_2, xtol=1e-14, rtol=1e-14, maxiter=40)
                    U_fin, f_fin, r_fin = _solve_fixed_tau(state_cache["best_U"], float(t_root))
                    if r_fin < state_cache["best_r"]:
                        state_cache["best_U"], state_cache["best_r"], state_cache["best_f"] = U_fin, r_fin, f_fin
                print(
                    f"    [lock {label}] brentq done: tau={state_cache['best_U'][self.n_pde]:.10f} "
                    f"sig={state_cache['best_f']:+.3e} ||G||={state_cache['best_r']:.2e}",
                    flush=True,
                )
                return state_cache["best_U"], state_cache["best_r"], J
            else:
                denom = f_b - f_a
                if abs(denom) < 1e-20:
                    break
                dtau = -f_b * (t_b - t_a) / denom
                dtau = float(np.clip(dtau, -2e-3, 2e-3))
                t_c = float(np.clip(t_b + dtau, 0.5, 0.999))
                seed_U = U_b
            U_c, f_c, r_c = _solve_fixed_tau(seed_U, t_c)
            print(f"    [lock {label}] secant {it}: tau={t_c:.8f} sig={f_c:+.3e} ||G||={r_c:.2e}", flush=True)
            if r_c < best_r:
                best_U, best_r = U_c, r_c
            if r_c < tol and abs(t_c * (1.0 - t_c) * f_c) < 1e-13:
                return U_c, r_c, J
            if f_c > 0:
                br_lo = (t_c, f_c, U_c)
            elif f_c < 0:
                br_hi = (t_c, f_c, U_c)
            t_a, U_a, f_a = t_b, U_b, f_b
            t_b, U_b, f_b = t_c, U_c, f_c
        return best_U, best_r, J

    def compute_spectrum_dense(
        self,
        J: np.ndarray,
        sigma: float,
        *,
        k: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact shift-invert ARPACK on dense LU of (sigma * I - J)."""
        A_sh = (-J).copy()
        A_sh[np.arange(self.dim), np.arange(self.dim)] += float(sigma)
        lu_sh = linalg.lu_factor(A_sh, overwrite_a=True)
        A_inv = spla.LinearOperator(
            (self.dim, self.dim),
            matvec=lambda r: linalg.lu_solve(lu_sh, r, check_finite=False),
            dtype=np.float64,
        )
        mu, vecs = spla.eigs(A_inv, k=k, which="LM", tol=1e-12, maxiter=200)
        eigs = float(sigma) - 1.0 / mu
        order = np.argsort(-np.real(eigs))
        return eigs[order], vecs[:, order]


def _run_sdirk2_trajectory_dense(
    dyn: CompactifiedDynamicRescaling2D,
    U_0: np.ndarray,
    U_lower: np.ndarray,
    U_upper: np.ndarray,
    J_init: np.ndarray,
    dt_schedule: list[tuple[float, float]],
    *,
    label: str,
    tau_eff_stop: float = 0.998,
    dist_lower_stop: float = 5e-6,
    dist_lower_min_s: float = 1e3,
    tol_stage: float = 1e-11,
    max_newton: int = 18,
) -> dict[str, Any]:
    """2nd-order L-stable Modified-Newton SDIRK2 using exact cached dense LU."""
    t0 = time.perf_counter()
    gam = SDIRK_GAMMA
    U = U_0.copy()
    om_low_max = float(np.max(np.abs(U_lower[: dyn.n_om])))
    s = 0.0
    J_ref = J_init.copy()
    tau_ref = float(U_0[-1])
    lu_stage: tuple[np.ndarray, np.ndarray] | None = None
    last_dt = -1.0
    n_jac_rebuilds = 0
    n_lu_factors = 0
    n_newton_total = 0

    def _factor_stage(dt_val: float) -> None:
        nonlocal lu_stage, last_dt, n_lu_factors
        A = (-gam * dt_val) * J_ref
        A[np.arange(dyn.dim), np.arange(dyn.dim)] += 1.0
        lu_stage = linalg.lu_factor(A, overwrite_a=True)
        last_dt = dt_val
        n_lu_factors += 1

    def _stage_solve(U_rhs: np.ndarray, U_guess: np.ndarray, dt_val: float) -> tuple[np.ndarray, float, int]:
        nonlocal J_ref, tau_ref, n_jac_rebuilds, n_newton_total
        if lu_stage is None or abs(dt_val - last_dt) > 1e-12 * max(1.0, dt_val):
            _factor_stage(dt_val)
        c_dt = gam * dt_val
        U_s = U_guess.copy()
        for attempt in range(2):
            prev_r = float("inf")
            for it in range(1, max_newton + 1):
                F = U_s - c_dt * dyn.rhs(U_s) - U_rhs
                rinf = float(np.max(np.abs(F)))
                # Exact IEEE-754 scaling of U - c_dt * G(U) (nu_hat * frac_mat inside G)
                nu_loc = float(U_s[-1]) / max(1.0 - float(U_s[-1]), 1e-4)
                eff_tol = max(tol_stage, 1e-12 * (1.0 + c_dt * nu_loc))
                if rinf < eff_tol:
                    return U_s, rinf, it
                dU = -linalg.lu_solve(lu_stage, F, check_finite=False)
                n_newton_total += 1
                du_inf = float(np.max(np.abs(dU)))
                if du_inf < 1e-11:
                    U_s = U_s + dU
                    return U_s, rinf, it
                if it > 3 and rinf > 0.9 * prev_r:
                    if du_inf < 1e-9:
                        return U_s, rinf, it
                    break
                prev_r = rinf
                U_next = U_s + dU
                if 0.0 < U_next[-1] < 0.9999:
                    U_s = U_next
                else:
                    # Backtrack inside tau in (0, 0.9999)
                    alpha_bt = 0.5
                    while alpha_bt > 1e-3 and not (0.0 < U_s[-1] + alpha_bt * dU[-1] < 0.9999):
                        alpha_bt *= 0.5
                    U_s = U_s + alpha_bt * dU
            if attempt == 0:
                J_ref = dyn.assemble_dense_jacobian(U_s, label=f"{label}_s{int(s)}")[0]
                tau_ref = float(U_s[-1])
                n_jac_rebuilds += 1
                _factor_stage(dt_val)
        F_fin = U_s - c_dt * dyn.rhs(U_s) - U_rhs
        return U_s, float(np.max(np.abs(F_fin))), max_newton

    def _rec(step_idx: int, s_val: float, U_val: np.ndarray, max_res: float) -> dict[str, float]:
        nu_inv, tau_eff, cl_eff, cw = dyn.nu_inv_and_tau_eff(U_val)
        p1, p2 = dyn.gauge_values(U_val)
        om_max = float(np.max(np.abs(U_val[: dyn.n_om])))
        return {
            "step": float(step_idx),
            "s": float(s_val),
            "dist_lower_inf": float(np.max(np.abs(U_val - U_lower))),
            "dist_upper_inf": float(np.max(np.abs(U_val - U_upper))),
            "tau_raw": float(U_val[-1]),
            "tau_eff": tau_eff,
            "nu_inv": nu_inv,
            "c_l_eff": cl_eff,
            "c_omega": cw,
            "omega_max": om_max,
            "omega_amp_ratio": om_max / om_low_max,
            "p1_err": p1 - 1.0,
            "p2_err": p2 - dyn.C_2,
            "stage_res_inf": float(max_res),
        }

    records = [_rec(0, 0.0, U, 0.0)]
    step_idx = 0
    stop_reason = "completed_schedule"
    max_stage_res = 0.0

    for s_end, dt_val in dt_schedule:
        while s < s_end - 1e-12:
            dt = min(float(dt_val), float(s_end - s))
            if abs(float(U[-1]) - tau_ref) > 0.04:
                J_ref = dyn.assemble_dense_jacobian(U, label=f"{label}_tau{U[-1]:.4f}")[0]
                tau_ref = float(U[-1])
                n_jac_rebuilds += 1
                _factor_stage(dt)
            U1, r1, it1 = _stage_solve(U, U, dt)
            G1 = dyn.rhs(U1)
            rhs2 = U + (1.0 - gam) * dt * G1
            U2, r2, it2 = _stage_solve(rhs2, U1, dt)
            mr = max(r1, r2)
            max_stage_res = max(max_stage_res, mr)
            U = U2
            s += dt
            step_idx += 1
            rec = _rec(step_idx, s, U, mr)
            records.append(rec)
            if step_idx % 40 == 0:
                print(
                    f"    .. [{label}] step={step_idx:3d} s={s:9.1f} dt={dt:7.1f} it=({it1},{it2}) "
                    f"tau_eff={rec['tau_eff']:.6f} d_low={rec['dist_lower_inf']:.2e} res={mr:.1e}",
                    flush=True,
                )
            if rec["tau_eff"] >= tau_eff_stop or rec["nu_inv"] >= 500.0:
                stop_reason = f"departed_to_tau_eff_{rec['tau_eff']:.6f}"
                break
            if s >= dist_lower_min_s and rec["dist_lower_inf"] <= dist_lower_stop:
                stop_reason = f"relaxed_to_lower_{rec['dist_lower_inf']:.2e}"
                break
        if stop_reason != "completed_schedule":
            break

    elapsed = time.perf_counter() - t0
    fin = records[-1]
    print(
        f"  [{label}] steps={step_idx:4d} s_end={fin['s']:10.1f} stop={stop_reason} "
        f"d_low={fin['dist_lower_inf']:.2e} d_up={fin['dist_upper_inf']:.2e} "
        f"tau_eff={fin['tau_eff']:.6f} jac_reb={n_jac_rebuilds} lu={n_lu_factors} "
        f"newt={n_newton_total} max_res={max_stage_res:.2e} dt_wall={elapsed:.2f}s",
        flush=True,
    )
    return {
        "label": label,
        "stop_reason": stop_reason,
        "steps": step_idx,
        "elapsed_sec": elapsed,
        "jac_rebuilds": n_jac_rebuilds,
        "lu_factors": n_lu_factors,
        "newton_solves_total": n_newton_total,
        "max_stage_res_inf": max_stage_res,
        "initial": records[0],
        "final": fin,
        "series": {k: [r[k] for r in records] for k in records[0].keys()},
        "U_final": U,
    }


def _imex_ars222_crosscheck(
    dyn: CompactifiedDynamicRescaling2D,
    U_0: np.ndarray,
    J_0: np.ndarray,
    *,
    s_end: float = 0.04,
    dt_vals: tuple[float, ...] = (5e-4, 2.5e-4),
) -> dict[str, Any]:
    """Independent explicit-convection 2D IMEX ARS(2,2,2) cross-check against SDIRK2."""
    gam = SDIRK_GAMMA
    delta = 1.0 - 1.0 / (2.0 * gam)
    m = dyn.m
    tau_0 = float(U_0[-1])
    nu0 = tau_0 / (1.0 - tau_0)
    V_in = m.frac_op.basis.V_in_full
    V_full = m.frac_op.basis.V_full
    K_all = m.frac_op.get_radial_matrices(dyn.alpha_bi)

    def _run_imex(dt: float) -> np.ndarray:
        c = gam * dt * nu0
        lu_modes = [linalg.lu_factor(np.eye(m.nr) + c * K_all[k]) for k in range(m.frac_op.n_modes)]

        def _inv_imp(om_rhs: np.ndarray) -> np.ndarray:
            hat = om_rhs.reshape(m.shape_om) @ V_in.T
            out = np.empty_like(hat)
            for k in range(m.frac_op.n_modes):
                out[:, k] = linalg.lu_solve(lu_modes[k], hat[:, k], check_finite=False)
            return (out @ V_full.T).ravel()

        def _imp_op(U_v: np.ndarray) -> np.ndarray:
            out = np.zeros_like(U_v)
            out[: dyn.n_om] = -nu0 * (dyn.frac_mat @ U_v[: dyn.n_om])
            return out

        def _exp_op(U_v: np.ndarray) -> np.ndarray:
            return dyn.rhs(U_v) - _imp_op(U_v)

        U = U_0.copy()
        for _ in range(int(round(s_end / dt))):
            e0 = _exp_op(U)
            rhs1 = U + gam * dt * e0
            U1 = rhs1.copy()
            U1[: dyn.n_om] = _inv_imp(rhs1[: dyn.n_om])
            i1 = _imp_op(U1)
            e1 = _exp_op(U1)
            rhs2 = U + delta * dt * e0 + (1.0 - delta) * dt * e1 + (1.0 - gam) * dt * i1
            U2 = rhs2.copy()
            U2[: dyn.n_om] = _inv_imp(rhs2[: dyn.n_om])
            U = U2
        return U

    U_coarse = _run_imex(dt_vals[0])
    U_fine = _run_imex(dt_vals[1])

    # SDIRK2 reference via dense LU
    dt_f = dt_vals[1]
    A = (-gam * dt_f) * J_0
    A[np.arange(dyn.dim), np.arange(dyn.dim)] += 1.0
    lu_s = linalg.lu_factor(A, overwrite_a=True)
    U_sd = U_0.copy()
    for _ in range(int(round(s_end / dt_f))):
        U1 = U_sd.copy()
        for _ in range(6):
            F = U1 - gam * dt_f * dyn.rhs(U1) - U_sd
            if float(np.max(np.abs(F))) < 1e-13:
                break
            U1 -= linalg.lu_solve(lu_s, F, check_finite=False)
        rhs2 = U_sd + (1.0 - gam) * dt_f * dyn.rhs(U1)
        U2 = U1.copy()
        for _ in range(6):
            F = U2 - gam * dt_f * dyn.rhs(U2) - rhs2
            if float(np.max(np.abs(F))) < 1e-13:
                break
            U2 -= linalg.lu_solve(lu_s, F, check_finite=False)
        U_sd = U2

    d_c = float(np.max(np.abs(U_coarse - U_sd)) / np.max(np.abs(U_sd)))
    d_f = float(np.max(np.abs(U_fine - U_sd)) / np.max(np.abs(U_sd)))
    ratio = d_c / max(d_f, 1e-16)
    print(
        f"  [IMEX ARS(2,2,2) cross-check s={s_end}] dt={dt_vals[0]} err={d_c:.2e}, "
        f"dt={dt_vals[1]} err={d_f:.2e}, order_ratio={ratio:.2f}",
        flush=True,
    )
    return {
        "s_end": s_end,
        "dt_coarse": dt_vals[0],
        "dt_fine": dt_vals[1],
        "rel_err_coarse_vs_sdirk2": d_c,
        "rel_err_fine_vs_sdirk2": d_f,
        "convergence_ratio": ratio,
    }


def _run_grid(grid_key: str, nr: int, nphi: int, L_r: float, z_corr: Any, *, full_suite: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n=== BISTABLE SEPARATRIX ON {grid_key} (N_r={nr}, N_phi={nphi}, L_r={L_r}) ===", flush=True)
    m = HypodissipativeBoussinesqPolar(
        nr, nphi, L_r, p_stretch=P_STRETCH,
        angular_map=ANGULAR_MAP, angular_gamma=ANGULAR_GAMMA,
        angular_kte_alpha=ANGULAR_KTE_ALPHA, refine_steps=4, h_s=H_S,
    )
    pair = _find_fold_and_lock_bistable_pair(m, grid_key, z_corr)
    alpha_bi = pair["alpha_bi"]
    tau_1, tau_2 = pair["lower"]["tau"], pair["upper"]["tau"]

    i_ref = int(np.argmin(np.abs(m.rad.r - 2.0)))
    om_up = m.unpack(pair["upper"]["x_tau"])[0]
    C_2 = float(om_up[i_ref, 0])
    dyn = CompactifiedDynamicRescaling2D(m, alpha_bi, i_ref, C_2)

    U_upper_init = pair["upper"]["x_tau"].copy()
    U_upper_init[-1] = tau_2
    J_up_init, jac_err_up = dyn.assemble_dense_jacobian(U_upper_init, label=f"{grid_key}_up")
    U_upper, g_up_res, J_up = dyn.lock_equilibrium_dense(U_upper_init, J_init=J_up_init, tol=5e-13, label=f"{grid_key}_up")
    nu_inv_up, tau_eff_up, cl_eff_up, cw_up = dyn.nu_inv_and_tau_eff(U_upper)

    x_low_rsc, tau_1_rsc, b_rsc = _rescale_x_tau_to_p2(m, pair["lower"]["x_tau"], tau_1, i_ref, C_2)
    U_lower_init = x_low_rsc.copy()
    U_lower_init[-1] = tau_1_rsc
    J_low_init, jac_err_low = dyn.assemble_dense_jacobian(U_lower_init, label=f"{grid_key}_low_init")
    U_lower, g_low_res, J_low = dyn.lock_equilibrium_dense(U_lower_init, J_init=J_low_init, tol=5e-13, label=f"{grid_key}_low")
    nu_inv_low, tau_eff_low, cl_eff_low, cw_low = dyn.nu_inv_and_tau_eff(U_lower)
    if abs(float(U_lower[-1]) - float(U_lower_init[-1])) > 5e-4:
        J_low, jac_err_low = dyn.assemble_dense_jacobian(U_lower, label=f"{grid_key}_low_final")

    print(
        f"  [Dyn-Rescaling Equilibria] r_ref={m.rad.r[i_ref]:.4f} C_2={C_2:.6f} b_rsc={b_rsc:.6f}\n"
        f"    U_upper: ||G||={g_up_res:.2e} tau_eff={tau_eff_up:.8f} (orig {tau_2:.8f}) cw={cw_up:.8f} c_l_eff={cl_eff_up:.8f}\n"
        f"    U_lower: ||G||={g_low_res:.2e} tau_eff={tau_eff_low:.8f} (orig {tau_1:.8f}) cw={cw_low:.8f} c_l_eff={cl_eff_low:.8f}\n"
        f"    ||U_upper - U_lower||_inf = {np.max(np.abs(U_upper - U_lower)):.6e}",
        flush=True,
    )
    if g_up_res >= STRICT_TOL or g_low_res >= STRICT_TOL:
        raise RuntimeError(f"[{grid_key}] Equilibrium gate failed: up={g_up_res:.2e}, low={g_low_res:.2e}")

    # Exact shift-invert ARPACK spectra on dense LU
    eigs_up_slow, vecs_up_slow = dyn.compute_spectrum_dense(J_up, sigma=1e-4, k=5)
    eigs_up_bulk, _ = dyn.compute_spectrum_dense(J_up, sigma=-0.20, k=4)
    eigs_up_pos, _ = dyn.compute_spectrum_dense(J_up, sigma=0.50, k=4)
    eigs_low_slow, _ = dyn.compute_spectrum_dense(J_low, sigma=-1e-4, k=5)
    eigs_low_bulk, _ = dyn.compute_spectrum_dense(J_low, sigma=-0.20, k=4)
    eigs_low_pos, _ = dyn.compute_spectrum_dense(J_low, sigma=0.50, k=4)

    # Filter out the two exact gauge zero-modes (lambda ~ 0 with non-zero p1 or p2)
    def _pick_dil(eigs: np.ndarray, vecs: np.ndarray) -> tuple[float, np.ndarray]:
        best = None
        for i in range(len(eigs)):
            ev = eigs[i]
            if np.real(ev) > 1e-7 and abs(np.imag(ev)) < 1e-9:
                v = np.real(vecs[:, i]).astype(np.float64)
                v /= float(np.max(np.abs(v)))
                if v[-1] < 0.0:
                    v = -v
                if best is None or np.real(ev) > best[0]:
                    best = (float(np.real(ev)), v)
        if best is None:
            raise RuntimeError(f"[{grid_key}] No unstable real mode found on U_upper: {eigs}")
        return best

    lambda_dil, v_dil = _pick_dil(eigs_up_slow, vecs_up_slow)
    eig_res_inf = float(np.max(np.abs(J_up @ v_dil - lambda_dil * v_dil)))
    eig_res_jvp = float(np.max(np.abs(jvp_complex_step(dyn.rhs, U_upper, v_dil, h=1e-30) - lambda_dil * v_dil)))
    p1_v = float(np.dot(dyn.p1_vec, v_dil[: dyn.n_om]))
    p2_v = float(np.dot(dyn.p2_vec, v_dil[: dyn.n_om]))

    def _count_unstable(e_lists: list[np.ndarray]) -> int:
        uniq: list[complex] = []
        for arr in e_lists:
            for ev in arr:
                if np.real(ev) > 1e-7 and not any(abs(ev - u) < 1e-6 for u in uniq):
                    uniq.append(complex(ev))
        return len(uniq)

    m_phys_up = _count_unstable([eigs_up_slow, eigs_up_bulk, eigs_up_pos])
    m_phys_low = _count_unstable([eigs_low_slow, eigs_low_bulk, eigs_low_pos])
    print(
        f"  [Exact Spectra]\n"
        f"    U_upper slow: {[(round(e.real, 8), round(e.imag, 8)) for e in eigs_up_slow]}\n"
        f"    U_upper bulk: {[(round(e.real, 5), round(e.imag, 5)) for e in eigs_up_bulk]}\n"
        f"    U_upper pos : {[(round(e.real, 5), round(e.imag, 5)) for e in eigs_up_pos]}  M_phys={m_phys_up}\n"
        f"    U_lower slow: {[(round(e.real, 8), round(e.imag, 8)) for e in eigs_low_slow]}\n"
        f"    U_lower bulk: {[(round(e.real, 5), round(e.imag, 5)) for e in eigs_low_bulk]}  M_phys={m_phys_low}\n"
        f"    v_dil: lambda_dil={lambda_dil:+.10e} eig_res_J={eig_res_inf:.2e} eig_res_jvp={eig_res_jvp:.2e} "
        f"p1(v)={p1_v:.2e} p2(v)={p2_v:.2e} v[-1]={v_dil[-1]:+.6e}",
        flush=True,
    )

    imex_check = _imex_ars222_crosscheck(dyn, U_upper - 1e-3 * v_dil, J_up, s_end=0.04, dt_vals=(5e-4, 2.5e-4))

    T_char = 1.0 / max(lambda_dil, 1e-6)
    dt_sched_coarse = [
        (40.0, 10.0),
        (200.0, 40.0),
        (1.0 * T_char, max(200.0, T_char / 18.0)),
        (5.0 * T_char, max(400.0, T_char / 12.0)),
        (15.0 * T_char, max(600.0, T_char / 12.0)),
        (30.0 * T_char, max(1000.0, T_char / 10.0)),
    ]
    clean_sched: list[tuple[float, float]] = []
    prev_s = 0.0
    for se, dtv in dt_sched_coarse:
        if se > prev_s:
            clean_sched.append((float(se), float(min(dtv, (se - prev_s) / 2.0))))
            prev_s = se

    eps_list = [-1e-3, -5e-4, 0.0, 5e-4, 1e-3] if full_suite else [-1e-3, 0.0, 1e-3]
    trajs: dict[str, dict[str, Any]] = {}
    for eps in eps_list:
        lbl = f"upper_eps_{eps:+.1e}".replace("+", "p").replace("-", "m")
        trajs[lbl] = _run_sdirk2_trajectory_dense(
            dyn, U_upper + eps * v_dil, U_lower, U_upper, J_up, clean_sched,
            label=lbl, dist_lower_stop=5e-6, dist_lower_min_s=0.5 * T_char,
        )

    ctrl_sched = [(se, dtv) for se, dtv in clean_sched if se <= 12.0 * T_char]
    trajs["control_lower_p1e-3"] = _run_sdirk2_trajectory_dense(
        dyn, U_lower + 1e-3 * v_dil, U_lower, U_upper, J_low, ctrl_sched,
        label="control_lower_p1e-3", dist_lower_stop=1e-6, dist_lower_min_s=0.5 * T_char,
    )

    # Full-trajectory dt vs dt/2 convergence check on eps = -1e-3
    key_m1 = f"upper_eps_{-1e-3:+.1e}".replace("+", "p").replace("-", "m")
    s_cmp_end = min(float(trajs[key_m1]["final"]["s"]), 6.0 * T_char)
    sched_c_cmp = [(min(se, s_cmp_end), dtv) for se, dtv in clean_sched if se <= s_cmp_end + 1e-9]
    if not sched_c_cmp or sched_c_cmp[-1][0] < s_cmp_end - 1e-6:
        sched_c_cmp.append((s_cmp_end, sched_c_cmp[-1][1] if sched_c_cmp else 100.0))
    sched_f_cmp = [(se, 0.5 * dtv) for se, dtv in sched_c_cmp]
    tr_c = _run_sdirk2_trajectory_dense(
        dyn, U_upper - 1e-3 * v_dil, U_lower, U_upper, J_up, sched_c_cmp,
        label="dt_conv_coarse", dist_lower_stop=0.0, dist_lower_min_s=1e30,
    )
    tr_f = _run_sdirk2_trajectory_dense(
        dyn, U_upper - 1e-3 * v_dil, U_lower, U_upper, J_up, sched_f_cmp,
        label="dt_conv_fine", dist_lower_stop=0.0, dist_lower_min_s=1e30,
    )
    dt_conv = {
        "s_compare": s_cmp_end,
        "U_final_diff_inf": float(np.max(np.abs(tr_c["U_final"] - tr_f["U_final"]))),
        "U_final_rel_inf": float(np.max(np.abs(tr_c["U_final"] - tr_f["U_final"])) / np.max(np.abs(tr_f["U_final"]))),
        "tau_eff_diff": float(abs(tr_c["final"]["tau_eff"] - tr_f["final"]["tau_eff"])),
        "dist_lower_diff": float(abs(tr_c["final"]["dist_lower_inf"] - tr_f["final"]["dist_lower_inf"])),
    }
    print(
        f"  [Full-Trajectory dt vs dt/2 at s={s_cmp_end:.1f}] "
        f"rel_diff={dt_conv['U_final_rel_inf']:.2e} tau_eff_diff={dt_conv['tau_eff_diff']:.2e}",
        flush=True,
    )

    arb_cert = {
        "alpha_max": _arb_enclosure_str(pair["alpha_max"]),
        "alpha_bi": _arb_enclosure_str(alpha_bi),
        "tau_1_lower": _arb_enclosure_str(tau_1),
        "tau_2_upper": _arb_enclosure_str(tau_2),
        "tau_gap": _arb_enclosure_str(tau_2 - tau_1),
        "bistable_width_from_tau0992": _arb_enclosure_str(pair["alpha_max"] - pair["alpha_end"]),
    }

    trajs_json = {k: {kk: vv for kk, vv in v.items() if kk != "U_final"} for k, v in trajs.items()}
    del J_up, J_low
    gc.collect()

    return {
        "grid_key": grid_key,
        "N_r": nr,
        "N_phi": nphi,
        "L_r": L_r,
        "elapsed_sec": time.perf_counter() - t0,
        "pair": {k: v for k, v in pair.items() if k not in ("lower", "upper")},
        "lower_lock": {k: v for k, v in pair["lower"].items() if k != "x_tau"},
        "upper_lock": {k: v for k, v in pair["upper"].items() if k != "x_tau"},
        "dyn_gauge": {
            "i_ref": i_ref,
            "r_ref": float(m.rad.r[i_ref]),
            "C_2": C_2,
            "b_rescale_lower": b_rsc,
            "upper_G_res_inf": g_up_res,
            "lower_G_res_inf": g_low_res,
            "jac_verify_rel_err_upper": jac_err_up,
            "jac_verify_rel_err_lower": jac_err_low,
            "upper_tau_eff": tau_eff_up,
            "lower_tau_eff": tau_eff_low,
            "upper_c_l_eff": cl_eff_up,
            "lower_c_l_eff": cl_eff_low,
            "dist_upper_lower_inf": float(np.max(np.abs(U_upper - U_lower))),
        },
        "spectra": {
            "upper_slow": [[float(e.real), float(e.imag)] for e in eigs_up_slow],
            "upper_bulk": [[float(e.real), float(e.imag)] for e in eigs_up_bulk],
            "upper_pos": [[float(e.real), float(e.imag)] for e in eigs_up_pos],
            "lower_slow": [[float(e.real), float(e.imag)] for e in eigs_low_slow],
            "lower_bulk": [[float(e.real), float(e.imag)] for e in eigs_low_bulk],
            "lower_pos": [[float(e.real), float(e.imag)] for e in eigs_low_pos],
            "lambda_dil": lambda_dil,
            "v_dil_eig_res_J": eig_res_inf,
            "v_dil_eig_res_jvp": eig_res_jvp,
            "v_dil_p1": p1_v,
            "v_dil_p2": p2_v,
            "v_dil_tau_component": float(v_dil[-1]),
            "upper_m_phys": m_phys_up,
            "lower_m_phys": m_phys_low,
            "T_char_1_over_lambda_dil": T_char,
        },
        "imex_ars222_crosscheck": imex_check,
        "dt_convergence_full_trajectory": dt_conv,
        "arb_50digit_enclosures": arb_cert,
        "trajectories": trajs_json,
        "npz_payload": {
            f"{grid_key}_r": m.rad.r,
            f"{grid_key}_phi_om": m.ang.phi_om,
            f"{grid_key}_U_upper": U_upper,
            f"{grid_key}_U_lower": U_lower,
            f"{grid_key}_v_dil": v_dil,
            **{f"{grid_key}_{k}_s": np.asarray(v["series"]["s"]) for k, v in trajs.items()},
            **{f"{grid_key}_{k}_tau_eff": np.asarray(v["series"]["tau_eff"]) for k, v in trajs.items()},
            **{f"{grid_key}_{k}_dist_lower": np.asarray(v["series"]["dist_lower_inf"]) for k, v in trajs.items()},
            **{f"{grid_key}_{k}_dist_upper": np.asarray(v["series"]["dist_upper_inf"]) for k, v in trajs.items()},
            **{f"{grid_key}_{k}_cl_eff": np.asarray(v["series"]["c_l_eff"]) for k, v in trajs.items()},
            **{f"{grid_key}_{k}_amp_ratio": np.asarray(v["series"]["omega_amp_ratio"]) for k, v in trajs.items()},
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    z_corr = np.load(REPO_ROOT / "data" / "exp02_regime1_corridor.npz")

    res_48 = _run_grid("g48x32_L20", 48, 32, 20.0, z_corr, full_suite=True)
    results: dict[str, Any] = {"g48x32_L20": res_48}
    npz_all: dict[str, np.ndarray] = dict(res_48.pop("npz_payload"))

    elapsed_48 = res_48["elapsed_sec"]
    print(f"\n(48, 32) finished in {elapsed_48:.1f}s (peak RSS {_peak_rss_mb():.1f} MB).", flush=True)
    if elapsed_48 < 300.0:
        gc.collect()
        res_64 = _run_grid("g64x48_L20", 64, 48, 20.0, z_corr, full_suite=False)
        npz_all.update(res_64.pop("npz_payload"))
        results["g64x48_L20"] = res_64

    out_dir = REPO_ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "exp08_2d_bistable_separatrix.npz"
    json_path = out_dir / "exp08_2d_bistable_separatrix.json"
    np.savez_compressed(npz_path, **npz_all)

    payload = {
        "experiment": "exp08_2d_bistable_separatrix",
        "git_commit": _git_hash(),
        "python_executable": sys.executable,
        "elapsed_sec": time.perf_counter() - t0,
        "peak_rss_mb": _peak_rss_mb(),
        "parameters": {
            "p_stretch": P_STRETCH,
            "angular_map": ANGULAR_MAP,
            "angular_gamma": ANGULAR_GAMMA,
            "angular_kte_alpha": ANGULAR_KTE_ALPHA,
            "h_s": H_S,
            "strict_tol": STRICT_TOL,
            "integrator": "Modified-Newton SDIRK2 (exact dense Jacobian, gamma=1-1/sqrt(2)) + IMEX ARS(2,2,2) cross-check",
            "zero_artificial_viscosity": True,
            "zero_filtering": True,
            "zero_clipping": True,
        },
        "grids": results,
        "npz_file": str(npz_path.relative_to(REPO_ROOT)),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {json_path} and {npz_path} (total {payload['elapsed_sec']:.1f}s, RSS {_peak_rss_mb():.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
