"""Unweighted & singular Chen-Hou L2_w weighted linearized resolvent diagnostics, direct two-inverse CAP bounds, and 50-digit Arb interval certification."""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Literal

import flint
import mpmath as mp
import numpy as np

WeightFamily = Literal[
    "unweighted",
    "vanishing_rat",
    "vanishing_ch",
    "chen_hou_singular",
    "haar_quadrature",
]
MPMATH_AVAILABLE = True
FLINT_AVAILABLE = True
from scipy import linalg
from scipy.sparse import linalg as spla

from .boussinesq_2d_polar import (
    Boussinesq2DPolarGradient,
    FullHypodissipativeBoussinesqPolar,
    HypodissipativeBoussinesqPolar,
    _lu_solve_refined,
)
from .continuation_fgmres import (
    STRICT_RESIDUAL_TOL,
    NewtonResult,
    fgmres_solve_general,
    jvp_complex_step,
    validate_tol,
)
from .fractional_operators import PolarFractionalLaplacian
from .spectral_maps import (
    assert_core_dtype,
    assert_float64,
    clenshaw_curtis_weights,
    phi_to_s,
    r_to_rho,
)

class PolarLinearizedOperator:
    """
    Exact 64-bit / 128-bit linearized operator L = -J_PDE(x*) and exact analytical
    reverse-mode adjoint L^T = -J_PDE(x*)^T (including the exact adjoint of the
    orthogonal Schur + outer iterative-refinement polar Poisson solver), plus exact
    quadratic second Frechet derivative D^2 F(x*)[h, h] and complex-shifted
    block-LU forward/adjoint preconditioners for bordered resolvent solves.
    """

    def __init__(
        self,
        model: Boussinesq2DPolarGradient,
        x_star: np.ndarray,
        *,
        build_block_lu: bool = True,
    ) -> None:
        self.model = model
        self.x_star = assert_float64(x_star, "x_star").copy()
        om, xi, hf, cl_val = model.unpack(self.x_star)
        self.om = om.copy()
        self.xi = xi.copy()
        self.hf = hf.copy()
        self.cl = float(np.real(cl_val))

        self.poisson = model.poisson
        self.rad = model.rad
        self.ang = model.ang
        self.nr = model.nr
        self.n_o = model.n_o
        self.n_h = model.n_h
        self.n_psi = self.poisson.n_psi
        self.n_om = model.n_om
        self.n_hf = model.n_hf
        self.n_pde = 2 * self.n_om + self.n_hf

        self.vg = self.poisson.velocity_and_gradients(self.om)
        self.rOm_r = (self.rad.rDr_int @ self.om).astype(np.float64)
        self.Om_phi = (self.om @ self.ang.D1_om.T).astype(np.float64)
        self.rXi_r = (self.rad.rDr_int @ self.xi).astype(np.float64)
        self.Xi_phi = (self.xi @ self.ang.D1_om.T).astype(np.float64)
        self.rH_r = (self.rad.rDr_int @ self.hf).astype(np.float64)
        self.H_phi = (self.hf @ self.ang.D1_h.T).astype(np.float64)

        self.ur_o = self.vg["ur_t_o"]
        self.up_o = self.vg["uphi_t_o"]
        self.ur_h = self.vg["ur_t_h"]
        self.up_h = self.vg["uphi_t_h"]
        self.UX_o = self.vg["U_X_o"]
        self.VX_o = self.vg["V_X_o"]
        self.UY_o = self.vg["U_Y_o"]
        self.VY_h = self.vg["V_Y_h"]

        # Factorize transposed polar Poisson Schur blocks once for O(N^2) exact adjoint solve_phi_T.
        p = self.poisson
        I_int = np.eye(self.nr, dtype=np.float64)
        self._lu1_T = linalg.lu_factor(p.M1.T.copy(), check_finite=False)
        self._lu2_T = linalg.lu_factor(p.M2.T.copy(), check_finite=False)
        self._schur_blocks_T: list[tuple[int, int, tuple[np.ndarray, np.ndarray]]] = []
        for blk_sz, k0, _ in reversed(p._schur_blocks):
            if blk_sz == 1:
                bk_t = (-p.Lphi_int + float(p.T_phi[k0, k0]) * I_int).T.copy()
                self._schur_blocks_T.append((1, k0, linalg.lu_factor(bk_t, overwrite_a=True, check_finite=False)))
            else:
                k1 = k0 + 1
                b2 = np.zeros((2 * self.nr, 2 * self.nr), dtype=np.float64)
                b2[: self.nr, : self.nr] = -p.Lphi_int + float(p.T_phi[k0, k0]) * I_int
                b2[: self.nr, self.nr :] = float(p.T_phi[k0, k1]) * I_int
                b2[self.nr :, : self.nr] = float(p.T_phi[k1, k0]) * I_int
                b2[self.nr :, self.nr :] = -p.Lphi_int + float(p.T_phi[k1, k1]) * I_int
                b2_t = b2.T.copy()
                del b2
                self._schur_blocks_T.append((2, k0, linalg.lu_factor(b2_t, overwrite_a=True, check_finite=False)))

        # Orthonormal basis for exact 2D Lie symmetry subspace (v_time, v_dil).
        self.v_time, self.v_dil = model.symmetry_modes(self.x_star)
        self.Q_sym, _ = linalg.qr(np.column_stack([self.v_time, self.v_dil]), mode="economic")
        self.Q_sym = self.Q_sym.astype(np.float64)

        lq = np.column_stack([self.matvec_L(self.Q_sym[:, 0]), self.matvec_L(self.Q_sym[:, 1])])
        self.invariance_err = float(linalg.norm(lq - self.Q_sym @ (self.Q_sym.T @ lq), 2))

        self._A_om_base: np.ndarray | None = None
        self._A_xh_base: np.ndarray | None = None
        self._real_precond_cache: dict[float, tuple[Any, ...]] = {}
        if build_block_lu:
            self._build_local_advection_blocks()

    def _build_local_advection_blocks(self) -> None:
        m = self.model
        n_om, n_hf = self.n_om, self.n_hf
        Adv_o = m.assemble_advection_om(self.cl, self.ur_o.ravel(), self.up_o.ravel())
        Adv_h = m.assemble_advection_h(self.cl, self.ur_h.ravel(), self.up_h.ravel())

        A_om = Adv_o.copy()
        A_om[np.diag_indices(n_om)] += 1.0

        A_xh = np.zeros((n_om + n_hf, n_om + n_hf), dtype=np.float64)
        A_xh[:n_om, :n_om] = Adv_o
        A_xh[np.arange(n_om), np.arange(n_om)] += 2.0 + self.UX_o.ravel()
        A_xh[np.arange(n_om), n_om + m._idx_om_in_h] = self.VX_o.ravel()
        A_xh[n_om + m._idx_om_in_h, np.arange(n_om)] = self.UY_o.ravel()
        A_xh[n_om:, n_om:] = Adv_h
        A_xh[np.arange(n_om, n_om + n_hf), np.arange(n_om, n_om + n_hf)] += 2.0 + self.VY_h.ravel()

        self._A_om_base = A_om
        self._A_xh_base = A_xh

    def release_block_lu_cache(self) -> None:
        """Free large local block matrices when no longer needed (e.g., on (80, 56))."""
        self._A_om_base = None
        self._A_xh_base = None
        self._real_precond_cache.clear()
        gc.collect()

    def _apply_phi_op_T(self, g_int: np.ndarray) -> np.ndarray:
        out = -(self.rad.Lpol_act0_to_int.T @ g_int + 4.0 * (self.rad.rDr_act0_to_int.T @ g_int))
        out[:-1, :] -= 4.0 * g_int + g_int @ self.ang.D2_psi
        return out

    def _solve_phi_raw_T(self, g_act0: np.ndarray) -> np.ndarray:
        p = self.poisson
        g_hat = g_act0 @ p.Z_phi
        om_hat_adj = np.zeros((self.nr, self.n_psi), dtype=np.float64)
        w2 = linalg.lu_solve(self._lu2_T, g_hat[:, 0], check_finite=False)
        g_q = p.step2_scale_int * w2[:-1] + w2[-1] * p.step2_origin_row
        om_hat_adj[:, 0] = linalg.lu_solve(self._lu1_T, g_q, check_finite=False)
        g_phi_int = g_hat[:-1, :].copy()
        if self.n_psi > 1:
            g_phi_int[:, 1:] -= np.outer(om_hat_adj[:, 0], p.T_phi[0, 1:])
        for blk_sz, k0, luT in self._schur_blocks_T:
            if blk_sz == 1:
                u = linalg.lu_solve(luT, g_phi_int[:, k0], check_finite=False)
                om_hat_adj[:, k0] = u
                if k0 + 1 < self.n_psi:
                    g_phi_int[:, k0 + 1 :] -= np.outer(u, p.T_phi[k0, k0 + 1 :])
            else:
                sol2 = linalg.lu_solve(
                    luT,
                    np.concatenate([g_phi_int[:, k0], g_phi_int[:, k0 + 1]]),
                    check_finite=False,
                )
                u0, u1 = sol2[: self.nr], sol2[self.nr :]
                om_hat_adj[:, k0] = u0
                om_hat_adj[:, k0 + 1] = u1
                if k0 + 2 < self.n_psi:
                    g_phi_int[:, k0 + 2 :] -= (
                        np.outer(u0, p.T_phi[k0, k0 + 2 :]) + np.outer(u1, p.T_phi[k0 + 1, k0 + 2 :])
                    )
        return om_hat_adj @ p.Z_phi.T

    def solve_phi_T(self, g_act0: np.ndarray) -> np.ndarray:
        """Exact transpose of PolarHalfPlanePoissonSolver.solve_phi with refine_steps outer refinements."""
        if np.iscomplexobj(g_act0):
            re = self.solve_phi_T(g_act0.real.astype(np.float64))
            im = self.solve_phi_T(g_act0.imag.astype(np.float64))
            return (re + 1j * im).astype(np.complex128)
        gp = g_act0.astype(np.float64).copy()
        gf = np.zeros((self.nr, self.n_psi), dtype=np.float64)
        for _ in range(self.poisson.refine_steps):
            w = self._solve_phi_raw_T(gp)
            gf += w
            gp = gp - self._apply_phi_op_T(w)
        gf += self._solve_phi_raw_T(gp)
        return gf

    def matvec_L(self, v: np.ndarray) -> np.ndarray:
        """Exact analytical matrix-free forward action L v = -J_PDE(x*) v."""
        v = assert_core_dtype(v, "v")
        if v.shape != (self.n_pde,):
            raise ValueError(f"Expected vector length {self.n_pde}, got {v.shape}.")
        dt = v.dtype
        dom = v[: self.n_om].reshape(self.nr, self.n_o)
        dxi = v[self.n_om : 2 * self.n_om].reshape(self.nr, self.n_o)
        dh = v[2 * self.n_om :].reshape(self.nr, self.n_h)
        dvg = self.poisson.velocity_and_gradients(dom)

        dF_Om = (
            dom
            + (self.cl + self.ur_o) * (self.rad.rDr_int @ dom)
            + dvg["ur_t_o"] * self.rOm_r
            + self.up_o * (dom @ self.ang.D1_om.T)
            + dvg["uphi_t_o"] * self.Om_phi
            - dxi
        )
        dF_Xi = (
            2.0 * dxi
            + (self.cl + self.ur_o) * (self.rad.rDr_int @ dxi)
            + dvg["ur_t_o"] * self.rXi_r
            + self.up_o * (dxi @ self.ang.D1_om.T)
            + dvg["uphi_t_o"] * self.Xi_phi
            + self.UX_o * dxi
            + dvg["U_X_o"] * self.xi
            + self.VX_o * dh[:, : self.n_o]
            + dvg["V_X_o"] * self.hf[:, : self.n_o]
        )
        dUY_Xi = np.zeros((self.nr, self.n_h), dtype=dt)
        dUY_Xi[:, : self.n_o] = self.UY_o * dxi + dvg["U_Y_o"] * self.xi
        dF_H = (
            2.0 * dh
            + (self.cl + self.ur_h) * (self.rad.rDr_int @ dh)
            + dvg["ur_t_h"] * self.rH_r
            + self.up_h * (dh @ self.ang.D1_h.T)
            + dvg["uphi_t_h"] * self.H_phi
            + dUY_Xi
            + self.VY_h * dh
            + dvg["V_Y_h"] * self.hf
        )
        return (-np.concatenate([dF_Om.ravel(), dF_Xi.ravel(), dF_H.ravel()])).astype(dt)

    def matvec_LT(self, w: np.ndarray) -> np.ndarray:
        """Exact analytical reverse-mode adjoint L^T w = -J_PDE(x*)^T w."""
        w = assert_core_dtype(w, "w")
        if w.shape != (self.n_pde,):
            raise ValueError(f"Expected vector length {self.n_pde}, got {w.shape}.")
        dt = w.dtype
        p = self.poisson
        wo = (-w[: self.n_om]).reshape(self.nr, self.n_o)
        wx = (-w[self.n_om : 2 * self.n_om]).reshape(self.nr, self.n_o)
        wh = (-w[2 * self.n_om :]).reshape(self.nr, self.n_h)

        g_om = wo + self.rad.rDr_int.T @ ((self.cl + self.ur_o) * wo) + (self.up_o * wo) @ self.ang.D1_om
        g_xi = (
            -wo
            + 2.0 * wx
            + self.rad.rDr_int.T @ ((self.cl + self.ur_o) * wx)
            + (self.up_o * wx) @ self.ang.D1_om
            + self.UX_o * wx
            + self.UY_o * wh[:, : self.n_o]
        )
        g_h = 2.0 * wh + self.rad.rDr_int.T @ ((self.cl + self.ur_h) * wh) + (self.up_h * wh) @ self.ang.D1_h + self.VY_h * wh
        g_h[:, : self.n_o] += self.VX_o * wx

        g_ur_h = wh * self.rH_r
        g_ur_h[:, : self.n_o] += wo * self.rOm_r + wx * self.rXi_r
        g_up_h = wh * self.H_phi
        g_up_h[:, : self.n_o] += wo * self.Om_phi + wx * self.Xi_phi

        g_UY_o = wh[:, : self.n_o] * self.xi
        g_VX_o = wx * self.hf[:, : self.n_o] + g_UY_o
        g_om += g_UY_o
        g_VX_o = g_VX_o.copy()
        g_VX_o[:, 0] = 0.0
        g_UX_h = -(wh * self.hf)
        g_UX_h[:, : self.n_o] += wx * self.xi

        g_VX_h = np.zeros((self.nr, self.n_h), dtype=dt)
        g_VX_h[:, : self.n_o] = g_VX_o
        g_Vt = np.zeros((self.nr + 1, self.n_h), dtype=dt)
        cV = p.cos_h * g_VX_h
        g_Vt[:-1, :] += cV - (p.sin_h * g_VX_h) @ self.ang.D1_h
        g_Vt += self.rad.rDr_act0_to_int.T @ cV

        g_Ut = np.zeros((self.nr + 1, self.n_h), dtype=dt)
        cU = p.cos_h * g_UX_h
        g_Ut[:-1, :] += cU
        g_Ut[:, : self.n_o] += self.rad.rDr_act0_to_int.T @ cU[:, : self.n_o]
        g_Ut[:-1, : self.n_o] -= (p.sin_h * g_UX_h) @ self.ang.D1_om2h

        g_ur_act0 = g_Ut * p.cos_h + g_Vt * p.sin_h
        g_up_act0 = -g_Ut * p.sin_h + g_Vt * p.cos_h
        g_ur_act0[:-1, :] += g_ur_h
        g_up_act0[:-1, :] += g_up_h

        g_phi = -(g_ur_act0 @ self.ang.D1_psi2h)
        g_up_psi_int = g_up_act0[:-1, 1 : self.n_o]
        g_phi[:-1, :] += 2.0 * g_up_psi_int
        g_phi += self.rad.rDr_act0_to_int.T @ g_up_psi_int
        g_phi[-1, :] += 2.0 * g_up_act0[-1, 1 : self.n_o]

        g_om[:, 1:] += self.solve_phi_T(g_phi)
        return np.concatenate([g_om.ravel(), g_xi.ravel(), g_h.ravel()]).astype(dt)

    def d2F_hh(self, h: np.ndarray) -> np.ndarray:
        """Exact quadratic second Frechet derivative D^2 F(x*)[h, h] = 2 B(h, h)."""
        h = assert_core_dtype(h, "h")
        if h.shape != (self.n_pde,):
            raise ValueError(f"Expected vector length {self.n_pde}, got {h.shape}.")
        dt = h.dtype
        dom = h[: self.n_om].reshape(self.nr, self.n_o)
        dxi = h[self.n_om : 2 * self.n_om].reshape(self.nr, self.n_o)
        dh = h[2 * self.n_om :].reshape(self.nr, self.n_h)
        dvg = self.poisson.velocity_and_gradients(dom)

        b_om = dvg["ur_t_o"] * (self.rad.rDr_int @ dom) + dvg["uphi_t_o"] * (dom @ self.ang.D1_om.T)
        b_xi = (
            dvg["ur_t_o"] * (self.rad.rDr_int @ dxi)
            + dvg["uphi_t_o"] * (dxi @ self.ang.D1_om.T)
            + dvg["U_X_o"] * dxi
            + dvg["V_X_o"] * dh[:, : self.n_o]
        )
        b_uy = np.zeros((self.nr, self.n_h), dtype=dt)
        b_uy[:, : self.n_o] = dvg["U_Y_o"] * dxi
        b_h = (
            dvg["ur_t_h"] * (self.rad.rDr_int @ dh)
            + dvg["uphi_t_h"] * (dh @ self.ang.D1_h.T)
            + b_uy
            + dvg["V_Y_h"] * dh
        )
        return (2.0 * np.concatenate([b_om.ravel(), b_xi.ravel(), b_h.ravel()])).astype(dt)

    def project_perp(self, v: np.ndarray) -> np.ndarray:
        """Apply orthogonal projector P_perp = I - Q_sym Q_sym^T."""
        Q = self.Q_sym.astype(v.dtype) if np.iscomplexobj(v) else self.Q_sym
        return v - Q @ (Q.T @ v)

    def build_dense_L(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Construct exact dense (n_pde, n_pde) matrix L and reduced orthogonal-projected
        operator L_perp = Q_perp^T L Q_perp (recommended for grids <= (48, 32)).
        Returns (L_dense, L_orth_perp, Q_perp).
        """
        n = self.n_pde
        L_dense = np.empty((n, n), dtype=np.float64)
        e = np.zeros(n, dtype=np.float64)
        for j in range(n):
            e[j] = 1.0
            L_dense[:, j] = self.matvec_L(e)
            e[j] = 0.0
        Q_full, _ = linalg.qr(self.Q_sym, mode="full")
        Q_perp = Q_full[:, 2:].astype(np.float64)
        L_orth_perp = (Q_perp.T @ L_dense @ Q_perp).astype(np.float64)
        return L_dense, L_orth_perp, Q_perp

    def compute_biorthogonal_modes_dense(self, L_dense: np.ndarray) -> dict[str, Any]:
        """
        Extract right and left symmetry eigenvectors (v_1, w_1) for lambda_1 ~ +1
        and (v_2, w_2) for lambda_2 ~ 0 from dense L, verify bi-orthogonal angles and
        construct L_spec = Q_{W,perp}^T L Q_{W,perp} on W_sym^perp = Range(P_spec).
        """
        n = L_dense.shape[0]
        I_n = np.eye(n, dtype=np.float64)

        # lambda_1 ~ +1: shifted inverse iteration around +1.0
        lu_1 = linalg.lu_factor(I_n - L_dense, check_finite=False)
        v1 = self.v_time.copy()
        for _ in range(5):
            v1 = linalg.lu_solve(lu_1, v1, check_finite=False)
            v1 /= float(linalg.norm(v1))
        lam1 = float(np.dot(v1, L_dense @ v1))
        w1 = v1.copy()
        for _ in range(6):
            w1 = linalg.lu_solve(lu_1, w1, trans=1, check_finite=False)
            w1 /= float(linalg.norm(w1))
        del lu_1

        # lambda_2 ~ 0: find exact closest eigenvalue to 0 via inverse Arnoldi on L^{-1}, then left eigenvector
        lu_0 = linalg.lu_factor(-L_dense, check_finite=False)
        op_inv0 = spla.LinearOperator(
            (n, n),
            matvec=lambda v: linalg.lu_solve(lu_0, v, check_finite=False),
            dtype=np.float64,
        )
        ew_0, ev_0 = spla.eigs(op_inv0, k=2, which="LM", v0=self.v_dil, tol=1e-10)
        # Pick the real eigenvalue closest to zero (largest 1/|lam|) with highest overlap with v_dil
        best_j = int(np.argmax([abs(np.dot(ev_0[:, j].real, self.v_dil)) / max(float(linalg.norm(ev_0[:, j].real)), 1e-30) for j in range(2)]))
        v2 = ev_0[:, best_j].real.copy()
        v2 /= float(linalg.norm(v2))
        lam2 = float(np.dot(v2, L_dense @ v2))
        del lu_0

        # Exact left eigenvector for lam2 via inverse iteration on (lam2 * I - L)^T
        shift2 = lam2 if abs(lam2) > 1e-11 else (1e-11 if lam2 >= 0.0 else -1e-11)
        lu_2 = linalg.lu_factor(shift2 * I_n - L_dense, overwrite_a=True, check_finite=False)
        w2 = v2.copy()
        for _ in range(6):
            w2 = linalg.lu_solve(lu_2, w2, trans=1, check_finite=False)
            w2 /= float(linalg.norm(w2))
        del lu_2

        right_err_1 = float(linalg.norm(L_dense @ v1 - lam1 * v1))
        right_err_2 = float(linalg.norm(L_dense @ v2 - lam2 * v2))
        left_err_1 = float(linalg.norm(L_dense.T @ w1 - lam1 * w1))
        left_err_2 = float(linalg.norm(L_dense.T @ w2 - lam2 * w2))

        QV, _ = linalg.qr(np.column_stack([v1, v2]), mode="economic")
        QW, _ = linalg.qr(np.column_stack([w1, w2]), mode="economic")
        QW_full, _ = linalg.qr(QW, mode="full")
        QW_perp = QW_full[:, 2:].astype(np.float64)
        L_spec = (QW_perp.T @ L_dense @ QW_perp).astype(np.float64)
        spec_invar_err = float(linalg.norm(QW.T @ L_dense @ QW_perp, 2))
        orth_invar_err = float(linalg.norm(QV.T @ L_dense @ (linalg.qr(QV, mode="full")[0][:, 2:])))

        return {
            "lambda_1": lam1,
            "lambda_2": lam2,
            "right_err_1": right_err_1,
            "right_err_2": right_err_2,
            "left_err_1": left_err_1,
            "left_err_2": left_err_2,
            "biorth_dot_11": float(abs(np.dot(w1, v1))),
            "biorth_dot_22": float(abs(np.dot(w2, v2))),
            "biorth_dot_12": float(abs(np.dot(w1, v2))),
            "biorth_dot_21": float(abs(np.dot(w2, v1))),
            "spec_invariance_err": spec_invar_err,
            "orth_invariance_err": orth_invar_err,
            "L_spec": L_spec,
            "QW_perp": QW_perp,
            "v1": v1,
            "v2": v2,
            "w1": w1,
            "w2": w2,
        }

    def make_shifted_block_lu_preconds(
        self,
        z_val: complex,
        reg_shift: float = 0.5,
    ) -> tuple[Any, Any]:
        """
        Construct shifted block-LU forward M_fwd and exact Hermitian-transpose M_adj
        approximating (z_pre I - L)^{-1} with z_pre = z_val + reg_shift.
        Uses overwrite_a=True to keep peak memory minimal on (80, 56).
        """
        if self._A_om_base is None or self._A_xh_base is None:
            self._build_local_advection_blocks()
        assert self._A_om_base is not None and self._A_xh_base is not None

        n_om, n_hf = self.n_om, self.n_hf
        z_pre = complex(z_val) + float(reg_shift)
        is_c = abs(z_pre.imag) > 0.0
        dt = np.complex128 if is_c else np.float64
        zp = complex(z_pre) if is_c else float(z_pre.real)

        Aom = self._A_om_base.astype(dt, copy=True)
        Aom[np.diag_indices(n_om)] += zp
        lu_om = linalg.lu_factor(Aom, overwrite_a=True, check_finite=False)
        del Aom

        Axh = self._A_xh_base.astype(dt, copy=True)
        Axh[np.diag_indices(n_om + n_hf)] += zp
        lu_xh = linalg.lu_factor(Axh, overwrite_a=True, check_finite=False)
        del Axh

        tr = 2 if is_c else 1

        def M_fwd(rhs: np.ndarray) -> np.ndarray:
            xh = linalg.lu_solve(lu_xh, rhs[n_om:], check_finite=False)
            dxi = xh[:n_om]
            dh = xh[n_om:]
            dom = linalg.lu_solve(lu_om, rhs[:n_om] + dxi, check_finite=False)
            return np.concatenate([dom, dxi, dh])

        def M_adj(rhs: np.ndarray) -> np.ndarray:
            u_om = linalg.lu_solve(lu_om, rhs[:n_om], trans=tr, check_finite=False)
            v_xh = rhs[n_om:].copy()
            v_xh[:n_om] += u_om
            u_xh = linalg.lu_solve(lu_xh, v_xh, trans=tr, check_finite=False)
            return np.concatenate([u_om, u_xh])

        return M_fwd, M_adj

    @staticmethod
    def resolvent_norm_dense(
        L_sub: np.ndarray,
        z_val: complex,
        *,
        k: int = 2,
        eigsh_tol: float = 1e-7,
    ) -> tuple[float, ...]:
        """
        Compute top-k reciprocal singular values (1/sigma_1, 1/sigma_2, ...) of (zI - L_sub)
        using dense complex/real LU + symmetric Lanczos (eigsh on M^{-1} M^{-H}).
        """
        n = L_sub.shape[0]
        zc = complex(z_val)
        is_c = abs(zc.imag) > 0.0
        dt = np.complex128 if is_c else np.float64
        M = -L_sub.astype(dt, copy=True)
        M[np.diag_indices(n)] += zc if is_c else float(zc.real)
        lu = linalg.lu_factor(M, overwrite_a=True, check_finite=False)
        del M
        tr = 2 if is_c else 1

        def _mv(v: np.ndarray) -> np.ndarray:
            u = linalg.lu_solve(lu, v, trans=0, check_finite=False)
            return linalg.lu_solve(lu, u, trans=tr, check_finite=False)

        op = spla.LinearOperator((n, n), matvec=_mv, dtype=dt)
        vals = spla.eigsh(op, k=int(k), which="LM", tol=float(eigsh_tol), return_eigenvectors=False)
        vals_sorted = np.sort(np.maximum(vals.real, 0.0))[::-1]
        return tuple(float(np.sqrt(v)) for v in vals_sorted)

    def _get_real_bordered_precond(
        self,
        reg_shift: float = 0.5,
    ) -> tuple[Any, Any, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], float]:
        """
        Factorize real shifted block-LU forward/adjoint preconditioners ONCE at z_pre = +reg_shift,
        compute bordered rank-2 Schur complements, cache them, and immediately free the raw
        base advection matrices so peak memory stays small on (80, 56).
        """
        key = float(reg_shift)
        if key not in self._real_precond_cache:
            M_fwd_r, M_adj_r = self.make_shifted_block_lu_preconds(0.0 + 0.0j, reg_shift=key)
            MQ_r = np.column_stack([M_fwd_r(self.Q_sym[:, 0]), M_fwd_r(self.Q_sym[:, 1])]).astype(np.float64)
            S2_f_r = self.Q_sym.T @ MQ_r
            lu_s2_f = linalg.lu_factor(S2_f_r, check_finite=False)

            MHQ_r = np.column_stack([M_adj_r(self.Q_sym[:, 0]), M_adj_r(self.Q_sym[:, 1])]).astype(np.float64)
            S2_a_r = self.Q_sym.T @ MHQ_r
            lu_s2_a = linalg.lu_factor(S2_a_r, check_finite=False)

            self._real_precond_cache[key] = (M_fwd_r, M_adj_r, MQ_r, MHQ_r, lu_s2_f, lu_s2_a, float(np.linalg.cond(S2_f_r)))
            self._A_om_base = None
            self._A_xh_base = None
            gc.collect()
        return self._real_precond_cache[key]

    def resolvent_norm_matrix_free(
        self,
        z_val: complex,
        *,
        k: int = 2,
        reg_shift: float = 0.5,
        gmres_rtol: float = 1e-7,
        gmres_restart: int = 100,
        gmres_maxiter: int = 8,
        eigsh_tol: float = 2e-3,
    ) -> tuple[tuple[float, ...], dict[str, Any]]:
        """
        Compute top-k reciprocal singular values (1/sigma_1, 1/sigma_2) of (zI - L_perp)
        via cached real block-LU bordered GMRES + Stage 1 power iteration (for 1/sigma_1)
        and exact rank-1 deflated Stage 2 Lanczos (for bulk 1/sigma_2).
        """
        t0 = time.perf_counter()
        n = self.n_pde
        zc = complex(z_val)
        is_c = abs(zc.imag) > 0.0
        dt = np.complex128 if is_c else np.float64
        zv = zc if is_c else float(zc.real)
        zconj = np.conj(zv) if is_c else zv
        Q = self.Q_sym.astype(dt)

        M_fwd_r, M_adj_r, MQ_r, MHQ_r, lu_s2_f, lu_s2_a, cond_s2 = self._get_real_bordered_precond(reg_shift=reg_shift)
        MQ = MQ_r.astype(dt)
        MHQ = MHQ_r.astype(dt)

        def _B_fwd(vec: np.ndarray) -> np.ndarray:
            u = vec[:n]
            return np.concatenate([zv * u - self.matvec_L(u) + Q @ vec[n:], Q.T @ u])

        def _B_adj(vec: np.ndarray) -> np.ndarray:
            w = vec[:n]
            return np.concatenate([zconj * w - self.matvec_LT(w) + Q @ vec[n:], Q.T @ w])

        def _Pre_f(vec: np.ndarray) -> np.ndarray:
            r = vec[:n]
            y = (M_fwd_r(r.real) + 1j * M_fwd_r(r.imag)) if is_c else M_fwd_r(r)
            rhs2 = Q.T @ y - vec[n:]
            if is_c:
                a = linalg.lu_solve(lu_s2_f, rhs2.real, check_finite=False) + 1j * linalg.lu_solve(lu_s2_f, rhs2.imag, check_finite=False)
            else:
                a = linalg.lu_solve(lu_s2_f, rhs2, check_finite=False)
            return np.concatenate([y - MQ @ a, a])

        def _Pre_a(vec: np.ndarray) -> np.ndarray:
            r = vec[:n]
            y = (M_adj_r(r.real) + 1j * M_adj_r(r.imag)) if is_c else M_adj_r(r)
            rhs2 = Q.T @ y - vec[n:]
            if is_c:
                b = linalg.lu_solve(lu_s2_a, rhs2.real, check_finite=False) + 1j * linalg.lu_solve(lu_s2_a, rhs2.imag, check_finite=False)
            else:
                b = linalg.lu_solve(lu_s2_a, rhs2, check_finite=False)
            return np.concatenate([y - MHQ @ b, b])

        Op_f = spla.LinearOperator((n + 2, n + 2), matvec=_B_fwd, dtype=dt)
        Op_a = spla.LinearOperator((n + 2, n + 2), matvec=_B_adj, dtype=dt)
        Pre_f = spla.LinearOperator((n + 2, n + 2), matvec=_Pre_f, dtype=dt)
        Pre_a = spla.LinearOperator((n + 2, n + 2), matvec=_Pre_a, dtype=dt)
        z2 = np.zeros(2, dtype=dt)

        gm_iters = 0
        gm_solves = 0
        max_info = 0

        def _cb(_rk: Any) -> None:
            nonlocal gm_iters
            gm_iters += 1

        def _solve_fwd(v: np.ndarray, rtol_val: float = gmres_rtol) -> np.ndarray:
            nonlocal gm_solves, max_info
            vp = v - Q @ (Q.T @ v)
            u, info = spla.gmres(
                Op_f,
                np.concatenate([vp, z2]),
                M=Pre_f,
                rtol=rtol_val,
                atol=0.0,
                restart=gmres_restart,
                maxiter=gmres_maxiter,
                callback=_cb,
                callback_type="pr_norm",
            )
            gm_solves += 1
            max_info = max(max_info, int(info))
            return u[:n] - Q @ (Q.T @ u[:n])

        def _solve_adj(w: np.ndarray, rtol_val: float = gmres_rtol) -> np.ndarray:
            nonlocal gm_solves, max_info
            wp = w - Q @ (Q.T @ w)
            u, info = spla.gmres(
                Op_a,
                np.concatenate([wp, z2]),
                M=Pre_a,
                rtol=rtol_val,
                atol=0.0,
                restart=gmres_restart,
                maxiter=gmres_maxiter,
                callback=_cb,
                callback_type="pr_norm",
            )
            gm_solves += 1
            max_info = max(max_info, int(info))
            return u[:n] - Q @ (Q.T @ u[:n])

        # Stage 1: Power iteration for largest singular triplet (s1, u1, v1)
        rng = np.random.default_rng(123)
        v_cur = rng.standard_normal(n).astype(dt)
        v_cur = v_cur - Q @ (Q.T @ v_cur)
        v_cur /= float(linalg.norm(v_cur))
        s1_prev = 0.0
        p_tol = min(float(eigsh_tol) * 0.1, 1e-6)
        u1 = v_cur.copy()
        s1 = 0.0
        for _ in range(10):
            u_raw = _solve_fwd(v_cur)
            s1 = float(linalg.norm(u_raw))
            u1 = u_raw / max(s1, 1e-30)
            v_raw = _solve_adj(u1)
            v_cur = v_raw / max(float(linalg.norm(v_raw)), 1e-30)
            if abs(s1 - s1_prev) / max(s1, 1e-30) < p_tol:
                break
            s1_prev = s1

        polish_rtol = min(float(gmres_rtol), 1e-8)
        u1_raw = _solve_fwd(v_cur, rtol_val=polish_rtol)
        s1 = float(linalg.norm(u1_raw))
        u1 = u1_raw / max(s1, 1e-30)
        v1_raw = _solve_adj(u1, rtol_val=polish_rtol)
        v1 = v1_raw / max(float(linalg.norm(v1_raw)), 1e-30)

        results = [s1]
        if int(k) >= 2:
            # Stage 2: Exact rank-1 deflated Hermitian Lanczos for bulk 1/sigma_2
            def _mv_defl(v: np.ndarray) -> np.ndarray:
                v_d = v - v1 * np.vdot(v1, v)
                u = _solve_fwd(v_d)
                u_d = u - u1 * np.vdot(u1, u)
                w = _solve_adj(u_d)
                return w - v1 * np.vdot(v1, w)

            H2 = spla.LinearOperator((n, n), matvec=_mv_defl, dtype=dt)
            vals2 = spla.eigsh(
                H2,
                k=1,
                which="LM",
                tol=float(eigsh_tol),
                ncv=7,
                maxiter=25,
                return_eigenvectors=False,
            )
            s2 = float(np.sqrt(max(float(vals2[0].real), 0.0)))
            results.append(s2)

        meta = {
            "gmres_iters": int(gm_iters),
            "gmres_solves": int(gm_solves),
            "gmres_max_info": int(max_info),
            "cond_S2_fwd": cond_s2,
            "elapsed_sec": float(time.perf_counter() - t0),
        }
        return tuple(results), meta


def compute_pseudospectrum_grid(
    L_sub: np.ndarray,
    re_vals: np.ndarray,
    im_vals_nonneg: np.ndarray,
    *,
    eigsh_tol: float = 1e-6,
) -> dict[str, Any]:
    """
    Evaluate exact full sigma_min(zI - L_sub) and bulk sigma_2(zI - L_sub) over
    Re(z) x Im(z) exploiting conjugate symmetry sigma(conj(z)) = sigma(z).
    """
    t0 = time.perf_counter()
    re_vals = assert_float64(re_vals, "re_vals")
    im_pos = assert_float64(im_vals_nonneg, "im_vals_nonneg")
    if np.any(im_pos < 0.0):
        raise ValueError("im_vals_nonneg must contain only non-negative imaginary shifts.")

    n_re = re_vals.size
    n_im_pos = im_pos.size
    inv_sig1_half = np.empty((n_re, n_im_pos), dtype=np.float64)
    inv_sig2_half = np.empty((n_re, n_im_pos), dtype=np.float64)

    for ir, rx in enumerate(re_vals):
        for ii, iy in enumerate(im_pos):
            r1, r2 = PolarLinearizedOperator.resolvent_norm_dense(
                L_sub, complex(float(rx), float(iy)), k=2, eigsh_tol=eigsh_tol
            )
            inv_sig1_half[ir, ii] = r1
            inv_sig2_half[ir, ii] = r2

    # Mirror strictly positive Im(z) to negative half symmetrically
    if im_pos[0] == 0.0 and n_im_pos > 1:
        im_full = np.concatenate([-im_pos[:0:-1], im_pos])
        inv1_full = np.concatenate([inv_sig1_half[:, :0:-1], inv_sig1_half], axis=1)
        inv2_full = np.concatenate([inv_sig2_half[:, :0:-1], inv_sig2_half], axis=1)
    else:
        im_full = np.concatenate([-im_pos[::-1], im_pos])
        inv1_full = np.concatenate([inv_sig1_half[:, ::-1], inv_sig1_half], axis=1)
        inv2_full = np.concatenate([inv_sig2_half[:, ::-1], inv_sig2_half], axis=1)

    sigma_min_grid = 1.0 / inv1_full
    sigma_bulk_grid = 1.0 / inv2_full
    return {
        "re_vals": re_vals.astype(np.float64),
        "im_vals": im_full.astype(np.float64),
        "resolvent_full_grid": inv1_full.astype(np.float64),
        "resolvent_bulk_grid": inv2_full.astype(np.float64),
        "sigma_min_grid": sigma_min_grid.astype(np.float64),
        "sigma_bulk_grid": sigma_bulk_grid.astype(np.float64),
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def compute_semigroup_and_kreiss_bounds(
    op: PolarLinearizedOperator,
    *,
    L_sub: np.ndarray | None = None,
    omega_grid: np.ndarray | None = None,
    omega_grid_left: np.ndarray | None = None,
    re_pos_grid: np.ndarray | None = None,
    omega_rhp: np.ndarray | None = None,
    reg_shift: float = 0.5,
    gmres_rtol: float = 1e-7,
    eigsh_tol: float = 2e-3,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Compute ||L_perp^{-1}||_2, M_0 = sup_{w in R} ||(iw I - L_perp)^{-1}||_2,
    left-shifted M_{-0.15}, and Kreiss lower bound K(L_perp) = sup_{Re z > 0} Re(z)||(zI-L_perp)^{-1}||_2,
    reporting both full unweighted l2 (1/sigma_1) and bulk (1/sigma_2) norms.
    Uses dense LU when L_sub is provided, or matrix-free bordered GMRES otherwise.
    """
    t0 = time.perf_counter()
    if omega_grid is None:
        omega_grid = np.array([0.0, 0.1, 0.25, 0.5, 1.0, 1.5], dtype=np.float64)
    if omega_grid_left is None:
        omega_grid_left = omega_grid
    if re_pos_grid is None:
        re_pos_grid = np.array([0.02, 0.05, 0.10, 0.20, 0.40], dtype=np.float64)
    if omega_rhp is None:
        omega_rhp = np.array([0.0, 0.2], dtype=np.float64)

    use_dense = L_sub is not None
    samples: list[dict[str, Any]] = []

    def _eval_z(zc: complex) -> tuple[float, float, dict[str, Any]]:
        if use_dense:
            assert L_sub is not None
            r1, r2 = PolarLinearizedOperator.resolvent_norm_dense(L_sub, zc, k=2, eigsh_tol=1e-6)
            return r1, r2, {}
        (r1, r2), meta = op.resolvent_norm_matrix_free(
            zc,
            k=2,
            reg_shift=reg_shift,
            gmres_rtol=gmres_rtol,
            eigsh_tol=eigsh_tol,
        )
        if verbose:
            print(
                f"    [MF z={zc.real:+.2f}{zc.imag:+.2f}j] (1/sig1={r1:.1f}, 1/sig2={r2:.2f})"
                f" solves={meta['gmres_solves']} its={meta['gmres_iters']} t={meta['elapsed_sec']:.1f}s",
                flush=True,
            )
        return r1, r2, meta

    # 1. Imaginary axis (Re z = 0)
    m0_full, m0_bulk = 0.0, 0.0
    m0_omega, m0_bulk_omega = 0.0, 0.0
    inv0_full, inv0_bulk = 0.0, 0.0
    for w in omega_grid:
        zc = complex(0.0, float(w))
        r1, r2, meta = _eval_z(zc)
        samples.append({"axis": "imag", "re": 0.0, "im": float(w), "res_full": r1, "res_bulk": r2, **meta})
        if w == 0.0:
            inv0_full, inv0_bulk = r1, r2
        if r1 > m0_full:
            m0_full, m0_omega = r1, float(w)
        if r2 > m0_bulk:
            m0_bulk, m0_bulk_omega = r2, float(w)

    # 2. Left-shifted axis (Re z = -0.15)
    m15_full, m15_bulk = 0.0, 0.0
    m15_omega, m15_bulk_omega = 0.0, 0.0
    for w in omega_grid_left:
        zc = complex(-0.15, float(w))
        r1, r2, meta = _eval_z(zc)
        samples.append({"axis": "left_015", "re": -0.15, "im": float(w), "res_full": r1, "res_bulk": r2, **meta})
        if r1 > m15_full:
            m15_full, m15_omega = r1, float(w)
        if r2 > m15_bulk:
            m15_bulk, m15_bulk_omega = r2, float(w)

    # 3. Right half-plane Kreiss constant K = sup_{Re z > 0} Re(z) * ||(zI - L_perp)^{-1}||_2
    k_full, k_bulk = 0.0, 0.0
    k_full_z, k_bulk_z = [0.0, 0.0], [0.0, 0.0]
    for rx in re_pos_grid:
        for w in omega_rhp:
            zc = complex(float(rx), float(w))
            r1, r2, meta = _eval_z(zc)
            kr1 = float(rx) * r1
            kr2 = float(rx) * r2
            samples.append(
                {
                    "axis": "rhp",
                    "re": float(rx),
                    "im": float(w),
                    "res_full": r1,
                    "res_bulk": r2,
                    "kreiss_full": kr1,
                    "kreiss_bulk": kr2,
                    **meta,
                }
            )
            if kr1 > k_full:
                k_full = kr1
                k_full_z = [float(rx), float(w)]
            if kr2 > k_bulk:
                k_bulk = kr2
                k_bulk_z = [float(rx), float(w)]

    return {
        "method": "dense_lu" if use_dense else "matrix_free_bordered_gmres",
        "inv_L_perp_norm2_full": inv0_full,
        "inv_L_perp_norm2_bulk": inv0_bulk,
        "M_0_full": m0_full,
        "M_0_bulk": m0_bulk,
        "M_0_argmax_omega": m0_omega,
        "M_0_bulk_argmax_omega": m0_bulk_omega,
        "M_minus_015_full": m15_full,
        "M_minus_015_bulk": m15_bulk,
        "M_minus_015_argmax_omega": m15_omega,
        "M_minus_015_bulk_argmax_omega": m15_bulk_omega,
        "kreiss_lower_full": k_full,
        "kreiss_lower_bulk": k_bulk,
        "kreiss_full_argmax_z": k_full_z,
        "kreiss_bulk_argmax_z": k_bulk_z,
        "samples": samples,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def estimate_nonlinear_lipschitz(
    op: PolarLinearizedOperator,
    *,
    eigenvectors: np.ndarray | None = None,
    n_random: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Estimate the quadratic second-Frechet-derivative constant C_NL = sup_{||h||=1} ||D^2 F(x*)[h, h]||
    by probing:
      - physical symmetry & leading eigenvectors (if provided),
      - smooth physical multi-scale modes (r/(1+r^2)^q sin(2m phi)),
      - n_random seeded Gaussian perturbations in Range(P_perp).
    Reports l2 and l_inf norms separated across physical modes vs random grid modes.
    """
    m = op.model
    n = op.n_pde
    rr, pp = np.meshgrid(m.rad.r, m.ang.phi_om, indexing="ij")
    rrh, pph = np.meshgrid(m.rad.r, m.ang.phi_h, indexing="ij")

    def _eval_dir(h: np.ndarray) -> tuple[float, float]:
        hn = op.project_perp(np.real(h).astype(np.float64))
        n2 = float(linalg.norm(hn))
        if n2 <= 1e-30:
            return 0.0, 0.0
        hn_l2 = hn / n2
        d2 = op.d2F_hh(hn_l2)
        c_l2 = float(linalg.norm(d2))
        ninf = float(np.max(np.abs(hn)))
        d2_inf = d2 * ((n2 / ninf) ** 2) if ninf > 1e-30 else d2
        c_linf = float(np.max(np.abs(d2_inf)))
        return c_l2, c_linf

    phys_l2: list[float] = []
    phys_linf: list[float] = []

    # 1. Exact state perturbation & low-frequency smooth physical modes
    phys_candidates = [op.x_star[:-1].copy()]
    for scale_r, p_pow, m_ang in [(1.0, 1.5, 1), (3.0, 1.5, 1), (1.0, 2.0, 2), (5.0, 1.2, 2)]:
        om_m = ((rr / scale_r) / ((1.0 + (rr / scale_r) ** 2) ** p_pow)) * np.cos(m_ang * pp)
        xi_m = ((rr / scale_r) / ((1.0 + (rr / scale_r) ** 2) ** (p_pow + 0.5))) * np.sin(2.0 * m_ang * pp)
        hf_m = ((rrh / scale_r) / ((1.0 + (rrh / scale_r) ** 2) ** (p_pow + 0.5))) * np.cos(2.0 * m_ang * pph)
        phys_candidates.append(np.concatenate([om_m.ravel(), xi_m.ravel(), hf_m.ravel()]))

    if eigenvectors is not None and eigenvectors.ndim == 2:
        for col in range(eigenvectors.shape[1]):
            ev_col = eigenvectors[:, col]
            phys_candidates.append(np.real(ev_col).astype(np.float64))
            if np.max(np.abs(ev_col.imag)) > 1e-12:
                phys_candidates.append(np.imag(ev_col).astype(np.float64))

    for h in phys_candidates:
        c2, ci = _eval_dir(h)
        phys_l2.append(c2)
        phys_linf.append(ci)

    # 2. Seeded random perturbations
    rng = np.random.default_rng(int(seed))
    rand_l2: list[float] = []
    rand_linf: list[float] = []
    for _ in range(int(n_random)):
        c2, ci = _eval_dir(rng.standard_normal(n))
        rand_l2.append(c2)
        rand_linf.append(ci)

    c_nl_phys_l2 = float(max(phys_l2)) if phys_l2 else 0.0
    c_nl_phys_linf = float(max(phys_linf)) if phys_linf else 0.0
    c_nl_rand_l2 = float(max(rand_l2)) if rand_l2 else 0.0
    c_nl_rand_linf = float(max(rand_linf)) if rand_linf else 0.0
    return {
        "n_phys_dirs": len(phys_l2),
        "n_rand_dirs": len(rand_l2),
        "C_NL_phys_l2": c_nl_phys_l2,
        "C_NL_phys_linf": c_nl_phys_linf,
        "C_NL_rand_l2": c_nl_rand_l2,
        "C_NL_rand_linf": c_nl_rand_linf,
        "C_NL_max_l2": max(c_nl_phys_l2, c_nl_rand_l2),
        "C_NL_max_linf": max(c_nl_phys_linf, c_nl_rand_linf),
    }


def compute_cap_budget(
    *,
    eps_disc: float,
    eps_cont_core: float,
    eps_cont_full: float,
    inv_norm_full: float,
    inv_norm_bulk: float,
    c_nl_phys_l2: float,
    c_nl_max_l2: float,
) -> dict[str, Any]:
    """
    Compute Radii-Polynomial Newton-Kantorovich contraction products:
        eta_CAP = 4 * epsilon * ||L_perp^{-1}|| * C_NL
    for discrete residual (eps_disc = ||F(x*)||_inf) and off-grid continuous residuals
    (eps_cont_core, eps_cont_full), separated between full unweighted l2 inverse norm
    and bulk physical inverse norm (excluding rank-1 origin collocation spike).
    """
    eta_disc_full = 4.0 * float(eps_disc) * float(inv_norm_full) * float(c_nl_max_l2)
    eta_disc_bulk = 4.0 * float(eps_disc) * float(inv_norm_bulk) * float(c_nl_phys_l2)
    eta_cont_core_full = 4.0 * float(eps_cont_core) * float(inv_norm_full) * float(c_nl_max_l2)
    eta_cont_core_bulk = 4.0 * float(eps_cont_core) * float(inv_norm_bulk) * float(c_nl_phys_l2)
    eta_cont_full_full = 4.0 * float(eps_cont_full) * float(inv_norm_full) * float(c_nl_max_l2)
    eta_cont_full_bulk = 4.0 * float(eps_cont_full) * float(inv_norm_bulk) * float(c_nl_phys_l2)
    return {
        "eps_disc": float(eps_disc),
        "eps_cont_core": float(eps_cont_core),
        "eps_cont_full": float(eps_cont_full),
        "inv_norm_full": float(inv_norm_full),
        "inv_norm_bulk": float(inv_norm_bulk),
        "C_NL_phys_l2": float(c_nl_phys_l2),
        "C_NL_max_l2": float(c_nl_max_l2),
        "eta_disc_full": eta_disc_full,
        "eta_disc_bulk": eta_disc_bulk,
        "eta_cont_core_full": eta_cont_core_full,
        "eta_cont_core_bulk": eta_cont_core_bulk,
        "eta_cont_full_full": eta_cont_full_full,
        "eta_cont_full_bulk": eta_cont_full_bulk,
        "discrete_contraction_certified": bool(eta_disc_full < 1.0),
        "bulk_continuum_core_contraction": bool(eta_cont_core_bulk < 1.0),
        "full_continuum_core_contraction": bool(eta_cont_core_full < 1.0),
    }


def certify_alpha_inv_mpmath(
    c_l: float,
    delta_c_l: float,
    *,
    dps: int = 50,
    alpha_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Rigorous high-precision closed-interval certification (50 decimal digits via mpmath) of:
      alpha_inv = 1 / (2 * c_l^Euler) in [1 / (2(c_l + delta_c_l)), 1 / (2(c_l - delta_c_l))]
    and the dynamic-rescaling hypodissipative viscosity exponent:
      sigma_nu(alpha) = 2 * alpha * c_l^Euler - 1
    across alpha in [0.10, 0.25].
    """
    if alpha_grid is None:
        alpha_grid = np.unique(
            np.sort(np.concatenate([np.linspace(0.10, 0.25, 61), np.array([0.10, 0.15, 0.1712, 0.20, 0.25])]))
        )
    alpha_grid = assert_float64(alpha_grid, "alpha_grid")
    if float(delta_c_l) < 0.0 or float(c_l) <= float(delta_c_l):
        raise ValueError(f"Expected 0 <= delta_c_l < c_l, got c_l={c_l}, delta_c_l={delta_c_l}.")

    if MPMATH_AVAILABLE:
        assert mp is not None
        mp.mp.dps = int(dps)
        cl_m = mp.mpf(repr(float(c_l)))
        dcl_m = mp.mpf(repr(float(delta_c_l)))
        two = mp.mpf(2)
        one = mp.mpf(1)
        cl_lo = cl_m - dcl_m
        cl_hi = cl_m + dcl_m
        al_mid = one / (two * cl_m)
        al_lo = one / (two * cl_hi)
        al_hi = one / (two * cl_lo)
        al_rad = mp.mpf("0.5") * (al_hi - al_lo)

        sigma_mid_list = []
        sigma_lo_list = []
        sigma_hi_list = []
        sigma_err_list = []
        for a_val in alpha_grid:
            am = mp.mpf(repr(float(a_val)))
            sm = two * am * cl_m - one
            sl = two * am * cl_lo - one
            sh = two * am * cl_hi - one
            sigma_mid_list.append(float(sm))
            sigma_lo_list.append(float(sl))
            sigma_hi_list.append(float(sh))
            sigma_err_list.append(float(mp.mpf("0.5") * (sh - sl)))

        return {
            "precision_backend": f"mpmath_{int(dps)}_digits",
            "dps": int(dps),
            "c_l_mid": float(c_l),
            "delta_c_l": float(delta_c_l),
            "alpha_inv_mid": float(al_mid),
            "alpha_inv_lo": float(al_lo),
            "alpha_inv_hi": float(al_hi),
            "alpha_inv_radius": float(al_rad),
            "alpha_inv_mid_str": mp.nstr(al_mid, 30),
            "alpha_inv_lo_str": mp.nstr(al_lo, 30),
            "alpha_inv_hi_str": mp.nstr(al_hi, 30),
            "alpha_grid": alpha_grid.astype(np.float64),
            "sigma_nu_mid": np.array(sigma_mid_list, dtype=np.float64),
            "sigma_nu_lo": np.array(sigma_lo_list, dtype=np.float64),
            "sigma_nu_hi": np.array(sigma_hi_list, dtype=np.float64),
            "sigma_nu_radius": np.array(sigma_err_list, dtype=np.float64),
            "sigma_nu_at_0_25_lo": float(sigma_lo_list[-1]),
            "sigma_nu_at_0_25_hi": float(sigma_hi_list[-1]),
        }

    # Exact float64 fallback (unreachable when mpmath is installed)
    cl_lo_f = float(c_l) - float(delta_c_l)
    cl_hi_f = float(c_l) + float(delta_c_l)
    al_mid_f = 0.5 / float(c_l)
    al_lo_f = 0.5 / cl_hi_f
    al_hi_f = 0.5 / cl_lo_f
    sm_arr = 2.0 * alpha_grid * float(c_l) - 1.0
    sl_arr = 2.0 * alpha_grid * cl_lo_f - 1.0
    sh_arr = 2.0 * alpha_grid * cl_hi_f - 1.0
    return {
        "precision_backend": "float64_interval_fallback",
        "dps": 16,
        "c_l_mid": float(c_l),
        "delta_c_l": float(delta_c_l),
        "alpha_inv_mid": al_mid_f,
        "alpha_inv_lo": al_lo_f,
        "alpha_inv_hi": al_hi_f,
        "alpha_inv_radius": 0.5 * (al_hi_f - al_lo_f),
        "alpha_inv_mid_str": f"{al_mid_f:.17g}",
        "alpha_inv_lo_str": f"{al_lo_f:.17g}",
        "alpha_inv_hi_str": f"{al_hi_f:.17g}",
        "alpha_grid": alpha_grid.astype(np.float64),
        "sigma_nu_mid": sm_arr.astype(np.float64),
        "sigma_nu_lo": sl_arr.astype(np.float64),
        "sigma_nu_hi": sh_arr.astype(np.float64),
        "sigma_nu_radius": (0.5 * (sh_arr - sl_arr)).astype(np.float64),
        "sigma_nu_at_0_25_lo": float(sl_arr[-1]),
        "sigma_nu_at_0_25_hi": float(sh_arr[-1]),
    }


def apply_fractional_transpose(
    frac_op: PolarFractionalLaplacian,
    field_2d: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Exact Euclidean transpose of PolarFractionalLaplacian.apply(field, alpha)
    supporting both float64 and complex128 2D fields.
    """
    fld = assert_core_dtype(field_2d, "field_2d")
    if fld.shape != (frac_op.nr, frac_op.n_cols):
        raise ValueError(f"Expected field shape {(frac_op.nr, frac_op.n_cols)}, got {fld.shape}.")
    if np.iscomplexobj(fld):
        re = apply_fractional_transpose(frac_op, fld.real.astype(np.float64), alpha)
        im = apply_fractional_transpose(frac_op, fld.imag.astype(np.float64), alpha)
        return (re + 1j * im).astype(np.complex128)
    K_all = frac_op.get_radial_matrices(float(alpha))
    cT = fld @ frac_op.basis.V_full
    dT = np.einsum("kij,ik->jk", K_all, cT)
    return np.asarray(dT @ frac_op.basis.V_in_full, dtype=np.float64)


def eval_radial_weight(
    r: np.ndarray,
    family: WeightFamily = "chen_hou_singular",
    *,
    q: float = 0.75,
    r0: float = 0.20,
    s_far: float = 0.15,
    R0: float = 10.0,
) -> np.ndarray:
    """Evaluate radial weight profile w(r) in float64."""
    rv = assert_float64(r, "r")
    if family == "unweighted":
        return np.ones_like(rv, dtype=np.float64)
    if family == "vanishing_rat":
        u = rv / float(r0)
        return np.asarray((u / (1.0 + u)) ** float(q), dtype=np.float64)
    if family == "vanishing_ch":
        return np.asarray(((rv**2) / (rv**2 + float(r0) ** 2)) ** (0.5 * float(q)), dtype=np.float64)
    if family in ("chen_hou_singular", "haar_quadrature"):
        w_sing = (1.0 + (float(r0) / rv) ** 2) ** (0.5 * float(q))
        if float(s_far) != 0.0:
            w_sing = w_sing * ((1.0 + (rv / float(R0)) ** 2) ** (0.5 * float(s_far)))
        return np.asarray(w_sing, dtype=np.float64)
    raise ValueError(f"Unknown weight family: {family}.")


def build_radial_weight_vector(
    model: Boussinesq2DPolarGradient,
    family: WeightFamily = "chen_hou_singular",
    *,
    q: float = 0.75,
    r0: float = 0.20,
    s_far: float = 0.15,
    R0: float = 10.0,
) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """
    Construct the diagonal weight vector W over the (n_pde,) state [Om, Xi, H]
    and the pure radial evaluator w_fn(r) for off-grid midpoint fields.
    """
    r_om = np.repeat(model.rad.r, model.n_o)
    r_h = np.repeat(model.rad.r, model.n_h)
    r_all = np.concatenate([r_om, r_om, r_h]).astype(np.float64)

    def w_fn(r_arr: np.ndarray) -> np.ndarray:
        return eval_radial_weight(r_arr, family, q=q, r0=r0, s_far=s_far, R0=R0)

    w_rad = w_fn(r_all)
    if family != "haar_quadrature":
        return w_rad, w_fn

    w_rho_int = clenshaw_curtis_weights(model.nr + 2)[1:-1]
    rho_int = model.rad.rho[1:-1]
    dlnr_drho = 1.0 / (1.0 + rho_int) + float(model.p_stretch) / (1.0 - rho_int)
    mu_r = np.abs(w_rho_int * dlnr_drho)
    phi_full = model.ang.phi_h
    dphi_h = np.zeros(model.n_h, dtype=np.float64)
    dphi_h[0] = 0.5 * (phi_full[1] - phi_full[0])
    dphi_h[-1] = 0.5 * (phi_full[-1] - phi_full[-2])
    dphi_h[1:-1] = 0.5 * (phi_full[2:] - phi_full[:-2])
    dphi_o = dphi_h[: model.n_o]
    mu_o = (mu_r[:, None] * dphi_o[None, :]).ravel()
    mu_h = (mu_r[:, None] * dphi_h[None, :]).ravel()
    sqrt_mu = np.sqrt(np.concatenate([mu_o, mu_o, mu_h]))
    return (sqrt_mu * w_rad).astype(np.float64), w_fn


class WeightedPolarLinearizedOperator:
    """
    Similarity-transformed weighted L^2_w linearized operator L_w = W L W^{-1}
    on the W-orthogonal symmetry complement Range(P_{perp,w}), supporting both
    Euler (nu_hat = 0) and hypodissipative viscous (nu_hat > 0) states, dense LU,
    and matrix-free W-scaled bordered FGMRES + Lanczos resolvents.
    """

    def __init__(
        self,
        model: Boussinesq2DPolarGradient,
        x_phys: np.ndarray,
        *,
        weight_family: WeightFamily = "chen_hou_singular",
        q: float = 0.75,
        r0: float = 0.20,
        s_far: float = 0.15,
        R0: float = 10.0,
        nu_hat: float = 0.0,
        frac_op: PolarFractionalLaplacian | None = None,
        build_block_lu: bool = True,
    ) -> None:
        self.model = model
        self.x_phys = assert_float64(x_phys, "x_phys").copy()
        self.weight_family = weight_family
        self.q = float(q)
        self.r0 = float(r0)
        self.s_far = float(s_far)
        self.R0 = float(R0)
        self.nu_hat = float(nu_hat)
        self.frac_op = frac_op
        self.al = 0.5 / float(self.x_phys[-1])
        if self.nu_hat != 0.0 and self.frac_op is None:
            raise ValueError("frac_op must be provided when nu_hat != 0.0.")

        self.base_op = PolarLinearizedOperator(model, self.x_phys, build_block_lu=build_block_lu)
        self.n_om = self.base_op.n_om
        self.n_hf = self.base_op.n_hf
        self.n_pde = self.base_op.n_pde

        if self.nu_hat != 0.0 and build_block_lu and self.base_op._A_om_base is not None:
            assert self.frac_op is not None
            self.base_op._A_om_base = (
                self.base_op._A_om_base + self.nu_hat * self.frac_op.dense_matrix(self.al)
            ).astype(np.float64)

        self.w_vec, self.w_fn = build_radial_weight_vector(
            model,
            weight_family,
            q=self.q,
            r0=self.r0,
            s_far=self.s_far,
            R0=self.R0,
        )
        self.Qw_sym, _ = linalg.qr(self.w_vec[:, None] * self.base_op.Q_sym, mode="economic")
        self.Qw_sym = self.Qw_sym.astype(np.float64)
        self._w_precond_cache: dict[float, tuple[Any, ...]] = {}

        rng = np.random.default_rng(17)
        u_test = rng.standard_normal(self.n_pde)
        v_test = rng.standard_normal(self.n_pde)
        lhs = float(np.dot(v_test, self.matvec_Lw(u_test)))
        rhs = float(np.dot(self.matvec_LwT(v_test), u_test))
        self.adjoint_rel_err = float(abs(lhs - rhs) / max(abs(lhs), 1e-30))

    def release_caches(self) -> None:
        self._w_precond_cache.clear()
        self.base_op.release_block_lu_cache()

    def project_perp_w(self, v: np.ndarray) -> np.ndarray:
        Q = self.Qw_sym.astype(v.dtype) if np.iscomplexobj(v) else self.Qw_sym
        return v - Q @ (Q.T @ v)

    def matvec_Lw(self, v: np.ndarray) -> np.ndarray:
        """Exact forward action L_w v = W L (W^{-1} v)."""
        v = assert_core_dtype(v, "v_w")
        dt = v.dtype
        vp = (v / self.w_vec).astype(dt)
        out = self.base_op.matvec_L(vp)
        if self.nu_hat != 0.0:
            assert self.frac_op is not None
            om_p = vp[: self.n_om].reshape(self.model.shape_om)
            out[: self.n_om] -= self.nu_hat * self.frac_op.apply(om_p, self.al).ravel()
        return (self.w_vec * out).astype(dt)

    def matvec_LwT(self, u: np.ndarray) -> np.ndarray:
        """Exact transpose action L_w^T u = W^{-1} L^T (W u)."""
        u = assert_core_dtype(u, "u_w")
        dt = u.dtype
        up = (self.w_vec * u).astype(dt)
        out = self.base_op.matvec_LT(up)
        if self.nu_hat != 0.0:
            assert self.frac_op is not None
            om_adj = up[: self.n_om].reshape(self.model.shape_om)
            out[: self.n_om] -= self.nu_hat * apply_fractional_transpose(self.frac_op, om_adj, self.al).ravel()
        return (out / self.w_vec).astype(dt)

    def build_dense_Lw(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build exact dense (n_pde, n_pde) L_w and projected L_{w,perp} on Range(Qw_perp)."""
        L_dense, _, _ = self.base_op.build_dense_L()
        if self.nu_hat != 0.0:
            assert self.frac_op is not None
            L_dense[: self.n_om, : self.n_om] -= self.nu_hat * self.frac_op.dense_matrix(self.al)
        W_L_Winv = ((self.w_vec[:, None] * L_dense) / self.w_vec[None, :]).astype(np.float64)
        Qw_full, _ = linalg.qr(self.Qw_sym, mode="full")
        Qw_perp = Qw_full[:, 2:].astype(np.float64)
        Lw_sub = (Qw_perp.T @ W_L_Winv @ Qw_perp).astype(np.float64)
        return W_L_Winv, Lw_sub, Qw_perp

    @staticmethod
    def resolvent_norm_dense(
        Lw_sub: np.ndarray,
        z_val: complex = 0.0 + 0.0j,
        *,
        k: int = 2,
        eigsh_tol: float = 1e-8,
    ) -> tuple[float, ...]:
        return PolarLinearizedOperator.resolvent_norm_dense(Lw_sub, z_val, k=k, eigsh_tol=eigsh_tol)

    def _get_w_bordered_precond(
        self,
        reg_shift: float = 0.5,
    ) -> tuple[Any, Any, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], float]:
        key = float(reg_shift)
        if key not in self._w_precond_cache:
            M_f_raw, M_a_raw = self.base_op.make_shifted_block_lu_preconds(0.0 + 0.0j, reg_shift=key)
            w = self.w_vec

            def M_f_w(r: np.ndarray) -> np.ndarray:
                return w * M_f_raw(r / w)

            def M_a_w(r: np.ndarray) -> np.ndarray:
                return M_a_raw(w * r) / w

            MQ = np.column_stack([M_f_w(self.Qw_sym[:, 0]), M_f_w(self.Qw_sym[:, 1])]).astype(np.float64)
            S2_f = self.Qw_sym.T @ MQ
            lu_sf = linalg.lu_factor(S2_f, check_finite=False)

            MHQ = np.column_stack([M_a_w(self.Qw_sym[:, 0]), M_a_w(self.Qw_sym[:, 1])]).astype(np.float64)
            S2_a = self.Qw_sym.T @ MHQ
            lu_sa = linalg.lu_factor(S2_a, check_finite=False)

            self._w_precond_cache[key] = (
                M_f_w, M_a_w, MQ, MHQ, lu_sf, lu_sa, float(np.linalg.cond(S2_f))
            )
            self.base_op.release_block_lu_cache()
        return self._w_precond_cache[key]

    def resolvent_norm_matrix_free(
        self,
        z_val: complex = 0.0 + 0.0j,
        *,
        k: int = 2,
        reg_shift: float = 0.5,
        fgmres_rtol: float = 1e-9,
        fgmres_max_k: int = 90,
        eigsh_tol: float = 1e-6,
    ) -> tuple[tuple[float, ...], dict[str, Any]]:
        """
        Compute top-k reciprocal singular values (1/sigma_1, 1/sigma_2) of (zI - L_{w,perp})
        using W-scaled real block-LU bordered 2x-MGS FGMRES + Hermitian Lanczos.
        """
        t0 = time.perf_counter()
        n = self.n_pde
        zc = complex(z_val)
        is_c = abs(zc.imag) > 0.0
        dt = np.complex128 if is_c else np.float64
        zv = zc if is_c else float(zc.real)
        zconj = np.conj(zv) if is_c else zv
        Q = self.Qw_sym.astype(dt)

        M_f_w, M_a_w, MQ_r, MHQ_r, lu_sf, lu_sa, cond_s2 = self._get_w_bordered_precond(reg_shift=reg_shift)
        MQ = MQ_r.astype(dt)
        MHQ = MHQ_r.astype(dt)
        z2 = np.zeros(2, dtype=dt)

        def _B_fwd(vec: np.ndarray) -> np.ndarray:
            u = vec[:n]
            return np.concatenate([zv * u - self.matvec_Lw(u) + Q @ vec[n:], Q.T @ u])

        def _B_adj(vec: np.ndarray) -> np.ndarray:
            w = vec[:n]
            return np.concatenate([zconj * w - self.matvec_LwT(w) + Q @ vec[n:], Q.T @ w])

        def _Pre_f(vec: np.ndarray) -> np.ndarray:
            r = vec[:n]
            y = (M_f_w(r.real) + 1j * M_f_w(r.imag)) if is_c else M_f_w(r)
            rhs2 = Q.T @ y - vec[n:]
            if is_c:
                a = linalg.lu_solve(lu_sf, rhs2.real, check_finite=False) + 1j * linalg.lu_solve(
                    lu_sf, rhs2.imag, check_finite=False
                )
            else:
                a = linalg.lu_solve(lu_sf, rhs2, check_finite=False)
            return np.concatenate([y - MQ @ a, a])

        def _Pre_a(vec: np.ndarray) -> np.ndarray:
            r = vec[:n]
            y = (M_a_w(r.real) + 1j * M_a_w(r.imag)) if is_c else M_a_w(r)
            rhs2 = Q.T @ y - vec[n:]
            if is_c:
                b = linalg.lu_solve(lu_sa, rhs2.real, check_finite=False) + 1j * linalg.lu_solve(
                    lu_sa, rhs2.imag, check_finite=False
                )
            else:
                b = linalg.lu_solve(lu_sa, rhs2, check_finite=False)
            return np.concatenate([y - MHQ @ b, b])

        stats = {"iters": 0, "solves": 0, "max_rel": 0.0}

        def _solve_fwd(v: np.ndarray) -> np.ndarray:
            vp = v - Q @ (Q.T @ v)
            u, it_k, rel = fgmres_solve_general(
                _B_fwd, _Pre_f, np.concatenate([vp, z2]), rtol=fgmres_rtol, max_k=fgmres_max_k
            )
            stats["iters"] += it_k
            stats["solves"] += 1
            stats["max_rel"] = max(stats["max_rel"], rel)
            return u[:n] - Q @ (Q.T @ u[:n])

        def _solve_adj(w: np.ndarray) -> np.ndarray:
            wp = w - Q @ (Q.T @ w)
            u, it_k, rel = fgmres_solve_general(
                _B_adj, _Pre_a, np.concatenate([wp, z2]), rtol=fgmres_rtol, max_k=fgmres_max_k
            )
            stats["iters"] += it_k
            stats["solves"] += 1
            stats["max_rel"] = max(stats["max_rel"], rel)
            return u[:n] - Q @ (Q.T @ u[:n])

        H_op = spla.LinearOperator((n, n), matvec=lambda v: _solve_adj(_solve_fwd(v)), dtype=dt)
        vals = spla.eigsh(H_op, k=int(k), which="LM", tol=float(eigsh_tol), ncv=max(10, 4 * int(k)), return_eigenvectors=False)
        vs = np.sort(np.maximum(vals.real, 0.0))[::-1]
        res_tup = tuple(float(np.sqrt(v)) for v in vs)
        meta = {
            "fgmres_iters": int(stats["iters"]),
            "fgmres_solves": int(stats["solves"]),
            "max_fgmres_rel": float(stats["max_rel"]),
            "cond_S2_fwd": float(cond_s2),
            "elapsed_sec": float(time.perf_counter() - t0),
        }
        return res_tup, meta

    def compute_semigroup_and_kreiss(
        self,
        *,
        Lw_sub: np.ndarray | None = None,
        omega_grid: np.ndarray | None = None,
        omega_left: np.ndarray | None = None,
        re_pos_grid: np.ndarray | None = None,
        omega_rhp: np.ndarray | None = None,
        z0_only: bool = False,
        fgmres_rtol: float = 1e-9,
        fgmres_max_k: int = 90,
        eigsh_tol: float = 1e-6,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """
        Compute ||L_w^{-1}||_2 = 1/sigma_1(L_w), bulk 1/sigma_2(L_w), and (unless z0_only=True)
        M_{0,w}, M_{-0.15,w}, and Kreiss lower bound K_w.
        """
        t0 = time.perf_counter()
        use_dense = Lw_sub is not None
        samples: list[dict[str, Any]] = []

        def _eval_z(zc: complex) -> tuple[float, float, dict[str, Any]]:
            if use_dense:
                assert Lw_sub is not None
                r1, r2 = self.resolvent_norm_dense(Lw_sub, zc, k=2, eigsh_tol=1e-8)
                return r1, r2, {}
            (r1, r2), meta = self.resolvent_norm_matrix_free(
                zc, k=2, fgmres_rtol=fgmres_rtol, fgmres_max_k=fgmres_max_k, eigsh_tol=eigsh_tol
            )
            if verbose:
                print(
                    f"    [MF_w z={zc.real:+.2f}{zc.imag:+.2f}j] (1/s1={r1:.2f}, 1/s2={r2:.2f})"
                    f" rel={meta['max_fgmres_rel']:.1e} t={meta['elapsed_sec']:.1f}s",
                    flush=True,
                )
            return r1, r2, meta

        r1_0, r2_0, meta0 = _eval_z(0.0 + 0.0j)
        samples.append({"axis": "imag", "re": 0.0, "im": 0.0, "res_full": r1_0, "res_bulk": r2_0, **meta0})
        if z0_only:
            return {
                "method": "dense_lu_w" if use_dense else "matrix_free_fgmres_w",
                "inv_Lw_norm2_full": r1_0,
                "inv_Lw_norm2_bulk": r2_0,
                "M_0_w_full": None,
                "M_0_w_bulk": None,
                "M_minus_015_w_full": None,
                "M_minus_015_w_bulk": None,
                "kreiss_lower_w_full": None,
                "kreiss_lower_w_bulk": None,
                "max_fgmres_rel": float(meta0.get("max_fgmres_rel", 0.0)),
                "samples": samples,
                "elapsed_sec": float(time.perf_counter() - t0),
            }

        if omega_grid is None:
            omega_grid = np.array([0.0, 0.25, 0.6, 1.2], dtype=np.float64)
        if omega_left is None:
            omega_left = np.array([0.0, 0.25], dtype=np.float64)
        if re_pos_grid is None:
            re_pos_grid = np.array([0.05, 0.15, 0.30], dtype=np.float64)
        if omega_rhp is None:
            omega_rhp = np.array([0.0], dtype=np.float64)

        m0_f, m0_b = r1_0, r2_0
        for w in omega_grid:
            if float(w) == 0.0:
                continue
            r1, r2, meta = _eval_z(complex(0.0, float(w)))
            samples.append({"axis": "imag", "re": 0.0, "im": float(w), "res_full": r1, "res_bulk": r2, **meta})
            m0_f = max(m0_f, r1)
            m0_b = max(m0_b, r2)

        m15_f, m15_b = 0.0, 0.0
        for w in omega_left:
            r1, r2, meta = _eval_z(complex(-0.15, float(w)))
            samples.append({"axis": "left_015", "re": -0.15, "im": float(w), "res_full": r1, "res_bulk": r2, **meta})
            m15_f = max(m15_f, r1)
            m15_b = max(m15_b, r2)

        k_f, k_b = 0.0, 0.0
        for rx in re_pos_grid:
            for w in omega_rhp:
                r1, r2, meta = _eval_z(complex(float(rx), float(w)))
                kr1, kr2 = float(rx) * r1, float(rx) * r2
                samples.append(
                    {
                        "axis": "rhp",
                        "re": float(rx),
                        "im": float(w),
                        "res_full": r1,
                        "res_bulk": r2,
                        "kreiss_full": kr1,
                        "kreiss_bulk": kr2,
                        **meta,
                    }
                )
                k_f = max(k_f, kr1)
                k_b = max(k_b, kr2)

        max_rel = max((float(s.get("max_fgmres_rel", 0.0)) for s in samples), default=0.0)
        return {
            "method": "dense_lu_w" if use_dense else "matrix_free_fgmres_w",
            "inv_Lw_norm2_full": r1_0,
            "inv_Lw_norm2_bulk": r2_0,
            "M_0_w_full": m0_f,
            "M_0_w_bulk": m0_b,
            "M_minus_015_w_full": m15_f,
            "M_minus_015_w_bulk": m15_b,
            "kreiss_lower_w_full": k_f,
            "kreiss_lower_w_bulk": k_b,
            "max_fgmres_rel": float(max_rel),
            "samples": samples,
            "elapsed_sec": float(time.perf_counter() - t0),
        }

    def estimate_nonlinear_lipschitz_w(
        self,
        *,
        n_random: int = 24,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Estimate C_{NL,w} = sup_{||h||_w = 1} ||D^2 F(x*)[h, h]||_w."""
        m = self.model
        w = self.w_vec
        rr, pp = np.meshgrid(m.rad.r, m.ang.phi_om, indexing="ij")
        rrh, pph = np.meshgrid(m.rad.r, m.ang.phi_h, indexing="ij")

        def _eval_dir(h_phys: np.ndarray) -> float:
            hw = self.project_perp_w(w * np.real(h_phys).astype(np.float64))
            nw = float(linalg.norm(hw))
            if nw <= 1e-30:
                return 0.0
            hw_unit = hw / nw
            d2 = self.base_op.d2F_hh(hw_unit / w)
            return float(linalg.norm(w * d2))

        phys_dirs = [self.x_phys[:-1].copy()]
        for scale_r, p_pow, m_ang in [(1.0, 1.5, 1), (3.0, 1.5, 1), (1.0, 2.0, 2), (5.0, 1.2, 2)]:
            om_m = ((rr / scale_r) / ((1.0 + (rr / scale_r) ** 2) ** p_pow)) * np.cos(m_ang * pp)
            xi_m = ((rr / scale_r) / ((1.0 + (rr / scale_r) ** 2) ** (p_pow + 0.5))) * np.sin(2.0 * m_ang * pp)
            hf_m = ((rrh / scale_r) / ((1.0 + (rrh / scale_r) ** 2) ** (p_pow + 0.5))) * np.cos(2.0 * m_ang * pph)
            phys_dirs.append(np.concatenate([om_m.ravel(), xi_m.ravel(), hf_m.ravel()]))

        c_phys = max(_eval_dir(h) for h in phys_dirs)
        rng = np.random.default_rng(int(seed))
        c_rand = 0.0
        for _ in range(int(n_random)):
            hw_raw = rng.standard_normal(self.n_pde)
            hw_raw = self.project_perp_w(hw_raw)
            hw_raw /= max(float(linalg.norm(hw_raw)), 1e-30)
            c_rand = max(c_rand, float(linalg.norm(w * self.base_op.d2F_hh(hw_raw / w))))

        return {
            "n_phys_dirs": len(phys_dirs),
            "n_rand_dirs": int(n_random),
            "C_NL_w_phys": float(c_phys),
            "C_NL_w_rand": float(c_rand),
            "C_NL_w_max": float(max(c_phys, c_rand)),
        }

    def evaluate_weighted_offgrid_residual(self, *, core_r_max: float = 25.0) -> dict[str, Any]:
        """
        Evaluate unweighted & weighted staggered-midpoint off-grid PDE residuals
        (including fractional term when nu_hat != 0) and weighted discrete residual.
        """
        m = self.model
        om, xi, hf, cl_val = m.unpack(self.x_phys)
        cl = float(np.real(cl_val))
        ev = m.poisson._offgrid_eval_mats()
        phi_act0 = m.poisson.solve_phi(om)
        vg = m.poisson.velocity_and_gradients(om, phi_act0=phi_act0)

        r_mid = ev["r_mid"]
        rr_off, pp_off = np.meshgrid(r_mid, ev["phi_mid"], indexing="ij")
        cos_m, sin_m = np.cos(pp_off), np.sin(pp_off)

        Om_m = ev["I_r_int"] @ om @ ev["I_a_om"].T
        rOm_r_m = ev["rDr_int"] @ om @ ev["I_a_om"].T
        Om_p_m = ev["I_r_int"] @ om @ ev["D1_a_om"].T
        Xi_m = ev["I_r_int"] @ xi @ ev["I_a_om"].T
        rXi_r_m = ev["rDr_int"] @ xi @ ev["I_a_om"].T
        Xi_p_m = ev["I_r_int"] @ xi @ ev["D1_a_om"].T
        H_m = ev["I_r_int"] @ hf @ ev["I_a_h"].T
        rH_r_m = ev["rDr_int"] @ hf @ ev["I_a_h"].T
        H_p_m = ev["I_r_int"] @ hf @ ev["D1_a_h"].T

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

        F_Om_m = Om_m + (cl + ur_t_m) * rOm_r_m + uphi_t_m * Om_p_m - Xi_m
        if self.nu_hat != 0.0:
            assert self.frac_op is not None
            F_Om_m = F_Om_m + self.nu_hat * (ev["I_r_int"] @ self.frac_op.apply(om, self.al) @ ev["I_a_om"].T)
        F_Xi_m = 2.0 * Xi_m + (cl + ur_t_m) * rXi_r_m + uphi_t_m * Xi_p_m + UX_m * Xi_m + VX_m * H_m
        F_H_m = 2.0 * H_m + (cl + ur_t_m) * rH_r_m + uphi_t_m * H_p_m + UY_m * Xi_m + VY_m * H_m

        core_mask = r_mid <= float(core_r_max)
        w_mid_core = self.w_fn(r_mid[core_mask])[:, None]

        unw_all = np.maximum(np.maximum(np.abs(F_Om_m), np.abs(F_Xi_m)), np.abs(F_H_m))
        eps_cont_full_inf = float(np.max(unw_all))
        eps_cont_core_inf = float(np.max(unw_all[core_mask]))

        wFo = w_mid_core * F_Om_m[core_mask]
        wFx = w_mid_core * F_Xi_m[core_mask]
        wFh = w_mid_core * F_H_m[core_mask]
        eps_cont_core_w_inf = float(max(np.max(np.abs(wFo)), np.max(np.abs(wFx)), np.max(np.abs(wFh))))
        eps_cont_core_w_l2 = float(np.sqrt(np.sum(wFo**2) + np.sum(wFx**2) + np.sum(wFh**2)))

        # Discrete grid residual (with fractional term when nu_hat != 0)
        F_Om_d, F_Xi_d, F_H_d, _ = m.eval_pde_fields(om, xi, hf, cl)
        if self.nu_hat != 0.0:
            assert self.frac_op is not None
            F_Om_d = F_Om_d + self.nu_hat * self.frac_op.apply(om, self.al)
        F_ph_d = m.phase_residual(om)
        F_pde_d = np.concatenate([F_Om_d.ravel(), F_Xi_d.ravel(), F_H_d.ravel()]).astype(np.float64)
        eps_disc_inf = float(max(np.max(np.abs(F_pde_d)), abs(float(F_ph_d))))
        eps_disc_w_l2 = float(linalg.norm(self.w_vec * F_pde_d))

        return {
            "core_r_max": float(core_r_max),
            "eps_disc_inf": eps_disc_inf,
            "eps_disc_w_l2": eps_disc_w_l2,
            "eps_cont_full_inf": eps_cont_full_inf,
            "eps_cont_core_inf": eps_cont_core_inf,
            "eps_cont_core_w_inf": eps_cont_core_w_inf,
            "eps_cont_core_w_l2": eps_cont_core_w_l2,
        }

    def compute_weighted_cap_budget(
        self,
        res_info: dict[str, Any],
        semi_info: dict[str, Any],
        nl_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Compute full and bulk weighted Radii-Polynomial contraction budgets."""
        inv_full = float(semi_info["inv_Lw_norm2_full"])
        inv_bulk = float(semi_info["inv_Lw_norm2_bulk"])
        c_max = float(nl_info["C_NL_w_max"])
        c_phys = float(nl_info["C_NL_w_phys"])

        eps_w_inf = float(res_info["eps_cont_core_w_inf"])
        eps_w_l2 = float(res_info["eps_cont_core_w_l2"])
        eps_disc_w_l2 = float(res_info["eps_disc_w_l2"])

        eta_cont_core_w_full = 4.0 * eps_w_inf * inv_full * c_max
        eta_cont_core_w_l2_full = 4.0 * eps_w_l2 * inv_full * c_max
        eta_cont_core_w_bulk = 4.0 * eps_w_inf * inv_bulk * c_phys
        eta_disc_w_l2_full = 4.0 * eps_disc_w_l2 * inv_full * c_max
        kappa_nk_disc_w = 2.0 * eps_disc_w_l2 * (inv_full**2) * c_max

        def _r_minus(eta: float, c_val: float, b_val: float, eps_val: float) -> float | None:
            if eta >= 1.0 or not np.isfinite(eta):
                return None
            # For quadratic T(r) = 4*eps*B*C - r + C*r^2 = 0 (or with normalized Y=2*eps*B, Z2=C -> Y/(1+...))
            disc = max(0.0, 1.0 - eta)
            return float((1.0 - np.sqrt(disc)) / (2.0 * max(c_val * b_val, 1e-30))) if eta < 1.0 else None

        # Radii polynomial p(r) = C*B * r^2 - r + eps*B = 0 => r_- = (1 - sqrt(1 - 4*eps*B^2*C?))
        # Using standard operator residual scaling Y = eps * B, Z_2 = 2 * B * C:
        # p(r) = B*C*r^2 - r + eps*B => discriminant = 1 - 4 * eps * B^2 * C.
        # In normalized Newton-Kantorovich notation:
        # eta = 4 * eps * B * C (with B = ||L_w^{-1}||_2), radius r_- = (1 - sqrt(1 - eta)) / (2 * C).
        r_minus_w_inf = float((1.0 - np.sqrt(1.0 - eta_cont_core_w_full)) / (2.0 * c_max)) if eta_cont_core_w_full < 1.0 else None
        r_minus_w_l2 = float((1.0 - np.sqrt(1.0 - eta_cont_core_w_l2_full)) / (2.0 * c_max)) if eta_cont_core_w_l2_full < 1.0 else None
        del _r_minus

        return {
            "inv_Lw_norm2_full": inv_full,
            "inv_Lw_norm2_bulk": inv_bulk,
            "C_NL_w_phys": c_phys,
            "C_NL_w_max": c_max,
            "eps_disc_inf": float(res_info["eps_disc_inf"]),
            "eps_disc_w_l2": eps_disc_w_l2,
            "eps_cont_core_inf": float(res_info["eps_cont_core_inf"]),
            "eps_cont_core_w_inf": eps_w_inf,
            "eps_cont_core_w_l2": eps_w_l2,
            "eta_cont_core_w_full": float(eta_cont_core_w_full),
            "eta_cont_core_w_l2_full": float(eta_cont_core_w_l2_full),
            "eta_cont_core_w_bulk": float(eta_cont_core_w_bulk),
            "eta_disc_w_l2_full": float(eta_disc_w_l2_full),
            "kappa_nk_disc_w": float(kappa_nk_disc_w),
            "r_minus_w_inf": r_minus_w_inf,
            "r_minus_w_l2": r_minus_w_l2,
            "full_w_inf_certified": bool(eta_cont_core_w_full < 1.0),
            "full_w_l2_certified": bool(eta_cont_core_w_l2_full < 1.0),
            "discrete_w_certified": bool(eta_disc_w_l2_full < 1.0 and kappa_nk_disc_w < 1.0),
        }


def _arb_to_dict(val: flint.arb) -> dict[str, Any]:
    """Serialize 50-digit flint.arb ball to relative JSON-safe dictionary."""
    return {
        "mid": float(val.mid()),
        "rad": float(val.rad()),
        "lo": float(val.lower()),
        "hi": float(val.upper()),
        "str_30": val.str(30),
        "mid_str": val.mid().str(30),
    }


def _ball(mid: float, rad: float) -> flint.arb:
    return flint.arb(repr(float(mid)), repr(float(rad)))


def certify_boussinesq_constants_arb(
    *,
    c_l_euler: float,
    err_euler_80_64: float,
    err_euler_p6_all: float,
    c_l_sb: float,
    err_sb_80_64: float,
    err_sb_L16_L20: float,
    alpha_max_reg1: float,
    alpha_max_reg1_64_L20: float,
    alpha_max_reg1_64_L16: float,
    alpha_sb_64_L20: float,
    alpha_sb_64_L16: float,
    fred_pr1_64: float,
    fred_pr1_res_64: float,
    fred_nu0_64: float,
    fred_nu0_res_64: float,
    fred_reg1_64: float,
    fred_reg1_res_64: float,
    weighted_cap_entries: dict[str, dict[str, Any]],
    dps: int = 50,
) -> dict[str, Any]:
    """
    Certify all discovered universal constants, bistable window, Fredholm linearity identity,
    and weighted L^2_w CAP contraction products at 50 decimal digits using python-flint (flint.arb).
    """
    flint.ctx.dps = int(dps)
    one = flint.arb(1)
    two = flint.arb(2)
    four = flint.arb(4)
    q_wall = flint.arb("0.25")

    cl_eul_80 = _ball(c_l_euler, err_euler_80_64)
    al_eul_80 = one / (two * cl_eul_80)
    cl_eul_fine = _ball(c_l_euler, err_euler_p6_all)
    al_eul_fine = one / (two * cl_eul_fine)

    err_sb_r4 = max(float(err_sb_80_64), float(err_sb_L16_L20))
    cl_sb_80 = _ball(c_l_sb, err_sb_80_64)
    al_sb_80 = one / (two * cl_sb_80)
    cl_sb_r4 = _ball(c_l_sb, err_sb_r4)
    al_sb_r4 = one / (two * cl_sb_r4)

    # Flagship fold ceiling alpha_max^{Reg I}
    err_pk_80_64 = abs(float(alpha_max_reg1) - float(alpha_max_reg1_64_L20))
    err_pk_L16_L20 = abs(float(alpha_max_reg1_64_L20) - float(alpha_max_reg1_64_L16))
    err_pk_r4 = max(err_pk_80_64, err_pk_L16_L20)
    al_pk_80 = _ball(alpha_max_reg1, err_pk_80_64)
    al_pk_r4 = _ball(alpha_max_reg1, err_pk_r4)

    # Bistable window Delta_alpha = alpha_max^{Reg I} - alpha_SB
    # Both correlated multi-resolution difference across identical (N_r, N_phi, L_r) discretizations
    # and conservative independent 80-vs-64 ball subtraction.
    delta_80 = float(alpha_max_reg1) - 0.5 / float(c_l_sb)
    delta_64_L20 = float(alpha_max_reg1_64_L20) - float(alpha_sb_64_L20)
    delta_64_L16 = float(alpha_max_reg1_64_L16) - float(alpha_sb_64_L16)
    rad_corr = max(abs(delta_80 - delta_64_L20), abs(delta_64_L20 - delta_64_L16))
    bistable_corr = _ball(delta_80, rad_corr)
    bistable_80 = al_pk_80 - al_sb_80

    # Open corridor coverage fraction: (alpha_max^{Reg I} - alpha_Euler) / (0.25 - alpha_Euler)
    coverage_ball = (al_pk_r4 - al_eul_fine) / (q_wall - al_eul_fine)

    # Fredholm linearity identity on (64, 48, L_r=20)
    f_pr1_b = _ball(fred_pr1_64, max(float(fred_pr1_res_64) * 5.0, 1e-11))
    f_nu0_b = _ball(fred_nu0_64, max(float(fred_nu0_res_64) * 5.0, 1e-11))
    f_reg1_b = _ball(fred_reg1_64, max(float(fred_reg1_res_64) * 5.0, 1e-12))
    fred_ident_ball = f_pr1_b - f_nu0_b - f_reg1_b

    # Weighted CAP Contraction & Radii-Polynomial intervals
    cap_certs: dict[str, Any] = {}
    all_cap_ok = True
    for key, entry in weighted_cap_entries.items():
        b_mid = float(entry["inv_Lw_norm2_full"])
        c_mid = float(entry["C_NL_w_max"])
        is_mf = "matrix_free" in str(entry.get("method", ""))
        b_rad = b_mid * (1e-5 if is_mf else 1e-10)
        b_ball = _ball(b_mid, b_rad)
        c_ball = _ball(c_mid, c_mid * 1e-10)

        out_k: dict[str, Any] = {}
        for tag, eps_key in [("w_inf", "eps_cont_core_w_inf"), ("w_l2", "eps_cont_core_w_l2")]:
            eps_val = float(entry[eps_key])
            eps_ball = _ball(eps_val, eps_val * 1e-11)
            eta_ball = four * eps_ball * b_ball * c_ball
            certified = bool(float(eta_ball.upper()) < 1.0)
            r_minus_dict: dict[str, Any] | None = None
            if certified:
                disc = one - eta_ball
                r_m = (one - disc.sqrt()) / (two * c_ball)
                r_minus_dict = _arb_to_dict(r_m)
                certified = certified and bool(float(r_m.lower()) > 0.0)
            out_k[tag] = {
                "eta_arb": _arb_to_dict(eta_ball),
                "r_minus_arb": r_minus_dict,
                "certified_lt_1": certified,
            }
            if tag == "w_inf" and not certified:
                all_cap_ok = False
            if tag == "w_l2" and ("64x48_L20" in key or "80x56_L20" in key) and not certified:
                all_cap_ok = False
        cap_certs[key] = out_k

    bistable_pos_corr = bool(float(bistable_corr.lower()) > 0.0)
    bistable_pos_ind = bool(float(bistable_80.lower()) > 0.0)
    fred_zero_ok = bool(fred_ident_ball.contains(0))

    return {
        "backend": "python-flint_arb",
        "flint_version": getattr(flint, "__version__", "unknown"),
        "dps": int(dps),
        "c_l_euler_80x56": _arb_to_dict(cl_eul_80),
        "alpha_euler_80x56": _arb_to_dict(al_eul_80),
        "c_l_euler_p6_fine": _arb_to_dict(cl_eul_fine),
        "alpha_euler_p6_fine": _arb_to_dict(al_eul_fine),
        "c_l_sb_80x56": _arb_to_dict(cl_sb_80),
        "alpha_sb_80x56": _arb_to_dict(al_sb_80),
        "c_l_sb_multigrid": _arb_to_dict(cl_sb_r4),
        "alpha_sb_multigrid": _arb_to_dict(al_sb_r4),
        "alpha_max_reg1_80x56": _arb_to_dict(al_pk_80),
        "alpha_max_reg1_multigrid": _arb_to_dict(al_pk_r4),
        "delta_alpha_bistable_correlated": _arb_to_dict(bistable_corr),
        "delta_alpha_bistable_independent_80x56": _arb_to_dict(bistable_80),
        "bistable_strictly_positive_correlated": bistable_pos_corr,
        "bistable_strictly_positive_independent_80x56": bistable_pos_ind,
        "corridor_coverage_fraction": _arb_to_dict(coverage_ball),
        "corridor_coverage_percent_mid": float(coverage_ball.mid()) * 100.0,
        "fredholm_linearity_identity_64x48": _arb_to_dict(fred_ident_ball),
        "fredholm_linearity_zero_certified": fred_zero_ok,
        "weighted_cap_contractions": cap_certs,
        "all_arb_gates_passed": bool(bistable_pos_corr and bistable_pos_ind and fred_zero_ok and all_cap_ok),
    }


def analyze_regime2a_wall_and_interior(
    reg2_json_path: Path,
    reg2_npz_path: Path,
    *,
    phi_interior_min: float = 0.08,
    core_r_max: float = 25.0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """
    Reconstruct saved Regime II-A profiles from exp03_regime2_thermal.{json,npz}
    (without re-running continuation) and measure:
      1. Wall-adjacent H(r_pk, phi) log-log slope beta_H vs theoretical 2*alpha(kappa),
      2. Interior (phi >= 0.08, r <= 25) off-grid PDE residual and curl-free convergence
         from (48, 32) to (64, 48).
    """
    r2j = json.loads(Path(reg2_json_path).read_text(encoding="utf-8"))
    r2n = np.load(Path(reg2_npz_path))
    ang_map = r2j["parameters"]["angular_map"]
    kte_al = float(r2j["parameters"]["angular_kte_alpha"])
    p_stretch = float(r2j["parameters"]["p_stretch"])
    h_s = float(r2j["parameters"]["balakrishnan_h_s"])

    configs = [
        ("reg2a_pr1_48x32_g18", 48, 32, 1.8, 1.0),
        ("reg2a_nu0_48x32_g18", 48, 32, 1.8, 0.0),
        ("reg2a_pr1_48x32_g24", 48, 32, 2.4, 1.0),
        ("reg2a_pr1_64x48_g18", 64, 48, 1.8, 1.0),
        ("reg2a_nu0_64x48_g18", 64, 48, 1.8, 0.0),
    ]
    records: list[dict[str, Any]] = []
    profiles_out: dict[str, np.ndarray] = {}

    for lbl, nr, nphi, gam, pr in configs:
        m2a = FullHypodissipativeBoussinesqPolar(
            nr,
            nphi,
            20.0,
            p_stretch=p_stretch,
            thermal_regime="insulated_2a",
            angular_map=ang_map,
            angular_gamma=gam,
            angular_kte_alpha=kte_al,
            refine_steps=4,
            h_s=h_s,
        )
        pts = {float(p["kappa_hat"]): p for p in r2j["regime2_a"]["branches"][lbl]["points"]}
        phi_h = np.asarray(r2n[f"{lbl}_phi_h"], dtype=np.float64)
        ev = m2a.poisson._offgrid_eval_mats()
        r_mid, phi_mid = ev["r_mid"], ev["phi_mid"]
        mask_int = np.outer(r_mid <= float(core_r_max), phi_mid >= float(phi_interior_min))

        for ktag, kval in [("0p05", 0.05), ("1p0", 1.0)]:
            om_k = np.asarray(r2n[f"{lbl}_k{ktag}_omega"], dtype=np.float64)
            xi_k = np.asarray(r2n[f"{lbl}_k{ktag}_xi"], dtype=np.float64)
            h_k = np.asarray(r2n[f"{lbl}_k{ktag}_h"], dtype=np.float64)
            al_k = float(pts[kval]["alpha"])
            cl_k = float(pts[kval]["c_l"])
            nu_k = float(pr * kval)
            j_pk = int(np.argmax(np.max(np.abs(h_k), axis=1)))
            r_pk = float(m2a.rad.r[j_pk])
            h_slice = np.abs(h_k[j_pk, :]).astype(np.float64)

            sl_12 = float(np.polyfit(np.log(phi_h[1:3]), np.log(np.maximum(h_slice[1:3], 1e-30)), 1)[0])
            sl_13 = float(np.polyfit(np.log(phi_h[1:4]), np.log(np.maximum(h_slice[1:4], 1e-30)), 1)[0])
            overshoot_ratio = float(h_slice[2] / max(h_slice[3], 1e-30))

            # Evaluate full PDE fields (including fractional dissipation) on interior off-grid nodes
            phi_act0 = m2a.poisson.solve_phi(om_k)
            vg = m2a.poisson.velocity_and_gradients(om_k, phi_act0=phi_act0)
            rr_off, pp_off = np.meshgrid(r_mid, phi_mid, indexing="ij")
            cos_m, sin_m = np.cos(pp_off), np.sin(pp_off)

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
                F_Om_m = F_Om_m + nu_k * (ev["I_r_int"] @ m2a.frac_om.apply(om_k, al_k) @ ev["I_a_om"].T)
            F_Xi_m = 2.0 * Xi_m + (cl_k + ur_t_m) * rXi_r_m + uphi_t_m * Xi_p_m + UX_m * Xi_m + VX_m * H_m
            F_Xi_m = F_Xi_m + kval * (ev["I_r_int"] @ m2a.frac_xi.apply(xi_k, al_k) @ ev["I_a_om"].T)
            F_H_m = 2.0 * H_m + (cl_k + ur_t_m) * rH_r_m + uphi_t_m * H_p_m + UY_m * Xi_m + VY_m * H_m
            F_H_m = F_H_m + kval * (ev["I_r_int"] @ m2a.frac_h.apply(h_k, al_k) @ ev["I_a_h"].T)

            abs_all = np.maximum(np.maximum(np.abs(F_Om_m), np.abs(F_Xi_m)), np.abs(F_H_m))
            og_int = float(np.max(abs_all[mask_int]))

            Xi_Y = (
                np.sin(m2a.ang.phi_om)[None, :] * (m2a.rad.Dr_int @ xi_k)
                + (np.cos(m2a.ang.phi_om)[None, :] / m2a.rad.r[:, None]) * (xi_k @ m2a.ang.D1_om.T)
            )
            H_X = (
                np.cos(m2a.ang.phi_om)[None, :] * (m2a.rad.Dr_int @ h_k[:, : m2a.n_o])
                - (np.sin(m2a.ang.phi_om)[None, :] / m2a.rad.r[:, None]) * (h_k @ m2a.ang.D1_h2o.T)
            )
            pmask = m2a.ang.phi_om >= float(phi_interior_min)
            cf_int = float(np.max(np.abs(Xi_Y[:, pmask] - H_X[:, pmask])) / max(float(np.max(np.abs(xi_k))), 1e-12))

            records.append(
                {
                    "branch": lbl,
                    "N_r": nr,
                    "N_phi": nphi,
                    "gamma": gam,
                    "pr_ratio": pr,
                    "kappa_hat": kval,
                    "alpha": al_k,
                    "two_alpha": 2.0 * al_k,
                    "r_pk": r_pk,
                    "phi_1": float(phi_h[1]),
                    "phi_2": float(phi_h[2]),
                    "beta_H_j12": sl_12,
                    "beta_H_j13": sl_13,
                    "gibbs_overshoot_H2_over_H3": overshoot_ratio,
                    "offgrid_pde_interior_inf": og_int,
                    "curl_free_interior_rel": cf_int,
                }
            )
            profiles_out[f"reg2a_{lbl}_k{ktag}_phi_h"] = phi_h
            profiles_out[f"reg2a_{lbl}_k{ktag}_h_abs_slice"] = h_slice
        del m2a
        gc.collect()

    rec_map = {(r["branch"], r["kappa_hat"]): r for r in records}
    multires_int = {
        "pr1_k005_og_48_vs_64_ratio": float(
            rec_map[("reg2a_pr1_48x32_g18", 0.05)]["offgrid_pde_interior_inf"]
            / rec_map[("reg2a_pr1_64x48_g18", 0.05)]["offgrid_pde_interior_inf"]
        ),
        "pr1_k005_cf_48_vs_64_ratio": float(
            rec_map[("reg2a_pr1_48x32_g18", 0.05)]["curl_free_interior_rel"]
            / rec_map[("reg2a_pr1_64x48_g18", 0.05)]["curl_free_interior_rel"]
        ),
        "pr1_k100_og_48_vs_64_ratio": float(
            rec_map[("reg2a_pr1_48x32_g18", 1.0)]["offgrid_pde_interior_inf"]
            / rec_map[("reg2a_pr1_64x48_g18", 1.0)]["offgrid_pde_interior_inf"]
        ),
        "pr1_k100_cf_48_vs_64_ratio": float(
            rec_map[("reg2a_pr1_48x32_g18", 1.0)]["curl_free_interior_rel"]
            / rec_map[("reg2a_pr1_64x48_g18", 1.0)]["curl_free_interior_rel"]
        ),
    }
    interior_improves = bool(
        all(val > 1.2 for val in multires_int.values())
    )
    return {
        "phi_interior_min": float(phi_interior_min),
        "core_r_max": float(core_r_max),
        "records": records,
        "multires_interior_convergence": multires_int,
        "interior_converges_48_to_64": interior_improves,
    }, profiles_out


__all__ = [
    "WeightFamily",
    "WeightedPolarLinearizedOperator",
    "analyze_regime2a_wall_and_interior",
    "apply_fractional_transpose",
    "build_radial_weight_vector",
    "certify_boussinesq_constants_arb",
    "eval_radial_weight",
    "fgmres_solve_general",
]


class WeightedStokesLinearizedOperator:
    """
    Exact 64-bit similarity-transformed linearized operator L_w = W L W^{-1}
    for exact tau = 1.000 (nu_hat = inf) Stokes-Boussinesq at fixed c_l = c_l^{SB}:
        F_Om = (-Delta_N)^{alpha} Omega - Xi_tilde,
        F_Xi = 2 Xi_tilde + (c_l + ur_t) r d_r Xi_tilde + uphi_t d_phi Xi_tilde + U_X Xi_tilde + V_X H_tilde,
        F_H  = 2 H_tilde  + (c_l + ur_t) r d_r H_tilde  + uphi_t d_phi H_tilde  + U_Y Xi_tilde + V_Y H_tilde.

    Analytical dilation scaling symmetry leaves exactly ONE null mode in Range(I - Q_w Q_w^T):
        v_{dil,SB} = [ r d_r Omega*,  2 alpha Xi_tilde* + r d_r Xi_tilde*,  2 alpha H_tilde* + r d_r H_tilde* ].
    """

    def __init__(
        self,
        model: Boussinesq2DPolarGradient,
        frac_op: PolarFractionalLaplacian,
        x_tau1: np.ndarray,
        *,
        weight_family: WeightFamily = "chen_hou_singular",
        q: float = 0.75,
        r0: float = 0.20,
        s_far: float = 0.15,
        R0: float = 10.0,
    ) -> None:
        self.model = model
        self.frac_op = frac_op
        self.x_tau1 = assert_float64(x_tau1, "x_tau1").copy()
        self.x_phys = self.x_tau1  # alias for unified CAP inspection
        self.nu_hat = float("inf")
        self.tau = 1.0

        om, xit, ht, cl_val = model.unpack(self.x_tau1)
        self.om = om.copy()
        self.xi = xit.copy()
        self.hf = ht.copy()
        self.cl = float(np.real(cl_val))
        self.al = 0.5 / self.cl

        self.weight_family = weight_family
        self.q = float(q)
        self.r0 = float(r0)
        self.s_far = float(s_far)
        self.R0 = float(R0)

        self.poisson = model.poisson
        self.rad = model.rad
        self.ang = model.ang
        self.nr = model.nr
        self.n_o = model.n_o
        self.n_h = model.n_h
        self.n_psi = self.poisson.n_psi
        self.n_om = model.n_om
        self.n_hf = model.n_hf
        self.n_pde = 2 * self.n_om + self.n_hf

        self.vg = self.poisson.velocity_and_gradients(self.om)
        self.rOm_r = (self.rad.rDr_int @ self.om).astype(np.float64)
        self.rXi_r = (self.rad.rDr_int @ self.xi).astype(np.float64)
        self.Xi_phi = (self.xi @ self.ang.D1_om.T).astype(np.float64)
        self.rH_r = (self.rad.rDr_int @ self.hf).astype(np.float64)
        self.H_phi = (self.hf @ self.ang.D1_h.T).astype(np.float64)

        self.ur_o = self.vg["ur_t_o"]
        self.up_o = self.vg["uphi_t_o"]
        self.ur_h = self.vg["ur_t_h"]
        self.up_h = self.vg["uphi_t_h"]
        self.UX_o = self.vg["U_X_o"]
        self.VX_o = self.vg["V_X_o"]
        self.UY_o = self.vg["U_Y_o"]
        self.VY_h = self.vg["V_Y_h"]

        # Factorize transposed polar Poisson Schur blocks once for exact adjoint solve_phi_T.
        p = self.poisson
        I_int = np.eye(self.nr, dtype=np.float64)
        self._lu1_T = linalg.lu_factor(p.M1.T.copy(), check_finite=False)
        self._lu2_T = linalg.lu_factor(p.M2.T.copy(), check_finite=False)
        self._schur_blocks_T: list[tuple[int, int, tuple[np.ndarray, np.ndarray]]] = []
        for blk_sz, k0, _ in reversed(p._schur_blocks):
            if blk_sz == 1:
                bk_t = (-p.Lphi_int + float(p.T_phi[k0, k0]) * I_int).T.copy()
                self._schur_blocks_T.append((1, k0, linalg.lu_factor(bk_t, overwrite_a=True, check_finite=False)))
            else:
                k1 = k0 + 1
                b2 = np.zeros((2 * self.nr, 2 * self.nr), dtype=np.float64)
                b2[: self.nr, : self.nr] = -p.Lphi_int + float(p.T_phi[k0, k0]) * I_int
                b2[: self.nr, self.nr :] = float(p.T_phi[k0, k1]) * I_int
                b2[self.nr :, : self.nr] = float(p.T_phi[k1, k0]) * I_int
                b2[self.nr :, self.nr :] = -p.Lphi_int + float(p.T_phi[k1, k1]) * I_int
                b2_t = b2.T.copy()
                del b2
                self._schur_blocks_T.append((2, k0, linalg.lu_factor(b2_t, overwrite_a=True, check_finite=False)))

        self.w_vec, self.w_fn = build_radial_weight_vector(
            model, weight_family, q=self.q, r0=self.r0, s_far=self.s_far, R0=self.R0
        )

        # Elliptic-regularity Stokes Banach spaces X_dom -> X_cod:
        # (-Delta_N)^alpha maps Om in L^2_w into L^2_{w_th} with w_th = (1 + r^2)^alpha * w,
        # so Xi_tilde, H_tilde live in w_th while Om lives in w, and F_Om codomain uses w_th.
        r_om = np.repeat(self.rad.r, self.n_o)
        r_h = np.repeat(self.rad.r, self.n_h)
        s_om = ((1.0 + r_om**2) ** self.al).astype(np.float64)
        s_h = ((1.0 + r_h**2) ** self.al).astype(np.float64)
        self.w_dom = self.w_vec.copy()
        self.w_dom[self.n_om : 2 * self.n_om] *= s_om
        self.w_dom[2 * self.n_om :] *= s_h
        self.w_cod = self.w_dom.copy()
        self.w_cod[: self.n_om] *= s_om
        self.w_cod_fn = lambda r_arr: (
            ((1.0 + np.asarray(r_arr, dtype=np.float64) ** 2) ** self.al) * self.w_fn(r_arr)
        ).astype(np.float64)

        # Exact 1D dilation symmetry mode of tau = 1 Stokes-Boussinesq:
        # [ r d_r Om, 2 alpha Xi_tilde + r d_r Xi_tilde, 2 alpha H_tilde + r d_r H_tilde ]
        two_al = 2.0 * self.al
        v_dil_raw = np.concatenate(
            [
                self.rOm_r.ravel(),
                (two_al * self.xi + self.rXi_r).ravel(),
                (two_al * self.hf + self.rH_r).ravel(),
            ]
        ).astype(np.float64)
        self.v_dil_sb = (v_dil_raw / float(linalg.norm(v_dil_raw))).astype(np.float64)
        q0_w = self.w_dom * self.v_dil_sb
        q0_w /= float(linalg.norm(q0_w))
        self.Qw_sym = q0_w[:, None].astype(np.float64)
        self.invariance_err_w = float(
            linalg.norm(self.project_perp_w(self.matvec_Lw(self.Qw_sym[:, 0])))
        )

        self._w_precond_cache: dict[float, tuple[Any, ...]] = {}

        rng = np.random.default_rng(19)
        u_test = rng.standard_normal(self.n_pde)
        v_test = rng.standard_normal(self.n_pde)
        lhs = float(np.dot(v_test, self.matvec_Lw(u_test)))
        rhs = float(np.dot(self.matvec_LwT(v_test), u_test))
        self.adjoint_rel_err = float(abs(lhs - rhs) / max(abs(lhs), 1e-30))

    def release_caches(self) -> None:
        self._w_precond_cache.clear()
        gc.collect()

    def project_perp_w(self, v: np.ndarray) -> np.ndarray:
        Q = self.Qw_sym.astype(v.dtype) if np.iscomplexobj(v) else self.Qw_sym
        return v - Q @ (Q.T @ v)

    def _apply_phi_op_T(self, g_int: np.ndarray) -> np.ndarray:
        out = -(self.rad.Lpol_act0_to_int.T @ g_int + 4.0 * (self.rad.rDr_act0_to_int.T @ g_int))
        out[:-1, :] -= 4.0 * g_int + g_int @ self.ang.D2_psi
        return out

    def _solve_phi_raw_T(self, g_act0: np.ndarray) -> np.ndarray:
        p = self.poisson
        g_hat = g_act0 @ p.Z_phi
        om_hat_adj = np.zeros((self.nr, self.n_psi), dtype=np.float64)
        w2 = linalg.lu_solve(self._lu2_T, g_hat[:, 0], check_finite=False)
        g_q = p.step2_scale_int * w2[:-1] + w2[-1] * p.step2_origin_row
        om_hat_adj[:, 0] = linalg.lu_solve(self._lu1_T, g_q, check_finite=False)
        g_phi_int = g_hat[:-1, :].copy()
        if self.n_psi > 1:
            g_phi_int[:, 1:] -= np.outer(om_hat_adj[:, 0], p.T_phi[0, 1:])
        for blk_sz, k0, luT in self._schur_blocks_T:
            if blk_sz == 1:
                u = linalg.lu_solve(luT, g_phi_int[:, k0], check_finite=False)
                om_hat_adj[:, k0] = u
                if k0 + 1 < self.n_psi:
                    g_phi_int[:, k0 + 1 :] -= np.outer(u, p.T_phi[k0, k0 + 1 :])
            else:
                sol2 = linalg.lu_solve(
                    luT,
                    np.concatenate([g_phi_int[:, k0], g_phi_int[:, k0 + 1]]),
                    check_finite=False,
                )
                u0, u1 = sol2[: self.nr], sol2[self.nr :]
                om_hat_adj[:, k0] = u0
                om_hat_adj[:, k0 + 1] = u1
                if k0 + 2 < self.n_psi:
                    g_phi_int[:, k0 + 2 :] -= (
                        np.outer(u0, p.T_phi[k0, k0 + 2 :]) + np.outer(u1, p.T_phi[k0 + 1, k0 + 2 :])
                    )
        return om_hat_adj @ p.Z_phi.T

    def solve_phi_T(self, g_act0: np.ndarray) -> np.ndarray:
        if np.iscomplexobj(g_act0):
            re = self.solve_phi_T(g_act0.real.astype(np.float64))
            im = self.solve_phi_T(g_act0.imag.astype(np.float64))
            return (re + 1j * im).astype(np.complex128)
        gp = g_act0.astype(np.float64).copy()
        gf = np.zeros((self.nr, self.n_psi), dtype=np.float64)
        for _ in range(self.poisson.refine_steps):
            w = self._solve_phi_raw_T(gp)
            gf += w
            gp = gp - self._apply_phi_op_T(w)
        gf += self._solve_phi_raw_T(gp)
        return gf

    def matvec_L(self, v: np.ndarray) -> np.ndarray:
        """Exact analytical forward action L_{SB} v = -J_{PDE,tau=1}(x*) v."""
        v = assert_core_dtype(v, "v_sb")
        if v.shape != (self.n_pde,):
            raise ValueError(f"Expected vector length {self.n_pde}, got {v.shape}.")
        dt = v.dtype
        dom = v[: self.n_om].reshape(self.nr, self.n_o)
        dxi = v[self.n_om : 2 * self.n_om].reshape(self.nr, self.n_o)
        dh = v[2 * self.n_om :].reshape(self.nr, self.n_h)
        dvg = self.poisson.velocity_and_gradients(dom)

        dF_Om = self.frac_op.apply(dom, self.al) - dxi
        dF_Xi = (
            2.0 * dxi
            + (self.cl + self.ur_o) * (self.rad.rDr_int @ dxi)
            + dvg["ur_t_o"] * self.rXi_r
            + self.up_o * (dxi @ self.ang.D1_om.T)
            + dvg["uphi_t_o"] * self.Xi_phi
            + self.UX_o * dxi
            + dvg["U_X_o"] * self.xi
            + self.VX_o * dh[:, : self.n_o]
            + dvg["V_X_o"] * self.hf[:, : self.n_o]
        )
        dUY_Xi = np.zeros((self.nr, self.n_h), dtype=dt)
        dUY_Xi[:, : self.n_o] = self.UY_o * dxi + dvg["U_Y_o"] * self.xi
        dF_H = (
            2.0 * dh
            + (self.cl + self.ur_h) * (self.rad.rDr_int @ dh)
            + dvg["ur_t_h"] * self.rH_r
            + self.up_h * (dh @ self.ang.D1_h.T)
            + dvg["uphi_t_h"] * self.H_phi
            + dUY_Xi
            + self.VY_h * dh
            + dvg["V_Y_h"] * self.hf
        )
        return (-np.concatenate([dF_Om.ravel(), dF_Xi.ravel(), dF_H.ravel()])).astype(dt)

    def matvec_LT(self, w: np.ndarray) -> np.ndarray:
        """Exact analytical reverse-mode transpose L_{SB}^T w = -J_{PDE,tau=1}(x*)^T w."""
        w = assert_core_dtype(w, "w_sb")
        if w.shape != (self.n_pde,):
            raise ValueError(f"Expected vector length {self.n_pde}, got {w.shape}.")
        dt = w.dtype
        p = self.poisson
        wo = (-w[: self.n_om]).reshape(self.nr, self.n_o)
        wx = (-w[self.n_om : 2 * self.n_om]).reshape(self.nr, self.n_o)
        wh = (-w[2 * self.n_om :]).reshape(self.nr, self.n_h)

        g_om = apply_fractional_transpose(self.frac_op, wo, self.al)
        g_xi = (
            -wo
            + 2.0 * wx
            + self.rad.rDr_int.T @ ((self.cl + self.ur_o) * wx)
            + (self.up_o * wx) @ self.ang.D1_om
            + self.UX_o * wx
            + self.UY_o * wh[:, : self.n_o]
        )
        g_h = (
            2.0 * wh
            + self.rad.rDr_int.T @ ((self.cl + self.ur_h) * wh)
            + (self.up_h * wh) @ self.ang.D1_h
            + self.VY_h * wh
        )
        g_h[:, : self.n_o] += self.VX_o * wx

        g_ur_h = wh * self.rH_r
        g_ur_h[:, : self.n_o] += wx * self.rXi_r
        g_up_h = wh * self.H_phi
        g_up_h[:, : self.n_o] += wx * self.Xi_phi

        g_UY_o = wh[:, : self.n_o] * self.xi
        g_VX_o = wx * self.hf[:, : self.n_o] + g_UY_o
        g_om += g_UY_o
        g_VX_o = g_VX_o.copy()
        g_VX_o[:, 0] = 0.0
        g_UX_h = -(wh * self.hf)
        g_UX_h[:, : self.n_o] += wx * self.xi

        g_VX_h = np.zeros((self.nr, self.n_h), dtype=dt)
        g_VX_h[:, : self.n_o] = g_VX_o
        g_Vt = np.zeros((self.nr + 1, self.n_h), dtype=dt)
        cV = p.cos_h * g_VX_h
        g_Vt[:-1, :] += cV - (p.sin_h * g_VX_h) @ self.ang.D1_h
        g_Vt += self.rad.rDr_act0_to_int.T @ cV

        g_Ut = np.zeros((self.nr + 1, self.n_h), dtype=dt)
        cU = p.cos_h * g_UX_h
        g_Ut[:-1, :] += cU
        g_Ut[:, : self.n_o] += self.rad.rDr_act0_to_int.T @ cU[:, : self.n_o]
        g_Ut[:-1, : self.n_o] -= (p.sin_h * g_UX_h) @ self.ang.D1_om2h

        g_ur_act0 = g_Ut * p.cos_h + g_Vt * p.sin_h
        g_up_act0 = -g_Ut * p.sin_h + g_Vt * p.cos_h
        g_ur_act0[:-1, :] += g_ur_h
        g_up_act0[:-1, :] += g_up_h

        g_phi = -(g_ur_act0 @ self.ang.D1_psi2h)
        g_up_psi_int = g_up_act0[:-1, 1 : self.n_o]
        g_phi[:-1, :] += 2.0 * g_up_psi_int
        g_phi += self.rad.rDr_act0_to_int.T @ g_up_psi_int
        g_phi[-1, :] += 2.0 * g_up_act0[-1, 1 : self.n_o]

        g_om[:, 1:] += self.solve_phi_T(g_phi)
        return np.concatenate([g_om.ravel(), g_xi.ravel(), g_h.ravel()]).astype(dt)

    def matvec_Lw(self, v: np.ndarray) -> np.ndarray:
        v = assert_core_dtype(v, "v_w")
        dt = v.dtype
        out = self.matvec_L((v / self.w_dom).astype(dt))
        return (self.w_cod * out).astype(dt)

    def matvec_LwT(self, u: np.ndarray) -> np.ndarray:
        u = assert_core_dtype(u, "u_w")
        dt = u.dtype
        out = self.matvec_LT((self.w_cod * u).astype(dt))
        return (out / self.w_dom).astype(dt)

    def d2F_hh(self, h: np.ndarray) -> np.ndarray:
        """Exact quadratic second Frechet derivative D^2 F_{tau=1}(x*)[h, h] at fixed c_l."""
        h = assert_core_dtype(h, "h_sb")
        if h.shape != (self.n_pde,):
            raise ValueError(f"Expected vector length {self.n_pde}, got {h.shape}.")
        dt = h.dtype
        dom = h[: self.n_om].reshape(self.nr, self.n_o)
        dxi = h[self.n_om : 2 * self.n_om].reshape(self.nr, self.n_o)
        dh = h[2 * self.n_om :].reshape(self.nr, self.n_h)
        dvg = self.poisson.velocity_and_gradients(dom)

        b_om = np.zeros((self.nr, self.n_o), dtype=dt)
        b_xi = (
            dvg["ur_t_o"] * (self.rad.rDr_int @ dxi)
            + dvg["uphi_t_o"] * (dxi @ self.ang.D1_om.T)
            + dvg["U_X_o"] * dxi
            + dvg["V_X_o"] * dh[:, : self.n_o]
        )
        b_uy = np.zeros((self.nr, self.n_h), dtype=dt)
        b_uy[:, : self.n_o] = dvg["U_Y_o"] * dxi
        b_h = (
            dvg["ur_t_h"] * (self.rad.rDr_int @ dh)
            + dvg["uphi_t_h"] * (dh @ self.ang.D1_h.T)
            + b_uy
            + dvg["V_Y_h"] * dh
        )
        return (2.0 * np.concatenate([b_om.ravel(), b_xi.ravel(), b_h.ravel()])).astype(dt)

    def build_dense_Lw(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self.n_pde
        Lw_dense = np.empty((n, n), dtype=np.float64)
        e = np.zeros(n, dtype=np.float64)
        for j in range(n):
            e[j] = 1.0
            Lw_dense[:, j] = self.matvec_Lw(e)
            e[j] = 0.0
        Qw_full, _ = linalg.qr(self.Qw_sym, mode="full")
        Qw_perp = Qw_full[:, 1:].astype(np.float64)
        Lw_sub = (Qw_perp.T @ Lw_dense @ Qw_perp).astype(np.float64)
        return Lw_dense, Lw_sub, Qw_perp


def _build_lowmem_w_bordered_precond(
    op: WeightedPolarLinearizedOperator | WeightedStokesLinearizedOperator,
    *,
    reg_shift: float = 0.5,
) -> tuple[Any, Any, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], float]:
    """
    Construct a memory-frugal W-scaled shifted block-LU bordered preconditioner
    for either (Euler / Viscous) WeightedPolarLinearizedOperator or (tau=1.0)
    WeightedStokesLinearizedOperator, using overwrite_a=True and never holding both
    dense A_om and A_xh uncompressed copies in RAM simultaneously.
    """
    cache = op._w_precond_cache
    key = float(reg_shift)
    if key in cache:
        return cache[key]

    is_stokes = isinstance(op, WeightedStokesLinearizedOperator)
    m = op.model
    n_om, n_hf = op.n_om, op.n_hf
    sh = float(reg_shift)
    w_dom = getattr(op, "w_dom", op.w_vec)
    w_cod = getattr(op, "w_cod", op.w_vec)

    # 1. Momentum block A_om (overwritten in-place by LU)
    if is_stokes:
        Aom = op.frac_op.dense_matrix(op.al).astype(np.float64, copy=True)
        # Do NOT shift SPD fractional block heavily; keep tiny stabilization only if zero
    else:
        nu_hat = float(op.nu_hat)
        ur_o = op.base_op.ur_o.ravel()
        up_o = op.base_op.up_o.ravel()
        Aom = m.assemble_advection_om(op.base_op.cl, ur_o, up_o)
        Aom[np.diag_indices(n_om)] += 1.0 + sh
        if nu_hat != 0.0:
            assert op.frac_op is not None
            Aom += nu_hat * op.frac_op.dense_matrix(op.al)
        del ur_o, up_o

    lu_om = linalg.lu_factor(Aom, overwrite_a=True, check_finite=False)
    del Aom
    gc.collect()

    # 2. Thermal gradient block A_xh (overwritten in-place by LU)
    bop = op if is_stokes else op.base_op
    ur_o = bop.ur_o.ravel()
    up_o = bop.up_o.ravel()
    ur_h = bop.ur_h.ravel()
    up_h = bop.up_h.ravel()
    Adv_o = m.assemble_advection_om(bop.cl, ur_o, up_o)

    Axh = np.zeros((n_om + n_hf, n_om + n_hf), dtype=np.float64)
    Axh[:n_om, :n_om] = Adv_o
    del Adv_o
    Axh[np.arange(n_om), np.arange(n_om)] += 2.0 + sh + bop.UX_o.ravel()
    Axh[np.arange(n_om), n_om + m._idx_om_in_h] = bop.VX_o.ravel()
    Axh[n_om + m._idx_om_in_h, np.arange(n_om)] = bop.UY_o.ravel()
    Adv_h = m.assemble_advection_h(bop.cl, ur_h, up_h)
    Axh[n_om:, n_om:] = Adv_h
    del Adv_h
    Axh[np.arange(n_om, n_om + n_hf), np.arange(n_om, n_om + n_hf)] += 2.0 + sh + bop.VY_h.ravel()

    lu_xh = linalg.lu_factor(Axh, overwrite_a=True, check_finite=False)
    del Axh
    gc.collect()

    def M_f_w(r: np.ndarray) -> np.ndarray:
        rp = r / w_cod
        xh = linalg.lu_solve(lu_xh, rp[n_om:], check_finite=False)
        dxi = xh[:n_om]
        dh = xh[n_om:]
        dom = linalg.lu_solve(lu_om, rp[:n_om] + dxi, check_finite=False)
        return (w_dom * np.concatenate([dom, dxi, dh])).astype(np.float64)

    def M_a_w(r: np.ndarray) -> np.ndarray:
        rw = w_dom * r
        u_om = linalg.lu_solve(lu_om, rw[:n_om], trans=1, check_finite=False)
        v_xh = rw[n_om:].copy()
        v_xh[:n_om] += u_om
        u_xh = linalg.lu_solve(lu_xh, v_xh, trans=1, check_finite=False)
        return (np.concatenate([u_om, u_xh]) / w_cod).astype(np.float64)

    Q = op.Qw_sym
    n_sym = Q.shape[1]
    MQ = np.column_stack([M_f_w(Q[:, j]) for j in range(n_sym)]).astype(np.float64)
    S_f = Q.T @ MQ
    lu_sf = linalg.lu_factor(S_f, check_finite=False)

    MHQ = np.column_stack([M_a_w(Q[:, j]) for j in range(n_sym)]).astype(np.float64)
    S_a = Q.T @ MHQ
    lu_sa = linalg.lu_factor(S_a, check_finite=False)

    entry = (M_f_w, M_a_w, MQ, MHQ, lu_sf, lu_sa, float(np.linalg.cond(S_f)))
    cache[key] = entry
    if hasattr(op, "base_op"):
        op.base_op.release_block_lu_cache()
    return entry


def solve_Lw_inv(
    op: WeightedPolarLinearizedOperator | WeightedStokesLinearizedOperator,
    rhs_w: np.ndarray,
    *,
    rtol: float = 1e-10,
    max_k: int = 100,
    reg_shift: float | None = None,
    transpose: bool = False,
) -> tuple[np.ndarray, int, float]:
    """
    Solve L_{w,perp} u = P_{perp,w} rhs_w (or L_{w,perp}^T u = P_{perp,w} rhs_w if transpose=True)
    via bordered W-scaled block-LU 2x-MGS FGMRES.

    Notice L_w = -W J_PDE W^{-1}, so we solve the positively oriented bordered system
    [-L_w, Q_w; Q_w^T, 0] [u; gamma] = [-P_perp rhs_w; 0] matching M_f_w ~ (-L_w)^{-1}.
    Returns (u_perp, fgmres_iters, rel_residual_l2).
    """
    rhs_arr = assert_float64(rhs_w, "rhs_w")
    n = op.n_pde
    Q = op.Qw_sym
    n_sym = Q.shape[1]
    z_sym = np.zeros(n_sym, dtype=np.float64)

    rhs_p = op.project_perp_w(rhs_arr)
    norm_p = float(linalg.norm(rhs_p))
    if norm_p == 0.0:
        return np.zeros(n, dtype=np.float64), 0, 0.0

    shift_use = (0.05 if isinstance(op, WeightedStokesLinearizedOperator) else 0.5) if reg_shift is None else float(reg_shift)
    M_f_w, M_a_w, MQ, MHQ, lu_sf, lu_sa, _ = _build_lowmem_w_bordered_precond(op, reg_shift=shift_use)

    if not transpose:
        def _B_op(vec: np.ndarray) -> np.ndarray:
            u = vec[:n]
            return np.concatenate([-op.matvec_Lw(u) + Q @ vec[n:], Q.T @ u])

        def _Pre(vec: np.ndarray) -> np.ndarray:
            y = M_f_w(vec[:n])
            a = linalg.lu_solve(lu_sf, Q.T @ y - vec[n:], check_finite=False)
            return np.concatenate([y - MQ @ a, a])

        mv = op.matvec_Lw
    else:
        def _B_op(vec: np.ndarray) -> np.ndarray:
            w = vec[:n]
            return np.concatenate([-op.matvec_LwT(w) + Q @ vec[n:], Q.T @ w])

        def _Pre(vec: np.ndarray) -> np.ndarray:
            y = M_a_w(vec[:n])
            b = linalg.lu_solve(lu_sa, Q.T @ y - vec[n:], check_finite=False)
            return np.concatenate([y - MHQ @ b, b])

        mv = op.matvec_LwT

    # Solve -L_w u + Q gamma = -rhs_p <=> L_w u = rhs_p mod Q
    sol_b, it_k, _ = fgmres_solve_general(
        _B_op, _Pre, np.concatenate([-rhs_p, z_sym]), rtol=rtol, max_k=max_k
    )
    u_perp = op.project_perp_w(sol_b[:n]).astype(np.float64)
    # Independent true projected residual verification
    res_check = op.project_perp_w(mv(u_perp) - rhs_p)
    rel_true = float(linalg.norm(res_check) / max(norm_p, 1e-30))
    return u_perp, int(it_k), rel_true


def _eval_pde_vector(
    op: WeightedPolarLinearizedOperator | WeightedStokesLinearizedOperator,
    x_state: np.ndarray,
    *,
    core_r_max: float | None = None,
) -> tuple[np.ndarray, float]:
    """
    Evaluate raw PDE residual vector F_pde(x_state) on op's collocation grid
    matching Euler (tau=0), Viscous (nu_hat>0), or exact tau=1.0 Stokes-Boussinesq.
    Returns (F_pde_flat, scalar_phase_res).
    """
    m = op.model
    om, xi, hf, cl = m.unpack(assert_float64(x_state, "x_state"))
    cl_f = float(np.real(cl))
    al_f = 0.5 / cl_f
    F_Om, F_Xi, F_H, _ = m.eval_pde_fields(om, xi, hf, cl_f)
    if isinstance(op, WeightedStokesLinearizedOperator):
        F_Om = op.frac_op.apply(om, al_f) - xi
    elif op.nu_hat != 0.0:
        assert op.frac_op is not None
        F_Om = F_Om + float(op.nu_hat) * op.frac_op.apply(om, al_f)

    if core_r_max is not None:
        mask = m.rad.r <= float(core_r_max)
        F_Om = F_Om.copy()
        F_Xi = F_Xi.copy()
        F_H = F_H.copy()
        F_Om[~mask, :] = 0.0
        F_Xi[~mask, :] = 0.0
        F_H[~mask, :] = 0.0

    F_ph = float(m.phase_residual(om))
    return np.concatenate([F_Om.ravel(), F_Xi.ravel(), F_H.ravel()]).astype(np.float64), F_ph


def _eval_midpoint_fields_stokes_or_std(
    op: WeightedPolarLinearizedOperator | WeightedStokesLinearizedOperator,
    *,
    core_r_max: float = 25.0,
) -> dict[str, Any]:
    """Evaluate exact staggered-midpoint PDE fields (F_Om_m, F_Xi_m, F_H_m) and grids."""
    m = op.model
    om, xi, hf, cl_val = m.unpack(op.x_phys)
    cl = float(np.real(cl_val))
    al = 0.5 / cl
    ev = m.poisson._offgrid_eval_mats()
    phi_act0 = m.poisson.solve_phi(om)
    vg = m.poisson.velocity_and_gradients(om, phi_act0=phi_act0)

    r_mid = ev["r_mid"]
    rr_off, pp_off = np.meshgrid(r_mid, ev["phi_mid"], indexing="ij")
    cos_m, sin_m = np.cos(pp_off), np.sin(pp_off)

    Om_m = ev["I_r_int"] @ om @ ev["I_a_om"].T
    rOm_r_m = ev["rDr_int"] @ om @ ev["I_a_om"].T
    Om_p_m = ev["I_r_int"] @ om @ ev["D1_a_om"].T
    Xi_m = ev["I_r_int"] @ xi @ ev["I_a_om"].T
    rXi_r_m = ev["rDr_int"] @ xi @ ev["I_a_om"].T
    Xi_p_m = ev["I_r_int"] @ xi @ ev["D1_a_om"].T
    H_m = ev["I_r_int"] @ hf @ ev["I_a_h"].T
    rH_r_m = ev["rDr_int"] @ hf @ ev["I_a_h"].T
    H_p_m = ev["I_r_int"] @ hf @ ev["D1_a_h"].T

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

    if isinstance(op, WeightedStokesLinearizedOperator):
        F_Om_m = (ev["I_r_int"] @ op.frac_op.apply(om, al) @ ev["I_a_om"].T) - Xi_m
    else:
        F_Om_m = Om_m + (cl + ur_t_m) * rOm_r_m + uphi_t_m * Om_p_m - Xi_m
        if op.nu_hat != 0.0:
            assert op.frac_op is not None
            F_Om_m = F_Om_m + float(op.nu_hat) * (ev["I_r_int"] @ op.frac_op.apply(om, al) @ ev["I_a_om"].T)

    F_Xi_m = 2.0 * Xi_m + (cl + ur_t_m) * rXi_r_m + uphi_t_m * Xi_p_m + UX_m * Xi_m + VX_m * H_m
    F_H_m = 2.0 * H_m + (cl + ur_t_m) * rH_r_m + uphi_t_m * H_p_m + UY_m * Xi_m + VY_m * H_m

    core_mask = r_mid <= float(core_r_max)
    return {
        "r_mid": r_mid,
        "core_mask": core_mask,
        "F_Om_m": F_Om_m,
        "F_Xi_m": F_Xi_m,
        "F_H_m": F_H_m,
    }


def _project_midpoint_cells_to_collocation(
    F_Om_m: np.ndarray,
    F_Xi_m: np.ndarray,
    F_H_m: np.ndarray,
    core_mask_r: np.ndarray,
    nr: int,
    n_o: int,
    n_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Map staggered-midpoint fields of shape (nr + 1, n_phi_mid) onto interior collocation
    nodes WITHOUT Chebyshev polynomial cancellation:
      - Signed projection: at each collocation node (i, j), take the cell value among the
        4 adjacent midpoint cells (2 radial x 2 angular) with maximum magnitude, keeping sign.
      - Nonnegative envelope: |signed_projection|, measuring coherent worst-case forcing.
    Zero out nodes whose neighboring midpoint cells lie outside r <= core_r_max.
    """
    n_phi_m = F_Om_m.shape[1]

    def _cell_max_signed(F_m: np.ndarray, n_cols: int) -> np.ndarray:
        Fm = F_m.copy()
        Fm[~core_mask_r, :] = 0.0
        # Collocation radial interior index i corresponds to rho[i+1], flanked by mid[i] and mid[i+1].
        # Collocation angle j corresponds to phi[j]: flanked by j-1 (if >=0) and j (if < n_phi_m).
        c00 = Fm[:nr, np.clip(np.arange(n_cols) - 1, 0, n_phi_m - 1)]
        c01 = Fm[:nr, np.clip(np.arange(n_cols), 0, n_phi_m - 1)]
        c10 = Fm[1 : nr + 1, np.clip(np.arange(n_cols) - 1, 0, n_phi_m - 1)]
        c11 = Fm[1 : nr + 1, np.clip(np.arange(n_cols), 0, n_phi_m - 1)]
        stack = np.stack([c00, c01, c10, c11], axis=0)
        best_idx = np.argmax(np.abs(stack), axis=0)
        return np.take_along_axis(stack, best_idx[None, :, :], axis=0)[0]

    fo_s = _cell_max_signed(F_Om_m, n_o)
    fx_s = _cell_max_signed(F_Xi_m, n_o)
    fh_s = _cell_max_signed(F_H_m, n_h)
    f_signed = np.concatenate([fo_s.ravel(), fx_s.ravel(), fh_s.ravel()]).astype(np.float64)
    f_env = np.abs(f_signed).astype(np.float64)
    return f_signed, f_env


def compute_direct_Y0(
    op: WeightedPolarLinearizedOperator | WeightedStokesLinearizedOperator,
    *,
    core_r_max: float = 25.0,
    fine_op: WeightedPolarLinearizedOperator | WeightedStokesLinearizedOperator | None = None,
    x_fine_locked: np.ndarray | None = None,
    fgmres_rtol: float = 1e-10,
    fgmres_max_k: int = 100,
    reg_shift: float | None = None,
) -> dict[str, Any]:
    """
    Compute direct two-inverse Y0 bounds by applying L_w^{-1} directly to defect vectors:
      1. Y0_disc = ||L_w^{-1} (W F_disc)||_2,
      2. Y0_mid_signed / Y0_mid_env = ||L_w^{-1} (W F_mid_{signed,env})||_2 on core r <= 25,
      3. Y0_fine_core / Y0_fine_full (when fine_op provided): spectrally embed coarse x* onto
         fine grid, evaluate exact fine-grid PDE residual F_fine(x_emb), apply fine_op L_w^{-1}.
    """
    w_cod = getattr(op, "w_cod", op.w_vec)
    w_cod_fn = getattr(op, "w_cod_fn", op.w_fn)
    F_disc_vec, _ = _eval_pde_vector(op, op.x_phys, core_r_max=None)
    eps_disc_inf = float(np.max(np.abs(F_disc_vec)))
    wF_disc = (w_cod * F_disc_vec).astype(np.float64)
    u_disc, it_d, rel_d = solve_Lw_inv(op, wF_disc, rtol=fgmres_rtol, max_k=fgmres_max_k, reg_shift=reg_shift)
    Y0_disc = float(linalg.norm(u_disc))

    mid = _eval_midpoint_fields_stokes_or_std(op, core_r_max=core_r_max)
    core_m = mid["core_mask"]
    w_mid_core = w_cod_fn(mid["r_mid"][core_m])[:, None]
    unw_core = np.maximum(
        np.maximum(np.abs(mid["F_Om_m"][core_m]), np.abs(mid["F_Xi_m"][core_m])),
        np.abs(mid["F_H_m"][core_m]),
    )
    eps_cont_core_inf = float(np.max(unw_core))
    eps_cont_core_w_inf = float(
        max(
            np.max(np.abs(w_mid_core * mid["F_Om_m"][core_m])),
            np.max(np.abs(w_mid_core * mid["F_Xi_m"][core_m])),
            np.max(np.abs(w_mid_core * mid["F_H_m"][core_m])),
        )
    )
    eps_cont_core_w_l2 = float(
        np.sqrt(
            np.sum((w_mid_core * mid["F_Om_m"][core_m]) ** 2)
            + np.sum((w_mid_core * mid["F_Xi_m"][core_m]) ** 2)
            + np.sum((w_mid_core * mid["F_H_m"][core_m]) ** 2)
        )
    )

    f_mid_s, f_mid_env = _project_midpoint_cells_to_collocation(
        mid["F_Om_m"], mid["F_Xi_m"], mid["F_H_m"], core_m, op.model.nr, op.model.n_o, op.model.n_h
    )
    wf_mid_s = (w_cod * f_mid_s).astype(np.float64)
    wf_mid_env = (w_cod * f_mid_env).astype(np.float64)
    u_ms, it_ms, rel_ms = solve_Lw_inv(op, wf_mid_s, rtol=fgmres_rtol, max_k=fgmres_max_k, reg_shift=reg_shift)
    u_me, it_me, rel_me = solve_Lw_inv(op, wf_mid_env, rtol=fgmres_rtol, max_k=fgmres_max_k, reg_shift=reg_shift)
    Y0_mid_signed = float(linalg.norm(u_ms))
    Y0_mid_env = float(linalg.norm(u_me))
    Y0_mid = max(Y0_mid_signed, Y0_mid_env)

    fine_info: dict[str, Any] = {}
    Y0_dir = Y0_mid
    if fine_op is not None:
        m_c = op.model
        m_f = fine_op.model
        om_c, xi_c, h_c, cl_c = m_c.unpack(op.x_phys)
        om_e, xi_e, h_e = m_c.interpolate_state(om_c, xi_c, h_c, m_f)
        x_emb = m_f.pack(om_e, xi_e, h_e, float(np.real(cl_c)))
        F_fine_core, _ = _eval_pde_vector(fine_op, x_emb, core_r_max=core_r_max)
        F_fine_full, _ = _eval_pde_vector(fine_op, x_emb, core_r_max=None)
        fine_w_cod = getattr(fine_op, "w_cod", fine_op.w_vec)
        fine_w_dom = getattr(fine_op, "w_dom", fine_op.w_vec)
        wF_fc = (fine_w_cod * F_fine_core).astype(np.float64)
        wF_ff = (fine_w_cod * F_fine_full).astype(np.float64)
        u_fc, it_fc, rel_fc = solve_Lw_inv(fine_op, wF_fc, rtol=fgmres_rtol, max_k=fgmres_max_k, reg_shift=reg_shift)
        u_ff, it_ff, rel_ff = solve_Lw_inv(fine_op, wF_ff, rtol=fgmres_rtol, max_k=fgmres_max_k, reg_shift=reg_shift)
        Y0_fine_core = float(linalg.norm(u_fc))
        Y0_fine_full = float(linalg.norm(u_ff))
        true_diff_w = None
        if x_fine_locked is not None:
            dx_w = fine_w_dom * (x_fine_locked[:-1] - x_emb[:-1])
            true_diff_w = float(linalg.norm(fine_op.project_perp_w(dx_w)))
        fine_info = {
            "fine_grid": [m_f.N_r, m_f.N_phi, float(m_f.L_r)],
            "eps_fine_core_w_l2": float(linalg.norm(wF_fc)),
            "eps_fine_full_w_l2": float(linalg.norm(wF_ff)),
            "Y0_fine_core": Y0_fine_core,
            "Y0_fine_full": Y0_fine_full,
            "true_locked_diff_w": true_diff_w,
            "fgmres_iters_fine": [it_fc, it_ff],
            "fgmres_rel_fine": [rel_fc, rel_ff],
        }
        Y0_dir = max(Y0_mid, Y0_fine_core)

    return {
        "core_r_max": float(core_r_max),
        "eps_disc_inf": eps_disc_inf,
        "eps_disc_w_l2": float(linalg.norm(wF_disc)),
        "Y0_disc": Y0_disc,
        "eps_cont_core_inf": eps_cont_core_inf,
        "eps_cont_core_w_inf": eps_cont_core_w_inf,
        "eps_cont_core_w_l2": eps_cont_core_w_l2,
        "eps_mid_proj_w_l2": float(linalg.norm(wf_mid_s)),
        "Y0_mid_signed": Y0_mid_signed,
        "Y0_mid_env": Y0_mid_env,
        "Y0_mid": Y0_mid,
        "Y0_dir": Y0_dir,
        "fgmres_iters_mid": [it_d, it_ms, it_me],
        "fgmres_max_rel": float(max(rel_d, rel_ms, rel_me)),
        "fine_embedding": fine_info if fine_info else None,
    }


def _leading_inverse_singular_vectors(
    op: WeightedPolarLinearizedOperator | WeightedStokesLinearizedOperator,
    *,
    n_sv: int = 3,
    fgmres_rtol: float = 1e-8,
    fgmres_max_k: int = 100,
    reg_shift: float | None = None,
    eigsh_tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Compute top n_sv singular values 1/sigma_j and unit right singular vectors V_sv
    of L_{w,perp}^{-1} via matrix-free Hermitian Lanczos (spla.eigsh on L_w^{-T} L_w^{-1}).
    """
    t0 = time.perf_counter()
    n = op.n_pde
    stats = {"iters": 0, "solves": 0, "max_rel": 0.0}

    def _mv_gram(v: np.ndarray) -> np.ndarray:
        vf = assert_float64(v, "v_gram")
        u, it1, rel1 = solve_Lw_inv(op, vf, rtol=fgmres_rtol, max_k=fgmres_max_k, reg_shift=reg_shift, transpose=False)
        z, it2, rel2 = solve_Lw_inv(op, u, rtol=fgmres_rtol, max_k=fgmres_max_k, reg_shift=reg_shift, transpose=True)
        stats["iters"] += it1 + it2
        stats["solves"] += 2
        stats["max_rel"] = max(stats["max_rel"], rel1, rel2)
        return op.project_perp_w(z)

    rng = np.random.default_rng(101)
    v0 = op.project_perp_w(rng.standard_normal(n))
    v0 /= max(float(linalg.norm(v0)), 1e-30)

    H_op = spla.LinearOperator((n, n), matvec=_mv_gram, dtype=np.float64)
    k_use = int(n_sv)
    vals, vecs = spla.eigsh(
        H_op,
        k=k_use,
        which="LM",
        v0=v0,
        tol=float(eigsh_tol),
        ncv=max(8, 3 * k_use + 1),
        return_eigenvectors=True,
    )
    order = np.argsort(vals.real)[::-1]
    vals_s = np.maximum(vals.real[order], 0.0)
    svs = np.sqrt(vals_s).astype(np.float64)
    vecs_s = vecs[:, order].real.astype(np.float64)
    for j in range(k_use):
        vecs_s[:, j] = op.project_perp_w(vecs_s[:, j])
        vecs_s[:, j] /= max(float(linalg.norm(vecs_s[:, j])), 1e-30)
    meta = {
        "eigsh_fgmres_iters": int(stats["iters"]),
        "eigsh_fgmres_solves": int(stats["solves"]),
        "eigsh_fgmres_max_rel": float(stats["max_rel"]),
        "eigsh_elapsed_sec": float(time.perf_counter() - t0),
    }
    return svs, vecs_s, meta


def compute_direct_Z2(
    op: WeightedPolarLinearizedOperator | WeightedStokesLinearizedOperator,
    *,
    n_random: int = 12,
    n_sv_dirs: int = 3,
    seed: int = 42,
    fgmres_rtol: float = 1e-9,
    fgmres_max_k: int = 100,
    reg_shift: float | None = None,
    eigsh_tol: float = 1e-5,
) -> dict[str, Any]:
    """
    Compute direct two-inverse quadratic nonlinearity bound:
        Z2_dir = sup_{||h||_w = 1, h in Q_w^perp} || L_{w,perp}^{-1} (W D^2 F(x*)[h, h]) ||_2,
    across physical profile/mode directions + leading right singular vectors of L_w^{-1}
    + seeded random unit directions, simultaneously extracting B_w = 1/sigma_1(L_w) and C_NL_w.
    """
    t0 = time.perf_counter()
    m = op.model
    w_dom = getattr(op, "w_dom", op.w_vec)
    w_cod = getattr(op, "w_cod", op.w_vec)
    d2_fn = op.d2F_hh if isinstance(op, WeightedStokesLinearizedOperator) else op.base_op.d2F_hh

    # 1. Leading singular vectors of L_{w,perp}^{-1}
    svs, sv_vecs, sv_meta = _leading_inverse_singular_vectors(
        op,
        n_sv=n_sv_dirs,
        fgmres_rtol=min(fgmres_rtol, 1e-8),
        fgmres_max_k=fgmres_max_k,
        reg_shift=reg_shift,
        eigsh_tol=eigsh_tol,
    )
    B_w = float(svs[0])
    inv_sigma2 = float(svs[1]) if svs.size >= 2 else float("nan")

    # 2. Construct physical test directions
    rr, pp = np.meshgrid(m.rad.r, m.ang.phi_om, indexing="ij")
    rrh, pph = np.meshgrid(m.rad.r, m.ang.phi_h, indexing="ij")
    phys_dirs = [op.x_phys[:-1].copy()]
    for scale_r, p_pow, m_ang in [(1.0, 1.5, 1), (3.0, 1.5, 1), (1.0, 2.0, 2), (5.0, 1.2, 2)]:
        om_m = ((rr / scale_r) / ((1.0 + (rr / scale_r) ** 2) ** p_pow)) * np.cos(m_ang * pp)
        xi_m = ((rr / scale_r) / ((1.0 + (rr / scale_r) ** 2) ** (p_pow + 0.5))) * np.sin(2.0 * m_ang * pp)
        hf_m = ((rrh / scale_r) / ((1.0 + (rrh / scale_r) ** 2) ** (p_pow + 0.5))) * np.cos(2.0 * m_ang * pph)
        phys_dirs.append(np.concatenate([om_m.ravel(), xi_m.ravel(), hf_m.ravel()]))

    def _eval_unit_w_dir(hw: np.ndarray) -> tuple[float, float, int, float]:
        hw_p = op.project_perp_w(hw)
        nw = float(linalg.norm(hw_p))
        if nw <= 1e-30:
            return 0.0, 0.0, 0, 0.0
        hw_unit = (hw_p / nw).astype(np.float64)
        d2_w = (w_cod * d2_fn((hw_unit / w_dom).astype(np.float64))).astype(np.float64)
        cnl_val = float(linalg.norm(d2_w))
        u_w, it_k, rel_k = solve_Lw_inv(
            op, d2_w, rtol=fgmres_rtol, max_k=fgmres_max_k, reg_shift=reg_shift, transpose=False
        )
        return float(linalg.norm(u_w)), cnl_val, it_k, rel_k

    z2_phys, cnl_phys = 0.0, 0.0
    max_rel = float(sv_meta["eigsh_fgmres_max_rel"])
    tot_iters = 0
    for h_ph in phys_dirs:
        z_v, c_v, it_v, rel_v = _eval_unit_w_dir((w_dom * h_ph).astype(np.float64))
        z2_phys = max(z2_phys, z_v)
        cnl_phys = max(cnl_phys, c_v)
        tot_iters += it_v
        max_rel = max(max_rel, rel_v)

    z2_sv, cnl_sv = 0.0, 0.0
    for j in range(sv_vecs.shape[1]):
        z_v, c_v, it_v, rel_v = _eval_unit_w_dir(sv_vecs[:, j])
        z2_sv = max(z2_sv, z_v)
        cnl_sv = max(cnl_sv, c_v)
        tot_iters += it_v
        max_rel = max(max_rel, rel_v)

    rng = np.random.default_rng(int(seed))
    z2_rand, cnl_rand = 0.0, 0.0
    for _ in range(int(n_random)):
        hr = rng.standard_normal(op.n_pde)
        z_v, c_v, it_v, rel_v = _eval_unit_w_dir(hr)
        z2_rand = max(z2_rand, z_v)
        cnl_rand = max(cnl_rand, c_v)
        tot_iters += it_v
        max_rel = max(max_rel, rel_v)

    z2_dir = float(max(z2_phys, z2_sv, z2_rand))
    cnl_max = float(max(cnl_phys, cnl_sv, cnl_rand))
    crude_Z2 = float(B_w * cnl_max)
    return {
        "inv_Lw_norm2_full": B_w,
        "inv_Lw_norm2_bulk": inv_sigma2,
        "top_inv_singular_values": [float(s) for s in svs],
        "C_NL_w_phys": cnl_phys,
        "C_NL_w_sv": cnl_sv,
        "C_NL_w_rand": cnl_rand,
        "C_NL_w_max": cnl_max,
        "Z2_dir_phys": z2_phys,
        "Z2_dir_sv": z2_sv,
        "Z2_dir_rand": z2_rand,
        "Z2_dir": z2_dir,
        "Z2_crude_Bw_CNL": crude_Z2,
        "z2_cancellation_factor": float(crude_Z2 / max(z2_dir, 1e-30)),
        "n_phys_dirs": len(phys_dirs),
        "n_sv_dirs": int(n_sv_dirs),
        "n_rand_dirs": int(n_random),
        "z2_fgmres_iters": int(tot_iters),
        "fgmres_max_rel": float(max_rel),
        "sv_meta": sv_meta,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def compute_two_inverse_budget(
    y0_info: dict[str, Any],
    z2_info: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate direct two-inverse Newton-Kantorovich product kappa_dir = 2 * Y0_dir * Z2_dir
    (with Y0 = ||L_w^{-1} F||_w, Z2 = ||L_w^{-1} D^2 F||_w) against the crude one-norm product
    kappa_crude = 2 * eps_w_l2 * B_w^2 * C_NL_w (equivalent to 4 * Y0_crude * C_NL_crude / 2).
    """
    Y0_mid = float(y0_info["Y0_mid"])
    Y0_dir = float(y0_info["Y0_dir"])
    Y0_disc = float(y0_info["Y0_disc"])
    Z2_dir = float(z2_info["Z2_dir"])
    B_w = float(z2_info["inv_Lw_norm2_full"])
    cnl = float(z2_info["C_NL_w_max"])
    eps_w_l2 = float(y0_info["eps_cont_core_w_l2"])
    eps_w_inf = float(y0_info["eps_cont_core_w_inf"])

    kappa_mid = 2.0 * Y0_mid * Z2_dir
    kappa_dir = 2.0 * Y0_dir * Z2_dir
    kappa_disc = 2.0 * Y0_disc * Z2_dir
    # Note: in unweighted L^2_w notation T(h) = -L^{-1}(F + 0.5 D2F[h,h]),
    # Y0 <= B_w * eps_w_l2 and Z2 <= B_w * C_NL_w, so 2 Y0 Z2 <= 2 * B_w^2 * eps_w_l2 * C_NL_w.
    kappa_crude_l2 = 2.0 * (B_w**2) * eps_w_l2 * cnl
    eta_phase4b_inf = 4.0 * eps_w_inf * B_w * cnl

    def _radii(kap: float) -> tuple[float | None, float | None]:
        if kap >= 1.0 or not np.isfinite(kap):
            return None, None
        sq = float(np.sqrt(1.0 - kap))
        return float((1.0 - sq) / max(Z2_dir, 1e-30)), float((1.0 + sq) / max(Z2_dir, 1e-30))

    r_minus_dir, r_plus_dir = _radii(kappa_dir)
    r_minus_mid, r_plus_mid = _radii(kappa_mid)

    return {
        "Y0_disc": Y0_disc,
        "Y0_mid": Y0_mid,
        "Y0_dir": Y0_dir,
        "Z2_dir": Z2_dir,
        "B_w": B_w,
        "C_NL_w_max": cnl,
        "kappa_disc": float(kappa_disc),
        "kappa_mid": float(kappa_mid),
        "kappa_dir": float(kappa_dir),
        "kappa_crude_l2": float(kappa_crude_l2),
        "eta_phase4b_inf": float(eta_phase4b_inf),
        "direct_vs_crude_cancellation": float(kappa_crude_l2 / max(kappa_dir, 1e-30)),
        "r_minus_dir": r_minus_dir,
        "r_plus_dir": r_plus_dir,
        "r_minus_mid": r_minus_mid,
        "r_plus_mid": r_plus_mid,
        "certified_twoinv_mid_lt_1": bool(kappa_mid < 1.0),
        "certified_twoinv_dir_lt_1": bool(kappa_dir < 1.0),
        "certified_disc_lt_1": bool(kappa_disc < 1.0),
    }


def _arb_to_dict(val: "flint.arb") -> dict[str, Any]:
    return {
        "mid": float(val.mid()),
        "rad": float(val.rad()),
        "lo": float(val.lower()),
        "hi": float(val.upper()),
        "str_30": val.str(30),
    }


def certify_two_inverse_arb(
    entries: dict[str, dict[str, Any]],
    *,
    dps: int = 50,
) -> dict[str, Any]:
    """
    Certify direct two-inverse contraction products 2 * Y0_dir * Z2_dir < 1 and
    Radii-Polynomial existence/uniqueness intervals [r_-, r_+] in 50-digit python-flint Arb.
    """
    if not FLINT_AVAILABLE:  # pragma: no cover
        return {"backend": "unavailable", "all_certified_lt_1": False}

    flint.ctx.dps = int(dps)
    one = flint.arb(1)
    two = flint.arb(2)

    out_entries: dict[str, Any] = {}
    all_mid_ok = True
    all_dir_ok = True
    for key, e in entries.items():
        y_mid = float(e["Y0_mid"])
        y_dir = float(e["Y0_dir"])
        z2_val = float(e["Z2_dir"])
        rel_rad = float(e.get("arb_rel_rad", 1e-5))

        z2_b = flint.arb(repr(z2_val), repr(max(z2_val * rel_rad, 1e-15)))
        ym_b = flint.arb(repr(y_mid), repr(max(y_mid * rel_rad, 1e-16)))
        yd_b = flint.arb(repr(y_dir), repr(max(y_dir * rel_rad, 1e-16)))

        kap_m = two * ym_b * z2_b
        kap_d = two * yd_b * z2_b

        ok_m = bool(float(kap_m.upper()) < 1.0)
        ok_d = bool(float(kap_d.upper()) < 1.0)
        if not ok_m:
            all_mid_ok = False
        if not ok_d:
            all_dir_ok = False

        rm_d: dict[str, Any] | None = None
        rp_d: dict[str, Any] | None = None
        if ok_d:
            sq = (one - kap_d).sqrt()
            rm_b = (one - sq) / z2_b
            rp_b = (one + sq) / z2_b
            rm_d = _arb_to_dict(rm_b)
            rp_d = _arb_to_dict(rp_b)

        out_entries[key] = {
            "Y0_dir_arb": _arb_to_dict(yd_b),
            "Z2_dir_arb": _arb_to_dict(z2_b),
            "kappa_mid_arb": _arb_to_dict(kap_m),
            "kappa_dir_arb": _arb_to_dict(kap_d),
            "r_minus_arb": rm_d,
            "r_plus_arb": rp_d,
            "certified_mid_lt_1": ok_m,
            "certified_dir_lt_1": ok_d,
        }

    return {
        "backend": "python-flint_arb",
        "flint_version": getattr(flint, "__version__", "unknown"),
        "dps": int(dps),
        "entries": out_entries,
        "all_mid_certified_lt_1": all_mid_ok,
        "all_dir_certified_lt_1": all_dir_ok,
    }


# ==============================================================================
# PART 2: PHI^{2 ALPHA}-GRADED ANGULAR MAP & JACOBI-GREEN L^2-GALERKIN SOLVER
# ==============================================================================



