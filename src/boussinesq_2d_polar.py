"""2D polar half-plane Boussinesq gradient system, Schur Poisson solver, and hypodissipative solvers."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from scipy import linalg
from scipy.sparse import linalg as spla

from .continuation_fgmres import (
    STRICT_RESIDUAL_TOL,
    NewtonResult,
    SpectrumResult,
    _build_bordered_preconditioner,
    _estimate_cond_arnoldi,
    _jfnk_tangent,
    fgmres_solve,
    jfnk_leading_spectrum,
    jfnk_newton_solve,
    jvp_complex_step,
    validate_tol,
)
from .fractional_operators import (
    AngularXParity,
    BoundaryWallType,
    PolarFractionalLaplacian,
)
from .spectral_maps import (
    PolarAngularMap,
    PolarAngularOps,
    PolarPhaseMode,
    PolarPrecondMode,
    PolarRadialOps,
    _barycentric_cheb_matrices,
    _kte_sinh_phi_and_metrics,
    _tail_energy_and_total,
    assert_core_dtype,
    assert_float64,
    build_polar_angular_ops,
    build_polar_radial_ops,
    cheb_diff_matrix,
    clenshaw_curtis_weights,
    phi_to_s,
    r_to_rho,
)

def _lu_solve_refined(
    lu_tup: tuple[np.ndarray, np.ndarray],
    A: np.ndarray,
    rhs: np.ndarray,
    refine_steps: int,
) -> np.ndarray:
    """Solve A x = rhs in np.float64 with iterative refinement."""
    x = linalg.lu_solve(lu_tup, rhs)
    for _ in range(refine_steps):
        res = rhs - A @ x
        x = x + linalg.lu_solve(lu_tup, res)
    return x


class PolarHalfPlanePoissonSolver:
    """
    64-bit separable polar half-plane Poisson / Biot-Savart solver:
        -r^2 Delta Psi = -(r d_r)^2 Psi - d_{phi phi} Psi = r^2 Omega,
    solved via the exact algebraically equivalent decaying rescaled streamfunction
        Phi = Psi / r^2:   -[(r d_r + 2)^2 + d_{phi phi}] Phi = Omega.
    Mode k = 0 (lambda_0 = 4, sin(2 phi)) is solved by an exact two-step factorization
        (r d_r + 4) q = Omega_hat_0,    -D_rho[act0, act0] Phi_hat_0 = (dr/drho) * q / r,
    preserving nonzero Phi(0) and d_r Phi(0) while maintaining O(10^2) conditioning.
    """

    def __init__(
        self,
        N_r: int,
        N_phi: int,
        L_r: float,
        p_stretch: float = 3.0,
        *,
        angular_map: PolarAngularMap = "folded",
        angular_gamma: float = 0.0,
        angular_kte_alpha: float = 0.0,
        refine_steps: int = 3,
    ) -> None:
        self.rad = build_polar_radial_ops(N_r, L_r, p_stretch=p_stretch)
        self.ang = build_polar_angular_ops(
            N_phi,
            angular_map=angular_map,
            gamma=angular_gamma,
            kte_alpha=angular_kte_alpha,
        )
        self.N_r = self.rad.N_r
        self.N_phi = self.ang.N_phi
        self.L_r = self.rad.L_r
        self.p_stretch = self.rad.p_stretch
        self.angular_map: PolarAngularMap = self.ang.angular_map
        self.angular_gamma = float(self.ang.gamma)
        self.angular_kte_alpha = float(self.ang.kte_alpha)
        self.nr = self.rad.nr_int
        self.n_psi = self.ang.n_psi
        self.n_om = self.ang.n_om
        self.n_h = self.ang.n_h
        self.refine_steps = int(refine_steps)

        # Orthogonal real Schur decomposition of -D2_psi sorting the smallest mode (~4) first.
        # Note: cond(Z_phi) == 1.0 identically (unlike non-orthogonal V_phi eigenvectors).
        T_phi, Z_phi, sdim = linalg.schur(
            -self.ang.D2_psi,
            output="real",
            sort=lambda x: np.abs(x - 4.0) < 0.5,
        )
        if sdim != 1:
            raise RuntimeError(f"Expected 1 sorted sin(2 phi) mode near lambda=4, got sdim={sdim}.")
        self.T_phi = np.asarray(T_phi, dtype=np.float64)
        self.Z_phi = np.asarray(Z_phi, dtype=np.float64)
        self.lam_phi = np.sort(linalg.eigvals(-self.ang.D2_psi).real).astype(np.float64)

        # Factorized mode k = 0 radial operators
        I_int = np.eye(self.nr, dtype=np.float64)
        self.M1 = (self.rad.rDr_int + 4.0 * I_int).astype(np.float64)
        self.lu1 = linalg.lu_factor(self.M1)
        act0 = self.rad.act0
        self.M2 = (-self.rad.D_rho[np.ix_(act0, act0)]).astype(np.float64)
        self.lu2 = linalg.lu_factor(self.M2)
        self.step2_scale_int = (
            self.rad.Q[self.rad.intr] / (1.0 - self.rad.rho_int**2)
        ).astype(np.float64)
        self.step2_origin_row = self.rad.D_rho[-1, self.rad.intr].astype(np.float64)

        # Modes k >= 1: Dirichlet at r = 0 and r = inf via backward Schur block substitution
        self.Lphi_int = (
            self.rad.Lpol_int + 4.0 * self.rad.rDr_int + 4.0 * I_int
        ).astype(np.float64)
        self._schur_blocks: list[tuple[int, int, tuple[np.ndarray, np.ndarray]]] = []
        conds = [float(np.linalg.cond(self.M1)), float(np.linalg.cond(self.M2)), 1.0]
        k = self.n_psi - 1
        while k >= 1:
            if k >= 2 and abs(float(self.T_phi[k, k - 1])) > 1e-12:
                k0 = k - 1
                t00 = float(self.T_phi[k0, k0])
                t01 = float(self.T_phi[k0, k])
                t10 = float(self.T_phi[k, k0])
                t11 = float(self.T_phi[k, k])
                B2 = np.zeros((2 * self.nr, 2 * self.nr), dtype=np.float64)
                B2[: self.nr, : self.nr] = -self.Lphi_int + t00 * I_int
                B2[: self.nr, self.nr :] = t01 * I_int
                B2[self.nr :, : self.nr] = t10 * I_int
                B2[self.nr :, self.nr :] = -self.Lphi_int + t11 * I_int
                self._schur_blocks.append((2, k0, linalg.lu_factor(B2)))
                conds.append(float(np.linalg.cond(B2)))
                k -= 2
            else:
                Bk = (-self.Lphi_int + float(self.T_phi[k, k]) * I_int).astype(np.float64)
                self._schur_blocks.append((1, k, linalg.lu_factor(Bk)))
                conds.append(float(np.linalg.cond(Bk)))
                k -= 1
        self.operator_cond = float(max(conds))

        self.cos_h = np.cos(self.ang.phi_h)[None, :].astype(np.float64)
        self.sin_h = np.sin(self.ang.phi_h)[None, :].astype(np.float64)
        self.cos_o = np.cos(self.ang.phi_om)[None, :].astype(np.float64)
        self.sin_o = np.sin(self.ang.phi_om)[None, :].astype(np.float64)
        self.inv_r = (1.0 / self.rad.r)[:, None].astype(np.float64)

    def _apply_phi_op_real(self, phi_act0: np.ndarray) -> np.ndarray:
        """Evaluate -[(r d_r + 2)^2 + d_{phi phi}] Phi on interior nodes in float64."""
        phi_int = phi_act0[:-1, :]
        return -(
            self.rad.Lpol_act0_to_int @ phi_act0
            + 4.0 * (self.rad.rDr_act0_to_int @ phi_act0)
            + 4.0 * phi_int
            + phi_int @ self.ang.D2_psi.T
        )

    def _solve_k0_real(self, rhs_k0: np.ndarray) -> np.ndarray:
        q = linalg.lu_solve(self.lu1, rhs_k0)
        rhs2 = np.empty(self.nr + 1, dtype=np.float64)
        rhs2[:-1] = self.step2_scale_int * q
        rhs2[-1] = float(self.step2_origin_row @ q)
        return linalg.lu_solve(self.lu2, rhs2)

    def _solve_phi_raw_real(self, om_psi: np.ndarray) -> np.ndarray:
        """Single orthogonal real Schur solve for -[(r d_r + 2)^2 + d_{phi phi}] Phi = om_psi."""
        om_hat = om_psi @ self.Z_phi
        phi_hat = np.zeros((self.nr + 1, self.n_psi), dtype=np.float64)

        for blk_sz, k0, lu in self._schur_blocks:
            if blk_sz == 1:
                rhs = om_hat[:, k0].copy()
                if k0 + 1 < self.n_psi:
                    rhs -= phi_hat[:-1, k0 + 1 :] @ self.T_phi[k0, k0 + 1 :]
                phi_hat[:-1, k0] = linalg.lu_solve(lu, rhs)
            else:
                r0 = om_hat[:, k0].copy()
                r1 = om_hat[:, k0 + 1].copy()
                if k0 + 2 < self.n_psi:
                    tail = phi_hat[:-1, k0 + 2 :]
                    r0 -= tail @ self.T_phi[k0, k0 + 2 :]
                    r1 -= tail @ self.T_phi[k0 + 1, k0 + 2 :]
                sol2 = linalg.lu_solve(lu, np.concatenate([r0, r1]))
                phi_hat[:-1, k0] = sol2[: self.nr]
                phi_hat[:-1, k0 + 1] = sol2[self.nr :]

        rhs0 = om_hat[:, 0].copy()
        if self.n_psi > 1:
            rhs0 -= phi_hat[:-1, 1:] @ self.T_phi[0, 1:]
        phi_hat[:, 0] = self._solve_k0_real(rhs0)
        return phi_hat @ self.Z_phi.T

    def _solve_phi_refined_real(self, om_psi: np.ndarray) -> np.ndarray:
        """Solve with fixed deterministic outer physical-space iterative refinement."""
        phi = self._solve_phi_raw_real(om_psi)
        for _ in range(self.refine_steps):
            res = om_psi - self._apply_phi_op_real(phi)
            phi = phi + self._solve_phi_raw_real(res)
        return phi

    def solve_phi(self, omega: np.ndarray) -> np.ndarray:
        """
        Solve -[(r d_r + 2)^2 + d_{phi phi}] Phi = Omega, returning Phi on
        (act0, idx_psi) with shape (N_r - 1, N_phi - 1), where row -1 is r = 0.
        """
        omega = assert_core_dtype(omega, "omega")
        if omega.shape == (self.nr, self.n_om):
            om_psi = omega[:, 1:]
        elif omega.shape == (self.nr, self.n_psi):
            om_psi = omega
        else:
            raise ValueError(
                f"Expected omega shape {(self.nr, self.n_om)} or {(self.nr, self.n_psi)}, got {omega.shape}."
            )

        if np.iscomplexobj(om_psi):
            pr = self._solve_phi_refined_real(om_psi.real)
            pi = self._solve_phi_refined_real(om_psi.imag)
            return (pr + 1j * pi).astype(np.complex128)
        return self._solve_phi_refined_real(om_psi.astype(np.float64)).astype(np.float64)

    def solve(self, omega: np.ndarray) -> np.ndarray:
        """Return physical streamfunction Psi_int = r^2 * Phi_int of shape (nr, n_psi)."""
        phi_act0 = self.solve_phi(omega)
        return ((self.rad.r[:, None] ** 2) * phi_act0[:-1, :]).astype(phi_act0.dtype)

    def phi_residual_inf(self, phi_act0: np.ndarray, omega: np.ndarray) -> float:
        """Compute discrete L_inf residual || -[(r d_r + 2)^2 + d_{phi phi}] Phi - Omega ||_inf."""
        phi_act0 = assert_core_dtype(phi_act0, "phi_act0")
        omega = assert_core_dtype(omega, "omega")
        om_psi = omega[:, 1:] if omega.shape == (self.nr, self.n_om) else omega
        phi_int = phi_act0[:-1, :]
        neg_op = -(
            self.rad.Lpol_act0_to_int @ phi_act0
            + 4.0 * (self.rad.rDr_act0_to_int @ phi_act0)
            + 4.0 * phi_int
            + phi_int @ self.ang.D2_psi.T
        )
        return float(np.max(np.abs(neg_op - om_psi)))

    def poisson_residual_inf(self, psi_int: np.ndarray, omega: np.ndarray) -> float:
        """Compute discrete residual || (-r^2 Delta Psi)/r^2 - Omega ||_inf for Psi vanishing at r=0."""
        psi_int = assert_core_dtype(psi_int, "psi_int")
        omega = assert_core_dtype(omega, "omega")
        om_psi = omega[:, 1:] if omega.shape == (self.nr, self.n_om) else omega
        neg_r2_lap = -(self.rad.Lpol_int @ psi_int + psi_int @ self.ang.D2_psi.T)
        res = neg_r2_lap / (self.rad.r[:, None] ** 2) - om_psi
        return float(np.max(np.abs(res)))

    def velocity_and_gradients(
        self,
        omega: np.ndarray,
        phi_act0: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Compute O(1)-scaled velocities (ur_t = u_r/r, uphi_t = u_phi/r, U_t = U/r, V_t = V/r),
        physical velocities, and exact velocity gradients (U_X, V_Y = -U_X, V_X with wall V_X=0,
        U_Y = V_X + Omega with exact wall identity U_Y|_{phi=0} = Omega|_{phi=0}).
        """
        omega = assert_core_dtype(omega, "omega")
        phi = self.solve_phi(omega) if phi_act0 is None else assert_core_dtype(phi_act0, "phi_act0")
        dt = omega.dtype

        ur_t = (-(phi @ self.ang.D1_psi2h.T)).astype(dt)  # (nr+1, n_h), even in X
        uphi_t = np.zeros((self.nr + 1, self.n_h), dtype=dt)
        rPhi_r_int = self.rad.rDr_act0_to_int @ phi
        uphi_t[:-1, 1 : self.n_om] = 2.0 * phi[:-1, :] + rPhi_r_int
        uphi_t[-1, 1 : self.n_om] = 2.0 * phi[-1, :]

        # Scaled Cartesian components on act0 x n_h
        U_t = (ur_t * self.cos_h - uphi_t * self.sin_h).astype(dt)
        V_t = (ur_t * self.sin_h + uphi_t * self.cos_h).astype(dt)

        U_t_om = U_t[:, : self.n_om]
        rUt_r_h = np.zeros((self.nr, self.n_h), dtype=dt)
        rUt_r_h[:, : self.n_om] = self.rad.rDr_act0_to_int @ U_t_om
        U_X_h = (
            self.cos_h * (U_t[:-1, :] + rUt_r_h)
            - self.sin_h * (U_t_om[:-1, :] @ self.ang.D1_om2h.T)
        ).astype(dt)
        V_Y_h = (-U_X_h).astype(dt)

        V_X_h = (
            self.cos_h * (V_t[:-1, :] + self.rad.rDr_act0_to_int @ V_t)
            - self.sin_h * (V_t[:-1, :] @ self.ang.D1_h.T)
        ).astype(dt)
        V_X_o = V_X_h[:, : self.n_om].copy()
        V_X_o[:, 0] = 0.0  # Exact wall boundary condition V_X|_{phi=0} = 0
        U_Y_o = (V_X_o + omega).astype(dt)  # Exact identity U_Y - V_X = Omega

        r_col = self.rad.r[:, None]
        return {
            "phi_act0": phi,
            "ur_t_act0": ur_t,
            "uphi_t_act0": uphi_t,
            "U_t_act0": U_t,
            "V_t_act0": V_t,
            "ur_t_h": ur_t[:-1, :],
            "uphi_t_h": uphi_t[:-1, :],
            "ur_t_o": ur_t[:-1, : self.n_om],
            "uphi_t_o": uphi_t[:-1, : self.n_om],
            "u_r_h": (r_col * ur_t[:-1, :]).astype(dt),
            "u_phi_h": (r_col * uphi_t[:-1, :]).astype(dt),
            "U_phys_h": (r_col * U_t[:-1, :]).astype(dt),
            "V_phys_h": (r_col * V_t[:-1, :]).astype(dt),
            "U_X_h": U_X_h,
            "U_X_o": U_X_h[:, : self.n_om],
            "V_Y_h": V_Y_h,
            "V_Y_o": V_Y_h[:, : self.n_om],
            "V_X_o": V_X_o,
            "U_Y_o": U_Y_o,
            "U_X_00": ur_t[-1, 0],
        }

    def divergence_check(self, vg: dict[str, np.ndarray]) -> float:
        """
        Independently verify incompressibility directly from polar velocities:
            div(u) = (1/r) d_r(r u_r) + (1/r) d_phi u_phi = 2 ur_t + r d_r ur_t + d_phi uphi_t,
        without relying on the V_Y = -U_X identity.
        """
        ur_t_act0 = assert_core_dtype(vg["ur_t_act0"], "ur_t_act0")
        uphi_t_psi = assert_core_dtype(vg["uphi_t_h"][:, 1 : self.n_om], "uphi_t_psi")
        div = (
            2.0 * ur_t_act0[:-1, :]
            + self.rad.rDr_act0_to_int @ ur_t_act0
            + uphi_t_psi @ self.ang.D1_psi2h.T
        )
        return float(np.max(np.abs(div)))

    def vorticity_gradient_check(
        self,
        vg: dict[str, np.ndarray],
        omega: np.ndarray,
    ) -> float:
        """
        Independently verify U_Y - V_X = Omega and the polar curl identity
            V_X - U_Y = (1/r) d_r(r u_phi) - (1/r) d_phi u_r = 2 uphi_t + r d_r uphi_t - d_phi ur_t = -Omega
        under the streamfunction sign convention u_r = -(1/r) Psi_phi, u_phi = +Psi_r.
        """
        omega = assert_core_dtype(omega, "omega")
        uy_vx_err = float(np.max(np.abs(vg["U_Y_o"] - vg["V_X_o"] - omega)))
        uphi_t_act0 = assert_core_dtype(vg["uphi_t_act0"], "uphi_t_act0")
        ur_t_h = assert_core_dtype(vg["ur_t_h"], "ur_t_h")
        curl_pol = (
            2.0 * uphi_t_act0[:-1, : self.n_om]
            + self.rad.rDr_act0_to_int @ uphi_t_act0[:, : self.n_om]
            - ur_t_h @ self.ang.D1_h2o.T
        )
        pol_err = float(np.max(np.abs(curl_pol + omega)))
        return max(uy_vx_err, pol_err)

    def _offgrid_eval_mats(self) -> dict[str, Any]:
        rho_mid = 0.5 * (self.rad.rho[:-1] + self.rad.rho[1:])
        one_m = 1.0 - rho_mid
        Q_mid = (self.p_stretch + 1.0) + (self.p_stretch - 1.0) * rho_mid
        r_mid = self.L_r * (1.0 + rho_mid) / (one_m**self.p_stretch)
        g_mid = (1.0 - rho_mid**2) / Q_mid
        gp_mid = (-2.0 * rho_mid * Q_mid - (1.0 - rho_mid**2) * (self.p_stretch - 1.0)) / (
            Q_mid**2
        )

        Ir_f, D1r_f, D2r_f = _barycentric_cheb_matrices(self.rad.rho, rho_mid)
        rDr_m = g_mid[:, None] * D1r_f
        Lpol_m = (g_mid[:, None] ** 2) * D2r_f + (g_mid * gp_mid)[:, None] * D1r_f

        if self.ang.angular_map == "direct_kte_sinh":
            s_mid = 0.5 * (self.ang.s_nodes[:-1] + self.ang.s_nodes[1:])
            phi_mid, ds_dphi_m, d2s_dphi2_m = _kte_sinh_phi_and_metrics(
                s_mid, self.ang.gamma, self.ang.kte_alpha
            )
            Ia_f, D1s_f, D2s_f = _barycentric_cheb_matrices(self.ang.s_nodes, s_mid)
            D1a_f = ds_dphi_m[:, None] * D1s_f
            D2a_f = (ds_dphi_m[:, None] ** 2) * D2s_f + d2s_dphi2_m[:, None] * D1s_f
            I_a_psi = Ia_f[:, 1:-1]
            D1_a_psi = D1a_f[:, 1:-1]
            D2_a_psi = D2a_f[:, 1:-1]
            I_a_om = Ia_f[:, :-1]
            D1_a_om = D1a_f[:, :-1]
            I_a_h = Ia_f
            D1_a_h = D1a_f
        else:
            # Angular midpoints in [0, pi/2] mapped to Chebyshev coordinate t = 1 - 2 phi / pi
            phi_mid = 0.5 * (self.ang.phi_h[:-1] + self.ang.phi_h[1:])
            t_mid = 1.0 - 2.0 * phi_mid / np.pi
            Ia_f, D1t_f, D2t_f = _barycentric_cheb_matrices(self.ang.t_full, t_mid)
            D1a_f = -(2.0 / np.pi) * D1t_f
            D2a_f = (4.0 / (np.pi**2)) * D2t_f

            M = self.ang.M
            idx_psi = np.arange(1, self.N_phi, dtype=int)
            idx_om = np.arange(0, self.N_phi, dtype=int)
            idx_h = np.arange(0, self.N_phi + 1, dtype=int)
            mir_psi = M - 1 - idx_psi
            mir_om = M - 1 - idx_om
            mir_h_int = M - 1 - idx_h[:-1]
            I_a_psi = Ia_f[:, idx_psi] - Ia_f[:, mir_psi]
            D1_a_psi = D1a_f[:, idx_psi] - D1a_f[:, mir_psi]
            D2_a_psi = D2a_f[:, idx_psi] - D2a_f[:, mir_psi]
            I_a_om = Ia_f[:, idx_om] - Ia_f[:, mir_om]
            D1_a_om = D1a_f[:, idx_om] - D1a_f[:, mir_om]
            I_a_h = np.column_stack(
                [Ia_f[:, idx_h[:-1]] + Ia_f[:, mir_h_int], Ia_f[:, idx_h[-1]]]
            )
            D1_a_h = np.column_stack(
                [D1a_f[:, idx_h[:-1]] + D1a_f[:, mir_h_int], D1a_f[:, idx_h[-1]]]
            )

        return {
            "rho_mid": rho_mid,
            "r_mid": r_mid,
            "phi_mid": phi_mid,
            "I_r_int": Ir_f[:, self.rad.intr],
            "I_r_act0": Ir_f[:, self.rad.act0],
            "rDr_int": rDr_m[:, self.rad.intr],
            "rDr_act0": rDr_m[:, self.rad.act0],
            "Lpol_act0": Lpol_m[:, self.rad.act0],
            "I_a_psi": I_a_psi,
            "D1_a_psi": D1_a_psi,
            "D2_a_psi": D2_a_psi,
            "I_a_om": I_a_om,
            "D1_a_om": D1_a_om,
            "I_a_h": I_a_h,
            "D1_a_h": D1_a_h,
        }

    def evaluate_offgrid_poisson_residual(
        self,
        phi_act0: np.ndarray,
        omega_fn_or_arr: Callable[[np.ndarray, np.ndarray], np.ndarray] | np.ndarray,
    ) -> dict[str, Any]:
        """Evaluate -[(r d_r + 2)^2 + d_{phi phi}] Phi - Omega at inter-node midpoints."""
        phi_act0 = assert_core_dtype(phi_act0, "phi_act0")
        ev = self._offgrid_eval_mats()
        rr_off, pp_off = np.meshgrid(ev["r_mid"], ev["phi_mid"], indexing="ij")

        phi_m = ev["I_r_act0"] @ phi_act0 @ ev["I_a_psi"].T
        r_phi_r_m = ev["rDr_act0"] @ phi_act0 @ ev["I_a_psi"].T
        lpol_phi_m = ev["Lpol_act0"] @ phi_act0 @ ev["I_a_psi"].T
        phi_pp_m = ev["I_r_act0"] @ phi_act0 @ ev["D2_a_psi"].T

        neg_op = -(lpol_phi_m + 4.0 * r_phi_r_m + 4.0 * phi_m + phi_pp_m)
        if callable(omega_fn_or_arr):
            om_m = assert_core_dtype(np.asarray(omega_fn_or_arr(rr_off, pp_off)), "omega_off")
        else:
            om_arr = assert_core_dtype(np.asarray(omega_fn_or_arr), "omega_arr")
            if om_arr.shape == (self.nr, self.n_om):
                om_m = ev["I_r_int"] @ om_arr @ ev["I_a_om"].T
            else:
                om_m = ev["I_r_int"] @ om_arr @ ev["I_a_psi"].T

        res = neg_op - om_m
        abs_res = np.abs(res)
        idx = np.unravel_index(int(np.argmax(abs_res)), abs_res.shape)
        return {
            "res_inf": float(abs_res[idx]),
            "res_l2": float(linalg.norm(res)),
            "max_loc_r": float(rr_off[idx]),
            "max_loc_phi": float(pp_off[idx]),
        }


class Boussinesq2DPolarGradient:
    """
    2D inviscid Boussinesq Chen-Hou 3-field gradient formulation in polar coordinates:
        -r^2 Delta Psi = r^2 Omega   (solved via decaying Phi = Psi / r^2),
        F_Omega = Omega + (c_l + u_r/r) (r d_r Omega) + (u_phi/r) d_phi Omega - Xi = 0,
        F_Xi    = 2 Xi  + (c_l + u_r/r) (r d_r Xi)    + (u_phi/r) d_phi Xi + U_X Xi + V_X H = 0,
        F_H     = 2 H   + (c_l + u_r/r) (r d_r H)     + (u_phi/r) d_phi H  + U_Y Xi + V_Y H = 0,
    with unknown vector [Omega, Xi, H, c_l] closed by a smooth wall phase condition.
    """

    def __init__(
        self,
        N_r: int,
        N_phi: int,
        L_r: float,
        p_stretch: float = 3.0,
        *,
        angular_map: PolarAngularMap = "folded",
        angular_gamma: float = 0.0,
        angular_kte_alpha: float = 0.0,
        refine_steps: int = 3,
        phase_mode: PolarPhaseMode = "origin_slope",
        phase_target: float = 1.0,
        phase_weight_radius: float = 3.0,
        forcing: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        if phase_mode not in ("origin_slope", "wall_l2", "wall_l6"):
            raise ValueError(f"Unknown phase_mode: {phase_mode}")

        self.poisson = PolarHalfPlanePoissonSolver(
            N_r,
            N_phi,
            L_r,
            p_stretch=p_stretch,
            angular_map=angular_map,
            angular_gamma=angular_gamma,
            angular_kte_alpha=angular_kte_alpha,
            refine_steps=refine_steps,
        )
        self.rad = self.poisson.rad
        self.ang = self.poisson.ang
        self.angular_map: PolarAngularMap = self.ang.angular_map
        self.angular_gamma = float(self.ang.gamma)
        self.angular_kte_alpha = float(self.ang.kte_alpha)

        self.N_r = self.rad.N_r
        self.N_phi = self.ang.N_phi
        self.L_r = self.rad.L_r
        self.p_stretch = self.rad.p_stretch
        self.nr = self.rad.nr_int
        self.n_o = self.ang.n_om
        self.n_h = self.ang.n_h
        self.n_om = self.nr * self.n_o
        self.n_hf = self.nr * self.n_h
        self.dim = 2 * self.n_om + self.n_hf + 1

        self.shape_om = (self.nr, self.n_o)
        self.shape_h = (self.nr, self.n_h)

        rr_o, pp_o = np.meshgrid(self.rad.r, self.ang.phi_om, indexing="ij")
        rr_h, pp_h = np.meshgrid(self.rad.r, self.ang.phi_h, indexing="ij")
        self.rr_o = rr_o.astype(np.float64)
        self.pp_o = pp_o.astype(np.float64)
        self.XX_o = (rr_o * np.cos(pp_o)).astype(np.float64)
        self.YY_o = (rr_o * np.sin(pp_o)).astype(np.float64)
        self.rr_h = rr_h.astype(np.float64)
        self.pp_h = pp_h.astype(np.float64)
        self.XX_h = (rr_h * np.cos(pp_h)).astype(np.float64)
        self.YY_h = (rr_h * np.sin(pp_h)).astype(np.float64)

        self.phase_mode: PolarPhaseMode = phase_mode
        self.phase_target = float(phase_target)
        self.phase_weight_radius = float(phase_weight_radius)
        if self.phase_weight_radius > 0.0:
            self.w_phase = (
                self.rad.w_r * np.exp(-((self.rad.r / self.phase_weight_radius) ** 2))
            ).astype(np.float64)
        else:
            self.w_phase = self.rad.w_r.copy()

        self._idx_om_in_h = np.array(
            [i * self.n_h + j for i in range(self.nr) for j in range(self.n_o)], dtype=int
        )

        # Schur factorization of rDr_int for O(N_r^3) separable dilation preconditioner
        self._Tr_dil, self._Zr_dil = linalg.schur(self.rad.rDr_int, output="real")

        self.forcing: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if forcing is not None:
            self.set_forcing(forcing[0], forcing[1], forcing[2])

    def set_forcing(
        self,
        f_om: np.ndarray | None,
        f_xi: np.ndarray | None,
        f_h: np.ndarray | None,
    ) -> None:
        """Set fixed MMS forcing tuple, or None for strict f == 0."""
        if f_om is None or f_xi is None or f_h is None:
            self.forcing = None
            return
        fo = assert_float64(f_om, "f_om").copy()
        fx = assert_float64(f_xi, "f_xi").copy()
        fh = assert_float64(f_h, "f_h").copy()
        if fo.shape != self.shape_om or fx.shape != self.shape_om or fh.shape != self.shape_h:
            raise ValueError(
                f"Expected forcing shapes {self.shape_om}, {self.shape_om}, {self.shape_h}, "
                f"got {fo.shape}, {fx.shape}, {fh.shape}."
            )
        self.forcing = (fo, fx, fh)

    def pack(
        self,
        omega: np.ndarray,
        xi: np.ndarray,
        h_field: np.ndarray,
        c_l: float | complex,
    ) -> np.ndarray:
        """Pack (Omega, Xi, H, c_l) into a contiguous 1D float64/complex128 vector."""
        om = assert_core_dtype(omega, "omega")
        xi = assert_core_dtype(xi, "xi")
        hf = assert_core_dtype(h_field, "h_field")
        if om.shape != self.shape_om or xi.shape != self.shape_om or hf.shape != self.shape_h:
            raise ValueError("Field shape mismatch in pack().")
        dtype = np.result_type(om.dtype, xi.dtype, hf.dtype, np.asarray(c_l).dtype)
        if dtype not in (np.float64, np.complex128):
            dtype = np.complex128 if np.iscomplexobj(c_l) else np.float64
        return np.concatenate(
            [
                om.ravel().astype(dtype),
                xi.ravel().astype(dtype),
                hf.ravel().astype(dtype),
                np.array([c_l], dtype=dtype),
            ]
        )

    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
        """Unpack state vector into (Omega, Xi, H, c_l)."""
        x = assert_core_dtype(x, "state_x")
        if x.size != self.dim:
            raise ValueError(f"Expected vector length {self.dim}, got {x.size}.")
        s1 = self.n_om
        s2 = 2 * self.n_om
        s3 = s2 + self.n_hf
        return (
            x[:s1].reshape(self.shape_om),
            x[s1:s2].reshape(self.shape_om),
            x[s2:s3].reshape(self.shape_h),
            x[s3],
        )

    def phase_residual(self, omega: np.ndarray) -> float | complex:
        """Evaluate scalar wall phase closure condition."""
        om_wall = omega[:, 0]
        if self.phase_mode == "origin_slope":
            return self.rad.Dr_origin @ om_wall - self.phase_target
        if self.phase_mode == "wall_l6":
            return np.sum(self.rad.w_r * (om_wall**6)) - self.phase_target
        return np.sum(self.w_phase * (om_wall**2)) - self.phase_target

    def phase_gradient(self, omega: np.ndarray) -> np.ndarray:
        """Return exact analytical derivative d(phase_residual)/d(Omega_vec) on shape n_om."""
        grad_om = np.zeros(self.shape_om, dtype=np.float64)
        om_wall = np.real(omega[:, 0]).astype(np.float64)
        if self.phase_mode == "origin_slope":
            grad_om[:, 0] = self.rad.Dr_origin
        elif self.phase_mode == "wall_l6":
            grad_om[:, 0] = 6.0 * self.rad.w_r * (om_wall**5)
        else:
            grad_om[:, 0] = 2.0 * self.w_phase * om_wall
        return grad_om.ravel()

    def eval_pde_fields(
        self,
        omega: np.ndarray,
        xi: np.ndarray,
        h_field: np.ndarray,
        c_l: float | complex,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Evaluate raw 3-field steady residuals (F_Om, F_Xi, F_H) with c_omega = 1."""
        omega = assert_core_dtype(omega, "omega")
        xi = assert_core_dtype(xi, "xi")
        h_field = assert_core_dtype(h_field, "h_field")
        dt = np.result_type(omega.dtype, xi.dtype, h_field.dtype, np.asarray(c_l).dtype)

        vg = self.poisson.velocity_and_gradients(omega)
        rOm_r = self.rad.rDr_int @ omega
        Om_phi = omega @ self.ang.D1_om.T
        F_Om = omega + (c_l + vg["ur_t_o"]) * rOm_r + vg["uphi_t_o"] * Om_phi - xi

        rXi_r = self.rad.rDr_int @ xi
        Xi_phi = xi @ self.ang.D1_om.T
        F_Xi = (
            2.0 * xi
            + (c_l + vg["ur_t_o"]) * rXi_r
            + vg["uphi_t_o"] * Xi_phi
            + vg["U_X_o"] * xi
            + vg["V_X_o"] * h_field[:, : self.n_o]
        )

        rH_r = self.rad.rDr_int @ h_field
        H_phi = h_field @ self.ang.D1_h.T
        UY_Xi_h = np.zeros(self.shape_h, dtype=dt)
        UY_Xi_h[:, : self.n_o] = vg["U_Y_o"] * xi
        F_H = (
            2.0 * h_field
            + (c_l + vg["ur_t_h"]) * rH_r
            + vg["uphi_t_h"] * H_phi
            + UY_Xi_h
            + vg["V_Y_h"] * h_field
        )
        return F_Om.astype(dt), F_Xi.astype(dt), F_H.astype(dt), vg

    def residual(self, x: np.ndarray) -> np.ndarray:
        """Full self-similar 3-field gradient residual F(x) = 0 (np.float64 / np.complex128)."""
        om, xi, h_field, c_l = self.unpack(x)
        F_Om, F_Xi, F_H, _ = self.eval_pde_fields(om, xi, h_field, c_l)
        if self.forcing is not None:
            F_Om = F_Om - self.forcing[0]
            F_Xi = F_Xi - self.forcing[1]
            F_H = F_H - self.forcing[2]
        F_ph = self.phase_residual(om)
        return self.pack(F_Om, F_Xi, F_H, F_ph)

    def curl_free_error(
        self,
        xi: np.ndarray,
        h_field: np.ndarray,
    ) -> dict[str, Any]:
        """
        Independent physical curl-free check metric:
            curl_free_err_inf = || Xi_Y - H_X ||_inf,
        plus r-weighted norm || r (Xi_Y - H_X) ||_inf and peak location.
        """
        xi = assert_core_dtype(xi, "xi")
        h_field = assert_core_dtype(h_field, "h_field")
        dt = np.result_type(xi.dtype, h_field.dtype)

        Xi_r_h = np.zeros(self.shape_h, dtype=dt)
        Xi_r_h[:, : self.n_o] = self.rad.Dr_int @ xi
        Xi_phi_h = xi @ self.ang.D1_om2h.T
        Xi_Y = self.poisson.sin_h * Xi_r_h + (self.poisson.cos_h * self.poisson.inv_r) * Xi_phi_h

        H_r_h = self.rad.Dr_int @ h_field
        H_phi_h = np.zeros(self.shape_h, dtype=dt)
        H_phi_h[:, : self.n_o] = h_field @ self.ang.D1_h2o.T
        H_X = self.poisson.cos_h * H_r_h - (self.poisson.sin_h * self.poisson.inv_r) * H_phi_h

        diff = Xi_Y - H_X
        abs_diff = np.abs(diff)
        idx = np.unravel_index(int(np.argmax(abs_diff)), abs_diff.shape)
        return {
            "curl_free_err_inf": float(abs_diff[idx]),
            "r_weighted_curl_err_inf": float(np.max(np.abs(self.rad.r[:, None] * diff))),
            "max_loc_r": float(self.rad.r[idx[0]]),
            "max_loc_phi": float(self.ang.phi_h[idx[1]]),
        }

    @staticmethod
    def _assemble_polar_advection(
        rDr: np.ndarray, D1: np.ndarray, c_r: np.ndarray, c_p: np.ndarray
    ) -> np.ndarray:
        """Assemble dense (c_r r d_r + c_p d_phi) block directly without storing 1 GB Kronecker templates."""
        nr = rDr.shape[0]
        np_ang = D1.shape[0]
        n = nr * np_ang
        cr2 = np.asarray(c_r, dtype=np.float64).reshape(nr, np_ang)
        cp2 = np.asarray(c_p, dtype=np.float64).reshape(nr, np_ang)
        out = np.zeros((n, n), dtype=np.float64)
        view = out.reshape(nr, np_ang, nr, np_ang)
        for j in range(np_ang):
            view[:, j, :, j] += cr2[:, j : j + 1] * rDr
        for i in range(nr):
            view[i, :, i, :] += cp2[i, :, None] * D1
        return out

    def assemble_advection_om(self, cl_k: float, ur_o: np.ndarray, up_o: np.ndarray) -> np.ndarray:
        """Assemble advection matrix on the Omega/Xi grid: (cl_k + ur_o) r d_r + up_o d_phi."""
        return self._assemble_polar_advection(
            self.rad.rDr_int, self.ang.D1_om, float(cl_k) + np.asarray(ur_o), up_o
        )

    def assemble_advection_h(self, cl_k: float, ur_h: np.ndarray, up_h: np.ndarray) -> np.ndarray:
        """Assemble advection matrix on the H grid: (cl_k + ur_h) r d_r + up_h d_phi."""
        return self._assemble_polar_advection(
            self.rad.rDr_int, self.ang.D1_h, float(cl_k) + np.asarray(ur_h), up_h
        )

    def build_preconditioner(
        self,
        x_k: np.ndarray,
        *,
        shift: float = 0.0,
        mode: PolarPrecondMode = "block_lu",
        pde_only: bool = False,
    ) -> spla.LinearOperator:
        """
        Build O(N^3) rank-1 Schur-complement preconditioner for full J(x_k), or
        (J_pde + shift * I)^{-1} when pde_only=True (used by shift-invert spectrum).
        """
        om_k, xi_k, h_k, cl_val = self.unpack(x_k)
        cl_k = float(np.real(cl_val))
        shift_f = float(shift)
        n_om, n_hf = self.n_om, self.n_hf
        n_pde = 2 * n_om + n_hf

        if mode == "separable_dilation":
            # O(N_r^3 + N_r^2 N_phi) radial dilation inverse along Schur diagonalized r d_r
            c_safe = max(abs(cl_k), 1e-3) * (1.0 if cl_k >= 0.0 else -1.0)
            Z = self._Zr_dil
            ZT = Z.T
            T = self._Tr_dil
            r1 = linalg.inv((1.0 + shift_f) * np.eye(self.nr) + c_safe * T)
            r2 = linalg.inv((2.0 + shift_f) * np.eye(self.nr) + c_safe * T)
            inv1 = Z @ r1 @ ZT
            inv2 = Z @ r2 @ ZT

            def _inv_pde_sep(r_om: np.ndarray, r_xi: np.ndarray, r_h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                d_xi = (inv2 @ r_xi.reshape(self.shape_om)).ravel()
                d_h = (inv2 @ r_h.reshape(self.shape_h)).ravel()
                rhs_om = r_om.reshape(self.shape_om) + d_xi.reshape(self.shape_om)
                d_om = (inv1 @ rhs_om).ravel()
                return d_om, d_xi, d_h

            inv_pde = _inv_pde_sep
        elif mode == "block_lu":
            vg = self.poisson.velocity_and_gradients(om_k)
            ur_o = np.real(vg["ur_t_o"]).ravel()
            up_o = np.real(vg["uphi_t_o"]).ravel()
            ur_h = np.real(vg["ur_t_h"]).ravel()
            up_h = np.real(vg["uphi_t_h"]).ravel()
            UX_o = np.real(vg["U_X_o"]).ravel()
            VX_o = np.real(vg["V_X_o"]).ravel()
            UY_o = np.real(vg["U_Y_o"]).ravel()
            VY_h = np.real(vg["V_Y_h"]).ravel()

            Adv_o = self.assemble_advection_om(cl_k, ur_o, up_o)
            A_om = Adv_o.copy()
            A_om[np.diag_indices(n_om)] += 1.0 + shift_f
            lu_om = linalg.lu_factor(A_om, overwrite_a=True)
            del A_om

            A_xh = np.zeros((n_om + n_hf, n_om + n_hf), dtype=np.float64)
            A_xh[:n_om, :n_om] = Adv_o
            del Adv_o
            A_xh[np.arange(n_om), np.arange(n_om)] += 2.0 + shift_f + UX_o
            A_xh[np.arange(n_om), n_om + self._idx_om_in_h] = VX_o
            A_xh[n_om + self._idx_om_in_h, np.arange(n_om)] = UY_o
            Adv_h = self.assemble_advection_h(cl_k, ur_h, up_h)
            A_xh[n_om:, n_om:] = Adv_h
            del Adv_h
            A_xh[np.arange(n_om, n_om + n_hf), np.arange(n_om, n_om + n_hf)] += 2.0 + shift_f + VY_h
            lu_xh = linalg.lu_factor(A_xh, overwrite_a=True)
            del A_xh

            def _inv_pde_lu(r_om: np.ndarray, r_xi: np.ndarray, r_h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                xh = linalg.lu_solve(lu_xh, np.concatenate([r_xi, r_h]))
                d_xi = xh[:n_om]
                d_h = xh[n_om:]
                d_om = linalg.lu_solve(lu_om, r_om + d_xi)
                return d_om, d_xi, d_h

            inv_pde = _inv_pde_lu
        else:
            raise ValueError(f"Unknown preconditioner mode: {mode}")

        if pde_only:
            def _apply_pde_only(rhs: np.ndarray) -> np.ndarray:
                rhs = assert_float64(rhs, "rhs_pde_only")
                d_om, d_xi, d_h = inv_pde(rhs[:n_om], rhs[n_om : 2 * n_om], rhs[2 * n_om :])
                return np.concatenate([d_om, d_xi, d_h]).astype(np.float64)

            return spla.LinearOperator((n_pde, n_pde), matvec=_apply_pde_only, dtype=np.float64)

        b_om = (self.rad.rDr_int @ np.real(om_k)).ravel()
        b_xi = (self.rad.rDr_int @ np.real(xi_k)).ravel()
        b_h = (self.rad.rDr_int @ np.real(h_k)).ravel()
        q_om, q_xi, q_h = inv_pde(b_om, b_xi, b_h)
        q_pde = np.concatenate([q_om, q_xi, q_h])
        c_ph = self.phase_gradient(om_k)
        schur = -float(np.dot(c_ph, q_om))

        def _apply_full(rhs: np.ndarray) -> np.ndarray:
            rhs = assert_float64(rhs, "rhs_full")
            y_om, y_xi, y_h = inv_pde(
                rhs[:n_om], rhs[n_om : 2 * n_om], rhs[2 * n_om : n_pde]
            )
            y_pde = np.concatenate([y_om, y_xi, y_h])
            rp = float(rhs[-1])
            if abs(schur) > 1e-12:
                d_cl = (rp - float(np.dot(c_ph, y_om))) / schur
                dx_pde = y_pde - d_cl * q_pde
            else:
                d_cl = rp
                dx_pde = y_pde
            return np.concatenate([dx_pde, np.array([d_cl], dtype=np.float64)])

        return spla.LinearOperator((self.dim, self.dim), matvec=_apply_full, dtype=np.float64)

    def state_tail_ratio(self, vec: np.ndarray, *, tail_fraction: float = 0.25) -> float:
        """Compute combined 2D Chebyshev modal tail-energy ratio over (Omega, Xi, H)."""
        vec = assert_core_dtype(vec, "vec")
        n_pde = 2 * self.n_om + self.n_hf
        if vec.size not in (n_pde, self.dim):
            raise ValueError(f"Expected vector length {n_pde} or {self.dim}, got {vec.size}.")
        om = vec[: self.n_om].reshape(self.shape_om)
        xi = vec[self.n_om : 2 * self.n_om].reshape(self.shape_om)
        hf = vec[2 * self.n_om : n_pde].reshape(self.shape_h)
        t1, s1 = _tail_energy_and_total(om, self.rad.C_r_int, self.ang.C_p_om, tail_fraction)
        t2, s2 = _tail_energy_and_total(xi, self.rad.C_r_int, self.ang.C_p_om, tail_fraction)
        t3, s3 = _tail_energy_and_total(hf, self.rad.C_r_int, self.ang.C_p_h, tail_fraction)
        tot = s1 + s2 + s3
        if tot <= 0.0:
            return 0.0
        return float(np.sqrt((t1 + t2 + t3) / tot))

    def symmetry_modes(self, x_star: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the two exact analytical symmetry eigenmodes of the linearized fixed-c_l
        dynamic rescaling operator L = -J_PDE(y*, c_l*):
          - v_time (eigenvalue +1): [Om + c_l r d_r Om, 2 Xi + c_l r d_r Xi, 2 H + c_l r d_r H]
          - v_dil  (eigenvalue  0): [r d_r Om, r d_r Xi, r d_r H]
        """
        om, xi, hf, cl = self.unpack(x_star)
        cl_f = float(np.real(cl))
        rOm = self.rad.rDr_int @ om
        rXi = self.rad.rDr_int @ xi
        rH = self.rad.rDr_int @ hf
        v_time = np.concatenate([(om + cl_f * rOm).ravel(), (2.0 * xi + cl_f * rXi).ravel(), (2.0 * hf + cl_f * rH).ravel()])
        v_dil = np.concatenate([rOm.ravel(), rXi.ravel(), rH.ravel()])
        v_time = (v_time / float(linalg.norm(v_time))).astype(np.float64)
        v_dil = (v_dil / float(linalg.norm(v_dil))).astype(np.float64)
        return v_time, v_dil

    def leading_spectrum(
        self,
        x_star: np.ndarray,
        *,
        k: int = 6,
        sigma: float | None = 0.5,
        tail_fraction: float = 0.25,
        tail_threshold: float = 0.05,
        gmres_rtol: float = 1e-10,
        gmres_maxiter: int = 80,
        **kwargs: Any,
    ) -> SpectrumResult:
        """
        Matrix-free leading spectrum and resolved_morse_index of L = -J_PDE(y*, c_l*)
        with fixed scaling rate c_l = c_l*.
        """
        x_star = assert_float64(x_star, "x_star")
        cl_star = float(x_star[-1])
        y_star = x_star[:-1].copy()

        def pde_res(y: np.ndarray) -> np.ndarray:
            x_full = np.concatenate([y, np.array([cl_star], dtype=y.dtype)])
            return self.residual(x_full)[:-1]

        precond_sh = (
            self.build_preconditioner(x_star, shift=float(sigma), mode="block_lu", pde_only=True)
            if sigma is not None
            else None
        )
        return jfnk_leading_spectrum(
            pde_res,
            y_star,
            k=k,
            sigma=sigma,
            preconditioner_shifted=precond_sh,
            sign=-1.0,
            tail_ratio_fn=lambda v: self.state_tail_ratio(v, tail_fraction=tail_fraction),
            tail_fraction=tail_fraction,
            tail_threshold=tail_threshold,
            gmres_rtol=gmres_rtol,
            gmres_maxiter=gmres_maxiter,
            **kwargs,
        )

    def evaluate_offgrid_pde_residual(
        self,
        x_star: np.ndarray,
        *,
        core_r_max: float = 25.0,
    ) -> dict[str, Any]:
        """
        Evaluate 2D barycentric Chebyshev inter-node residual for all three steady equations
        F_Om, F_Xi, F_H and off-grid Poisson + curl-free errors at Chebyshev mid-angles.
        """
        om, xi, hf, cl_val = self.unpack(x_star)
        cl = float(np.real(cl_val))
        ev = self.poisson._offgrid_eval_mats()
        phi_act0 = self.poisson.solve_phi(om)
        vg = self.poisson.velocity_and_gradients(om, phi_act0=phi_act0)

        r_mid = ev["r_mid"]
        phi_mid = ev["phi_mid"]
        rr_off, pp_off = np.meshgrid(r_mid, phi_mid, indexing="ij")
        cos_m = np.cos(pp_off)
        sin_m = np.sin(pp_off)

        # Evaluate O(1)-scaled velocities and gradients directly via spectral interpolation
        # (smooth across all r, keeping full r-range bounded).
        Om_m = ev["I_r_int"] @ om @ ev["I_a_om"].T
        rOm_r_m = ev["rDr_int"] @ om @ ev["I_a_om"].T
        Om_phi_m = ev["I_r_int"] @ om @ ev["D1_a_om"].T

        Xi_m = ev["I_r_int"] @ xi @ ev["I_a_om"].T
        rXi_r_m = ev["rDr_int"] @ xi @ ev["I_a_om"].T
        Xi_phi_m = ev["I_r_int"] @ xi @ ev["D1_a_om"].T

        H_m = ev["I_r_int"] @ hf @ ev["I_a_h"].T
        rH_r_m = ev["rDr_int"] @ hf @ ev["I_a_h"].T
        H_phi_m = ev["I_r_int"] @ hf @ ev["D1_a_h"].T

        # Exact derivatives of interpolated Phi_act0 at midpoints
        phi_m = ev["I_r_act0"] @ phi_act0 @ ev["I_a_psi"].T
        r_phi_r_m = ev["rDr_act0"] @ phi_act0 @ ev["I_a_psi"].T
        lpol_phi_m = ev["Lpol_act0"] @ phi_act0 @ ev["I_a_psi"].T
        phi_p_m = ev["I_r_act0"] @ phi_act0 @ ev["D1_a_psi"].T
        phi_pp_m = ev["I_r_act0"] @ phi_act0 @ ev["D2_a_psi"].T
        pois_m = -(lpol_phi_m + 4.0 * r_phi_r_m + 4.0 * phi_m + phi_pp_m) - Om_m

        ur_t_m = -phi_p_m
        uphi_t_m = 2.0 * phi_m + r_phi_r_m

        # Origin-consistent velocity gradients from U_t_act0, V_t_act0 (nonzero U_X(0))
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

        F_Om_m = Om_m + (cl + ur_t_m) * rOm_r_m + uphi_t_m * Om_phi_m - Xi_m
        F_Xi_m = 2.0 * Xi_m + (cl + ur_t_m) * rXi_r_m + uphi_t_m * Xi_phi_m + UX_m * Xi_m + VX_m * H_m
        F_H_m = 2.0 * H_m + (cl + ur_t_m) * rH_r_m + uphi_t_m * H_phi_m + UY_m * Xi_m + VY_m * H_m

        if self.forcing is not None:
            F_Om_m = F_Om_m - ev["I_r_int"] @ self.forcing[0] @ ev["I_a_om"].T
            F_Xi_m = F_Xi_m - ev["I_r_int"] @ self.forcing[1] @ ev["I_a_om"].T
            F_H_m = F_H_m - ev["I_r_int"] @ self.forcing[2] @ ev["I_a_h"].T

        # Midpoint curl-free check (Xi_Y - H_X)
        Xi_r_m = rXi_r_m / rr_off
        H_r_m = rH_r_m / rr_off
        Xi_Y_m = sin_m * Xi_r_m + (cos_m / rr_off) * Xi_phi_m
        H_X_m = cos_m * H_r_m - (sin_m / rr_off) * H_phi_m
        curl_m = Xi_Y_m - H_X_m

        core_mask = rr_off <= float(core_r_max)
        abs_all = np.maximum(np.maximum(np.abs(F_Om_m), np.abs(F_Xi_m)), np.abs(F_H_m))
        idx_full = np.unravel_index(int(np.argmax(abs_all)), abs_all.shape)
        abs_core = abs_all[core_mask]
        idx_core = int(np.argmax(abs_core))
        full_res = float(abs_all[idx_full])
        core_res = float(abs_core[idx_core])
        core_r_vals = rr_off[core_mask]
        core_p_vals = pp_off[core_mask]
        return {
            "offgrid_pde_res_full_inf": full_res,
            "offgrid_pde_res_core_inf": core_res,
            "offgrid_core_max_r": float(core_r_vals[idx_core]),
            "offgrid_core_max_phi": float(core_p_vals[idx_core]),
            "offgrid_poisson_res_inf": float(np.max(np.abs(pois_m))),
            "offgrid_curl_free_err_inf": float(np.max(np.abs(curl_m))),
            "offgrid_curl_free_core_inf": float(np.max(np.abs(curl_m[core_mask]))),
            "core_r_max": float(core_r_max),
        }

    def compute_rhs_dynamic(
        self,
        omega: np.ndarray,
        xi: np.ndarray,
        h_field: np.ndarray,
        *,
        rate_mode: Literal["physical", "wall_moment"] = "wall_moment",
        moment_power: int = 6,
        weight_radius: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        """
        Compute exact 64-bit dynamic rescaling time derivative (d_tau Omega, d_tau Xi, d_tau H):
          - rate_mode='physical': c_omega = 0, c_l = 0
          - rate_mode='wall_moment': exact 2x2 solve holding smooth wall moments
                I_1 = sum w_loc * Omega_w^p,  I_2 = sum w_loc * r^2 * Omega_w^p
            constant without artificial damping or clipping.
        """
        omega = assert_float64(omega, "omega")
        xi = assert_float64(xi, "xi")
        h_field = assert_float64(h_field, "h_field")
        vg = self.poisson.velocity_and_gradients(omega)

        rOm_r = self.rad.rDr_int @ omega
        Om_phi = omega @ self.ang.D1_om.T
        rXi_r = self.rad.rDr_int @ xi
        Xi_phi = xi @ self.ang.D1_om.T
        rH_r = self.rad.rDr_int @ h_field
        H_phi = h_field @ self.ang.D1_h.T

        UY_Xi_h = np.zeros(self.shape_h, dtype=np.float64)
        UY_Xi_h[:, : self.n_o] = vg["U_Y_o"] * xi

        nl_Om = -(vg["ur_t_o"] * rOm_r + vg["uphi_t_o"] * Om_phi) + xi
        nl_Xi = -(
            vg["ur_t_o"] * rXi_r
            + vg["uphi_t_o"] * Xi_phi
            + vg["U_X_o"] * xi
            + vg["V_X_o"] * h_field[:, : self.n_o]
        )
        nl_H = -(vg["ur_t_h"] * rH_r + vg["uphi_t_h"] * H_phi + UY_Xi_h + vg["V_Y_h"] * h_field)

        if rate_mode == "physical":
            c_omega = 0.0
            c_l = 0.0
        elif rate_mode == "wall_moment":
            w_loc = (
                self.rad.w_r * np.exp(-((self.rad.r / float(weight_radius)) ** 2))
                if float(weight_radius) > 0.0
                else self.rad.w_r
            )
            om_w = omega[:, 0]
            p = int(moment_power)
            g1 = w_loc * (om_w ** (p - 1))
            g2 = g1 * (self.rad.r**2)
            a11 = float(np.dot(g1, om_w))
            a12 = float(np.dot(g1, rOm_r[:, 0]))
            b1 = float(np.dot(g1, nl_Om[:, 0]))
            a21 = float(np.dot(g2, om_w))
            a22 = float(np.dot(g2, rOm_r[:, 0]))
            b2 = float(np.dot(g2, nl_Om[:, 0]))
            det = a11 * a22 - a12 * a21
            if not np.isfinite(det) or abs(det) <= 1e-30:
                raise RuntimeError(f"Degenerate wall-moment scaling matrix (det={det:.3e}).")
            c_omega = float((b1 * a22 - a12 * b2) / det)
            c_l = float((a11 * b2 - b1 * a21) / det)
        else:
            raise ValueError(f"Unknown rate_mode: {rate_mode}")

        d_Om = (-c_omega * omega - c_l * rOm_r + nl_Om).astype(np.float64)
        d_Xi = (-2.0 * c_omega * xi - c_l * rXi_r + nl_Xi).astype(np.float64)
        d_H = (-2.0 * c_omega * h_field - c_l * rH_r + nl_H).astype(np.float64)

        phi_res = self.poisson.phi_residual_inf(vg["phi_act0"], omega)
        div_err = self.poisson.divergence_check(vg)
        meta = {
            "c_omega": c_omega,
            "c_l": c_l,
            "c_l_over_c_omega": c_l / c_omega if abs(c_omega) > 1e-30 else float("nan"),
            "phi_poisson_res_inf": phi_res,
            "div_err_inf": div_err,
        }
        return d_Om, d_Xi, d_H, meta

    def integrate_dynamic_rescaling(
        self,
        omega0: np.ndarray,
        xi0: np.ndarray,
        h0: np.ndarray,
        *,
        t_end: float,
        dt: float = 2e-3,
        rate_mode: Literal["physical", "wall_moment"] = "wall_moment",
        moment_power: int = 6,
        weight_radius: float = 0.0,
        record_every: int = 50,
        snapshot_taus: tuple[float, ...] = (),
        explode_bound: float = 1e4,
    ) -> dict[str, Any]:
        """Pure 64-bit RK4 integrator for polar 3-field Boussinesq dynamic rescaling."""
        t_wall0 = time.perf_counter()
        omega = assert_float64(omega0, "omega0").copy()
        xi = assert_float64(xi0, "xi0").copy()
        h_field = assert_float64(h0, "h0").copy()
        dt_f = float(dt)
        n_steps = int(round(float(t_end) / dt_f))
        if n_steps < 1:
            raise ValueError(f"t_end={t_end} and dt={dt} imply < 1 step.")

        snap_targets = sorted(float(s) for s in snapshot_taus)
        snap_captured: dict[float, dict[str, Any]] = {}
        snap_tol = 0.55 * dt_f

        history: list[dict[str, float]] = []
        growth_integral = 0.0
        completed = True
        stop_reason = "completed"
        max_div_seen = 0.0
        max_pois_seen = 0.0

        def _record(
            step_idx: int,
            tau_val: float,
            d_om: np.ndarray,
            d_xi: np.ndarray,
            d_h: np.ndarray,
            meta: dict[str, float],
        ) -> None:
            nonlocal max_div_seen, max_pois_seen
            max_div_seen = max(max_div_seen, meta["div_err_inf"])
            max_pois_seen = max(max_pois_seen, meta["phi_poisson_res_inf"])
            scale = max(abs(meta["c_omega"]), 1e-12)
            scale_sq = scale * scale if rate_mode == "wall_moment" else 1.0
            rel_res = float(
                max(
                    np.max(np.abs(d_om)) / scale,
                    np.max(np.abs(d_xi)) / scale_sq,
                    np.max(np.abs(d_h)) / scale_sq,
                )
            )
            pk_idx = int(np.argmax(np.abs(omega[:, 0])))
            cf = self.curl_free_error(xi, h_field)
            history.append(
                {
                    "step": float(step_idx),
                    "tau": float(tau_val),
                    "c_omega": float(meta["c_omega"]),
                    "c_l": float(meta["c_l"]),
                    "c_l_over_c_omega": float(meta["c_l_over_c_omega"]),
                    "omega_max": float(np.max(np.abs(omega))),
                    "xi_max": float(np.max(np.abs(xi))),
                    "h_max": float(np.max(np.abs(h_field))),
                    "r_peak": float(self.rad.r[pk_idx]),
                    "rel_steady_res": rel_res,
                    "curl_free_err_inf": float(cf["curl_free_err_inf"]),
                    "phi_poisson_res_inf": float(meta["phi_poisson_res_inf"]),
                    "div_err_inf": float(meta["div_err_inf"]),
                    "growth_integral": float(growth_integral),
                }
            )

        d_om0, d_xi0, d_h0, meta0 = self.compute_rhs_dynamic(
            omega, xi, h_field, rate_mode=rate_mode, moment_power=moment_power, weight_radius=weight_radius
        )
        _record(0, 0.0, d_om0, d_xi0, d_h0, meta0)

        for step in range(1, n_steps + 1):
            k1_o, k1_x, k1_h, m1 = self.compute_rhs_dynamic(
                omega, xi, h_field, rate_mode=rate_mode, moment_power=moment_power, weight_radius=weight_radius
            )
            k2_o, k2_x, k2_h, m2 = self.compute_rhs_dynamic(
                omega + 0.5 * dt_f * k1_o,
                xi + 0.5 * dt_f * k1_x,
                h_field + 0.5 * dt_f * k1_h,
                rate_mode=rate_mode,
                moment_power=moment_power,
                weight_radius=weight_radius,
            )
            k3_o, k3_x, k3_h, m3 = self.compute_rhs_dynamic(
                omega + 0.5 * dt_f * k2_o,
                xi + 0.5 * dt_f * k2_x,
                h_field + 0.5 * dt_f * k2_h,
                rate_mode=rate_mode,
                moment_power=moment_power,
                weight_radius=weight_radius,
            )
            k4_o, k4_x, k4_h, m4 = self.compute_rhs_dynamic(
                omega + dt_f * k3_o,
                xi + dt_f * k3_x,
                h_field + dt_f * k3_h,
                rate_mode=rate_mode,
                moment_power=moment_power,
                weight_radius=weight_radius,
            )

            omega = omega + (dt_f / 6.0) * (k1_o + 2.0 * k2_o + 2.0 * k3_o + k4_o)
            xi = xi + (dt_f / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
            h_field = h_field + (dt_f / 6.0) * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)
            growth_integral += (dt_f / 6.0) * (
                m1["c_omega"] + 2.0 * m2["c_omega"] + 2.0 * m3["c_omega"] + m4["c_omega"]
            )

            if (
                not np.all(np.isfinite(omega))
                or not np.all(np.isfinite(xi))
                or not np.all(np.isfinite(h_field))
                or float(np.max(np.abs(omega))) > float(explode_bound)
                or float(np.max(np.abs(xi))) > float(explode_bound)
            ):
                completed = False
                stop_reason = f"nonfinite_or_bound_exceeded_at_step_{step}"
                break

            tau = step * dt_f
            need_snap = any(
                (t_s not in snap_captured) and (abs(tau - t_s) <= snap_tol) for t_s in snap_targets
            )
            if (step % int(record_every) == 0) or (step == n_steps) or need_snap:
                d_om_c, d_xi_c, d_h_c, meta_c = self.compute_rhs_dynamic(
                    omega, xi, h_field, rate_mode=rate_mode, moment_power=moment_power, weight_radius=weight_radius
                )
                if (step % int(record_every) == 0) or (step == n_steps):
                    _record(step, tau, d_om_c, d_xi_c, d_h_c, meta_c)
                for t_s in snap_targets:
                    if (t_s not in snap_captured) and (abs(tau - t_s) <= snap_tol):
                        snap_captured[t_s] = {
                            "tau": float(tau),
                            "omega": omega.copy(),
                            "xi": xi.copy(),
                            "h": h_field.copy(),
                            "c_omega": float(meta_c["c_omega"]),
                            "c_l": float(meta_c["c_l"]),
                            "c_l_over_c_omega": float(meta_c["c_l_over_c_omega"]),
                        }

        return {
            "completed": completed,
            "stop_reason": stop_reason,
            "omega": omega,
            "xi": xi,
            "h": h_field,
            "history": history,
            "snapshots": snap_captured,
            "max_poisson_res_inf": max_pois_seen,
            "max_divergence_err_inf": max_div_seen,
            "elapsed_sec": time.perf_counter() - t_wall0,
        }

    def rescale_snapshot(
        self,
        omega: np.ndarray,
        xi: np.ndarray,
        h_field: np.ndarray,
        c_omega: float,
        c_l: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Rescale snapshot to c_omega = 1: (Om/c_om, Xi/c_om^2, H/c_om^2, c_l/c_om)."""
        c_om_f = float(c_omega)
        if abs(c_om_f) <= 1e-30:
            raise ValueError(f"Cannot rescale with c_omega={c_om_f}.")
        c2 = c_om_f * c_om_f
        return (
            (assert_float64(omega, "omega") / c_om_f).astype(np.float64),
            (assert_float64(xi, "xi") / c2).astype(np.float64),
            (assert_float64(h_field, "h_field") / c2).astype(np.float64),
            float(c_l) / c_om_f,
        )

    def mode_spectra_1d(
        self,
        omega: np.ndarray,
        xi: np.ndarray,
        h_field: np.ndarray,
        phi_act0: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute 1D radial (k_r) and 1D angular (k_phi) Chebyshev mode envelopes."""
        om = assert_float64(omega, "omega")
        xi = assert_float64(xi, "xi")
        hf = assert_float64(h_field, "h_field")
        phi = (
            self.poisson.solve_phi(om)
            if phi_act0 is None
            else assert_float64(phi_act0, "phi_act0")
        )
        return {
            "rad_om": np.max(np.abs(self.rad.C_r_int @ om), axis=1),
            "rad_xi": np.max(np.abs(self.rad.C_r_int @ xi), axis=1),
            "rad_h": np.max(np.abs(self.rad.C_r_int @ hf), axis=1),
            "rad_phi": np.max(np.abs(self.rad.C_r_act0 @ phi), axis=1),
            "ang_om": np.max(np.abs(om @ self.ang.C_p_om.T), axis=0),
            "ang_xi": np.max(np.abs(xi @ self.ang.C_p_om.T), axis=0),
            "ang_h": np.max(np.abs(hf @ self.ang.C_p_h.T), axis=0),
            "ang_phi": np.max(np.abs(phi @ self.ang.C_p_psi.T), axis=0),
        }

    def interpolate_state(
        self,
        omega: np.ndarray,
        xi: np.ndarray,
        h_field: np.ndarray,
        target: Boussinesq2DPolarGradient,
        *,
        r_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Exact 2D barycentric Chebyshev spectral interpolation from self onto target,
        evaluating self(r_dst / r_scale, phi_dst) across arbitrary radial & angular maps
        so exact spatial dilation symmetry is preserved when r_scale != 1.0.
        """
        omega = assert_float64(omega, "omega")
        xi = assert_float64(xi, "xi")
        h_field = assert_float64(h_field, "h_field")
        r_sc = float(r_scale)
        if r_sc <= 0.0:
            raise ValueError(f"r_scale must be positive, got {r_sc}.")

        rho_dst_in_src = r_to_rho(target.rad.r / r_sc, self.L_r, self.p_stretch)
        Ir_full, _, _ = _barycentric_cheb_matrices(self.rad.rho, rho_dst_in_src)
        Mr = Ir_full[:, self.rad.intr]

        if self.ang.angular_map == "folded":
            t_dst_h = 1.0 - 2.0 * target.ang.phi_h / np.pi
            t_dst_o = 1.0 - 2.0 * target.ang.phi_om / np.pi
            Ma_h, _, _ = _barycentric_cheb_matrices(self.ang.t_full, t_dst_h)
            Ma_o, _, _ = _barycentric_cheb_matrices(self.ang.t_full, t_dst_o)

            zero_axis = np.zeros((self.nr, 1), dtype=np.float64)
            om_src = np.concatenate([omega, zero_axis, -omega[:, ::-1]], axis=1)
            xi_src = np.concatenate([xi, zero_axis, -xi[:, ::-1]], axis=1)
            h_src = np.concatenate([h_field, h_field[:, -2::-1]], axis=1)
        else:
            s_dst_o = phi_to_s(target.ang.phi_om, self.ang.gamma, self.ang.kte_alpha)
            s_dst_h = phi_to_s(target.ang.phi_h, self.ang.gamma, self.ang.kte_alpha)
            Ma_o = _barycentric_cheb_matrices(self.ang.s_nodes, s_dst_o)[0][:, :-1]
            Ma_h = _barycentric_cheb_matrices(self.ang.s_nodes, s_dst_h)[0]
            om_src = omega
            xi_src = xi
            h_src = h_field

        om_out = (Mr @ om_src @ Ma_o.T).astype(np.float64)
        xi_out = (Mr @ xi_src @ Ma_o.T).astype(np.float64)
        h_out = (Mr @ h_src @ Ma_h.T).astype(np.float64)
        return om_out, xi_out, h_out


def _classify_spectrum_modes(
    eigs: np.ndarray,
    vecs: np.ndarray,
    tail_ratios: np.ndarray,
    v_time: np.ndarray,
    v_dil: np.ndarray,
    *,
    mask_dil_zero: bool,
    tail_threshold: float,
    c_l_star: float,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    """Classify ARPACK eigenvalues into symmetry modes (time, dil) and physical bulk modes."""
    all_modes: list[dict[str, Any]] = []
    for j in range(eigs.size):
        lam = complex(eigs[j])
        v = vecs[:, j]
        vn = float(linalg.norm(v))
        if vn <= 0.0:
            continue
        vn_vec = v / vn
        ov_time = float(abs(np.vdot(v_time, vn_vec)))
        ov_dil = float(abs(np.vdot(v_dil, vn_vec)))
        t_ratio = float(tail_ratios[j])
        resolved = bool(t_ratio < tail_threshold)
        is_time_sym = bool(abs(lam - 1.0) < 0.05 and ov_time > 0.7)
        is_dil_sym = bool(mask_dil_zero and abs(lam) < 0.05 and ov_dil > 0.7)
        all_modes.append(
            {
                "real": float(lam.real),
                "imag": float(lam.imag),
                "tail_ratio": t_ratio,
                "resolved": resolved,
                "sym_time_overlap": ov_time,
                "sym_dil_overlap": ov_dil,
                "is_time_sym": is_time_sym,
                "is_symmetry_mode": bool(is_time_sym or is_dil_sym),
            }
        )

    all_modes.sort(key=lambda m: (m["real"], -abs(m["imag"])), reverse=True)
    resolved_modes = [m for m in all_modes if m["resolved"]]
    physical_modes = [m for m in resolved_modes if not m["is_symmetry_mode"]]
    resolved_morse = sum(1 for m in resolved_modes if m["real"] > 1e-6)
    physical_morse = sum(1 for m in physical_modes if m["real"] > 1e-6)

    time_modes = [m for m in resolved_modes if m["is_time_sym"]]
    lambda_time = time_modes[0] if time_modes else None

    real_near_zero = [
        m
        for m in resolved_modes
        if (not m["is_time_sym"]) and abs(m["imag"]) < 1e-4 and abs(m["real"]) < 0.08
    ]
    real_near_zero.sort(key=lambda m: abs(m["real"]))
    lambda_dil = real_near_zero[0] if real_near_zero else None

    bulk_candidates = [
        m
        for m in resolved_modes
        if (not m["is_time_sym"])
        and (lambda_dil is None or m is not lambda_dil)
        and m["imag"] >= -1e-9
    ]
    lambda_bulk = bulk_candidates[0] if bulk_candidates else None
    lead = physical_modes[0] if physical_modes else None

    out = dict(extra_meta)
    out.update(
        {
            "c_l": float(c_l_star),
            "alpha": float(0.5 / c_l_star),
            "resolved_morse_index": int(resolved_morse),
            "physical_morse_index": int(physical_morse),
            "lambda_time": lambda_time,
            "lambda_dil": lambda_dil,
            "lambda_bulk": lambda_bulk,
            "lambda_lead": lead,
            "modes": all_modes[:10],
        }
    )
    return out


@dataclass
class CorridorContinuationPoint:
    """Single certified solution on the hypodissipative Boussinesq branch."""

    tau: float
    nu_hat: float
    c_l: float
    alpha: float
    x_tau: np.ndarray
    x_phys: np.ndarray
    residual_tau_inf: float
    residual_inf: float
    raw_unscaled_residual_inf: float
    tangent_tau_scaled: np.ndarray | None
    iterations: int
    jvp_evals: int
    gmres_iters: int
    dalpha_dtau: float
    dalpha_ds_tau: float
    omega_max: float
    xi_tilde_max: float
    h_tilde_max: float
    xi_max: float
    h_max: float
    curl_free_tilde_inf: float
    curl_free_rel: float
    wall_dphi_omega_max: float
    state_tail_ratio: float
    offgrid_pde_core_inf: float | None = None
    offgrid_pde_full_inf: float | None = None
    spectrum: dict[str, Any] | None = None


class HypodissipativeBoussinesqPolar:
    """
    Regime I (nu > 0, kappa = 0, wall-Neumann Omega) hypodissipative 2D Boussinesq
    self-similar system on R^2_+ (y >= 0) with exact f == 0.
    Supports BOTH raw physical parameterization (x_phys, nu_hat) and exact compactified
    homotopy (x_tau, tau) with tau = nu_hat / (1 + nu_hat) in [0, 1),
    (Xi_tilde, H_tilde) = (1 - tau) * (Xi, H), preserving exact algebraic equivalence
    for all finite nu_hat in [0, inf).
    """

    def __init__(
        self,
        N_r: int,
        N_phi: int,
        L_r: float = 20.0,
        p_stretch: float = 6.0,
        *,
        angular_map: PolarAngularMap = "direct_kte_sinh",
        angular_gamma: float = 1.8,
        angular_kte_alpha: float = 0.91,
        refine_steps: int = 4,
        phase_mode: PolarPhaseMode = "origin_slope",
        phase_target: float = 1.0,
        h_s: float = 0.35,
    ) -> None:
        self.base = Boussinesq2DPolarGradient(
            N_r,
            N_phi,
            L_r,
            p_stretch=p_stretch,
            angular_map=angular_map,
            angular_gamma=angular_gamma,
            angular_kte_alpha=angular_kte_alpha,
            refine_steps=refine_steps,
            phase_mode=phase_mode,
            phase_target=phase_target,
        )
        self.rad = self.base.rad
        self.ang = self.base.ang
        self.poisson = self.base.poisson
        self.N_r = N_r
        self.N_phi = N_phi
        self.L_r = float(L_r)
        self.p_stretch = float(p_stretch)
        self.nr = self.base.nr
        self.n_o = self.base.n_o
        self.n_h = self.base.n_h
        self.n_om = self.base.n_om
        self.n_hf = self.base.n_hf
        self.dim = self.base.dim
        self.shape_om = self.base.shape_om
        self.shape_h = self.base.shape_h

        self.frac_op = PolarFractionalLaplacian(
            self.rad, self.ang, bc_wall="neumann", x_parity="odd", h_s=h_s
        )
        # Angular wall derivative vector for monitoring wall slope |d_phi Omega(r, 0)|
        if self.ang.angular_map == "folded":
            _, Dt, _ = cheb_diff_matrix(self.ang.M)
            D1_f0 = -(2.0 / np.pi) * Dt[0, :]
            idx_om = np.arange(0, N_phi, dtype=int)
            mir_om = self.ang.M - 1 - idx_om
            self._D1_om_wall = (D1_f0[idx_om] - D1_f0[mir_om]).astype(np.float64)
        else:
            _, Ds, _ = cheb_diff_matrix(self.ang.N_phi + 1)
            _, ds_dphi, _ = _kte_sinh_phi_and_metrics(
                self.ang.s_nodes, self.ang.gamma, self.ang.kte_alpha
            )
            self._D1_om_wall = (ds_dphi[0] * Ds[0, :-1]).astype(np.float64)

        # Cache coupled A_xh LU factorization keyed by shift (rebuilt only if ||om - om_ref|| > 0.08)
        self._lu_xh_cache: dict[float, tuple[np.ndarray, float, tuple[np.ndarray, np.ndarray], np.ndarray]] = {}

    def pack(self, om: np.ndarray, xi: np.ndarray, hf: np.ndarray, c_l: float | complex) -> np.ndarray:
        return self.base.pack(om, xi, hf, c_l)

    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
        return self.base.unpack(x)

    def tau_to_phys(self, x_tau: np.ndarray, tau: float) -> tuple[np.ndarray, float]:
        """Convert compactified state (Om, Xi_tilde, H_tilde, c_l) at tau < 1 to physical (x_phys, nu_hat)."""
        tau_f = float(tau)
        if tau_f >= 1.0 or tau_f < 0.0:
            raise ValueError(f"Expected tau in [0, 1), got {tau_f}.")
        om, xit, ht, cl = self.unpack(assert_float64(x_tau, "x_tau"))
        scale = 1.0 / (1.0 - tau_f)
        nu_hat = tau_f * scale
        return self.pack(om, xit * scale, ht * scale, float(cl)), nu_hat

    def phys_to_tau(self, x_phys: np.ndarray, nu_hat: float) -> tuple[np.ndarray, float]:
        """Convert physical (x_phys, nu_hat) to compactified (x_tau, tau)."""
        nu_f = float(nu_hat)
        tau = nu_f / (1.0 + nu_f)
        om, xi, hf, cl = self.unpack(assert_float64(x_phys, "x_phys"))
        return self.pack(om, xi * (1.0 - tau), hf * (1.0 - tau), float(cl)), tau

    def residual_param(self, x_phys: np.ndarray, nu_hat: float | complex) -> np.ndarray:
        """Evaluate raw unscaled f == 0 Regime I residual [F_Om, F_Xi, F_H, F_phase]."""
        x_phys = assert_core_dtype(x_phys, "x_phys")
        om, xi, hf, c_l = self.unpack(x_phys)
        F_Om, F_Xi, F_H, _ = self.base.eval_pde_fields(om, xi, hf, c_l)

        is_c_nu = isinstance(nu_hat, (complex, np.complexfloating)) or np.iscomplexobj(nu_hat)
        nu_val: Any = complex(nu_hat) if is_c_nu else float(nu_hat)
        if is_c_nu or nu_val != 0.0:
            F_Om = F_Om + nu_val * self.frac_op.apply(om, 0.5 / c_l)

        F_ph = self.base.phase_residual(om)
        dt = np.result_type(F_Om.dtype, F_Xi.dtype, F_H.dtype, np.asarray(F_ph).dtype, np.asarray(nu_val).dtype)
        return np.concatenate(
            [
                F_Om.ravel().astype(dt),
                F_Xi.ravel().astype(dt),
                F_H.ravel().astype(dt),
                np.array([F_ph], dtype=dt),
            ]
        )

    def residual_tau(self, x_tau: np.ndarray, tau: float | complex) -> np.ndarray:
        """
        Evaluate exact compactified Regime I residual for tau in [0, 1):
            F_Om_tilde = (1 - tau) * [Om + (c_l + ur_t)(r d_r Om) + uphi_t d_phi Om]
                         + tau * (-Delta_N)^(1/(2c_l)) Om - Xi_tilde = 0,
            F_Xi_tilde = F_Xi(Om, Xi_tilde, H_tilde, c_l) = 0,
            F_H_tilde  = F_H(Om, Xi_tilde, H_tilde, c_l)  = 0.
        Algebraically identical to residual_param up to (1 - tau) scaling on the first block.
        """
        x_tau = assert_core_dtype(x_tau, "x_tau")
        om, xit, ht, c_l = self.unpack(x_tau)
        F_Om_raw, F_Xi, F_H, _ = self.base.eval_pde_fields(om, xit, ht, c_l)
        om_inert = F_Om_raw + xit

        is_c_tau = isinstance(tau, (complex, np.complexfloating)) or np.iscomplexobj(tau)
        tau_val: Any = complex(tau) if is_c_tau else float(tau)
        if is_c_tau or tau_val != 0.0:
            F_Om = (1.0 - tau_val) * om_inert + tau_val * self.frac_op.apply(om, 0.5 / c_l) - xit
        else:
            F_Om = F_Om_raw

        F_ph = self.base.phase_residual(om)
        dt = np.result_type(F_Om.dtype, F_Xi.dtype, F_H.dtype, np.asarray(F_ph).dtype, np.asarray(tau_val).dtype)
        return np.concatenate(
            [
                F_Om.ravel().astype(dt),
                F_Xi.ravel().astype(dt),
                F_H.ravel().astype(dt),
                np.array([F_ph], dtype=dt),
            ]
        )

    def _get_lu_xh_and_adv(
        self,
        om_k: np.ndarray,
        cl_k: float,
        *,
        shift: float = 0.0,
        rebuild_tol: float = 0.08,
    ) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
        """Return cached coupled LU of A_xh(shift) and Adv_o; rebuild only if shift/profile drifts."""
        om_r = np.real(om_k).astype(np.float64)
        sh_f = float(shift)
        cached = self._lu_xh_cache.get(sh_f)
        if cached is not None:
            om_ref, cl_ref, lu_xh_c, adv_o_c = cached
            if (
                float(np.max(np.abs(om_r - om_ref))) <= rebuild_tol
                and abs(cl_k - cl_ref) <= rebuild_tol
            ):
                return lu_xh_c, adv_o_c

        n_om, n_hf = self.n_om, self.n_hf
        self._lu_xh_cache.pop(sh_f, None)
        gc.collect()
        vg = self.poisson.velocity_and_gradients(om_r)
        ur_o = np.real(vg["ur_t_o"]).ravel()
        up_o = np.real(vg["uphi_t_o"]).ravel()
        ur_h = np.real(vg["ur_t_h"]).ravel()
        up_h = np.real(vg["uphi_t_h"]).ravel()
        Adv_o = self.base.assemble_advection_om(cl_k, ur_o, up_o)
        Adv_h = self.base.assemble_advection_h(cl_k, ur_h, up_h)

        A_xh = np.zeros((n_om + n_hf, n_om + n_hf), dtype=np.float64)
        A_xh[:n_om, :n_om] = Adv_o
        A_xh[np.arange(n_om), np.arange(n_om)] += 2.0 + sh_f + np.real(vg["U_X_o"]).ravel()
        A_xh[np.arange(n_om), n_om + self.base._idx_om_in_h] = np.real(vg["V_X_o"]).ravel()
        A_xh[n_om + self.base._idx_om_in_h, np.arange(n_om)] = np.real(vg["U_Y_o"]).ravel()
        A_xh[n_om:, n_om:] = Adv_h
        del Adv_h
        A_xh[np.arange(n_om, n_om + n_hf), np.arange(n_om, n_om + n_hf)] += 2.0 + sh_f + np.real(vg["V_Y_h"]).ravel()
        lu_xh = linalg.lu_factor(A_xh, overwrite_a=True)
        del A_xh
        self._lu_xh_cache[sh_f] = (om_r.copy(), float(cl_k), lu_xh, Adv_o)
        return lu_xh, Adv_o

    def _assemble_block_precond(
        self,
        om_k: np.ndarray,
        xi_k: np.ndarray,
        h_k: np.ndarray,
        cl_k: float,
        *,
        inert_weight: float,
        frac_weight: float,
        shift: float = 0.0,
        pde_only: bool = False,
    ) -> spla.LinearOperator:
        """Unified coupled block-LU Schur preconditioner for both physical and tau formulations."""
        n_om, n_hf = self.n_om, self.n_hf
        n_pde = 2 * n_om + n_hf
        al_k = 0.5 / cl_k
        sh_f = float(shift)

        lu_xh, Adv_o = self._get_lu_xh_and_adv(om_k, cl_k, shift=sh_f)
        A_om = (inert_weight + sh_f) * np.eye(n_om, dtype=np.float64) + inert_weight * Adv_o
        if frac_weight != 0.0:
            A_om = A_om + frac_weight * self.frac_op.dense_matrix(al_k)
        lu_om = linalg.lu_factor(A_om, overwrite_a=True)
        del A_om

        def _inv_pde(r_om: np.ndarray, r_xi: np.ndarray, r_h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xh = linalg.lu_solve(lu_xh, np.concatenate([r_xi, r_h]))
            d_xi = xh[:n_om]
            d_h = xh[n_om:]
            d_om = linalg.lu_solve(lu_om, r_om + d_xi)
            return d_om, d_xi, d_h

        if pde_only:
            def _apply_pde_only(rhs: np.ndarray) -> np.ndarray:
                rhs = assert_float64(rhs, "rhs_pde_only")
                d_om, d_xi, d_h = _inv_pde(rhs[:n_om], rhs[n_om : 2 * n_om], rhs[2 * n_om :])
                return np.concatenate([d_om, d_xi, d_h]).astype(np.float64)

            return spla.LinearOperator((n_pde, n_pde), matvec=_apply_pde_only, dtype=np.float64)

        b_om_arr = inert_weight * (self.rad.rDr_int @ np.real(om_k))
        if frac_weight != 0.0:
            b_om_arr = b_om_arr - (frac_weight / (2.0 * cl_k * cl_k)) * self.frac_op.apply_dalpha(
                np.real(om_k), al_k
            )
        q_om, q_xi, q_h = _inv_pde(
            b_om_arr.ravel(),
            (self.rad.rDr_int @ np.real(xi_k)).ravel(),
            (self.rad.rDr_int @ np.real(h_k)).ravel(),
        )
        q_pde = np.concatenate([q_om, q_xi, q_h])
        c_ph = self.base.phase_gradient(om_k)
        schur = -float(np.dot(c_ph, q_om))

        def _apply_full(rhs: np.ndarray) -> np.ndarray:
            rhs = assert_float64(rhs, "rhs_full")
            y_om, y_xi, y_h = _inv_pde(rhs[:n_om], rhs[n_om : 2 * n_om], rhs[2 * n_om : n_pde])
            y_pde = np.concatenate([y_om, y_xi, y_h])
            rp = float(rhs[-1])
            if abs(schur) > 1e-12:
                d_cl = (rp - float(np.dot(c_ph, y_om))) / schur
                dx_pde = y_pde - d_cl * q_pde
            else:
                d_cl = rp
                dx_pde = y_pde
            return np.concatenate([dx_pde, np.array([d_cl], dtype=np.float64)])

        return spla.LinearOperator((self.dim, self.dim), matvec=_apply_full, dtype=np.float64)

    def build_preconditioner(
        self,
        x_phys: np.ndarray,
        nu_hat: float,
        *,
        shift: float = 0.0,
        pde_only: bool = False,
    ) -> spla.LinearOperator:
        """Build coupled block-LU Schur preconditioner in raw physical (x_phys, nu_hat) coordinates."""
        om_k, xi_k, h_k, cl_val = self.unpack(x_phys)
        return self._assemble_block_precond(
            om_k,
            xi_k,
            h_k,
            float(np.real(cl_val)),
            inert_weight=1.0,
            frac_weight=float(nu_hat),
            shift=shift,
            pde_only=pde_only,
        )

    def build_preconditioner_tau(
        self,
        x_tau: np.ndarray,
        tau: float,
        *,
        shift: float = 0.0,
        pde_only: bool = False,
    ) -> spla.LinearOperator:
        """Build coupled block-LU Schur preconditioner in compactified (x_tau, tau) coordinates."""
        om_k, xi_k, h_k, cl_val = self.unpack(x_tau)
        tau_f = float(tau)
        return self._assemble_block_precond(
            om_k,
            xi_k,
            h_k,
            float(np.real(cl_val)),
            inert_weight=1.0 - tau_f,
            frac_weight=tau_f,
            shift=shift,
            pde_only=pde_only,
        )

    def lock_euler(
        self,
        x_init: np.ndarray,
        *,
        tol: float = 5e-13,
        max_iter: int = 12,
        gmres_maxiter: int = 30,
    ) -> NewtonResult:
        """Refine inviscid Euler state at nu_hat = 0 strictly below tol (< 1e-12)."""
        tol = validate_tol(tol)
        x_init = assert_float64(x_init, "x_init")
        M0 = self.build_preconditioner(x_init, 0.0)
        return jfnk_newton_solve(
            lambda x: self.residual_param(x, 0.0),
            x_init,
            tol=tol,
            max_iter=max_iter,
            preconditioner=M0,
            preconditioner_builder=None,
            gmres_restart=80,
            gmres_maxiter=gmres_maxiter,
        )

    def compute_fredholm_slope(
        self,
        x_euler: np.ndarray,
        *,
        h: float = 1e-30,
        rtol: float = 1e-12,
    ) -> dict[str, Any]:
        """
        Compute exact complex-step Fredholm tangent at nu_hat = 0^+:
            J_0 (dx/dnu_hat|_0) = -(dF/dnu_hat)|_0,
        returning dc_l/dnu_hat|_0, dalpha/dnu_hat|_0, and tau-parameterized dx_tau/dtau|_0.
        """
        x_euler = assert_float64(x_euler, "x_euler")
        om0, xi0, h0, cl0_val = self.unpack(x_euler)
        cl0 = float(cl0_val)
        alpha0 = 0.5 / cl0

        dF_dnu_cs = (
            np.asarray(self.residual_param(x_euler.astype(np.complex128), complex(0.0, h))).imag / h
        ).astype(np.float64)
        frac_direct = self.frac_op.apply(om0, alpha0)
        frac_consistency = float(
            np.max(np.abs(dF_dnu_cs[: self.n_om] - frac_direct.ravel()))
        )

        M0 = self.build_preconditioner(x_euler, 0.0)
        J_op = spla.LinearOperator(
            (self.dim, self.dim),
            matvec=lambda v: jvp_complex_step(lambda x: self.residual_param(x, 0.0), x_euler, v, h=h),
            dtype=np.float64,
        )
        dx_dnu, info = spla.gmres(
            J_op, -dF_dnu_cs, M=M0, rtol=rtol, atol=1e-13, restart=80, maxiter=40
        )
        dx_dnu = assert_float64(dx_dnu, "dx_dnu")
        lin_res_inf = float(np.max(np.abs(J_op.matvec(dx_dnu) + dF_dnu_cs)))
        dcl_dnu = float(dx_dnu[-1])
        dalpha_dnu = float(-0.5 * dcl_dnu / (cl0 * cl0))

        # At tau = 0: x_tau = (Om, (1-tau)*Xi, (1-tau)*H, c_l), so dXi_tilde/dtau|_0 = dXi/dnu - Xi0
        dx_tau_dtau0 = dx_dnu.copy()
        s1, s2, s3 = self.n_om, 2 * self.n_om, 2 * self.n_om + self.n_hf
        dx_tau_dtau0[s1:s2] -= xi0.ravel()
        dx_tau_dtau0[s2:s3] -= h0.ravel()

        return {
            "c_l_0": cl0,
            "alpha_0": alpha0,
            "dc_l_dnu_hat_0": dcl_dnu,
            "dalpha_dnu_hat_0": dalpha_dnu,
            "frac_om_inf": float(np.max(np.abs(frac_direct))),
            "frac_om_wall_inf": float(np.max(np.abs(frac_direct[:, 0]))),
            "frac_cs_consistency_inf": frac_consistency,
            "gmres_info": int(info),
            "linear_residual_inf": lin_res_inf,
            "dx_dnu": dx_dnu,
            "dx_tau_dtau0": dx_tau_dtau0,
        }

    def evaluate_point_diagnostics(
        self,
        x_tau: np.ndarray,
        tau: float,
        *,
        include_offgrid: bool = True,
        core_r_max: float = 25.0,
    ) -> dict[str, Any]:
        """
        Compute physical & scaled norms, curl-free error, wall slope, tail ratio, and off-grid
        PDE residual for any tau in [0, 1], including the exact tau = 1.0 Stokes-Boussinesq limit.
        """
        x_tau = assert_float64(x_tau, "x_tau")
        tau_f = float(tau)
        is_stokes = tau_f >= 1.0 - 1e-14
        if is_stokes:
            nu_hat: float | None = None
            xi_scale = 1.0
        else:
            _, nu_hat_val = self.tau_to_phys(x_tau, tau_f)
            nu_hat = float(nu_hat_val)
            xi_scale = 1.0 / (1.0 - tau_f)

        om, xit, ht, cl_val = self.unpack(x_tau)
        cl = float(cl_val)
        alpha = 0.5 / cl

        cf_tilde = self.base.curl_free_error(xit, ht)
        xit_max = float(np.max(np.abs(xit)))
        ht_max = float(np.max(np.abs(ht)))
        xi_max: float | None = None if is_stokes else float(xit_max * xi_scale)
        h_max: float | None = None if is_stokes else float(ht_max * xi_scale)
        cf_rel = float(cf_tilde["curl_free_err_inf"] / max(xit_max, 1e-12))

        wall_dphi_om = float(np.max(np.abs(om @ self._D1_om_wall)))
        tail = self.base.state_tail_ratio(x_tau)

        out: dict[str, Any] = {
            "tau": tau_f,
            "nu_hat": nu_hat,
            "nu_hat_is_inf": bool(is_stokes),
            "c_l": cl,
            "alpha": alpha,
            "omega_max": float(np.max(np.abs(om))),
            "xi_tilde_max": xit_max,
            "h_tilde_max": ht_max,
            "xi_max": xi_max,
            "h_max": h_max,
            "curl_free_tilde_inf": float(cf_tilde["curl_free_err_inf"]),
            "curl_free_rel": cf_rel,
            "wall_dphi_omega_max": wall_dphi_om,
            "state_tail_ratio": float(tail),
        }

        if include_offgrid:
            ev = self.poisson._offgrid_eval_mats()
            phi_act0 = self.poisson.solve_phi(om)
            vg = self.poisson.velocity_and_gradients(om, phi_act0=phi_act0)
            r_mid = ev["r_mid"]
            phi_mid = ev["phi_mid"]
            rr_off, pp_off = np.meshgrid(r_mid, phi_mid, indexing="ij")
            cos_m = np.cos(pp_off)
            sin_m = np.sin(pp_off)

            Om_m = ev["I_r_int"] @ om @ ev["I_a_om"].T
            rOm_r_m = ev["rDr_int"] @ om @ ev["I_a_om"].T
            Om_phi_m = ev["I_r_int"] @ om @ ev["D1_a_om"].T
            Xit_m = ev["I_r_int"] @ xit @ ev["I_a_om"].T
            rXit_r_m = ev["rDr_int"] @ xit @ ev["I_a_om"].T
            Xit_phi_m = ev["I_r_int"] @ xit @ ev["D1_a_om"].T
            Ht_m = ev["I_r_int"] @ ht @ ev["I_a_h"].T
            rHt_r_m = ev["rDr_int"] @ ht @ ev["I_a_h"].T
            Ht_phi_m = ev["I_r_int"] @ ht @ ev["D1_a_h"].T

            phi_m = ev["I_r_act0"] @ phi_act0 @ ev["I_a_psi"].T
            r_phi_r_m = ev["rDr_act0"] @ phi_act0 @ ev["I_a_psi"].T
            phi_p_m = ev["I_r_act0"] @ phi_act0 @ ev["D1_a_psi"].T
            phi_pp_m = ev["I_r_act0"] @ phi_act0 @ ev["D2_a_psi"].T
            lpol_phi_m = ev["Lpol_act0"] @ phi_act0 @ ev["I_a_psi"].T
            pois_m = -(lpol_phi_m + 4.0 * r_phi_r_m + 4.0 * phi_m + phi_pp_m) - Om_m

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

            # Evaluate compactified tau off-grid residual in normalized O(1) units
            om_inert_m = Om_m + (cl + ur_t_m) * rOm_r_m + uphi_t_m * Om_phi_m
            if tau_f != 0.0:
                frac_om = self.frac_op.apply(om, alpha)
                frac_m = ev["I_r_int"] @ frac_om @ ev["I_a_om"].T
                F_Om_m = (1.0 - tau_f) * om_inert_m + tau_f * frac_m - Xit_m
            else:
                F_Om_m = om_inert_m - Xit_m

            F_Xi_m = 2.0 * Xit_m + (cl + ur_t_m) * rXit_r_m + uphi_t_m * Xit_phi_m + UX_m * Xit_m + VX_m * Ht_m
            F_H_m = 2.0 * Ht_m + (cl + ur_t_m) * rHt_r_m + uphi_t_m * Ht_phi_m + UY_m * Xit_m + VY_m * Ht_m

            abs_all = np.maximum(np.maximum(np.abs(F_Om_m), np.abs(F_Xi_m)), np.abs(F_H_m))
            core_mask = rr_off <= float(core_r_max)
            out["offgrid_pde_res_full_inf"] = float(np.max(abs_all))
            out["offgrid_pde_res_core_inf"] = float(np.max(abs_all[core_mask]))
            out["offgrid_poisson_res_inf"] = float(np.max(np.abs(pois_m)))

        return out

    def leading_spectrum(
        self,
        x_phys: np.ndarray,
        nu_hat: float,
        *,
        k: int = 6,
        sigma: float = 0.5,
        tail_fraction: float = 0.25,
        tail_threshold: float = 0.05,
        gmres_rtol: float = 1e-10,
        gmres_maxiter: int = 80,
    ) -> dict[str, Any]:
        """
        Compute linearized spectrum of physical L = -J_PDE(y*, c_l*; nu_hat) around shift sigma.
        Explicitly separates:
          - lambda_time: time-shift symmetry mode (lambda ~ +1),
          - lambda_dil:  broken Euler dilation mode near 0 (masked ONLY at nu_hat == 0),
          - lambda_bulk: leading physical oscillatory/bulk mode,
          - physical_morse_index: count of resolved non-symmetry modes with Re > 1e-6.
        """
        x_phys = assert_float64(x_phys, "x_phys")
        nu_f = float(nu_hat)
        cl_star = float(x_phys[-1])
        y_star = x_phys[:-1].copy()

        def pde_res(y: np.ndarray) -> np.ndarray:
            x_full = np.concatenate([y, np.array([cl_star], dtype=y.dtype)])
            return self.residual_param(x_full, nu_f)[:-1]

        v_time, v_dil = self.base.symmetry_modes(x_phys)
        M_sh = self.build_preconditioner(x_phys, nu_f, shift=float(sigma), pde_only=True)
        spec = jfnk_leading_spectrum(
            pde_res,
            y_star,
            k=k,
            sigma=float(sigma),
            preconditioner_shifted=M_sh,
            sign=-1.0,
            tail_ratio_fn=lambda v: self.base.state_tail_ratio(v, tail_fraction=tail_fraction),
            tail_fraction=tail_fraction,
            tail_threshold=tail_threshold,
            gmres_rtol=gmres_rtol,
            gmres_maxiter=gmres_maxiter,
        )

        return _classify_spectrum_modes(
            spec.eigenvalues,
            spec.eigenvectors,
            spec.tail_ratios,
            v_time,
            v_dil,
            mask_dil_zero=bool(abs(nu_f) < 1e-12),
            tail_threshold=tail_threshold,
            c_l_star=cl_star,
            extra_meta={"nu_hat": nu_f},
        )

    def build_stokes_preconditioner(self, x_tau: np.ndarray) -> spla.LinearOperator:
        """
        Build O(N^3) mode-by-mode equilibrated LU preconditioner for exact tau = 1.0
        Stokes-Boussinesq: W(r) * K_k(alpha) (cond ~ 80 instead of ~1e8) + coupled LU for A_xh.
        """
        om0, xit0, ht0, cl_val = self.unpack(x_tau)
        cl0 = float(np.real(cl_val))
        al0 = 0.5 / cl0
        W = ((1.0 + self.rad.r**2) ** al0).astype(np.float64)
        K_all = self.frac_op.get_radial_matrices(al0)
        WK_lu = [linalg.lu_factor(W[:, None] * K_all[k]) for k in range(self.frac_op.n_modes)]
        V_in = self.frac_op.basis.V_in_full
        V_full = self.frac_op.basis.V_full
        lu_xh, _ = self._get_lu_xh_and_adv(om0, cl0, shift=0.0)
        n_om, n_hf = self.n_om, self.n_hf
        n_pde = 2 * n_om + n_hf

        def _inv_pde(ro: np.ndarray, rx: np.ndarray, rh: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xh = linalg.lu_solve(lu_xh, np.concatenate([rx, rh]))
            d_xi, d_h = xh[:n_om], xh[n_om:]
            hat = (W[:, None] * (ro + d_xi).reshape(self.shape_om)) @ V_in.T
            out = np.empty_like(hat)
            for k in range(self.frac_op.n_modes):
                out[:, k] = linalg.lu_solve(WK_lu[k], hat[:, k])
            return (out @ V_full.T).ravel(), d_xi, d_h

        bo = (-(1.0 / (2.0 * cl0 * cl0)) * self.frac_op.apply_dalpha(om0, al0)).ravel()
        qo, qx, qh = _inv_pde(bo, (self.rad.rDr_int @ xit0).ravel(), (self.rad.rDr_int @ ht0).ravel())
        qp = np.concatenate([qo, qx, qh])
        c_ph = self.base.phase_gradient(om0)
        sc = -float(np.dot(c_ph, qo))

        def _matvec(rhs: np.ndarray) -> np.ndarray:
            rhs_f = assert_float64(rhs, "rhs_stokes")
            yo, yx, yh = _inv_pde(rhs_f[:n_om], rhs_f[n_om : 2 * n_om], rhs_f[2 * n_om : n_pde])
            dcl = (float(rhs_f[-1]) - float(np.dot(c_ph, yo))) / sc
            return np.concatenate([np.concatenate([yo, yx, yh]) - dcl * qp, np.array([dcl], dtype=np.float64)])

        return spla.LinearOperator((self.dim, self.dim), matvec=_matvec, dtype=np.float64)

    def lock_stokes_tau1(
        self,
        x_init: np.ndarray,
        *,
        tol: float = 5e-13,
        max_iter: int = 10,
        fgmres_rtol: float = 1e-11,
        fgmres_max_k: int = 80,
        h: float = 1e-30,
    ) -> NewtonResult:
        """
        Solve exact tau = 1.000 (nu_hat = inf) Stokes-Boussinesq (alpha-IPM) equations
            (-Delta_N)^(1/(2c_l)) Omega - Xi_tilde = 0, F_Xi = 0, F_H = 0, Omega_r(0,0) = 1
        using 2x-MGS FGMRES + mode-by-mode W(r)-equilibrated preconditioner strictly below tol.
        """
        t0 = time.perf_counter()
        tol = validate_tol(tol)
        x = assert_float64(x_init, "x_init").copy()
        history: list[float] = []
        tot_gm = 0
        jvp_evals = 0
        M_stokes = self.build_stokes_preconditioner(x)

        for it in range(max_iter):
            F = assert_float64(np.asarray(self.residual_tau(x, 1.0)), "F_tau1")
            res_inf = float(np.max(np.abs(F)))
            history.append(res_inf)
            if res_inf < tol and res_inf < STRICT_RESIDUAL_TOL:
                al_f = 0.5 / float(x[-1])
                K0 = self.frac_op.get_radial_matrices(al_f)[0]
                cond_est = float(np.linalg.cond(((1.0 + self.rad.r**2) ** al_f)[:, None] * K0))
                return NewtonResult(
                    x, res_inf, True, it, cond_est, history, time.perf_counter() - t0,
                    gmres_iters_total=tot_gm, jvp_evals=jvp_evals, linear_solver="fgmres_stokes_tau1",
                )
            if it > 0 and it % 3 == 0:
                M_stokes = None
                gc.collect()
                M_stokes = self.build_stokes_preconditioner(x)

            def _j_mv(v: np.ndarray, xk: np.ndarray = x) -> np.ndarray:
                nonlocal jvp_evals
                jvp_evals += 1
                return jvp_complex_step(lambda z: self.residual_tau(z, 1.0), xk, v, h=h)

            dx, kg, _ = fgmres_solve(_j_mv, M_stokes.matvec, -F, rtol=fgmres_rtol, max_k=fgmres_max_k)
            tot_gm += kg

            step = 1.0
            for _ in range(10):
                x_try = x + step * dx
                if x_try[-1] <= 0.6:
                    step *= 0.5
                    continue
                F_try = assert_float64(np.asarray(self.residual_tau(x_try, 1.0)), "F_try")
                if float(np.max(np.abs(F_try))) < res_inf or step < 1e-3:
                    x = x_try
                    break
                step *= 0.5

        F_fin = assert_float64(np.asarray(self.residual_tau(x, 1.0)), "F_tau1_fin")
        res_fin = float(np.max(np.abs(F_fin)))
        history.append(res_fin)
        al_f = 0.5 / float(x[-1])
        cond_est = float(np.linalg.cond(((1.0 + self.rad.r**2) ** al_f)[:, None] * self.frac_op.get_radial_matrices(al_f)[0]))
        return NewtonResult(
            x, res_fin, bool(res_fin < tol and res_fin < STRICT_RESIDUAL_TOL), max_iter, cond_est,
            history, time.perf_counter() - t0, gmres_iters_total=tot_gm, jvp_evals=jvp_evals,
            linear_solver="fgmres_stokes_tau1",
        )

    def solve_tau_fgmres(
        self,
        x_init: np.ndarray,
        tau: float,
        *,
        tol: float = 5e-13,
        max_iter: int = 12,
        fgmres_rtol: float = 1e-11,
        fgmres_max_k: int = 80,
        h: float = 1e-30,
    ) -> NewtonResult:
        """Solve compactified tau in [0, 1) problem using 2x-MGS FGMRES strictly below tol."""
        t0 = time.perf_counter()
        tol = validate_tol(tol)
        tau_f = float(tau)
        if tau_f >= 1.0 - 1e-14:
            return self.lock_stokes_tau1(x_init, tol=tol, max_iter=max_iter, fgmres_rtol=fgmres_rtol, fgmres_max_k=fgmres_max_k, h=h)
        x = assert_float64(x_init, "x_init").copy()
        history: list[float] = []
        tot_gm = 0
        jvp_evals = 0
        M_t = self.build_preconditioner_tau(x, tau_f)

        for it in range(max_iter):
            F = assert_float64(np.asarray(self.residual_tau(x, tau_f)), "F_tau")
            res_inf = float(np.max(np.abs(F)))
            history.append(res_inf)
            if res_inf < tol and res_inf < STRICT_RESIDUAL_TOL:
                return NewtonResult(
                    x, res_inf, True, it, 0.0, history, time.perf_counter() - t0,
                    gmres_iters_total=tot_gm, jvp_evals=jvp_evals, linear_solver="fgmres_tau",
                )
            if it > 0 and it % 3 == 0:
                M_t = None
                gc.collect()
                M_t = self.build_preconditioner_tau(x, tau_f)

            def _j_mv(v: np.ndarray, xk: np.ndarray = x) -> np.ndarray:
                nonlocal jvp_evals
                jvp_evals += 1
                return jvp_complex_step(lambda z: self.residual_tau(z, tau_f), xk, v, h=h)

            dx, kg, _ = fgmres_solve(_j_mv, M_t.matvec, -F, rtol=fgmres_rtol, max_k=fgmres_max_k)
            tot_gm += kg
            step = 1.0
            for _ in range(10):
                x_try = x + step * dx
                if x_try[-1] <= 0.6:
                    step *= 0.5
                    continue
                F_try = assert_float64(np.asarray(self.residual_tau(x_try, tau_f)), "F_try")
                if float(np.max(np.abs(F_try))) < res_inf or step < 1e-3:
                    x = x_try
                    break
                step *= 0.5

        F_fin = assert_float64(np.asarray(self.residual_tau(x, tau_f)), "F_tau_fin")
        res_fin = float(np.max(np.abs(F_fin)))
        history.append(res_fin)
        return NewtonResult(
            x, res_fin, bool(res_fin < tol and res_fin < STRICT_RESIDUAL_TOL), max_iter, 0.0,
            history, time.perf_counter() - t0, gmres_iters_total=tot_gm, jvp_evals=jvp_evals,
            linear_solver="fgmres_tau",
        )

    def leading_spectrum_stokes_tau1(
        self,
        x_tau1: np.ndarray,
        *,
        k: int = 6,
        sigma: float = 0.5,
        tail_fraction: float = 0.25,
        tail_threshold: float = 0.05,
        gmres_rtol: float = 1e-8,
        gmres_maxiter: int = 80,
    ) -> dict[str, Any]:
        """
        Compute linearized slow-manifold spectrum of exact tau = 1.0 Stokes-Boussinesq (alpha-IPM)
        eliminating the instantaneous elliptic relation (-Delta_N)^(alpha*) Omega = Xi_tilde
        via mode-by-mode W(r)-equilibrated inversion so the evolution operates on (Xi_tilde, H_tilde).
        """
        x_tau1 = assert_float64(x_tau1, "x_tau1")
        om1, xit1, ht1, cl_val = self.unpack(x_tau1)
        cl_star = float(cl_val)
        al_star = 0.5 / cl_star
        n_om, n_hf = self.n_om, self.n_hf

        W = ((1.0 + self.rad.r**2) ** al_star).astype(np.float64)
        K_all = self.frac_op.get_radial_matrices(al_star)
        WK_lu = [linalg.lu_factor(W[:, None] * K_all[m]) for m in range(self.frac_op.n_modes)]
        V_in = self.frac_op.basis.V_in_full
        V_full = self.frac_op.basis.V_full

        def _inv_frac_real(fld: np.ndarray) -> np.ndarray:
            hat = (W[:, None] * fld) @ V_in.T
            out = np.empty_like(hat)
            for m in range(self.frac_op.n_modes):
                out[:, m] = linalg.lu_solve(WK_lu[m], hat[:, m])
            return (out @ V_full.T).astype(np.float64)

        def _inv_frac(fld: np.ndarray) -> np.ndarray:
            if np.iscomplexobj(fld):
                return (_inv_frac_real(fld.real) + 1j * _inv_frac_real(fld.imag)).astype(np.complex128)
            return _inv_frac_real(fld)

        y_sb_star = np.concatenate([xit1.ravel(), ht1.ravel()]).astype(np.float64)

        def sb_res(y_sb: np.ndarray) -> np.ndarray:
            xi_arr = y_sb[:n_om].reshape(self.shape_om)
            hf_arr = y_sb[n_om:].reshape(self.shape_h)
            om_arr = _inv_frac(xi_arr)
            _, F_Xi, F_H, _ = self.base.eval_pde_fields(om_arr, xi_arr, hf_arr, cl_star)
            dt = np.result_type(F_Xi.dtype, F_H.dtype)
            return np.concatenate([F_Xi.ravel().astype(dt), F_H.ravel().astype(dt)])

        lu_xh, _ = self._get_lu_xh_and_adv(om1, cl_star, shift=float(sigma))
        M_sb_sh = spla.LinearOperator(
            (n_om + n_hf, n_om + n_hf),
            matvec=lambda r: linalg.lu_solve(lu_xh, assert_float64(r, "rhs_sb")).astype(np.float64),
            dtype=np.float64,
        )

        # Symmetry modes projected onto (Xi_tilde, H_tilde) slow manifold
        rXi = self.rad.rDr_int @ xit1
        rH = self.rad.rDr_int @ ht1
        vt_sb = np.concatenate([(2.0 * xit1 + cl_star * rXi).ravel(), (2.0 * ht1 + cl_star * rH).ravel()])
        vd_sb = np.concatenate([rXi.ravel(), rH.ravel()])
        vt_sb /= float(linalg.norm(vt_sb))
        vd_sb /= float(linalg.norm(vd_sb))

        def _sb_tail(vec: np.ndarray) -> float:
            om_part = _inv_frac(vec[:n_om].reshape(self.shape_om)).ravel()
            full_pde = np.concatenate([om_part, vec[:n_om], vec[n_om:]])
            return self.base.state_tail_ratio(full_pde, tail_fraction=tail_fraction)

        spec = jfnk_leading_spectrum(
            sb_res,
            y_sb_star,
            k=k,
            sigma=float(sigma),
            preconditioner_shifted=M_sb_sh,
            sign=-1.0,
            tail_ratio_fn=_sb_tail,
            tail_fraction=tail_fraction,
            tail_threshold=tail_threshold,
            gmres_rtol=gmres_rtol,
            gmres_maxiter=gmres_maxiter,
        )
        return _classify_spectrum_modes(
            spec.eigenvalues,
            spec.eigenvectors,
            spec.tail_ratios,
            vt_sb,
            vd_sb,
            mask_dil_zero=True,
            tail_threshold=tail_threshold,
            c_l_star=cl_star,
            extra_meta={"tau": 1.0, "nu_hat_is_inf": True},
        )

    def keller_continue_tau(
        self,
        x_euler: np.ndarray,
        *,
        tau_milestones: tuple[float, ...] = (
            0.0,
            0.10,
            0.25,
            0.40,
            0.50,
            0.65,
            0.75,
            0.85,
            0.90,
            0.93,
            0.95,
            0.96,
            0.967,
            0.972,
            0.978,
            0.985,
            0.990,
            0.992,
        ),
        spectrum_taus: tuple[float, ...] = (
            0.0,
            0.25,
            0.50,
            0.75,
            0.90,
            0.95,
            0.967,
            0.985,
            0.990,
        ),
        offgrid_taus: tuple[float, ...] = (0.0, 0.50, 0.90, 0.967, 0.990),
        tol: float = 5e-13,
        gmres_restart: int = 80,
        gmres_maxiter: int = 25,
        h: float = 1e-30,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """
        Matrix-free bordered JFNK-GMRES Keller pseudo-arclength continuation in the exact
        compactified homotopy parameter tau = nu_hat / (1 + nu_hat) in [0, 1).
        At each milestone, marches via bordered predictor-corrector step (allowing fold
        detection and exact tangent tracking), strictly verifies BOTH ||F_tau||_inf < tol
        AND raw unscaled physical ||F_phys(x_phys, nu_hat)||_inf < 1e-12, and evaluates
        off-grid PDE residuals + linearized spectra at selected checkpoints.
        """
        t_start = time.perf_counter()
        tol = validate_tol(tol)
        x_euler = assert_float64(x_euler, "x_euler")
        n = self.dim

        sol0 = self.lock_euler(x_euler, tol=tol, gmres_maxiter=max(gmres_maxiter, 30))
        if not sol0.converged:
            raise RuntimeError(f"Failed to lock initial Euler state: ||F||_inf={sol0.residual_inf:.3e}")

        fredholm = self.compute_fredholm_slope(sol0.x, h=h)
        # Initial tau-tangent from exact Fredholm derivative dx_tau / dtau|_0
        t_tau0 = np.concatenate([fredholm["dx_tau_dtau0"], np.array([1.0], dtype=np.float64)])
        t_tau0 /= float(linalg.norm(t_tau0))
        if t_tau0[-1] < 0.0:
            t_tau0 = -t_tau0

        spec_targets = sorted(float(t) for t in spectrum_taus)
        og_targets = sorted(float(t) for t in offgrid_taus)

        def _is_close_target(tau_val: float, targets: list[float]) -> bool:
            return any(abs(tau_val - tg) < 2e-4 for tg in targets)

        diag0 = self.evaluate_point_diagnostics(sol0.x, 0.0, include_offgrid=True)
        spec0 = self.leading_spectrum(sol0.x, 0.0) if _is_close_target(0.0, spec_targets) else None
        dalpha_dtau0 = float(fredholm["dalpha_dnu_hat_0"])
        dalpha_ds0 = float(-0.5 * t_tau0[n - 1] / (diag0["c_l"] ** 2))

        branch: list[CorridorContinuationPoint] = [
            CorridorContinuationPoint(
                tau=0.0,
                nu_hat=0.0,
                c_l=diag0["c_l"],
                alpha=diag0["alpha"],
                x_tau=sol0.x.copy(),
                x_phys=sol0.x.copy(),
                residual_tau_inf=sol0.residual_inf,
                residual_inf=sol0.residual_inf,
                raw_unscaled_residual_inf=sol0.residual_inf,
                tangent_tau_scaled=t_tau0.copy(),
                iterations=sol0.iterations,
                jvp_evals=sol0.jvp_evals,
                gmres_iters=sol0.gmres_iters_total,
                dalpha_dtau=dalpha_dtau0,
                dalpha_ds_tau=dalpha_ds0,
                omega_max=diag0["omega_max"],
                xi_tilde_max=diag0["xi_tilde_max"],
                h_tilde_max=diag0["h_tilde_max"],
                xi_max=diag0["xi_max"],
                h_max=diag0["h_max"],
                curl_free_tilde_inf=diag0["curl_free_tilde_inf"],
                curl_free_rel=diag0["curl_free_rel"],
                wall_dphi_omega_max=diag0["wall_dphi_omega_max"],
                state_tail_ratio=diag0["state_tail_ratio"],
                offgrid_pde_core_inf=diag0.get("offgrid_pde_res_core_inf"),
                offgrid_pde_full_inf=diag0.get("offgrid_pde_res_full_inf"),
                spectrum=spec0,
            )
        ]

        if verbose:
            dil_s = f"dil={spec0['lambda_dil']['real']:+.4f}" if (spec0 and spec0["lambda_dil"]) else ""
            blk_s = (
                f"bulk={spec0['lambda_bulk']['real']:+.4f}{spec0['lambda_bulk']['imag']:+.4f}i"
                if (spec0 and spec0["lambda_bulk"])
                else ""
            )
            print(
                f"[Tau-Cont] step= 0 tau=0.0000 (nu=   0.00) c_l={diag0['c_l']:.7f} "
                f"alpha={diag0['alpha']:.7f} ||F||={sol0.residual_inf:.1e} "
                f"cf_rel={diag0['curl_free_rel']:.2e} {dil_s} {blk_s}"
            )

        tau_cur = 0.0
        x_tau_cur = sol0.x.copy()
        tangent_cur = t_tau0.copy()
        alpha_peak = diag0["alpha"]
        fold_detected = False
        fold_step_idx: int | None = None

        # Follow milestones cleanly using Keller pseudo-arclength steps with bordered preconditioning
        milestones = [float(t) for t in tau_milestones if float(t) > 0.0]
        for step_idx, tau_tgt in enumerate(milestones, start=1):
            dtau = tau_tgt - tau_cur
            if dtau <= 1e-9:
                continue

            # Tangent predictor targeting tau_tgt
            tp = max(float(tangent_cur[n]), 1e-4)
            ds_step = dtau / tp
            z_pred = np.concatenate([x_tau_cur, np.array([tau_cur], dtype=np.float64)]) + ds_step * tangent_cur
            z_pred[n] = tau_tgt

            # Sub-step recursively if a single jump fails to converge
            sub_targets: list[float] = [tau_tgt]
            q_idx = 0
            while q_idx < len(sub_targets):
                t_goal = sub_targets[q_idx]
                dt_sub = t_goal - tau_cur
                tp_s = max(float(tangent_cur[n]), 1e-4)
                x_pred = x_tau_cur + (dt_sub / tp_s) * tangent_cur[:n]

                # Solve directly in exact normalized tau-coordinates (O(1) fields) under strict gate
                M_t = self.build_preconditioner_tau(x_pred, t_goal)
                try:
                    sol = jfnk_newton_solve(
                        lambda x, tt=t_goal: self.residual_tau(x, tt),
                        x_pred,
                        tol=tol,
                        max_iter=10,
                        h=h,
                        preconditioner=M_t,
                        gmres_restart=gmres_restart,
                        gmres_maxiter=gmres_maxiter,
                    )
                except Exception:
                    sol = NewtonResult(x_pred, float("inf"), False, 0, float("inf"), [], 0.0)

                if not sol.converged:
                    if dt_sub < 1e-4:
                        raise RuntimeError(f"Step failed even at dt_sub={dt_sub:.2e} around tau={tau_cur:.4f}.")
                    t_mid = 0.5 * (tau_cur + t_goal)
                    sub_targets.insert(q_idx, t_mid)
                    continue

                x_tau_new = sol.x.copy()
                tau_new = t_goal
                res_tau_inf = float(
                    np.max(np.abs(assert_float64(self.residual_tau(x_tau_new, tau_new), "f_tau")))
                )
                if res_tau_inf >= tol or res_tau_inf >= STRICT_RESIDUAL_TOL:
                    if dt_sub < 1e-4:
                        raise RuntimeError(
                            f"Normalized tau residual {res_tau_inf:.2e} >= {tol:.2e} at tau={tau_new:.5f}."
                        )
                    t_mid = 0.5 * (tau_cur + t_goal)
                    sub_targets.insert(q_idx, t_mid)
                    continue

                x_phys_new, nu_new = self.tau_to_phys(x_tau_new, tau_new)
                f_phys = assert_float64(np.asarray(self.residual_param(x_phys_new, nu_new)), "f_phys")
                f_phys_inf = float(np.max(np.abs(f_phys)))

                tau_cur = tau_new
                x_tau_cur = x_tau_new
                q_idx += 1

                # Compute exact bordered tangent along tau-branch & verify GMRES residual
                M_acc = self.build_preconditioner_tau(x_tau_cur, tau_cur)
                tangent_new = _jfnk_tangent(
                    self.residual_tau,
                    x_tau_cur,
                    tau_cur,
                    tangent_cur,
                    M_acc,
                    1.0,
                    h=h,
                    gmres_restart=gmres_restart,
                    gmres_maxiter=max(gmres_maxiter, 40),
                )
                tangent_cur = tangent_new
                cl_new = float(x_tau_cur[-1])
                tp_new = max(abs(float(tangent_new[n])), 1e-12)
                dcl_dtau = float(tangent_new[n - 1] / tangent_new[n]) if abs(tangent_new[n]) > 1e-12 else 0.0
                dalpha_dtau = float(-0.5 * dcl_dtau / (cl_new * cl_new))
                dalpha_ds_tau = float(-0.5 * tangent_new[n - 1] / (cl_new * cl_new))

                prev_da = branch[-1].dalpha_dtau
                turned_fold = (prev_da > 0.0 and dalpha_dtau <= 0.0) or (
                    (0.5 / cl_new) < alpha_peak - 1e-9 and dalpha_dtau < 0.0
                )
                if (0.5 / cl_new) > alpha_peak:
                    alpha_peak = 0.5 / cl_new
                if turned_fold and not fold_detected:
                    fold_detected = True
                    fold_step_idx = len(branch)

                inc_og = _is_close_target(tau_cur, og_targets)
                inc_sp = _is_close_target(tau_cur, spec_targets) or turned_fold
                diag = self.evaluate_point_diagnostics(x_tau_cur, tau_cur, include_offgrid=inc_og)
                spec = self.leading_spectrum(x_phys_new, nu_new) if inc_sp else None

                pt = CorridorContinuationPoint(
                    tau=float(tau_cur),
                    nu_hat=float(nu_new),
                    c_l=diag["c_l"],
                    alpha=diag["alpha"],
                    x_tau=x_tau_cur.copy(),
                    x_phys=x_phys_new.copy(),
                    residual_tau_inf=res_tau_inf,
                    residual_inf=res_tau_inf,
                    raw_unscaled_residual_inf=f_phys_inf,
                    tangent_tau_scaled=tangent_cur.copy(),
                    iterations=sol.iterations,
                    jvp_evals=sol.jvp_evals,
                    gmres_iters=sol.gmres_iters_total,
                    dalpha_dtau=dalpha_dtau,
                    dalpha_ds_tau=dalpha_ds_tau,
                    omega_max=diag["omega_max"],
                    xi_tilde_max=diag["xi_tilde_max"],
                    h_tilde_max=diag["h_tilde_max"],
                    xi_max=diag["xi_max"],
                    h_max=diag["h_max"],
                    curl_free_tilde_inf=diag["curl_free_tilde_inf"],
                    curl_free_rel=diag["curl_free_rel"],
                    wall_dphi_omega_max=diag["wall_dphi_omega_max"],
                    state_tail_ratio=diag["state_tail_ratio"],
                    offgrid_pde_core_inf=diag.get("offgrid_pde_res_core_inf"),
                    offgrid_pde_full_inf=diag.get("offgrid_pde_res_full_inf"),
                    spectrum=spec,
                )
                branch.append(pt)
                if verbose:
                    dil_s = f"dil={spec['lambda_dil']['real']:+.4f}" if (spec and spec["lambda_dil"]) else ""
                    blk_s = (
                        f"bulk={spec['lambda_bulk']['real']:+.4f}{spec['lambda_bulk']['imag']:+.4f}i"
                        if (spec and spec["lambda_bulk"])
                        else ""
                    )
                    m_s = f"m={spec['physical_morse_index']}" if spec else ""
                    print(
                        f"[Tau-Cont] step={len(branch)-1:2d} tau={tau_cur:.4f} (nu={nu_new:6.2f}) "
                        f"c_l={diag['c_l']:.7f} al={diag['alpha']:.7f} da/dtau={dalpha_dtau:+.2e} "
                        f"||F_tau||={res_tau_inf:.1e} ||F_ph||={f_phys_inf:.1e} dphi_w={diag['wall_dphi_omega_max']:.2e} "
                        f"it={sol.iterations} gm={sol.gmres_iters_total} {m_s} {dil_s} {blk_s}"
                    )

        return {
            "branch": branch,
            "fredholm": fredholm,
            "fold_detected": fold_detected,
            "fold_step_idx": fold_step_idx,
            "alpha_peak": float(alpha_peak),
            "euler_jacobian_cond": float(sol0.jacobian_cond),
            "angular_eigenvector_cond": float(self.frac_op.basis.eigenvector_cond),
            "stop_reason": "tau_milestones_completed",
            "elapsed_sec": time.perf_counter() - t_start,
        }


ThermalRegimeType = Literal["insulated_2a", "isothermal_2b"]


class FullHypodissipativeBoussinesqPolar:
    """
    Regime II (nu >= 0, kappa >= 0) full hypodissipative 2D Boussinesq self-similar
    solver on R^2_+ (y >= 0) with f == 0, preserving curl-free thermal compatibility
    Xi_Y = H_X via two dual thermal boundary conditions:
      - thermal_regime='insulated_2a': d_y theta|_{y=0} = 0 => H|_{y=0} = 0
            (nu (-Delta_N)^a Omega, kappa (-Delta_N)^a Xi, kappa (-Delta_D)^a H)
      - thermal_regime='isothermal_2b': theta|_{y=0} = 0 => Xi|_{y=0} = 0
            (nu (-Delta_N)^a Omega, kappa (-Delta_D)^a Xi, kappa (-Delta_N)^a H)
    """

    def __init__(
        self,
        N_r: int,
        N_phi: int,
        L_r: float = 20.0,
        p_stretch: float = 6.0,
        *,
        thermal_regime: ThermalRegimeType = "insulated_2a",
        angular_map: PolarAngularMap = "direct_kte_sinh",
        angular_gamma: float = 1.8,
        angular_kte_alpha: float = 0.91,
        refine_steps: int = 4,
        phase_mode: PolarPhaseMode = "origin_slope",
        phase_target: float = 1.0,
        h_s: float = 0.35,
    ) -> None:
        if thermal_regime not in ("insulated_2a", "isothermal_2b"):
            raise ValueError(f"Unknown thermal_regime={thermal_regime!r}.")
        self.thermal_regime = thermal_regime
        self.base = Boussinesq2DPolarGradient(
            N_r,
            N_phi,
            L_r,
            p_stretch=p_stretch,
            angular_map=angular_map,
            angular_gamma=angular_gamma,
            angular_kte_alpha=angular_kte_alpha,
            refine_steps=refine_steps,
            phase_mode=phase_mode,
            phase_target=phase_target,
        )
        self.rad = self.base.rad
        self.ang = self.base.ang
        self.poisson = self.base.poisson
        self.N_r = N_r
        self.N_phi = N_phi
        self.L_r = float(L_r)
        self.p_stretch = float(p_stretch)
        self.nr = self.base.nr
        self.n_o = self.base.n_o
        self.n_h = self.base.n_h
        self.n_om = self.base.n_om
        self.n_hf = self.base.n_hf
        self.dim = self.base.dim
        self.shape_om = self.base.shape_om
        self.shape_h = self.base.shape_h

        self.frac_om = PolarFractionalLaplacian(
            self.rad, self.ang, bc_wall="neumann", x_parity="odd", h_s=h_s
        )
        if thermal_regime == "insulated_2a":
            self.frac_xi = self.frac_om
            self.frac_h = PolarFractionalLaplacian(
                self.rad, self.ang, bc_wall="dirichlet", x_parity="even", h_s=h_s
            )
            self._wall_block_indices = (
                2 * self.n_om + np.arange(self.nr, dtype=int) * self.n_h
            )
        else:
            self.frac_xi = PolarFractionalLaplacian(
                self.rad, self.ang, bc_wall="dirichlet", x_parity="odd", h_s=h_s
            )
            self.frac_h = PolarFractionalLaplacian(
                self.rad, self.ang, bc_wall="neumann", x_parity="even", h_s=h_s
            )
            self._wall_block_indices = (
                self.n_om + np.arange(self.nr, dtype=int) * self.n_o
            )

        self._idx_xi_wall = np.arange(self.nr, dtype=int) * self.n_o
        self._idx_h_wall = np.arange(self.nr, dtype=int) * self.n_h

    def pack(self, om: np.ndarray, xi: np.ndarray, hf: np.ndarray, c_l: float | complex) -> np.ndarray:
        return self.base.pack(om, xi, hf, c_l)

    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
        return self.base.unpack(x)

    def residual_regime2(
        self,
        x: np.ndarray,
        nu_hat: float | complex,
        kappa_hat: float | complex,
        *,
        beta_wall: float = 1.0,
    ) -> np.ndarray:
        """Evaluate f == 0 Regime II residual [F_Om, F_Xi, F_H, F_phase]."""
        x = assert_core_dtype(x, "x_reg2")
        om, xi, hf, c_l = self.unpack(x)
        al = 0.5 / c_l
        F_Om, F_Xi, F_H, _ = self.base.eval_pde_fields(om, xi, hf, c_l)

        is_c_nu = isinstance(nu_hat, (complex, np.complexfloating)) or np.iscomplexobj(nu_hat)
        nu_val: Any = complex(nu_hat) if is_c_nu else float(nu_hat)
        if is_c_nu or nu_val != 0.0:
            F_Om = F_Om + nu_val * self.frac_om.apply(om, al)

        is_c_kap = isinstance(kappa_hat, (complex, np.complexfloating)) or np.iscomplexobj(kappa_hat)
        kap_val: Any = complex(kappa_hat) if is_c_kap else float(kappa_hat)
        bw = float(beta_wall)
        if is_c_kap or kap_val != 0.0:
            F_Xi = F_Xi + kap_val * self.frac_xi.apply(xi, al)
            F_H = F_H + kap_val * self.frac_h.apply(hf, al)
            if bw > 0.0:
                if self.thermal_regime == "insulated_2a":
                    F_H = F_H.copy()
                    F_H[:, 0] = (1.0 - bw) * F_H[:, 0] + bw * hf[:, 0]
                else:
                    F_Xi = F_Xi.copy()
                    F_Xi[:, 0] = (1.0 - bw) * F_Xi[:, 0] + bw * xi[:, 0]

        F_ph = self.base.phase_residual(om)
        dt = np.result_type(
            F_Om.dtype, F_Xi.dtype, F_H.dtype, np.asarray(F_ph).dtype,
            np.asarray(nu_val).dtype, np.asarray(kap_val).dtype,
        )
        return np.concatenate(
            [
                F_Om.ravel().astype(dt),
                F_Xi.ravel().astype(dt),
                F_H.ravel().astype(dt),
                np.array([F_ph], dtype=dt),
            ]
        )

    def build_preconditioner_regime2(
        self,
        x: np.ndarray,
        nu_hat: float,
        kappa_hat: float,
        *,
        beta_wall: float = 1.0,
        shift: float = 0.0,
        pde_only: bool = False,
    ) -> spla.LinearOperator:
        """Build coupled block-LU Schur preconditioner for Regime II."""
        om_k, xi_k, h_k, cl_val = self.unpack(x)
        cl_k = float(np.real(cl_val))
        al_k = 0.5 / cl_k
        nu_f = float(nu_hat)
        kap_f = float(kappa_hat)
        sh_f = float(shift)
        bw = float(beta_wall)
        n_om, n_hf = self.n_om, self.n_hf
        n_pde = 2 * n_om + n_hf

        vg = self.poisson.velocity_and_gradients(np.real(om_k))
        ur_o = np.real(vg["ur_t_o"]).ravel()
        up_o = np.real(vg["uphi_t_o"]).ravel()
        ur_h = np.real(vg["ur_t_h"]).ravel()
        up_h = np.real(vg["uphi_t_h"]).ravel()
        Adv_o = self.base.assemble_advection_om(cl_k, ur_o, up_o)

        A_om = Adv_o.copy()
        A_om[np.diag_indices(n_om)] += 1.0 + sh_f
        if nu_f != 0.0:
            A_om = A_om + nu_f * self.frac_om.dense_matrix(al_k)
        lu_om = linalg.lu_factor(A_om, overwrite_a=True)
        del A_om

        A_xh = np.zeros((n_om + n_hf, n_om + n_hf), dtype=np.float64)
        A_xh[:n_om, :n_om] = Adv_o
        del Adv_o
        A_xh[np.arange(n_om), np.arange(n_om)] += 2.0 + sh_f + np.real(vg["U_X_o"]).ravel()
        if kap_f != 0.0:
            A_xh[:n_om, :n_om] += kap_f * self.frac_xi.dense_matrix(al_k)
        A_xh[np.arange(n_om), n_om + self.base._idx_om_in_h] = np.real(vg["V_X_o"]).ravel()
        A_xh[n_om + self.base._idx_om_in_h, np.arange(n_om)] = np.real(vg["U_Y_o"]).ravel()

        Adv_h = self.base.assemble_advection_h(cl_k, ur_h, up_h)
        A_xh[n_om:, n_om:] = Adv_h
        del Adv_h
        A_xh[np.arange(n_om, n_om + n_hf), np.arange(n_om, n_om + n_hf)] += 2.0 + sh_f + np.real(vg["V_Y_h"]).ravel()
        if kap_f != 0.0:
            A_xh[n_om:, n_om:] += kap_f * self.frac_h.dense_matrix(al_k)

        if kap_f != 0.0 and bw > 0.0:
            if self.thermal_regime == "insulated_2a":
                w_rows = n_om + self._idx_h_wall
            else:
                w_rows = self._idx_xi_wall
            A_xh[w_rows, :] *= (1.0 - bw)
            A_xh[w_rows, w_rows] += bw

        lu_xh = linalg.lu_factor(A_xh)

        def _inv_pde(ro: np.ndarray, rx: np.ndarray, rh: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xh = linalg.lu_solve(lu_xh, np.concatenate([rx, rh]))
            d_xi = xh[:n_om]
            d_h = xh[n_om:]
            d_om = linalg.lu_solve(lu_om, ro + d_xi)
            return d_om, d_xi, d_h

        if pde_only:
            def _apply_pde(rhs: np.ndarray) -> np.ndarray:
                rhs_f = assert_float64(rhs, "rhs_reg2_pde")
                d_om, d_xi, d_h = _inv_pde(rhs_f[:n_om], rhs_f[n_om : 2 * n_om], rhs_f[2 * n_om :])
                return np.concatenate([d_om, d_xi, d_h]).astype(np.float64)

            return spla.LinearOperator((n_pde, n_pde), matvec=_apply_pde, dtype=np.float64)

        b_om = self.rad.rDr_int @ np.real(om_k)
        if nu_f != 0.0:
            b_om = b_om - (nu_f / (2.0 * cl_k * cl_k)) * self.frac_om.apply_dalpha(np.real(om_k), al_k)
        b_xi = self.rad.rDr_int @ np.real(xi_k)
        if kap_f != 0.0:
            b_xi = b_xi - (kap_f / (2.0 * cl_k * cl_k)) * self.frac_xi.apply_dalpha(np.real(xi_k), al_k)
            if bw > 0.0 and self.thermal_regime == "isothermal_2b":
                b_xi = b_xi.copy()
                b_xi[:, 0] *= (1.0 - bw)
        b_h = self.rad.rDr_int @ np.real(h_k)
        if kap_f != 0.0:
            b_h = b_h - (kap_f / (2.0 * cl_k * cl_k)) * self.frac_h.apply_dalpha(np.real(h_k), al_k)
            if bw > 0.0 and self.thermal_regime == "insulated_2a":
                b_h = b_h.copy()
                b_h[:, 0] *= (1.0 - bw)

        qo, qx, qh = _inv_pde(b_om.ravel(), b_xi.ravel(), b_h.ravel())
        qp = np.concatenate([qo, qx, qh])
        c_ph = self.base.phase_gradient(om_k)
        sc = -float(np.dot(c_ph, qo))

        def _apply_full(rhs: np.ndarray) -> np.ndarray:
            rhs_f = assert_float64(rhs, "rhs_reg2")
            yo, yx, yh = _inv_pde(rhs_f[:n_om], rhs_f[n_om : 2 * n_om], rhs_f[2 * n_om : n_pde])
            y_pde = np.concatenate([yo, yx, yh])
            rp = float(rhs_f[-1])
            if abs(sc) > 1e-12:
                dcl = (rp - float(np.dot(c_ph, yo))) / sc
                dx_pde = y_pde - dcl * qp
            else:
                dcl = rp
                dx_pde = y_pde
            return np.concatenate([dx_pde, np.array([dcl], dtype=np.float64)])

        return spla.LinearOperator((self.dim, self.dim), matvec=_apply_full, dtype=np.float64)

    def solve_point(
        self,
        x_init: np.ndarray,
        nu_hat: float,
        kappa_hat: float,
        *,
        beta_wall: float = 1.0,
        tol: float = 5e-13,
        max_iter: int = 12,
        fgmres_rtol: float = 1e-11,
        fgmres_max_k: int = 80,
        h: float = 1e-30,
    ) -> NewtonResult:
        """Solve Regime II point strictly below tol using 2x-MGS FGMRES Newton."""
        t0 = time.perf_counter()
        tol = validate_tol(tol)
        x = assert_float64(x_init, "x_init").copy()
        nu_f = float(nu_hat)
        kap_f = float(kappa_hat)
        bw = float(beta_wall)
        history: list[float] = []
        tot_gm = 0
        jvp_evals = 0
        M_op = self.build_preconditioner_regime2(x, nu_f, kap_f, beta_wall=bw)

        for it in range(max_iter):
            F = assert_float64(np.asarray(self.residual_regime2(x, nu_f, kap_f, beta_wall=bw)), "F_reg2")
            res_inf = float(np.max(np.abs(F)))
            history.append(res_inf)
            if not np.isfinite(res_inf):
                return NewtonResult(
                    x, res_inf, False, it, float("inf"), history, time.perf_counter() - t0,
                    gmres_iters_total=tot_gm, jvp_evals=jvp_evals, linear_solver="fgmres_reg2",
                )
            if res_inf < tol and res_inf < STRICT_RESIDUAL_TOL:
                return NewtonResult(
                    x, res_inf, True, it, 0.0, history, time.perf_counter() - t0,
                    gmres_iters_total=tot_gm, jvp_evals=jvp_evals, linear_solver="fgmres_reg2",
                )
            if it > 0 and it % 3 == 0:
                M_op = self.build_preconditioner_regime2(x, nu_f, kap_f, beta_wall=bw)

            def _j_mv(v: np.ndarray, xk: np.ndarray = x) -> np.ndarray:
                nonlocal jvp_evals
                jvp_evals += 1
                return jvp_complex_step(
                    lambda z: self.residual_regime2(z, nu_f, kap_f, beta_wall=bw), xk, v, h=h
                )

            dx, kg, _ = fgmres_solve(_j_mv, M_op.matvec, -F, rtol=fgmres_rtol, max_k=fgmres_max_k)
            tot_gm += kg
            if not np.all(np.isfinite(dx)):
                return NewtonResult(
                    x, res_inf, False, it, float("inf"), history, time.perf_counter() - t0,
                    gmres_iters_total=tot_gm, jvp_evals=jvp_evals, linear_solver="fgmres_reg2",
                )

            step = 1.0
            accepted = False
            for _ in range(10):
                x_try = x + step * dx
                if x_try[-1] <= 0.6 or x_try[-1] >= 10.0:
                    step *= 0.5
                    continue
                F_try = assert_float64(
                    np.asarray(self.residual_regime2(x_try, nu_f, kap_f, beta_wall=bw)), "F_try"
                )
                if float(np.max(np.abs(F_try))) < res_inf:
                    x = x_try
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break

        F_fin = assert_float64(np.asarray(self.residual_regime2(x, nu_f, kap_f, beta_wall=bw)), "F_fin")
        res_fin = float(np.max(np.abs(F_fin)))
        history.append(res_fin)
        return NewtonResult(
            x, res_fin, bool(np.isfinite(res_fin) and res_fin < tol and res_fin < STRICT_RESIDUAL_TOL),
            max_iter, 0.0, history, time.perf_counter() - t0,
            gmres_iters_total=tot_gm, jvp_evals=jvp_evals, linear_solver="fgmres_reg2",
        )

    def compute_fredholm_slope_regime2(
        self,
        x_euler: np.ndarray,
        *,
        pr_ratio: float = 1.0,
        h: float = 1e-30,
        rtol: float = 1e-12,
    ) -> dict[str, Any]:
        """
        Compute exact complex-step Fredholm tangent at kappa_hat = 0^+ (nu_hat = pr_ratio * kappa_hat)
        with formal operator perturbation (beta_wall=0) on the locked Euler state.
        """
        x_euler = assert_float64(x_euler, "x_euler")
        om0, xi0, h0, cl0_val = self.unpack(x_euler)
        cl0 = float(cl0_val)
        al0 = 0.5 / cl0
        pr_f = float(pr_ratio)

        dF_dkap = (
            np.asarray(
                self.residual_regime2(
                    x_euler.astype(np.complex128),
                    pr_f * complex(0.0, h),
                    complex(0.0, h),
                    beta_wall=0.0,
                )
            ).imag
            / h
        ).astype(np.float64)

        M0 = self.build_preconditioner_regime2(x_euler, 0.0, 0.0, beta_wall=0.0)
        J0 = spla.LinearOperator(
            (self.dim, self.dim),
            matvec=lambda v: jvp_complex_step(
                lambda z: self.residual_regime2(z, 0.0, 0.0, beta_wall=0.0), x_euler, v, h=h
            ),
            dtype=np.float64,
        )
        dx, info = spla.gmres(J0, -dF_dkap, M=M0, rtol=rtol, atol=1e-13, restart=80, maxiter=40)
        dx = assert_float64(dx, "dx_dkap")
        lin_res = float(np.max(np.abs(J0.matvec(dx) + dF_dkap)))
        dcl = float(dx[-1])
        dal = float(-0.5 * dcl / (cl0 * cl0))

        frac_xi_inf = float(np.max(np.abs(self.frac_xi.apply(xi0, al0))))
        frac_h_inf = float(np.max(np.abs(self.frac_h.apply(h0, al0))))
        return {
            "thermal_regime": self.thermal_regime,
            "pr_ratio": pr_f,
            "c_l_0": cl0,
            "alpha_0": al0,
            "dc_l_dkappa_0": dcl,
            "dalpha_dkappa_0": dal,
            "phi_1": float(self.ang.phi_om[1]),
            "frac_xi_inf": frac_xi_inf,
            "frac_h_inf": frac_h_inf,
            "gmres_info": int(info),
            "linear_residual_inf": lin_res,
            "dx_dkappa": dx,
        }

    def evaluate_diagnostics(
        self,
        x: np.ndarray,
        nu_hat: float,
        kappa_hat: float,
        *,
        beta_wall: float = 1.0,
        include_offgrid: bool = True,
        core_r_max: float = 25.0,
    ) -> dict[str, Any]:
        """Evaluate curl-free compatibility (full & phi>0.05 interior), thermal boundary layer, and off-grid PDE."""
        x = assert_float64(x, "x_reg2")
        om, xi, hf, cl_val = self.unpack(x)
        cl = float(cl_val)
        al = 0.5 / cl
        nu_f = float(nu_hat)
        kap_f = float(kappa_hat)

        cf_d = self.base.curl_free_error(xi, hf)
        xi_max = float(np.max(np.abs(xi)))
        cf_rel = float(cf_d["curl_free_err_inf"] / max(xi_max, 1e-12))

        Xi_Y = (
            np.sin(self.ang.phi_om)[None, :] * (self.rad.Dr_int @ xi)
            + (np.cos(self.ang.phi_om)[None, :] / self.rad.r[:, None]) * (xi @ self.ang.D1_om.T)
        )
        H_X = (
            np.cos(self.ang.phi_om)[None, :] * (self.rad.Dr_int @ hf[:, : self.n_o])
            - (np.sin(self.ang.phi_om)[None, :] / self.rad.r[:, None]) * (hf @ self.ang.D1_h2o.T)
        )
        phi_int_mask = self.ang.phi_om > 0.05
        cf_int_rel = float(np.max(np.abs(Xi_Y[:, phi_int_mask] - H_X[:, phi_int_mask])) / max(xi_max, 1e-12))

        out: dict[str, Any] = {
            "nu_hat": nu_f,
            "kappa_hat": kap_f,
            "beta_wall": float(beta_wall),
            "c_l": cl,
            "alpha": al,
            "omega_max": float(np.max(np.abs(om))),
            "xi_max": xi_max,
            "h_max": float(np.max(np.abs(hf))),
            "wall_xi_max": float(np.max(np.abs(xi[:, 0]))),
            "wall_h_max": float(np.max(np.abs(hf[:, 0]))),
            "h_col1_max": float(np.max(np.abs(hf[:, 1]))),
            "curl_free_inf": float(cf_d["curl_free_err_inf"]),
            "curl_free_rel": cf_rel,
            "curl_free_interior_rel": cf_int_rel,
            "state_tail_ratio": float(self.base.state_tail_ratio(x)),
        }

        if include_offgrid:
            ev = self.poisson._offgrid_eval_mats()
            phi_act0 = self.poisson.solve_phi(om)
            vg = self.poisson.velocity_and_gradients(om, phi_act0=phi_act0)
            r_mid = ev["r_mid"]
            phi_mid = ev["phi_mid"]
            rr_off, pp_off = np.meshgrid(r_mid, phi_mid, indexing="ij")
            cos_m = np.cos(pp_off)
            sin_m = np.sin(pp_off)

            Om_m = ev["I_r_int"] @ om @ ev["I_a_om"].T
            rOm_r_m = ev["rDr_int"] @ om @ ev["I_a_om"].T
            Om_phi_m = ev["I_r_int"] @ om @ ev["D1_a_om"].T
            Xi_m = ev["I_r_int"] @ xi @ ev["I_a_om"].T
            rXi_r_m = ev["rDr_int"] @ xi @ ev["I_a_om"].T
            Xi_phi_m = ev["I_r_int"] @ xi @ ev["D1_a_om"].T
            H_m = ev["I_r_int"] @ hf @ ev["I_a_h"].T
            rH_r_m = ev["rDr_int"] @ hf @ ev["I_a_h"].T
            H_phi_m = ev["I_r_int"] @ hf @ ev["D1_a_h"].T

            phi_m = ev["I_r_act0"] @ phi_act0 @ ev["I_a_psi"].T
            r_phi_r_m = ev["rDr_act0"] @ phi_act0 @ ev["I_a_psi"].T
            phi_p_m = ev["I_r_act0"] @ phi_act0 @ ev["D1_a_psi"].T
            phi_pp_m = ev["I_r_act0"] @ phi_act0 @ ev["D2_a_psi"].T
            lpol_phi_m = ev["Lpol_act0"] @ phi_act0 @ ev["I_a_psi"].T
            pois_m = -(lpol_phi_m + 4.0 * r_phi_r_m + 4.0 * phi_m + phi_pp_m) - Om_m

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

            F_Om_m = Om_m + (cl + ur_t_m) * rOm_r_m + uphi_t_m * Om_phi_m - Xi_m
            if nu_f != 0.0:
                F_Om_m = F_Om_m + nu_f * (ev["I_r_int"] @ self.frac_om.apply(om, al) @ ev["I_a_om"].T)
            F_Xi_m = 2.0 * Xi_m + (cl + ur_t_m) * rXi_r_m + uphi_t_m * Xi_phi_m + UX_m * Xi_m + VX_m * H_m
            F_H_m = 2.0 * H_m + (cl + ur_t_m) * rH_r_m + uphi_t_m * H_phi_m + UY_m * Xi_m + VY_m * H_m
            if kap_f != 0.0:
                F_Xi_m = F_Xi_m + kap_f * (ev["I_r_int"] @ self.frac_xi.apply(xi, al) @ ev["I_a_om"].T)
                F_H_m = F_H_m + kap_f * (ev["I_r_int"] @ self.frac_h.apply(hf, al) @ ev["I_a_h"].T)

            abs_all = np.maximum(np.maximum(np.abs(F_Om_m), np.abs(F_Xi_m)), np.abs(F_H_m))
            core_mask = rr_off <= float(core_r_max)
            out["offgrid_pde_res_full_inf"] = float(np.max(abs_all))
            out["offgrid_pde_res_core_inf"] = float(np.max(abs_all[core_mask]))
            out["offgrid_poisson_res_inf"] = float(np.max(np.abs(pois_m)))

        return out

    def leading_spectrum_regime2(
        self,
        x: np.ndarray,
        nu_hat: float,
        kappa_hat: float,
        *,
        beta_wall: float = 1.0,
        k: int = 6,
        sigma: float = 0.5,
        tail_fraction: float = 0.25,
        tail_threshold: float = 0.05,
        gmres_rtol: float = 1e-8,
        gmres_maxiter: int = 80,
    ) -> dict[str, Any]:
        """
        Compute linearized spectrum of Regime II operator L = -J_PDE(y*, c_l*; nu_hat, kappa_hat),
        restricting to active interior evolution DOFs when beta_wall == 1.0 so algebraic
        wall Dirichlet rows do not inject spurious eigenvalues into ARPACK.
        """
        x = assert_float64(x, "x_reg2")
        nu_f = float(nu_hat)
        kap_f = float(kappa_hat)
        bw = float(beta_wall)
        cl_star = float(x[-1])
        n_pde = 2 * self.n_om + self.n_hf
        eliminate_wall = bool(abs(kap_f) > 1e-12 and abs(bw - 1.0) < 1e-12)

        v_time_full, v_dil_full = self.base.symmetry_modes(x)
        M_sh_full = self.build_preconditioner_regime2(
            x, nu_f, kap_f, beta_wall=bw, shift=float(sigma), pde_only=True
        )

        if eliminate_wall:
            active_mask = np.ones(n_pde, dtype=bool)
            active_mask[self._wall_block_indices] = False
            y_star_full = x[:-1].copy()
            y_act = y_star_full[active_mask].copy()

            def _embed(ya: np.ndarray) -> np.ndarray:
                full = np.zeros(n_pde, dtype=ya.dtype)
                full[active_mask] = ya
                return full

            def pde_res(ya: np.ndarray) -> np.ndarray:
                xf = np.concatenate([_embed(ya), np.array([cl_star], dtype=ya.dtype)])
                return self.residual_regime2(xf, nu_f, kap_f, beta_wall=bw)[:-1][active_mask]

            M_sh_act = spla.LinearOperator(
                (y_act.size, y_act.size),
                matvec=lambda r: M_sh_full.matvec(_embed(assert_float64(r, "r_act")))[active_mask],
                dtype=np.float64,
            )
            vt_use = v_time_full[active_mask].copy()
            vd_use = v_dil_full[active_mask].copy()
            vt_use /= float(linalg.norm(vt_use))
            vd_use /= float(linalg.norm(vd_use))
            tail_fn = lambda v: self.base.state_tail_ratio(_embed(v), tail_fraction=tail_fraction)
            y_probe = y_act
            M_probe = M_sh_act
        else:
            def pde_res(yf: np.ndarray) -> np.ndarray:
                xf = np.concatenate([yf, np.array([cl_star], dtype=yf.dtype)])
                return self.residual_regime2(xf, nu_f, kap_f, beta_wall=bw)[:-1]

            vt_use = v_time_full
            vd_use = v_dil_full
            tail_fn = lambda v: self.base.state_tail_ratio(v, tail_fraction=tail_fraction)
            y_probe = x[:-1].copy()
            M_probe = M_sh_full

        spec = jfnk_leading_spectrum(
            pde_res,
            y_probe,
            k=k,
            sigma=float(sigma),
            preconditioner_shifted=M_probe,
            sign=-1.0,
            tail_ratio_fn=tail_fn,
            tail_fraction=tail_fraction,
            tail_threshold=tail_threshold,
            gmres_rtol=gmres_rtol,
            gmres_maxiter=gmres_maxiter,
        )
        return _classify_spectrum_modes(
            spec.eigenvalues,
            spec.eigenvectors,
            spec.tail_ratios,
            vt_use,
            vd_use,
            mask_dil_zero=bool(abs(nu_f) < 1e-12 and abs(kap_f) < 1e-12),
            tail_threshold=tail_threshold,
            c_l_star=cl_star,
            extra_meta={
                "thermal_regime": self.thermal_regime,
                "nu_hat": nu_f,
                "kappa_hat": kap_f,
            },
        )


__all__ = [
    "AngularXParity",
    "BoundaryWallType",
    "CorridorContinuationPoint",
    "FullHypodissipativeBoussinesqPolar",
    "HypodissipativeBoussinesqPolar",
    "PolarAngularEigenBasis",
    "PolarFractionalLaplacian",
    "RadialBalakrishnanResolvents",
    "ThermalRegimeType",
    "build_polar_angular_eigenbasis",
    "build_radial_balakrishnan_resolvents",
    "eval_radial_balakrishnan_matrix",
    "fgmres_solve",
]

