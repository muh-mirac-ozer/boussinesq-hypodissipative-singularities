"""3D axisymmetric free-space Navier-Stokes rescaling, 5D Biot-Savart Poisson, ARS(2,2,2) IMEX dynamic rescaling, and self-similar residual engine."""

from __future__ import annotations

from typing import Any, Callable, Literal

import numpy as np
from scipy import linalg
from scipy.fft import dst, idst
from scipy.sparse import linalg as spla

from .continuation_fgmres import SpectrumResult, complex_step_jacobian, jfnk_leading_spectrum
from .fractional_operators import FractionalLaplacian5D
from .spectral_maps import (
    Axisymmetric5DPoissonSolver,
    MapType,
    assert_core_dtype,
    assert_float64,
    cheb_2d_tail_ratio,
    evaluate_offgrid_residual_2d,
    folded_cheb_dct_matrices,
    folded_quadrature_weights,
    mapped_folded_ops,
    physical_to_xi,
)

class AxisymNSRescaling:
    """
    64-bit / 128-bit spectral discretization of 3D axisymmetric incompressible
    Navier-Stokes (and Euler when nu = 0) in Hou-Li variables (u_1, omega_1, psi_1)
    under dynamic rescaling:
      -Delta_5 psi_1 = omega_1,
      u^r = -R d_Z psi_1,  u^z = 2 psi_1 + R d_R psi_1,
      F_{u_1} = c_u u_1 + c_l (R d_R + Z d_Z) u_1 + u^r d_R u_1 + u^z d_Z u_1
                - 2 (d_Z psi_1) u_1 - nu Delta_5 u_1,
      F_{omega_1} = (c_u + c_l) omega_1 + c_l (R d_R + Z d_Z) omega_1
                    + u^r d_R omega_1 + u^z d_Z omega_1 - 2 u_1 d_Z u_1 - nu Delta_5 omega_1.

    Zero artificial diffusion, zero spectral filtering, zero boundary clipping.
    Supports both np.float64 and np.complex128 for exact complex-step Jacobians.
    """

    def __init__(
        self,
        N_r: int,
        N_z: int,
        L_r: float,
        L_z: float,
        u1_z_parity: Literal["odd", "even"] = "odd",
        poisson_method: Literal["kron", "sylvester"] = "sylvester",
        build_dense_poisson: bool = False,
        map_type: MapType = "rational",
    ) -> None:
        if u1_z_parity not in ("odd", "even"):
            raise ValueError(f"u1_z_parity must be 'odd' or 'even', got {u1_z_parity}.")
        self.N_r = int(N_r)
        self.N_z = int(N_z)
        self.L_r = float(L_r)
        self.L_z = float(L_z)
        self.u1_z_parity = u1_z_parity
        self.poisson_method = poisson_method
        self.map_type = map_type

        self.poisson = Axisymmetric5DPoissonSolver(
            N_r=self.N_r,
            N_z=self.N_z,
            L_r=self.L_r,
            L_z=self.L_z,
            build_dense=build_dense_poisson or (poisson_method == "kron"),
            map_type=map_type,
        )
        self.ops_r = self.poisson.ops_r
        self.ops_z = self.poisson.ops_z
        self.R = self.poisson.R
        self.Z = self.poisson.Z
        self.RR = self.poisson.RR
        self.ZZ = self.poisson.ZZ
        self.shape = self.RR.shape
        self.n_grid = int(self.RR.size)
        self._frac_u1: FractionalLaplacian5D | None = None
        self._frac_om1: FractionalLaplacian5D | None = None

    def _ensure_fractional_ops(self) -> tuple[FractionalLaplacian5D, FractionalLaplacian5D]:
        if self._frac_om1 is None:
            self._frac_om1 = FractionalLaplacian5D(
                self.N_r, self.N_z, self.L_r, self.L_z, z_parity="odd", map_type=self.map_type
            )
        if self._frac_u1 is None:
            if self.u1_z_parity == "odd":
                self._frac_u1 = self._frac_om1
            else:
                self._frac_u1 = FractionalLaplacian5D(
                    self.N_r, self.N_z, self.L_r, self.L_z, z_parity="even", map_type=self.map_type
                )
        return self._frac_u1, self._frac_om1

    def _z_derivs(self, field: np.ndarray, z_parity: Literal["odd", "even"]) -> tuple[np.ndarray, np.ndarray]:
        if z_parity == "odd":
            return field @ self.ops_z.D1_odd.T, field @ self.ops_z.D2_odd.T
        return field @ self.ops_z.D1_even.T, field @ self.ops_z.D2_even.T

    def laplacian_5d(self, field: np.ndarray, z_parity: Literal["odd", "even"]) -> np.ndarray:
        """Compute exact Delta_5 f = (d_RR + (3/R) d_R + d_ZZ) f for R-even fields."""
        field = assert_core_dtype(field, "field")
        df_dr = self.ops_r.D1_even @ field
        d2f_dr2 = self.ops_r.D2_even @ field
        _, d2f_dz2 = self._z_derivs(field, z_parity)
        return d2f_dr2 + (3.0 / self.R[:, None]) * df_dr + d2f_dz2

    def solve_biot_savart(
        self,
        omega1: np.ndarray,
        refine_steps: int = 2,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Solve -Delta_5 psi_1 = omega_1 and return (psi_1, u_r, u_z, dpsi1_dz, res_inf)."""
        omega1 = assert_core_dtype(omega1, "omega1")
        psi1, res_inf = self.poisson.solve(omega1, method=self.poisson_method, refine_steps=refine_steps)
        u_r, u_z, dpsi1_dz = self.poisson.velocity_from_psi1(psi1)
        return psi1, u_r, u_z, dpsi1_dz, res_inf

    def divergence_check(
        self,
        u_r: np.ndarray,
        u_z: np.ndarray,
        *,
        core_radius: float = 5.0,
        return_details: bool = False,
    ) -> float | dict[str, float]:
        """
        Verify exact 3D axisymmetric incompressibility:
            div(u) = u^r / R + d_R u^r + d_Z u^z
        using parity-matched derivatives (u^r is odd in R, u^z is odd in Z).
        When return_details=True, returns global L_inf, core (R, Z <= core_radius) L_inf,
        far-field L_inf, peak coordinates, and legacy conservative (1/R) d_R(R u^r) comparison.
        """
        u_r = assert_core_dtype(u_r, "u_r")
        u_z = assert_core_dtype(u_z, "u_z")
        div_prod = u_r / self.R[:, None] + (self.ops_r.D1_odd @ u_r) + (u_z @ self.ops_z.D1_odd.T)
        abs_prod = np.abs(div_prod)
        global_inf = float(np.max(abs_prod))
        if not return_details:
            return global_inf

        core_mask = (self.RR <= float(core_radius)) & (self.ZZ <= float(core_radius))
        if np.any(core_mask):
            core_arr = np.where(core_mask, abs_prod, -1.0)
            c_idx = np.unravel_index(int(np.argmax(core_arr)), abs_prod.shape)
            core_inf = float(abs_prod[c_idx])
            core_loc_r = float(self.RR[c_idx])
            core_loc_z = float(self.ZZ[c_idx])
        else:
            core_inf = global_inf
            core_loc_r = float("nan")
            core_loc_z = float("nan")

        far_mask = ~core_mask
        far_inf = float(np.max(abs_prod[far_mask])) if np.any(far_mask) else 0.0
        g_idx = np.unravel_index(int(np.argmax(abs_prod)), abs_prod.shape)

        # Also evaluate conservative (1/R) d_R(R u^r) + d_Z u^z for diagnostic comparison
        div_cons = (self.ops_r.D1_even @ (self.R[:, None] * u_r)) / self.R[:, None] + (u_z @ self.ops_z.D1_odd.T)
        abs_cons = np.abs(div_cons)
        cons_global_inf = float(np.max(abs_cons))
        cons_core_inf = float(np.max(abs_cons[core_mask])) if np.any(core_mask) else cons_global_inf

        return {
            "global_inf": global_inf,
            "core_inf": core_inf,
            "far_field_inf": far_inf,
            "core_radius": float(core_radius),
            "max_loc_R": float(self.RR[g_idx]),
            "max_loc_Z": float(self.ZZ[g_idx]),
            "core_max_loc_R": core_loc_r,
            "core_max_loc_Z": core_loc_z,
            "legacy_conservative_global_inf": cons_global_inf,
            "legacy_conservative_core_inf": cons_core_inf,
        }

    def steady_residual(
        self,
        u1: np.ndarray,
        omega1: np.ndarray,
        c_l: float | complex,
        nu: float = 0.0,
        c_u: float | complex = 1.0,
        alpha: float | complex = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Evaluate steady dynamic-rescaling PDE residuals (F_u1, F_omega1) and return
        (F_u1, F_omega1, psi_1, poisson_res_inf). Supports alpha in (0, 1] for
        hypodissipative (-Delta_5)^alpha viscosity.
        """
        u1 = assert_core_dtype(u1, "u1")
        omega1 = assert_core_dtype(omega1, "omega1")
        if u1.shape != self.shape or omega1.shape != self.shape:
            raise ValueError(f"Expected grid shape {self.shape}, got u1={u1.shape}, omega1={omega1.shape}.")

        psi1, u_r, u_z, dpsi1_dz, poisson_res = self.solve_biot_savart(omega1)

        du1_dr = self.ops_r.D1_even @ u1
        du1_dz, d2u1_dz2 = self._z_derivs(u1, self.u1_z_parity)
        d2u1_dr2 = self.ops_r.D2_even @ u1

        dom1_dr = self.ops_r.D1_even @ omega1
        dom1_dz, d2om1_dz2 = self._z_derivs(omega1, "odd")
        d2om1_dr2 = self.ops_r.D2_even @ omega1

        F_u1 = (
            c_u * u1
            + c_l * (self.RR * du1_dr + self.ZZ * du1_dz)
            + u_r * du1_dr
            + u_z * du1_dz
            - 2.0 * dpsi1_dz * u1
        )
        F_om1 = (
            (c_u + c_l) * omega1
            + c_l * (self.RR * dom1_dr + self.ZZ * dom1_dz)
            + u_r * dom1_dr
            + u_z * dom1_dz
            - 2.0 * u1 * du1_dz
        )

        if nu != 0.0:
            is_complex_alpha = isinstance(alpha, (complex, np.complexfloating)) or np.iscomplexobj(alpha)
            if not is_complex_alpha and float(alpha) == 1.0:
                lap5_u1 = d2u1_dr2 + (3.0 / self.R[:, None]) * du1_dr + d2u1_dz2
                lap5_om1 = d2om1_dr2 + (3.0 / self.R[:, None]) * dom1_dr + d2om1_dz2
                F_u1 = F_u1 - float(nu) * lap5_u1
                F_om1 = F_om1 - float(nu) * lap5_om1
            else:
                frac_u1, frac_om1 = self._ensure_fractional_ops()
                F_u1 = F_u1 + float(nu) * frac_u1.apply(u1, alpha=alpha)
                F_om1 = F_om1 + float(nu) * frac_om1.apply(omega1, alpha=alpha)

        return F_u1, F_om1, psi1, poisson_res

    def rhs_dynamic_rescaling(
        self,
        u1: np.ndarray,
        omega1: np.ndarray,
        c_l: float,
        c_u: float = 1.0,
        nu: float = 0.0,
        alpha: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute time-evolution RHS (du1/dtau, domega1/dtau, poisson_res_inf) = (-F_u1, -F_om1, res)."""
        F_u1, F_om1, _, poisson_res = self.steady_residual(u1, omega1, c_l=c_l, nu=nu, c_u=c_u, alpha=alpha)
        return -F_u1, -F_om1, poisson_res

    def build_linear_preconditioner(
        self,
        c_l: float,
        nu: float,
        c_u: float = 1.0,
        alpha: float = 1.0,
    ) -> spla.LinearOperator:
        """
        Build a fast O(N^3) block-diagonal left preconditioner for jfnk_newton_solve:
          - alpha == 1.0: separable dilation + viscous Sylvester solver via real Schur factors
          - alpha <  1.0: exact fractional resolvent (shift*I + nu*(-Delta_5)^alpha)^{-1}
        """
        dim = 2 * self.n_grid
        nu_f = float(nu)
        c_l_f = float(c_l)
        c_u_f = float(c_u)
        alpha_f = float(alpha)

        if alpha_f == 1.0 and nu_f >= 0.0:
            Ir = np.eye(self.R.size, dtype=np.float64)
            Ar_u = c_u_f * Ir + c_l_f * (self.R[:, None] * self.ops_r.D1_even) + nu_f * self.poisson.neg_L5_r
            Ar_o = (c_u_f + c_l_f) * Ir + c_l_f * (self.R[:, None] * self.ops_r.D1_even) + nu_f * self.poisson.neg_L5_r

            Dz_u = self.ops_z.D1_odd if self.u1_z_parity == "odd" else self.ops_z.D1_even
            Dzz_u = self.ops_z.D2_odd if self.u1_z_parity == "odd" else self.ops_z.D2_even
            Az_u_T = (c_l_f * (self.Z[:, None] * Dz_u) - nu_f * Dzz_u).T
            Az_o_T = (c_l_f * (self.Z[:, None] * self.ops_z.D1_odd) - nu_f * self.ops_z.D2_odd).T

            Ru, Uu = linalg.schur(Ar_u, output="real")
            Ro, Uo = linalg.schur(Ar_o, output="real")
            Szu, Vzu = linalg.schur(Az_u_T, output="real")
            Szo, Vzo = linalg.schur(Az_o_T, output="real")

            def _apply(v: np.ndarray) -> np.ndarray:
                v = assert_float64(v, "v")
                bu = Uu.T @ v[: self.n_grid].reshape(self.shape) @ Vzu
                bo = Uo.T @ v[self.n_grid :].reshape(self.shape) @ Vzo
                xu = Uu @ linalg.solve_sylvester(Ru, Szu, bu) @ Vzu.T
                xo = Uo @ linalg.solve_sylvester(Ro, Szo, bo) @ Vzo.T
                return np.concatenate([xu.ravel(), xo.ravel()])

            return spla.LinearOperator((dim, dim), matvec=_apply, dtype=np.float64)

        frac_u1, frac_om1 = self._ensure_fractional_ops()
        Ir = np.eye(self.R.size, dtype=np.float64)
        Ar_al_u = (frac_u1.Vr * (frac_u1.eigvals_r**alpha_f)[None, :]) @ frac_u1.Vr_inv
        Az_al_u = (frac_u1.Vz * (frac_u1.eigvals_z**alpha_f)[None, :]) @ frac_u1.Vz_inv
        Ar_al_o = (frac_om1.Vr * (frac_om1.eigvals_r**alpha_f)[None, :]) @ frac_om1.Vr_inv
        Az_al_o = (frac_om1.Vz * (frac_om1.eigvals_z**alpha_f)[None, :]) @ frac_om1.Vz_inv
        Dz_u = self.ops_z.D1_odd if self.u1_z_parity == "odd" else self.ops_z.D1_even

        Ar_u = c_u_f * Ir + c_l_f * (self.R[:, None] * self.ops_r.D1_even) + nu_f * Ar_al_u
        Ar_o = (c_u_f + c_l_f) * Ir + c_l_f * (self.R[:, None] * self.ops_r.D1_even) + nu_f * Ar_al_o
        Az_u_T = (c_l_f * (self.Z[:, None] * Dz_u) + nu_f * Az_al_u).T
        Az_o_T = (c_l_f * (self.Z[:, None] * self.ops_z.D1_odd) + nu_f * Az_al_o).T

        Ru, Uu = linalg.schur(Ar_u, output="real")
        Ro, Uo = linalg.schur(Ar_o, output="real")
        Szu, Vzu = linalg.schur(Az_u_T, output="real")
        Szo, Vzo = linalg.schur(Az_o_T, output="real")

        def _apply_frac(v: np.ndarray) -> np.ndarray:
            v = assert_float64(v, "v")
            bu = Uu.T @ v[: self.n_grid].reshape(self.shape) @ Vzu
            bo = Uo.T @ v[self.n_grid :].reshape(self.shape) @ Vzo
            xu = Uu @ linalg.solve_sylvester(Ru, Szu, bu) @ Vzu.T
            xo = Uo @ linalg.solve_sylvester(Ro, Szo, bo) @ Vzo.T
            return np.concatenate([xu.ravel(), xo.ravel()])

        return spla.LinearOperator((dim, dim), matvec=_apply_frac, dtype=np.float64)

    def pack_state(self, u1: np.ndarray, omega1: np.ndarray) -> np.ndarray:
        """Flatten (u1, omega1) into a single 1D state vector."""
        u1 = assert_core_dtype(u1, "u1")
        omega1 = assert_core_dtype(omega1, "omega1")
        return np.concatenate([u1.ravel(), omega1.ravel()])

    def unpack_state(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unpack 1D state vector into (u1, omega1) 2D grids."""
        state = assert_core_dtype(state, "state")
        if state.size != 2 * self.n_grid:
            raise ValueError(f"Expected vector length {2 * self.n_grid}, got {state.size}.")
        u1 = state[: self.n_grid].reshape(self.shape)
        omega1 = state[self.n_grid :].reshape(self.shape)
        return u1, omega1

    def verify_operators_and_mms(self, nu: float = 0.01, c_l: float = 0.5, c_u: float = 1.0) -> dict[str, Any]:
        """
        Exact Method-of-Manufactured-Solutions (MMS) and operator verification:
          Psi_1(R, Z) = Z * exp(-(R^2 + Z^2))
          u_1(R, Z)   = Z * exp(-(R^2 + Z^2))  (if odd) or exp(-(R^2 + Z^2)) (if even)
        Verifies Biot-Savart, divergence-free identity, nonlinear + viscous terms,
        and complex-step vs central finite-difference Jacobian accuracy.
        """
        R = self.RR
        Z = self.ZZ
        r2 = R**2 + Z**2
        exp_f = np.exp(-r2)

        psi1_ex = Z * exp_f
        om1_ex = -Z * exp_f * (4.0 * r2 - 14.0)
        dpsi_dr_ex = -2.0 * R * Z * exp_f
        dpsi_dz_ex = (1.0 - 2.0 * Z**2) * exp_f
        ur_ex = -R * dpsi_dz_ex
        uz_ex = 2.0 * psi1_ex + R * dpsi_dr_ex

        if self.u1_z_parity == "odd":
            u1_ex = Z * exp_f
            du1_dr_ex = -2.0 * R * Z * exp_f
            du1_dz_ex = (1.0 - 2.0 * Z**2) * exp_f
            lap5_u1_ex = Z * exp_f * (4.0 * r2 - 14.0)
        else:
            u1_ex = exp_f
            du1_dr_ex = -2.0 * R * exp_f
            du1_dz_ex = -2.0 * Z * exp_f
            lap5_u1_ex = exp_f * (4.0 * r2 - 10.0)

        # Analytical derivatives of omega_1 = -Z * exp(-r2) * (4*r2 - 14) = Z * exp(-r2) * (14 - 4*r2)
        dom1_dr_ex = 2.0 * R * Z * exp_f * (4.0 * r2 - 18.0)
        dom1_dz_ex = exp_f * (14.0 - 4.0 * r2 - 2.0 * Z**2 * (18.0 - 4.0 * r2))
        # Delta_5(om1_ex) = d2/dR2 + 3/R d/dR + d2/dZ2 of Z * exp(-r2) * (14 - 4*r2):
        # Let g(r2) = (14 - 4*r2)*exp(-r2). g'(r2) = (4*r2 - 18)*exp(-r2), g''(r2) = (22 - 4*r2)*exp(-r2).
        # For f(R, Z) = Z * g(r2): Delta_5 f = Z * (4 * r2 * g''(r2) + 14 * g'(r2)).
        g1 = (4.0 * r2 - 18.0) * exp_f
        g2 = (22.0 - 4.0 * r2) * exp_f
        lap5_om1_ex = Z * (4.0 * r2 * g2 + 14.0 * g1)

        F_u1_ex = (
            c_u * u1_ex
            + c_l * (R * du1_dr_ex + Z * du1_dz_ex)
            + ur_ex * du1_dr_ex
            + uz_ex * du1_dz_ex
            - 2.0 * dpsi_dz_ex * u1_ex
            - nu * lap5_u1_ex
        )
        F_om1_ex = (
            (c_u + c_l) * om1_ex
            + c_l * (R * dom1_dr_ex + Z * dom1_dz_ex)
            + ur_ex * dom1_dr_ex
            + uz_ex * dom1_dz_ex
            - 2.0 * u1_ex * du1_dz_ex
            - nu * lap5_om1_ex
        )

        psi1_num, ur_num, uz_num, _, poisson_res = self.solve_biot_savart(om1_ex)
        div_err = self.divergence_check(ur_num, uz_num)
        F_u1_num, F_om1_num, _, _ = self.steady_residual(u1_ex, om1_ex, c_l=c_l, nu=nu, c_u=c_u)

        psi_err = float(np.max(np.abs(psi1_num - psi1_ex)))
        fu1_err = float(np.max(np.abs(F_u1_num - F_u1_ex)))
        fom1_err = float(np.max(np.abs(F_om1_num - F_om1_ex)))

        # Verify complex-step Jacobian against central finite difference on a sample column
        state0 = assert_float64(self.pack_state(u1_ex, om1_ex), "state0")

        def res_vec(s: np.ndarray) -> np.ndarray:
            u_s, om_s = self.unpack_state(s)
            fu, fom, _, _ = self.steady_residual(u_s, om_s, c_l=c_l, nu=nu, c_u=c_u)
            return np.concatenate([fu.ravel(), fom.ravel()])

        J_cs = complex_step_jacobian(res_vec, state0)
        eps_fd = 1e-7
        col_idx = self.n_grid // 2
        e_col = np.zeros_like(state0)
        e_col[col_idx] = 1.0
        J_fd_col = (res_vec(state0 + eps_fd * e_col) - res_vec(state0 - eps_fd * e_col)) / (2.0 * eps_fd)
        jac_cs_vs_fd_err = float(np.max(np.abs(J_cs[:, col_idx] - J_fd_col)))
        jac_cond = float(np.linalg.cond(J_cs))

        return {
            "N_r": self.N_r,
            "N_z": self.N_z,
            "L_r": self.L_r,
            "L_z": self.L_z,
            "u1_z_parity": self.u1_z_parity,
            "poisson_method": self.poisson_method,
            "poisson_discrete_res_inf": poisson_res,
            "psi1_mms_err_inf": psi_err,
            "divergence_err_inf": div_err,
            "F_u1_mms_err_inf": fu1_err,
            "F_om1_mms_err_inf": fom1_err,
            "jac_cs_vs_fd_err_inf": jac_cs_vs_fd_err,
            "jacobian_cond": jac_cond,
        }


class SelfSimilarAxisymProblem:
    """
    Unified self-similar 3D axisymmetric Hou-Li problem wrapper supporting two modes:
      - mode='viscous': nu = 1.0, c_u = 1.0, c_l = 1 / (2 * alpha), closed square
        2 * N_grid residual system X = [U_1, Omega_1] with no phase condition.
      - mode='euler': nu = 0.0, c_u = 1.0, unknown vector X = [U_1, Omega_1, c_l]
        (dim = 2 * N_grid + 1) closed by 1 smooth integral phase condition:
            iint w(R, Z) * U_1(R, Z)^2 dR dZ - phase_target = 0.
    """

    def __init__(
        self,
        N_r: int,
        N_z: int,
        L_r: float,
        L_z: float,
        *,
        mode: Literal["viscous", "euler"] = "viscous",
        alpha: float = 1.0,
        u1_z_parity: Literal["odd", "even"] = "odd",
        map_type: MapType = "rational",
        poisson_method: Literal["kron", "sylvester"] = "sylvester",
        phase_weight_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        phase_target: float = 1.0,
        forcing: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        if mode not in ("viscous", "euler"):
            raise ValueError(f"mode must be 'viscous' or 'euler', got {mode}.")
        self.mode = mode
        self.alpha = float(alpha)
        self.u1_z_parity = u1_z_parity
        self.map_type = map_type
        self.phase_target = float(phase_target)

        self.model = AxisymNSRescaling(
            N_r=N_r,
            N_z=N_z,
            L_r=L_r,
            L_z=L_z,
            u1_z_parity=u1_z_parity,
            poisson_method=poisson_method,
            map_type=map_type,
        )
        self.shape = self.model.shape
        self.n_grid = self.model.n_grid
        self.dim = 2 * self.n_grid if mode == "viscous" else 2 * self.n_grid + 1

        self.w_r = folded_quadrature_weights(self.model.ops_r)
        self.w_z = folded_quadrature_weights(self.model.ops_z)
        self.W_grid = np.outer(self.w_r, self.w_z)
        if phase_weight_fn is None:
            self.phase_weight = 1.0 / (1.0 + self.model.RR**2 + self.model.ZZ**2)
        else:
            self.phase_weight = assert_float64(
                np.asarray(phase_weight_fn(self.model.RR, self.model.ZZ)), "phase_weight"
            )
        self.W_phase = (self.W_grid * self.phase_weight).astype(np.float64)

        self.forcing: tuple[np.ndarray, np.ndarray] | None = None
        if forcing is not None:
            self.set_forcing(forcing[0], forcing[1])

    def set_forcing(self, f_u1: np.ndarray, f_om1: np.ndarray) -> None:
        """Attach optional constant MMS forcing (S_u1, S_om1) subtracted from residual."""
        f_u1 = assert_float64(f_u1, "f_u1")
        f_om1 = assert_float64(f_om1, "f_om1")
        if f_u1.shape != self.shape or f_om1.shape != self.shape:
            raise ValueError(f"Forcing shapes must match {self.shape}.")
        self.forcing = (f_u1.copy(), f_om1.copy())

    def pack(self, u1: np.ndarray, omega1: np.ndarray, c_l: float | complex | None = None) -> np.ndarray:
        """Pack (u1, omega1[, c_l]) into a 1D state vector matching problem mode."""
        vec = self.model.pack_state(u1, omega1)
        if self.mode == "viscous":
            return vec
        if c_l is None:
            raise ValueError("c_l must be provided when packing mode='euler' state.")
        c_arr = np.array([c_l], dtype=vec.dtype)
        return np.concatenate([vec, c_arr])

    def unpack(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float | complex]:
        """Unpack 1D state vector X into (u1, omega1, c_l)."""
        X = assert_core_dtype(X, "X")
        if X.size != self.dim:
            raise ValueError(f"Expected vector length {self.dim}, got {X.size}.")
        u1, omega1 = self.model.unpack_state(X[: 2 * self.n_grid])
        if self.mode == "viscous":
            c_l: float | complex = 1.0 / (2.0 * self.alpha)
        else:
            c_l = X[-1]
        return u1, omega1, c_l

    def phase_integral(self, u1: np.ndarray) -> float | complex:
        """Compute smooth integral phase functional iint w(R, Z) * U_1^2 dR dZ."""
        u1 = assert_core_dtype(u1, "u1")
        val = np.sum(self.W_phase * (u1 * u1))
        return complex(val) if np.iscomplexobj(u1) else float(val)

    def phase_residual(self, u1: np.ndarray) -> float | complex:
        """Evaluate phase condition residual iint w * U_1^2 dR dZ - phase_target."""
        return self.phase_integral(u1) - self.phase_target

    def normalize_euler_state(
        self,
        u1: np.ndarray,
        omega1: np.ndarray,
        c_l: float,
    ) -> np.ndarray:
        """
        Rescale (U_1, Omega_1) amplitude uniformly by s = sqrt(phase_target / I(U_1))
        and pack [s*U_1, s*Omega_1, c_l] for mode='euler' warm-starting.
        """
        u1 = assert_float64(u1, "u1")
        omega1 = assert_float64(omega1, "omega1")
        cur_int = float(self.phase_integral(u1))
        if cur_int <= 0.0:
            raise ValueError(f"Cannot normalize zero/non-positive phase integral ({cur_int}).")
        scale = float(np.sqrt(self.phase_target / cur_int))
        return self.pack(scale * u1, scale * omega1, float(c_l))

    def residual(
        self,
        X: np.ndarray,
        *,
        alpha: float | complex | None = None,
        nu: float | None = None,
        forcing: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """
        Evaluate self-similar PDE (+ phase if mode='euler') residual in 64/128-bit precision.
        Supports complex alpha for exact complex-step parameter continuation.
        """
        X = assert_core_dtype(X, "X")
        if X.size != self.dim:
            raise ValueError(f"Expected vector length {self.dim}, got {X.size}.")

        u1, omega1 = self.model.unpack_state(X[: 2 * self.n_grid])
        a_eff: float | complex = self.alpha if alpha is None else alpha

        if self.mode == "viscous":
            nu_eff = 1.0 if nu is None else float(nu)
            c_l_eff: float | complex = 1.0 / (2.0 * a_eff)
            fu, fom, _, _ = self.model.steady_residual(u1, omega1, c_l=c_l_eff, nu=nu_eff, c_u=1.0, alpha=a_eff)
        else:
            nu_eff = 0.0 if nu is None else float(nu)
            c_l_eff = X[-1]
            fu, fom, _, _ = self.model.steady_residual(u1, omega1, c_l=c_l_eff, nu=nu_eff, c_u=1.0, alpha=a_eff)

        src = forcing if forcing is not None else self.forcing
        if src is not None:
            fu = fu - src[0]
            fom = fom - src[1]

        out = np.concatenate([fu.ravel(), fom.ravel()])
        if self.mode == "euler":
            p_res = self.phase_residual(u1)
            out = np.concatenate([out, np.array([p_res], dtype=out.dtype)])
        return out

    def build_preconditioner(
        self,
        X_ref: np.ndarray | None = None,
        *,
        alpha: float | None = None,
        nu: float | None = None,
        shift: float = 0.0,
    ) -> spla.LinearOperator:
        """
        Build fast O(N^3) left preconditioner (matching self.dim) for JFNK / continuation / eigs.
        """
        a_eff = float(self.alpha if alpha is None else alpha)
        if self.mode == "viscous":
            nu_eff = 1.0 if nu is None else float(nu)
            c_l_eff = 1.0 / (2.0 * a_eff)
            return self.model.build_linear_preconditioner(
                c_l=c_l_eff, nu=nu_eff, c_u=1.0 + float(shift), alpha=a_eff
            )

        # mode == 'euler' (dim = 2 * n_grid + 1): bordered 1-rank Schur complement
        nu_eff = 0.0 if nu is None else float(nu)
        if X_ref is None:
            c_l_ref = 0.5
            M_base = self.model.build_linear_preconditioner(
                c_l=c_l_ref, nu=nu_eff, c_u=1.0 + float(shift), alpha=1.0
            )

            def _diag_precond(v: np.ndarray) -> np.ndarray:
                v = assert_float64(v, "v")
                return np.concatenate([M_base @ v[:-1], np.array([v[-1]], dtype=np.float64)])

            return spla.LinearOperator((self.dim, self.dim), matvec=_diag_precond, dtype=np.float64)

        X_ref = assert_float64(X_ref, "X_ref")
        u1_ref, om1_ref, c_l_ref = self.unpack(X_ref)
        c_l_ref_f = float(c_l_ref)
        M_base = self.model.build_linear_preconditioner(
            c_l=c_l_ref_f, nu=nu_eff, c_u=1.0 + float(shift), alpha=1.0
        )

        # Column dF_pde / d(c_l)
        du1_dr = self.model.ops_r.D1_even @ u1_ref
        du1_dz, _ = self.model._z_derivs(u1_ref, self.u1_z_parity)
        dom_dr = self.model.ops_r.D1_even @ om1_ref
        dom_dz, _ = self.model._z_derivs(om1_ref, "odd")
        df_u_dcl = self.model.RR * du1_dr + self.model.ZZ * du1_dz
        df_o_dcl = om1_ref + self.model.RR * dom_dr + self.model.ZZ * dom_dz
        f_cl = np.concatenate([df_u_dcl.ravel(), df_o_dcl.ravel()])

        # Phase row g_X = [2 * W_phase * u1_ref, 0]
        g_x = np.zeros(2 * self.n_grid, dtype=np.float64)
        g_x[: self.n_grid] = (2.0 * self.W_phase * u1_ref).ravel()

        w_vec = assert_float64(M_base @ f_cl, "w_vec")
        schur = -float(np.dot(g_x, w_vec))

        def _bordered_precond(v: np.ndarray) -> np.ndarray:
            v = assert_float64(v, "v")
            r_x = v[:-1]
            r_p = float(v[-1])
            y = assert_float64(M_base @ r_x, "M_base_rx")
            if abs(schur) > 1e-12:
                d_cl = (r_p - float(np.dot(g_x, y))) / schur
                d_x = y - d_cl * w_vec
            else:
                d_cl = r_p
                d_x = y
            return np.concatenate([d_x, np.array([d_cl], dtype=np.float64)])

        return spla.LinearOperator((self.dim, self.dim), matvec=_bordered_precond, dtype=np.float64)

    def offgrid_residual(
        self,
        X: np.ndarray,
        *,
        alpha: float | None = None,
        nu: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate 2D off-grid Chebyshev interpolation residual of Biot-Savart -Delta_5 Psi_1 - Omega_1."""
        _, omega1, _ = self.unpack(assert_float64(X, "X"))
        psi1, _ = self.model.poisson.solve(omega1, method=self.model.poisson_method, refine_steps=2)
        return evaluate_offgrid_residual_2d(
            psi1,
            self.model.ops_r,
            self.model.ops_z,
            rhs_fn=omega1,
            z_parity="odd",
        )

    def leading_spectrum(
        self,
        X_star: np.ndarray,
        k: int = 6,
        *,
        sigma: float | None = 0.5,
        tail_threshold: float = 0.05,
        tail_fraction: float = 0.25,
        **kwargs: Any,
    ) -> SpectrumResult:
        """
        Compute the leading k eigenvalues of L = -J(X_star) along with 2D Chebyshev
        tail-ratio filtering and resolved_morse_index (tail_ratio < tail_threshold).
        """
        X_star = assert_float64(X_star, "X_star")
        precond = kwargs.pop("preconditioner_shifted", None)
        if precond is None and sigma is not None:
            precond = self.build_preconditioner(X_star, shift=float(sigma))
        return jfnk_leading_spectrum(
            self.residual,
            X_star,
            k=k,
            sigma=sigma,
            preconditioner_shifted=precond,
            ops_r=self.model.ops_r,
            ops_z=self.model.ops_z,
            u1_z_parity=self.u1_z_parity,
            tail_fraction=tail_fraction,
            tail_threshold=tail_threshold,
            **kwargs,
        )


class IMEXDynamicRescalingIntegrator:
    """
    Second-order L-stable Ascher-Ruuth-Spiteri IMEX-RK (ARS(2,2,2)) time integrator
    for 3D axisymmetric Hou-Li dynamic rescaling equations:
        d(u_1)/dtau     = L_imp,u(u_1) + N_exp,u(u_1, omega_1)
        d(omega_1)/dtau = L_imp,om(omega_1) + N_exp,om(u_1, omega_1)
    where stiff linear damping + hypodissipative diffusion
        L_imp,u(u_1)     = -(c_u * u_1 + nu * (-Delta_5)^alpha u_1)
        L_imp,om(omega1) = -((c_u + c_l) * omega_1 + nu * (-Delta_5)^alpha omega_1)
    is treated implicitly via exact FractionalLaplacian5D.apply_resolvent, and
    dilation + nonlinear advection + vortex stretching are treated explicitly.

    Strictly np.float64, zero artificial diffusion, zero filtering, zero clipping.
    """

    GAMMA = 1.0 - np.sqrt(2.0) / 2.0
    DELTA = 1.0 - 1.0 / (2.0 * (1.0 - np.sqrt(2.0) / 2.0))

    def __init__(self, model: AxisymNSRescaling, alpha: float = 1.0) -> None:
        self.model = model
        self.alpha = float(alpha)
        self.frac_u1, self.frac_om1 = self.model._ensure_fractional_ops()
        self.W_grid = np.outer(
            folded_quadrature_weights(self.model.ops_r),
            folded_quadrature_weights(self.model.ops_z),
        ).astype(np.float64)
        self.R2Z2 = (self.model.RR**2 + self.model.ZZ**2).astype(np.float64)

    def _linear_implicit(
        self,
        u1: np.ndarray,
        omega1: np.ndarray,
        *,
        c_l: float,
        c_u: float,
        nu: float,
        alpha: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        Lu = -float(c_u) * u1
        Lo = -float(c_u + c_l) * omega1
        if nu != 0.0:
            Lu = Lu - float(nu) * self.frac_u1.apply(u1, alpha=alpha)
            Lo = Lo - float(nu) * self.frac_om1.apply(omega1, alpha=alpha)
        return Lu, Lo

    def _explicit_rhs(
        self,
        u1: np.ndarray,
        omega1: np.ndarray,
        tau: float,
        *,
        c_l: float,
        c_u: float,
        nu: float,
        alpha: float,
        forcing_fn: Callable[[float, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        fu_tot, fom_tot, _, poisson_res = self.model.steady_residual(
            u1, omega1, c_l=c_l, nu=nu, c_u=c_u, alpha=alpha
        )
        Lu, Lo = self._linear_implicit(u1, omega1, c_l=c_l, c_u=c_u, nu=nu, alpha=alpha)
        # Full evolution RHS is -F_tot; subtracting L_imp isolates exact explicit terms
        exp_u = -fu_tot - Lu
        exp_o = -fom_tot - Lo
        if forcing_fn is not None:
            su, so = forcing_fn(float(tau), self.model.RR, self.model.ZZ)
            exp_u = exp_u + assert_float64(su, "forcing_u")
            exp_o = exp_o + assert_float64(so, "forcing_om")
        return exp_u, exp_o, float(poisson_res), float(np.max(np.abs(np.concatenate([fu_tot.ravel(), fom_tot.ravel()]))))

    def step(
        self,
        u1: np.ndarray,
        omega1: np.ndarray,
        tau: float,
        dt: float,
        *,
        c_l: float | None = None,
        c_u: float = 1.0,
        nu: float = 1.0,
        alpha: float | None = None,
        forcing_fn: Callable[[float, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Advance one L-stable ARS(2,2,2) step of size dt from tau to tau + dt."""
        u1 = assert_float64(u1, "u1")
        omega1 = assert_float64(omega1, "omega1")
        dt_f = float(dt)
        if dt_f <= 0.0:
            raise ValueError(f"Time step dt must be positive, got {dt_f}.")

        a_eff = self.alpha if alpha is None else float(alpha)
        c_l_eff = (1.0 / (2.0 * a_eff)) if c_l is None else float(c_l)
        c_u_f = float(c_u)
        nu_f = float(nu)
        g = self.GAMMA
        d = self.DELTA

        # Stage 1: U^(1) - g*dt*L(U^(1)) = U^n + g*dt*N(U^n)
        N_u0, N_o0, _, _ = self._explicit_rhs(
            u1, omega1, tau, c_l=c_l_eff, c_u=c_u_f, nu=nu_f, alpha=a_eff, forcing_fn=forcing_fn
        )
        rhs_u1 = u1 + g * dt_f * N_u0
        rhs_o1 = omega1 + g * dt_f * N_o0
        u_stg = self.frac_u1.apply_resolvent(
            rhs_u1, shift=1.0 + g * dt_f * c_u_f, nu=g * dt_f * nu_f, alpha=a_eff
        )
        o_stg = self.frac_om1.apply_resolvent(
            rhs_o1, shift=1.0 + g * dt_f * (c_u_f + c_l_eff), nu=g * dt_f * nu_f, alpha=a_eff
        )

        # Stage 2 (stiffly accurate: U^{n+1} = U^(2))
        Lu_1, Lo_1 = self._linear_implicit(u_stg, o_stg, c_l=c_l_eff, c_u=c_u_f, nu=nu_f, alpha=a_eff)
        N_u1, N_o1, _, _ = self._explicit_rhs(
            u_stg, o_stg, tau + g * dt_f, c_l=c_l_eff, c_u=c_u_f, nu=nu_f, alpha=a_eff, forcing_fn=forcing_fn
        )
        rhs_u2 = u1 + dt_f * (d * N_u0 + (1.0 - d) * N_u1 + (1.0 - g) * Lu_1)
        rhs_o2 = omega1 + dt_f * (d * N_o0 + (1.0 - d) * N_o1 + (1.0 - g) * Lo_1)
        u_next = self.frac_u1.apply_resolvent(
            rhs_u2, shift=1.0 + g * dt_f * c_u_f, nu=g * dt_f * nu_f, alpha=a_eff
        )
        o_next = self.frac_om1.apply_resolvent(
            rhs_o2, shift=1.0 + g * dt_f * (c_u_f + c_l_eff), nu=g * dt_f * nu_f, alpha=a_eff
        )

        # Diagnostics at end of step
        _, u_r, u_z, _, poisson_res = self.model.solve_biot_savart(o_next)
        div_diag = self.model.divergence_check(u_r, u_z, core_radius=5.0, return_details=True)
        assert isinstance(div_diag, dict)
        return u_next, o_next, {
            "poisson_res_inf": float(poisson_res),
            "divergence_err_inf": float(div_diag["global_inf"]),
            "divergence_core_err_inf": float(div_diag["core_inf"]),
            "u1_max": float(np.max(np.abs(u_next))),
            "omega1_max": float(np.max(np.abs(o_next))),
        }

    def integrate(
        self,
        u1_0: np.ndarray,
        omega1_0: np.ndarray,
        t_end: float,
        dt: float,
        *,
        t0: float = 0.0,
        c_l: float | None = None,
        c_u: float = 1.0,
        nu: float = 1.0,
        alpha: float | None = None,
        forcing_fn: Callable[[float, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
        record_every: int = 1,
    ) -> dict[str, Any]:
        """Integrate from t0 to t_end with uniform step dt and return final state + diagnostics."""
        u = assert_float64(u1_0, "u1_0").copy()
        om = assert_float64(omega1_0, "omega1_0").copy()
        a_eff = self.alpha if alpha is None else float(alpha)
        c_l_eff = (1.0 / (2.0 * a_eff)) if c_l is None else float(c_l)

        n_steps = int(round((float(t_end) - float(t0)) / float(dt)))
        if n_steps < 1:
            raise ValueError("t_end must be > t0 by at least one dt.")
        dt_exact = (float(t_end) - float(t0)) / float(n_steps)

        tau = float(t0)
        history: list[dict[str, float]] = []
        max_div = 0.0
        max_pois = 0.0

        for step_idx in range(1, n_steps + 1):
            u, om, diag = self.step(
                u, om, tau, dt_exact, c_l=c_l_eff, c_u=c_u, nu=nu, alpha=a_eff, forcing_fn=forcing_fn
            )
            tau += dt_exact
            max_div = max(max_div, diag["divergence_err_inf"])
            max_pois = max(max_pois, diag["poisson_res_inf"])
            if step_idx % max(1, int(record_every)) == 0 or step_idx == n_steps:
                fu, fom, _, _ = self.model.steady_residual(u, om, c_l=c_l_eff, nu=nu, c_u=c_u, alpha=a_eff)
                steady_res = float(max(np.max(np.abs(fu)), np.max(np.abs(fom))))
                history.append({"tau": tau, "steady_res_inf": steady_res, **diag})

        return {
            "u1": u,
            "omega1": om,
            "X0": self.model.pack_state(u, om),
            "t_final": tau,
            "dt": dt_exact,
            "n_steps": n_steps,
            "max_divergence_err_inf": max_div,
            "max_poisson_res_inf": max_pois,
            "history": history,
        }

    def compute_dynamic_rates(
        self,
        u1: np.ndarray,
        omega1: np.ndarray,
        *,
        nu: float,
        alpha: float,
        rate_mode: str = "core_scale",
        norm_power: int = 3,
    ) -> tuple[float, float, dict[str, float]]:
        """
        Compute smooth 64-bit dynamic rescaling feedback rates (c_l(tau), c_u(tau))
        using folded Clenshaw-Curtis quadrature moments weighted by U_1^{2p-1}:
          - rate_mode='core_scale': locks both L^{2p} amplitude and radial-axial core
            length scale ell = sqrt(int (R^2+Z^2) U_1^{2p} / int U_1^{2p}) via exact 2x2 moment solve.
          - rate_mode='viscous_balance': locks L^{2p} amplitude under exact hypodissipative
            self-similar balance c_l = c_u / (2 * alpha) (keeping nu_tilde constant).
        """
        u1 = assert_float64(u1, "u1")
        omega1 = assert_float64(omega1, "omega1")
        alpha_f = float(alpha)
        nu_f = float(nu)
        p = int(norm_power)
        if p < 1:
            raise ValueError(f"norm_power must be >= 1, got {norm_power}.")

        fu0, _, _, _ = self.model.steady_residual(u1, omega1, c_l=0.0, nu=nu_f, c_u=0.0, alpha=alpha_f)
        Ru = -fu0
        du_dr = self.model.ops_r.D1_even @ u1
        du_dz, _ = self.model._z_derivs(u1, self.model.u1_z_parity)
        Du = self.model.RR * du_dr + self.model.ZZ * du_dz

        w0 = self.W_grid * (u1 ** (2 * p - 1))
        I0 = float(np.sum(w0 * u1))
        D0 = float(np.sum(w0 * Du))
        R0 = float(np.sum(w0 * Ru))

        w2 = w0 * self.R2Z2
        I2 = float(np.sum(w2 * u1))
        D2 = float(np.sum(w2 * Du))
        R2 = float(np.sum(w2 * Ru))
        core_len = float(np.sqrt(max(I2, 0.0) / I0)) if I0 > 0.0 else float("nan")

        if rate_mode == "viscous_balance":
            denom = I0 + D0 / (2.0 * alpha_f)
            if abs(denom) <= 1e-14 * max(1.0, abs(I0) + abs(D0)):
                raise RuntimeError(f"Degenerate viscous_balance phase denominator ({denom:.3e}).")
            c_u = R0 / denom
            c_l = c_u / (2.0 * alpha_f)
            norm_det = denom / max(I0, 1e-30)
        elif rate_mode == "core_scale":
            det = I0 * D2 - D0 * I2
            if abs(det) <= 1e-14 * max(1.0, abs(I0 * D2) + abs(D0 * I2)):
                raise RuntimeError(f"Degenerate core_scale 2x2 moment determinant ({det:.3e}).")
            c_u = (R0 * D2 - D0 * R2) / det
            c_l = (I0 * R2 - R0 * I2) / det
            norm_det = det / max(abs(I0 * I2), 1e-30)
        else:
            raise ValueError(f"Unknown rate_mode={rate_mode!r}; expected 'core_scale' or 'viscous_balance'.")

        return float(c_l), float(c_u), {
            "core_length": core_len,
            "I0": I0,
            "I2": I2,
            "moment_det_norm": float(norm_det),
        }

    def integrate_dynamic_rescaling(
        self,
        u1_0: np.ndarray,
        omega1_0: np.ndarray,
        t_end: float,
        dt: float,
        *,
        t0: float = 0.0,
        nu0: float = 0.0,
        alpha: float | None = None,
        rate_mode: str = "core_scale",
        norm_power: int = 3,
        record_every: int = 1,
        abort_rate_bound: float = 100.0,
    ) -> dict[str, Any]:
        """
        Integrate unforced (f == 0) 3D axisymmetric Euler / hypodissipative NS in dynamic
        rescaling coordinates (c_l(tau), c_u(tau), nu_tilde(tau)) with 64-bit ARS(2,2,2).

        Tracks:
          - viscous self-similar indicator (2 * alpha * c_l(tau) - c_u(tau)),
          - rescaled viscosity nu_tilde(tau) via d(ln nu_tilde)/dtau = 2*alpha*c_l - c_u,
          - growth integral G(tau) = int_0^tau c_u(s) ds and shrink integral int_0^tau c_l(s) ds,
          - physical time t_phys(tau) = int_0^tau exp(-G(s)) ds.
        Zero artificial diffusion, zero filtering, zero clipping.
        """
        u = assert_float64(u1_0, "u1_0").copy()
        om = assert_float64(omega1_0, "omega1_0").copy()
        a_eff = self.alpha if alpha is None else float(alpha)
        nu_tilde = float(nu0)
        if nu_tilde < 0.0:
            raise ValueError(f"Initial viscosity nu0 must be non-negative, got {nu_tilde}.")

        n_steps = int(round((float(t_end) - float(t0)) / float(dt)))
        if n_steps < 1:
            raise ValueError("t_end must be > t0 by at least one dt.")
        dt_exact = (float(t_end) - float(t0)) / float(n_steps)

        tau = float(t0)
        growth_integral = 0.0
        shrink_integral = 0.0
        t_phys = 0.0
        max_div = 0.0
        max_div_core = 0.0
        max_pois = 0.0
        completed = True
        stop_reason = "completed"
        history: list[dict[str, float]] = []

        def _core_geometry(field: np.ndarray) -> dict[str, float]:
            u_abs = np.abs(field)
            nodal_idx = np.unravel_index(int(np.argmax(u_abs)), field.shape)
            r_nodal = float(self.model.RR[nodal_idx])
            z_nodal = float(self.model.ZZ[nodal_idx])
            w_pk = self.W_grid * (field**8)
            s_pk = float(np.sum(w_pk))
            if s_pk > 1e-30:
                r_pk = float(np.sum(w_pk * self.model.RR) / s_pk)
                z_pk = float(np.sum(w_pk * self.model.ZZ) / s_pk)
            else:
                r_pk, z_pk = r_nodal, z_nodal
            w_hw = self.W_grid * (field**4)
            s_hw = float(np.sum(w_hw))
            if s_hw > 1e-30:
                dr_hw = float(np.sqrt(np.sum(w_hw * ((self.model.RR - r_pk) ** 2)) / s_hw))
                dz_hw = float(np.sqrt(np.sum(w_hw * ((self.model.ZZ - z_pk) ** 2)) / s_hw))
                delta_hw = float(np.sqrt(dr_hw**2 + dz_hw**2))
            else:
                dr_hw, dz_hw, delta_hw = float("nan"), float("nan"), float("nan")
            return {
                "R_peak": r_pk,
                "Z_peak": z_pk,
                "R_nodal_max": r_nodal,
                "Z_nodal_max": z_nodal,
                "delta_R": dr_hw,
                "delta_Z": dz_hw,
                "delta": delta_hw,
                "two_scale_ratio": delta_hw / max(r_pk, 1e-12),
            }

        # Record initial diagnostics at tau = t0
        cl_cur, cu_cur, rate_meta = self.compute_dynamic_rates(
            u, om, nu=nu_tilde, alpha=a_eff, rate_mode=rate_mode, norm_power=norm_power
        )
        ind_cur = 2.0 * a_eff * cl_cur - cu_cur
        fu0, fom0, _, pois0 = self.model.steady_residual(u, om, c_l=cl_cur, nu=nu_tilde, c_u=cu_cur, alpha=a_eff)
        _, ur0, uz0, _, _ = self.model.solve_biot_savart(om)
        div0_diag = self.model.divergence_check(ur0, uz0, core_radius=5.0, return_details=True)
        assert isinstance(div0_diag, dict)
        div0 = float(div0_diag["global_inf"])
        div0_core = float(div0_diag["core_inf"])
        max_div = max(max_div, div0)
        max_div_core = max(max_div_core, div0_core)
        max_pois = max(max_pois, pois0)
        history.append(
            {
                "tau": tau,
                "c_l": cl_cur,
                "c_u": cu_cur,
                "visc_indicator": ind_cur,
                "nu_tilde": nu_tilde,
                "growth_integral": growth_integral,
                "shrink_integral": shrink_integral,
                "t_phys": t_phys,
                "core_length": rate_meta["core_length"],
                "u1_max": float(np.max(np.abs(u))),
                "omega1_max": float(np.max(np.abs(om))),
                "steady_res_inf": float(max(np.max(np.abs(fu0)), np.max(np.abs(fom0)))),
                "poisson_res_inf": float(pois0),
                "divergence_err_inf": div0,
                "divergence_core_err_inf": div0_core,
                "tail_ratio_u1": cheb_2d_tail_ratio(
                    u, self.model.ops_r, self.model.ops_z, r_parity="even", z_parity=self.model.u1_z_parity
                ),
                "tail_ratio_om1": cheb_2d_tail_ratio(
                    om, self.model.ops_r, self.model.ops_z, r_parity="even", z_parity="odd"
                ),
                **_core_geometry(u),
            }
        )

        for step_idx in range(1, n_steps + 1):
            try:
                cl1, cu1, _ = self.compute_dynamic_rates(
                    u, om, nu=nu_tilde, alpha=a_eff, rate_mode=rate_mode, norm_power=norm_power
                )
            except RuntimeError as exc:
                completed = False
                stop_reason = str(exc)
                break

            if abs(cl1) > abort_rate_bound or abs(cu1) > abort_rate_bound:
                completed = False
                stop_reason = f"rate_bound_exceeded(c_l={cl1:.3e}, c_u={cu1:.3e})"
                break

            exp_g_prev = float(np.exp(-growth_integral))
            u_next, om_next, step_diag = self.step(
                u, om, tau, dt_exact, c_l=cl1, c_u=cu1, nu=nu_tilde, alpha=a_eff, forcing_fn=None
            )
            if not (np.all(np.isfinite(u_next)) and np.all(np.isfinite(om_next))):
                completed = False
                stop_reason = f"non_finite_state_at_step_{step_idx}"
                break

            try:
                cl2, cu2, rate_meta2 = self.compute_dynamic_rates(
                    u_next, om_next, nu=nu_tilde, alpha=a_eff, rate_mode=rate_mode, norm_power=norm_power
                )
            except RuntimeError as exc:
                completed = False
                stop_reason = str(exc)
                break

            if not (np.isfinite(cl2) and np.isfinite(cu2)) or abs(cl2) > abort_rate_bound or abs(cu2) > abort_rate_bound:
                completed = False
                stop_reason = f"rate_bound_exceeded_post_step(c_l={cl2:.3e}, c_u={cu2:.3e})"
                break

            ind1 = 2.0 * a_eff * cl1 - cu1
            ind2 = 2.0 * a_eff * cl2 - cu2
            ind_avg = 0.5 * (ind1 + ind2)
            if nu_tilde > 0.0:
                nu_tilde = float(nu_tilde * np.exp(dt_exact * ind_avg))
            growth_integral += 0.5 * dt_exact * (cu1 + cu2)
            shrink_integral += 0.5 * dt_exact * (cl1 + cl2)
            t_phys += 0.5 * dt_exact * (exp_g_prev + float(np.exp(-growth_integral)))
            tau += dt_exact
            u, om = u_next, om_next

            max_div = max(max_div, step_diag["divergence_err_inf"])
            max_div_core = max(max_div_core, step_diag["divergence_core_err_inf"])
            max_pois = max(max_pois, step_diag["poisson_res_inf"])
            cl_cur, cu_cur, ind_cur, rate_meta = cl2, cu2, ind2, rate_meta2

            if step_idx % max(1, int(record_every)) == 0 or step_idx == n_steps:
                fu, fom, _, _ = self.model.steady_residual(u, om, c_l=cl_cur, nu=nu_tilde, c_u=cu_cur, alpha=a_eff)
                steady_res = float(max(np.max(np.abs(fu)), np.max(np.abs(fom))))
                history.append(
                    {
                        "tau": tau,
                        "c_l": cl_cur,
                        "c_u": cu_cur,
                        "visc_indicator": ind_cur,
                        "nu_tilde": nu_tilde,
                        "growth_integral": growth_integral,
                        "shrink_integral": shrink_integral,
                        "t_phys": t_phys,
                        "core_length": rate_meta["core_length"],
                        "steady_res_inf": steady_res,
                        "tail_ratio_u1": cheb_2d_tail_ratio(
                            u, self.model.ops_r, self.model.ops_z, r_parity="even", z_parity=self.model.u1_z_parity
                        ),
                        "tail_ratio_om1": cheb_2d_tail_ratio(
                            om, self.model.ops_r, self.model.ops_z, r_parity="even", z_parity="odd"
                        ),
                        **_core_geometry(u),
                        **step_diag,
                    }
                )

        return {
            "u1": u,
            "omega1": om,
            "X0": self.model.pack_state(u, om),
            "alpha": a_eff,
            "nu0": float(nu0),
            "nu_tilde_final": nu_tilde,
            "c_l_final": cl_cur,
            "c_u_final": cu_cur,
            "visc_indicator_final": ind_cur,
            "growth_integral": growth_integral,
            "shrink_integral": shrink_integral,
            "t_phys": t_phys,
            "t_final": tau,
            "dt": dt_exact,
            "n_steps_completed": len(history) - 1 if record_every == 1 else int(round((tau - float(t0)) / dt_exact)),
            "completed": completed,
            "stop_reason": stop_reason,
            "max_divergence_err_inf": max_div,
            "max_divergence_core_err_inf": max_div_core,
            "max_poisson_res_inf": max_pois,
            "history": history,
        }

