"""Graded angular-map (phi = (pi/2)*eta^beta) polar Poisson and L2-Galerkin Regime II-A Boussinesq solver."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import linalg, special
from scipy.sparse import linalg as spla
from scipy.special import roots_jacobi

from .boussinesq_2d_polar import (
    Boussinesq2DPolarGradient,
    PolarHalfPlanePoissonSolver,
    _lu_solve_refined,
)
from .continuation_fgmres import (
    STRICT_RESIDUAL_TOL,
    NewtonResult,
    fgmres_solve,
    jvp_complex_step,
    validate_tol,
)
from .fractional_operators import (
    AngularXParity,
    BoundaryWallType,
    PolarAngularEigenBasis,
    _eval_balakrishnan_weights_and_tail,
    build_radial_balakrishnan_resolvents,
    eval_radial_balakrishnan_matrix,
)
from .spectral_maps import (
    PolarAngularOps,
    PolarRadialOps,
    _barycentric_cheb_matrices,
    _graded_phi_and_metrics,
    assert_core_dtype,
    assert_float64,
    build_graded_angular_ops,
    build_polar_radial_ops,
    phi_to_s,
    phi_to_s_graded,
    r_to_rho,
)

def build_jacobi_greens_eigenbasis(
    ang: PolarAngularOps,
    beta: float,
    *,
    bc_wall: BoundaryWallType = "neumann",
    x_parity: AngularXParity = "odd",
) -> PolarAngularEigenBasis:
    """
    Construct the EXACT nonsingular SPD eigendecomposition of -d_{phi phi, BC} on [0, pi/2]
    under the graded coordinate phi(s) = (pi/2) ((1-s)/2)^beta using:
      1. Orthonormal shifted Jacobi basis q_k(s) = sqrt(2(2k+beta)/(pi*beta)) P_k^{(beta-1, 0)}(s)
         (so L^2((0, pi/2), dphi) mass matrix M == I analytically),
      2. Orthogonal nullspace C_bc enforcing the exact endpoint Dirichlet BCs,
      3. Closed-form analytical antiderivatives of (1-t)^{beta-1} P_k^{(beta-1,0)}(t) dt,
      4. Exact Gauss-Jacobi quadrature roots_jacobi(M_q, beta - 1, 0) & unsquared SVD of
         the Green integral operator G = A_G^T A_G => eigenvalues mu = 1 / s_G^2 (SPD!).
    """
    if bc_wall not in ("neumann", "dirichlet"):
        raise ValueError(f"Unknown bc_wall={bc_wall!r}")
    if x_parity not in ("odd", "even"):
        raise ValueError(f"Unknown x_parity={x_parity!r}")

    N_phi = ang.N_phi
    b = float(beta)
    a = b - 1.0
    s_nodes = ang.s_nodes
    K_tot = N_phi + 1

    M_q = 4 * (N_phi + int(np.ceil(b)) + 4)
    x_q, w_jac = special.roots_jacobi(M_q, a, 0.0)
    scale_w = np.pi * b / (2.0 ** (a + 2.0))
    w_phi = (w_jac * scale_w).astype(np.float64)
    sw = np.sqrt(w_phi)

    Q_q = np.empty((M_q, K_tot), dtype=np.float64)
    Q_n = np.empty((N_phi + 1, K_tot), dtype=np.float64)
    Q_p1 = np.empty(K_tot, dtype=np.float64)
    Q_m1 = np.empty(K_tot, dtype=np.float64)
    for k in range(K_tot):
        nk = np.sqrt(2.0 * (2.0 * k + b) / (np.pi * b))
        Q_q[:, k] = nk * special.eval_jacobi(k, a, 0.0, x_q)
        Q_n[:, k] = nk * special.eval_jacobi(k, a, 0.0, s_nodes)
        Q_p1[k] = nk * special.eval_jacobi(k, a, 0.0, 1.0)
        Q_m1[k] = nk * special.eval_jacobi(k, a, 0.0, -1.0)

    if bc_wall == "neumann" and x_parity == "odd":
        n_cols = ang.n_om
        act_slice = slice(0, N_phi)
        C_bc = linalg.null_space(Q_m1[None, :])
    elif bc_wall == "neumann" and x_parity == "even":
        n_cols = ang.n_h
        act_slice = slice(0, N_phi + 1)
        C_bc = np.eye(K_tot, dtype=np.float64)
    elif bc_wall == "dirichlet" and x_parity == "even":
        n_cols = ang.n_h
        act_slice = slice(1, N_phi + 1)
        C_bc = linalg.null_space(Q_p1[None, :])
    else:
        n_cols = N_phi - 1
        act_slice = slice(1, N_phi)
        C_bc = linalg.null_space(np.vstack([Q_p1, Q_m1]))

    # Closed-form antiderivative F0_q[:, k] = int_{phi=0}^{phi(x_q)} q_k dphi = int_{x_q}^{+1} q_k w ds
    F0_q = np.empty((M_q, K_tot), dtype=np.float64)
    n0 = np.sqrt(2.0 * b / (np.pi * b))
    F0_q[:, 0] = n0 * scale_w * ((1.0 - x_q) ** (a + 1.0)) / (a + 1.0)
    tot_int = np.zeros(K_tot, dtype=np.float64)
    tot_int[0] = n0 * scale_w * (2.0 ** (a + 1.0)) / (a + 1.0)
    for k in range(1, K_tot):
        nk = np.sqrt(2.0 * (2.0 * k + b) / (np.pi * b))
        F0_q[:, k] = (
            nk
            * scale_w
            * ((1.0 - x_q) ** (a + 1.0))
            * (1.0 + x_q)
            * special.eval_jacobi(k - 1, a + 1.0, 1.0, x_q)
            / (2.0 * k)
        )

    if bc_wall == "neumann" and x_parity == "even":
        # Project out constant zero mode (k=0 in unnormalized Jacobi basis since P_0 = const)
        k0_const = Q_q[:, 0:1]  # already unit-norm in L^2_dphi
        C_nonconst = np.eye(K_tot, dtype=np.float64)[:, 1:]
        F0_nc = F0_q[:, 1:]
        F_nc = F0_nc - k0_const * (w_phi @ F0_nc)[None, :]
        _, s_g, Vt = linalg.svd(sw[:, None] * F_nc, full_matrices=False)
        U_nc = Vt.T
        mu = np.concatenate([[0.0], 1.0 / (s_g**2)]).astype(np.float64)
        U_jac = np.zeros((K_tot, K_tot), dtype=np.float64)
        U_jac[0, 0] = 1.0
        U_jac[1:, 1:] = U_nc
        V_act = Q_n @ U_jac
        V_in_act = linalg.inv(V_act)
        n_modes = K_tot
    else:
        if bc_wall == "neumann" and x_parity == "odd":
            F_q = F0_q @ C_bc
        else:
            F_q = (tot_int[None, :] - F0_q) @ C_bc
            if bc_wall == "dirichlet" and x_parity == "odd":
                F_q = F_q - ((2.0 / np.pi) * (w_phi @ F_q))[None, :]

        _, s_g, Vt = linalg.svd(sw[:, None] * F_q, full_matrices=False)
        U = Vt.T
        mu = (1.0 / (s_g**2)).astype(np.float64)
        U_jac = C_bc @ U
        V_act = Q_n[act_slice, :] @ U_jac
        V_in_act = linalg.inv(V_act)
        n_modes = mu.size

    V_full = np.zeros((n_cols, n_modes), dtype=np.float64)
    V_in_full = np.zeros((n_modes, n_cols), dtype=np.float64)
    col_sl = slice(0, n_cols) if bc_wall == "neumann" else (slice(1, n_cols) if x_parity == "even" else slice(0, n_cols))
    V_full[col_sl, :] = V_act
    V_in_full[:, col_sl] = V_in_act

    # Identity error & dummy diagonal matrices in modal space
    M_gal = np.eye(n_modes, dtype=np.float64)
    S_gal = np.diag(mu).astype(np.float64)
    cond_V = float(np.linalg.cond(V_act))
    return PolarAngularEigenBasis(
        bc_wall=bc_wall,
        x_parity=x_parity,
        N_phi=N_phi,
        n_field_cols=n_cols,
        n_modes=n_modes,
        eigenvalues=mu,
        V_full=V_full.astype(np.float64),
        V_in_full=V_in_full.astype(np.float64),
        max_imag_eig=0.0,
        eigenvector_cond=cond_V,
        mass_matrix=M_gal,
        stiffness_matrix=S_gal,
    )


class GradedPolarFractionalLaplacian:
    """
    2D polar half-plane separable Balakrishnan fractional Laplacian (-Delta_BC)^alpha
    on GradedAngularOps (phi = (pi/2) eta^beta) using the Jacobi-Green SPD eigenbasis.
    """

    def __init__(
        self,
        rad: PolarRadialOps,
        ang: PolarAngularOps,
        beta: float,
        *,
        bc_wall: BoundaryWallType = "neumann",
        x_parity: AngularXParity = "odd",
        h_s: float = 0.35,
    ) -> None:
        self.rad = rad
        self.ang = ang
        self.beta = float(beta)
        self.bc_wall = bc_wall
        self.x_parity = x_parity
        self.h_s = float(h_s)
        self.nr = rad.nr_int

        self.basis = build_jacobi_greens_eigenbasis(ang, self.beta, bc_wall=bc_wall, x_parity=x_parity)
        self.n_modes = self.basis.n_modes
        self.n_cols = self.basis.n_field_cols

        is_neu_even = bool(bc_wall == "neumann" and x_parity == "even")
        first = build_radial_balakrishnan_resolvents(
            rad, float(self.basis.eigenvalues[0]), h_s=self.h_s, origin_neumann=is_neu_even
        )
        self.s_grid = first.s_grid
        self.s_min = first.s_min
        self.M_modes = np.empty((self.n_modes, first.s_grid.size, self.nr, self.nr), dtype=np.float64)
        self.M_modes[0] = first.M_all
        for k in range(1, self.n_modes):
            res_k = build_radial_balakrishnan_resolvents(
                rad, float(self.basis.eigenvalues[k]), h_s=self.h_s
            )
            self.M_modes[k] = res_k.M_all

        self._cached_alpha0: float | None = None
        self._cached_K_all: np.ndarray | None = None
        self._cached_dK_all: np.ndarray | None = None

    def _compute_real_K_and_dK(self, alpha0: float) -> tuple[np.ndarray, np.ndarray]:
        if self._cached_alpha0 is not None and abs(self._cached_alpha0 - alpha0) == 0.0:
            return self._cached_K_all, self._cached_dK_all  # type: ignore[return-value]

        pref, tail, w, s_grid = _eval_balakrishnan_weights_and_tail(
            self.s_grid, self.s_min, self.h_s, alpha0
        )
        pref_p = float(np.cos(np.pi * alpha0))
        wp = s_grid * w
        em_ah = float(np.exp(-alpha0 * self.h_s))
        denom = 1.0 - em_ah
        e_top = float(np.exp(alpha0 * (self.s_min - self.h_s)))
        tail_p = float(
            self.h_s * e_top * ((self.s_min - self.h_s) * denom - self.h_s * em_ah) / (denom**2)
        )

        S = np.einsum("j,kjab->kab", w, self.M_modes)
        Sp = np.einsum("j,kjab->kab", wp, self.M_modes)
        idx = np.arange(self.nr, dtype=int)
        S[:, idx, idx] += float(tail)
        Sp[:, idx, idx] += tail_p

        K_all = np.asarray(float(pref) * S, dtype=np.float64)
        dK_all = np.asarray(pref_p * S + float(pref) * Sp, dtype=np.float64)
        self._cached_alpha0 = float(alpha0)
        self._cached_K_all = K_all
        self._cached_dK_all = dK_all
        return K_all, dK_all

    def get_radial_matrices(self, alpha: float | complex) -> np.ndarray:
        if np.iscomplexobj(alpha) or isinstance(alpha, (complex, np.complexfloating)):
            a_c = complex(alpha)
            if abs(a_c.imag) <= 1e-12:
                K0, dK0 = self._compute_real_K_and_dK(float(a_c.real))
                return (K0 + (1j * a_c.imag) * dK0).astype(np.complex128)
            pref, tail, w, _ = _eval_balakrishnan_weights_and_tail(
                self.s_grid, self.s_min, self.h_s, a_c
            )
            S = np.einsum("j,kjab->kab", w, self.M_modes)
            idx = np.arange(self.nr, dtype=int)
            S[:, idx, idx] += tail
            return np.asarray(pref * S, dtype=np.complex128)

        K0, _ = self._compute_real_K_and_dK(float(alpha))
        return K0

    def get_alpha_derivative_matrices(self, alpha0: float) -> np.ndarray:
        _, dK0 = self._compute_real_K_and_dK(float(alpha0))
        return dK0

    def apply(self, field: np.ndarray, alpha: float | complex) -> np.ndarray:
        fld = assert_core_dtype(field, "field")
        if fld.shape != (self.nr, self.n_cols):
            raise ValueError(f"Expected field shape {(self.nr, self.n_cols)}, got {fld.shape}.")
        K_all = self.get_radial_matrices(alpha)
        f_hat = fld @ self.basis.V_in_full.T
        out_hat = np.einsum("kij,jk->ik", K_all, f_hat)
        out = out_hat @ self.basis.V_full.T
        dt = np.result_type(fld.dtype, K_all.dtype)
        return np.asarray(out, dtype=dt)

    def apply_dalpha(self, field: np.ndarray, alpha0: float) -> np.ndarray:
        fld = assert_float64(field, "field")
        dK_all = self.get_alpha_derivative_matrices(float(alpha0))
        f_hat = fld @ self.basis.V_in_full.T
        out_hat = np.einsum("kij,jk->ik", dK_all, f_hat)
        return np.asarray(out_hat @ self.basis.V_full.T, dtype=np.float64)

    def dense_matrix(self, alpha: float) -> np.ndarray:
        K_all = self.get_radial_matrices(float(alpha))
        n_tot = self.nr * self.n_cols
        tensor = np.einsum("ak,kij,kb->iajb", self.basis.V_full, K_all, self.basis.V_in_full)
        return np.asarray(tensor.reshape(n_tot, n_tot), dtype=np.float64)


class GradedPolarHalfPlanePoissonSolver:
    """
    64-bit separable polar half-plane Poisson / Biot-Savart solver for the graded
    angular map phi(eta) = (pi/2) eta^beta.

    Because the streamfunction Phi = Psi / r^2 is C^infinity smooth up to the solid
    wall phi = 0 (without the phi^{2 alpha} thermal boundary layer), the Poisson
    solve -[(r d_r + 2)^2 + d_{phi phi}] Phi = Omega is executed via the exact
    orthogonal-Schur folded-Chebyshev solver (PolarHalfPlanePoissonSolver) at O(10^2)
    condition number and mapped cleanly between the smooth and graded angular grids,
    completely avoiding the O(eta^{-2 beta}) ~ 10^{19} collocation stiffness of D2_psi.
    """

    def __init__(
        self,
        N_r: int,
        N_phi: int,
        L_r: float = 20.0,
        p_stretch: float = 6.0,
        beta: float = 3.0,
        *,
        refine_steps: int = 4,
    ) -> None:
        self.p_sm = PolarHalfPlanePoissonSolver(
            N_r, N_phi, L_r, p_stretch=p_stretch, angular_map="folded", refine_steps=refine_steps
        )
        self.rad = self.p_sm.rad
        self.ang = build_graded_angular_ops(N_phi, beta=beta)
        self.beta = float(beta)
        self.N_r = self.rad.N_r
        self.N_phi = self.ang.N_phi
        self.L_r = self.rad.L_r
        self.p_stretch = self.rad.p_stretch
        self.nr = self.rad.nr_int
        self.n_psi = self.ang.n_psi
        self.n_om = self.ang.n_om
        self.n_h = self.ang.n_h
        self.refine_steps = int(refine_steps)

        # Smooth spectral bridge: graded Omega -> folded Poisson grid -> graded (Phi, u, grad u)
        s_sm_in_grad = phi_to_s_graded(self.p_sm.ang.phi_om, self.beta)
        self._I_g2s_om = _barycentric_cheb_matrices(self.ang.s_nodes, s_sm_in_grad)[0][:, :-1].astype(np.float64)

        t_grad_in_sm = 1.0 - 2.0 * self.ang.phi_h / np.pi
        I_s2g_full = _barycentric_cheb_matrices(self.p_sm.ang.t_full, t_grad_in_sm)[0]
        M_f = self.p_sm.ang.M
        idx_h = np.arange(0, N_phi + 1, dtype=int)
        mir_h_int = M_f - 1 - idx_h[:-1]
        idx_om = np.arange(0, N_phi, dtype=int)
        mir_om = M_f - 1 - idx_om
        idx_psi = np.arange(1, N_phi, dtype=int)
        mir_psi = M_f - 1 - idx_psi

        self._M_even_h = np.column_stack(
            [I_s2g_full[:, idx_h[:-1]] + I_s2g_full[:, mir_h_int], I_s2g_full[:, idx_h[-1]]]
        ).astype(np.float64)
        self._M_odd_o_to_h = (I_s2g_full[:, idx_om] - I_s2g_full[:, mir_om]).astype(np.float64)
        self._M_odd_o_to_o = self._M_odd_o_to_h[:-1, :].astype(np.float64)
        self._M_odd_psi = (I_s2g_full[1:-1, idx_psi] - I_s2g_full[1:-1, mir_psi]).astype(np.float64)

        self.cos_h = np.cos(self.ang.phi_h)[None, :].astype(np.float64)
        self.sin_h = np.sin(self.ang.phi_h)[None, :].astype(np.float64)
        self.inv_r = (1.0 / self.rad.r)[:, None].astype(np.float64)

    def _om_to_sm(self, omega: np.ndarray) -> np.ndarray:
        return (omega @ self._I_g2s_om.T).astype(omega.dtype)

    def solve_phi(self, omega: np.ndarray) -> np.ndarray:
        omega = assert_core_dtype(omega, "omega")
        om_sm = self._om_to_sm(omega)
        phi_sm = self.p_sm.solve_phi(om_sm)
        return (phi_sm @ self._M_odd_psi.T).astype(omega.dtype)

    def phi_residual_inf(self, phi_act0: np.ndarray, omega: np.ndarray) -> float:
        om_sm = self._om_to_sm(omega)
        phi_sm = self.p_sm.solve_phi(om_sm)
        return self.p_sm.phi_residual_inf(phi_sm, om_sm)

    def velocity_and_gradients(
        self,
        omega: np.ndarray,
        phi_act0: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        del phi_act0
        omega = assert_core_dtype(omega, "omega")
        dt = omega.dtype
        om_sm = self._om_to_sm(omega)
        vg_sm = self.p_sm.velocity_and_gradients(om_sm)

        phi_g = (vg_sm["phi_act0"] @ self._M_odd_psi.T).astype(dt)
        ur_t_act0 = (vg_sm["ur_t_act0"] @ self._M_even_h.T).astype(dt)
        uphi_t_act0 = np.zeros((self.nr + 1, self.n_h), dtype=dt)
        uphi_t_act0[:, :-1] = (vg_sm["uphi_t_act0"][:, :-1] @ self._M_odd_o_to_o.T).astype(dt)

        U_t_act0 = (ur_t_act0 * self.cos_h - uphi_t_act0 * self.sin_h).astype(dt)
        V_t_act0 = (ur_t_act0 * self.sin_h + uphi_t_act0 * self.cos_h).astype(dt)
        U_X_h = (vg_sm["U_X_h"] @ self._M_even_h.T).astype(dt)
        V_Y_h = (-U_X_h).astype(dt)
        V_X_o = (vg_sm["V_X_o"] @ self._M_odd_o_to_o.T).astype(dt)
        V_X_o[:, 0] = 0.0
        U_Y_o = (V_X_o + omega).astype(dt)

        r_col = self.rad.r[:, None]
        return {
            "phi_act0": phi_g,
            "ur_t_act0": ur_t_act0,
            "uphi_t_act0": uphi_t_act0,
            "U_t_act0": U_t_act0,
            "V_t_act0": V_t_act0,
            "ur_t_h": ur_t_act0[:-1, :],
            "uphi_t_h": uphi_t_act0[:-1, :],
            "ur_t_o": ur_t_act0[:-1, : self.n_om],
            "uphi_t_o": uphi_t_act0[:-1, : self.n_om],
            "u_r_h": (r_col * ur_t_act0[:-1, :]).astype(dt),
            "u_phi_h": (r_col * uphi_t_act0[:-1, :]).astype(dt),
            "U_X_h": U_X_h,
            "U_X_o": U_X_h[:, : self.n_om],
            "V_Y_h": V_Y_h,
            "V_Y_o": V_Y_h[:, : self.n_om],
            "V_X_o": V_X_o,
            "U_Y_o": U_Y_o,
            "om_sm": om_sm,
            "vg_sm": vg_sm,
        }

    def divergence_check(self, vg: dict[str, np.ndarray]) -> float:
        return self.p_sm.divergence_check(vg["vg_sm"])

    def vorticity_gradient_check(self, vg: dict[str, np.ndarray], omega: np.ndarray) -> float:
        del omega
        return self.p_sm.vorticity_gradient_check(vg["vg_sm"], vg["om_sm"])

    def _offgrid_eval_mats(self) -> dict[str, Any]:
        rho_mid = 0.5 * (self.rad.rho[:-1] + self.rad.rho[1:])
        one_m = 1.0 - rho_mid
        Q_mid = (self.p_stretch + 1.0) + (self.p_stretch - 1.0) * rho_mid
        r_mid = self.L_r * (1.0 + rho_mid) / (one_m**self.p_stretch)
        g_mid = (1.0 - rho_mid**2) / Q_mid
        gp_mid = (-2.0 * rho_mid * Q_mid - (1.0 - rho_mid**2) * (self.p_stretch - 1.0)) / (Q_mid**2)

        Ir_f, D1r_f, D2r_f = _barycentric_cheb_matrices(self.rad.rho, rho_mid)
        rDr_m = g_mid[:, None] * D1r_f
        Lpol_m = (g_mid[:, None] ** 2) * D2r_f + (g_mid * gp_mid)[:, None] * D1r_f

        s_mid = 0.5 * (self.ang.s_nodes[:-1] + self.ang.s_nodes[1:])
        phi_mid, ds_dphi_m, d2s_dphi2_m = _graded_phi_and_metrics(s_mid, self.beta)
        Ia_f, D1s_f, _ = _barycentric_cheb_matrices(self.ang.s_nodes, s_mid)
        D1a_f = ds_dphi_m[:, None] * D1s_f

        # Evaluate smooth folded-grid Poisson velocity & gradients at graded phi_mid directly
        t_mid = 1.0 - 2.0 * phi_mid / np.pi
        Ism_f, D1t_f, D2t_f = _barycentric_cheb_matrices(self.p_sm.ang.t_full, t_mid)
        D1sm_f = -(2.0 / np.pi) * D1t_f
        D2sm_f = (4.0 / (np.pi**2)) * D2t_f
        M_f = self.p_sm.ang.M
        idx_psi = np.arange(1, self.N_phi, dtype=int)
        idx_om = np.arange(0, self.N_phi, dtype=int)
        idx_h = np.arange(0, self.N_phi + 1, dtype=int)
        mir_psi = M_f - 1 - idx_psi
        mir_om = M_f - 1 - idx_om
        mir_h_int = M_f - 1 - idx_h[:-1]

        return {
            "rho_mid": rho_mid,
            "r_mid": r_mid,
            "phi_mid": phi_mid,
            "I_r_int": Ir_f[:, self.rad.intr],
            "I_r_act0": Ir_f[:, self.rad.act0],
            "rDr_int": rDr_m[:, self.rad.intr],
            "rDr_act0": rDr_m[:, self.rad.act0],
            "Lpol_act0": Lpol_m[:, self.rad.act0],
            "I_a_om": Ia_f[:, :-1],
            "D1_a_om": D1a_f[:, :-1],
            "I_a_h": Ia_f,
            "D1_a_h": D1a_f,
            "I_sm_psi": Ism_f[:, idx_psi] - Ism_f[:, mir_psi],
            "D1_sm_psi": D1sm_f[:, idx_psi] - D1sm_f[:, mir_psi],
            "D2_sm_psi": D2sm_f[:, idx_psi] - D2sm_f[:, mir_psi],
            "I_sm_om": Ism_f[:, idx_om] - Ism_f[:, mir_om],
            "D1_sm_om": D1sm_f[:, idx_om] - D1sm_f[:, mir_om],
            "I_sm_h": np.column_stack([Ism_f[:, idx_h[:-1]] + Ism_f[:, mir_h_int], Ism_f[:, idx_h[-1]]]),
            "D1_sm_h": np.column_stack([D1sm_f[:, idx_h[:-1]] + D1sm_f[:, mir_h_int], D1sm_f[:, idx_h[-1]]]),
        }


class GradedFullHypodissipativeBoussinesqPolar:
    """
    Regime II-A (Insulated wall d_y theta|_{y=0} = 0 => H|_{y=0} = 0) solver on the
    phi^{2 alpha}-graded angular map phi(eta) = (pi/2) * eta^beta:
        F_Om + nu_hat (-Delta_N)^a Omega = 0,
        F_Xi + kappa_hat (-Delta_N)^a Xi = 0,
        F_H  + kappa_hat (-Delta_D)^a H  = 0   (with H|_{phi=0} = 0).
    """

    def __init__(
        self,
        N_r: int,
        N_phi: int,
        L_r: float = 20.0,
        p_stretch: float = 6.0,
        beta: float = 3.0,
        *,
        refine_steps: int = 4,
        phase_target: float = 1.0,
        h_s: float = 0.35,
    ) -> None:
        self.poisson = GradedPolarHalfPlanePoissonSolver(
            N_r, N_phi, L_r, p_stretch=p_stretch, beta=beta, refine_steps=refine_steps
        )
        self.rad = self.poisson.rad
        self.ang = self.poisson.ang
        self.beta = float(beta)
        self.N_r = N_r
        self.N_phi = N_phi
        self.L_r = float(L_r)
        self.p_stretch = float(p_stretch)
        self.nr = self.rad.nr_int
        self.n_o = self.ang.n_om
        self.n_h = self.ang.n_h
        self.n_om = self.nr * self.n_o
        self.n_hf = self.nr * self.n_h
        self.dim = 2 * self.n_om + self.n_hf + 1
        self.shape_om = (self.nr, self.n_o)
        self.shape_h = (self.nr, self.n_h)
        self.phase_target = float(phase_target)

        self.frac_om = GradedPolarFractionalLaplacian(
            self.rad, self.ang, self.beta, bc_wall="neumann", x_parity="odd", h_s=h_s
        )
        self.frac_xi = self.frac_om
        self.frac_h = GradedPolarFractionalLaplacian(
            self.rad, self.ang, self.beta, bc_wall="dirichlet", x_parity="even", h_s=h_s
        )

        self._K_rDr_om = np.kron(self.rad.rDr_int, np.eye(self.n_o, dtype=np.float64))
        self._K_Dphi_om = np.kron(np.eye(self.nr, dtype=np.float64), self.ang.D1_om)
        self._K_rDr_h = np.kron(self.rad.rDr_int, np.eye(self.n_h, dtype=np.float64))
        self._K_Dphi_h = np.kron(np.eye(self.nr, dtype=np.float64), self.ang.D1_h)
        self._idx_om_in_h = np.array(
            [i * self.n_h + j for i in range(self.nr) for j in range(self.n_o)], dtype=int
        )
        self._idx_h_wall = np.arange(self.nr, dtype=int) * self.n_h

        # Exact L^2(dphi) orthogonal projection P_L2_h onto V_N^Dir (eliminates wall Gibbs spikes)
        a_jac = self.beta - 1.0
        m_q = 2 * self.N_phi + 6
        x_q, w_q = special.roots_jacobi(m_q, a_jac, 0.0)
        w_phi = (np.pi / 2.0) * self.beta * (0.5 ** self.beta) * w_q
        k_tot = self.N_phi + 1
        q_q = np.column_stack(
            [
                np.sqrt(2.0 * (2.0 * k + self.beta) / (np.pi * self.beta))
                * special.eval_jacobi(k, a_jac, 0.0, x_q)
                for k in range(k_tot)
            ]
        )
        q_n = np.column_stack(
            [
                np.sqrt(2.0 * (2.0 * k + self.beta) / (np.pi * self.beta))
                * special.eval_jacobi(k, a_jac, 0.0, self.ang.s_nodes)
                for k in range(k_tot)
            ]
        )
        u_jac = linalg.solve(q_n, self.frac_h.basis.V_full)
        v_q = q_q @ u_jac
        i_n2q = _barycentric_cheb_matrices(self.ang.s_nodes, x_q)[0]
        self._P_L2_h = (self.frac_h.basis.V_full @ (v_q.T @ (w_phi[:, None] * i_n2q))).astype(np.float64)
        self._K_PL2_h = np.kron(np.eye(self.nr, dtype=np.float64), self._P_L2_h)

    def pack(self, om: np.ndarray, xi: np.ndarray, hf: np.ndarray, c_l: float | complex) -> np.ndarray:
        dt = np.result_type(om.dtype, xi.dtype, hf.dtype, np.asarray(c_l).dtype)
        return np.concatenate([om.ravel().astype(dt), xi.ravel().astype(dt), hf.ravel().astype(dt), np.array([c_l], dtype=dt)])

    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
        x = assert_core_dtype(x, "state_graded")
        s1, s2, s3 = self.n_om, 2 * self.n_om, 2 * self.n_om + self.n_hf
        return x[:s1].reshape(self.shape_om), x[s1:s2].reshape(self.shape_om), x[s2:s3].reshape(self.shape_h), x[s3]

    def phase_residual(self, om: np.ndarray) -> float | complex:
        return self.rad.Dr_origin @ om[:, 0] - self.phase_target

    def phase_gradient(self, om: np.ndarray) -> np.ndarray:
        g = np.zeros(self.shape_om, dtype=np.float64)
        g[:, 0] = self.rad.Dr_origin
        return g.ravel()

    def interpolate_from_standard(
        self,
        src: Boussinesq2DPolarGradient,
        om: np.ndarray,
        xi: np.ndarray,
        hf: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Spectrally interpolate a state on src (direct_kte_sinh) onto this graded grid."""
        rho_dst = r_to_rho(self.rad.r, src.L_r, src.p_stretch)
        Ir = _barycentric_cheb_matrices(src.rad.rho, rho_dst)[0][:, src.rad.intr]
        s_o = phi_to_s(self.ang.phi_om, src.ang.gamma, src.ang.kte_alpha)
        s_h = phi_to_s(self.ang.phi_h, src.ang.gamma, src.ang.kte_alpha)
        Ma_o = _barycentric_cheb_matrices(src.ang.s_nodes, s_o)[0][:, :-1]
        Ma_h = _barycentric_cheb_matrices(src.ang.s_nodes, s_h)[0]
        return (
            (Ir @ om @ Ma_o.T).astype(np.float64),
            (Ir @ xi @ Ma_o.T).astype(np.float64),
            (Ir @ hf @ Ma_h.T).astype(np.float64),
        )

    def eval_euler_fields(
        self, om: np.ndarray, xi: np.ndarray, hf: np.ndarray, c_l: float | complex
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        vg = self.poisson.velocity_and_gradients(om)
        dt = np.result_type(om.dtype, xi.dtype, hf.dtype, np.asarray(c_l).dtype)
        F_Om = om + (c_l + vg["ur_t_o"]) * (self.rad.rDr_int @ om) + vg["uphi_t_o"] * (om @ self.ang.D1_om.T) - xi
        F_Xi = (
            2.0 * xi
            + (c_l + vg["ur_t_o"]) * (self.rad.rDr_int @ xi)
            + vg["uphi_t_o"] * (xi @ self.ang.D1_om.T)
            + vg["U_X_o"] * xi
            + vg["V_X_o"] * hf[:, : self.n_o]
        )
        uy_xi = np.zeros(self.shape_h, dtype=dt)
        uy_xi[:, : self.n_o] = vg["U_Y_o"] * xi
        F_H = (
            2.0 * hf
            + (c_l + vg["ur_t_h"]) * (self.rad.rDr_int @ hf)
            + vg["uphi_t_h"] * (hf @ self.ang.D1_h.T)
            + uy_xi
            + vg["V_Y_h"] * hf
        )
        return F_Om.astype(dt), F_Xi.astype(dt), F_H.astype(dt), vg

    def residual_regime2(
        self,
        x: np.ndarray,
        nu_hat: float | complex,
        kappa_hat: float | complex,
        *,
        beta_wall: float = 1.0,
    ) -> np.ndarray:
        x = assert_core_dtype(x, "x_graded")
        om, xi, hf, c_l = self.unpack(x)
        al = 0.5 / c_l
        F_Om, F_Xi, F_H, _ = self.eval_euler_fields(om, xi, hf, c_l)

        is_c_nu = isinstance(nu_hat, (complex, np.complexfloating)) or np.iscomplexobj(nu_hat)
        nu_val: Any = complex(nu_hat) if is_c_nu else float(nu_hat)
        if is_c_nu or nu_val != 0.0:
            F_Om = F_Om + nu_val * self.frac_om.apply(om, al)

        is_c_kap = isinstance(kappa_hat, (complex, np.complexfloating)) or np.iscomplexobj(kappa_hat)
        kap_val: Any = complex(kappa_hat) if is_c_kap else float(kappa_hat)
        bw = float(beta_wall)
        if is_c_kap or kap_val != 0.0:
            F_Xi = F_Xi + kap_val * self.frac_xi.apply(xi, al)
            F_H_gal = F_H @ self._P_L2_h.T + kap_val * self.frac_h.apply(hf, al)
            if bw > 0.0:
                F_H = F_H_gal.copy()
                F_H[:, 0] = (1.0 - bw) * F_H[:, 0] + bw * hf[:, 0]
            else:
                F_H = F_H_gal

        F_ph = self.phase_residual(om)
        dt = np.result_type(F_Om.dtype, F_Xi.dtype, F_H.dtype, np.asarray(F_ph).dtype, np.asarray(nu_val).dtype, np.asarray(kap_val).dtype)
        return np.concatenate([F_Om.ravel().astype(dt), F_Xi.ravel().astype(dt), F_H.ravel().astype(dt), np.array([F_ph], dtype=dt)])

    def build_preconditioner_regime2(
        self,
        x: np.ndarray,
        nu_hat: float,
        kappa_hat: float,
        *,
        beta_wall: float = 1.0,
    ) -> spla.LinearOperator:
        om_k, xi_k, h_k, cl_val = self.unpack(x)
        cl_k = float(np.real(cl_val))
        al_k = 0.5 / cl_k
        nu_f, kap_f, bw = float(nu_hat), float(kappa_hat), float(beta_wall)
        n_om, n_hf = self.n_om, self.n_hf
        n_pde = 2 * n_om + n_hf

        vg = self.poisson.velocity_and_gradients(np.real(om_k))
        Adv_o = (cl_k + np.real(vg["ur_t_o"]).ravel())[:, None] * self._K_rDr_om + np.real(vg["uphi_t_o"]).ravel()[:, None] * self._K_Dphi_om
        Adv_h = (cl_k + np.real(vg["ur_t_h"]).ravel())[:, None] * self._K_rDr_h + np.real(vg["uphi_t_h"]).ravel()[:, None] * self._K_Dphi_h

        A_om = np.eye(n_om, dtype=np.float64) + Adv_o
        if nu_f != 0.0:
            A_om = A_om + nu_f * self.frac_om.dense_matrix(al_k)
        lu_om = linalg.lu_factor(A_om, overwrite_a=True)
        del A_om

        A_xh = np.zeros((n_om + n_hf, n_om + n_hf), dtype=np.float64)
        A_xi = 2.0 * np.eye(n_om, dtype=np.float64) + Adv_o + np.diag(np.real(vg["U_X_o"]).ravel())
        if kap_f != 0.0:
            A_xi = A_xi + kap_f * self.frac_xi.dense_matrix(al_k)
        A_xh[:n_om, :n_om] = A_xi
        A_xh[np.arange(n_om), n_om + self._idx_om_in_h] = np.real(vg["V_X_o"]).ravel()
        C_h_xi = np.zeros((n_hf, n_om), dtype=np.float64)
        C_h_xi[self._idx_om_in_h, np.arange(n_om)] = np.real(vg["U_Y_o"]).ravel()
        A_h = 2.0 * np.eye(n_hf, dtype=np.float64) + Adv_h + np.diag(np.real(vg["V_Y_h"]).ravel())
        if kap_f != 0.0:
            C_h_xi = self._K_PL2_h @ C_h_xi
            A_h = self._K_PL2_h @ A_h + kap_f * self.frac_h.dense_matrix(al_k)
            if bw > 0.0:
                C_h_xi[self._idx_h_wall, :] = 0.0
                A_h[self._idx_h_wall, :] *= (1.0 - bw)
                A_h[self._idx_h_wall, self._idx_h_wall] += bw
        A_xh[n_om:, :n_om] = C_h_xi
        A_xh[n_om:, n_om:] = A_h
        lu_xh = linalg.lu_factor(A_xh, overwrite_a=True)
        del A_xh, Adv_o, Adv_h, C_h_xi, A_h

        def _inv_pde(ro: np.ndarray, rx: np.ndarray, rh: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xh = linalg.lu_solve(lu_xh, np.concatenate([rx, rh]), check_finite=False)
            d_xi, d_h = xh[:n_om], xh[n_om:]
            d_om = linalg.lu_solve(lu_om, ro + d_xi, check_finite=False)
            return d_om, d_xi, d_h

        b_om = self.rad.rDr_int @ np.real(om_k)
        if nu_f != 0.0:
            b_om = b_om - (nu_f / (2.0 * cl_k * cl_k)) * self.frac_om.apply_dalpha(np.real(om_k), al_k)
        b_xi = self.rad.rDr_int @ np.real(xi_k)
        if kap_f != 0.0:
            b_xi = b_xi - (kap_f / (2.0 * cl_k * cl_k)) * self.frac_xi.apply_dalpha(np.real(xi_k), al_k)
        b_h = self.rad.rDr_int @ np.real(h_k)
        if kap_f != 0.0:
            b_h = b_h @ self._P_L2_h.T - (kap_f / (2.0 * cl_k * cl_k)) * self.frac_h.apply_dalpha(np.real(h_k), al_k)
            if bw > 0.0:
                b_h = b_h.copy()
                b_h[:, 0] = 0.0

        qo, qx, qh = _inv_pde(b_om.ravel(), b_xi.ravel(), b_h.ravel())
        qp = np.concatenate([qo, qx, qh])
        c_ph = self.phase_gradient(om_k)
        sc = -float(np.dot(c_ph, qo))

        def _apply_full(rhs: np.ndarray) -> np.ndarray:
            rhs_f = assert_float64(rhs, "rhs_graded")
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
        t0 = time.perf_counter()
        tol = validate_tol(tol)
        x = assert_float64(x_init, "x_init").copy()
        nu_f, kap_f, bw = float(nu_hat), float(kappa_hat), float(beta_wall)
        history: list[float] = []
        tot_gm, jvp_evals = 0, 0
        M_op = self.build_preconditioner_regime2(x, nu_f, kap_f, beta_wall=bw)

        for it in range(max_iter):
            F = assert_float64(np.asarray(self.residual_regime2(x, nu_f, kap_f, beta_wall=bw)), "F_graded")
            res_inf = float(np.max(np.abs(F)))
            history.append(res_inf)
            if not np.isfinite(res_inf):
                return NewtonResult(x, res_inf, False, it, float("inf"), history, time.perf_counter() - t0, gmres_iters_total=tot_gm, jvp_evals=jvp_evals, linear_solver="fgmres_graded")
            if res_inf < tol and res_inf < STRICT_RESIDUAL_TOL:
                return NewtonResult(x, res_inf, True, it, 0.0, history, time.perf_counter() - t0, gmres_iters_total=tot_gm, jvp_evals=jvp_evals, linear_solver="fgmres_graded")
            if it > 0 and it % 3 == 0:
                M_op = self.build_preconditioner_regime2(x, nu_f, kap_f, beta_wall=bw)

            def _j_mv(v: np.ndarray, xk: np.ndarray = x) -> np.ndarray:
                nonlocal jvp_evals
                jvp_evals += 1
                return jvp_complex_step(lambda z: self.residual_regime2(z, nu_f, kap_f, beta_wall=bw), xk, v, h=h)

            dx, kg, _ = fgmres_solve(_j_mv, M_op.matvec, -F, rtol=fgmres_rtol, max_k=fgmres_max_k)
            tot_gm += kg
            if not np.all(np.isfinite(dx)):
                break

            step = 1.0
            accepted = False
            for _ in range(10):
                x_try = x + step * dx
                if x_try[-1] <= 0.6 or x_try[-1] >= 100.0:
                    step *= 0.5
                    continue
                F_try = assert_float64(np.asarray(self.residual_regime2(x_try, nu_f, kap_f, beta_wall=bw)), "F_try")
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
            gmres_iters_total=tot_gm, jvp_evals=jvp_evals, linear_solver="fgmres_graded",
        )

    def compute_kappa_tangent(
        self,
        x_cur: np.ndarray,
        pr_ratio: float,
        kappa_hat: float,
        *,
        h: float = 1e-30,
    ) -> np.ndarray:
        """Exact complex-step tangent dx/dkappa_hat along nu_hat = pr_ratio * kappa_hat."""
        x_cur = assert_float64(x_cur, "x_cur")
        kap_f = float(kappa_hat)
        bw = 1.0 if kap_f > 0.0 else 0.0
        nu_f = float(pr_ratio) * kap_f

        def _res_k(xx: np.ndarray, kk: float | complex) -> np.ndarray:
            bw_k = 1.0 if (np.iscomplexobj(kk) or float(np.real(kk)) > 0.0) else 0.0
            return self.residual_regime2(xx, float(pr_ratio) * kk, kk, beta_wall=bw_k)

        M_k = self.build_preconditioner_regime2(x_cur, nu_f, kap_f, beta_wall=bw)
        f_p = (np.asarray(_res_k(x_cur.astype(np.complex128), complex(kap_f, h))).imag / h).astype(np.float64)
        dx_dk, _, _ = fgmres_solve(
            lambda v: jvp_complex_step(lambda xx: _res_k(xx, kap_f), x_cur, v, h=h),
            M_k.matvec,
            -f_p,
            rtol=1e-10,
            max_k=80,
        )
        return assert_float64(dx_dk, "dx_dkappa")

    def evaluate_graded_diagnostics(
        self,
        x: np.ndarray,
        nu_hat: float,
        kappa_hat: float,
        *,
        phi_interior_min: float = 0.08,
        core_r_max: float = 25.0,
    ) -> dict[str, Any]:
        """Measure wall-layer, interior, and full-core off-grid PDE, Poisson, curl-free, and beta_H."""
        x = assert_float64(x, "x_graded")
        om, xi, hf, cl_val = self.unpack(x)
        cl = float(np.real(cl_val))
        al = 0.5 / cl
        nu_f, kap_f = float(nu_hat), float(kappa_hat)

        xi_max = float(np.max(np.abs(xi)))
        Xi_r_h = np.zeros(self.shape_h, dtype=np.float64)
        Xi_r_h[:, : self.n_o] = self.rad.Dr_int @ xi
        Xi_phi_h = xi @ self.ang.D1_om2h.T
        Xi_Y = self.poisson.sin_h * Xi_r_h + (self.poisson.cos_h * self.poisson.inv_r) * Xi_phi_h
        H_r_h = self.rad.Dr_int @ hf
        H_phi_h = np.zeros(self.shape_h, dtype=np.float64)
        H_phi_h[:, : self.n_o] = hf @ self.ang.D1_h2o.T
        H_X = self.poisson.cos_h * H_r_h - (self.poisson.sin_h * self.poisson.inv_r) * H_phi_h

        pmask_node = self.ang.phi_h >= float(phi_interior_min)
        cf_full_rel = float(np.max(np.abs(Xi_Y - H_X)) / max(xi_max, 1e-12))
        cf_int_rel = float(np.max(np.abs(Xi_Y[:, pmask_node] - H_X[:, pmask_node])) / max(xi_max, 1e-12))

        j_pk = int(np.argmax(np.max(np.abs(hf), axis=1)))
        h_slice = np.abs(hf[j_pk, :]).astype(np.float64)
        phi_h = self.ang.phi_h
        sl_12 = float(np.polyfit(np.log(phi_h[1:3]), np.log(np.maximum(h_slice[1:3], 1e-30)), 1)[0])
        sl_13 = float(np.polyfit(np.log(phi_h[1:4]), np.log(np.maximum(h_slice[1:4], 1e-30)), 1)[0])
        sl_23 = float(np.polyfit(np.log(phi_h[2:4]), np.log(np.maximum(h_slice[2:4], 1e-30)), 1)[0])
        sl_34 = float(np.polyfit(np.log(phi_h[3:5]), np.log(np.maximum(h_slice[3:5], 1e-30)), 1)[0])
        overshoot = float(h_slice[2] / max(h_slice[3], 1e-30))

        # Off-grid staggered midpoint residual split into wall (phi < 0.08) and interior (phi >= 0.08)
        ev = self.poisson._offgrid_eval_mats()
        vg = self.poisson.velocity_and_gradients(om)
        vg_sm = vg["vg_sm"]
        phi_sm = vg_sm["phi_act0"]
        r_mid, phi_mid = ev["r_mid"], ev["phi_mid"]
        rr_off, pp_off = np.meshgrid(r_mid, phi_mid, indexing="ij")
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

        # Smooth Poisson fields evaluated directly at (r_mid, phi_mid) from folded Chebyshev grid
        phi_m = ev["I_r_act0"] @ phi_sm @ ev["I_sm_psi"].T
        r_phi_r_m = ev["rDr_act0"] @ phi_sm @ ev["I_sm_psi"].T
        phi_p_m = ev["I_r_act0"] @ phi_sm @ ev["D1_sm_psi"].T
        phi_pp_m = ev["I_r_act0"] @ phi_sm @ ev["D2_sm_psi"].T
        lpol_phi_m = ev["Lpol_act0"] @ phi_sm @ ev["I_sm_psi"].T
        pois_m = -(lpol_phi_m + 4.0 * r_phi_r_m + 4.0 * phi_m + phi_pp_m) - Om_m

        ur_t_m = -phi_p_m
        uphi_t_m = 2.0 * phi_m + r_phi_r_m
        Ut_o = vg_sm["U_t_act0"][:, :-1]
        Ut_m = ev["I_r_act0"] @ Ut_o @ ev["I_sm_om"].T
        rUt_r_m = ev["rDr_act0"] @ Ut_o @ ev["I_sm_om"].T
        Ut_p_m = ev["I_r_act0"] @ Ut_o @ ev["D1_sm_om"].T
        Vt_m = ev["I_r_act0"] @ vg_sm["V_t_act0"] @ ev["I_sm_h"].T
        rVt_r_m = ev["rDr_act0"] @ vg_sm["V_t_act0"] @ ev["I_sm_h"].T
        Vt_p_m = ev["I_r_act0"] @ vg_sm["V_t_act0"] @ ev["D1_sm_h"].T
        UX_m = cos_m * (Ut_m + rUt_r_m) - sin_m * Ut_p_m
        VY_m = -UX_m
        VX_m = cos_m * (Vt_m + rVt_r_m) - sin_m * Vt_p_m
        UY_m = VX_m + Om_m

        F_Om_m = Om_m + (cl + ur_t_m) * rOm_r_m + uphi_t_m * Om_p_m - Xi_m
        if nu_f != 0.0:
            F_Om_m = F_Om_m + nu_f * (ev["I_r_int"] @ self.frac_om.apply(om, al) @ ev["I_a_om"].T)
        F_Xi_m = 2.0 * Xi_m + (cl + ur_t_m) * rXi_r_m + uphi_t_m * Xi_p_m + UX_m * Xi_m + VX_m * H_m
        F_H_m = 2.0 * H_m + (cl + ur_t_m) * rH_r_m + uphi_t_m * H_p_m + UY_m * Xi_m + VY_m * H_m
        if kap_f != 0.0:
            F_Xi_m = F_Xi_m + kap_f * (ev["I_r_int"] @ self.frac_xi.apply(xi, al) @ ev["I_a_om"].T)
            F_H_m = F_H_m + kap_f * (ev["I_r_int"] @ self.frac_h.apply(hf, al) @ ev["I_a_h"].T)

        abs_all = np.maximum(np.maximum(np.abs(F_Om_m), np.abs(F_Xi_m)), np.abs(F_H_m))
        r_mask = r_mid <= float(core_r_max)
        wall_mask = np.outer(r_mask, phi_mid < float(phi_interior_min))
        wall_no_j0_mask = np.outer(r_mask, (phi_mid >= phi_h[2]) & (phi_mid < float(phi_interior_min)))
        int_mask = np.outer(r_mask, phi_mid >= float(phi_interior_min))
        core_mask = np.outer(r_mask, np.ones_like(phi_mid, dtype=bool))

        return {
            "nu_hat": nu_f,
            "kappa_hat": kap_f,
            "beta": self.beta,
            "c_l": cl,
            "alpha": al,
            "two_alpha": 2.0 * al,
            "omega_max": float(np.max(np.abs(om))),
            "xi_max": xi_max,
            "h_max": float(np.max(np.abs(hf))),
            "wall_h_max": float(np.max(np.abs(hf[:, 0]))),
            "curl_free_rel": cf_full_rel,
            "curl_free_interior_rel": cf_int_rel,
            "r_pk": float(self.rad.r[j_pk]),
            "phi_1": float(phi_h[1]),
            "phi_2": float(phi_h[2]),
            "beta_H_j12": sl_12,
            "beta_H_j13": sl_13,
            "beta_H_j23": sl_23,
            "beta_H_j34": sl_34,
            "gibbs_overshoot_H2_over_H3": overshoot,
            "offgrid_pde_wall_inf": float(np.max(abs_all[wall_mask])) if np.any(wall_mask) else 0.0,
            "offgrid_pde_wall_no_j0_inf": float(np.max(abs_all[wall_no_j0_mask])) if np.any(wall_no_j0_mask) else 0.0,
            "offgrid_pde_interior_inf": float(np.max(abs_all[int_mask])),
            "offgrid_F_Om_int_inf": float(np.max(np.abs(F_Om_m[int_mask]))),
            "offgrid_F_Xi_int_inf": float(np.max(np.abs(F_Xi_m[int_mask]))),
            "offgrid_F_H_int_inf": float(np.max(np.abs(F_H_m[int_mask]))),
            "offgrid_pde_core_inf": float(np.max(abs_all[core_mask])),
            "offgrid_poisson_core_inf": float(np.max(np.abs(pois_m[core_mask]))),
            "h_abs_slice": h_slice,
            "phi_h": phi_h.copy(),
        }


__all__ = [
    "GradedFullHypodissipativeBoussinesqPolar",
    "GradedPolarFractionalLaplacian",
    "GradedPolarHalfPlanePoissonSolver",
    "WeightedStokesLinearizedOperator",
    "build_graded_angular_ops",
    "build_jacobi_greens_eigenbasis",
    "certify_two_inverse_arb",
    "compute_direct_Y0",
    "compute_direct_Z2",
    "compute_two_inverse_budget",
    "phi_to_s_graded",
    "solve_Lw_inv",
]

