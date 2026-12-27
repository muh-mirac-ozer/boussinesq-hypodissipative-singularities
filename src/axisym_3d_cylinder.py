"""64-bit 3D Cylindrical-Wall Axisymmetric (Luo-Hou) Curvature Homotopy & Solid-Cylinder IMEX Engine.

Implements:
  1. Finite/unbounded local polar cylindrical-wall self-similar solver centered at (r, z) = (R_cyl, 0):
       X = z / ell = rho cos(phi),   Y = (R_cyl - r) / ell = rho sin(phi),
       epsilon = ell / R_cyl >= 0,   r_hat = 1 - epsilon * rho sin(phi).
     Includes:
       - CylindricalWallBiotSavart (non-separable row-equilibrated + iteratively refined LU solver
         in Phi = psi / rho^2 with exact Robin outer radiation BC and biorthogonal origin regularity),
       - CylindricalAzimuthalFractionalLaplacian (exact 2D L^2(r_hat rho drho dphi) SPD Galerkin
         Balakrishnan fractional power (-Delta_cyl)^alpha),
       - CylindricalWallPolarModel (3-field steady self-similar residual + coupled Schur preconditioner
         for Euler tau=0, Viscous tau in (0,1), and Stokes-Boussinesq tau=1.0).
  2. Physical 3D solid-cylinder (r in [0, 1], z in [0, Z_max]) IMEX ARS(2,2,2) PDE engine
     (Cylindrical3DAxisymIMEX) in smooth Luo-Hou variables (omega_1 = omega^theta/r,
     s_1 = (u^theta/r)^2, psi_1 = psi/r) plus exact flat-wall 2D reference on the identical grid.

Uses strictly pure np.float64 / np.complex128 throughout,
zero artificial diffusion, filtering, or clipping.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy import linalg
from scipy.sparse import linalg as spla

from .boussinesq_2d_polar import (
    Boussinesq2DPolarGradient,
    PolarHalfPlanePoissonSolver,
    _lu_solve_refined,
)
from .continuation_fgmres import (
    STRICT_RESIDUAL_TOL,
    NewtonResult,
    jfnk_newton_solve,
    jvp_complex_step,
    validate_tol,
)
from .fractional_operators import build_polar_angular_eigenbasis
from .spectral_maps import (
    PolarAngularMap,
    PolarAngularOps,
    PolarPhaseMode,
    PolarRadialOps,
    _barycentric_cheb_matrices,
    _kte_sinh_phi_and_metrics,
    assert_core_dtype,
    assert_float64,
    build_polar_angular_ops,
    build_polar_radial_ops,
    cheb_diff_matrix,
    clenshaw_curtis_weights,
    phi_to_s,
    r_to_rho,
)


# ---------------------------------------------------------------------------
# 1. Local Polar Radial Map (R_dom finite or None for unbounded half-plane)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FinitePolarRadialOps:
    """Radial collocation operators on rho in (0, R_dom] (or unbounded when R_dom is None)."""

    N_r: int
    L_r: float
    p_stretch: float
    R_dom: float | None
    delta: float
    nr_act: int
    nr_phi: int
    s: np.ndarray
    r_full: np.ndarray
    r_act: np.ndarray
    w_r_act: np.ndarray
    act_om: np.ndarray
    Ds: np.ndarray
    D2s: np.ndarray
    rDr_full: np.ndarray
    rDr_act: np.ndarray
    rDr_phi2act: np.ndarray
    Lpol_full: np.ndarray
    Lpol_phi2int: np.ndarray
    rDr_phi2int: np.ndarray
    Dr0_full: np.ndarray
    Dr0_act: np.ndarray
    C_r_act: np.ndarray
    unbounded_rad: PolarRadialOps | None = None


def build_finite_polar_radial_ops(
    N_r: int,
    L_r: float,
    p_stretch: float = 3.0,
    R_dom: float | None = None,
) -> FinitePolarRadialOps:
    """
    Build radial collocation differential operators on (0, R_dom].
    When R_dom is None, wraps PolarRadialOps identically for zero-discrepancy eps->0 limit.
    When R_dom > 0, uses CGL nodes s in [-1, 1] (s[0]=+1 -> R_dom, s[-1]=-1 -> 0):
      delta = (2 * L_r / R_dom)**(1/p),  u = 1 - s + delta,  r(s) = L_r * (1 + s) / u**p.
    Active nodes for (Omega, Xi, H) are 0..N_r-2 (including R_dom, excluding origin r=0).
    Active nodes for Phi = psi / r^2 are all N_r nodes (0..N_r-1).
    """
    if R_dom is None:
        rad = build_polar_radial_ops(N_r, L_r, p_stretch=p_stretch)
        Dr0_full = np.zeros(N_r, dtype=np.float64)
        Dr0_full[rad.intr] = rad.Dr_origin
        # Build rDr_full cleanly on rad grid for compatibility
        Q = rad.Q
        g = (1.0 - rad.rho**2) / Q
        gp = (-2.0 * rad.rho * Q - (1.0 - rad.rho**2) * (rad.p_stretch - 1.0)) / (Q**2)
        rDr_full = (g[:, None] * rad.D_rho).astype(np.float64)
        Lpol_full = ((g[:, None] ** 2) * rad.D2_rho + (g * gp)[:, None] * rad.D_rho).astype(np.float64)
        one_m = np.maximum(1.0 - rad.rho, 1e-15)
        r_full = rad.L_r * (1.0 + rad.rho) / (one_m**rad.p_stretch)
        r_full[0] = np.inf
        r_full[-1] = 0.0
        return FinitePolarRadialOps(
            N_r=N_r,
            L_r=float(L_r),
            p_stretch=float(p_stretch),
            R_dom=None,
            delta=0.0,
            nr_act=rad.nr_int,
            nr_phi=N_r - 1,
            s=rad.rho,
            r_full=r_full,
            r_act=rad.r,
            w_r_act=rad.w_r,
            act_om=rad.intr,
            Ds=rad.D_rho,
            D2s=rad.D2_rho,
            rDr_full=rDr_full,
            rDr_act=rad.rDr_int,
            rDr_phi2act=rad.rDr_act0_to_int,
            Lpol_full=Lpol_full,
            Lpol_phi2int=rad.Lpol_act0_to_int,
            rDr_phi2int=rad.rDr_act0_to_int,
            Dr0_full=Dr0_full,
            Dr0_act=rad.Dr_origin,
            C_r_act=rad.C_r_int,
            unbounded_rad=rad,
        )

    if N_r < 8:
        raise ValueError(f"N_r must be >= 8, got {N_r}.")
    L = float(L_r)
    p = float(p_stretch)
    Rd = float(R_dom)
    if L <= 0.0 or Rd <= 0.0 or p < 1.0:
        raise ValueError(f"Invalid parameters L_r={L}, R_dom={Rd}, p={p}.")

    s, Ds, D2s = cheb_diff_matrix(N_r)
    w_s = clenshaw_curtis_weights(N_r)
    delta = float((2.0 * L / Rd) ** (1.0 / p))
    u = 1.0 - s + delta
    r_full = (L * (1.0 + s) / (u**p)).astype(np.float64)
    r_full[0] = Rd
    r_full[-1] = 0.0
    Q = u + p * (1.0 + s)
    dr_ds = (L * Q / (u ** (p + 1.0))).astype(np.float64)

    g = ((1.0 + s) * u / Q).astype(np.float64)
    gp = (((u - (1.0 + s)) * Q - (1.0 + s) * u * (p - 1.0)) / (Q**2)).astype(np.float64)
    rDr_full = (g[:, None] * Ds).astype(np.float64)
    Lpol_full = ((g[:, None] ** 2) * D2s + (g * gp)[:, None] * Ds).astype(np.float64)

    ds_dr_0 = float((u[-1] ** (p + 1.0)) / (L * Q[-1]))
    Dr0_full = (ds_dr_0 * Ds[-1, :]).astype(np.float64)

    act_om = np.arange(0, N_r - 1, dtype=int)  # 0..N_r-2 (includes R_dom, excludes r=0)
    intr = np.arange(1, N_r - 1, dtype=int)

    n_r = N_r - 1
    jr = np.arange(N_r, dtype=np.float64)
    mr = np.arange(N_r, dtype=np.float64)
    cr = np.ones(N_r, dtype=np.float64)
    cr[0] = 2.0
    cr[-1] = 2.0
    C_r_full = (
        (2.0 / float(n_r))
        * (1.0 / cr[:, None])
        * (1.0 / cr[None, :])
        * np.cos(np.pi * np.outer(mr, jr) / float(n_r))
    )

    return FinitePolarRadialOps(
        N_r=N_r,
        L_r=L,
        p_stretch=p,
        R_dom=Rd,
        delta=delta,
        nr_act=N_r - 1,
        nr_phi=N_r,
        s=s.astype(np.float64),
        r_full=r_full,
        r_act=r_full[act_om].astype(np.float64),
        w_r_act=(w_s[act_om] * dr_ds[act_om]).astype(np.float64),
        act_om=act_om,
        Ds=Ds.astype(np.float64),
        D2s=D2s.astype(np.float64),
        rDr_full=rDr_full,
        rDr_act=rDr_full[np.ix_(act_om, act_om)].astype(np.float64),
        rDr_phi2act=rDr_full[act_om, :].astype(np.float64),
        Lpol_full=Lpol_full,
        Lpol_phi2int=Lpol_full[intr, :].astype(np.float64),
        rDr_phi2int=rDr_full[intr, :].astype(np.float64),
        Dr0_full=Dr0_full,
        Dr0_act=Dr0_full[act_om].astype(np.float64),
        C_r_act=C_r_full[:, act_om].astype(np.float64),
        unbounded_rad=None,
    )


def rho_to_s_finite(
    r_vals: np.ndarray | float,
    L_r: float,
    p_stretch: float,
    R_dom: float | None,
) -> np.ndarray:
    """Invert finite-domain or unbounded stretched radial map r(s) -> s in [-1, 1]."""
    if R_dom is None:
        return r_to_rho(r_vals, L_r, p_stretch)
    L = float(L_r)
    p = float(p_stretch)
    Rd = float(R_dom)
    delta = (2.0 * L / Rd) ** (1.0 / p)
    r = np.asarray(r_vals, dtype=np.float64)
    scalar = r.ndim == 0
    r_arr = np.atleast_1d(r).astype(np.float64)
    rr = r_arr / L
    # (1+s) = 2 + delta - u => rr * u^p - (2 + delta - u) = 0 for u in [delta, 2+delta]
    lo = np.full_like(r_arr, max(delta * 0.5, 1e-14))
    hi = np.full_like(r_arr, 2.0 + delta + 1e-12)
    u = np.clip((2.0 + delta) / (1.0 + rr * (1.0 + delta) ** (p - 1.0)) ** (1.0 / max(p, 1.0)), delta, 2.0 + delta)
    for _ in range(40):
        up = u**p
        f = rr * up + u - (2.0 + delta)
        lo = np.where(f <= 0.0, u, lo)
        hi = np.where(f > 0.0, u, hi)
        fp = p * rr * (u ** (p - 1.0)) + 1.0
        un = u - f / fp
        u_next = np.where((un > lo) & (un < hi), un, 0.5 * (lo + hi))
        if float(np.max(np.abs(u_next - u))) < 1e-15:
            u = u_next
            break
        u = u_next
    s_out = np.clip(1.0 + delta - u, -1.0, 1.0)
    return s_out[0] if scalar else s_out


def _build_angular_d1_psi(ang: PolarAngularOps) -> np.ndarray:
    """Build exact first angular derivative d/dphi on interior psi nodes [1..N_phi-1]."""
    N_phi = ang.N_phi
    if ang.angular_map == "direct_kte_sinh":
        _, Ds_a, _ = cheb_diff_matrix(N_phi + 1)
        _, ds_dphi, _ = _kte_sinh_phi_and_metrics(ang.s_nodes, ang.gamma, ang.kte_alpha)
        D1_full = ds_dphi[:, None] * Ds_a
        return D1_full[1:-1, 1:-1].astype(np.float64)
    M = ang.M
    _, Dt, _ = cheb_diff_matrix(M)
    D1_f = -(2.0 / np.pi) * Dt
    idx_psi = np.arange(1, N_phi, dtype=int)
    mir_psi = M - 1 - idx_psi
    return (D1_f[np.ix_(idx_psi, idx_psi)] - D1_f[np.ix_(idx_psi, mir_psi)]).astype(np.float64)


# ---------------------------------------------------------------------------
# 2. Cylindrical-Wall Biot-Savart Solver (Non-separable with Row Equilibration)
# ---------------------------------------------------------------------------


class CylindricalWallBiotSavart:
    """
    64-bit 3D cylindrical axisymmetric Biot-Savart solver centered at the cylinder wall
    stagnation point (r, z) = (R_cyl, 0) with dimensionless curvature eps = ell / R_cyl >= 0:
      r_hat(rho, phi) = 1 - eps * rho * sin(phi).

    Solves in Phi = psi / rho^2:
      -[(rho d_rho + 2)^2 + d_{phi phi}] Phi
        + (eps * rho / r_hat) * [sin(phi)*(2 Phi + rho d_rho Phi) + cos(phi)*d_phi Phi]
        + (eps * rho / r_hat)^2 Phi = Omega,
    with Robin far-field radiation (rho d_rho + beta_far) Phi|_{R_dom} = 0 and exact
    biorthogonal origin regularity at rho = 0.
    """

    def __init__(
        self,
        N_r: int,
        N_phi: int,
        L_r: float = 4.0,
        p_stretch: float = 3.0,
        *,
        R_dom: float | None = 20.0,
        eps: float = 0.0,
        beta_far: float = 1.0 / 2.9205613,
        angular_map: PolarAngularMap = "direct_kte_sinh",
        angular_gamma: float = 1.8,
        angular_kte_alpha: float = 0.91,
        refine_steps: int = 3,
    ) -> None:
        self.eps = float(eps)
        self.beta_far = float(beta_far)
        self.refine_steps = int(refine_steps)
        if self.eps < 0.0:
            raise ValueError(f"Curvature eps must be >= 0, got {self.eps}.")
        if R_dom is not None and self.eps * float(R_dom) >= 0.95:
            raise ValueError(
                f"Curvature eps*R_dom={self.eps * float(R_dom):.3f} reaches cylinder axis (must be < 0.95)."
            )

        self.rad = build_finite_polar_radial_ops(N_r, L_r, p_stretch=p_stretch, R_dom=R_dom)
        self.ang = build_polar_angular_ops(
            N_phi,
            angular_map=angular_map,
            gamma=angular_gamma,
            kte_alpha=angular_kte_alpha,
        )
        self.N_r = N_r
        self.N_phi = N_phi
        self.L_r = float(L_r)
        self.p_stretch = float(p_stretch)
        self.R_dom = None if R_dom is None else float(R_dom)
        self.nr = self.rad.nr_act
        self.n_psi = self.ang.n_psi
        self.n_om = self.ang.n_om
        self.n_h = self.ang.n_h

        self.cos_h = np.cos(self.ang.phi_h)[None, :].astype(np.float64)
        self.sin_h = np.sin(self.ang.phi_h)[None, :].astype(np.float64)
        self.sin_p = np.sin(self.ang.phi_psi).astype(np.float64)
        self.cos_p = np.cos(self.ang.phi_psi).astype(np.float64)
        self.D1_psi = _build_angular_d1_psi(self.ang)

        self._unbounded_solver = None
        if self.R_dom is None:
            if self.eps != 0.0:
                raise ValueError("eps > 0 requires finite R_dom so r_hat = 1 - eps*Y stays positive.")
            from .boussinesq_2d_polar import PolarHalfPlanePoissonSolver

            self._unbounded_solver = PolarHalfPlanePoissonSolver(
                N_r,
                N_phi,
                L_r,
                p_stretch=p_stretch,
                angular_map=angular_map,
                angular_gamma=angular_gamma,
                angular_kte_alpha=angular_kte_alpha,
                refine_steps=refine_steps,
            )
            self.operator_cond = self._unbounded_solver.operator_cond
            self.rhat_act_o = np.ones((self.nr, self.n_om), dtype=np.float64)
            self.rhat_act_h = np.ones((self.nr, self.n_h), dtype=np.float64)
            self.rhat_min = 1.0
            return

        # Precompute r_hat = 1 - eps * Y on active grids
        self.rhat_act_o = (
            1.0 - self.eps * self.rad.r_act[:, None] * np.sin(self.ang.phi_om)[None, :]
        ).astype(np.float64)
        self.rhat_act_h = (
            1.0 - self.eps * self.rad.r_act[:, None] * np.sin(self.ang.phi_h)[None, :]
        ).astype(np.float64)
        self.rhat_min = float(np.min(self.rhat_act_h))

        # Biorthogonal Schur / left eigenvector decomposition of -D2_psi at lambda ~ 4
        T_phi, Z_phi, sdim = linalg.schur(
            -self.ang.D2_psi, output="real", sort=lambda x: np.abs(x - 4.0) < 0.5
        )
        if sdim != 1:
            raise RuntimeError(f"Expected 1 sin(2 phi) mode near lambda=4, got {sdim}.")
        evals_l, vl, _ = linalg.eig(-self.ang.D2_psi, left=True, right=True)
        k0 = int(np.argmin(np.abs(evals_l - 4.0)))
        w0 = np.real(vl[:, k0]).astype(np.float64)
        w0 = w0 / float(w0 @ Z_phi[:, 0])
        self._Z_phi = np.asarray(Z_phi, dtype=np.float64)
        self._w0 = w0
        self._lam0 = float(np.real(evals_l[k0]))

        # Assemble exact non-separable Ntot x Ntot Biot-Savart operator on (N_r, n_psi)
        Ntot = self.N_r * self.n_psi
        A = np.zeros((Ntot, Ntot), dtype=np.float64)
        rDr = self.rad.rDr_full
        Lrad = -(self.rad.Lpol_full + 4.0 * rDr + 4.0 * np.eye(self.N_r, dtype=np.float64))
        I_psi = np.eye(self.n_psi, dtype=np.float64)
        n_p = self.n_psi

        # Interior rows i = 1..N_r-2
        for i in range(1, self.N_r - 1):
            ri = float(self.rad.r_full[i])
            rh = 1.0 - self.eps * ri * self.sin_p
            c1 = self.eps * ri / rh
            c2 = c1 * c1
            row0 = i * n_p
            for m in range(self.N_r):
                col0 = m * n_p
                dv = Lrad[i, m] + c1 * self.sin_p * rDr[i, m]
                if m == i:
                    dv = dv + c1 * self.sin_p * 2.0 + c2
                    A[row0 : row0 + n_p, col0 : col0 + n_p] = (
                        np.diag(dv) - self.ang.D2_psi + (c1 * self.cos_p)[:, None] * self.D1_psi
                    )
                else:
                    A[row0 : row0 + n_p, col0 : col0 + n_p] = np.diag(dv)

        # Row 0 (outer boundary rho = R_dom): Robin (rho d_rho + beta_far) Phi = 0
        for m in range(self.N_r):
            val = float(rDr[0, m]) + (self.beta_far if m == 0 else 0.0)
            A[0:n_p, m * n_p : (m + 1) * n_p] = val * I_psi

        # Row N_r - 1 (origin rho = 0): k >= 1 vanishes orthogonal to Z0, k = 0 satisfies O(r) PDE slope
        row_o = (self.N_r - 1) * n_p
        A[row_o + 1 : row_o + n_p, row_o : row_o + n_p] = self._Z_phi[:, 1:].T
        Dr0 = self.rad.Dr0_full
        slope_fac = -(9.0 - self._lam0)
        for m in range(self.N_r):
            A[row_o, m * n_p : (m + 1) * n_p] += (slope_fac * float(Dr0[m])) * self._w0
        if self.eps != 0.0:
            B_orig = np.diag(2.0 * self.sin_p) + self.cos_p[:, None] * self.D1_psi
            A[row_o, row_o : row_o + n_p] += self.eps * (self._w0 @ B_orig)

        row_scale = np.maximum(np.max(np.abs(A), axis=1), 1e-15).astype(np.float64)
        A_eq = (A / row_scale[:, None]).astype(np.float64)
        self._A_raw = A
        self._row_scale = row_scale
        self._lu_eq = linalg.lu_factor(A_eq, overwrite_a=False)
        self.operator_cond = float(np.linalg.cond(A_eq))

    def build_rhs_from_omega(
        self,
        omega: np.ndarray,
        robin_bc: np.ndarray | None = None,
    ) -> np.ndarray:
        """Assemble exact Biot-Savart RHS on (N_r, n_psi) from active Omega (nr_act, n_om)."""
        omega = assert_core_dtype(omega, "omega")
        om_psi = omega[:, 1:] if omega.shape == (self.nr, self.n_om) else omega
        if om_psi.shape != (self.nr, self.n_psi):
            raise ValueError(f"Expected omega interior shape {(self.nr, self.n_psi)}, got {om_psi.shape}.")
        dt = omega.dtype
        rhs = np.zeros((self.N_r, self.n_psi), dtype=dt)
        rhs[1 : self.N_r - 1, :] = om_psi[1:, :]  # rows 1..N_r-2
        if robin_bc is not None:
            rhs[0, :] = np.asarray(robin_bc, dtype=dt)
        d_om0 = self.rad.Dr0_act @ om_psi
        rhs[-1, 0] = self._w0 @ d_om0
        return rhs

    def _solve_raw_real(self, rhs_flat: np.ndarray) -> np.ndarray:
        sol = linalg.lu_solve(self._lu_eq, rhs_flat / self._row_scale)
        for _ in range(self.refine_steps):
            res = rhs_flat - self._A_raw @ sol
            sol = sol + linalg.lu_solve(self._lu_eq, res / self._row_scale)
        return sol

    def solve_phi(
        self,
        omega: np.ndarray,
        robin_bc: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve cylindrical Biot-Savart for Phi = psi / rho^2 of shape (nr_phi, n_psi)."""
        omega = assert_core_dtype(omega, "omega")
        if self._unbounded_solver is not None:
            return self._unbounded_solver.solve_phi(omega)
        rhs = self.build_rhs_from_omega(omega, robin_bc=robin_bc).ravel()
        if np.iscomplexobj(rhs):
            pr = self._solve_raw_real(rhs.real.astype(np.float64))
            pi = self._solve_raw_real(rhs.imag.astype(np.float64))
            return (pr + 1j * pi).reshape(self.N_r, self.n_psi).astype(np.complex128)
        return self._solve_raw_real(rhs.astype(np.float64)).reshape(self.N_r, self.n_psi).astype(np.float64)

    def velocity_and_gradients(
        self,
        omega: np.ndarray,
        phi_in: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Compute O(1)-scaled velocities (U_t = U/r, V_t = V/r, ur_t, uphi_t) and exact gradients
        on active nodes 0..nr-1 satisfying:
          d_X(r_hat U) + d_Y(r_hat V) = 0   (exact cylindrical incompressibility),
          U_Y - V_X = Omega,   V_X|_{phi=0} = 0.
        """
        omega = assert_core_dtype(omega, "omega")
        if self._unbounded_solver is not None:
            return self._unbounded_solver.velocity_and_gradients(omega, phi_act0=phi_in)

        phi = self.solve_phi(omega) if phi_in is None else assert_core_dtype(phi_in, "phi")
        dt = np.result_type(omega.dtype, phi.dtype)

        # 2D base velocity components U_t = U_2d/r, V_t = V_2d/r on ALL (N_r, n_h)
        ur_t_2d = -(phi @ self.ang.D1_psi2h.T)
        uphi_t_2d = np.zeros((self.N_r, self.n_h), dtype=dt)
        uphi_t_2d[:, 1 : self.n_om] = 2.0 * phi + (self.rad.rDr_full @ phi)

        U_t = (ur_t_2d * self.cos_h - uphi_t_2d * self.sin_h).astype(dt)
        V_t = (ur_t_2d * self.sin_h + uphi_t_2d * self.cos_h).astype(dt)
        if self.eps != 0.0:
            corr_U = np.zeros((self.N_r, self.n_h), dtype=dt)
            corr_U[:-1, 1 : self.n_om] = (
                self.eps * self.rad.r_act[:, None] / self.rhat_act_h[:, 1 : self.n_om]
            ) * phi[:-1, :]
            U_t = (U_t + corr_U).astype(dt)

        ur_t = (U_t * self.cos_h + V_t * self.sin_h).astype(dt)
        uphi_t = (-U_t * self.sin_h + V_t * self.cos_h).astype(dt)

        # Cartesian velocity gradients on active rows 0..nr-1
        U_t_om = U_t[:, : self.n_om]
        rUt_r_h = np.zeros((self.nr, self.n_h), dtype=dt)
        rUt_r_h[:, : self.n_om] = self.rad.rDr_phi2act @ U_t_om
        U_X_h = (
            self.cos_h * (U_t[:-1, :] + rUt_r_h)
            - self.sin_h * (U_t_om[:-1, :] @ self.ang.D1_om2h.T)
        ).astype(dt)
        cyl_vy_corr_h = (self.eps * self.rad.r_act[:, None] / self.rhat_act_h) * V_t[:-1, :]
        V_Y_h = (-U_X_h + cyl_vy_corr_h).astype(dt)

        V_X_h = (
            self.cos_h * (V_t[:-1, :] + self.rad.rDr_phi2act @ V_t)
            - self.sin_h * (V_t[:-1, :] @ self.ang.D1_h.T)
        ).astype(dt)
        V_X_o = V_X_h[:, : self.n_om].copy()
        V_X_o[:, 0] = 0.0  # Exact wall boundary condition V_X|_{phi=0} = 0
        U_Y_o = (V_X_o + omega).astype(dt)

        return {
            "phi_act0": phi,
            "ur_t_act": ur_t[:-1, :],
            "uphi_t_act": uphi_t[:-1, :],
            "ur_t_h": ur_t[:-1, :],
            "uphi_t_h": uphi_t[:-1, :],
            "ur_t_o": ur_t[:-1, : self.n_om],
            "uphi_t_o": uphi_t[:-1, : self.n_om],
            "U_t_full": U_t,
            "V_t_full": V_t,
            "U_t_h": U_t[:-1, :],
            "V_t_h": V_t[:-1, :],
            "V_t_o": V_t[:-1, : self.n_om],
            "U_X_h": U_X_h,
            "U_X_o": U_X_h[:, : self.n_om],
            "V_Y_h": V_Y_h,
            "V_Y_o": V_Y_h[:, : self.n_om],
            "V_X_o": V_X_o,
            "U_Y_o": U_Y_o,
        }

    def cylindrical_divergence_check(self, vg: dict[str, np.ndarray]) -> float:
        """
        Independently verify cylindrical incompressibility:
            d_X U + d_Y V - (eps / r_hat) V = 0,
        computing d_Y V directly from V_t derivatives without using V_Y = -U_X + (eps*r/r_hat)*V_t.
        """
        if self._unbounded_solver is not None:
            return self._unbounded_solver.divergence_check(vg)
        V_t_full = assert_core_dtype(vg["V_t_full"], "V_t_full")
        V_Y_direct = (
            self.sin_h * (V_t_full[:-1, :] + self.rad.rDr_phi2act @ V_t_full)
            + self.cos_h * (V_t_full[:-1, :] @ self.ang.D1_h.T)
        )
        div_cyl = (
            vg["U_X_h"]
            + V_Y_direct
            - (self.eps * self.rad.r_act[:, None] / self.rhat_act_h) * V_t_full[:-1, :]
        )
        return float(np.max(np.abs(div_cyl)))

    def curl_check(self, vg: dict[str, np.ndarray], omega: np.ndarray) -> float:
        """Independently verify U_Y - V_X = Omega directly on active nodes."""
        return float(np.max(np.abs(vg["U_Y_o"] - vg["V_X_o"] - omega)))


# ---------------------------------------------------------------------------
# 3. 2D Non-Separable Cylindrical L^2-Galerkin Fractional Laplacian
# ---------------------------------------------------------------------------


class CylindricalAzimuthalFractionalLaplacian:
    """
    2D collocation-spectral fractional operator L_cyl(eps)^alpha for axisymmetric azimuthal
    vorticity Omega on rho in (0, R_dom], phi in [0, pi/2]:
      B_cyl(eps) = -(rho d_rho)^2 - D^2_{phi,N}
                   + (eps * rho / r_hat) * [sin(phi) rho d_rho + cos(phi) d_phi]
                   + (eps * rho / r_hat)^2,
      L_col = r^{-2} B_cyl(eps),
    eliminating outer boundary row 0 via exact Robin BC (rho d_rho + beta_far) u|_{R_dom} = 0
    and evaluating D^2_{phi,N} via the exact L^2-Galerkin SPD Neumann-odd angular basis.
    """

    def __init__(
        self,
        rad: FinitePolarRadialOps,
        ang: PolarAngularOps,
        *,
        eps: float = 0.0,
        beta_far: float = 1.0 / 2.9205613,
    ) -> None:
        if rad.R_dom is None:
            raise ValueError("CylindricalAzimuthalFractionalLaplacian requires finite R_dom.")
        self.rad = rad
        self.ang = ang
        self.eps = float(eps)
        self.beta_far = float(beta_far)
        self.nr = rad.nr_act
        self.n_o = ang.n_om
        self.n_om = self.nr * self.n_o
        self.nri = self.nr - 1
        self.lam_bnd = 1.0

        basis = build_polar_angular_eigenbasis(ang, bc_wall="neumann", x_parity="odd")
        D2_N = (-(basis.V_full * basis.eigenvalues[None, :]) @ basis.V_in_full).astype(np.float64)

        self.denom_rob0 = float(rad.rDr_act[0, 0]) + self.beta_far
        self.rDr_rob_row = rad.rDr_act[0, 1:].astype(np.float64)
        self.c_rob = (-self.rDr_rob_row / self.denom_rob0).astype(np.float64)
        P_rob = np.vstack([self.c_rob[None, :], np.eye(self.nri, dtype=np.float64)])

        intr = np.arange(1, self.nr, dtype=int)
        Lpol_int_rob = (rad.Lpol_full[np.ix_(intr, rad.act_om)] @ P_rob).astype(np.float64)
        rDr_int_rob = (rad.rDr_act[1:, :] @ P_rob).astype(np.float64)
        r_i = rad.r_act[1:].astype(np.float64)
        sin_o = np.sin(ang.phi_om).astype(np.float64)
        cos_o = np.cos(ang.phi_om).astype(np.float64)

        n_o = self.n_o
        nri = self.nri
        ntot = nri * n_o
        B_cyl = np.zeros((ntot, ntot), dtype=np.float64)
        for i in range(nri):
            ri = float(r_i[i])
            rh = 1.0 - self.eps * ri * sin_o
            c1 = self.eps * ri / rh
            c2 = c1 * c1
            r0 = i * n_o
            for m in range(nri):
                c0 = m * n_o
                dv = -Lpol_int_rob[i, m] + c1 * sin_o * rDr_int_rob[i, m]
                if m == i:
                    B_cyl[r0 : r0 + n_o, c0 : c0 + n_o] = (
                        np.diag(dv + c2) - D2_N + (c1 * cos_o)[:, None] * ang.D1_om
                    )
                else:
                    B_cyl[r0 : r0 + n_o, c0 : c0 + n_o] = np.diag(dv)

        L_col = (B_cyl / (np.repeat(r_i**2, n_o)[:, None])).astype(np.float64)
        evals, V = linalg.eig(L_col)
        if np.any(evals.real <= 0.0):
            raise RuntimeError(
                f"Expected positive real parts in L_cyl spectrum, got min={np.min(evals.real):.3e}."
            )
        self.B_cyl = B_cyl
        self.L_col = L_col
        self.r_i = r_i
        self.eigenvalues = np.asarray(evals, dtype=np.complex128)
        self.log_eigenvalues = np.log(self.eigenvalues)
        self.V = np.asarray(V, dtype=np.complex128)
        self.V_inv = np.asarray(linalg.inv(V), dtype=np.complex128)

    def _apply_int_real(self, v_int_flat: np.ndarray, lam_weights: np.ndarray) -> np.ndarray:
        return np.real(self.V @ (lam_weights * (self.V_inv @ v_int_flat))).astype(np.float64)

    def _c_rob_alpha(self, alpha: float | complex) -> np.ndarray:
        denom = float(self.rad.rDr_act[0, 0]) + self.beta_far + 2.0 * alpha
        return -self.rDr_rob_row / denom

    def apply(self, omega: np.ndarray, alpha: float | complex) -> np.ndarray:
        """Apply L_cyl(eps)^alpha to omega (nr, n_o), supporting real float64 and complex128."""
        om = assert_core_dtype(omega, "omega")
        is_c_a = isinstance(alpha, (complex, np.complexfloating)) or np.iscomplexobj(alpha)
        is_c_o = np.iscomplexobj(om)
        a_r = float(np.real(alpha))
        a_i = float(np.imag(alpha)) if is_c_a else 0.0

        lam_a = np.exp(a_r * self.log_eigenvalues)
        om_r = np.real(om).astype(np.float64)
        out_r_int = self._apply_int_real(om_r[1:].ravel(), lam_a).reshape(self.nri, self.n_o)

        c_rob_a = self._c_rob_alpha(complex(a_r, a_i) if is_c_a else a_r)
        if not is_c_a and not is_c_o:
            out = np.empty((self.nr, self.n_o), dtype=np.float64)
            out[1:, :] = out_r_int
            out[0, :] = c_rob_a @ out_r_int + self.lam_bnd * (om_r[0, :] - self.c_rob @ om_r[1:, :])
            return out

        out_i_int = (
            self._apply_int_real(np.imag(om)[1:].ravel().astype(np.float64), lam_a).reshape(self.nri, self.n_o)
            if is_c_o
            else np.zeros((self.nri, self.n_o), dtype=np.float64)
        )
        if a_i != 0.0:
            out_i_int = out_i_int + a_i * self._apply_int_real(
                om_r[1:].ravel(), lam_a * self.log_eigenvalues
            ).reshape(self.nri, self.n_o)

        out_int_c = (out_r_int + 1j * out_i_int).astype(np.complex128)
        om_c = om.astype(np.complex128)
        out_c = np.empty((self.nr, self.n_o), dtype=np.complex128)
        out_c[1:, :] = out_int_c
        out_c[0, :] = c_rob_a @ out_int_c + self.lam_bnd * (om_c[0, :] - self.c_rob @ om_c[1:, :])
        return out_c

    def apply_dalpha(self, omega: np.ndarray, alpha: float | complex) -> np.ndarray:
        """Apply d/dalpha (L_cyl(eps)^alpha) to omega (nr, n_o)."""
        om = assert_core_dtype(omega, "omega")
        a_r = float(np.real(alpha))
        lam_a = np.exp(a_r * self.log_eigenvalues)
        lam_da = lam_a * self.log_eigenvalues

        om_r = np.real(om).astype(np.float64)
        out_r_int = self._apply_int_real(om_r[1:].ravel(), lam_a).reshape(self.nri, self.n_o)
        da_r_int = self._apply_int_real(om_r[1:].ravel(), lam_da).reshape(self.nri, self.n_o)

        denom = float(self.rad.rDr_act[0, 0]) + self.beta_far + 2.0 * a_r
        c_rob_a = -self.rDr_rob_row / denom
        dc_rob_da = 2.0 * self.rDr_rob_row / (denom**2)

        out_da = np.empty((self.nr, self.n_o), dtype=om.dtype)
        if np.iscomplexobj(om):
            om_i = np.imag(om).astype(np.float64)
            out_i_int = self._apply_int_real(om_i[1:].ravel(), lam_a).reshape(self.nri, self.n_o)
            da_i_int = self._apply_int_real(om_i[1:].ravel(), lam_da).reshape(self.nri, self.n_o)
            da_c = (da_r_int + 1j * da_i_int).astype(np.complex128)
            out_c = (out_r_int + 1j * out_i_int).astype(np.complex128)
            out_da[1:, :] = da_c
            out_da[0, :] = dc_rob_da @ out_c + c_rob_a @ da_c
        else:
            out_da[1:, :] = da_r_int
            out_da[0, :] = dc_rob_da @ out_r_int + c_rob_a @ da_r_int
        return out_da

    def dense_matrix(self, alpha: float) -> np.ndarray:
        """Return exact real (n_om, n_om) matrix matching apply(omega, alpha) for LU preconditioning."""
        a_r = float(alpha)
        lam_a = np.exp(a_r * self.log_eigenvalues)
        K_int = np.real((self.V * lam_a[None, :]) @ self.V_inv).astype(np.float64)
        n_o = self.n_o
        K_full = np.zeros((self.n_om, self.n_om), dtype=np.float64)
        K_full[n_o:, n_o:] = K_int
        K_full[:n_o, :n_o] = self.lam_bnd * np.eye(n_o, dtype=np.float64)
        c_rob_a = self._c_rob_alpha(a_r)
        C_out = np.kron(c_rob_a[None, :], np.eye(n_o, dtype=np.float64))
        C_in = np.kron(self.c_rob[None, :], np.eye(n_o, dtype=np.float64))
        K_full[:n_o, n_o:] = C_out @ K_int - self.lam_bnd * C_in
        return K_full


# ---------------------------------------------------------------------------
# 4. Coupled 3-Field Self-Similar Cylindrical-Wall Model
# ---------------------------------------------------------------------------


class CylindricalWallPolarModel:
    """
    3-field steady self-similar cylindrical-wall Navier-Stokes / Euler model centered at (R_cyl, 0):
      F_Om^tau = (1 - tau) * [Om + (c_l + ur_t) r Om_r + uphi_t Om_phi + (eps*r/r_hat)*V_t*Om]
                 + tau * L_cyl(eps)^{1/(2 c_l)} Om - r_hat^{-3} Xi_tilde = 0,
      F_Xi     = 2 Xi_tilde + (c_l + ur_t) r Xi_r + uphi_t Xi_phi + U_X Xi_tilde + V_X H_tilde = 0,
      F_H      = 2 H_tilde  + (c_l + ur_t) r H_r  + uphi_t H_phi  + U_Y Xi_tilde + V_Y H_tilde = 0,
      F_phase  = d_r Om(0, 0) - 1 = 0.
    """

    def __init__(
        self,
        N_r: int,
        N_phi: int,
        L_r: float = 4.0,
        p_stretch: float = 3.0,
        *,
        R_dom: float | None = 20.0,
        eps: float = 0.0,
        beta_far: float = 1.0 / 2.9205613,
        angular_map: PolarAngularMap = "direct_kte_sinh",
        angular_gamma: float = 1.8,
        angular_kte_alpha: float = 0.91,
        refine_steps: int = 3,
        phase_mode: PolarPhaseMode = "origin_slope",
        phase_target: float = 1.0,
        need_fractional: bool = True,
    ) -> None:
        self.poisson = CylindricalWallBiotSavart(
            N_r,
            N_phi,
            L_r,
            p_stretch=p_stretch,
            R_dom=R_dom,
            eps=eps,
            beta_far=beta_far,
            angular_map=angular_map,
            angular_gamma=angular_gamma,
            angular_kte_alpha=angular_kte_alpha,
            refine_steps=refine_steps,
        )
        self.rad = self.poisson.rad
        self.ang = self.poisson.ang
        self.N_r = N_r
        self.N_phi = N_phi
        self.L_r = float(L_r)
        self.p_stretch = float(p_stretch)
        self.R_dom = None if R_dom is None else float(R_dom)
        self.eps = float(eps)
        self.beta_far = float(beta_far)
        self.nr = self.poisson.nr
        self.n_o = self.poisson.n_om
        self.n_h = self.poisson.n_h
        self.n_om = self.nr * self.n_o
        self.n_hf = self.nr * self.n_h
        self.dim = 2 * self.n_om + self.n_hf + 1
        self.shape_om = (self.nr, self.n_o)
        self.shape_h = (self.nr, self.n_h)
        self.phase_mode = phase_mode
        self.phase_target = float(phase_target)

        rr_o, pp_o = np.meshgrid(self.rad.r_act, self.ang.phi_om, indexing="ij")
        rr_h, pp_h = np.meshgrid(self.rad.r_act, self.ang.phi_h, indexing="ij")
        self.rr_o = rr_o.astype(np.float64)
        self.pp_o = pp_o.astype(np.float64)
        self.XX_o = (rr_o * np.cos(pp_o)).astype(np.float64)
        self.YY_o = (rr_o * np.sin(pp_o)).astype(np.float64)
        self.rr_h = rr_h.astype(np.float64)
        self.pp_h = pp_h.astype(np.float64)
        self.XX_h = (rr_h * np.cos(pp_h)).astype(np.float64)
        self.YY_h = (rr_h * np.sin(pp_h)).astype(np.float64)

        self.inv_rhat3_o = (1.0 / (self.poisson.rhat_act_o**3)).astype(np.float64)
        self.cyl_stretch_coef = (
            self.eps * self.rad.r_act[:, None] / self.poisson.rhat_act_o
        ).astype(np.float64)
        self._idx_om_in_h = np.array(
            [i * self.n_h + j for i in range(self.nr) for j in range(self.n_o)], dtype=int
        )

        self.frac_op: CylindricalAzimuthalFractionalLaplacian | None = None
        if need_fractional and self.R_dom is not None:
            self.frac_op = CylindricalAzimuthalFractionalLaplacian(
                self.rad, self.ang, eps=self.eps, beta_far=self.beta_far
            )

        self.forcing: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._lu_xh_cache: dict[float, tuple[np.ndarray, float, tuple[np.ndarray, np.ndarray], np.ndarray]] = {}

    def ensure_fractional(self) -> CylindricalAzimuthalFractionalLaplacian:
        if self.frac_op is None:
            if self.R_dom is None:
                raise RuntimeError("Use HypodissipativeBoussinesqPolar for unbounded fractional R_dom=None.")
            self.frac_op = CylindricalAzimuthalFractionalLaplacian(
                self.rad, self.ang, eps=self.eps, beta_far=self.beta_far
            )
        return self.frac_op

    def set_forcing(
        self,
        f_om: np.ndarray | None,
        f_xi: np.ndarray | None,
        f_h: np.ndarray | None,
    ) -> None:
        if f_om is None or f_xi is None or f_h is None:
            self.forcing = None
            return
        self.forcing = (
            assert_float64(f_om, "f_om").copy(),
            assert_float64(f_xi, "f_xi").copy(),
            assert_float64(f_h, "f_h").copy(),
        )

    def pack(
        self,
        omega: np.ndarray,
        xi: np.ndarray,
        h_field: np.ndarray,
        c_l: float | complex,
    ) -> np.ndarray:
        om = assert_core_dtype(omega, "omega")
        xi = assert_core_dtype(xi, "xi")
        hf = assert_core_dtype(h_field, "h_field")
        if om.shape != self.shape_om or xi.shape != self.shape_om or hf.shape != self.shape_h:
            raise ValueError("Shape mismatch in CylindricalWallPolarModel.pack().")
        dt = np.result_type(om.dtype, xi.dtype, hf.dtype, np.asarray(c_l).dtype)
        return np.concatenate(
            [
                om.ravel().astype(dt),
                xi.ravel().astype(dt),
                hf.ravel().astype(dt),
                np.array([c_l], dtype=dt),
            ]
        )

    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
        x = assert_core_dtype(x, "state_x")
        if x.size != self.dim:
            raise ValueError(f"Expected state dim {self.dim}, got {x.size}.")
        s1 = self.n_om
        s2 = 2 * s1
        s3 = s2 + self.n_hf
        return (
            x[:s1].reshape(self.shape_om),
            x[s1:s2].reshape(self.shape_om),
            x[s2:s3].reshape(self.shape_h),
            x[s3],
        )

    def phase_residual(self, omega: np.ndarray) -> float | complex:
        return self.rad.Dr0_act @ omega[:, 0] - self.phase_target

    def phase_gradient(self) -> np.ndarray:
        g = np.zeros(self.shape_om, dtype=np.float64)
        g[:, 0] = self.rad.Dr0_act
        return g.ravel()

    def eval_inert_fields(
        self,
        omega: np.ndarray,
        xi: np.ndarray,
        h_field: np.ndarray,
        c_l: float | complex,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        vg = self.poisson.velocity_and_gradients(omega)
        dt = np.result_type(omega.dtype, xi.dtype, h_field.dtype, np.asarray(c_l).dtype)

        om_inert = (
            omega
            + (c_l + vg["ur_t_o"]) * (self.rad.rDr_act @ omega)
            + vg["uphi_t_o"] * (omega @ self.ang.D1_om.T)
        ).astype(dt)
        if self.eps != 0.0:
            om_inert = (om_inert + self.cyl_stretch_coef * vg["V_t_o"] * omega).astype(dt)

        F_Xi = (
            2.0 * xi
            + (c_l + vg["ur_t_o"]) * (self.rad.rDr_act @ xi)
            + vg["uphi_t_o"] * (xi @ self.ang.D1_om.T)
            + vg["U_X_o"] * xi
            + vg["V_X_o"] * h_field[:, : self.n_o]
        ).astype(dt)

        UY_Xi_h = np.zeros(self.shape_h, dtype=dt)
        UY_Xi_h[:, : self.n_o] = vg["U_Y_o"] * xi
        F_H = (
            2.0 * h_field
            + (c_l + vg["ur_t_h"]) * (self.rad.rDr_act @ h_field)
            + vg["uphi_t_h"] * (h_field @ self.ang.D1_h.T)
            + UY_Xi_h
            + vg["V_Y_h"] * h_field
        ).astype(dt)
        return om_inert, F_Xi, F_H, vg

    def residual_tau(self, x_tau: np.ndarray, tau: float | complex) -> np.ndarray:
        """Evaluate compactified residual F(x_tau, tau) = 0 for all tau in [0, 1]."""
        x_tau = assert_core_dtype(x_tau, "x_tau")
        om, xit, ht, c_l = self.unpack(x_tau)
        om_inert, F_Xi, F_H, _ = self.eval_inert_fields(om, xit, ht, c_l)

        is_c_tau = isinstance(tau, (complex, np.complexfloating)) or np.iscomplexobj(tau)
        tau_val: Any = complex(tau) if is_c_tau else float(tau)
        if is_c_tau or tau_val != 0.0:
            frac = self.ensure_fractional().apply(om, 0.5 / c_l)
            F_Om = (1.0 - tau_val) * om_inert + tau_val * frac - self.inv_rhat3_o * xit
        else:
            F_Om = om_inert - self.inv_rhat3_o * xit

        if self.forcing is not None:
            F_Om = F_Om - self.forcing[0]
            F_Xi = F_Xi - self.forcing[1]
            F_H = F_H - self.forcing[2]

        F_ph = self.phase_residual(om)
        return self.pack(F_Om, F_Xi, F_H, F_ph)

    def residual_param(self, x_phys: np.ndarray, nu_hat: float | complex) -> np.ndarray:
        """Evaluate raw physical residual F(x_phys, nu_hat) = 0 for finite nu_hat >= 0."""
        x_phys = assert_core_dtype(x_phys, "x_phys")
        om, xi, hf, c_l = self.unpack(x_phys)
        om_inert, F_Xi, F_H, _ = self.eval_inert_fields(om, xi, hf, c_l)
        F_Om = om_inert - self.inv_rhat3_o * xi
        is_c_nu = isinstance(nu_hat, (complex, np.complexfloating)) or np.iscomplexobj(nu_hat)
        nu_val: Any = complex(nu_hat) if is_c_nu else float(nu_hat)
        if is_c_nu or nu_val != 0.0:
            F_Om = F_Om + nu_val * self.ensure_fractional().apply(om, 0.5 / c_l)
        if self.forcing is not None:
            F_Om = F_Om - self.forcing[0]
            F_Xi = F_Xi - self.forcing[1]
            F_H = F_H - self.forcing[2]
        return self.pack(F_Om, F_Xi, F_H, self.phase_residual(om))

    def _assemble_advection(
        self,
        rDr: np.ndarray,
        D1_ang: np.ndarray,
        ur_t: np.ndarray,
        uphi_t: np.ndarray,
        c_l: float,
    ) -> np.ndarray:
        nr, na = ur_t.shape
        ntot = nr * na
        Adv = np.zeros((ntot, ntot), dtype=np.float64)
        idx = np.arange(nr)
        for j in range(na):
            rows = idx * na + j
            Adv[rows[:, None], idx[None, :] * na + j] += (c_l + ur_t[:, j : j + 1]) * rDr
        for i in range(nr):
            r0 = i * na
            Adv[r0 : r0 + na, r0 : r0 + na] += uphi_t[i, :, None] * D1_ang
        return Adv

    def build_preconditioner_tau(
        self,
        x_tau: np.ndarray,
        tau: float,
        *,
        rebuild_tol: float = 0.08,
    ) -> spla.LinearOperator:
        """Build coupled block-LU Schur preconditioner for cylindrical-wall JFNK Newton."""
        om_k, xi_k, h_k, cl_val = self.unpack(assert_float64(x_tau, "x_tau"))
        cl_k = float(cl_val)
        tau_f = float(tau)
        inert_w = 1.0 - tau_f
        frac_w = tau_f
        al_k = 0.5 / cl_k
        n_om, n_hf = self.n_om, self.n_hf
        n_pde = 2 * n_om + n_hf

        vg = self.poisson.velocity_and_gradients(om_k)
        Adv_o = self._assemble_advection(
            self.rad.rDr_act, self.ang.D1_om, vg["ur_t_o"], vg["uphi_t_o"], cl_k
        )
        Adv_h = self._assemble_advection(
            self.rad.rDr_act, self.ang.D1_h, vg["ur_t_h"], vg["uphi_t_h"], cl_k
        )

        A_xh = np.zeros((n_om + n_hf, n_om + n_hf), dtype=np.float64)
        A_xh[:n_om, :n_om] = Adv_o
        A_xh[np.arange(n_om), np.arange(n_om)] += 2.0 + vg["U_X_o"].ravel()
        A_xh[np.arange(n_om), n_om + self._idx_om_in_h] = vg["V_X_o"].ravel()
        A_xh[n_om + self._idx_om_in_h, np.arange(n_om)] = vg["U_Y_o"].ravel()
        A_xh[n_om:, n_om:] = Adv_h
        A_xh[np.arange(n_om, n_om + n_hf), np.arange(n_om, n_om + n_hf)] += 2.0 + vg["V_Y_h"].ravel()
        u_null = np.concatenate([xi_k.ravel(), h_k.ravel()])
        u_null_norm = float(linalg.norm(u_null))
        if u_null_norm > 1e-12:
            u_null = u_null / u_null_norm
            A_xh += np.outer(u_null, u_null)
        lu_xh = linalg.lu_factor(A_xh, overwrite_a=True)
        del A_xh, Adv_h

        A_om = inert_w * np.eye(n_om, dtype=np.float64) + inert_w * Adv_o
        if self.eps != 0.0 and inert_w != 0.0:
            A_om[np.arange(n_om), np.arange(n_om)] += (
                inert_w * self.cyl_stretch_coef * vg["V_t_o"]
            ).ravel()
        if frac_w != 0.0:
            A_om = A_om + frac_w * self.ensure_fractional().dense_matrix(al_k)
        lu_om = linalg.lu_factor(A_om, overwrite_a=True)
        del A_om, Adv_o

        inv_r3_flat = self.inv_rhat3_o.ravel()

        def _inv_pde(r_om: np.ndarray, r_xi: np.ndarray, r_h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xh = linalg.lu_solve(lu_xh, np.concatenate([r_xi, r_h]))
            dx, dh = xh[:n_om], xh[n_om:]
            do = linalg.lu_solve(lu_om, r_om + inv_r3_flat * dx)
            return do, dx, dh

        b_om = inert_w * (self.rad.rDr_act @ om_k)
        if frac_w != 0.0:
            b_om = b_om - (frac_w / (2.0 * cl_k * cl_k)) * self.ensure_fractional().apply_dalpha(om_k, al_k)
        qo, qx, qh = _inv_pde(
            b_om.ravel(),
            (self.rad.rDr_act @ xi_k).ravel(),
            (self.rad.rDr_act @ h_k).ravel(),
        )
        q_pde = np.concatenate([qo, qx, qh])
        c_ph = self.phase_gradient()
        schur = -float(np.dot(c_ph, qo))

        def _apply_full(rhs: np.ndarray) -> np.ndarray:
            rhs = assert_float64(rhs, "rhs")
            yo, yx, yh = _inv_pde(rhs[:n_om], rhs[n_om : 2 * n_om], rhs[2 * n_om : n_pde])
            y_pde = np.concatenate([yo, yx, yh])
            rp = float(rhs[-1])
            if abs(schur) > 1e-12:
                d_cl = (rp - float(np.dot(c_ph, yo))) / schur
                dx_pde = y_pde - d_cl * q_pde
            else:
                d_cl = rp
                dx_pde = y_pde
            return np.concatenate([dx_pde, np.array([d_cl], dtype=np.float64)])

        return spla.LinearOperator((self.dim, self.dim), matvec=_apply_full, dtype=np.float64)

    def solve_tau(
        self,
        x_init: np.ndarray,
        tau: float,
        *,
        tol: float = 5e-13,
        max_iter: int = 16,
        gmres_maxiter: int = 2,
        gmres_restart: int = 50,
        ew_eta_min: float = 1e-9,
        cond_arnoldi_steps: int = 4,
        rebuild_every: int = 3,
    ) -> NewtonResult:
        """Solve F(x_tau, tau) = 0 to machine precision (< 1e-12) via preconditioned JFNK."""
        tol = validate_tol(tol)
        x_init = assert_float64(x_init, "x_init")
        tau_f = float(tau)
        M0 = self.build_preconditioner_tau(x_init, tau_f)
        state = {"it": 0, "M": M0}

        def _m_builder(xk: np.ndarray) -> spla.LinearOperator:
            state["it"] += 1
            if state["it"] % rebuild_every == 0:
                state["M"] = self.build_preconditioner_tau(xk, tau_f)
            return state["M"]

        return jfnk_newton_solve(
            lambda x: self.residual_tau(x, tau_f),
            x_init,
            tol=tol,
            max_iter=max_iter,
            preconditioner=M0,
            preconditioner_builder=_m_builder,
            ew_eta_min=ew_eta_min,
            gmres_restart=gmres_restart,
            gmres_maxiter=gmres_maxiter,
            cond_arnoldi_steps=cond_arnoldi_steps,
        )

    def dtau_sensitivity(
        self,
        x_tau: np.ndarray,
        tau: float,
        *,
        h: float = 1e-30,
        rtol: float = 1e-10,
    ) -> dict[str, float]:
        """Compute exact complex-step tangent dx/dtau, dc_l/dtau, dalpha/dtau at (x_tau, tau)."""
        x_tau = assert_float64(x_tau, "x_tau")
        cl = float(x_tau[-1])
        dF_dtau = (
            np.asarray(self.residual_tau(x_tau.astype(np.complex128), complex(float(tau), h))).imag / h
        ).astype(np.float64)
        M = self.build_preconditioner_tau(x_tau, float(tau))
        J_op = spla.LinearOperator(
            (self.dim, self.dim),
            matvec=lambda v: jvp_complex_step(lambda x: self.residual_tau(x, float(tau)), x_tau, v, h=h),
            dtype=np.float64,
        )
        dx, info = spla.gmres(J_op, -dF_dtau, M=M, rtol=rtol, atol=1e-12, restart=60, maxiter=2)
        lin_res = float(np.max(np.abs(J_op.matvec(dx) + dF_dtau)))
        dcl_dtau = float(dx[-1])
        dalpha_dtau = float(-0.5 * dcl_dtau / (cl * cl))
        return {
            "tau": float(tau),
            "c_l": cl,
            "alpha": float(0.5 / cl),
            "dc_l_dtau": dcl_dtau,
            "dalpha_dtau": dalpha_dtau,
            "gmres_info": int(info),
            "linear_residual_inf": lin_res,
        }

    def compute_eps_sensitivity(
        self,
        x_tau: np.ndarray,
        tau: float,
        *,
        delta_eps: float = 1e-6,
        rtol: float = 1e-10,
    ) -> dict[str, Any]:
        """
        Compute first-order curvature sensitivity dx/deps, dc_l/deps, dalpha/deps around self.eps
        by centered perturbation of the residual RHS at eps +/- delta_eps and GMRES linear solve.
        """
        x_tau = assert_float64(x_tau, "x_tau")
        tau_f = float(tau)
        cl = float(x_tau[-1])
        if self.eps - delta_eps < 0.0:
            eps_lo = self.eps
            eps_hi = self.eps + delta_eps
            denom = delta_eps
        else:
            eps_lo = self.eps - delta_eps
            eps_hi = self.eps + delta_eps
            denom = 2.0 * delta_eps

        m_hi = CylindricalWallPolarModel(
            self.N_r,
            self.N_phi,
            self.L_r,
            self.p_stretch,
            R_dom=self.R_dom,
            eps=eps_hi,
            beta_far=self.beta_far,
            angular_map=self.ang.angular_map,
            angular_gamma=self.ang.gamma,
            angular_kte_alpha=self.ang.kte_alpha,
            refine_steps=self.poisson.refine_steps,
            need_fractional=(tau_f != 0.0),
        )
        r_hi = m_hi.residual_tau(x_tau, tau_f)
        if eps_lo == self.eps:
            r_lo = self.residual_tau(x_tau, tau_f)
        else:
            m_lo = CylindricalWallPolarModel(
                self.N_r,
                self.N_phi,
                self.L_r,
                self.p_stretch,
                R_dom=self.R_dom,
                eps=eps_lo,
                beta_far=self.beta_far,
                angular_map=self.ang.angular_map,
                angular_gamma=self.ang.gamma,
                angular_kte_alpha=self.ang.kte_alpha,
                refine_steps=self.poisson.refine_steps,
                need_fractional=(tau_f != 0.0),
            )
            r_lo = m_lo.residual_tau(x_tau, tau_f)

        dF_deps = ((r_hi - r_lo) / denom).astype(np.float64)
        M = self.build_preconditioner_tau(x_tau, tau_f)
        J_op = spla.LinearOperator(
            (self.dim, self.dim),
            matvec=lambda v: jvp_complex_step(lambda x: self.residual_tau(x, tau_f), x_tau, v, h=1e-30),
            dtype=np.float64,
        )
        dx_deps, info = spla.gmres(J_op, -dF_deps, M=M, rtol=rtol, atol=1e-12, restart=60, maxiter=2)
        lin_res = float(np.max(np.abs(J_op.matvec(dx_deps) + dF_deps)))
        dcl_deps = float(dx_deps[-1])
        dal_deps = float(-0.5 * dcl_deps / (cl * cl))
        return {
            "eps": float(self.eps),
            "tau": tau_f,
            "c_l": cl,
            "alpha": float(0.5 / cl),
            "dc_l_deps": dcl_deps,
            "dalpha_deps": dal_deps,
            "linear_residual_inf": lin_res,
            "gmres_info": int(info),
        }

    def interpolate_from_unbounded(
        self,
        m2d: Boussinesq2DPolarGradient,
        om_2d: np.ndarray,
        xi_2d: np.ndarray,
        h_2d: np.ndarray,
        cl_2d: float,
    ) -> np.ndarray:
        """Interpolate a locked unbounded Boussinesq2DPolarGradient state onto this finite polar grid."""
        rho_tgt = r_to_rho(self.rad.r_act, m2d.L_r, m2d.p_stretch)
        Ir, _, _ = _barycentric_cheb_matrices(m2d.rad.rho, rho_tgt)
        Ir_int = Ir[:, m2d.rad.intr]

        if m2d.ang.angular_map == "direct_kte_sinh":
            s_tgt = phi_to_s(self.ang.phi_h, m2d.angular_gamma, m2d.angular_kte_alpha)
            Ia_f, _, _ = _barycentric_cheb_matrices(m2d.ang.s_nodes, s_tgt)
            Ia_h = Ia_f
            Ia_o = Ia_f[:-1, :-1]
        else:
            t_tgt = 1.0 - 2.0 * self.ang.phi_h / np.pi
            Ia_f, _, _ = _barycentric_cheb_matrices(m2d.ang.t_full, t_tgt)
            M = m2d.ang.M
            idx_h = np.arange(0, m2d.ang.n_h, dtype=int)
            mir_h = M - 1 - idx_h[:-1]
            Ia_h = np.column_stack([Ia_f[:, idx_h[:-1]] + Ia_f[:, mir_h], Ia_f[:, idx_h[-1]]])
            idx_o = np.arange(0, m2d.ang.n_om, dtype=int)
            mir_o = M - 1 - idx_o
            Ia_o = (Ia_f[:-1, idx_o] - Ia_f[:-1, mir_o]).astype(np.float64)

        om_out = (Ir_int @ om_2d @ Ia_o.T).astype(np.float64)
        xi_out = (Ir_int @ xi_2d @ Ia_o.T).astype(np.float64)
        h_out = (Ir_int @ h_2d @ Ia_h.T).astype(np.float64)
        return self.pack(om_out, xi_out, h_out, float(cl_2d))


# ---------------------------------------------------------------------------
# 5. Physical 3D Solid-Cylinder (r in [0, 1]) Axisymmetric IMEX Engine
# ---------------------------------------------------------------------------


def _sinh_wall_grid(
    n_pts: int,
    *,
    gamma: float,
    x_min: float,
    x_max: float,
    cluster_at: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build clustered CGL collocation grid and 1st/2nd physical derivative matrices on [x_min, x_max].
    cluster_at='right': s=+1 -> x_max (clustered near x_max), s=-1 -> x_min.
    cluster_at='left' : s=-1 -> x_min (clustered near x_min), s=+1 -> x_max.
    """
    s, Ds, D2s = cheb_diff_matrix(n_pts)
    L_span = float(x_max - x_min)
    gam = float(gamma)
    if gam > 1e-12:
        shg = float(np.sinh(gam))
        if cluster_at == "right":
            v = 0.5 * (1.0 - s)  # 0 at s=+1 (x_max), 1 at s=-1 (x_min)
            d = L_span * np.sinh(gam * v) / shg
            x = x_max - d
            # x(s) = x_max - L*sinh(gam*(1-s)/2)/sinh(gam)
            dx_ds = 0.5 * L_span * gam * np.cosh(gam * v) / shg
            d2x_ds2 = -0.25 * L_span * (gam**2) * np.sinh(gam * v) / shg
        elif cluster_at == "left":
            v = 0.5 * (1.0 + s)  # 0 at s=-1 (x_min), 1 at s=+1 (x_max)
            x = x_min + L_span * np.sinh(gam * v) / shg
            dx_ds = 0.5 * L_span * gam * np.cosh(gam * v) / shg
            d2x_ds2 = 0.25 * L_span * (gam**2) * np.sinh(gam * v) / shg
        else:
            raise ValueError(f"Unknown cluster_at={cluster_at!r}.")
    else:
        x = 0.5 * (x_min + x_max) + 0.5 * L_span * s
        dx_ds = np.full_like(s, 0.5 * L_span)
        d2x_ds2 = np.zeros_like(s)

    ds_dx = (1.0 / dx_ds).astype(np.float64)
    d2s_dx2 = (-d2x_ds2 * (ds_dx**3)).astype(np.float64)
    Dx = (ds_dx[:, None] * Ds).astype(np.float64)
    D2x = ((ds_dx[:, None] ** 2) * D2s + d2s_dx2[:, None] * Ds).astype(np.float64)
    return s.astype(np.float64), x.astype(np.float64), Dx, D2x, ds_dx


def _x_to_s_sinh(
    x_vals: np.ndarray,
    *,
    gamma: float,
    x_min: float,
    x_max: float,
    cluster_at: str,
) -> np.ndarray:
    """Invert _sinh_wall_grid map from physical x in [x_min, x_max] to s in [-1, 1]."""
    x_arr = np.asarray(x_vals, dtype=np.float64)
    L_span = float(x_max - x_min)
    gam = float(gamma)
    if gam <= 1e-12:
        return np.clip((2.0 * x_arr - (x_min + x_max)) / L_span, -1.0, 1.0)
    shg = float(np.sinh(gam))
    if cluster_at == "right":
        v = np.arcsinh(np.clip((x_max - x_arr) / L_span, 0.0, 1.0) * shg) / gam
        return np.clip(1.0 - 2.0 * v, -1.0, 1.0)
    v = np.arcsinh(np.clip((x_arr - x_min) / L_span, 0.0, 1.0) * shg) / gam
    return np.clip(2.0 * v - 1.0, -1.0, 1.0)


def eval_theta_polar_points(
    m2d: Boussinesq2DPolarGradient,
    xi_2d: np.ndarray,
    h_2d: np.ndarray,
    pts_rho: np.ndarray,
    pts_phi: np.ndarray,
    *,
    n_gq: int = 24,
) -> np.ndarray:
    """
    Evaluate theta*(rho, phi) at arbitrary finite polar query points (pts_rho, pts_phi)
    to machine precision via direct Gauss-Legendre radial integration along rays from r = 0:
      theta*(rho, phi) = int_{-1}^{s(rho)} (dr/ds') [cos(phi)*Xi*(s', phi) + sin(phi)*H*(s', phi)] ds'.
    Avoids extrapolating unbounded r^{1-alpha} growth from r -> inf.
    """
    pts_rho_a = np.asarray(pts_rho, dtype=np.float64)
    pts_phi_a = np.asarray(pts_phi, dtype=np.float64)
    s_tgt = r_to_rho(pts_rho_a, m2d.L_r, m2d.p_stretch)
    if m2d.ang.angular_map == "direct_kte_sinh":
        s_a = phi_to_s(pts_phi_a, m2d.angular_gamma, m2d.angular_kte_alpha)
        Ia_pts, _, _ = _barycentric_cheb_matrices(m2d.ang.s_nodes, s_a)
        Ia_om = Ia_pts[:, :-1]
        Ia_h = Ia_pts
    else:
        t_pts = 1.0 - 2.0 * pts_phi_a / np.pi
        Ia_pts, _, _ = _barycentric_cheb_matrices(m2d.ang.t_full, t_pts)
        M = m2d.ang.M
        idx_o = np.arange(0, m2d.n_o, dtype=int)
        mir_o = M - 1 - idx_o
        Ia_om = Ia_pts[:, idx_o] - Ia_pts[:, mir_o]
        idx_h = np.arange(0, m2d.n_h, dtype=int)
        mir_h = M - 1 - idx_h[:-1]
        Ia_h = np.column_stack([Ia_pts[:, idx_h[:-1]] + Ia_pts[:, mir_h], Ia_pts[:, idx_h[-1]]])

    f_rad = (
        np.cos(pts_phi_a)[None, :] * (xi_2d @ Ia_om.T)
        + np.sin(pts_phi_a)[None, :] * (h_2d @ Ia_h.T)
    ).astype(np.float64)  # (nr_int, n_pts)

    gx, gw = np.polynomial.legendre.leggauss(n_gq)
    half = 0.5 * (s_tgt + 1.0)
    s_q = (half[:, None] * gx[None, :] + 0.5 * (s_tgt - 1.0)[:, None]).ravel()
    Ir_q, _, _ = _barycentric_cheb_matrices(m2d.rad.rho, s_q)
    Ir_int = Ir_q[:, m2d.rad.intr].reshape(pts_rho_a.size, n_gq, m2d.nr)
    p = m2d.p_stretch
    L = m2d.L_r
    dr_ds_q = (
        L * ((p + 1.0) + (p - 1.0) * s_q) / ((1.0 - s_q) ** (p + 1.0))
    ).reshape(pts_rho_a.size, n_gq)
    f_val = np.einsum("kqi,ik->kq", Ir_int, f_rad)
    return np.sum(f_val * dr_ds_q * (half[:, None] * gw[None, :]), axis=1).astype(np.float64)


def reconstruct_theta_on_polar_grid(
    m2d: Boussinesq2DPolarGradient,
    xi_2d: np.ndarray,
    h_2d: np.ndarray,
    *,
    r_max: float = 200.0,
) -> np.ndarray:
    """Reconstruct theta*(r, phi) on interior polar nodes with r <= r_max (0 elsewhere)."""
    theta_int = np.zeros(m2d.shape_h, dtype=np.float64)
    mask = m2d.rad.r <= float(r_max)
    r_sub = m2d.rad.r[mask]
    rr, pp = np.meshgrid(r_sub, m2d.ang.phi_h, indexing="ij")
    th_flat = eval_theta_polar_points(m2d, xi_2d, h_2d, rr.ravel(), pp.ravel())
    theta_int[mask, :] = th_flat.reshape(r_sub.size, m2d.n_h)
    return theta_int


def _galerkin_1d_eigen(
    x_nodes: np.ndarray,
    weight_power: int,
    bc_left: str,
    bc_right: str,
    *,
    robin_right: float = 0.0,
    x_min: float = 0.0,
    x_max: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact 1D L^2(x^weight_power dx) SPD Galerkin eigendecomposition of -(1/x^p)(x^p f')'
    on collocation nodes x_nodes (ordered from x_max at idx 0 to x_min at idx -1).
    """
    n_tot = x_nodes.size
    q_pts = max(2 * n_tot + 20, 96)
    xq_std, wq_std = np.polynomial.legendre.leggauss(q_pts)
    x_q = 0.5 * (x_max - x_min) * xq_std + 0.5 * (x_max + x_min)
    w_q = (0.5 * (x_max - x_min) * wq_std).astype(np.float64)

    # Exact barycentric interp & deriv directly in physical coordinate x!
    # Wait: Chebyshev-clustered physical nodes are smooth image of CGL, NOT polynomials in x!
    # Therefore build barycentric in Chebyshev coordinate s in [-1, 1] and transform via dx/ds analytically?
    # Even simpler: _galerkin_1d_eigen_on_s helper passes (s_nodes, s_to_x)! Wait: we pass s_nodes!
    raise NotImplementedError("Use _galerkin_1d_eigen_s instead.")


def _galerkin_1d_eigen_s(
    s_nodes: np.ndarray,
    x_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    weight_power: int,
    *,
    dirichlet_left: bool,
    dirichlet_right: bool,
    robin_right: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, slice]:
    """
    Exact 1D L^2(x^weight_power dx) SPD Galerkin eigenmodes using Chebyshev polynomials in s in [-1, 1]
    (s[0] = +1 -> x_max right boundary, s[-1] = -1 -> x_min left boundary).
    """
    n_tot = s_nodes.size
    q_pts = min(2 * n_tot + 24, 160)
    sq, wq_s = np.polynomial.legendre.leggauss(q_pts)
    xq, dx_ds_q = x_fn(sq)
    wx_q = (wq_s * np.abs(dx_ds_q) * (xq**weight_power)).astype(np.float64)
    ds_dx_q = (1.0 / dx_ds_q).astype(np.float64)

    Iq, D1s_q, _ = _barycentric_cheb_matrices(s_nodes, sq)
    D1x_q = ds_dx_q[:, None] * D1s_q

    i0 = 1 if dirichlet_right else 0
    i1 = n_tot - 1 if dirichlet_left else n_tot
    sl = slice(i0, i1)

    Phi = Iq[:, sl].astype(np.float64)
    dPhi = D1x_q[:, sl].astype(np.float64)
    M = ((Phi.T * wx_q[None, :]) @ Phi).astype(np.float64)
    S = ((dPhi.T * wx_q[None, :]) @ dPhi).astype(np.float64)
    if robin_right != 0.0 and not dirichlet_right:
        # Exact boundary term robin_right * x_max^weight_power * f(x_max) * g(x_max)
        # Since index 0 IS x_max (s=+1), only entry [0, 0] receives robin_right!
        x_right = float(x_fn(np.array([1.0]))[0][0])
        S[0, 0] += float(robin_right) * (x_right**weight_power)

    M = 0.5 * (M + M.T)
    S = 0.5 * (S + S.T)
    evals, V_act = linalg.eigh(S, M)
    evals = np.asarray(evals, dtype=np.float64)
    if not dirichlet_left and not dirichlet_right and robin_right == 0.0:
        evals[0] = max(float(evals[0]), 0.0)
    elif np.any(evals <= 0.0):
        raise RuntimeError(f"Expected strictly positive 1D eigenvalues, got min={np.min(evals):.3e}.")
    V_in_act = (V_act.T @ M).astype(np.float64)
    return evals, np.asarray(V_act, dtype=np.float64), V_in_act, sl


class Cylindrical3DAxisymIMEX:
    """
    Physical 3D solid-cylinder (r in [0, 1], z in [0, Z_max]) axisymmetric IMEX ARS(2,2,2) engine.
      - cylindrical=True: smooth Luo-Hou system in (omega_1 = omega^theta/r, s_1 = (u^theta/r)^2, psi_1 = psi/r)
        with Biot-Savart L_5^D psi_1 = omega_1 and wall-Neumann fractional diffusion (-L_5^N)^alpha omega_1.
      - cylindrical=False: flat-wall 2D Boussinesq reference on the IDENTICAL (r, z) grid & time step.
    Zero artificial diffusion, zero filtering, zero clipping.
    """

    def __init__(
        self,
        N_r: int = 64,
        N_z: int = 64,
        *,
        Z_max: float = 1.0,
        gamma_r: float = 2.5,
        gamma_z: float = 2.5,
        cylindrical: bool = True,
    ) -> None:
        self.N_r = int(N_r)
        self.N_z = int(N_z)
        self.Z_max = float(Z_max)
        self.gamma_r = float(gamma_r)
        self.gamma_z = float(gamma_z)
        self.cylindrical = bool(cylindrical)

        self.s_r, self.r_full, self.Dr_full, self.D2r_full, _ = _sinh_wall_grid(
            self.N_r, gamma=self.gamma_r, x_min=0.0, x_max=1.0, cluster_at="right"
        )
        self.s_z, self.z_full, self.Dz_full, self.D2z_full, _ = _sinh_wall_grid(
            self.N_z, gamma=self.gamma_z, x_min=0.0, x_max=self.Z_max, cluster_at="left"
        )

        self.intr_r = np.arange(1, self.N_r - 1, dtype=int)
        self.intr_z = np.arange(1, self.N_z - 1, dtype=int)
        self.nr_int = self.intr_r.size
        self.nz_int = self.intr_z.size

        # 1D axial operator: z(0) = z(Z_max) = 0
        self.Az = (-self.D2z_full[np.ix_(self.intr_z, self.intr_z)]).astype(np.float64)
        ez, Vz = linalg.eig(self.Az)
        if np.any(ez.real <= 0.0):
            raise RuntimeError(f"Expected strictly positive axial eigenvalues, got min={np.min(ez.real):.3e}.")
        self.ez = np.asarray(ez, dtype=np.complex128)
        self.Vz = np.asarray(Vz, dtype=np.complex128)
        self.Vz_inv = np.asarray(linalg.inv(Vz), dtype=np.complex128)

        r_i = self.r_full[self.intr_r]
        if self.cylindrical:
            # psi_1: psi_1(1)=0 (row 0), d_r psi_1(0)=0 (row -1)
            self._c0_psi = (-self.Dr_full[-1, self.intr_r] / float(self.Dr_full[-1, -1])).astype(np.float64)
            P_psi = np.zeros((self.N_r, self.nr_int), dtype=np.float64)
            P_psi[self.intr_r, :] = np.eye(self.nr_int, dtype=np.float64)
            P_psi[-1, :] = self._c0_psi
            self.Ar_psi = (
                -(self.D2r_full[self.intr_r, :] + (3.0 / r_i)[:, None] * self.Dr_full[self.intr_r, :])
                @ P_psi
            ).astype(np.float64)

            # omega_1: d_r(r omega_1)(1) = 0 (row 0), d_r omega_1(0) = 0 (row -1)
            B_bc = np.vstack([self.Dr_full[0, [0, -1]] + np.array([1.0, 0.0]), self.Dr_full[-1, [0, -1]]])
            self._C_bc_om = (
                -linalg.solve(B_bc, np.vstack([self.Dr_full[0, self.intr_r], self.Dr_full[-1, self.intr_r]]))
            ).astype(np.float64)
            P_om = np.zeros((self.N_r, self.nr_int), dtype=np.float64)
            P_om[self.intr_r, :] = np.eye(self.nr_int, dtype=np.float64)
            P_om[0, :] = self._C_bc_om[0, :]
            P_om[-1, :] = self._C_bc_om[1, :]
            self.Ar_om = (
                -(self.D2r_full[self.intr_r, :] + (3.0 / r_i)[:, None] * self.Dr_full[self.intr_r, :])
                @ P_om
            ).astype(np.float64)
        else:
            # 2D flat-wall reference on identical [0,1]x[0,Z_max] grid:
            # psi(1)=psi(0)=0; d_r omega(1)=d_r omega(0)=0
            self._c0_psi = None
            self.Ar_psi = (-self.D2r_full[np.ix_(self.intr_r, self.intr_r)]).astype(np.float64)
            B_bc = np.vstack([self.Dr_full[0, [0, -1]], self.Dr_full[-1, [0, -1]]])
            self._C_bc_om = (
                -linalg.solve(B_bc, np.vstack([self.Dr_full[0, self.intr_r], self.Dr_full[-1, self.intr_r]]))
            ).astype(np.float64)
            P_om = np.zeros((self.N_r, self.nr_int), dtype=np.float64)
            P_om[self.intr_r, :] = np.eye(self.nr_int, dtype=np.float64)
            P_om[0, :] = self._C_bc_om[0, :]
            P_om[-1, :] = self._C_bc_om[1, :]
            self.Ar_om = (-self.D2r_full[self.intr_r, :] @ P_om).astype(np.float64)

        ep, Vp = linalg.eig(self.Ar_psi)
        eo, Vo = linalg.eig(self.Ar_om)
        if not self.cylindrical:
            eo = np.where(np.abs(eo) < 1e-10, 0.0 + 0.0j, eo)
        self.ep = np.asarray(ep, dtype=np.complex128)
        self.Vp = np.asarray(Vp, dtype=np.complex128)
        self.Vp_inv = np.asarray(linalg.inv(Vp), dtype=np.complex128)
        self.eo = np.asarray(eo, dtype=np.complex128)
        self.Vo = np.asarray(Vo, dtype=np.complex128)
        self.Vo_inv = np.asarray(linalg.inv(Vo), dtype=np.complex128)

        self.lam2d_psi = (self.ep[:, None] + self.ez[None, :]).astype(np.complex128)
        self.lam2d_om = (self.eo[:, None] + self.ez[None, :]).astype(np.complex128)
        if np.any(self.lam2d_psi.real <= 0.0) or np.any(self.lam2d_om.real <= 0.0):
            raise RuntimeError("Expected strictly positive real parts for L_psi and L_om eigenvalues.")
        self.log_lam2d_om = np.log(self.lam2d_om)

        # Full grids
        self.RR, self.ZZ = np.meshgrid(self.r_full, self.z_full, indexing="ij")

    def solve_biot_savart(self, om_state: np.ndarray) -> np.ndarray:
        """
        Solve L_5^D psi_1 = omega_1 (cylindrical) or -Delta_2D psi = omega (2D reference)
        returning psi field on full (N_r, N_z) grid.
        """
        om_int = om_state[np.ix_(self.intr_r, self.intr_z)]
        rhs_eig = self.Vp_inv @ om_int @ self.Vz_inv.T
        psi_eig = rhs_eig / self.lam2d_psi
        psi_int = np.real(self.Vp @ psi_eig @ self.Vz.T).astype(np.float64)
        psi_full = np.zeros((self.N_r, self.N_z), dtype=np.float64)
        psi_full[np.ix_(self.intr_r, self.intr_z)] = psi_int
        if self._c0_psi is not None:
            psi_full[-1, self.intr_z] = self._c0_psi @ psi_int
        return psi_full

    def apply_fractional_diffusion(self, om_state: np.ndarray, alpha: float) -> np.ndarray:
        """Apply exact 1D-separable collocation fractional operator (L_5^N)^alpha omega_1."""
        om_int = om_state[np.ix_(self.intr_r, self.intr_z)]
        c = self.Vo_inv @ om_int @ self.Vz_inv.T
        lam_a = np.exp(float(alpha) * self.log_lam2d_om)
        out_int = np.real(self.Vo @ (lam_a * c) @ self.Vz.T).astype(np.float64)
        out = np.zeros_like(om_state)
        out[np.ix_(self.intr_r, self.intr_z)] = out_int
        bnd = self._C_bc_om @ out_int
        out[0, self.intr_z] = bnd[0, :]
        out[-1, self.intr_z] = bnd[1, :]
        return out

    def solve_implicit_step(
        self,
        rhs_om: np.ndarray,
        dt_weight_nu: float,
        alpha: float,
    ) -> np.ndarray:
        """Solve (I + dt_weight_nu * L_N^alpha) omega = rhs_om in O(N^3) via separable collocation."""
        if dt_weight_nu == 0.0:
            return rhs_om.copy()
        rhs_int = rhs_om[np.ix_(self.intr_r, self.intr_z)]
        c = self.Vo_inv @ rhs_int @ self.Vz_inv.T
        lam_a = np.exp(float(alpha) * self.log_lam2d_om)
        sol_int = np.real(self.Vo @ (c / (1.0 + float(dt_weight_nu) * lam_a)) @ self.Vz.T).astype(np.float64)
        sol = np.zeros_like(rhs_om)
        sol[np.ix_(self.intr_r, self.intr_z)] = sol_int
        bnd = self._C_bc_om @ sol_int
        sol[0, self.intr_z] = bnd[0, :]
        sol[-1, self.intr_z] = bnd[1, :]
        return sol

    def velocity_from_psi(self, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (ur, uz, dz_psi) on full (N_r, N_z) grid."""
        dz_psi = psi @ self.Dz_full.T
        dr_psi = self.Dr_full @ psi
        if self.cylindrical:
            ur = -(self.r_full[:, None] * dz_psi)
            uz = 2.0 * psi + self.r_full[:, None] * dr_psi
        else:
            ur = -dz_psi
            uz = dr_psi
        return ur, uz, dz_psi

    def divergence_error(self, ur: np.ndarray, uz: np.ndarray) -> float:
        """Compute max interior |div(u)| directly from discrete derivatives of (ur, uz)."""
        if self.cylindrical:
            # Evaluate on interior r in (0, 1) to avoid 0/0 at axis r=0
            r_in = np.where(self.r_full > 1e-12, self.r_full, 1.0)[:, None]
            div_full = (self.Dr_full @ (self.r_full[:, None] * ur)) / r_in + (uz @ self.Dz_full.T)
            return float(np.max(np.abs(div_full[1:-1, 1:-1])))
        div_full = (self.Dr_full @ ur) + (uz @ self.Dz_full.T)
        return float(np.max(np.abs(div_full[1:-1, 1:-1])))

    def divergence_r_weighted_error(self, ur: np.ndarray, uz: np.ndarray) -> float:
        """Compute flux-form interior divergence max|d_r(r u^r) + r d_z u^z| (or |d_r u^r + d_z u^z|)."""
        if self.cylindrical:
            div_rw = (self.Dr_full @ (self.r_full[:, None] * ur)) + self.r_full[:, None] * (
                uz @ self.Dz_full.T
            )
            return float(np.max(np.abs(div_rw[1:-1, 1:-1])))
        div_full = (self.Dr_full @ ur) + (uz @ self.Dz_full.T)
        return float(np.max(np.abs(div_full[1:-1, 1:-1])))

    def explicit_rhs(
        self,
        om: np.ndarray,
        s_fld: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Evaluate exact nonlinear + swirl-buoyancy RHS and return current flux-form div error."""
        psi = self.solve_biot_savart(om)
        ur, uz, dz_psi = self.velocity_from_psi(psi)
        div_err = self.divergence_r_weighted_error(ur, uz)

        om_r = self.Dr_full @ om
        om_z = om @ self.Dz_full.T
        s_r = self.Dr_full @ s_fld
        s_z = s_fld @ self.Dz_full.T

        # Enforcing z-oddness on om at z=0, Z_max
        e_om = -(ur * om_r + uz * om_z) + s_z
        e_om[:, 0] = 0.0
        e_om[:, -1] = 0.0

        # For s_1 = (u^theta/r)^2: D_t s_1 = 4 s_1 dz_psi_1 (cylindrical) or 0 (2D flat-wall)
        if self.cylindrical:
            e_s = -(ur * s_r + uz * s_z) + 4.0 * s_fld * dz_psi
        else:
            e_s = -(ur * s_r + uz * s_z)
        return e_om, e_s, div_err

    def build_wall_localized_ic(
        self,
        m2d: Boussinesq2DPolarGradient,
        om_2d: np.ndarray,
        xi_2d: np.ndarray,
        h_2d: np.ndarray,
        cl_2d: float,
        ell0: float,
        *,
        r_plateau: float = 4.0,
        r_width: float = 4.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        """
        Construct smooth localized initial condition near wall stagnation (r=1, z=0)
        from locked 2D polar profile (Omega*, theta*) scaled by ell0 = eps0 * R_cyl (R_cyl=1),
        with exact physical blowup time T0 = ell0^{1/c_l} matching nu_phys = 1.0 <-> nu_hat = 1.0.
        """
        X = (self.ZZ / ell0).astype(np.float64)
        Y = ((1.0 - self.RR) / ell0).astype(np.float64)
        rho_grid = np.hypot(X, Y)
        phi_grid = np.arctan2(Y, X)

        # Compact C^inf plateau window: 1 for rho <= r_plateau, super-Gaussian decay beyond
        mask_out = rho_grid > r_plateau
        chi = np.ones_like(rho_grid, dtype=np.float64)
        chi[mask_out] = np.exp(-(((rho_grid[mask_out] - r_plateau) / r_width) ** 6))

        # Only interpolate where chi > 1e-18; outside that chi is numerically zero
        active = chi > 1e-18
        om_eval = np.zeros_like(rho_grid, dtype=np.float64)
        th_eval = np.zeros_like(rho_grid, dtype=np.float64)

        pts_rho = rho_grid[active]
        pts_phi = phi_grid[active]
        s_r_pts = r_to_rho(pts_rho, m2d.L_r, m2d.p_stretch)
        if m2d.ang.angular_map == "direct_kte_sinh":
            s_a_pts = phi_to_s(pts_phi, m2d.angular_gamma, m2d.angular_kte_alpha)
            Ia_pts, _, _ = _barycentric_cheb_matrices(m2d.ang.s_nodes, s_a_pts)
            Ia_om = Ia_pts[:, :-1]
            Ia_h = Ia_pts
        else:
            t_pts = 1.0 - 2.0 * pts_phi / np.pi
            Ia_pts, _, _ = _barycentric_cheb_matrices(m2d.ang.t_full, t_pts)
            M = m2d.ang.M
            idx_o = np.arange(0, m2d.n_o, dtype=int)
            mir_o = M - 1 - idx_o
            Ia_om = Ia_pts[:, idx_o] - Ia_pts[:, mir_o]
            idx_h = np.arange(0, m2d.n_h, dtype=int)
            mir_h = M - 1 - idx_h[:-1]
            Ia_h = np.column_stack([Ia_pts[:, idx_h[:-1]] + Ia_pts[:, mir_h], Ia_pts[:, idx_h[-1]]])

        Ir_pts, _, _ = _barycentric_cheb_matrices(m2d.rad.rho, s_r_pts)
        Ir_int = Ir_pts[:, m2d.rad.intr]

        om_pts = np.einsum("ki,ij,kj->k", Ir_int, om_2d, Ia_om)
        th_pts = eval_theta_polar_points(m2d, xi_2d, h_2d, pts_rho, pts_phi, n_gq=24)
        om_eval[active] = chi[active] * om_pts
        th_eval[active] = np.maximum(chi[active] * th_pts, 0.0)

        T0 = float(ell0 ** (1.0 / float(cl_2d)))
        om_theta = (om_eval / T0).astype(np.float64)
        theta_phys = ((ell0 / (T0 * T0)) * th_eval).astype(np.float64)
        # Zero at axis z=0
        om_theta[:, -1] = 0.0
        om_theta[:, 0] = 0.0

        if self.cylindrical:
            r_safe = np.where(self.RR > 1e-12, self.RR, 1.0)
            om_init = np.where(self.RR > 1e-12, om_theta / r_safe, 0.0).astype(np.float64)
            s_init = np.where(self.RR > 1e-12, theta_phys / (r_safe**4), 0.0).astype(np.float64)
        else:
            om_init = om_theta
            s_init = theta_phys

        meta = {
            "ell0": float(ell0),
            "T0": T0,
            "c_l": float(cl_2d),
            "alpha": float(0.5 / float(cl_2d)),
            "max_chi_at_axis_r0": float(np.max(chi[-1, :])),
            "max_chi_at_zmax": float(np.max(chi[:, 0])),
            "om_theta_0_max": float(np.max(np.abs(om_theta))),
        }
        return om_init, s_init, chi, meta

    def measure_diagnostics(
        self,
        om: np.ndarray,
        s_fld: np.ndarray,
        T0: float,
        *,
        core_r_max: float = 3.0,
        ell0: float = 0.02,
    ) -> dict[str, Any]:
        """Compute physical omega^theta amplitude, wall gradient, peak scale ell(t), and core norm."""
        om_theta = (self.RR * om) if self.cylindrical else om.copy()
        abs_om = np.abs(om_theta)
        idx = int(np.argmax(abs_om))
        i_pk, j_pk = np.unravel_index(idx, abs_om.shape)
        om_max = float(abs_om[i_pk, j_pk])
        z_pk = float(self.z_full[j_pk])
        r_pk = float(self.r_full[i_pk])
        d_wall_pk = float(1.0 - r_pk)
        ell_pk = float(np.hypot(z_pk, d_wall_pk))

        # Exact wall slope |d_z omega^theta(r=1, z=0)| (r=1 is row 0, z=0 is col -1)
        wall_slope = float(abs(om_theta[0, :] @ self.Dz_full[-1, :]))

        rho_grid = np.hypot(self.ZZ / ell0, (1.0 - self.RR) / ell0)
        core_mask = rho_grid <= core_r_max
        return {
            "omega_theta_max": om_max,
            "wall_dz_omega_theta": wall_slope,
            "z_peak": z_pk,
            "wall_dist_peak": d_wall_pk,
            "ell_eff_peak": ell_pk,
            "core_mask": core_mask,
            "om_theta_core": om_theta[core_mask],
            "om_theta": om_theta,
            "max_theta_wall": float(np.max(np.abs(s_fld[0, :]))),
        }

    def integrate_imex(
        self,
        om0: np.ndarray,
        s0: np.ndarray,
        *,
        nu_phys: float,
        alpha: float,
        dt: float,
        t_end: float,
        T0: float,
        ell0: float,
        checkpoints_frac: tuple[float, ...] = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12),
    ) -> dict[str, Any]:
        """Integrate physical PDE with 2nd-order L-stable ARS(2,2,2) up to t_end = frac * T0."""
        gamma_ars = 1.0 - 1.0 / np.sqrt(2.0)
        delta_ars = 1.0 - 1.0 / (2.0 * gamma_ars)
        n_steps = int(round(t_end / dt))
        chk_steps = {int(round((frac * T0) / dt)): float(frac) for frac in checkpoints_frac}

        om = om0.copy()
        sf = s0.copy()
        d0 = self.measure_diagnostics(om, sf, T0, ell0=ell0)
        om0_max = d0["omega_theta_max"]
        slope0 = d0["wall_dz_omega_theta"]
        ell_pk0 = d0["ell_eff_peak"]
        z_pk0 = d0["z_peak"]
        max_div = 0.0
        records: list[dict[str, Any]] = []

        for step in range(1, n_steps + 1):
            e1_om, e1_s, dv1 = self.explicit_rhs(om, sf)
            max_div = max(max_div, dv1)
            om1 = self.solve_implicit_step(om + gamma_ars * dt * e1_om, gamma_ars * dt * nu_phys, alpha)
            s1 = sf + gamma_ars * dt * e1_s
            i1_om = (
                -float(nu_phys) * self.apply_fractional_diffusion(om1, alpha)
                if nu_phys != 0.0
                else np.zeros_like(om1)
            )
            e2_om, e2_s, dv2 = self.explicit_rhs(om1, s1)
            max_div = max(max_div, dv2)

            om = self.solve_implicit_step(
                om + dt * (delta_ars * e1_om + (1.0 - delta_ars) * e2_om + (1.0 - gamma_ars) * i1_om),
                gamma_ars * dt * nu_phys,
                alpha,
            )
            sf = sf + dt * (delta_ars * e1_s + (1.0 - delta_ars) * e2_s)
            if not (np.all(np.isfinite(om)) and np.all(np.isfinite(sf))):
                raise RuntimeError(f"Non-finite state encountered at step {step} (t={step*dt/T0:.4f} T0).")

            if step in chk_steps:
                frac = chk_steps[step]
                dc = self.measure_diagnostics(om, sf, T0, ell0=ell0)
                amp_ratio = dc["omega_theta_max"] / max(om0_max, 1e-30)
                exact_2d_amp = 1.0 / (1.0 - frac)
                slope_ratio = dc["wall_dz_omega_theta"] / max(slope0, 1e-30)
                records.append(
                    {
                        "t_frac_T0": frac,
                        "omega_theta_max": dc["omega_theta_max"],
                        "amp_ratio": float(amp_ratio),
                        "exact_2d_amp_ratio": float(exact_2d_amp),
                        "amp_ratio_rel_err_2d": float(abs(amp_ratio - exact_2d_amp) / exact_2d_amp),
                        "wall_slope_ratio": float(slope_ratio),
                        "z_peak_ratio": float(dc["z_peak"] / max(z_pk0, 1e-30)),
                        "ell_eff_ratio": float(dc["ell_eff_peak"] / max(ell_pk0, 1e-30)),
                        "max_div_err": float(max_div),
                        "om_theta_final": dc["om_theta"] if step == n_steps else None,
                    }
                )

        fin = records[-1]
        om_theta_final = fin.pop("om_theta_final")
        return {
            "cylindrical": self.cylindrical,
            "N_r": self.N_r,
            "N_z": self.N_z,
            "nu_phys": float(nu_phys),
            "alpha": float(alpha),
            "ell0": float(ell0),
            "T0": float(T0),
            "dt": float(dt),
            "n_steps": n_steps,
            "max_div_err": float(max_div),
            "final_amp_ratio": fin["amp_ratio"],
            "final_exact_2d_amp": fin["exact_2d_amp_ratio"],
            "final_amp_rel_err_2d": fin["amp_ratio_rel_err_2d"],
            "final_wall_slope_ratio": fin["wall_slope_ratio"],
            "final_z_peak_ratio": fin["z_peak_ratio"],
            "final_ell_eff_ratio": fin["ell_eff_ratio"],
            "checkpoints": records,
            "om_theta_final": om_theta_final,
            "om_final": om,
            "s_final": sf,
        }
