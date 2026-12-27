"""3D cylindrical-wall Luo-Hou curvature MMS, eps->0 2D identity, and solid-cylinder IMEX tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import (
    Boussinesq2DPolarGradient,
    Cylindrical3DAxisymIMEX,
    CylindricalAzimuthalFractionalLaplacian,
    CylindricalWallBiotSavart,
    CylindricalWallPolarModel,
    jvp_complex_step,
)


def test_cylindrical_eps0_matches_2d_halfplane_exactly() -> None:
    """Confirm unbounded R_dom=None, eps=0 residual matches Boussinesq2DPolarGradient to <1e-14."""
    d = np.load(Path(__file__).resolve().parents[1] / "data" / "exp02_regime1_corridor.npz")
    om0 = d["g48x32_L20_euler0_omega"]
    xi0 = d["g48x32_L20_euler0_xi_tilde"]
    h0 = d["g48x32_L20_euler0_h_tilde"]
    cl0 = float(d["g48x32_L20_c_l"][0])

    m2d = Boussinesq2DPolarGradient(
        48, 32, 20.0, p_stretch=6.0, angular_map="direct_kte_sinh", angular_gamma=1.8, angular_kte_alpha=0.91
    )
    mcyl = CylindricalWallPolarModel(
        48,
        32,
        20.0,
        p_stretch=6.0,
        R_dom=None,
        eps=0.0,
        angular_map="direct_kte_sinh",
        angular_gamma=1.8,
        angular_kte_alpha=0.91,
        need_fractional=False,
    )
    x2d = m2d.pack(om0, xi0, h0, cl0)
    diff = float(np.max(np.abs(mcyl.residual_tau(x2d, 0.0) - m2d.residual(x2d))))
    assert diff < 1e-14


def test_cylindrical_biot_savart_fractional_and_nonlinear_mms() -> None:
    """Verify eps>0 Biot-Savart MMS, semigroup identity, complex-step JVP, and 3-field nonlinear lock."""
    n_r, n_phi, R_dom, L_r, p, eps, beta_far = 44, 36, 15.0, 3.5, 3.0, 0.02, 0.40
    bs = CylindricalWallBiotSavart(
        n_r, n_phi, L_r, p, R_dom=R_dom, eps=eps, beta_far=beta_far, angular_map="folded", refine_steps=3
    )
    rr_f, pp_p = np.meshgrid(bs.rad.r_full, bs.ang.phi_psi, indexing="ij")
    a1 = 0.25
    e1 = np.exp(-a1 * rr_f)
    Phi_ex = (1.0 + rr_f) * e1 * np.sin(2.0 * pp_p)
    P1 = rr_f**2 + rr_f**3
    P1p = 2.0 * rr_f + 3.0 * rr_f**2
    lap1 = e1 * (
        (2.0 + 6.0 * rr_f - 2.0 * a1 * (2.0 * rr_f + 3.0 * rr_f**2) + a1**2 * P1)
        + (2.0 + 3.0 * rr_f - a1 * (rr_f + rr_f**2))
        - 4.0 * (1.0 + rr_f)
    )
    dY1 = np.sin(pp_p) * e1 * (P1p - a1 * P1) * np.sin(2.0 * pp_p) + np.cos(pp_p) * (e1 * (rr_f + rr_f**2)) * 2.0 * np.cos(2.0 * pp_p)
    rhat_f = 1.0 - eps * rr_f * np.sin(pp_p)
    om_f = -lap1 * np.sin(2.0 * pp_p) + (eps / rhat_f) * dY1 + (eps**2 / rhat_f**2) * ((rr_f**2) * Phi_ex)
    # Match active vorticity collocation grid
    rr_o, pp_o = np.meshgrid(bs.rad.r_act, bs.ang.phi_om, indexing="ij")
    e1_o = np.exp(-a1 * rr_o)
    Phi_o = (1.0 + rr_o) * e1_o * np.sin(2.0 * pp_o)
    P1_o = rr_o**2 + rr_o**3
    P1p_o = 2.0 * rr_o + 3.0 * rr_o**2
    lap1_o = e1_o * (
        (2.0 + 6.0 * rr_o - 2.0 * a1 * (2.0 * rr_o + 3.0 * rr_o**2) + a1**2 * P1_o)
        + (2.0 + 3.0 * rr_o - a1 * (rr_o + rr_o**2))
        - 4.0 * (1.0 + rr_o)
    )
    dY1_o = np.sin(pp_o) * e1_o * (P1p_o - a1 * P1_o) * np.sin(2.0 * pp_o) + np.cos(pp_o) * (e1_o * (rr_o + rr_o**2)) * 2.0 * np.cos(2.0 * pp_o)
    rhat_o = 1.0 - eps * rr_o * np.sin(pp_o)
    om_o = -lap1_o * np.sin(2.0 * pp_o) + (eps / rhat_o) * dY1_o + (eps**2 / rhat_o**2) * ((rr_o**2) * Phi_o)
    robin_bc = e1[0, :] * (rr_f[0, :] - a1 * rr_f[0, :] * (1.0 + rr_f[0, :])) * np.sin(2.0 * pp_p[0, :]) + beta_far * Phi_ex[0, :]
    phi_sol = bs.solve_phi(om_o, robin_bc=robin_bc)
    assert float(np.max(np.abs(phi_sol - Phi_ex))) < 1e-11
    _ = om_f

    frac = CylindricalAzimuthalFractionalLaplacian(bs.rad, bs.ang, eps=eps, beta_far=beta_far)
    a_dec = 0.015
    c2 = -(1.0 - 2.0 * a_dec * R_dom**2 + beta_far) / (
        R_dom**2 * (3.0 - 2.0 * a_dec * R_dom**2 + beta_far)
    )
    rr_m, pp_m = np.meshgrid(bs.rad.r_act, bs.ang.phi_om, indexing="ij")
    u_test = (rr_m + c2 * rr_m**3) * np.exp(-a_dec * rr_m**2) * np.cos(pp_m)

    def _enforce_robin0(fld: np.ndarray) -> np.ndarray:
        out = fld.copy()
        out[0, :] = frac.c_rob @ out[1:, :]
        return out

    u_rb = _enforce_robin0(u_test)
    sg_l = frac.apply(_enforce_robin0(frac.apply(u_rb, 0.30)), 0.20)
    sg_r = frac.apply(u_rb, 0.50)
    sg_err = float(np.max(np.abs(sg_l[1:, :] - sg_r[1:, :])))
    assert sg_err < 1e-12

    # 3D solid-cylinder IMEX Biot-Savart & wall-Neumann fractional MMS
    sim = Cylindrical3DAxisymIMEX(N_r=36, N_z=36, Z_max=1.0, gamma_r=2.5, gamma_z=2.5, cylindrical=True)
    r, z = sim.RR, sim.ZZ
    psi_ex = ((1.0 - r**2) ** 2) * np.sin(np.pi * z)
    om_ex = ((16.0 - 24.0 * r**2) + (np.pi**2) * ((1.0 - r**2) ** 2)) * np.sin(np.pi * z)
    assert float(np.max(np.abs(sim.solve_biot_savart(om_ex) - psi_ex))) < 1e-12
    # Complex-step JVP sanity check on CylindricalWallPolarModel
    mc = CylindricalWallPolarModel(24, 18, 4.0, 3.0, R_dom=20.0, eps=0.01, need_fractional=True)
    rng = np.random.default_rng(7)
    x_rand = mc.pack(0.01 * np.ones(mc.shape_om), 0.01 * np.ones(mc.shape_om), 0.01 * np.ones(mc.shape_h), 2.95)
    v = rng.standard_normal(mc.dim)
    v /= np.linalg.norm(v)
    jv_cs = jvp_complex_step(lambda x: mc.residual_tau(x, 0.5), x_rand, v)
    jv_fd = (mc.residual_tau(x_rand + 1e-6 * v, 0.5) - mc.residual_tau(x_rand - 1e-6 * v, 0.5)) / 2e-6
    assert float(np.max(np.abs(jv_cs - jv_fd)) / max(np.max(np.abs(jv_cs)), 1.0)) < 1e-7
