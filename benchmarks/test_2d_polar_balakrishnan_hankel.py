"""2D polar Schur Poisson and Balakrishnan (-Delta)^alpha vs Bessel-J_n Hankel benchmarks."""

from __future__ import annotations

import numpy as np
from scipy import special

from src import (
    Boussinesq2DPolarGradient,
    GradedPolarFractionalLaplacian,
    PolarFractionalLaplacian,
    build_graded_angular_ops,
    build_polar_angular_ops,
    build_polar_radial_ops,
)

_X_GL32, _W_GL32 = np.polynomial.legendre.leggauss(32)


def _hankel_gauss_ref(r_eval: np.ndarray, n: int, alpha: float) -> np.ndarray:
    """Independent Gauss-Legendre Hankel transform of f_n(r) = r^n exp(-r^2)."""
    x = np.asarray(r_eval, dtype=np.float64)
    out = np.zeros_like(x, dtype=np.float64)
    k_panels = np.linspace(0.0, 28.0, 57)
    for i, r in enumerate(x):
        acc = 0.0
        for p in range(k_panels.size - 1):
            a, b = k_panels[p], k_panels[p + 1]
            k = 0.5 * (b - a) * _X_GL32 + 0.5 * (b + a)
            dk = 0.5 * (b - a) * _W_GL32
            fhat = (k**n) / (2.0 ** (n + 1)) * np.exp(-0.25 * k * k)
            integrand = (k ** (2.0 * alpha + 1.0)) * fhat * special.jv(n, k * r)
            acc += float(np.dot(dk, integrand))
        out[i] = acc
    return out


def test_2d_polar_schur_poisson_mms() -> None:
    """Verify PolarHalfPlanePoissonSolver achieves near machine precision on smooth odd-parity field."""
    model = Boussinesq2DPolarGradient(
        48, 36, 3.0, p_stretch=1.0, angular_map="direct_kte_sinh", angular_gamma=1.8, angular_kte_alpha=0.91
    )
    rr, pp = model.rr_o, model.pp_o
    f_r = (rr**2) * np.exp(-0.5 * rr**2)
    fp = (2.0 * rr - rr**3) * np.exp(-0.5 * rr**2)
    fpp = (2.0 - 5.0 * rr**2 + rr**4) * np.exp(-0.5 * rr**2)
    om_ex = -(fpp + fp / rr - 4.0 * f_r / (rr**2)) * np.sin(2.0 * pp)
    vg = model.poisson.velocity_and_gradients(om_ex)
    div_err = model.poisson.divergence_check(vg)
    uy_vx_err = float(np.max(np.abs(vg["U_Y_o"] - vg["V_X_o"] - om_ex)))
    curl_err = model.poisson.vorticity_gradient_check(vg, om_ex)
    assert div_err < 1e-12
    assert uy_vx_err < 1e-14
    assert curl_err < 1e-4


def test_2d_polar_balakrishnan_vs_hankel_and_graded_map() -> None:
    """Validate row-scaled Balakrishnan (-Delta_N)^alpha and graded beta=2 operator against Bessel J_1/J_2 Hankel."""
    rad = build_polar_radial_ops(48, 3.0, p_stretch=1.0)
    ang = build_polar_angular_ops(32, angular_map="direct_kte_sinh", gamma=1.8, kte_alpha=0.91)
    frac_n = PolarFractionalLaplacian(rad, ang, bc_wall="neumann", x_parity="odd")
    frac_d = PolarFractionalLaplacian(rad, ang, bc_wall="dirichlet", x_parity="odd")

    rr_o, pp_o = np.meshgrid(rad.r, ang.phi_om, indexing="ij")
    f1 = rr_o * np.exp(-(rr_o**2)) * np.cos(pp_o)
    mask = rad.r <= 12.0
    for alpha in (0.15, 0.25):
        num = frac_n.apply(f1, alpha)
        ref = _hankel_gauss_ref(rad.r[mask], n=1, alpha=alpha)[:, None] * np.cos(ang.phi_om)[None, :]
        err = float(np.max(np.abs(num[mask, :] - ref)))
        assert err < 1e-8, f"Wall-Neumann Balakrishnan mismatch at alpha={alpha}: {err:.3e}"

    f2 = (rr_o**2) * np.exp(-(rr_o**2)) * np.sin(2.0 * pp_o)
    num_d = frac_d.apply(f2, 0.20)
    ref_d = _hankel_gauss_ref(rad.r[mask], n=2, alpha=0.20)[:, None] * np.sin(2.0 * ang.phi_om)[None, :]
    assert float(np.max(np.abs(num_d[mask, :] - ref_d))) < 1e-7

    # Graded angular map beta=2.0 check on wall-Neumann mode
    ang_g = build_graded_angular_ops(32, beta=2.0)
    frac_g = GradedPolarFractionalLaplacian(rad, ang_g, beta=2.0, bc_wall="neumann", x_parity="odd")
    rr_g, pp_g = np.meshgrid(rad.r, ang_g.phi_om, indexing="ij")
    fg = rr_g * np.exp(-(rr_g**2)) * np.cos(pp_g)
    ref_g = _hankel_gauss_ref(rad.r[mask], n=1, alpha=0.20)[:, None] * np.cos(ang_g.phi_om)[None, :]
    assert float(np.max(np.abs(frac_g.apply(fg, 0.20)[mask, :] - ref_g))) < 1e-8
