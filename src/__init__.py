"""Numerical continuation, fractional operators, and validated bounds for hypodissipative fluid singularities."""

from .axisym_3d_cylinder import (
    Cylindrical3DAxisymIMEX,
    CylindricalAzimuthalFractionalLaplacian,
    CylindricalWallBiotSavart,
    CylindricalWallPolarModel,
    FinitePolarRadialOps,
    build_finite_polar_radial_ops,
    eval_theta_polar_points,
)
from .axisym_3d_freespace import (
    AxisymNSRescaling,
    IMEXDynamicRescalingIntegrator,
    SelfSimilarAxisymProblem,
)
from .boussinesq_2d_graded import (
    GradedFullHypodissipativeBoussinesqPolar,
    GradedPolarFractionalLaplacian,
    GradedPolarHalfPlanePoissonSolver,
)
from .boussinesq_2d_polar import (
    Boussinesq2DPolarGradient,
    CorridorContinuationPoint,
    FullHypodissipativeBoussinesqPolar,
    HypodissipativeBoussinesqPolar,
    PolarHalfPlanePoissonSolver,
)
from .continuation_fgmres import (
    STRICT_RESIDUAL_TOL,
    ContinuationPoint,
    DeflatedNewtonResult,
    NewtonResult,
    SpectrumResult,
    complex_step_jacobian,
    damped_newton_solve,
    deflated_jfnk_newton_solve,
    fgmres_solve,
    fgmres_solve_general,
    jfnk_leading_spectrum,
    jfnk_newton_solve,
    jfnk_pseudo_arclength_continue,
    jvp_complex_step,
    pseudo_arclength_continue,
    validate_tol,
)
from .fractional_operators import (
    FourierSine1DReference,
    FractionalLaplacian1DRational,
    FractionalLaplacian5D,
    HankelFourier5DReference,
    HypodissipativeGCLMSolver,
    PolarAngularEigenBasis,
    PolarFractionalLaplacian,
    build_polar_angular_eigenbasis,
    eval_radial_balakrishnan_matrix,
)
from .io_provenance import get_code_provenance, save_run_artifacts
from .spectral_maps import (
    Axisymmetric5DPoissonSolver,
    FoldedChebOps,
    OffgridChebEval,
    PolarAngularMap,
    PolarAngularOps,
    PolarPhaseMode,
    PolarRadialOps,
    RationalHilbertBasis,
    assert_core_dtype,
    assert_float64,
    build_folded_cheb_ops,
    build_graded_angular_ops,
    build_polar_angular_ops,
    build_polar_radial_ops,
    cheb_diff_matrix,
    clenshaw_curtis_weights,
    folded_quadrature_weights,
    mapped_folded_ops,
    r_to_rho,
)
from .weighted_cap_2d import (
    PolarLinearizedOperator,
    WeightedPolarLinearizedOperator,
    WeightedStokesLinearizedOperator,
    analyze_regime2a_wall_and_interior,
    build_radial_weight_vector,
    certify_alpha_inv_mpmath,
    certify_boussinesq_constants_arb,
    certify_two_inverse_arb,
    compute_cap_budget,
    compute_direct_Y0,
    compute_direct_Z2,
    compute_pseudospectrum_grid,
    compute_semigroup_and_kreiss_bounds,
    compute_two_inverse_budget,
    estimate_nonlinear_lipschitz,
    eval_radial_weight,
    solve_Lw_inv,
)
