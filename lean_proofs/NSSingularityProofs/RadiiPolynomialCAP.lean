/-
Copyright (c) 2026 Navier-Stokes Singularity Research.
Formal Complete Lean 4 Proofs (Radii-Polynomial / Newton-Kantorovich CAP):
  4. `radii_polynomial_contraction` (abstract theorem over any `OrderedField K`)
  5. `discrete_cap_80x56_contraction` (concrete `(80, 56)` 2D Boussinesq `sqrt(n_pde)`-corrected discrete CAP)
  6. `bulk_nk_two_inv_80x56_contraction` (concrete `(80, 56)` bulk two-inverse Kantorovich CAP)
-/
import NSSingularityProofs.OrderedField

namespace NSSingularityProofs

open OrderedField

section RadiiPolynomialCAP

variable {K : Type} [OrderedField K]

private theorem two_pos : (0 : K) < natCast K 2 := natCast_pos (by omega)
private theorem four_pos : (0 : K) < natCast K 4 := natCast_pos (by omega)

private theorem two_mul_two : natCast K 2 * natCast K 2 = natCast K 4 := by
  rw [← natCast_mul]

private theorem two_eq_one_add_one : natCast K 2 = (1 : K) + 1 := by
  rw [natCast_succ, natCast_one]

private theorem one_eq_ratPos : (1 : K) = ratPos K 1 1 := by
  rw [ratPos_one, natCast_one]

private theorem cap_2zr_eq (Y₀ Z₂ : K) :
    natCast K 2 * Z₂ * (natCast K 2 * Y₀) = natCast K 4 * Y₀ * Z₂ := by
  calc
    natCast K 2 * Z₂ * (natCast K 2 * Y₀)
        = (natCast K 2 * Z₂ * natCast K 2) * Y₀ := (mul_assoc _ _ _).symm
    _ = ((natCast K 2 * natCast K 2) * Z₂) * Y₀ := by
          rw [mul_assoc (natCast K 2) Z₂ (natCast K 2), mul_comm Z₂ (natCast K 2), ← mul_assoc]
    _ = (natCast K 4 * Z₂) * Y₀ := by rw [two_mul_two]
    _ = natCast K 4 * Y₀ * Z₂ := by rw [mul_assoc (natCast K 4) Z₂ Y₀, mul_comm Z₂ Y₀, ← mul_assoc]

private theorem cap_quad_eq (Y₀ Z₂ : K) :
    Z₂ * ((natCast K 2 * Y₀) * (natCast K 2 * Y₀)) = (natCast K 4 * Y₀ * Z₂) * Y₀ := by
  calc
    Z₂ * ((natCast K 2 * Y₀) * (natCast K 2 * Y₀))
        = (Z₂ * (natCast K 2 * Y₀)) * (natCast K 2 * Y₀) := (mul_assoc _ _ _).symm
    _ = (natCast K 2 * Z₂ * Y₀) * (natCast K 2 * Y₀) := by
          rw [← mul_assoc Z₂ (natCast K 2) Y₀, mul_comm Z₂ (natCast K 2)]
    _ = ((natCast K 2 * Z₂ * Y₀) * natCast K 2) * Y₀ := (mul_assoc _ _ _).symm
    _ = (natCast K 2 * Z₂ * (natCast K 2 * Y₀)) * Y₀ := by
          rw [mul_assoc (natCast K 2 * Z₂) Y₀ (natCast K 2), mul_comm Y₀ (natCast K 2)]
    _ = (natCast K 4 * Y₀ * Z₂) * Y₀ := by rw [cap_2zr_eq]

/-- **Theorem 4 (`radii_polynomial_contraction`)**:
    Abstract quadratic Radii-Polynomial contraction theorem over any `OrderedField K`:
    If `Y₀ >= 0`, `Z₂ > 0`, and `eta = 4 * Y₀ * Z₂ < 1`, then at `r = 2 * Y₀`:
      - `0 <= r`,
      - `Y₀ + Z₂ * r^2 <= r` (closed-ball invariance / contraction of Newton map `T(u)`), and
      - `2 * Z₂ * r < 1` (strict contraction constant).
    Covers both `Y₀ = 0` (`r = 0`) and `Y₀ > 0` (`r = 2 Y₀ > 0`) uniformly! -/
theorem radii_polynomial_contraction
    (Y₀ Z₂ : K)
    (hY : 0 ≤ Y₀)
    (_hZ : 0 < Z₂)
    (hη : natCast K 4 * Y₀ * Z₂ < 1) :
    let r : K := natCast K 2 * Y₀
    0 ≤ r ∧ Y₀ + Z₂ * (r * r) ≤ r ∧ natCast K 2 * Z₂ * r < 1 := by
  intro r
  have hr_nonneg : 0 ≤ r := mul_nonneg (le_of_lt two_pos) hY
  have hquad_le : Z₂ * (r * r) ≤ Y₀ := by
    change Z₂ * ((natCast K 2 * Y₀) * (natCast K 2 * Y₀)) ≤ Y₀
    rw [cap_quad_eq]
    calc
      (natCast K 4 * Y₀ * Z₂) * Y₀ ≤ 1 * Y₀ :=
        mul_le_mul_of_nonneg_right (le_of_lt hη) hY
      _ = Y₀ := one_mul Y₀
  have hball : Y₀ + Z₂ * (r * r) ≤ r := by
    calc
      Y₀ + Z₂ * (r * r) ≤ Y₀ + Y₀ := add_le_add_left _ _ hquad_le Y₀
      _ = 1 * Y₀ + 1 * Y₀ := by rw [one_mul]
      _ = ((1 : K) + 1) * Y₀ := (right_distrib _ _ _).symm
      _ = r := by rw [← two_eq_one_add_one]
  have hcontr : natCast K 2 * Z₂ * r < 1 := by
    change natCast K 2 * Z₂ * (natCast K 2 * Y₀) < 1
    rw [cap_2zr_eq]
    exact hη
  exact ⟨hr_nonneg, hball, hcontr⟩

/-- Strict-radius specialization when `0 < Y₀`: gives `0 < r` and `Y₀ + Z₂ r^2 < r`. -/
theorem radii_polynomial_contraction_pos
    (Y₀ Z₂ : K)
    (hY : 0 < Y₀)
    (_hZ : 0 < Z₂)
    (hη : natCast K 4 * Y₀ * Z₂ < 1) :
    let r : K := natCast K 2 * Y₀
    0 < r ∧ Y₀ + Z₂ * (r * r) < r ∧ natCast K 2 * Z₂ * r < 1 := by
  intro r
  have hbase := radii_polynomial_contraction Y₀ Z₂ (le_of_lt hY) _hZ hη
  have hr_pos : 0 < r := mul_pos _ _ two_pos hY
  have hquad_lt : Z₂ * (r * r) < Y₀ := by
    change Z₂ * ((natCast K 2 * Y₀) * (natCast K 2 * Y₀)) < Y₀
    rw [cap_quad_eq]
    calc
      (natCast K 4 * Y₀ * Z₂) * Y₀ < 1 * Y₀ := mul_lt_mul_of_pos_right hη hY
      _ = Y₀ := one_mul Y₀
  have hball_lt : Y₀ + Z₂ * (r * r) < r := by
    calc
      Y₀ + Z₂ * (r * r) < Y₀ + Y₀ := add_lt_add_left hquad_lt Y₀
      _ = 1 * Y₀ + 1 * Y₀ := by rw [one_mul]
      _ = ((1 : K) + 1) * Y₀ := (right_distrib _ _ _).symm
      _ = r := by rw [← two_eq_one_add_one]
  exact ⟨hr_pos, hball_lt, hbase.2.2⟩

/-- Explicit positive-radius certification in the exact-solution case `Y₀ = 0`:
    taking `r = 1 / (4 * Z₂) > 0` yields `Y₀ + Z₂ r^2 < r` and `2 Z₂ r = 1/2 < 1`. -/
theorem radii_polynomial_contraction_zero
    (Z₂ : K)
    (hZ : 0 < Z₂) :
    let r : K := (1 : K) / (natCast K 4 * Z₂)
    0 < r ∧ (0 : K) + Z₂ * (r * r) < r ∧ natCast K 2 * Z₂ * r < 1 := by
  intro r
  have h4Z_pos : 0 < natCast K 4 * Z₂ := mul_pos _ _ four_pos hZ
  have hr_pos : 0 < r := one_div_pos h4Z_pos
  have h4Z_ne : natCast K 4 * Z₂ ≠ 0 := ne_of_gt h4Z_pos
  have h2zr : natCast K 2 * Z₂ * r = (1 : K) / natCast K 2 := by
    change natCast K 2 * Z₂ * ((1 : K) / (natCast K 4 * Z₂)) = (1 : K) / natCast K 2
    have h2_ne : (natCast K 2 : K) ≠ 0 := ne_of_gt two_pos
    have hmul : (natCast K 2 * Z₂ * ((1 : K) / (natCast K 4 * Z₂))) * natCast K 2 = 1 := by
      calc
        (natCast K 2 * Z₂ * ((1 : K) / (natCast K 4 * Z₂))) * natCast K 2
            = (natCast K 2 * Z₂ * natCast K 2) * ((1 : K) / (natCast K 4 * Z₂)) := by
                rw [mul_assoc (natCast K 2 * Z₂), mul_comm ((1 : K) / (natCast K 4 * Z₂)) (natCast K 2), ← mul_assoc]
        _ = (natCast K 4 * Z₂) * ((1 : K) / (natCast K 4 * Z₂)) := by
              rw [mul_assoc (natCast K 2) Z₂ (natCast K 2), mul_comm Z₂ (natCast K 2), ← mul_assoc, two_mul_two]
        _ = 1 := mul_one_div_cancel _ h4Z_ne
    calc
      natCast K 2 * Z₂ * ((1 : K) / (natCast K 4 * Z₂))
          = (natCast K 2 * Z₂ * ((1 : K) / (natCast K 4 * Z₂))) * 1 := (mul_one _).symm
      _ = (natCast K 2 * Z₂ * ((1 : K) / (natCast K 4 * Z₂))) * (natCast K 2 * ((1 : K) / natCast K 2)) := by
            rw [mul_one_div_cancel _ h2_ne]
      _ = ((natCast K 2 * Z₂ * ((1 : K) / (natCast K 4 * Z₂))) * natCast K 2) * ((1 : K) / natCast K 2) :=
            (mul_assoc _ _ _).symm
      _ = 1 * ((1 : K) / natCast K 2) := by rw [hmul]
      _ = (1 : K) / natCast K 2 := one_mul _
  have hhalf_lt : (1 : K) / natCast K 2 < 1 := by
    rw [div_lt_iff two_pos, one_mul, one_eq_ratPos (K := K)]
    have h12 : ratPos K 1 1 < ratPos K 2 1 := ratPos_lt_ratPos (by omega) (by omega) (by decide)
    simpa [ratPos_one] using h12
  have hcontr : natCast K 2 * Z₂ * r < 1 := by
    rw [h2zr]
    exact hhalf_lt
  have hZrr : Z₂ * (r * r) < r := by
    have h4lt : Z₂ * r < 1 := by
      have h14 : (1 : K) < natCast K 4 := by
        rw [one_eq_ratPos (K := K)]
        have hlt := ratPos_lt_ratPos (K := K) (p₁ := 1) (q₁ := 1) (p₂ := 4) (q₂ := 1) (by omega) (by omega) (by decide)
        rwa [ratPos_one 4] at hlt
      have hZr_eq : Z₂ * r = (1 : K) / natCast K 4 := by
        change Z₂ * ((1 : K) / (natCast K 4 * Z₂)) = (1 : K) / natCast K 4
        have h4_ne : (natCast K 4 : K) ≠ 0 := ne_of_gt four_pos
        calc
          Z₂ * ((1 : K) / (natCast K 4 * Z₂))
              = (Z₂ * ((1 : K) / (natCast K 4 * Z₂))) * (natCast K 4 * ((1 : K) / natCast K 4)) := by
                rw [mul_one_div_cancel _ h4_ne, mul_one]
          _ = ((Z₂ * natCast K 4) * ((1 : K) / (natCast K 4 * Z₂))) * ((1 : K) / natCast K 4) := by
                rw [← mul_assoc (Z₂ * _), mul_assoc Z₂, mul_comm ((1 : K) / (natCast K 4 * Z₂)) (natCast K 4), ← mul_assoc]
          _ = ((natCast K 4 * Z₂) * ((1 : K) / (natCast K 4 * Z₂))) * ((1 : K) / natCast K 4) := by
                rw [mul_comm Z₂ (natCast K 4)]
          _ = (1 : K) / natCast K 4 := by rw [mul_one_div_cancel _ h4Z_ne, one_mul]
      rw [hZr_eq, div_lt_iff four_pos, one_mul]
      exact h14
    calc
      Z₂ * (r * r) = (Z₂ * r) * r := (mul_assoc _ _ _).symm
      _ < 1 * r := mul_lt_mul_of_pos_right h4lt hr_pos
      _ = r := one_mul r
  rw [zero_add]
  exact ⟨hr_pos, hZrr, hcontr⟩

/-- **Concrete Theorem 4b (`discrete_cap_80x56_contraction`)**:
    Instantiates `radii_polynomial_contraction_pos` on the flagship `(80, 56)`
    `sqrt(n_pde)`-corrected discrete CAP upper bounds:
      - `n_pde = 13182 < 115^2` (`sqrt_n_ub = 115`),
      - `eps_disc <= 3.33e-13 = 333 / 10^15`,
      - `||L_perp^{-1}||_2 <= 350987`,
      - `C_NL <= 2576 / 1000`,
    certifying `eta_disc_l2_ub = 4 * Y₀ * Z₂ < 2 / 10000 < 1`, closed-ball invariance,
    and strict contraction! -/
theorem discrete_cap_80x56_contraction :
    let sqrt_n_ub : K := natCast K 115
    let eps_ub : K := ratPos K 333 1000000000000000
    let inv_ub : K := natCast K 350987
    let cnl_ub : K := ratPos K 2576 1000
    let Y₀ : K := (eps_ub * sqrt_n_ub) * inv_ub
    let Z₂ : K := cnl_ub
    let r : K := natCast K 2 * Y₀
    13182 < 115 * 115 ∧
    0 < r ∧
    Y₀ + Z₂ * (r * r) < r ∧
    natCast K 2 * Z₂ * r < ratPos K 2 10000 ∧
    natCast K 2 * Z₂ * r < 1 := by
  intro sqrt_n_ub eps_ub inv_ub cnl_ub Y₀ Z₂ r
  have hsqrt : 13182 < 115 * 115 := by decide
  have hY_pos : 0 < Y₀ :=
    mul_pos _ _ (mul_pos _ _ (ratPos_pos (by omega) (by omega)) (natCast_pos (by omega))) (natCast_pos (by omega))
  have hZ_pos : 0 < Z₂ := ratPos_pos (by omega) (by omega)
  have h4_eq : natCast K 4 = ratPos K 4 1 := (ratPos_one (K := K) 4).symm
  have h115_eq : natCast K 115 = ratPos K 115 1 := (ratPos_one (K := K) 115).symm
  have hinv_eq : natCast K 350987 = ratPos K 350987 1 := (ratPos_one (K := K) 350987).symm
  have hη_exact : natCast K 4 * Y₀ * Z₂ =
      ratPos K (4 * ((333 * 115) * 350987) * 2576) (1 * ((1000000000000000 * 1) * 1) * 1000) := by
    change natCast K 4 * ((ratPos K 333 1000000000000000 * natCast K 115) * natCast K 350987) * ratPos K 2576 1000 = _
    rw [h4_eq, h115_eq, hinv_eq]
    rw [ratPos_mul (by omega) (by omega), ratPos_mul (by omega) (by omega)]
    rw [ratPos_mul (by omega) (by omega), ratPos_mul (by omega) (by omega)]
  have hη_lt_2e4 : natCast K 4 * Y₀ * Z₂ < ratPos K 2 10000 := by
    rw [hη_exact]
    exact ratPos_lt_ratPos (by omega) (by omega) (by decide)
  have h2e4_lt_1 : ratPos K 2 10000 < 1 := by
    have h1 : ratPos K 2 10000 < ratPos K 1 1 := ratPos_lt_ratPos (by omega) (by omega) (by decide)
    rwa [← one_eq_ratPos] at h1
  have hη_lt_1 : natCast K 4 * Y₀ * Z₂ < 1 := lt_trans hη_lt_2e4 h2e4_lt_1
  have hcap := radii_polynomial_contraction_pos Y₀ Z₂ hY_pos hZ_pos hη_lt_1
  have hcontr_2e4 : natCast K 2 * Z₂ * r < ratPos K 2 10000 := by
    change natCast K 2 * Z₂ * (natCast K 2 * Y₀) < ratPos K 2 10000
    rw [cap_2zr_eq]
    exact hη_lt_2e4
  exact ⟨hsqrt, hcap.1, hcap.2.1, hcontr_2e4, hcap.2.2⟩

/-- **Bonus Concrete Theorem (`bulk_nk_two_inv_80x56_contraction`)**:
    Certifies the full two-inverse physical-bulk Newton-Kantorovich contraction at `(80, 56)`
    where `||A|| <= 100`, `sqrt(n_pde) <= 115`, `eps_disc <= 3.33e-13`, and
    `C_NL_phys <= 145/1000`, proving `4 * Y0_bulk * (inv_bulk * C_NL_phys) < 1 / 10^6 < 1`. -/
theorem bulk_nk_two_inv_80x56_contraction :
    let sqrt_n_ub : K := natCast K 115
    let eps_ub : K := ratPos K 333 1000000000000000
    let inv_bulk_ub : K := natCast K 100
    let cnl_phys_ub : K := ratPos K 145 1000
    let Y₀ : K := (eps_ub * sqrt_n_ub) * inv_bulk_ub
    let Z₂ : K := inv_bulk_ub * cnl_phys_ub
    let r : K := natCast K 2 * Y₀
    0 < r ∧
    Y₀ + Z₂ * (r * r) < r ∧
    natCast K 2 * Z₂ * r < ratPos K 1 1000000 ∧
    natCast K 2 * Z₂ * r < 1 := by
  intro sqrt_n_ub eps_ub inv_bulk_ub cnl_phys_ub Y₀ Z₂ r
  have hY_pos : 0 < Y₀ :=
    mul_pos _ _ (mul_pos _ _ (ratPos_pos (by omega) (by omega)) (natCast_pos (by omega))) (natCast_pos (by omega))
  have hZ_pos : 0 < Z₂ :=
    mul_pos _ _ (natCast_pos (by omega)) (ratPos_pos (by omega) (by omega))
  have h4_eq : natCast K 4 = ratPos K 4 1 := (ratPos_one (K := K) 4).symm
  have h115_eq : natCast K 115 = ratPos K 115 1 := (ratPos_one (K := K) 115).symm
  have h100_eq : natCast K 100 = ratPos K 100 1 := (ratPos_one (K := K) 100).symm
  have hη_exact : natCast K 4 * Y₀ * Z₂ =
      ratPos K (4 * ((333 * 115) * 100) * (100 * 145)) (1 * ((1000000000000000 * 1) * 1) * (1 * 1000)) := by
    change natCast K 4 * ((ratPos K 333 1000000000000000 * natCast K 115) * natCast K 100) *
        (natCast K 100 * ratPos K 145 1000) = _
    rw [h4_eq, h115_eq, h100_eq]
    rw [ratPos_mul (by omega) (by omega), ratPos_mul (by omega) (by omega)]
    rw [ratPos_mul (by omega) (by omega), ratPos_mul (by omega) (by omega), ratPos_mul (by omega) (by omega)]
  have hη_lt_1e6 : natCast K 4 * Y₀ * Z₂ < ratPos K 1 1000000 := by
    rw [hη_exact]
    exact ratPos_lt_ratPos (by omega) (by omega) (by decide)
  have h1e6_lt_1 : ratPos K 1 1000000 < 1 := by
    have h1 : ratPos K 1 1000000 < ratPos K 1 1 := ratPos_lt_ratPos (by omega) (by omega) (by decide)
    rwa [← one_eq_ratPos] at h1
  have hη_lt_1 : natCast K 4 * Y₀ * Z₂ < 1 := lt_trans hη_lt_1e6 h1e6_lt_1
  have hcap := radii_polynomial_contraction_pos Y₀ Z₂ hY_pos hZ_pos hη_lt_1
  have hcontr_1e6 : natCast K 2 * Z₂ * r < ratPos K 1 1000000 := by
    change natCast K 2 * Z₂ * (natCast K 2 * Y₀) < ratPos K 1 1000000
    rw [cap_2zr_eq]
    exact hη_lt_1e6
  exact ⟨hcap.1, hcap.2.1, hcontr_1e6, hcap.2.2⟩

end RadiiPolynomialCAP

end NSSingularityProofs
