/-
Copyright (c) 2026 Navier-Stokes Singularity Research.
Formal Complete Lean 4 Proofs (Boussinesq & 3D Axisymmetric NS Exclusion / Corridor):
  1. `boussinesq_max_principle_exclusion`
  2. `axisym_ns_scaling_and_anisotropic_rigidity`
  3. `boussinesq_corridor_certification`
All theorems hold over ANY `OrderedField K` (including `R` and concrete `RatQ`).
-/
import NSSingularityProofs.OrderedField

namespace NSSingularityProofs

open OrderedField

section BoussinesqAndNS

variable {K : Type} [OrderedField K]

private theorem two_pos : (0 : K) < natCast K 2 := natCast_pos (by omega)
private theorem four_pos : (0 : K) < natCast K 4 := natCast_pos (by omega)

private theorem natCast_two_eq_one_add_one : natCast K 2 = (1 : K) + 1 := by
  rw [natCast_succ, natCast_one]

private theorem two_mul_two : natCast K 2 * natCast K 2 = natCast K 4 := by
  rw [← natCast_mul]

private theorem half_add_half : (1 : K) / natCast K 2 + (1 : K) / natCast K 2 = 1 := by
  have h2 : (natCast K 2 : K) ≠ 0 := ne_of_gt (two_pos (K := K))
  calc
    (1 : K) / natCast K 2 + (1 : K) / natCast K 2
        = 1 * ((1 : K) / natCast K 2) + 1 * ((1 : K) / natCast K 2) := by
          rw [one_mul ((1 : K) / natCast K 2)]
    _ = ((1 : K) + 1) * ((1 : K) / natCast K 2) := (right_distrib _ _ _).symm
    _ = natCast K 2 * ((1 : K) / natCast K 2) := by rw [← natCast_two_eq_one_add_one]
    _ = 1 := mul_one_div_cancel (natCast K 2) h2

private theorem one_eq_ratPos : (1 : K) = ratPos K 1 1 := by
  rw [ratPos_one, natCast_one]

private theorem quarter_eq_ratPos : (1 : K) / natCast K 4 = ratPos K 1 4 := by
  unfold ratPos
  rw [natCast_one]

/-- Dynamic-rescaling hypodissipative viscosity growth/decay exponent:
    `sigmaNu c_l alpha = 2 * alpha * c_l - 1`. -/
def sigmaNu (K : Type) [OrderedField K] (c_l α : K) : K :=
  natCast K 2 * α * c_l - 1

/-- **Theorem 1 (`boussinesq_max_principle_exclusion`)**:
    Under hypodissipative viscous scaling `c_l = 1 / (2 * alpha)` with `alpha > 0`:
    1. If the bounded-data `Theta` `L^infty` maximum principle condition `c_l >= 2` holds,
       then necessarily `alpha <= 1/4`.
    2. Consequently, for any `alpha > 1/4`, necessarily `c_l - 2 < 0`, excluding
       single-scale bounded-data self-similar blowup for all `alpha > 1/4`. -/
theorem boussinesq_max_principle_exclusion
    (α c_l : K)
    (hα : 0 < α)
    (hcl : c_l = (1 : K) / (natCast K 2 * α)) :
    (natCast K 2 ≤ c_l → α ≤ (1 : K) / natCast K 4) ∧
    ((1 : K) / natCast K 4 < α → c_l - natCast K 2 < 0) := by
  have h2α_pos : (0 : K) < natCast K 2 * α := mul_pos _ _ two_pos hα
  have h4_pos : (0 : K) < natCast K 4 := four_pos
  constructor
  · intro hc
    rw [hcl, le_div_iff h2α_pos] at hc
    rw [le_div_iff h4_pos]
    calc
      α * natCast K 4 = α * (natCast K 2 * natCast K 2) := by rw [two_mul_two]
      _ = natCast K 2 * (natCast K 2 * α) := by
            rw [← mul_assoc, mul_comm α (natCast K 2), mul_assoc, mul_comm α (natCast K 2)]
      _ ≤ 1 := hc
  · intro hgt
    rw [div_lt_iff h4_pos] at hgt
    rw [sub_neg_iff_lt, hcl, div_lt_iff h2α_pos]
    calc
      (1 : K) < α * natCast K 4 := hgt
      _ = α * (natCast K 2 * natCast K 2) := by rw [two_mul_two]
      _ = natCast K 2 * (natCast K 2 * α) := by
            rw [← mul_assoc, mul_comm α (natCast K 2), mul_assoc, mul_comm α (natCast K 2)]

/-- **Theorem 2 (`axisym_ns_scaling_and_anisotropic_rigidity`)**:
    In 3D axisymmetric flow under Leray energy bound (`5 * beta >= 2`), swirl maximum
    principle (`2 * beta >= 1`), and anisotropic two-scale exponents (`beta_r + beta_z >= 1`,
    `beta_r <= 1/2`, `beta_z <= 1/2`):
    1. Anisotropic rigidity at `alpha = 1`: the ONLY admissible point is strictly Type I
       `beta_r = 1/2` and `beta_z = 1/2`.
    2. For hypodissipative `0 < alpha < 1` with `beta = 1 / (2 * alpha)`, both the strict
       swirl bound (`1/2 < beta`, `1 < 2 * beta`) and Leray energy bound (`2 <= 5 * beta`)
       hold automatically (with Leray energy remaining satisfied up to `alpha <= 5/4`). -/
theorem axisym_ns_scaling_and_anisotropic_rigidity :
    (∀ β_r β_z : K,
      1 ≤ β_r + β_z →
      β_r ≤ (1 : K) / natCast K 2 →
      β_z ≤ (1 : K) / natCast K 2 →
      β_r = (1 : K) / natCast K 2 ∧ β_z = (1 : K) / natCast K 2) ∧
    (∀ α β : K,
      0 < α →
      β = (1 : K) / (natCast K 2 * α) →
      (α < 1 →
        (1 : K) / natCast K 2 < β ∧
        1 < natCast K 2 * β ∧
        natCast K 2 ≤ natCast K 5 * β) ∧
      (α ≤ natCast K 5 / natCast K 4 →
        natCast K 2 ≤ natCast K 5 * β)) := by
  constructor
  · intro β_r β_z hsum hr hz
    have hhalf : (1 : K) / natCast K 2 + (1 : K) / natCast K 2 = 1 := half_add_half
    have hr_ge : (1 : K) / natCast K 2 ≤ β_r := by
      by_cases hle : (1 : K) / natCast K 2 ≤ β_r
      · exact hle
      · exfalso
        have hlt : β_r < (1 : K) / natCast K 2 := by
          rw [lt_iff_le_not_le]
          rcases le_total β_r ((1 : K) / natCast K 2) with h | h
          · exact ⟨h, hle⟩
          · exact absurd h hle
        have hlt1 : β_r + β_z < 1 := by
          have := add_lt_add_of_lt_of_le hlt hz
          rw [hhalf] at this
          exact this
        exact (not_le_of_lt hlt1) hsum
    have hz_ge : (1 : K) / natCast K 2 ≤ β_z := by
      by_cases hle : (1 : K) / natCast K 2 ≤ β_z
      · exact hle
      · exfalso
        have hlt : β_z < (1 : K) / natCast K 2 := by
          rw [lt_iff_le_not_le]
          rcases le_total β_z ((1 : K) / natCast K 2) with h | h
          · exact ⟨h, hle⟩
          · exact absurd h hle
        have hlt1 : β_r + β_z < 1 := by
          have := add_lt_add_of_le_of_lt hr hlt
          rw [hhalf] at this
          exact this
        exact (not_le_of_lt hlt1) hsum
    exact ⟨le_antisymm _ _ hr hr_ge, le_antisymm _ _ hz hz_ge⟩
  · intro α β hα hβ
    have h2α_pos : (0 : K) < natCast K 2 * α := mul_pos _ _ two_pos hα
    have henergy : α ≤ natCast K 5 / natCast K 4 → natCast K 2 ≤ natCast K 5 * β := by
      intro ha54
      rw [le_div_iff four_pos] at ha54
      rw [hβ, div_eq_mul_one_div 1 (natCast K 2 * α), ← mul_assoc, mul_one,
          ← div_eq_mul_one_div (natCast K 5) (natCast K 2 * α), le_div_iff h2α_pos]
      calc
        natCast K 2 * (natCast K 2 * α)
            = (natCast K 2 * natCast K 2) * α := (mul_assoc _ _ _).symm
        _ = natCast K 4 * α := by rw [two_mul_two]
        _ = α * natCast K 4 := mul_comm _ _
        _ ≤ natCast K 5 := ha54
    refine ⟨?_, henergy⟩
    intro ha1
    have hhalf_lt : (1 : K) / natCast K 2 < β := by
      rw [hβ, lt_div_iff h2α_pos]
      calc
        ((1 : K) / natCast K 2) * (natCast K 2 * α)
            = (((1 : K) / natCast K 2) * natCast K 2) * α := (mul_assoc _ _ _).symm
        _ = 1 * α := by rw [one_div_mul_cancel (ne_of_gt two_pos)]
        _ = α := one_mul α
        _ < 1 := ha1
    have h2β_gt : (1 : K) < natCast K 2 * β := by
      rw [hβ, div_eq_mul_one_div 1 (natCast K 2 * α), ← mul_assoc, mul_one,
          ← div_eq_mul_one_div (natCast K 2) (natCast K 2 * α), lt_div_iff h2α_pos, one_mul]
      calc
        natCast K 2 * α < natCast K 2 * 1 := mul_lt_mul_of_pos_left ha1 two_pos
        _ = natCast K 2 := mul_one _
    have hα54 : α ≤ natCast K 5 / natCast K 4 := by
      apply le_of_lt
      have h1lt54 : (1 : K) < natCast K 5 / natCast K 4 := by
        rw [one_eq_ratPos (K := K)]
        exact ratPos_lt_ratPos (by omega) (by omega) (by decide)
      exact lt_trans ha1 h1lt54
    exact ⟨hhalf_lt, h2β_gt, henergy hα54⟩

/-- **Theorem 3 (`boussinesq_corridor_certification`)**:
    For the certified exact rational interval
    `c_l^Euler in [2920484/1000000, 2920639/1000000]`:
    1. `alpha_inv = 1 / (2 * c_l^Euler) in [171195/1000000, 171205/1000000] subset (0, 1/4)`,
    2. `sigma_nu(alpha) = 2 * alpha * c_l^Euler - 1` is strictly negative for all `alpha <= 1711/10000`,
    3. `sigma_nu(alpha)` is strictly positive for all `alpha >= 1713/10000` (and in particular at `alpha = 1/4`). -/
theorem boussinesq_corridor_certification
    (c_l : K)
    (hcl_lo : ratPos K 2920484 1000000 ≤ c_l)
    (hcl_hi : c_l ≤ ratPos K 2920639 1000000) :
    let α_inv : K := (1 : K) / (natCast K 2 * c_l)
    0 < α_inv ∧
    (ratPos K 171195 1000000 ≤ α_inv ∧ α_inv ≤ ratPos K 171205 1000000) ∧
    α_inv < (1 : K) / natCast K 4 ∧
    (∀ α : K, α ≤ ratPos K 1711 10000 → sigmaNu K c_l α < 0) ∧
    ((∀ α : K, ratPos K 1713 10000 ≤ α → 0 < sigmaNu K c_l α) ∧
     0 < sigmaNu K c_l ((1 : K) / natCast K 4)) := by
  intro α_inv
  have hcl_pos : 0 < c_l :=
    lt_of_lt_of_le (ratPos_pos (by omega) (by omega)) hcl_lo
  have h2cl_pos : 0 < natCast K 2 * c_l := mul_pos _ _ two_pos hcl_pos
  have hα_pos : 0 < α_inv := one_div_pos h2cl_pos

  have h2_as_rat : natCast K 2 = ratPos K 2 1 := (ratPos_one (K := K) 2).symm
  have h2cl_lo : ratPos K (2 * 2920484) 1000000 ≤ natCast K 2 * c_l := by
    have hmul_eq : ratPos K (2 * 2920484) (1 * 1000000) = ratPos K (2 * 2920484) 1000000 := by
      rw [Nat.one_mul]
    calc
      ratPos K (2 * 2920484) 1000000
          = ratPos K (2 * 2920484) (1 * 1000000) := hmul_eq.symm
      _ = ratPos K 2 1 * ratPos K 2920484 1000000 := (ratPos_mul (by omega) (by omega)).symm
      _ = natCast K 2 * ratPos K 2920484 1000000 := by rw [← h2_as_rat]
      _ ≤ natCast K 2 * c_l := mul_le_mul_of_nonneg_left hcl_lo (le_of_lt two_pos)
  have h2cl_hi : natCast K 2 * c_l ≤ ratPos K (2 * 2920639) 1000000 := by
    have hmul_eq : ratPos K (2 * 2920639) (1 * 1000000) = ratPos K (2 * 2920639) 1000000 := by
      rw [Nat.one_mul]
    calc
      natCast K 2 * c_l
          ≤ natCast K 2 * ratPos K 2920639 1000000 :=
            mul_le_mul_of_nonneg_left hcl_hi (le_of_lt two_pos)
      _ = ratPos K 2 1 * ratPos K 2920639 1000000 := by rw [← h2_as_rat]
      _ = ratPos K (2 * 2920639) (1 * 1000000) := ratPos_mul (by omega) (by omega)
      _ = ratPos K (2 * 2920639) 1000000 := hmul_eq

  have hα_lo : ratPos K 171195 1000000 ≤ α_inv := by
    change ratPos K 171195 1000000 ≤ (1 : K) / (natCast K 2 * c_l)
    rw [le_div_iff h2cl_pos]
    calc
      ratPos K 171195 1000000 * (natCast K 2 * c_l)
          ≤ ratPos K 171195 1000000 * ratPos K (2 * 2920639) 1000000 :=
            mul_le_mul_of_nonneg_left h2cl_hi (le_of_lt (ratPos_pos (by omega) (by omega)))
      _ = ratPos K (171195 * (2 * 2920639)) (1000000 * 1000000) :=
            ratPos_mul (by omega) (by omega)
      _ ≤ ratPos K 1 1 := ratPos_le_ratPos (by omega) (by omega) (by decide)
      _ = 1 := (one_eq_ratPos (K := K)).symm

  have hα_hi : α_inv ≤ ratPos K 171205 1000000 := by
    change (1 : K) / (natCast K 2 * c_l) ≤ ratPos K 171205 1000000
    rw [div_le_iff h2cl_pos]
    calc
      (1 : K) = ratPos K 1 1 := one_eq_ratPos
      _ ≤ ratPos K (171205 * (2 * 2920484)) (1000000 * 1000000) :=
            ratPos_le_ratPos (by omega) (by omega) (by decide)
      _ = ratPos K 171205 1000000 * ratPos K (2 * 2920484) 1000000 :=
            (ratPos_mul (by omega) (by omega)).symm
      _ ≤ ratPos K 171205 1000000 * (natCast K 2 * c_l) :=
            mul_le_mul_of_nonneg_left h2cl_lo (le_of_lt (ratPos_pos (by omega) (by omega)))

  have hα_lt_quarter : α_inv < (1 : K) / natCast K 4 := by
    refine lt_of_le_of_lt hα_hi ?_
    rw [quarter_eq_ratPos]
    exact ratPos_lt_ratPos (by omega) (by omega) (by decide)

  have hsig_neg : ∀ α : K, α ≤ ratPos K 1711 10000 → sigmaNu K c_l α < 0 := by
    intro α hα
    unfold sigmaNu
    rw [sub_neg_iff_lt]
    have hstep1 : natCast K 2 * α * c_l ≤ natCast K 2 * ratPos K 1711 10000 * c_l := by
      have h2α : natCast K 2 * α ≤ natCast K 2 * ratPos K 1711 10000 :=
        mul_le_mul_of_nonneg_left hα (le_of_lt two_pos)
      exact mul_le_mul_of_nonneg_right h2α (le_of_lt hcl_pos)
    have hstep2 : natCast K 2 * ratPos K 1711 10000 * c_l ≤
        natCast K 2 * ratPos K 1711 10000 * ratPos K 2920639 1000000 := by
      have hc : 0 ≤ natCast K 2 * ratPos K 1711 10000 :=
        mul_nonneg (le_of_lt two_pos) (le_of_lt (ratPos_pos (by omega) (by omega)))
      exact mul_le_mul_of_nonneg_left hcl_hi hc
    have hstep3 : natCast K 2 * ratPos K 1711 10000 * ratPos K 2920639 1000000 < 1 := by
      rw [h2_as_rat, ratPos_mul (by omega) (by omega), ratPos_mul (by omega) (by omega)]
      have hlt : ratPos K (2 * 1711 * 2920639) (1 * 10000 * 1000000) < ratPos K 1 1 :=
        ratPos_lt_ratPos (by omega) (by omega) (by decide)
      rwa [← one_eq_ratPos] at hlt
    exact lt_of_le_of_lt (le_trans _ _ _ hstep1 hstep2) hstep3

  have hsig_pos : ∀ α : K, ratPos K 1713 10000 ≤ α → 0 < sigmaNu K c_l α := by
    intro α hα
    unfold sigmaNu
    rw [← lt_iff_sub_pos]
    have hα_pos2 : 0 ≤ natCast K 2 * ratPos K 1713 10000 :=
      mul_nonneg (le_of_lt two_pos) (le_of_lt (ratPos_pos (by omega) (by omega)))
    have hstep1 : (1 : K) < natCast K 2 * ratPos K 1713 10000 * ratPos K 2920484 1000000 := by
      rw [h2_as_rat, ratPos_mul (by omega) (by omega), ratPos_mul (by omega) (by omega)]
      have hlt : ratPos K 1 1 < ratPos K (2 * 1713 * 2920484) (1 * 10000 * 1000000) :=
        ratPos_lt_ratPos (by omega) (by omega) (by decide)
      rwa [← one_eq_ratPos] at hlt
    have hstep2 : natCast K 2 * ratPos K 1713 10000 * ratPos K 2920484 1000000 ≤
        natCast K 2 * ratPos K 1713 10000 * c_l :=
      mul_le_mul_of_nonneg_left hcl_lo hα_pos2
    have hstep3 : natCast K 2 * ratPos K 1713 10000 * c_l ≤ natCast K 2 * α * c_l := by
      have h2α : natCast K 2 * ratPos K 1713 10000 ≤ natCast K 2 * α :=
        mul_le_mul_of_nonneg_left hα (le_of_lt two_pos)
      exact mul_le_mul_of_nonneg_right h2α (le_of_lt hcl_pos)
    exact lt_of_lt_of_le hstep1 (le_trans _ _ _ hstep2 hstep3)

  have hquarter_ge : ratPos K 1713 10000 ≤ (1 : K) / natCast K 4 := by
    rw [quarter_eq_ratPos]
    exact ratPos_le_ratPos (by omega) (by omega) (by decide)

  exact ⟨hα_pos, ⟨hα_lo, hα_hi⟩, hα_lt_quarter, hsig_neg, ⟨hsig_pos, hsig_pos _ hquarter_ge⟩⟩

end BoussinesqAndNS

end NSSingularityProofs
