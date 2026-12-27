/-
Copyright (c) 2026 Navier-Stokes Singularity Research.
Kernel axiom audit & concrete `RatQ` instantiations for all algebraic theorems.
-/
import NSSingularityProofs

open NSSingularityProofs

-- Concrete kernel instantiation over `RatQ` proving consistency of `OrderedField` hypotheses
theorem boussinesq_corridor_ratQ_flagship :
    ∀ c_l : RatQ,
      OrderedField.ratPos RatQ 2920484 1000000 ≤ c_l →
      c_l ≤ OrderedField.ratPos RatQ 2920639 1000000 →
      let α_inv : RatQ := (1 : RatQ) / (OrderedField.natCast RatQ 2 * c_l)
      OrderedField.ratPos RatQ 171195 1000000 ≤ α_inv ∧
      α_inv ≤ OrderedField.ratPos RatQ 171205 1000000 ∧
      α_inv < (1 : RatQ) / OrderedField.natCast RatQ 4 := by
  intro c_l hlo hhi
  have h := boussinesq_corridor_certification (K := RatQ) c_l hlo hhi
  exact ⟨h.2.1.1, h.2.1.2, h.2.2.1⟩

theorem discrete_cap_80x56_ratQ :
    let sqrt_n_ub : RatQ := OrderedField.natCast RatQ 115
    let eps_ub : RatQ := OrderedField.ratPos RatQ 333 1000000000000000
    let inv_ub : RatQ := OrderedField.natCast RatQ 350987
    let cnl_ub : RatQ := OrderedField.ratPos RatQ 2576 1000
    let Y₀ : RatQ := (eps_ub * sqrt_n_ub) * inv_ub
    let Z₂ : RatQ := cnl_ub
    let r : RatQ := OrderedField.natCast RatQ 2 * Y₀
    0 < r ∧ Y₀ + Z₂ * (r * r) < r ∧ OrderedField.natCast RatQ 2 * Z₂ * r < 1 := by
  have h := discrete_cap_80x56_contraction (K := RatQ)
  exact ⟨h.2.1, h.2.2.1, h.2.2.2.2⟩

#print axioms NSSingularityProofs.boussinesq_max_principle_exclusion
#print axioms NSSingularityProofs.axisym_ns_scaling_and_anisotropic_rigidity
#print axioms NSSingularityProofs.boussinesq_corridor_certification
#print axioms NSSingularityProofs.radii_polynomial_contraction
#print axioms NSSingularityProofs.discrete_cap_80x56_contraction
#print axioms NSSingularityProofs.bulk_nk_two_inv_80x56_contraction
#print axioms boussinesq_corridor_ratQ_flagship
#print axioms discrete_cap_80x56_ratQ
