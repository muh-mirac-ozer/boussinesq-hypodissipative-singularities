/-
Copyright (c) 2026 Navier-Stokes Singularity Research.
Concrete rational field `RatQ` implementing `OrderedField` purely from `Int`/`Nat`
with complete proofs without incomplete placeholders and zero custom axioms (proving consistency inside Lean's kernel).
-/
import NSSingularityProofs.OrderedField

namespace NSSingularityProofs

/-- Raw rational pair `(num, den)` with `0 < den`. -/
structure PreRat where
  num : Int
  den : Nat
  den_pos : 0 < den

private def preRatEquiv (a b : PreRat) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

private theorem preRatEquiv_refl (a : PreRat) : preRatEquiv a a := rfl

private theorem preRatEquiv_symm {a b : PreRat} (h : preRatEquiv a b) : preRatEquiv b a :=
  h.symm

private theorem int_mul_cancel_right {x y z : Int} (hz : z ≠ 0) (h : x * z = y * z) : x = y := by
  have h1 : (x - y) * z = 0 := by
    rw [Int.sub_mul, h, Int.sub_self]
  rcases Int.mul_eq_zero.mp h1 with hxy | hz0
  · exact Int.sub_eq_zero.mp hxy
  · exact absurd hz0 hz

private theorem preRatEquiv_trans {a b c : PreRat}
    (hab : preRatEquiv a b) (hbc : preRatEquiv b c) : preRatEquiv a c := by
  unfold preRatEquiv at hab hbc ⊢
  have hb_nz : (b.den : Int) ≠ 0 := Int.ofNat_ne_zero.mpr (Nat.ne_of_gt b.den_pos)
  apply int_mul_cancel_right hb_nz
  calc
    (a.num * (c.den : Int)) * (b.den : Int)
        = (a.num * (b.den : Int)) * (c.den : Int) := by ac_rfl
    _ = (b.num * (a.den : Int)) * (c.den : Int) := by rw [hab]
    _ = (b.num * (c.den : Int)) * (a.den : Int) := by ac_rfl
    _ = (c.num * (b.den : Int)) * (a.den : Int) := by rw [hbc]
    _ = (c.num * (a.den : Int)) * (b.den : Int) := by ac_rfl

private instance preRatSetoid : Setoid PreRat where
  r := preRatEquiv
  iseqv := ⟨preRatEquiv_refl, @preRatEquiv_symm, @preRatEquiv_trans⟩

/-- Rational numbers constructed cleanly via `Quotient` over `PreRat`. -/
def RatQ : Type := Quotient preRatSetoid

namespace RatQ

def mk (n : Int) (d : Nat) (hd : 0 < d) : RatQ :=
  Quotient.mk preRatSetoid ⟨n, d, hd⟩

def ofInt (n : Int) : RatQ := mk n 1 (by omega)

instance : OfNat RatQ 0 := ⟨ofInt 0⟩
instance : OfNat RatQ 1 := ⟨ofInt 1⟩

private def preAdd (a b : PreRat) : PreRat :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

private def preNeg (a : PreRat) : PreRat :=
  ⟨-a.num, a.den, a.den_pos⟩

private def preMul (a b : PreRat) : PreRat :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

private def preInv (a : PreRat) : PreRat :=
  if h : a.num = 0 then ⟨0, 1, by omega⟩
  else if _hs : 0 < a.num then ⟨(a.den : Int), Int.natAbs a.num, Int.natAbs_pos.mpr h⟩
  else ⟨-(a.den : Int), Int.natAbs a.num, Int.natAbs_pos.mpr h⟩

private def preLe (a b : PreRat) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

private theorem preAdd_compat {a₁ a₂ b₁ b₂ : PreRat}
    (ha : a₁ ≈ a₂) (hb : b₁ ≈ b₂) : preAdd a₁ b₁ ≈ preAdd a₂ b₂ := by
  show (a₁.num * b₁.den + b₁.num * a₁.den : Int) * ((a₂.den * b₂.den : Nat) : Int) =
       (a₂.num * b₂.den + b₂.num * a₂.den : Int) * ((a₁.den * b₁.den : Nat) : Int)
  have ha' : a₁.num * (a₂.den : Int) = a₂.num * (a₁.den : Int) := ha
  have hb' : b₁.num * (b₂.den : Int) = b₂.num * (b₁.den : Int) := hb
  simp only [Int.ofNat_mul, Int.add_mul]
  calc
    a₁.num * b₁.den * (a₂.den * b₂.den) + b₁.num * a₁.den * (a₂.den * b₂.den)
        = (a₁.num * a₂.den) * (b₁.den * b₂.den) + (b₁.num * b₂.den) * (a₁.den * a₂.den) := by
            simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
    _ = (a₂.num * a₁.den) * (b₁.den * b₂.den) + (b₂.num * b₁.den) * (a₁.den * a₂.den) := by
            rw [ha', hb']
    _ = a₂.num * b₂.den * (a₁.den * b₁.den) + b₂.num * a₂.den * (a₁.den * b₁.den) := by
            simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]

private theorem preNeg_compat {a₁ a₂ : PreRat} (ha : a₁ ≈ a₂) : preNeg a₁ ≈ preNeg a₂ := by
  show (-a₁.num) * (a₂.den : Int) = (-a₂.num) * (a₁.den : Int)
  have ha' : a₁.num * (a₂.den : Int) = a₂.num * (a₁.den : Int) := ha
  rw [Int.neg_mul, Int.neg_mul, ha']

private theorem preMul_compat {a₁ a₂ b₁ b₂ : PreRat}
    (ha : a₁ ≈ a₂) (hb : b₁ ≈ b₂) : preMul a₁ b₁ ≈ preMul a₂ b₂ := by
  show (a₁.num * b₁.num) * ((a₂.den * b₂.den : Nat) : Int) =
       (a₂.num * b₂.num) * ((a₁.den * b₁.den : Nat) : Int)
  have ha' : a₁.num * (a₂.den : Int) = a₂.num * (a₁.den : Int) := ha
  have hb' : b₁.num * (b₂.den : Int) = b₂.num * (b₁.den : Int) := hb
  rw [Int.ofNat_mul, Int.ofNat_mul]
  calc
    (a₁.num * b₁.num) * ((a₂.den : Int) * (b₂.den : Int))
        = (a₁.num * (a₂.den : Int)) * (b₁.num * (b₂.den : Int)) := by ac_rfl
    _ = (a₂.num * (a₁.den : Int)) * (b₂.num * (b₁.den : Int)) := by rw [ha', hb']
    _ = (a₂.num * b₂.num) * ((a₁.den : Int) * (b₁.den : Int)) := by ac_rfl

private theorem preInv_spec (a : PreRat) (hnz : a.num ≠ 0) :
    preMul a (preInv a) ≈ ⟨1, 1, by omega⟩ := by
  show a.num * (preInv a).num * (1 : Int) = (1 : Int) * ((a.den * (preInv a).den : Nat) : Int)
  unfold preInv
  rw [dif_neg hnz]
  by_cases hpos : 0 < a.num
  · rw [dif_pos hpos]
    have hnat : (Int.natAbs a.num : Int) = a.num := Int.natAbs_of_nonneg (Int.le_of_lt hpos)
    rw [Int.mul_one, Int.one_mul, Int.ofNat_mul, hnat, Int.mul_comm]
  · rw [dif_neg hpos]
    have hneg : a.num ≤ 0 := Int.not_lt.mp hpos
    have hnat : (Int.natAbs a.num : Int) = -a.num := Int.ofNat_natAbs_of_nonpos hneg
    rw [Int.mul_one, Int.one_mul, Int.ofNat_mul, hnat, Int.mul_neg, Int.mul_neg, Int.mul_comm]

private theorem preInv_compat {a₁ a₂ : PreRat} (ha : a₁ ≈ a₂) : preInv a₁ ≈ preInv a₂ := by
  by_cases h1 : a₁.num = 0
  · have h2 : a₂.num = 0 := by
      have ha' : a₁.num * (a₂.den : Int) = a₂.num * (a₁.den : Int) := ha
      rw [h1, Int.zero_mul] at ha'
      have hd1 : (a₁.den : Int) ≠ 0 := Int.ofNat_ne_zero.mpr (Nat.ne_of_gt a₁.den_pos)
      rcases Int.mul_eq_zero.mp ha'.symm with h | h
      · exact h
      · exact absurd h hd1
    unfold preInv
    rw [dif_pos h1, dif_pos h2]
    exact Setoid.refl _
  · have h2 : a₂.num ≠ 0 := by
      intro h2z
      have ha' : a₁.num * (a₂.den : Int) = a₂.num * (a₁.den : Int) := ha
      rw [h2z, Int.zero_mul] at ha'
      have hd2 : (a₂.den : Int) ≠ 0 := Int.ofNat_ne_zero.mpr (Nat.ne_of_gt a₂.den_pos)
      rcases Int.mul_eq_zero.mp ha' with h | h
      · exact h1 h
      · exact hd2 h
    have s1 := preInv_spec a₁ h1
    have s2 := preInv_spec a₂ h2
    show (preInv a₁).num * ((preInv a₂).den : Int) = (preInv a₂).num * ((preInv a₁).den : Int)
    have hmul : a₁.num * a₂.num * ((preInv a₁).num * ((preInv a₂).den : Int)) =
                a₁.num * a₂.num * ((preInv a₂).num * ((preInv a₁).den : Int)) := by
      have ha' : a₁.num * (a₂.den : Int) = a₂.num * (a₁.den : Int) := ha
      have s1' : a₁.num * (preInv a₁).num = (a₁.den : Int) * ((preInv a₁).den : Int) := by
        change a₁.num * (preInv a₁).num * (1 : Int) = (1 : Int) * ((a₁.den * (preInv a₁).den : Nat) : Int) at s1
        simpa [Int.ofNat_mul, Int.mul_one, Int.one_mul] using s1
      have s2' : a₂.num * (preInv a₂).num = (a₂.den : Int) * ((preInv a₂).den : Int) := by
        change a₂.num * (preInv a₂).num * (1 : Int) = (1 : Int) * ((a₂.den * (preInv a₂).den : Nat) : Int) at s2
        simpa [Int.ofNat_mul, Int.mul_one, Int.one_mul] using s2
      calc
        a₁.num * a₂.num * ((preInv a₁).num * ((preInv a₂).den : Int))
            = (a₁.num * (preInv a₁).num) * (a₂.num * ((preInv a₂).den : Int)) := by ac_rfl
        _ = ((a₁.den : Int) * ((preInv a₁).den : Int)) * (a₂.num * ((preInv a₂).den : Int)) := by rw [s1']
        _ = (a₂.num * (a₁.den : Int)) * (((preInv a₁).den : Int) * ((preInv a₂).den : Int)) := by ac_rfl
        _ = (a₁.num * (a₂.den : Int)) * (((preInv a₁).den : Int) * ((preInv a₂).den : Int)) := by rw [← ha']
        _ = ((a₂.den : Int) * ((preInv a₂).den : Int)) * (a₁.num * ((preInv a₁).den : Int)) := by ac_rfl
        _ = (a₂.num * (preInv a₂).num) * (a₁.num * ((preInv a₁).den : Int)) := by rw [← s2']
        _ = a₁.num * a₂.num * ((preInv a₂).num * ((preInv a₁).den : Int)) := by ac_rfl
    have hnz : a₁.num * a₂.num ≠ 0 := Int.mul_ne_zero h1 h2
    rw [Int.mul_comm (a₁.num * a₂.num), Int.mul_comm (a₁.num * a₂.num)] at hmul
    exact int_mul_cancel_right hnz hmul

private theorem preLe_compat_left {a₁ a₂ b : PreRat} (ha : a₁ ≈ a₂) (h : preLe a₁ b) : preLe a₂ b := by
  unfold preLe at h ⊢
  have ha' : a₁.num * (a₂.den : Int) = a₂.num * (a₁.den : Int) := ha
  have hd1 : (0 : Int) < (a₁.den : Int) := Int.ofNat_pos.mpr a₁.den_pos
  have hscaled : (a₂.num * (b.den : Int)) * (a₁.den : Int) ≤ (b.num * (a₂.den : Int)) * (a₁.den : Int) := by
    calc
      (a₂.num * (b.den : Int)) * (a₁.den : Int)
          = (a₂.num * (a₁.den : Int)) * (b.den : Int) := by ac_rfl
      _ = (a₁.num * (a₂.den : Int)) * (b.den : Int) := by rw [← ha']
      _ = (a₁.num * (b.den : Int)) * (a₂.den : Int) := by ac_rfl
      _ ≤ (b.num * (a₁.den : Int)) * (a₂.den : Int) :=
          Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt (Int.ofNat_pos.mpr a₂.den_pos))
      _ = (b.num * (a₂.den : Int)) * (a₁.den : Int) := by ac_rfl
  exact Int.le_of_mul_le_mul_right hscaled hd1

private theorem preLe_compat {a₁ a₂ b₁ b₂ : PreRat}
    (ha : a₁ ≈ a₂) (hb : b₁ ≈ b₂) : preLe a₁ b₁ = preLe a₂ b₂ := by
  apply propext
  constructor
  · intro h
    have h1 := preLe_compat_left ha h
    unfold preLe at h1 ⊢
    have hb' : b₁.num * (b₂.den : Int) = b₂.num * (b₁.den : Int) := hb
    have hd1 : (0 : Int) < (b₁.den : Int) := Int.ofNat_pos.mpr b₁.den_pos
    have hscaled : (a₂.num * (b₂.den : Int)) * (b₁.den : Int) ≤ (b₂.num * (a₂.den : Int)) * (b₁.den : Int) := by
      calc
        (a₂.num * (b₂.den : Int)) * (b₁.den : Int)
            = (a₂.num * (b₁.den : Int)) * (b₂.den : Int) := by ac_rfl
        _ ≤ (b₁.num * (a₂.den : Int)) * (b₂.den : Int) :=
            Int.mul_le_mul_of_nonneg_right h1 (Int.le_of_lt (Int.ofNat_pos.mpr b₂.den_pos))
        _ = (b₁.num * (b₂.den : Int)) * (a₂.den : Int) := by ac_rfl
        _ = (b₂.num * (b₁.den : Int)) * (a₂.den : Int) := by rw [hb']
        _ = (b₂.num * (a₂.den : Int)) * (b₁.den : Int) := by ac_rfl
    exact Int.le_of_mul_le_mul_right hscaled hd1
  · intro h
    have hb_symm : b₂ ≈ b₁ := Setoid.symm hb
    have ha_symm : a₂ ≈ a₁ := Setoid.symm ha
    have h1 := preLe_compat_left ha_symm h
    unfold preLe at h1 ⊢
    have hb' : b₂.num * (b₁.den : Int) = b₁.num * (b₂.den : Int) := hb_symm
    have hd2 : (0 : Int) < (b₂.den : Int) := Int.ofNat_pos.mpr b₂.den_pos
    have hscaled : (a₁.num * (b₁.den : Int)) * (b₂.den : Int) ≤ (b₁.num * (a₁.den : Int)) * (b₂.den : Int) := by
      calc
        (a₁.num * (b₁.den : Int)) * (b₂.den : Int)
            = (a₁.num * (b₂.den : Int)) * (b₁.den : Int) := by ac_rfl
        _ ≤ (b₂.num * (a₁.den : Int)) * (b₁.den : Int) :=
            Int.mul_le_mul_of_nonneg_right h1 (Int.le_of_lt (Int.ofNat_pos.mpr b₁.den_pos))
        _ = (b₂.num * (b₁.den : Int)) * (a₁.den : Int) := by ac_rfl
        _ = (b₁.num * (b₂.den : Int)) * (a₁.den : Int) := by rw [hb']
        _ = (b₁.num * (a₁.den : Int)) * (b₂.den : Int) := by ac_rfl
    exact Int.le_of_mul_le_mul_right hscaled hd2

def add : RatQ → RatQ → RatQ :=
  Quotient.lift₂ (fun a b => Quotient.mk preRatSetoid (preAdd a b))
    (fun _ _ _ _ ha hb => Quotient.sound (preAdd_compat ha hb))

def neg : RatQ → RatQ :=
  Quotient.lift (fun a => Quotient.mk preRatSetoid (preNeg a))
    (fun _ _ ha => Quotient.sound (preNeg_compat ha))

def mul : RatQ → RatQ → RatQ :=
  Quotient.lift₂ (fun a b => Quotient.mk preRatSetoid (preMul a b))
    (fun _ _ _ _ ha hb => Quotient.sound (preMul_compat ha hb))

def inv : RatQ → RatQ :=
  Quotient.lift (fun a => Quotient.mk preRatSetoid (preInv a))
    (fun _ _ ha => Quotient.sound (preInv_compat ha))

def le : RatQ → RatQ → Prop :=
  Quotient.lift₂ preLe (fun _ _ _ _ ha hb => preLe_compat ha hb)

instance : Add RatQ := ⟨add⟩
instance : Neg RatQ := ⟨neg⟩
instance : Sub RatQ := ⟨fun a b => add a (neg b)⟩
instance : Mul RatQ := ⟨mul⟩
instance : Div RatQ := ⟨fun a b => mul a (inv b)⟩
instance : LE RatQ := ⟨le⟩
instance : LT RatQ := ⟨fun a b => le a b ∧ ¬ le b a⟩

/-- Concrete `RatQ` forms a bona-fide `OrderedField`. -/
instance : OrderedField RatQ where
  zero := ofInt 0
  one := ofInt 1
  add_assoc := by
    intro a b c
    refine Quotient.inductionOn₃ a b c (fun a b c => Quotient.sound ?_)
    show ((a.num * b.den + b.num * a.den : Int) * c.den + c.num * ((a.den * b.den : Nat) : Int)) *
           ((a.den * (b.den * c.den) : Nat) : Int) =
         (a.num * ((b.den * c.den : Nat) : Int) + (b.num * c.den + c.num * b.den : Int) * a.den) *
           (((a.den * b.den) * c.den : Nat) : Int)
    simp only [Int.ofNat_mul, Int.add_mul, Int.mul_add]
    simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
    omega
  add_comm := by
    intro a b
    refine Quotient.inductionOn₂ a b (fun a b => Quotient.sound ?_)
    show (a.num * b.den + b.num * a.den : Int) * ((b.den * a.den : Nat) : Int) =
         (b.num * a.den + a.num * b.den : Int) * ((a.den * b.den : Nat) : Int)
    simp only [Int.ofNat_mul]
    rw [Int.add_comm (a.num * b.den), Int.mul_comm (b.den : Int) a.den]
  zero_add_raw := by
    intro a
    refine Quotient.inductionOn a (fun a => Quotient.sound ?_)
    show ((0 : Int) * a.den + a.num * ((1 : Nat) : Int)) * a.den = a.num * (((1 * a.den : Nat) : Int))
    simp
  add_left_neg_raw := by
    intro a
    refine Quotient.inductionOn a (fun a => Quotient.sound ?_)
    show ((-a.num) * a.den + a.num * a.den) * ((1 : Nat) : Int) = (0 : Int) * ((a.den * a.den : Nat) : Int)
    simp [Int.add_left_neg]
  mul_assoc := by
    intro a b c
    refine Quotient.inductionOn₃ a b c (fun a b c => Quotient.sound ?_)
    show (a.num * b.num * c.num) * ((a.den * (b.den * c.den) : Nat) : Int) =
         (a.num * (b.num * c.num)) * (((a.den * b.den) * c.den : Nat) : Int)
    simp only [Int.ofNat_mul]
    ac_rfl
  mul_comm := by
    intro a b
    refine Quotient.inductionOn₂ a b (fun a b => Quotient.sound ?_)
    show (a.num * b.num) * ((b.den * a.den : Nat) : Int) =
         (b.num * a.num) * ((a.den * b.den : Nat) : Int)
    simp only [Int.ofNat_mul]
    ac_rfl
  one_mul_raw := by
    intro a
    refine Quotient.inductionOn a (fun a => Quotient.sound ?_)
    show ((1 : Int) * a.num) * a.den = a.num * (((1 * a.den : Nat) : Int))
    simp
  left_distrib := by
    intro a b c
    refine Quotient.inductionOn₃ a b c (fun a b c => Quotient.sound ?_)
    show (a.num * (b.num * c.den + c.num * b.den)) * ((a.den * b.den * (a.den * c.den) : Nat) : Int) =
         ((a.num * b.num) * ((a.den * c.den : Nat) : Int) + (a.num * c.num) * ((a.den * b.den : Nat) : Int)) *
           ((a.den * (b.den * c.den) : Nat) : Int)
    simp only [Int.ofNat_mul, Int.mul_add, Int.add_mul]
    simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  sub_eq_add_neg := fun _ _ => rfl
  mul_one_div_cancel_raw := by
    intro a ha
    revert ha
    refine Quotient.inductionOn a (fun a ha => Quotient.sound ?_)
    have hnz : a.num ≠ 0 := by
      intro hz
      apply ha
      apply Quotient.sound
      show a.num * ((1 : Nat) : Int) = (0 : Int) * a.den
      rw [hz]; simp
    have hinv := preInv_spec a hnz
    have h1 : preMul ⟨1, 1, by omega⟩ (preInv a) ≈ preInv a := by
      show ((1 : Int) * (preInv a).num) * ((preInv a).den : Int) =
           (preInv a).num * (((1 * (preInv a).den : Nat) : Int))
      simp
    have h2 : preMul a (preMul ⟨1, 1, by omega⟩ (preInv a)) ≈ preMul a (preInv a) :=
      preMul_compat (preRatEquiv_refl a) h1
    exact Setoid.trans h2 hinv
  div_eq_mul_one_div_raw := by
    intro a b
    refine Quotient.inductionOn₂ a b (fun a b => Quotient.sound ?_)
    have h1 : preMul ⟨1, 1, by omega⟩ (preInv b) ≈ preInv b := by
      show ((1 : Int) * (preInv b).num) * ((preInv b).den : Int) =
           (preInv b).num * (((1 * (preInv b).den : Nat) : Int))
      simp
    exact preMul_compat (preRatEquiv_refl a) h1.symm
  zero_ne_one_raw := by
    intro h
    have heq := Quotient.exact h
    change (0 : Int) * ((1 : Nat) : Int) = (1 : Int) * ((1 : Nat) : Int) at heq
    omega
  le_refl := by
    intro a
    refine Quotient.inductionOn a (fun a => ?_)
    exact Int.le_refl _
  le_trans := by
    intro a b c
    refine Quotient.inductionOn₃ a b c (fun a b c hab hbc => ?_)
    change a.num * (b.den : Int) ≤ b.num * (a.den : Int) at hab
    change b.num * (c.den : Int) ≤ c.num * (b.den : Int) at hbc
    change a.num * (c.den : Int) ≤ c.num * (a.den : Int)
    have hbd : (0 : Int) < (b.den : Int) := Int.ofNat_pos.mpr b.den_pos
    apply Int.le_of_mul_le_mul_right _ hbd
    calc
      (a.num * (c.den : Int)) * (b.den : Int)
          = (a.num * (b.den : Int)) * (c.den : Int) := by ac_rfl
      _ ≤ (b.num * (a.den : Int)) * (c.den : Int) :=
          Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt (Int.ofNat_pos.mpr c.den_pos))
      _ = (b.num * (c.den : Int)) * (a.den : Int) := by ac_rfl
      _ ≤ (c.num * (b.den : Int)) * (a.den : Int) :=
          Int.mul_le_mul_of_nonneg_right hbc (Int.le_of_lt (Int.ofNat_pos.mpr a.den_pos))
      _ = (c.num * (a.den : Int)) * (b.den : Int) := by ac_rfl
  le_antisymm := by
    intro a b
    refine Quotient.inductionOn₂ a b (fun a b hab hba => Quotient.sound ?_)
    exact Int.le_antisymm hab hba
  le_total := by
    intro a b
    refine Quotient.inductionOn₂ a b (fun a b => ?_)
    exact Int.le_total _ _
  lt_iff_le_not_le := fun _ _ => Iff.rfl
  add_le_add_left := by
    intro a b hab c
    revert hab
    refine Quotient.inductionOn₃ a b c (fun a b c hab => ?_)
    change a.num * (b.den : Int) ≤ b.num * (a.den : Int) at hab
    change (c.num * a.den + a.num * c.den : Int) * ((c.den * b.den : Nat) : Int) ≤
           (c.num * b.den + b.num * c.den : Int) * ((c.den * a.den : Nat) : Int)
    simp only [Int.ofNat_mul, Int.add_mul]
    have h1 : (c.num * a.den) * (c.den * b.den : Int) = (c.num * b.den) * (c.den * a.den : Int) := by ac_rfl
    have h2 : (a.num * c.den) * (c.den * b.den : Int) ≤ (b.num * c.den) * (c.den * a.den : Int) := by
      have hcd : (0 : Int) ≤ (c.den : Int) * (c.den : Int) :=
        Int.mul_nonneg (Int.le_of_lt (Int.ofNat_pos.mpr c.den_pos)) (Int.le_of_lt (Int.ofNat_pos.mpr c.den_pos))
      calc
        (a.num * c.den) * (c.den * b.den : Int)
            = (a.num * b.den) * (c.den * c.den : Int) := by ac_rfl
        _ ≤ (b.num * a.den) * (c.den * c.den : Int) := Int.mul_le_mul_of_nonneg_right hab hcd
        _ = (b.num * c.den) * (c.den * a.den : Int) := by ac_rfl
    rw [h1]
    exact Int.add_le_add_left h2 _
  mul_pos_raw := by
    intro a b
    refine Quotient.inductionOn₂ a b (fun a b ha hb => ?_)
    have ha_gt : (0 : Int) < a.num := by
      rcases ha with ⟨hle, hnle⟩
      change (0 : Int) * a.den ≤ a.num * ((1 : Nat) : Int) at hle
      change ¬ (a.num * ((1 : Nat) : Int) ≤ (0 : Int) * a.den) at hnle
      omega
    have hb_gt : (0 : Int) < b.num := by
      rcases hb with ⟨hle, hnle⟩
      change (0 : Int) * b.den ≤ b.num * ((1 : Nat) : Int) at hle
      change ¬ (b.num * ((1 : Nat) : Int) ≤ (0 : Int) * b.den) at hnle
      omega
    have hprod : (0 : Int) < a.num * b.num := Int.mul_pos ha_gt hb_gt
    constructor
    · change (0 : Int) * ((a.den * b.den : Nat) : Int) ≤ (a.num * b.num) * ((1 : Nat) : Int)
      simpa [Int.zero_mul, Int.mul_one] using Int.le_of_lt hprod
    · intro hle
      change (a.num * b.num) * ((1 : Nat) : Int) ≤ (0 : Int) * ((a.den * b.den : Nat) : Int) at hle
      simp [Int.mul_one, Int.zero_mul] at hle
      exact (Int.not_lt.mpr hle) hprod
  zero_lt_one_raw := by
    constructor
    · change (0 : Int) * ((1 : Nat) : Int) ≤ (1 : Int) * ((1 : Nat) : Int); omega
    · intro hle
      change (1 : Int) * ((1 : Nat) : Int) ≤ (0 : Int) * ((1 : Nat) : Int) at hle
      omega

end RatQ

end NSSingularityProofs
