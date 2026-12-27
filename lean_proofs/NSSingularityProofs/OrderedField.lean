/-
Copyright (c) 2026 Navier-Stokes Singularity Research.
Pure Lean 4 (Init-only, zero Mathlib, complete proofs without incomplete placeholders, zero custom axioms)
linearly ordered field interface and elementary arithmetic/order lemmas.
-/

namespace NSSingularityProofs

/-- Linearly ordered field over Lean 4 core arithmetic and order classes. -/
class OrderedField (K : Type) extends
    Add K, Sub K, Mul K, Div K, Neg K, LE K, LT K where
  zero : K
  one : K
  add_assoc : ∀ a b c : K, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : K, a + b = b + a
  zero_add_raw : ∀ a : K, zero + a = a
  add_left_neg_raw : ∀ a : K, (-a) + a = zero
  mul_assoc : ∀ a b c : K, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : K, a * b = b * a
  one_mul_raw : ∀ a : K, one * a = a
  left_distrib : ∀ a b c : K, a * (b + c) = a * b + a * c
  sub_eq_add_neg : ∀ a b : K, a - b = a + (-b)
  mul_one_div_cancel_raw : ∀ a : K, a ≠ zero → a * (one / a) = one
  div_eq_mul_one_div_raw : ∀ a b : K, a / b = a * (one / b)
  zero_ne_one_raw : zero ≠ one
  le_refl : ∀ a : K, a ≤ a
  le_trans : ∀ a b c : K, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ a b : K, a ≤ b → b ≤ a → a = b
  le_total : ∀ a b : K, a ≤ b ∨ b ≤ a
  lt_iff_le_not_le : ∀ a b : K, a < b ↔ a ≤ b ∧ ¬ b ≤ a
  add_le_add_left : ∀ a b : K, a ≤ b → ∀ c : K, c + a ≤ c + b
  mul_pos_raw : ∀ a b : K, zero < a → zero < b → zero < a * b
  zero_lt_one_raw : zero < one

instance (K : Type) [OrderedField K] : OfNat K 0 := ⟨OrderedField.zero⟩
instance (K : Type) [OrderedField K] : OfNat K 1 := ⟨OrderedField.one⟩

namespace OrderedField

variable {K : Type} [OrderedField K]

theorem zero_add (a : K) : (0 : K) + a = a := OrderedField.zero_add_raw a
theorem add_left_neg (a : K) : (-a) + a = (0 : K) := OrderedField.add_left_neg_raw a
theorem one_mul (a : K) : (1 : K) * a = a := OrderedField.one_mul_raw a
theorem mul_one_div_cancel (a : K) (ha : a ≠ (0 : K)) : a * ((1 : K) / a) = (1 : K) :=
  OrderedField.mul_one_div_cancel_raw a ha
theorem div_eq_mul_one_div (a b : K) : a / b = a * ((1 : K) / b) :=
  OrderedField.div_eq_mul_one_div_raw a b
theorem zero_ne_one : (0 : K) ≠ (1 : K) := OrderedField.zero_ne_one_raw
theorem mul_pos (a b : K) (ha : (0 : K) < a) (hb : (0 : K) < b) : (0 : K) < a * b :=
  OrderedField.mul_pos_raw a b ha hb
theorem zero_lt_one : (0 : K) < (1 : K) := OrderedField.zero_lt_one_raw

theorem add_zero (a : K) : a + 0 = a := by
  rw [add_comm, zero_add]

theorem add_right_neg (a : K) : a + (-a) = 0 := by
  rw [add_comm, add_left_neg]

theorem mul_one (a : K) : a * 1 = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : K) : (a + b) * c = a * c + b * c := by
  rw [mul_comm (a + b) c, left_distrib, mul_comm c a, mul_comm c b]

theorem add_left_cancel {a b c : K} (h : c + a = c + b) : a = b := by
  have h1 : (-c) + (c + a) = (-c) + (c + b) := congrArg ((-c) + ·) h
  rw [← add_assoc, ← add_assoc, add_left_neg, zero_add, zero_add] at h1
  exact h1

theorem zero_mul (a : K) : (0 : K) * a = 0 := by
  have h : (0 : K) * a + (0 : K) * a = (0 : K) * a + 0 := by
    calc
      (0 : K) * a + (0 : K) * a = ((0 : K) + 0) * a := by rw [← right_distrib]
      _ = (0 : K) * a := by rw [zero_add]
      _ = (0 : K) * a + 0 := by rw [add_zero]
  exact add_left_cancel h

theorem mul_zero (a : K) : a * (0 : K) = 0 := by
  rw [mul_comm, zero_mul]

theorem neg_mul (a b : K) : (-a) * b = -(a * b) := by
  have h : a * b + (-a) * b = a * b + (-(a * b)) := by
    calc
      a * b + (-a) * b = (a + (-a)) * b := by rw [← right_distrib]
      _ = (0 : K) * b := by rw [add_right_neg]
      _ = 0 := zero_mul b
      _ = a * b + (-(a * b)) := by rw [add_right_neg]
  exact add_left_cancel h

theorem mul_neg (a b : K) : a * (-b) = -(a * b) := by
  rw [mul_comm, neg_mul, mul_comm]

theorem neg_neg (a : K) : -(-a) = a := by
  have h : (-a) + (-(-a)) = (-a) + a := by
    rw [add_right_neg, add_left_neg]
  exact add_left_cancel h

theorem le_of_lt {a b : K} (h : a < b) : a ≤ b :=
  ((lt_iff_le_not_le a b).1 h).1

theorem not_le_of_lt {a b : K} (h : a < b) : ¬ b ≤ a :=
  ((lt_iff_le_not_le a b).1 h).2

theorem lt_irrefl (a : K) : ¬ a < a := fun h =>
  (not_le_of_lt h) (le_refl a)

theorem ne_of_lt {a b : K} (h : a < b) : a ≠ b := fun heq => by
  subst heq
  exact lt_irrefl a h

theorem ne_of_gt {a b : K} (h : a < b) : b ≠ a := fun heq =>
  ne_of_lt h heq.symm

theorem lt_of_le_of_lt {a b c : K} (hab : a ≤ b) (hbc : b < c) : a < c := by
  rw [lt_iff_le_not_le]
  refine ⟨le_trans a b c hab (le_of_lt hbc), ?_⟩
  intro hca
  exact (not_le_of_lt hbc) (le_trans c a b hca hab)

theorem lt_of_lt_of_le {a b c : K} (hab : a < b) (hbc : b ≤ c) : a < c := by
  rw [lt_iff_le_not_le]
  refine ⟨le_trans a b c (le_of_lt hab) hbc, ?_⟩
  intro hca
  exact (not_le_of_lt hab) (le_trans b c a hbc hca)

theorem lt_trans {a b c : K} (hab : a < b) (hbc : b < c) : a < c :=
  lt_of_lt_of_le hab (le_of_lt hbc)

instance : Trans (α := K) (β := K) (γ := K) LE.le LE.le LE.le := ⟨fun h1 h2 => le_trans _ _ _ h1 h2⟩
instance : Trans (α := K) (β := K) (γ := K) LT.lt LT.lt LT.lt := ⟨lt_trans⟩
instance : Trans (α := K) (β := K) (γ := K) LE.le LT.lt LT.lt := ⟨lt_of_le_of_lt⟩
instance : Trans (α := K) (β := K) (γ := K) LT.lt LE.le LT.lt := ⟨lt_of_lt_of_le⟩

theorem add_le_add_right {a b : K} (h : a ≤ b) (c : K) : a + c ≤ b + c := by
  rw [add_comm a c, add_comm b c]
  exact add_le_add_left a b h c

theorem add_le_add {a b c d : K} (hab : a ≤ b) (hcd : c ≤ d) : a + c ≤ b + d :=
  le_trans _ _ _ (add_le_add_right hab c) (add_le_add_left c d hcd b)

theorem add_lt_add_left {a b : K} (h : a < b) (c : K) : c + a < c + b := by
  rw [lt_iff_le_not_le]
  refine ⟨add_le_add_left a b (le_of_lt h) c, ?_⟩
  intro hcb
  have h1 : (-c) + (c + b) ≤ (-c) + (c + a) := add_le_add_left _ _ hcb (-c)
  rw [← add_assoc, ← add_assoc, add_left_neg, zero_add, zero_add] at h1
  exact (not_le_of_lt h) h1

theorem add_lt_add_right {a b : K} (h : a < b) (c : K) : a + c < b + c := by
  rw [add_comm a c, add_comm b c]
  exact add_lt_add_left h c

theorem add_lt_add_of_le_of_lt {a b c d : K} (hab : a ≤ b) (hcd : c < d) : a + c < b + d :=
  lt_of_le_of_lt (add_le_add_right hab c) (add_lt_add_left hcd b)

theorem add_lt_add_of_lt_of_le {a b c d : K} (hab : a < b) (hcd : c ≤ d) : a + c < b + d :=
  lt_of_lt_of_le (add_lt_add_right hab c) (add_le_add_left c d hcd b)

theorem sub_le_sub_right {a b : K} (h : a ≤ b) (c : K) : a - c ≤ b - c := by
  rw [sub_eq_add_neg, sub_eq_add_neg]
  exact add_le_add_right h (-c)

theorem sub_lt_sub_right {a b : K} (h : a < b) (c : K) : a - c < b - c := by
  rw [sub_eq_add_neg, sub_eq_add_neg]
  exact add_lt_add_right h (-c)

theorem le_iff_sub_nonneg (a b : K) : a ≤ b ↔ 0 ≤ b - a := by
  constructor
  · intro h
    have h1 := add_le_add_right h (-a)
    rw [add_right_neg, ← sub_eq_add_neg] at h1
    exact h1
  · intro h
    have h1 := add_le_add_right h a
    rw [zero_add, sub_eq_add_neg, add_assoc, add_left_neg, add_zero] at h1
    exact h1

theorem lt_iff_sub_pos (a b : K) : a < b ↔ 0 < b - a := by
  constructor
  · intro h
    have h1 := add_lt_add_right h (-a)
    rw [add_right_neg, ← sub_eq_add_neg] at h1
    exact h1
  · intro h
    have h1 := add_lt_add_right h a
    rw [zero_add, sub_eq_add_neg, add_assoc, add_left_neg, add_zero] at h1
    exact h1

theorem sub_neg_iff_lt (a b : K) : a - b < 0 ↔ a < b := by
  constructor
  · intro h
    have h1 := add_lt_add_right h b
    rw [zero_add, sub_eq_add_neg, add_assoc, add_left_neg, add_zero] at h1
    exact h1
  · intro h
    have h1 := add_lt_add_right h (-b)
    rw [add_right_neg, ← sub_eq_add_neg] at h1
    exact h1

theorem mul_nonneg {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) : (0 : K) ≤ a * b := by
  rcases (lt_iff_le_not_le 0 a).2 |> fun _ => le_total a 0 with ha0 | h0a
  · have haeq : a = 0 := le_antisymm a 0 ha0 ha
    rw [haeq, zero_mul]
    exact le_refl 0
  · by_cases ha_eq : a = 0
    · rw [ha_eq, zero_mul]
      exact le_refl 0
    · have ha_pos : (0 : K) < a := by
        rw [lt_iff_le_not_le]
        refine ⟨ha, fun hle => ha_eq (le_antisymm a 0 hle ha)⟩
      by_cases hb_eq : b = 0
      · rw [hb_eq, mul_zero]
        exact le_refl 0
      · have hb_pos : (0 : K) < b := by
          rw [lt_iff_le_not_le]
          refine ⟨hb, fun hle => hb_eq (le_antisymm b 0 hle hb)⟩
        exact le_of_lt (mul_pos a b ha_pos hb_pos)

theorem mul_le_mul_of_nonneg_left {a b c : K} (h : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b := by
  rw [le_iff_sub_nonneg] at h ⊢
  have heq : c * b - c * a = c * (b - a) := by
    rw [sub_eq_add_neg, sub_eq_add_neg, left_distrib, mul_neg]
  rw [heq]
  exact mul_nonneg hc h

theorem mul_le_mul_of_nonneg_right {a b c : K} (h : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  rw [mul_comm a c, mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem mul_lt_mul_of_pos_left {a b c : K} (h : a < b) (hc : 0 < c) : c * a < c * b := by
  rw [lt_iff_sub_pos] at h ⊢
  have heq : c * b - c * a = c * (b - a) := by
    rw [sub_eq_add_neg, sub_eq_add_neg, left_distrib, mul_neg]
  rw [heq]
  exact mul_pos c (b - a) hc h

theorem mul_lt_mul_of_pos_right {a b c : K} (h : a < b) (hc : 0 < c) : a * c < b * c := by
  rw [mul_comm a c, mul_comm b c]
  exact mul_lt_mul_of_pos_left h hc

theorem one_div_mul_cancel {a : K} (ha : a ≠ 0) : ((1 : K) / a) * a = 1 := by
  rw [mul_comm]
  exact mul_one_div_cancel a ha

theorem one_div_pos {a : K} (ha : 0 < a) : (0 : K) < (1 : K) / a := by
  rcases le_total ((1 : K) / a) 0 with hle | hge
  · exfalso
    have hmul : ((1 : K) / a) * a ≤ 0 * a := mul_le_mul_of_nonneg_right hle (le_of_lt ha)
    rw [one_div_mul_cancel (ne_of_gt ha), zero_mul] at hmul
    exact (not_le_of_lt zero_lt_one) hmul
  · by_cases heq : (1 : K) / a = 0
    · exfalso
      have h1 : (1 : K) = 0 := by
        calc
          (1 : K) = ((1 : K) / a) * a := (one_div_mul_cancel (ne_of_gt ha)).symm
          _ = 0 * a := by rw [heq]
          _ = 0 := zero_mul a
      exact zero_ne_one h1.symm
    · rw [lt_iff_le_not_le]
      exact ⟨hge, fun hle => heq (le_antisymm _ 0 hle hge)⟩

theorem div_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : (0 : K) < a / b := by
  rw [div_eq_mul_one_div]
  exact mul_pos a ((1 : K) / b) ha (one_div_pos hb)

theorem div_mul_cancel (a : K) {b : K} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [div_eq_mul_one_div, mul_assoc, one_div_mul_cancel hb, mul_one]

theorem mul_div_cancel (a : K) {b : K} (hb : b ≠ 0) : a * (b / b) = a := by
  rw [div_eq_mul_one_div b b, mul_one_div_cancel b hb, mul_one]

theorem div_le_iff {a b c : K} (hc : 0 < c) : a / c ≤ b ↔ a ≤ b * c := by
  constructor
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt hc)
    rw [div_mul_cancel a (ne_of_gt hc)] at h1
    exact h1
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt (one_div_pos hc))
    rw [← div_eq_mul_one_div, mul_assoc, mul_comm c _, one_div_mul_cancel (ne_of_gt hc), mul_one] at h1
    exact h1

theorem le_div_iff {a b c : K} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  constructor
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt hc)
    rw [div_mul_cancel b (ne_of_gt hc)] at h1
    exact h1
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt (one_div_pos hc))
    rw [mul_assoc, ← div_eq_mul_one_div c c, mul_div_cancel a (ne_of_gt hc)] at h1
    rw [← div_eq_mul_one_div b c] at h1
    exact h1

theorem div_lt_iff {a b c : K} (hc : 0 < c) : a / c < b ↔ a < b * c := by
  constructor
  · intro h
    have h1 := mul_lt_mul_of_pos_right h hc
    rw [div_mul_cancel a (ne_of_gt hc)] at h1
    exact h1
  · intro h
    have h1 := mul_lt_mul_of_pos_right h (one_div_pos hc)
    rw [← div_eq_mul_one_div, mul_assoc, mul_comm c _, one_div_mul_cancel (ne_of_gt hc), mul_one] at h1
    exact h1

theorem lt_div_iff {a b c : K} (hc : 0 < c) : a < b / c ↔ a * c < b := by
  constructor
  · intro h
    have h1 := mul_lt_mul_of_pos_right h hc
    rw [div_mul_cancel b (ne_of_gt hc)] at h1
    exact h1
  · intro h
    have h1 := mul_lt_mul_of_pos_right h (one_div_pos hc)
    rw [mul_assoc, ← div_eq_mul_one_div c c, mul_div_cancel a (ne_of_gt hc)] at h1
    rw [← div_eq_mul_one_div b c] at h1
    exact h1

theorem one_div_le_one_div {a b : K} (ha : 0 < a) (hb : 0 < b) (hab : a ≤ b) :
    (1 : K) / b ≤ (1 : K) / a := by
  rw [div_le_iff hb, mul_comm ((1 : K) / a) b, ← div_eq_mul_one_div b a, le_div_iff ha, one_mul]
  exact hab

theorem one_div_lt_one_div {a b : K} (ha : 0 < a) (hb : 0 < b) (hab : a < b) :
    (1 : K) / b < (1 : K) / a := by
  rw [div_lt_iff hb, mul_comm ((1 : K) / a) b, ← div_eq_mul_one_div b a, lt_div_iff ha, one_mul]
  exact hab

/-- Canonical embedding of natural numbers into `K`. -/
def natCast (K : Type) [OrderedField K] : Nat → K
  | 0 => 0
  | n + 1 => natCast K n + 1

@[simp] theorem natCast_zero : natCast K 0 = 0 := rfl
@[simp] theorem natCast_succ (n : Nat) : natCast K (n + 1) = natCast K n + 1 := rfl

theorem natCast_one : natCast K 1 = 1 := by
  simp [natCast, zero_add]

theorem natCast_add (m n : Nat) : natCast K (m + n) = natCast K m + natCast K n := by
  induction n with
  | zero => simp [add_zero]
  | succ n ih =>
      rw [Nat.add_succ, natCast_succ, ih, natCast_succ, add_assoc]

theorem natCast_mul (m n : Nat) : natCast K (m * n) = natCast K m * natCast K n := by
  induction n with
  | zero => simp [mul_zero]
  | succ n ih =>
      rw [Nat.mul_succ, natCast_add, ih, natCast_succ, left_distrib, mul_one]

theorem natCast_nonneg (n : Nat) : (0 : K) ≤ natCast K n := by
  induction n with
  | zero => exact le_refl 0
  | succ n ih =>
      rw [natCast_succ]
      have h1 : (0 : K) + 0 ≤ natCast K n + 1 := add_le_add ih (le_of_lt zero_lt_one)
      rw [zero_add] at h1
      exact h1

theorem natCast_pos {n : Nat} (hn : 0 < n) : (0 : K) < natCast K n := by
  cases n with
  | zero => omega
  | succ m =>
      rw [natCast_succ]
      have h := add_lt_add_of_le_of_lt (natCast_nonneg (K := K) m) (zero_lt_one (K := K))
      rw [zero_add] at h
      exact h

theorem natCast_le_natCast {m n : Nat} (h : m ≤ n) : natCast K m ≤ natCast K n := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [natCast_add]
  have h1 := add_le_add_left (0 : K) (natCast K k) (natCast_nonneg k) (natCast K m)
  rw [add_zero] at h1
  exact h1

theorem natCast_lt_natCast {m n : Nat} (h : m < n) : natCast K m < natCast K n := by
  obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le (Nat.succ_le_of_lt h)
  have heq : n = m + (k + 1) := by omega
  rw [heq, natCast_add]
  have hpos : (0 : K) < natCast K (k + 1) := natCast_pos (by omega)
  have h1 := add_lt_add_left hpos (natCast K m)
  rw [add_zero] at h1
  exact h1

/-- Non-negative rational embedded into any `OrderedField K`. -/
def ratPos (K : Type) [OrderedField K] (p q : Nat) : K :=
  natCast K p / natCast K q

theorem ratPos_pos {p q : Nat} (hp : 0 < p) (hq : 0 < q) : (0 : K) < ratPos K p q :=
  div_pos (natCast_pos hp) (natCast_pos hq)

theorem ratPos_le_ratPos {p₁ q₁ p₂ q₂ : Nat} (hq₁ : 0 < q₁) (hq₂ : 0 < q₂)
    (h : p₁ * q₂ ≤ p₂ * q₁) : ratPos K p₁ q₁ ≤ ratPos K p₂ q₂ := by
  unfold ratPos
  have hq1_pos : (0 : K) < natCast K q₁ := natCast_pos hq₁
  have hq2_pos : (0 : K) < natCast K q₂ := natCast_pos hq₂
  rw [div_le_iff hq1_pos, div_eq_mul_one_div (natCast K p₂), mul_assoc,
      mul_comm ((1 : K) / natCast K q₂) (natCast K q₁), ← mul_assoc,
      ← div_eq_mul_one_div _ (natCast K q₂), le_div_iff hq2_pos]
  have h_le : natCast K (p₁ * q₂) ≤ natCast K (p₂ * q₁) := natCast_le_natCast h
  rwa [natCast_mul, natCast_mul] at h_le

theorem ratPos_lt_ratPos {p₁ q₁ p₂ q₂ : Nat} (hq₁ : 0 < q₁) (hq₂ : 0 < q₂)
    (h : p₁ * q₂ < p₂ * q₁) : ratPos K p₁ q₁ < ratPos K p₂ q₂ := by
  unfold ratPos
  have hq1_pos : (0 : K) < natCast K q₁ := natCast_pos hq₁
  have hq2_pos : (0 : K) < natCast K q₂ := natCast_pos hq₂
  rw [div_lt_iff hq1_pos, div_eq_mul_one_div (natCast K p₂), mul_assoc,
      mul_comm ((1 : K) / natCast K q₂) (natCast K q₁), ← mul_assoc,
      ← div_eq_mul_one_div _ (natCast K q₂), lt_div_iff hq2_pos]
  have h_lt : natCast K (p₁ * q₂) < natCast K (p₂ * q₁) := natCast_lt_natCast h
  rwa [natCast_mul, natCast_mul] at h_lt

theorem mul_left_comm (a b c : K) : a * (b * c) = b * (a * c) := by
  rw [← mul_assoc, mul_comm a b, mul_assoc]

theorem one_div_mul_one_div {a b : K} (ha : a ≠ 0) (hb : b ≠ 0) :
    ((1 : K) / a) * ((1 : K) / b) = (1 : K) / (a * b) := by
  have hab : a * b ≠ 0 := by
    intro h
    have h1 : ((1 : K) / a) * (a * b) = ((1 : K) / a) * 0 := congrArg (((1 : K) / a) * ·) h
    rw [← mul_assoc, one_div_mul_cancel ha, one_mul, mul_zero] at h1
    exact hb h1
  have hprod : (a * b) * (((1 : K) / a) * ((1 : K) / b)) = 1 := by
    calc
      (a * b) * (((1 : K) / a) * ((1 : K) / b))
          = a * (b * (((1 : K) / a) * ((1 : K) / b))) := mul_assoc _ _ _
      _ = a * (((1 : K) / a) * (b * ((1 : K) / b))) := by rw [mul_left_comm b ((1 : K) / a) ((1 : K) / b)]
      _ = a * (((1 : K) / a) * 1) := by rw [mul_one_div_cancel b hb]
      _ = a * ((1 : K) / a) := by rw [mul_one]
      _ = 1 := mul_one_div_cancel a ha
  calc
    ((1 : K) / a) * ((1 : K) / b)
        = (1 : K) * (((1 : K) / a) * ((1 : K) / b)) := (one_mul _).symm
    _ = (((1 : K) / (a * b)) * (a * b)) * (((1 : K) / a) * ((1 : K) / b)) := by rw [one_div_mul_cancel hab]
    _ = ((1 : K) / (a * b)) * ((a * b) * (((1 : K) / a) * ((1 : K) / b))) := mul_assoc _ _ _
    _ = ((1 : K) / (a * b)) * 1 := by rw [hprod]
    _ = (1 : K) / (a * b) := mul_one _

theorem ratPos_mul {p₁ q₁ p₂ q₂ : Nat} (hq₁ : 0 < q₁) (hq₂ : 0 < q₂) :
    ratPos K p₁ q₁ * ratPos K p₂ q₂ = ratPos K (p₁ * p₂) (q₁ * q₂) := by
  unfold ratPos
  have h1 : (natCast K q₁ : K) ≠ 0 := ne_of_gt (natCast_pos hq₁)
  have h2 : (natCast K q₂ : K) ≠ 0 := ne_of_gt (natCast_pos hq₂)
  rw [natCast_mul p₁ p₂, natCast_mul q₁ q₂]
  rw [div_eq_mul_one_div (natCast K p₁), div_eq_mul_one_div (natCast K p₂),
      div_eq_mul_one_div (natCast K p₁ * natCast K p₂)]
  calc
    (natCast K p₁ * ((1 : K) / natCast K q₁)) * (natCast K p₂ * ((1 : K) / natCast K q₂))
        = natCast K p₁ * ((((1 : K) / natCast K q₁) * natCast K p₂) * ((1 : K) / natCast K q₂)) := by
            rw [mul_assoc, ← mul_assoc ((1 : K) / natCast K q₁)]
    _ = natCast K p₁ * ((natCast K p₂ * ((1 : K) / natCast K q₁)) * ((1 : K) / natCast K q₂)) := by
            rw [mul_comm ((1 : K) / natCast K q₁) (natCast K p₂)]
    _ = (natCast K p₁ * natCast K p₂) * (((1 : K) / natCast K q₁) * ((1 : K) / natCast K q₂)) := by
            rw [mul_assoc (natCast K p₂), ← mul_assoc (natCast K p₁)]
    _ = (natCast K p₁ * natCast K p₂) * ((1 : K) / (natCast K q₁ * natCast K q₂)) := by
            rw [one_div_mul_one_div h1 h2]

theorem ratPos_one (p : Nat) : ratPos K p 1 = natCast K p := by
  unfold ratPos
  rw [natCast_one, div_eq_mul_one_div]
  have h1 : (1 : K) / 1 = 1 := by
    have h := mul_one_div_cancel (1 : K) zero_ne_one.symm
    rw [one_mul] at h
    exact h
  rw [h1, mul_one]

attribute [irreducible] natCast

end OrderedField

end NSSingularityProofs
