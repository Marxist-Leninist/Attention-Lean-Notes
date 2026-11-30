import Std

namespace GroupedAttention

universe u
variable {A : Type u}

def total (zero : A) (add : A → A → A) (xs : List A) : A :=
  xs.foldr add zero

/-- The common scalar weight can be taken outside one group's sum. -/
theorem factor_group (zero : A) (add mul : A → A → A)
    (mul_zero : ∀ w, mul w zero = zero)
    (distrib : ∀ w x y, mul w (add x y) = add (mul w x) (mul w y))
    (w : A) (xs : List A) :
    total zero add (xs.map (mul w)) = mul w (total zero add xs) := by
  induction xs with
  | nil => simp [total, mul_zero]
  | cons x xs ih =>
      change add (mul w x) (total zero add (xs.map (mul w))) =
        mul w (add x (total zero add xs))
      rw [ih, distrib]

/-- Regrouped weights give the same per-coordinate numerator. -/
theorem grouped_numerator (zero : A) (add mul : A → A → A)
    (mul_zero : ∀ w, mul w zero = zero)
    (distrib : ∀ w x y, mul w (add x y) = add (mul w x) (mul w y))
    (groups : List (A × List A)) :
    total zero add (groups.map fun (w, xs) => total zero add (xs.map (mul w))) =
    total zero add (groups.map fun (w, xs) => mul w (total zero add xs)) := by
  apply congrArg (total zero add)
  induction groups with
  | nil => rfl
  | cons g gs ih => simp only [List.map_cons, factor_group zero add mul mul_zero distrib]

/-- The denominator follows using a list of ones for each group's values. -/
theorem grouped_denominator (zero one : A) (add mul : A → A → A)
    (mul_zero : ∀ w, mul w zero = zero)
    (mul_one : ∀ w, mul w one = w)
    (distrib : ∀ w x y, mul w (add x y) = add (mul w x) (mul w y))
    (w : A) (n : Nat) :
    total zero add (List.replicate n w) =
      mul w (total zero add (List.replicate n one)) := by
  simpa [List.map_replicate, mul_one] using
    (factor_group zero add mul mul_zero distrib w (List.replicate n one))

def explicitGrid (width : Nat) : Nat → List (Nat × Nat)
  | 0 => []
  | Nat.succ n => explicitGrid width n ++ (List.range width).map (fun j => (n,j))

theorem explicit_cells (rows width : Nat) : (explicitGrid width rows).length = rows * width := by
  induction rows with
  | zero => simp [explicitGrid]
  | succ n ih => simp [explicitGrid, ih, Nat.succ_mul]

theorem explicit_square (n : Nat) : (explicitGrid n n).length = n*n :=
  explicit_cells n n

#print axioms grouped_numerator
#print axioms grouped_denominator
#print axioms explicit_square

end GroupedAttention

