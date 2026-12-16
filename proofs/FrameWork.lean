import Std

/- A slot holds a frame with its validity mask, or none for batch padding.
   f is any deterministic per-frame computation. No statement here compares
   rounding across matrix implementations or the speed of a device. -/
namespace FrameWork
variable {α β γ : Type}

def gather (xs : List (Option α)) : List α :=
  xs.filterMap id

def restore : List (Option α) → List β → List (Option β)
  | [], _ => []
  | none :: xs, ys => none :: restore xs ys
  | some _ :: xs, y :: ys => some y :: restore xs ys
  | some _ :: _, [] => []

theorem pack_restore (f : α → β) (xs : List (Option α)) :
    restore xs ((gather xs).map f) = xs.map (Option.map f) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases x <;> simp [restore, gather] at ih ⊢ <;> exact ih

-- Use the same full-length random mask. The continuation can also include
-- another block, attention across time, or the complete rest of the model.
theorem same_after_dropout (f : α → β) (xs : List (Option α))
    (dropAndContinue : List (Option β) → γ) :
    dropAndContinue (restore xs ((gather xs).map f)) =
      dropAndContinue (xs.map (Option.map f)) := by
  rw [pack_restore]

-- Prediction uses two distinct temporary buffers for the anatomical and
-- refined values. Each assignment overwrites one buffer, reading the old one.
-- Treat arithmetic as arbitrary functions. Never reassociate floating point sums.
structure Buffers (α : Type) where
  anatomical : α
  refined : α

def reuse (scale normalize : α → α) (add : α → α → α) (residual : α)
    (b : Buffers α) : Buffers α :=
  let b := { b with refined := scale b.refined }
  let b := { b with refined := normalize b.refined }
  let b := { b with anatomical := add b.anatomical b.refined }
  { b with anatomical := add b.anatomical residual }

theorem same_mix (scale normalize : α → α) (add : α → α → α) (residual : α)
    (b : Buffers α) :
    (reuse scale normalize add residual b).anatomical =
      add (add b.anatomical (normalize (scale b.refined))) residual := by
  rfl

theorem saved_calls (xs : List (Option α)) :
    (gather xs).length + (xs.filter Option.isNone).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases x <;> simp [gather] at ih ⊢ <;> omega

-- Work count for the first synthetic epoch in fast-astra.md, two graph blocks.
example : 2 * (1278960 - 882364) = 793192 := by decide
end FrameWork
