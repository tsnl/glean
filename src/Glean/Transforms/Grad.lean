import Glean.Tensor.Ops

namespace Glean.Transforms

open Glean.Tensor

--
-- Adjoint table keyed by de Bruijn level
--

/-- The adjoint of a staged value: a handle of the value's own type. -/
private structure Adjoint where
  {ty : Ty}
  value : Rep ty

private abbrev AdjointMap := Array (Option Adjoint)

private def AdjointMap.read?
    {ty : Ty}
    (adjoints : AdjointMap)
    (rep : Rep ty)
  : Except String (Option (Rep ty)) :=
  match adjoints[rep.level]? with
  | some (some adjoint) =>
    if h : adjoint.ty = ty then
      .ok (some (h ▸ adjoint.value))
    else
      .error s!"grad: level {rep.level} has an adjoint of type {repr adjoint.ty}, not {repr ty}"
  | _ => .ok none

/-- Add `g` to the adjoint of `x`. -/
private def contribute
    {d : DType}
    {shape : Shape}
    (adjoints : AdjointMap)
    (x g : Tensor d shape)
  : Stage AdjointMap := do
  let total ← match ← MonadExcept.ofExcept (adjoints.read? x) with
    | some existing => existing + g
    | none => pure g
  pure (adjoints.set! x.level (some ⟨total⟩))

--
-- Accessor adjoint (broadcast reduction + inverse permutation)
--

private structure GradView (d : DType) where
  shape : Shape
  tensor : Tensor d shape
  pitch : Vector Nat shape.size

private def reduceBroadcastAxes
    {d : DType}
    (gv : GradView d)
  : Stage (GradView d) :=
  let rec go (i : Nat) (cur : GradView d) : Stage (GradView d) :=
    match i with
    | 0 => pure cur
    | i' + 1 =>
      if h : i' < cur.shape.size then
        let axis : Fin cur.shape.size := ⟨i', h⟩
        if cur.pitch[axis] == 0 then do
          let reduced ← cur.tensor.reduce .add axis
          let pitch : Vector Nat (cur.shape.eraseAxis axis).size :=
            (cur.pitch.eraseIdx i' h).cast (by simp [Shape.eraseAxis])
          go i' ⟨cur.shape.eraseAxis axis, reduced, pitch⟩
        else
          go i' cur
      else
        go i' cur
  go gv.shape.size gv

private def findInversePerm
    (curShape rawShape : Shape)
    (curPitch : Vector Nat curShape.size)
    (rawPitch : Vector Nat rawShape.size)
  : Option (Perm curShape.size) :=
  if hsz : curShape.size = rawShape.size then
    let src : Vector (Nat × Nat) curShape.size :=
      Vector.ofFn fun i => (curShape[i], curPitch[i])
    let dst : Vector (Nat × Nat) curShape.size :=
      Vector.ofFn fun i => (rawShape[i.val]'(hsz ▸ i.isLt), rawPitch[i.val]'(hsz ▸ i.isLt))
    Perm.findMatching src dst
  else
    none

/-- Push upstream gradient `g` (in `viewShape`) back into the `rawShape` buffer it views. -/
private def accessorAdjoint
    {d : DType}
    {rawShape viewShape : Shape}
    (acc : Accessor viewShape)
    (g : Tensor d viewShape)
  : Stage (Tensor d rawShape) := do
  if rawShape.numel == 0 then
    return ← fill rawShape Datatype.zero
  if acc.offset != 0 then
    throw s!"accessorAdjoint: non-zero offset ({acc.offset}) not supported"
  let reduced ← reduceBroadcastAxes ⟨viewShape, g, acc.pitch⟩
  let rawPitch := (Accessor.contiguous rawShape).pitch
  match findInversePerm reduced.shape rawShape reduced.pitch rawPitch with
  | none => throw "accessorAdjoint: cannot invert accessor to raw shape"
  | some perm =>
    if hPerm : reduced.shape.permute perm = rawShape then
      let permuted ← reduced.tensor.permute perm
      pure (hPerm ▸ permuted)
    else
      throw "accessorAdjoint: permuted shape mismatch"

--
-- Reverse-mode differentiation
--

private theorem insertAxis_eraseAxis
    (shape : Shape)
    (axis : Fin shape.size)
  : (shape.eraseAxis axis).insertAxis
      ⟨axis.val, by simp [Shape.eraseAxis]; omega⟩ shape[axis] = shape := by
  have hlt_axis : axis.val < shape.size := axis.isLt
  apply Array.ext
  · simp [Shape.insertAxis, Shape.eraseAxis]; omega
  · intro i hi₁ hi₂
    simp only [Shape.insertAxis, Shape.eraseAxis]
    rw [Array.getElem_insertIdx]
    by_cases hlt : i < axis.val
    · simp [hlt, Array.getElem_eraseIdx]
    · by_cases heq : i = axis.val
      · subst heq; simp
      · have hgt : axis.val < i := by omega
        have hnotlt : ¬(i - 1 < axis.val) := by omega
        have hadd : i - 1 + 1 = i := by omega
        simp [hlt, heq, Array.getElem_eraseIdx, hnotlt, hadd]

private def backwardPrim
    (adjoints : AdjointMap)
  : {args : List Ty} → {res : Ty} → Prim args res → Reps args → (out g : Rep res) →
    Stage AdjointMap
  | _, _, .literal _, _, _, _ => pure adjoints
  | _, _, .view axes, .cons input .nil, _, g => do
    contribute adjoints input (← accessorAdjoint axes.toAccessor g)
  | _, _, .op (k := k) operator, operands, out, g =>
    match k, operator, operands with
    | _, .neg, .cons x .nil => do contribute adjoints x (← g.neg)
    | _, .abs, .cons x .nil => do contribute adjoints x (← g * (← x.unary .sign))
    | _, .relu, .cons x .nil => do contribute adjoints x (← g * (← x.unary .step))
    | _, .step, _ => pure adjoints
    | _, .sign, _ => pure adjoints
    | _, .add, .cons x (.cons y .nil) => do
      let adjoints ← contribute adjoints x g
      contribute adjoints y g
    | _, .sub, .cons x (.cons y .nil) => do
      let adjoints ← contribute adjoints x g
      contribute adjoints y (← g.neg)
    | _, .mul, .cons x (.cons y .nil) => do
      let adjoints ← contribute adjoints x (← g * y)
      contribute adjoints y (← g * x)
    | _, .div, .cons x (.cons y .nil) => do
      let adjoints ← contribute adjoints x (← g / y)
      contribute adjoints y (← (← g * (← out.neg)) / y)
  | _, _, .reduce (d := d) (shape := inputShape) operator axis, .cons input .nil, out, g => do
    let bcastAxis : Fin ((inputShape.eraseAxis axis).size + 1) :=
      ⟨axis.val, by simp [Shape.eraseAxis]; omega⟩
    let hShape := insertAxis_eraseAxis inputShape axis
    let broadcast (t : Tensor d (inputShape.eraseAxis axis)) : Stage (Tensor d inputShape) := do
      pure (hShape ▸ (← t.insertBroadcast bcastAxis inputShape[axis]))
    match operator with
    | .add => do contribute adjoints input (← broadcast g)
    | .mul => do
      contribute adjoints input (← (← broadcast g) * (← (← broadcast out) / input))
    | .max => throw "grad: max reduction derivative not yet supported"
    | .min => throw "grad: min reduction derivative not yet supported"

private def backwardStmt : Stmt × Nat → AdjointMap → Stage AdjointMap
  | (.prim (res := res) p operands, index), adjoints => do
    let out : Rep res := ⟨levelOfIndex index⟩
    match ← MonadExcept.ofExcept (adjoints.read? out) with
    | some g => backwardPrim adjoints p operands out g
    | none => pure adjoints
  -- Only the input and `tuple` produce tuples, and `Stage` reads a `tuple` it built directly, so
  -- a `proj` leads back to the input: no adjoint reaches a statement through either of these.
  | (.tuple _, _), adjoints => pure adjoints
  | (.proj _ _, _), adjoints => pure adjoints

/--
Reverse-mode gradients of `loss` with respect to each leaf of `params`, emitted directly into the
current `Stage` block in one backward sweep. Undemanded leaves receive zero gradients.
-/
def grad
    {d : DType}
    {P : (Shape → Type) → Type}
    [PyTree P]
    (loss : Scalar d)
    (params : P (Tensor d))
  : Stage (P (Tensor d)) := do
  let stmts ← get
  if loss.level >= levelOfIndex stmts.size then
    throw s!"grad: loss level {loss.level} lies outside current block (size {stmts.size})"
  let seed ← Scalar.lit (d := d) Datatype.one
  let adjoints : AdjointMap := (Array.replicate (loss.level + 1) none).set! loss.level (some ⟨seed⟩)
  let adjoints ← stmts.zipIdx.foldrM backwardStmt adjoints
  PyTree.mapM (fun shape param => do
    match ← MonadExcept.ofExcept (adjoints.read? param) with
    | some g => pure g
    | none => fill shape Datatype.zero) params

end Glean.Transforms
