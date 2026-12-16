import Glean.Tensor.Ops
import Glean.Tensor.Pytree

namespace Glean.Transforms

open Glean.Tensor

--
-- Accessor adjoint (broadcast reduction + inverse permutation)
--

private structure GradView (In : Shape → Type) (DType : Type) where
  shape : Shape
  tensor : Tensor In DType shape
  pitch : Vector Nat shape.size

private def reduceBroadcastAxes
    {In : Shape → Type}
    {DType : Type}
    (gv : GradView In DType)
  : Build In DType (GradView In DType) :=
  let rec go (i : Nat) (cur : GradView In DType) : Build In DType (GradView In DType) :=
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
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {rawShape viewShape : Shape}
    (acc : Accessor viewShape)
    (g : Tensor In DType viewShape)
  : Build In DType (Tensor In DType rawShape) := do
  if rawShape.numel == 0 then
    return ← Tensor.fill rawShape Datatype.zero
  if acc.offset != 0 then
    throw s!"accessorAdjoint: non-zero offset ({acc.offset}) not supported"
  let reduced ← reduceBroadcastAxes ⟨viewShape, g, acc.pitch⟩
  let rawPitch := (Accessor.contiguous rawShape).pitch
  match findInversePerm reduced.shape rawShape reduced.pitch rawPitch with
  | none => throw "accessorAdjoint: cannot invert accessor to raw shape"
  | some perm =>
    if hPerm : reduced.shape.permute perm = rawShape then
      pure (hPerm ▸ reduced.tensor.permute perm)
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

/-- Add `g`, the gradient for the view `t`, to the adjoint of the node `t` views. -/
private def contribute
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (adjoints : NodeMap (Tensor In DType))
    (t : Tensor In DType shape)
    (g : Tensor In DType shape)
  : Build In DType (NodeMap (Tensor In DType)) := do
  let gRaw : Tensor In DType t.raw ← accessorAdjoint t.accessor g
  match ← MonadExcept.ofExcept (adjoints.read? (shape := t.raw) t.id) with
  | some existing =>
    let sum ← existing + gRaw
    pure (adjoints.set t.id sum)
  | none =>
    pure (adjoints.set t.id gRaw)

/-- Pass the adjoint `g` of `node`, whose buffer `out` views, to the nodes it reads. -/
private def backwardPrim
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (adjoints : NodeMap (Tensor In DType))
    (p : Prim In DType shape)
    (out g : Tensor In DType shape)
  : Build In DType (NodeMap (Tensor In DType)) :=
  match p with
  | .literal _ => pure adjoints
  | .elementwise op inputs =>
    match op with
    | .neg => do contribute adjoints (inputs 0) (← g.neg)
    | .abs => do contribute adjoints (inputs 0) (← g * (← (inputs 0).unary .sign))
    | .relu => do contribute adjoints (inputs 0) (← g * (← (inputs 0).unary .step))
    | .step => pure adjoints
    | .sign => pure adjoints
    | .add => do
      let adjoints ← contribute adjoints (inputs 0) g
      contribute adjoints (inputs 1) g
    | .sub => do
      let adjoints ← contribute adjoints (inputs 0) g
      contribute adjoints (inputs 1) (← g.neg)
    | .mul => do
      let adjoints ← contribute adjoints (inputs 0) (← g * inputs 1)
      contribute adjoints (inputs 1) (← g * inputs 0)
    | .div => do
      let adjoints ← contribute adjoints (inputs 0) (← g / inputs 1)
      let scaled ← g * (← out.neg)
      contribute adjoints (inputs 1) (← scaled / inputs 1)
  | .reduce (inputShape := inputShape) input op axis =>
    let bcastAxis : Fin ((inputShape.eraseAxis axis).size + 1) :=
      ⟨axis.val, by simp [Shape.eraseAxis]; omega⟩
    let hShape := insertAxis_eraseAxis inputShape axis
    let gBcast : Tensor In DType inputShape :=
      hShape ▸ g.insertBroadcast bcastAxis inputShape[axis]
    match op with
    | .add => contribute adjoints input gBcast
    | .mul => do
      let outBcast : Tensor In DType inputShape :=
        hShape ▸ out.insertBroadcast bcastAxis inputShape[axis]
      contribute adjoints input (← gBcast * (← outBcast / input))
    | .max => throw "grad: max reduction derivative not yet supported"
    | .min => throw "grad: min reduction derivative not yet supported"

private def backward
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    (graph : Graph In DType)
    (id : NodeId)
    (adjoints : NodeMap (Tensor In DType))
  : Build In DType (NodeMap (Tensor In DType)) := do
  match graph.nodes[id]? with
  | some ⟨shape, .prim p⟩ =>
    match ← MonadExcept.ofExcept (adjoints.read? (shape := shape) id) with
    | some g => backwardPrim adjoints p (.ofNode id) g
    | none => pure adjoints
  | _ => pure adjoints

/--
Reverse-mode gradients of `loss` with respect to each leaf of `params`, appended directly to the
current graph in one backward sweep. Leaves `loss` does not depend on receive zero gradients.
-/
def grad
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {P : (Shape → Type) → Type}
    [Pytree P]
    (loss : Tensor In DType #[])
    (params : P (Tensor In DType))
  : Build In DType (P (Tensor In DType)) := do
  let graph ← get
  let seed ← Tensor.fill #[] Datatype.one
  let adjoints ← contribute (NodeMap.empty (loss.id + 1)) loss seed
  let adjoints ← (List.range (loss.id + 1)).foldrM (backward graph) adjoints
  Pytree.mapM (fun shape param => do
    match ← MonadExcept.ofExcept (adjoints.read? (shape := shape) param.id) with
    | some g => pure g
    | none => Tensor.fill shape Datatype.zero) params

end Glean.Transforms
