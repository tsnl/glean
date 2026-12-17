import Glean.Tensor.Ops

namespace Glean.Transforms

open Glean.Tensor

--
-- Adjoint values and table keyed by de Bruijn level
--

private inductive AdjointVal where
  | tensor (dtype : DType) (inst : NumericDType dtype) (shape : Shape) (t : Tensor dtype shape)
  | tuple (slots : Array (Option AdjointVal))

private abbrev AdjointMap := Array (Option AdjointVal)

private def AdjointMap.empty (size : Nat) : AdjointMap :=
  Array.replicate size none

private def AdjointVal.asTensor
    {d : DType}
    {shape : Shape}
    (level : Nat)
  : AdjointVal → Except String (Tensor d shape)
  | .tensor d' _ shape' t =>
    if hd : d' = d then
      if hs : shape' = shape then
        .ok (hs ▸ hd ▸ t)
      else
        .error s!"grad: level {level} has shape {shape'}, not {shape}"
    else
      .error s!"grad: level {level} has dtype {repr d'}, not {repr d}"
  | .tuple _ => .error s!"grad: level {level} has tuple adjoint, expected tensor"

private def AdjointMap.readTensor?
    {d : DType}
    {shape : Shape}
    (map : AdjointMap)
    (level : Nat)
  : Except String (Option (Tensor d shape)) :=
  match map[level]? with
  | some (some v) => do pure (some (← v.asTensor level))
  | _ => .ok none

private partial def AdjointVal.add (a b : AdjointVal) : Stage AdjointVal :=
  match a, b with
  | .tensor d1 _ s1 t1, .tensor d2 inst2 s2 t2 =>
    if hd : d1 = d2 then
      if hs : s1 = s2 then do
        let sum ← (hs ▸ hd ▸ t1) + t2
        pure (.tensor d2 inst2 s2 sum)
      else
        throw s!"grad: adjoint shape mismatch ({s1} != {s2})"
    else
      throw s!"grad: adjoint dtype mismatch ({repr d1} != {repr d2})"
  | .tuple s1, .tuple s2 =>
    if h : s1.size = s2.size then do
      let merged ← Array.ofFnM fun i : Fin s1.size => do
        match s1[i], s2[i.val]'(h ▸ i.isLt) with
        | some v1, some v2 => do pure (some (← AdjointVal.add v1 v2))
        | some v1, none => pure (some v1)
        | none, some v2 => pure (some v2)
        | none, none => pure none
      pure (.tuple merged)
    else
      throw s!"grad: tuple adjoint arity mismatch ({s1.size} != {s2.size})"
  | _, _ => throw "grad: cannot add tensor and tuple adjoints"

private def contributeVal
    (adjoints : AdjointMap)
    (level : Nat)
    (val : AdjointVal)
  : Stage AdjointMap := do
  match adjoints[level]? with
  | some (some existing) =>
    let sum ← AdjointVal.add existing val
    pure (adjoints.set! level (some sum))
  | some none =>
    pure (adjoints.set! level (some val))
  | none =>
    throw s!"grad: target level {level} out of range"

private def contribute
    {d : DType}
    [inst : NumericDType d]
    {shape : Shape}
    (adjoints : AdjointMap)
    (level : Nat)
    (g : Tensor d shape)
  : Stage AdjointMap :=
  contributeVal adjoints level (.tensor d inst shape g)

private def contributeTupleSlot
    (adjoints : AdjointMap)
    (srcLevel numSlots idx : Nat)
    (val : AdjointVal)
  : Stage AdjointMap := do
  if idx >= numSlots then
    throw s!"grad: tuple projection index {idx} out of range ({numSlots})"
  let slots := (Array.replicate numSlots none).set! idx (some val)
  contributeVal adjoints srcLevel (.tuple slots)

--
-- Accessor adjoint (broadcast reduction + inverse permutation)
--

private structure GradView (d : DType) where
  shape : Shape
  tensor : Tensor d shape
  pitch : Vector Nat shape.size

private def reduceBroadcastAxes
    {d : DType}
    [NumericDType d]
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
    [NumericDType d]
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
    (outLevel : Nat)
    (pending : AdjointVal)
  : {args : List Ty} → {res : Ty} → Prim args res → Vector Nat args.length → Stage AdjointMap
  | _, _, .literal _, _ => pure adjoints
  | _, _, .view (d := d) (raw := rawShape) (shape := viewShape) axes, argLevels =>
    match pending with
    | .tensor d' inst' s' g =>
      if hd : d' = d then
        if hs : s' = viewShape then do
          let _ : NumericDType d := hd ▸ inst'
          let gRaw : Tensor d rawShape ← accessorAdjoint axes.toAccessor (hs ▸ hd ▸ g)
          contribute adjoints argLevels[0] gRaw
        else
          throw s!"grad: view adjoint shape mismatch ({s'} != {viewShape})"
      else
        throw s!"grad: view adjoint dtype mismatch ({repr d'} != {repr d})"
    | .tuple _ => throw "grad: unexpected tuple adjoint for view"
  | _, _, @Prim.op d _ shape k operator, argLevels => do
    let g : Tensor d shape ← MonadExcept.ofExcept (pending.asTensor outLevel)
    let out : Tensor d shape := ⟨outLevel⟩
    let args := argLevels.toArray
    match k, operator with
    | _, .neg =>
      let x0 : Tensor d shape := ⟨args[0]!⟩
      contribute adjoints x0.level (← g.neg)
    | _, .abs =>
      let x0 : Tensor d shape := ⟨args[0]!⟩
      contribute adjoints x0.level (← g * (← x0.unary .sign))
    | _, .relu =>
      let x0 : Tensor d shape := ⟨args[0]!⟩
      contribute adjoints x0.level (← g * (← x0.unary .step))
    | _, .step => pure adjoints
    | _, .sign => pure adjoints
    | _, .add =>
      let adjoints ← contribute adjoints args[0]! g
      contribute adjoints args[1]! g
    | _, .sub =>
      let adjoints ← contribute adjoints args[0]! g
      contribute adjoints args[1]! (← g.neg)
    | _, .mul =>
      let x0 : Tensor d shape := ⟨args[0]!⟩
      let x1 : Tensor d shape := ⟨args[1]!⟩
      let adjoints ← contribute adjoints x0.level (← g * x1)
      contribute adjoints x1.level (← g * x0)
    | _, .div =>
      let x0 : Tensor d shape := ⟨args[0]!⟩
      let x1 : Tensor d shape := ⟨args[1]!⟩
      let adjoints ← contribute adjoints x0.level (← g / x1)
      let scaled ← g * (← out.neg)
      contribute adjoints x1.level (← scaled / x1)
  | _, _, @Prim.reduce d _ inputShape operator axis, argLevels => do
    let outShape := inputShape.eraseAxis axis
    let g : Tensor d outShape ← MonadExcept.ofExcept (pending.asTensor outLevel)
    let bcastAxis : Fin (outShape.size + 1) :=
      ⟨axis.val, by simp [outShape, Shape.eraseAxis]; omega⟩
    let hShape := insertAxis_eraseAxis inputShape axis
    let gBcast : Tensor d inputShape :=
      hShape ▸ (← g.insertBroadcast bcastAxis inputShape[axis])
    let input : Tensor d inputShape := ⟨argLevels[0]⟩
    match operator with
    | .add => contribute adjoints input.level gBcast
    | .mul =>
      let out : Tensor d outShape := ⟨outLevel⟩
      let outBcast : Tensor d inputShape :=
        hShape ▸ (← out.insertBroadcast bcastAxis inputShape[axis])
      contribute adjoints input.level (← gBcast * (← outBcast / input))
    | .max => throw "grad: max reduction derivative not yet supported"
    | .min => throw "grad: min reduction derivative not yet supported"

private def backwardStmt
    (stmts : Array Stmt)
    (idx : Nat)
    (adjoints : AdjointMap)
  : Stage AdjointMap := do
  let level := idx + 1
  match adjoints[level]? with
  | some (some pending) =>
    match stmts[idx]? with
    | some (.prim p argLevels) => backwardPrim adjoints level pending p argLevels
    | some (.proj srcLevel srcTys slot _) =>
      contributeTupleSlot adjoints srcLevel srcTys.length slot pending
    | some (.tuple elems) =>
      match pending with
      | .tuple slots =>
        if slots.size != elems.length then
          throw s!"grad: tuple adjoint arity mismatch ({slots.size} != {elems.length})"
        elems.zipIdx.foldlM (init := adjoints) fun acc ((_, elemLevel), i) =>
          match slots[i]! with
          | some v => contributeVal acc elemLevel v
          | none => pure acc
      | .tensor .. => throw s!"grad: unexpected tensor adjoint for tuple at level {level}"
    | none => throw s!"grad: missing statement for level {level}"
  | _ => pure adjoints

/--
Reverse-mode gradients of `loss` with respect to each leaf of `params`, emitted directly into the
current `Stage` block in one backward sweep. Undemanded leaves receive zero gradients.
-/
def grad
    {d : DType}
    [NumericDType d]
    {P : (Shape → Type) → Type}
    [PyTree P]
    (loss : Scalar d)
    (params : P (Tensor d))
  : Stage (P (Tensor d)) := do
  let stmts ← get
  if loss.level > stmts.size then
    throw s!"grad: loss level {loss.level} lies outside current block (size {stmts.size})"
  let seed ← Scalar.lit (d := d) Datatype.one
  let adjoints ← contribute (AdjointMap.empty (loss.level + 1)) loss.level seed
  let adjoints ← (List.range loss.level).foldrM (backwardStmt stmts) adjoints
  PyTree.mapM (fun shape param => do
    match ← MonadExcept.ofExcept (adjoints.readTensor? (d := d) (shape := shape) param.level) with
    | some g => pure g
    | none => fill shape Datatype.zero) params

end Glean.Transforms
