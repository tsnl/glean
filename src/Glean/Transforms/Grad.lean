import Glean.Tensor.Ops
import Glean.Tensor.PyTree

namespace Glean.Transforms

open Glean.Tensor

--
-- Adjoint table keyed by de Bruijn level
--

private structure AdjointEntry where
  dtype : DType
  shape : Shape
  tensor : Tensor dtype shape

private abbrev AdjointMap := Array (Option AdjointEntry)

private def AdjointMap.empty (size : Nat) : AdjointMap :=
  Array.replicate size none

private def AdjointMap.read?
    {d : DType}
    {shape : Shape}
    (map : AdjointMap)
    (level : Nat)
  : Except String (Option (Tensor d shape)) :=
  match map[level]? with
  | some (some ⟨d', shape', t⟩) =>
    if hd : d' = d then
      if hs : shape' = shape then
        .ok (some (hs ▸ hd ▸ t))
      else
        .error s!"grad: level {level} has shape {shape'}, not {shape}"
    else
      .error s!"grad: level {level} has dtype {repr d'}, not {repr d}"
  | _ => .ok none

private def AdjointMap.set
    {d : DType}
    {shape : Shape}
    (map : AdjointMap)
    (level : Nat)
    (t : Tensor d shape)
  : AdjointMap :=
  map.set! level (some ⟨d, shape, t⟩)

private def withNumeric
    {α : Type}
    (d : DType)
    (f : [NumericDType d] → Stage α)
  : Stage α :=
  match d with
  | .f32 => f
  | .f16 => f
  | .bf16 => f
  | .i32 => f
  | .u32 => f
  | .bool => throw "grad: cannot differentiate boolean tensor"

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

private def contribute
    {d : DType}
    [NumericDType d]
    {shape : Shape}
    (adjoints : AdjointMap)
    (level : Nat)
    (g : Tensor d shape)
  : Stage AdjointMap := do
  match ← MonadExcept.ofExcept (adjoints.read? (d := d) (shape := shape) level) with
  | some existing =>
    let sum ← existing + g
    pure (adjoints.set level sum)
  | none =>
    pure (adjoints.set level g)

private def lookupStmt (base : Nat) (stmts : Array Stmt) (level : Nat) : Option Stmt :=
  if level >= base then stmts[level - base]? else none

private def tupleArgLevels
    (base : Nat)
    (stmts : Array Stmt)
    (argLevel : Nat)
  : Option (Array Nat) :=
  match lookupStmt base stmts argLevel with
  | some ⟨_, .tuple elems⟩ => some (elems.map Prod.snd).toArray
  | _ => none

private def backwardBuiltin
    (base : Nat)
    (stmts : Array Stmt)
    (adjoints : AdjointMap)
    (outLevel argLevel : Nat)
  : {ty : Ty} → Builtin ty → Stage AdjointMap
  | _, .view (d := d) (raw := rawShape) (shape := viewShape) axes => do
    match ← MonadExcept.ofExcept (adjoints.read? (d := d) (shape := viewShape) outLevel) with
    | none => pure adjoints
    | some g =>
      withNumeric d fun [NumericDType d] => do
        let gRaw : Tensor d rawShape ← accessorAdjoint axes.toAccessor g
        contribute adjoints argLevel gRaw
  | _, .op (d := d) (shape := shape) (k := k) op => do
    match ← MonadExcept.ofExcept (adjoints.read? (d := d) (shape := shape) outLevel) with
    | none => pure adjoints
    | some g =>
      withNumeric d fun [NumericDType d] => do
        let some args := tupleArgLevels base stmts argLevel
          | throw "grad: expected tuple arguments for operator"
        let out : Tensor d shape := ⟨outLevel⟩
        match k, op with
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
  | _, .reduce (d := d) (shape := inputShape) op axis => do
    let outShape := inputShape.eraseAxis axis
    match ← MonadExcept.ofExcept (adjoints.read? (d := d) (shape := outShape) outLevel) with
    | none => pure adjoints
    | some g =>
      withNumeric d fun [NumericDType d] => do
        let bcastAxis : Fin (outShape.size + 1) :=
          ⟨axis.val, by simp [outShape, Shape.eraseAxis]; omega⟩
        let hShape := insertAxis_eraseAxis inputShape axis
        let gBcast : Tensor d inputShape :=
          hShape ▸ (← g.insertBroadcast bcastAxis inputShape[axis])
        let input : Tensor d inputShape := ⟨argLevel⟩
        match op with
        | .add => contribute adjoints input.level gBcast
        | .mul =>
          let out : Tensor d outShape := ⟨outLevel⟩
          let outBcast : Tensor d inputShape :=
            hShape ▸ (← out.insertBroadcast bcastAxis inputShape[axis])
          contribute adjoints input.level (← gBcast * (← outBcast / input))
        | .max => throw "grad: max reduction derivative not yet supported"
        | .min => throw "grad: min reduction derivative not yet supported"
  | _, _ => pure adjoints

private def backwardApp
    (base : Nat)
    (stmts : Array Stmt)
    (adjoints : AdjointMap)
    (outLevel fnLevel argLevel : Nat)
  : Stage AdjointMap := do
  match lookupStmt base stmts fnLevel with
  | some ⟨_, .builtin b⟩ => backwardBuiltin base stmts adjoints outLevel argLevel b
  | _ => pure adjoints

private def backwardStmt
    (base : Nat)
    (stmts : Array Stmt)
    (idx : Nat)
    (adjoints : AdjointMap)
  : Stage AdjointMap := do
  let level := base + idx
  match stmts[idx]? with
  | some ⟨_, .app fnLevel argLevel _ _⟩ =>
    backwardApp base stmts adjoints level fnLevel argLevel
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
  let base ← read
  let stmts ← get
  let seed ← Scalar.lit (d := d) Datatype.one
  let adjoints ← contribute (AdjointMap.empty (loss.level + 1)) loss.level seed
  let maxIdx := min stmts.size (if loss.level >= base then loss.level - base + 1 else 0)
  let adjoints ← (List.range maxIdx).foldrM (backwardStmt base stmts) adjoints
  PyTree.mapM (fun shape param => do
    match ← MonadExcept.ofExcept (adjoints.read? (d := d) (shape := shape) param.level) with
    | some g => pure g
    | none => fill shape Datatype.zero) params

end Glean.Transforms
