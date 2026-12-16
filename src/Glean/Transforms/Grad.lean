import Glean.Tensor.Ops
import Glean.Tensor.Pytree
import Glean.Backends.Graph
import Glean.Transforms.Stage

namespace Glean.Transforms

open Glean.Tensor Glean.Backends

--
-- Accessor adjoint (broadcast reduction + inverse permutation)
--

private structure GradView (In : Shape → Type) (DType : Type) where
  shape : Shape
  tensor : Tensor (Sym In DType) shape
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
    {rawShape viewShape : Shape}
    (acc : Accessor viewShape)
    (g : Tensor (Sym In DType) viewShape)
  : Build In DType (Tensor (Sym In DType) rawShape) := do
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

/-- The gradient of each node so far, by node id, in the shape of the node's buffer. -/
private abbrev Adjoints (In : Shape → Type) (DType : Type) :=
  Array (Option ((shape : Shape) × Tensor (Sym In DType) shape))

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
    {shape : Shape}
    (adjoints : Adjoints In DType)
    (t : Tensor (Sym In DType) shape)
    (g : Tensor (Sym In DType) shape)
  : Build In DType (Adjoints In DType) := do
  let gRaw : Tensor (Sym In DType) t.raw ← accessorAdjoint t.accessor g
  match adjoints[t.storage.id]? with
  | some (some ⟨existingShape, existing⟩) =>
    if h : existingShape = t.raw then
      let sum ← (h ▸ existing) + gRaw
      pure (adjoints.set! t.storage.id (some ⟨t.raw, sum⟩))
    else
      throw s!"node {t.storage.id} has adjoints of different shapes"
  | _ => pure (adjoints.set! t.storage.id (some ⟨t.raw, gRaw⟩))

/-- Pass the adjoint `g` of `node`, whose buffer `out` views, to the nodes it reads. -/
private def backwardPrim
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (adjoints : Adjoints In DType)
    (p : Prim DType (Sym In DType) shape)
    (out g : Tensor (Sym In DType) shape)
  : Build In DType (Adjoints In DType) :=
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
    let gBcast : Tensor (Sym In DType) inputShape :=
      hShape ▸ g.insertBroadcast bcastAxis inputShape[axis]
    match op with
    | .add => contribute adjoints input gBcast
    | .mul => do
      let outBcast : Tensor (Sym In DType) inputShape :=
        hShape ▸ out.insertBroadcast bcastAxis inputShape[axis]
      contribute adjoints input (← gBcast * (← outBcast / input))
    | .max => throw "grad: max reduction derivative not yet supported"
    | .min => throw "grad: min reduction derivative not yet supported"

private def backward
    {In : Shape → Type}
    {DType : Type}
    (graph : Graph In DType)
    (id : NodeId)
    (adjoints : Adjoints In DType)
  : Build In DType (Adjoints In DType) :=
  match graph.nodes[id]?, adjoints[id]? with
  | some ⟨shape, .prim p⟩, some (some ⟨adjointShape, g⟩) =>
    if h : adjointShape = shape then
      backwardPrim adjoints p (.ofStorage ⟨id⟩) (h ▸ g)
    else
      throw s!"node {id} has an adjoint of the wrong shape"
  | _, _ => pure adjoints

/--
Reverse-mode gradients of `loss`, in one sweep from `loss` down to the first node: each node
passes its summed adjoint to the nodes it reads, and its gradient nodes join the graph.
-/
private def grad
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    (loss : Tensor (Sym In DType) #[])
  : Build In DType (Adjoints In DType) := do
  let graph ← get
  let seed ← Tensor.fill (S := Sym In DType) #[] Datatype.one
  let adjoints ← contribute (Array.replicate (loss.storage.id + 1) none) loss seed
  (List.range (loss.storage.id + 1)).foldrM (backward graph) adjoints

/-- The gradient for the buffer `t`, or zero if the loss does not depend on it. -/
private def Adjoints.wrt
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (adjoints : Adjoints In DType)
    (t : Sym In DType shape)
  : Build In DType (Tensor (Sym In DType) shape) :=
  match adjoints[t.id]? with
  | some (some ⟨adjointShape, g⟩) =>
    if h : adjointShape = shape then
      pure (h ▸ g)
    else
      throw s!"node {t.id} has shape {adjointShape}, not {shape}"
  | _ => Tensor.fill (S := Sym In DType) shape Datatype.zero

--
-- Value and gradient
--

structure Args (P C : (Shape → Type) → Type) (F : Shape → Type) where
  params : P F
  consts : C F
deriving Pytree

private structure Differentiated (P : (Shape → Type) → Type) (F : Shape → Type) where
  loss : F #[]
  grads : P F
deriving Pytree

/-- A loss of parameters `P` and constants `C`, traced. A loss written for any backend is one. -/
abbrev Loss (DType : Type) (P C : (Shape → Type) → Type) [Pytree P] [Pytree C] :=
  P (Tensor (Staged (Args P C) DType)) →
    C (Tensor (Staged (Args P C) DType)) →
      Backend.Run (Staged (Args P C) DType) (Tensor (Staged (Args P C) DType) #[])

/--
`f params consts` and its gradient with respect to each buffer of `params`, computed on `S`:
trace `f`, append the gradient nodes to its graph, and replay what the results need.
-/
def valueAndGrad
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
    [Datatype DType]
    {P C : (Shape → Type) → Type}
    [Pytree P]
    [Pytree C]
    (f : Loss DType P C)
    (params : P S)
    (consts : C S)
  : Backend.Run S (Tensor S #[] × P (Tensor S)) := do
  let program ← MonadExcept.ofExcept <| Program.stage (O := Differentiated P) fun args => do
    let loss ← f (Pytree.tensors args.params) (Pytree.tensors args.consts)
    let adjoints ← grad loss
    pure { loss, grads := ← Pytree.mapM (fun _ param => adjoints.wrt param) args.params }
  let out ← program.run { params, consts }
  pure (out.loss, out.grads)

end Glean.Transforms
