import Glean.Tensor.Basic
import Glean.Tensor.Pytree

namespace Glean.Lower

open Glean.Tensor

--
-- Lowered program IR
--

abbrev BufferId := Nat

/-- A strided view into lowered buffer `buffer`. -/
structure View (shape : Shape) where
  buffer : BufferId
  accessor : Accessor shape
  contiguous : Bool

/-- One lowered operation whose operands refer to earlier buffer ids. -/
inductive LowerOp (In : Shape → Type) (DType : Type) : Shape → Type where
  | input {shape : Shape} (name : In shape) : LowerOp In DType shape
  | literal {shape : Shape} (value : Value DType shape) : LowerOp In DType shape
  | elementwise
      {shape : Shape}
      {k : Nat}
      (operator : Op k)
      (inputs : Fin k → View shape)
    : LowerOp In DType shape
  | reduce
      {inputShape : Shape}
      (input : View inputShape)
      (operator : ReduceOp)
      (axis : Fin inputShape.size)
      (inputStrides : Vector Nat inputShape.size)
      (axisDim : Nat)
      (innerStride : Nat)
    : LowerOp In DType (inputShape.eraseAxis axis)

/-- One lowered step producing a contiguous buffer with precomputed size and strides. -/
structure Step (In : Shape → Type) (DType : Type) where
  shape : Shape
  numel : Nat
  numel_eq : numel = shape.numel
  strides : Vector Nat shape.size
  op : LowerOp In DType shape

/--
A symbolic tensor graph baked into a flat, pruned sequence of buffer-producing steps with
precomputed sizes and strides, ready for interpretation or GPU compilation.
-/
structure Program (DType : Type) (I O : (Shape → Type) → Type) [Pytree I] where
  steps : Array (Step (Pytree.Pos I) DType)
  outputs : O View

--
-- Lowering
--

/-- Which graph nodes `roots` depend on, marked in one sweep down from the last node. -/
private def demanded
    {In : Shape → Type}
    {DType : Type}
    (graph : Graph In DType)
    (roots : List NodeId)
  : Array Bool :=
  let mark (marked : Array Bool) (id : NodeId) := marked.set! id true
  let marked := roots.foldl mark (Array.replicate graph.nodes.size false)
  graph.nodes.zipIdx.foldr (init := marked) fun (⟨_, node⟩, id) marked =>
    match node with
    | .input _ => marked
    | .prim p => if marked[id]! then p.operandIds.foldl mark marked else marked

private def lowerView
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (remap : Array (Option (BufferId × Shape)))
    (t : Tensor In DType shape)
  : Except String (View shape) :=
  match remap[t.id]? with
  | some (some (buffer, rawShape)) =>
    if rawShape == t.raw then
      let strides := (Accessor.contiguous shape).pitch
      let contiguous := rawShape == shape && t.accessor.offset == 0 && t.accessor.pitch == strides
      .ok { buffer, accessor := t.accessor, contiguous }
    else
      .error s!"node {t.id} has shape {rawShape}, not {t.raw}"
  | _ => .error s!"node {t.id} is not available in lowered program"

private def lowerPrim
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (remap : Array (Option (BufferId × Shape)))
  : Prim In DType shape → Except String (LowerOp In DType shape)
  | .literal value => .ok (.literal value)
  | .elementwise operator inputs => do
    let views ← Vector.ofFnM fun i => lowerView remap (inputs i)
    pure (.elementwise operator fun i => views[i])
  | .reduce (inputShape := inputShape) input operator axis => do
    let view ← lowerView remap input
    let inputStrides := (Accessor.contiguous inputShape).pitch
    let axisDim := inputShape[axis]
    let innerStride := inputShape.tailNumel (axis.val + 1)
    pure (.reduce view operator axis inputStrides axisDim innerStride)

private def mkStep
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (op : LowerOp In DType shape)
  : Step In DType where
  shape := shape
  numel := shape.numel
  numel_eq := rfl
  strides := (Accessor.contiguous shape).pitch
  op := op

/-- Bake `graph` and its requested `outputs` into a pruned, densely indexed `Program`. -/
def Program.lower
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [Pytree I]
    [Pytree O]
    (graph : Graph (Pytree.Pos I) DType)
    (outputs : O (Tensor (Pytree.Pos I) DType))
  : Except String (Program DType I O) := do
  let roots := Pytree.toList (fun _ t => t.id) outputs
  let demand := demanded graph roots
  let init : Array (Step (Pytree.Pos I) DType) × Array (Option (BufferId × Shape)) := (#[], #[])
  let (steps, remap) ← graph.nodes.foldlM (init := init) fun (steps, remap) ⟨shape, node⟩ => do
    let nodeId := remap.size
    if demand[nodeId]! then
      let op ← match node with
        | .input name => pure (.input name)
        | .prim p => lowerPrim remap p
      let bufferId := steps.size
      pure (steps.push (mkStep op), remap.push (some (bufferId, shape)))
    else
      pure (steps, remap.push none)
  let outputs ← Pytree.mapM (fun _ t => lowerView remap t) outputs
  pure { steps, outputs }

/-- Trace `f` over input pytree `I` and lower the resulting graph into a `Program`. -/
def Program.stage
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [Pytree I]
    [Pytree O]
    (f : I (Tensor (Pytree.Pos I) DType) →
      Build (Pytree.Pos I) DType (O (Tensor (Pytree.Pos I) DType)))
  : Except String (Program DType I O) := do
  let build : Build (Pytree.Pos I) DType (O (Tensor (Pytree.Pos I) DType)) := do
    f (← Pytree.generateM fun _ pos => Graph.input pos)
  let (outputs, graph) ← build.run { nodes := #[] }
  Program.lower graph outputs

end Glean.Lower
