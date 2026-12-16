import Glean.Tensor.Basic
import Glean.Tensor.PyTree

namespace Glean.Lower

open Glean.Tensor

--
-- Lowered program IR
--

abbrev BufferId := Nat
abbrev LocalId := Nat

/-- A strided view into lowered buffer `buffer`, carrying its exact axis map for fusion. -/
structure View (shape : Shape) where
  raw : Shape
  buffer : BufferId
  axes : AxisMap raw shape
  accessor : Accessor shape
  contiguous : Bool

def View.mkOfAxes
    {raw shape : Shape}
    (buffer : BufferId)
    (axes : AxisMap raw shape)
  : View shape :=
  { raw
    buffer
    axes
    accessor := axes.toAccessor
    contiguous := axes.isIdentity }

def View.compose
    {mid out : Shape}
    (outer : AxisMap mid out)
    (inner : View mid)
  : View out :=
  View.mkOfAxes inner.buffer (outer.compose inner.axes)

def View.remapBuffer {shape : Shape} (f : BufferId → BufferId) (v : View shape) : View shape :=
  { v with buffer := f v.buffer }

/-- One SSA instruction inside a kernel, evaluated at the current coordinate of `shape`. -/
inductive ScalarOp (DType : Type) (shape : Shape) where
  | load (view : View shape) : ScalarOp DType shape
  | const (value : DType) : ScalarOp DType shape
  | reduced : ScalarOp DType shape
  | op {k : Nat} (operator : Op k) (args : Fin k → LocalId) : ScalarOp DType shape

/-- A flat SSA sequence of scalar ops; the last instruction is the expression's value. -/
abbrev Expr (DType : Type) (shape : Shape) := Array (ScalarOp DType shape)

def ScalarOp.reindex
    {DType : Type}
    {mid out : Shape}
    (outer : AxisMap mid out)
  : ScalarOp DType mid → ScalarOp DType out
  | .load view => .load (view.compose outer)
  | .const value => .const value
  | .reduced => .reduced
  | .op operator args => .op operator args

def ScalarOp.remapBuffer
    {DType : Type}
    {shape : Shape}
    (f : BufferId → BufferId)
  : ScalarOp DType shape → ScalarOp DType shape
  | .load view => .load (view.remapBuffer f)
  | .const value => .const value
  | .reduced => .reduced
  | .op operator args => .op operator args

def ScalarOp.remapLocals
    {DType : Type}
    {shape : Shape}
    (f : LocalId → LocalId)
  : ScalarOp DType shape → ScalarOp DType shape
  | .load view => .load view
  | .const value => .const value
  | .reduced => .reduced
  | .op operator args => .op operator (fun i => f (args i))

def Expr.loadBuffers {DType : Type} {shape : Shape} (expr : Expr DType shape) : Array BufferId :=
  expr.foldl (init := #[]) fun acc inst =>
    match inst with
    | .load view => if acc.contains view.buffer then acc else acc.push view.buffer
    | _ => acc

def Expr.allContiguous {DType : Type} {shape : Shape} (expr : Expr DType shape) : Bool :=
  expr.all fun
    | .load view => view.contiguous
    | _ => true

/-- One lowered operation whose operands refer to earlier buffer ids. -/
inductive LowerOp (In : Shape → Type) (DType : Type) : Shape → Type where
  | input {shape : Shape} (name : In shape) : LowerOp In DType shape
  | literal {shape : Shape} (value : Value DType shape) : LowerOp In DType shape
  | elementwise {shape : Shape} (expr : Expr DType shape) : LowerOp In DType shape
  | reduce
      {inputShape : Shape}
      (body : Expr DType inputShape)
      (operator : ReduceOp)
      (axis : Fin inputShape.size)
      (inputStrides : Vector Nat inputShape.size)
      (axisDim : Nat)
      (innerStride : Nat)
      (epilogue : Expr DType (inputShape.eraseAxis axis))
    : LowerOp In DType (inputShape.eraseAxis axis)

def LowerOp.loadBuffers
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
  : LowerOp In DType shape → Array BufferId
  | .input _ => #[]
  | .literal _ => #[]
  | .elementwise expr => expr.loadBuffers
  | .reduce body _ _ _ _ _ epilogue =>
    epilogue.loadBuffers.foldl (init := body.loadBuffers) fun acc b =>
      if acc.contains b then acc else acc.push b

def LowerOp.remapBuffers
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (f : BufferId → BufferId)
  : LowerOp In DType shape → LowerOp In DType shape
  | .input name => .input name
  | .literal value => .literal value
  | .elementwise expr => .elementwise (expr.map (·.remapBuffer f))
  | .reduce body operator axis inputStrides axisDim innerStride epilogue =>
    .reduce (body.map (·.remapBuffer f)) operator axis inputStrides axisDim innerStride
      (epilogue.map (·.remapBuffer f))

/-- One lowered step producing a contiguous buffer with precomputed size and strides. -/
structure Step (In : Shape → Type) (DType : Type) where
  shape : Shape
  numel : Nat
  numel_eq : numel = shape.numel
  strides : Vector Nat shape.size
  op : LowerOp In DType shape

def mkStep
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

/--
A symbolic tensor graph baked into a flat, pruned sequence of buffer-producing steps with
precomputed sizes and strides, ready for fusion, interpretation, or GPU compilation.
-/
structure Program (DType : Type) (I O : (Shape → Type) → Type) [PyTree I] where
  steps : Array (Step (PyTree.Pos I) DType)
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
      .ok (View.mkOfAxes buffer t.axes)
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
  | .elementwise (k := k) operator inputs => do
    let loads ← Array.ofFnM fun i : Fin k => do
      pure (.load (← lowerView remap (inputs i)))
    pure (.elementwise (loads.push (.op operator fun i => i.val)))
  | .reduce (inputShape := inputShape) input operator axis => do
    let view ← lowerView remap input
    let inputStrides := (Accessor.contiguous inputShape).pitch
    let axisDim := inputShape[axis]
    let innerStride := inputShape.tailNumel (axis.val + 1)
    pure (.reduce #[.load view] operator axis inputStrides axisDim innerStride #[.reduced])

/-- Bake `graph` and its requested `outputs` into a pruned, densely indexed `Program`. -/
def Program.lower
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (graph : Graph (PyTree.Pos I) DType)
    (outputs : O (Tensor (PyTree.Pos I) DType))
  : Except String (Program DType I O) := do
  let roots := PyTree.toList (fun _ t => t.id) outputs
  let demand := demanded graph roots
  let init : Array (Step (PyTree.Pos I) DType) × Array (Option (BufferId × Shape)) := (#[], #[])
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
  let outputs ← PyTree.mapM (fun _ t => lowerView remap t) outputs
  pure { steps, outputs }

/-- Trace `f` over input pytree `I` and lower the resulting graph into a `Program`. -/
def Program.stage
    {DType : Type}
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (f : I (Tensor (PyTree.Pos I) DType) →
      Build (PyTree.Pos I) DType (O (Tensor (PyTree.Pos I) DType)))
  : Except String (Program DType I O) := do
  let build : Build (PyTree.Pos I) DType (O (Tensor (PyTree.Pos I) DType)) := do
    f (← PyTree.generateM fun _ pos => Graph.input pos)
  let (outputs, graph) ← build.run { nodes := #[] }
  Program.lower graph outputs

end Glean.Lower
