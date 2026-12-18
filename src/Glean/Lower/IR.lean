import Glean.Basic

namespace Glean.Lower

--
-- Memory layout
--

/-- A valid multi-dimensional coordinate into `shape`. -/
abbrev Index (shape : Shape) :=
  (i : Fin shape.size) → Fin shape[i]

/-- Strided memory layout reading a `shape`-shaped logical view from a flat buffer. -/
structure Accessor (shape : Shape) where
  offset : Nat
  pitch : Vector Nat shape.size

def Accessor.linearIndex
    {shape : Shape}
    (acc : Accessor shape)
    (idx : Index shape)
  : Nat :=
  Fin.foldl shape.size (fun sum i => sum + (idx i).val * acc.pitch[i]) acc.offset

def Accessor.contiguous (shape : Shape) : Accessor shape where
  offset := 0
  pitch := Vector.ofFn fun i => shape.tailNumel (i.val + 1)

def Accessor.ofAxes {raw shape : Shape} (m : AxisMap raw shape) : Accessor shape where
  offset := 0
  pitch := Vector.ofFn fun i =>
    Fin.foldl raw.size
      (fun sum j => if m.axes[j] == i then sum + raw.tailNumel (j.val + 1) else sum) 0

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
    accessor := Accessor.ofAxes axes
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
A staged tensor computation baked into a flat, pruned sequence of buffer-producing steps with
precomputed sizes and strides, ready for fusion, interpretation, or GPU compilation.
-/
structure Program (DType : Type) (I O : (Shape → Type) → Type) [PyTree I] where
  steps : Array (Step (PyTree.Pos I) DType)
  outputs : O View

end Glean.Lower
