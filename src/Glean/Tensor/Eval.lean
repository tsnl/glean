import Glean.Tensor.Basic

namespace Glean.Tensor.Eval

open Glean.Tensor.Basic

--
-- Scalar evaluation
--

def evalOp
    {DType : Type}
    [Datatype DType]
    {k : Nat}
  : Op k → (Fin k → DType) → DType
  | .neg, args => Datatype.neg (args 0)
  | .abs, args =>
    let x := args 0
    if Datatype.lt x Datatype.zero then Datatype.neg x else x
  | .relu, args =>
    let x := args 0
    if Datatype.lt Datatype.zero x then x else Datatype.zero
  | .step, args =>
    if Datatype.lt Datatype.zero (args 0) then Datatype.one else Datatype.zero
  | .sign, args =>
    let x := args 0
    if Datatype.lt Datatype.zero x then Datatype.one
    else if Datatype.lt x Datatype.zero then Datatype.neg Datatype.one
    else Datatype.zero
  | .add, args => Datatype.add (args 0) (args 1)
  | .sub, args => Datatype.sub (args 0) (args 1)
  | .mul, args => Datatype.mul (args 0) (args 1)
  | .div, args => Datatype.div (args 0) (args 1)

def evalReduceOp
    {DType : Type}
    [Datatype DType]
    (op : ReduceOp)
    (a b : DType)
  : DType :=
  match op with
  | .add => Datatype.add a b
  | .mul => Datatype.mul a b
  | .max => if Datatype.lt a b then b else a
  | .min => if Datatype.lt a b then a else b

private def emptyReduction {DType : Type} [Datatype DType] : ReduceOp → Except String DType
  | .add => .ok Datatype.zero
  | .mul => .ok Datatype.one
  | .max => .error "cannot reduce max over size-0 axis"
  | .min => .error "cannot reduce min over size-0 axis"

--
-- Index decoding
--

private theorem foldl_mul_zero (l : List Nat) : l.foldl (· * ·) 0 = 0 := by
  induction l with
  | nil => rfl
  | cons _ _ ih => simpa using ih

private theorem dim_pos_of_numel_pos
    (shape : Shape)
    (h : 0 < shape.numel)
    (i : Fin shape.size)
  : 0 < shape[i] := by
  apply Nat.pos_of_ne_zero
  intro hzero
  have hmem : 0 ∈ shape.toList := by
    rw [← hzero]
    exact Array.getElem_mem_toList i.isLt
  rcases List.append_of_mem hmem with ⟨l₁, l₂, hlist⟩
  have hnumel : shape.numel = 0 := by
    rw [Shape.numel, ← Array.foldl_toList, hlist, List.foldl_append, List.foldl_cons,
      Nat.mul_zero, foldl_mul_zero]
  omega

/-- Decode a C-contiguous flat index into a multi-dimensional coordinate. -/
private def decodeIndex (shape : Shape) (flat : Fin shape.numel) : Index shape :=
  fun i =>
    have hpos : 0 < shape[i] :=
      dim_pos_of_numel_pos shape (Nat.lt_of_le_of_lt (Nat.zero_le _) flat.isLt) i
    ⟨(flat.val / shape.tailNumel (i.val + 1)) % shape[i], Nat.mod_lt _ hpos⟩

--
-- Values
--

/-- The value of every evaluated node, by node id. -/
abbrev Values (DType : Type) [Datatype DType] :=
  Array (Option ((shape : Shape) × Value DType shape))

private def gather
    {DType : Type}
    [Datatype DType]
    {raw shape : Shape}
    (buffer : Value DType raw)
    (accessor : Accessor shape)
  : Except String (Value DType shape) :=
  Vector.ofFnM fun flat =>
    let srcFlat := accessor.linearIndex (decodeIndex shape flat)
    if h : srcFlat < buffer.size then
      .ok buffer[srcFlat]
    else
      .error s!"accessor index {srcFlat} out of bounds ({buffer.size})"

/-- Materialize the view `t` in C-contiguous order. -/
def Values.read
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (values : Values DType)
    (t : Tensor DType shape)
  : Except String (Value DType shape) :=
  match values[t.id]? with
  | some (some ⟨_, buffer⟩) => gather buffer t.accessor
  | _ => .error s!"node {t.id} was not evaluated"

--
-- CPU evaluator
--

private def evalNode
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (env : {shape : Shape} → In shape → Value DType shape)
    (values : Values DType)
  : Node In DType shape → Except String (Value DType shape)
  | .literal value => .ok value
  | .input name => .ok (env name)
  | .elementwise operator inputs => do
    let operands ← Vector.ofFnM fun i => values.read (inputs i)
    .ok <| Vector.ofFn fun flat => evalOp operator fun i => operands[i][flat]
  | .reduce (inputShape := inputShape) input operator axis => do
    let src ← values.read input
    let dim := inputShape[axis]
    let inner := inputShape.tailNumel (axis.val + 1)
    let read (outFlat r : Nat) : Except String DType :=
      let srcFlat := (outFlat / inner * dim + r) * inner + outFlat % inner
      if h : srcFlat < src.size then
        .ok src[srcFlat]
      else
        .error s!"reduce source index {srcFlat} out of bounds ({src.size})"
    Vector.ofFnM fun outFlat =>
      if dim = 0 then
        emptyReduction operator
      else do
        let first ← read outFlat 0
        (List.range' 1 (dim - 1)).foldlM
          (fun acc r => evalReduceOp operator acc <$> read outFlat r) first

private def operandIds
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
  : Node In DType shape → List NodeId
  | .literal _ => []
  | .input _ => []
  | .elementwise _ inputs => List.ofFn fun i => (inputs i).id
  | .reduce input _ _ => [input.id]

/-- Which nodes `roots` depend on, marked in one sweep down from the last node. -/
private def demanded
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    (graph : Graph In DType)
    (roots : List NodeId)
  : Array Bool :=
  let mark (marked : Array Bool) (id : NodeId) := marked.set! id true
  let marked := roots.foldl mark (Array.replicate graph.nodes.size false)
  graph.nodes.zipIdx.foldr (init := marked) fun (⟨_, node⟩, id) marked =>
    if marked[id]! then (operandIds node).foldl mark marked else marked

/-- Evaluate, in one sweep, each node that `roots` depend on. -/
def eval
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    (graph : Graph In DType)
    (env : {shape : Shape} → In shape → Value DType shape)
    (roots : List NodeId)
  : Except String (Values DType) :=
  let demand := demanded graph roots
  graph.nodes.foldlM (init := #[]) fun values ⟨shape, node⟩ =>
    if demand[values.size]! then do
      let value ← evalNode env values node
      pure (values.push (some ⟨shape, value⟩))
    else
      pure (values.push none)

--
-- Checks
--

private def evalArray
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (env : {shape : Shape} → In shape → Value DType shape)
    (build : Build In DType (Tensor DType shape))
  : Option (Array DType) :=
  let result : Except String (Array DType) := do
    let (out, graph) ← build.run { nodes := #[] }
    let values ← eval graph env [out.id]
    let value ← values.read out
    pure value.toArray
  result.toOption

private inductive ReluBiasInput : Shape → Type where
  | x : ReluBiasInput #[2, 2]
  | b : ReluBiasInput #[2]

private def reluBiasEnv : {shape : Shape} → ReluBiasInput shape → Value Int shape
  | _, .x => ⟨#[1, -3, 2, 0], rfl⟩
  | _, .b => ⟨#[-1, 2], rfl⟩

private def reluBias : Build ReluBiasInput Int (Tensor Int #[2, 2]) := do
  let x ← emit (.input .x)
  let b : Tensor Int #[2, 2] := (← emit (.input .b)).broadcast #[2]
  (← x.add b).unary .relu

/-- Reducing `max` over an empty axis fails, but only if something demands it. -/
private def failingMax
  : Build ReluBiasInput Int (Tensor Int (Shape.eraseAxis #[0] ⟨0, by simp⟩)) := do
  let empty : Tensor Int #[0] ← emit (.literal ⟨#[], rfl⟩)
  empty.reduce .max ⟨0, by simp⟩

#guard evalArray reluBiasEnv reluBias == some #[0, 0, 1, 2]
#guard evalArray reluBiasEnv (do pure ((← reluBias).swapAxes ⟨0, by simp⟩ ⟨1, by simp⟩)) ==
  some #[0, 1, 0, 2]
#guard evalArray reluBiasEnv failingMax == none
#guard evalArray reluBiasEnv (do let _ ← failingMax; reluBias) == some #[0, 0, 1, 2]

end Glean.Tensor.Eval
