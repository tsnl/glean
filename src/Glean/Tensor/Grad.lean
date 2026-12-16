import Glean.Tensor.Basic
import Glean.Tensor.Eval
import Glean.Tensor.Matmul

namespace Glean.Tensor.Grad

open Glean.Tensor.Basic Glean.Tensor.Eval Glean.Tensor.Matmul Glean.Tensor.Perm

--
-- Accessor adjoint (broadcast reduction + inverse permutation)
--

private structure GradView (DType : Type) where
  shape : Shape
  tensor : Tensor DType shape
  pitch : Vector Nat shape.size

private def reduceBroadcastAxes
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    (gv : GradView DType)
  : Build In DType (GradView DType) :=
  let rec go (i : Nat) (cur : GradView DType) : Build In DType (GradView DType) :=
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
    (g : Tensor DType viewShape)
  : Build In DType (Tensor DType rawShape) := do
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
abbrev Adjoints (DType : Type) := Array (Option ((shape : Shape) × Tensor DType shape))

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
    (adjoints : Adjoints DType)
    (t : Tensor DType shape)
    (g : Tensor DType shape)
  : Build In DType (Adjoints DType) := do
  let gRaw : Tensor DType t.raw ← accessorAdjoint t.accessor g
  match adjoints[t.id]? with
  | some (some ⟨existingShape, existing⟩) =>
    if h : existingShape = t.raw then
      let sum ← (h ▸ existing).add gRaw
      pure (adjoints.set! t.id (some ⟨t.raw, sum⟩))
    else
      throw s!"node {t.id} has adjoints of different shapes"
  | _ => pure (adjoints.set! t.id (some ⟨t.raw, gRaw⟩))

/-- Pass the adjoint `g` of `node`, whose buffer `out` views, to the nodes it reads. -/
private def backwardNode
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (adjoints : Adjoints DType)
    (node : Node In DType shape)
    (out g : Tensor DType shape)
  : Build In DType (Adjoints DType) :=
  match node with
  | .literal _ => pure adjoints
  | .input _ => pure adjoints
  | .elementwise op inputs =>
    match op with
    | .neg => do contribute adjoints (inputs 0) (← g.neg)
    | .abs => do contribute adjoints (inputs 0) (← g.mul (← (inputs 0).unary .sign))
    | .relu => do contribute adjoints (inputs 0) (← g.mul (← (inputs 0).unary .step))
    | .step => pure adjoints
    | .sign => pure adjoints
    | .add => do
      let adjoints ← contribute adjoints (inputs 0) g
      contribute adjoints (inputs 1) g
    | .sub => do
      let adjoints ← contribute adjoints (inputs 0) g
      contribute adjoints (inputs 1) (← g.neg)
    | .mul => do
      let adjoints ← contribute adjoints (inputs 0) (← g.mul (inputs 1))
      contribute adjoints (inputs 1) (← g.mul (inputs 0))
    | .div => do
      let adjoints ← contribute adjoints (inputs 0) (← g.div (inputs 1))
      let scaled ← g.mul (← out.neg)
      contribute adjoints (inputs 1) (← scaled.div (inputs 1))
  | .reduce (inputShape := inputShape) input op axis =>
    let bcastAxis : Fin ((inputShape.eraseAxis axis).size + 1) :=
      ⟨axis.val, by simp [Shape.eraseAxis]; omega⟩
    let hShape := insertAxis_eraseAxis inputShape axis
    let gBcast : Tensor DType inputShape :=
      hShape ▸ g.insertBroadcast bcastAxis inputShape[axis]
    match op with
    | .add => contribute adjoints input gBcast
    | .mul => do
      let outBcast : Tensor DType inputShape :=
        hShape ▸ out.insertBroadcast bcastAxis inputShape[axis]
      contribute adjoints input (← gBcast.mul (← outBcast.div input))
    | .max => throw "grad: max reduction derivative not yet supported"
    | .min => throw "grad: min reduction derivative not yet supported"

private def backward
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    (graph : Graph In DType)
    (id : NodeId)
    (adjoints : Adjoints DType)
  : Build In DType (Adjoints DType) :=
  match graph.nodes[id]?, adjoints[id]? with
  | some ⟨shape, node⟩, some (some ⟨adjointShape, g⟩) =>
    if h : adjointShape = shape then
      backwardNode adjoints node (.ofId id) (h ▸ g)
    else
      throw s!"node {id} has an adjoint of the wrong shape"
  | _, _ => pure adjoints

/--
Reverse-mode gradients of `loss`, in one sweep from `loss` down to the first node: each node
passes its summed adjoint to the nodes it reads, and its gradient nodes join the graph.
-/
def grad
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    (loss : Tensor DType #[])
  : Build In DType (Adjoints DType) := do
  let graph ← get
  let seed ← Tensor.fill #[] Datatype.one
  let adjoints ← contribute (Array.replicate (loss.id + 1) none) loss seed
  (List.range (loss.id + 1)).foldrM (backward graph) adjoints

/-- The gradient for the node `t` views, or zero if the loss does not depend on it. -/
def Adjoints.wrt
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (adjoints : Adjoints DType)
    (t : Tensor DType shape)
  : Build In DType (Tensor DType shape) :=
  match adjoints[t.id]? with
  | some (some ⟨adjointShape, g⟩) =>
    if h : adjointShape = shape then
      pure (h ▸ g)
    else
      throw s!"node {t.id} has shape {adjointShape}, not {shape}"
  | _ => Tensor.fill shape Datatype.zero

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

private def gradient
    {In : Shape → Type}
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (loss : Tensor DType #[])
    (t : Tensor DType shape)
  : Build In DType (Tensor DType shape) := do
  let adjoints ← grad loss
  adjoints.wrt t

-- Milestone 1 MLP: encoder -> frozen projection -> output -> SSE loss
private inductive MlpInput : Shape → Type where
  | x : MlpInput #[2, 2]
  | wEnc : MlpInput #[2, 2]
  | bEnc : MlpInput #[2]
  | wProj : MlpInput #[2, 2]
  | wOut : MlpInput #[2, 1]
  | bOut : MlpInput #[1]
  | y : MlpInput #[2, 1]

private def mlpEnv
    (x : Value Int #[2, 2])
    (y : Value Int #[2, 1])
  : {shape : Shape} → MlpInput shape → Value Int shape
  | _, .x => x
  | _, .wEnc => ⟨#[1, -1, 2, 1], rfl⟩
  | _, .bEnc => ⟨#[0, -2], rfl⟩
  | _, .wProj => ⟨#[1, 1, 0, 2], rfl⟩
  | _, .wOut => ⟨#[3, -1], rfl⟩
  | _, .bOut => ⟨#[1], rfl⟩
  | _, .y => y

private def batch1 : {shape : Shape} → MlpInput shape → Value Int shape :=
  mlpEnv ⟨#[1, 1, 0, -1], rfl⟩ ⟨#[4, 0], rfl⟩

private def batch2 : {shape : Shape} → MlpInput shape → Value Int shape :=
  mlpEnv ⟨#[-1, 2, 2, 3], rfl⟩ ⟨#[10, 20], rfl⟩

private structure Mlp where
  x : Tensor Int #[2, 2]
  wEnc : Tensor Int #[2, 2]
  bEnc : Tensor Int #[2]
  wProj : Tensor Int #[2, 2]
  wOut : Tensor Int #[2, 1]
  bOut : Tensor Int #[1]
  enc : Tensor Int #[2, 2]
  proj : Tensor Int #[2, 2]
  pred : Tensor Int #[2, 1]
  loss : Tensor Int #[]

private def mlp : Build MlpInput Int Mlp := do
  let x ← emit (.input .x)
  let wEnc ← emit (.input .wEnc)
  let bEnc ← emit (.input .bEnc)
  let wProj ← emit (.input .wProj)
  let wOut ← emit (.input .wOut)
  let bOut ← emit (.input .bOut)
  let y ← emit (.input .y)
  let enc ← (← (← matmul x wEnc).add (bEnc.broadcast #[2])).unary .relu
  let proj ← matmul enc wProj
  let pred ← (← matmul proj wOut).add (bOut.broadcast #[2])
  let diff ← pred.sub y
  let loss ← (← diff.mul diff).sum
  pure { x, wEnc, bEnc, wProj, wOut, bOut, enc, proj, pred, loss }

#guard evalArray batch1 (do pure (← mlp).enc) == some #[3, 0, 0, 0]
#guard evalArray batch1 (do pure (← mlp).proj) == some #[3, 3, 0, 0]
#guard evalArray batch1 (do pure (← mlp).pred) == some #[7, 1]
#guard evalArray batch1 (do pure (← mlp).loss) == some #[10]

#guard evalArray batch2 (do pure (← mlp).enc) == some #[3, 1, 8, 0]
#guard evalArray batch2 (do pure (← mlp).proj) == some #[3, 5, 8, 8]
#guard evalArray batch2 (do pure (← mlp).pred) == some #[5, 17]
#guard evalArray batch2 (do pure (← mlp).loss) == some #[34]

-- Exact gradients of the loss on `batch1` (flowing through the frozen projection `wProj`):
#guard evalArray batch1 (do let m ← mlp; gradient m.loss m.x) == some #[12, 24, 0, 0]
#guard evalArray batch1 (do let m ← mlp; gradient m.loss m.wEnc) == some #[12, 0, 12, 0]
#guard evalArray batch1 (do let m ← mlp; gradient m.loss m.bEnc) == some #[12, 0]
#guard evalArray batch1 (do let m ← mlp; gradient m.loss m.wProj) == some #[54, -18, 0, 0]
#guard evalArray batch1 (do let m ← mlp; gradient m.loss m.wOut) == some #[18, 18]
#guard evalArray batch1 (do let m ← mlp; gradient m.loss m.bOut) == some #[8]

-- Parameter used twice, and one the loss ignores: loss = sum(x * x + x)
private inductive SharedInput : Shape → Type where
  | x : SharedInput #[2]
  | unused : SharedInput #[2]

private def sharedEnv : {shape : Shape} → SharedInput shape → Value Int shape
  | _, .x => ⟨#[3, -2], rfl⟩
  | _, .unused => ⟨#[5, 5], rfl⟩

private def sharedGradients : Build SharedInput Int (Tensor Int #[2] × Tensor Int #[2]) := do
  let x ← emit (.input .x)
  let unused ← emit (.input .unused)
  let loss ← (← (← x.mul x).add x).sum
  pure (← gradient loss x, ← gradient loss unused)

#guard evalArray sharedEnv (do pure (← sharedGradients).1) == some #[7, -3]
#guard evalArray sharedEnv (do pure (← sharedGradients).2) == some #[0, 0]

-- Float32 matmul gradient: loss = sum(a @ b)
private inductive MatmulInput : Shape → Type where
  | a : MatmulInput #[1, 2]
  | b : MatmulInput #[2, 2]

private def matmulEnv : {shape : Shape} → MatmulInput shape → Value Float32 shape
  | _, .a => ⟨#[1.5, 2.0], rfl⟩
  | _, .b => ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩

private def matmulGradients
  : Build MatmulInput Float32 (Tensor Float32 #[1, 2] × Tensor Float32 #[2, 2]) := do
  let a ← emit (.input .a)
  let b ← emit (.input .b)
  let loss ← (← matmul a b).sum
  pure (← gradient loss a, ← gradient loss b)

#guard evalArray matmulEnv (do pure (← matmulGradients).1) == some #[2.0, 3.5]
#guard evalArray matmulEnv (do pure (← matmulGradients).2) == some #[1.5, 1.5, 2.0, 2.0]

end Glean.Tensor.Grad
