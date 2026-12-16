import Glean.Tensor.Backend
import Glean.Tensor.Dense
import Glean.Tensor.Matmul
import Glean.Tensor.Program
import Glean.Tensor.Pytree

namespace Glean.Tensor

--
-- Taped backend
--

/-- A buffer of `S`, and the tape entry that made it if the loss may depend on it. -/
structure Taped (S : Shape → Type) (shape : Shape) where
  entry : Option Nat
  value : S shape

/-- The primitive that made `out`, or `none` if `out` is a parameter. -/
structure TapeEntry (DType : Type) (S : Shape → Type) where
  {shape : Shape}
  prim : Option (Prim DType (Taped S) shape)
  out : S shape

abbrev Tape (DType : Type) (S : Shape → Type) := Array (TapeEntry DType S)

private def Tensor.untaped
    {S : Shape → Type}
    {shape : Shape}
    (t : Tensor (Taped S) shape)
  : Tensor S shape :=
  t.withStorage t.storage.value

/-- A tensor the loss does not differentiate through. -/
private def Tensor.constant
    {S : Shape → Type}
    {shape : Shape}
    (t : Tensor S shape)
  : Tensor (Taped S) shape :=
  t.withStorage ⟨none, t.storage⟩

private def record
    {S : Shape → Type}
    {DType : Type}
    {M : Type → Type}
    [Monad M]
    {shape : Shape}
    (prim : Option (Prim DType (Taped S) shape))
    (out : S shape)
  : StateT (Tape DType S) M (Taped S shape) :=
  modifyGet fun tape => (⟨some tape.size, out⟩, tape.push { prim, out })

/--
Reverse-mode recording over any backend `S`: each primitive runs on `S`, and is taped if one of
its operands is.
-/
instance {S : Shape → Type} {DType : Type} [Backend S DType] : Backend (Taped S) DType where
  Run := StateT (Tape DType S) (Backend.Run S)
  prim p := do
    let out ← Backend.prim (S := S) (Id.run (p.mapM fun buffer => pure buffer.value))
    if (p.operands (·.entry.isSome)).any id then record (some p) out else pure ⟨none, out⟩

--
-- Accessor adjoint (broadcast reduction + inverse permutation)
--

private structure GradView (S : Shape → Type) where
  shape : Shape
  tensor : Tensor S shape
  pitch : Vector Nat shape.size

private def reduceBroadcastAxes
    {S : Shape → Type}
    {DType : Type}
    [Backend S DType]
    (gv : GradView S)
  : Backend.Run S (GradView S) :=
  let rec go (i : Nat) (cur : GradView S) : Backend.Run S (GradView S) :=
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
    {S : Shape → Type}
    {DType : Type}
    [Backend S DType]
    {rawShape viewShape : Shape}
    (acc : Accessor viewShape)
    (g : Tensor S viewShape)
  : Backend.Run S (Tensor S rawShape) := do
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

/-- The gradient of each tape entry so far, in the shape of the entry's buffer. -/
private abbrev Adjoints (S : Shape → Type) := Array (Option ((shape : Shape) × Tensor S shape))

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

/--
Add `g`, the gradient for the view `t`, to the adjoint of the entry that made `t`'s buffer.
`g` is computed only if that buffer is taped.
-/
private def contribute
    {S : Shape → Type}
    {DType : Type}
    [Backend S DType]
    {shape : Shape}
    (adjoints : Adjoints S)
    (t : Tensor (Taped S) shape)
    (g : Unit → Backend.Run S (Tensor S shape))
  : Backend.Run S (Adjoints S) := do
  let some id := t.storage.entry | pure adjoints
  let gRaw : Tensor S t.raw ← accessorAdjoint t.accessor (← g ())
  match adjoints[id]? with
  | some (some ⟨existingShape, existing⟩) =>
    if h : existingShape = t.raw then
      pure (adjoints.set! id (some ⟨t.raw, ← (h ▸ existing) + gRaw⟩))
    else
      throw s!"tape entry {id} has adjoints of different shapes"
  | _ => pure (adjoints.set! id (some ⟨t.raw, gRaw⟩))

/-- Pass the adjoint `g` of `p`, whose buffer `out` views, to the entries it reads. -/
private def backwardPrim
    {S : Shape → Type}
    {DType : Type}
    [Backend S DType]
    {shape : Shape}
    (adjoints : Adjoints S)
    (p : Prim DType (Taped S) shape)
    (out g : Tensor S shape)
  : Backend.Run S (Adjoints S) :=
  match p with
  | .literal _ => pure adjoints
  | .elementwise op inputs =>
    match op with
    | .neg => contribute adjoints (inputs 0) fun _ => g.neg
    | .abs => contribute adjoints (inputs 0) fun _ => do g * (← (inputs 0).untaped.unary .sign)
    | .relu => contribute adjoints (inputs 0) fun _ => do g * (← (inputs 0).untaped.unary .step)
    | .step => pure adjoints
    | .sign => pure adjoints
    | .add => do
      let adjoints ← contribute adjoints (inputs 0) fun _ => pure g
      contribute adjoints (inputs 1) fun _ => pure g
    | .sub => do
      let adjoints ← contribute adjoints (inputs 0) fun _ => pure g
      contribute adjoints (inputs 1) fun _ => g.neg
    | .mul => do
      let adjoints ← contribute adjoints (inputs 0) fun _ => g * (inputs 1).untaped
      contribute adjoints (inputs 1) fun _ => g * (inputs 0).untaped
    | .div => do
      let adjoints ← contribute adjoints (inputs 0) fun _ => g / (inputs 1).untaped
      contribute adjoints (inputs 1) fun _ => do (← g * (← out.neg)) / (inputs 1).untaped
  | .reduce (inputShape := inputShape) input op axis =>
    let bcastAxis : Fin ((inputShape.eraseAxis axis).size + 1) :=
      ⟨axis.val, by simp [Shape.eraseAxis]; omega⟩
    let hShape := insertAxis_eraseAxis inputShape axis
    let gBcast : Tensor S inputShape :=
      hShape ▸ g.insertBroadcast bcastAxis inputShape[axis]
    match op with
    | .add => contribute adjoints input fun _ => pure gBcast
    | .mul =>
      let outBcast : Tensor S inputShape :=
        hShape ▸ out.insertBroadcast bcastAxis inputShape[axis]
      contribute adjoints input fun _ => do gBcast * (← outBcast / input.untaped)
    | .max => throw "grad: max reduction derivative not yet supported"
    | .min => throw "grad: min reduction derivative not yet supported"

private def backwardEntry
    {S : Shape → Type}
    {DType : Type}
    [Backend S DType]
    (tape : Tape DType S)
    (id : Nat)
    (adjoints : Adjoints S)
  : Backend.Run S (Adjoints S) :=
  match tape[id]?, adjoints[id]? with
  | some entry, some (some ⟨adjointShape, g⟩) =>
    match entry.prim with
    | none => pure adjoints
    | some p =>
      if h : adjointShape = entry.shape then
        backwardPrim adjoints p (.ofStorage entry.out) (h ▸ g)
      else
        throw s!"tape entry {id} has an adjoint of the wrong shape"
  | _, _ => pure adjoints

/--
Reverse-mode gradients of `loss`, in one sweep from the last tape entry down to the first: each
entry passes its summed adjoint to the entries it reads.
-/
private def Tape.backward
    {S : Shape → Type}
    {DType : Type}
    [Backend S DType]
    [Datatype DType]
    (tape : Tape DType S)
    (loss : Tensor (Taped S) #[])
  : Backend.Run S (Adjoints S) := do
  let seed _ := Tensor.fill #[] Datatype.one
  let adjoints ← contribute (Array.replicate tape.size none) loss seed
  (List.range tape.size).foldrM (backwardEntry tape) adjoints

/-- The gradient for the buffer `param`, or zero if the loss does not depend on it. -/
private def Adjoints.wrt
    {S : Shape → Type}
    {DType : Type}
    [Backend S DType]
    [Datatype DType]
    {shape : Shape}
    (adjoints : Adjoints S)
    (param : Taped S shape)
  : Backend.Run S (Tensor S shape) :=
  match param.entry.bind (adjoints[·]?) with
  | some (some ⟨adjointShape, g⟩) =>
    if h : adjointShape = shape then
      pure (h ▸ g)
    else
      throw s!"tape entry has shape {adjointShape}, not {shape}"
  | _ => Tensor.fill shape Datatype.zero

/--
`f params consts` and its gradient with respect to each buffer of `params`, computed on `S`.
`f` is written once for every backend, and here runs on the taped one.
-/
def valueAndGrad
    {S : Shape → Type}
    {DType : Type}
    [Backend S DType]
    [Datatype DType]
    {P C : (Shape → Type) → Type}
    [Pytree P]
    [Pytree C]
    (f :
      {T : Shape → Type} → [Backend T DType] →
        P (Tensor T) → C (Tensor T) → Backend.Run T (Tensor T #[]))
    (params : P S)
    (consts : C (Tensor S))
  : Backend.Run S (Tensor S #[] × P (Tensor S)) := do
  let traced : StateT (Tape DType S) (Backend.Run S) (P (Taped S) × Tensor (Taped S) #[]) := do
    let leaves ← Pytree.mapM (fun _ value => record none value) params
    let loss ← f (T := Taped S) (Pytree.tensors leaves) (Pytree.map (fun _ c => c.constant) consts)
    pure (leaves, loss)
  let ((leaves, loss), tape) ← traced.run #[]
  let adjoints ← tape.backward loss
  pure (loss.untaped, ← Pytree.mapM (fun _ leaf => adjoints.wrt leaf) leaves)

--
-- Checks
--

private structure Pair (s t : Shape) (F : Shape → Type) where
  first : F s
  second : F t
deriving Pytree

private structure Leaf (shape : Shape) (F : Shape → Type) where
  leaf : F shape
deriving Pytree

private structure Problem (P C : (Shape → Type) → Type) (F : Shape → Type) where
  params : P F
  consts : C F
deriving Pytree

private structure Solution (P : (Shape → Type) → Type) (F : Shape → Type) where
  loss : F #[]
  grads : P F
deriving Pytree

/-- Solve `problem` eagerly, and by replaying its traced program; `none` unless they agree. -/
private def solve
    {DType : Type}
    [Datatype DType]
    [BEq DType]
    {P C : (Shape → Type) → Type}
    [Pytree P]
    [Pytree C]
    (f :
      {T : Shape → Type} → [Backend T DType] →
        P (Tensor T) → C (Tensor T) → Backend.Run T (Tensor T #[]))
    (problem : Problem P C (Value DType))
  : Option (Solution P fun _ => Array DType) :=
  let solve {T : Shape → Type} [Backend T DType] (problem : Problem P C T)
    : Backend.Run T (Solution P (Tensor T)) := do
    let (loss, grads) ← valueAndGrad f problem.params (Pytree.tensors problem.consts)
    pure { loss, grads }
  let arrays (solution : Solution P (Tensor (Value DType))) : Solution P fun _ => Array DType :=
    Pytree.map (fun _ t => t.value.toArray) solution
  let leaves (solution : Solution P fun _ => Array DType) : List (Array DType) :=
    let collect : StateM (List (Array DType)) (Solution P fun _ => Unit) :=
      Pytree.mapM (fun _ leaf => modify (leaf :: ·)) solution
    (Id.run (collect.run [])).2
  let result : Except String _ := do
    let eager := arrays (← solve problem)
    let program ← Program.stage solve
    let lazy := arrays (← program.run problem)
    if leaves eager == leaves lazy then pure eager else throw "eager and lazy results differ"
  result.toOption

-- Encoder -> projection -> output -> SSE loss, differentiated with respect to everything but `y`.
private structure Mlp (F : Shape → Type) where
  x : F #[2, 2]
  wEnc : F #[2, 2]
  bEnc : F #[2]
  wProj : F #[2, 2]
  wOut : F #[2, 1]
  bOut : F #[1]
deriving Pytree

private def mlpLoss
    {T : Shape → Type}
    [Backend T Int]
    (m : Mlp (Tensor T))
    (y : Leaf #[2, 1] (Tensor T))
  : Backend.Run T (Tensor T #[]) := do
  let bEnc : Tensor T #[2, 2] := m.bEnc.broadcast #[2]
  let enc ← (← (← matmul m.x m.wEnc) + bEnc).relu
  let proj ← matmul enc m.wProj
  let bOut : Tensor T #[2, 1] := m.bOut.broadcast #[2]
  let diff ← (← (← matmul proj m.wOut) + bOut) - y.leaf
  (← diff * diff).sum

private def mlp : Option (Solution Mlp fun _ => Array Int) :=
  solve mlpLoss {
    params := {
      x := ⟨#[1, 1, 0, -1], rfl⟩
      wEnc := ⟨#[1, -1, 2, 1], rfl⟩
      bEnc := ⟨#[0, -2], rfl⟩
      wProj := ⟨#[1, 1, 0, 2], rfl⟩
      wOut := ⟨#[3, -1], rfl⟩
      bOut := ⟨#[1], rfl⟩ }
    consts := ⟨⟨#[4, 0], rfl⟩⟩ }

#guard mlp.map (·.loss) == some #[10]
#guard mlp.map (·.grads.x) == some #[12, 24, 0, 0]
#guard mlp.map (·.grads.wEnc) == some #[12, 0, 12, 0]
#guard mlp.map (·.grads.bEnc) == some #[12, 0]
#guard mlp.map (·.grads.wProj) == some #[54, -18, 0, 0]
#guard mlp.map (·.grads.wOut) == some #[18, 18]
#guard mlp.map (·.grads.bOut) == some #[8]

-- A parameter used twice, and one the loss ignores: loss = sum(x * x + x * c)
private def sharedLoss
    {T : Shape → Type}
    [Backend T Int]
    (params : Pair #[2] #[2] (Tensor T))
    (c : Leaf #[2] (Tensor T))
  : Backend.Run T (Tensor T #[]) := do
  let x := params.first
  (← (← x * x) + (← x * c.leaf)).sum

private def shared : Option (Solution (Pair #[2] #[2]) fun _ => Array Int) :=
  solve sharedLoss { params := ⟨⟨#[3, -2], rfl⟩, ⟨#[5, 5], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

#guard shared.map (·.grads.first) == some #[7, -3]
#guard shared.map (·.grads.second) == some #[0, 0]

-- loss = sum((a @ b) * c), with c all ones
private def matmulLoss
    {T : Shape → Type}
    [Backend T Float32]
    (params : Pair #[1, 2] #[2, 2] (Tensor T))
    (c : Leaf #[1, 2] (Tensor T))
  : Backend.Run T (Tensor T #[]) := do
  (← (← matmul params.first params.second) * c.leaf).sum

private def matmulGrads : Option (Solution (Pair #[1, 2] #[2, 2]) fun _ => Array Float32) :=
  solve matmulLoss
    { params := ⟨⟨#[1.5, 2.0], rfl⟩, ⟨#[2.0, 0.0, 0.5, 3.0], rfl⟩⟩, consts := ⟨⟨#[1, 1], rfl⟩⟩ }

#guard matmulGrads.map (·.grads.first) == some #[2.0, 3.5]
#guard matmulGrads.map (·.grads.second) == some #[1.5, 1.5, 2.0, 2.0]

end Glean.Tensor
