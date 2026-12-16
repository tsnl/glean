import Glean.Tensor.Basic
import Glean.Tensor.Eval
import Glean.Tensor.Matmul

namespace Glean.Tensor.Grad

open Glean.Tensor.Basic Glean.Tensor.Eval Glean.Tensor.Matmul Glean.Tensor.Perm

--
-- Elementwise graph builders
--

private def unary
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (op : Op 1)
    (x : Tensor DType shape)
  : Tensor DType shape :=
  .ofNode <| .elementwise op fun
    | ⟨0, _⟩ => x

private def binary
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (op : Op 2)
    (a b : Tensor DType shape)
  : Tensor DType shape :=
  .ofNode <| .elementwise op fun
    | ⟨0, _⟩ => a
    | ⟨1, _⟩ => b

private def zeros
    {DType : Type}
    [Datatype DType]
    (shape : Shape)
  : Tensor DType shape :=
  .literal (Vector.replicate shape.numel Datatype.zero)

private def oneScalar
    {DType : Type}
    [Datatype DType]
  : Tensor DType #[] :=
  .literal ⟨#[Datatype.one], rfl⟩

--
-- Accessor adjoint (broadcast reduction + inverse permutation)
--

private structure GradView (DType : Type) [Datatype DType] where
  shape : Shape
  tensor : Tensor DType shape
  pitch : Vector Nat shape.size

private def reduceBroadcastAxes
    {DType : Type}
    [Datatype DType]
    (gv : GradView DType)
  : GradView DType :=
  let rec go (i : Nat) (cur : GradView DType) : GradView DType :=
    match i with
    | 0 => cur
    | i' + 1 =>
      if h : i' < cur.shape.size then
        let axis : Fin cur.shape.size := ⟨i', h⟩
        if cur.pitch[axis] == 0 then
          let nextTensor : Tensor DType (cur.shape.eraseAxis axis) :=
            .ofNode (.reduce cur.tensor .add axis)
          let nextPitch : Vector Nat (cur.shape.eraseAxis axis).size :=
            (cur.pitch.eraseIdx i' h).cast (by simp [Shape.eraseAxis])
          go i' ⟨cur.shape.eraseAxis axis, nextTensor, nextPitch⟩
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

/-- Push upstream gradient `g` (in `viewShape`) back into `node`'s dense `rawShape` buffer. -/
def accessorAdjoint
    {DType : Type}
    [Datatype DType]
    {rawShape viewShape : Shape}
    (acc : Accessor viewShape)
    (g : Tensor DType viewShape)
  : Except String (Tensor DType rawShape) :=
  if acc.offset != 0 then
    .error s!"accessorAdjoint: non-zero offset ({acc.offset}) not supported"
  else
    let reduced := reduceBroadcastAxes ⟨viewShape, g, acc.pitch⟩
    let rawPitch := (Accessor.contiguous rawShape).pitch
    if hEq : reduced.shape = rawShape then
      if reduced.pitch.toArray == rawPitch.toArray then
        .ok (hEq ▸ reduced.tensor)
      else
        match findInversePerm reduced.shape rawShape reduced.pitch rawPitch with
        | none => .error "accessorAdjoint: cannot invert non-contiguous accessor"
        | some perm =>
          if hPerm : reduced.shape.permute perm = rawShape then
            .ok (hPerm ▸ reduced.tensor.permute perm)
          else
            .error "accessorAdjoint: permuted shape mismatch"
    else
      match findInversePerm reduced.shape rawShape reduced.pitch rawPitch with
      | none => .error "accessorAdjoint: cannot invert accessor to raw shape"
      | some perm =>
        if hPerm : reduced.shape.permute perm = rawShape then
          .ok (hPerm ▸ reduced.tensor.permute perm)
        else
          .error "accessorAdjoint: permuted shape mismatch"

--
-- Reverse-mode differentiation
--

/-- Accumulated symbolic gradients keyed by input `id`. -/
abbrev GradMap (DType : Type) [Datatype DType] :=
  Std.HashMap Nat ((s : Shape) × Tensor DType s)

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

private def recordInputGrad
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (grads : GradMap DType)
    (id : Nat)
    (g : Tensor DType shape)
  : Except String (GradMap DType) :=
  match grads.get? id with
  | none => .ok (grads.insert id ⟨shape, g⟩)
  | some ⟨existingShape, existing⟩ =>
    if h : existingShape = shape then
      .ok (grads.insert id ⟨shape, binary .add (h ▸ existing) g⟩)
    else
      .error s!"input id {id} used with conflicting shapes"

mutual
  private def accumNode
      {DType : Type}
      [Datatype DType]
      {shape : Shape}
      (grads : GradMap DType)
      (node : Node DType shape)
      (g : Tensor DType shape)
    : Except String (GradMap DType) :=
    match node with
    | .literal _ => .ok grads
    | .input id => recordInputGrad grads id g
    | .elementwise op inputs =>
      match op with
      | .neg => accumTensor grads (inputs 0) (unary .neg g)
      | .abs => accumTensor grads (inputs 0) (binary .mul g (unary .sign (inputs 0)))
      | .relu => accumTensor grads (inputs 0) (binary .mul g (unary .step (inputs 0)))
      | .step => accumTensor grads (inputs 0) (zeros shape)
      | .sign => accumTensor grads (inputs 0) (zeros shape)
      | .add => do
        let grads ← accumTensor grads (inputs 0) g
        accumTensor grads (inputs 1) g
      | .sub => do
        let grads ← accumTensor grads (inputs 0) g
        accumTensor grads (inputs 1) (unary .neg g)
      | .mul => do
        let grads ← accumTensor grads (inputs 0) (binary .mul g (inputs 1))
        accumTensor grads (inputs 1) (binary .mul g (inputs 0))
      | .div => do
        let out : Tensor DType shape := .ofNode (.elementwise .div inputs)
        let d0 := binary .div g (inputs 1)
        let d1 := binary .div (binary .mul g (unary .neg out)) (inputs 1)
        let grads ← accumTensor grads (inputs 0) d0
        accumTensor grads (inputs 1) d1
    | .reduce (inputShape := inputShape) input op axis =>
      let bcastAxis : Fin ((inputShape.eraseAxis axis).size + 1) :=
        ⟨axis.val, by simp [Shape.eraseAxis]; omega⟩
      let hShape := insertAxis_eraseAxis inputShape axis
      let gBcast : Tensor DType inputShape :=
        hShape ▸ g.insertBroadcast bcastAxis inputShape[axis]
      match op with
      | .add => accumTensor grads input gBcast
      | .mul =>
        let out : Tensor DType (inputShape.eraseAxis axis) :=
          .ofNode (.reduce input .mul axis)
        let outBcast : Tensor DType inputShape :=
          hShape ▸ out.insertBroadcast bcastAxis inputShape[axis]
        accumTensor grads input (binary .mul gBcast (binary .div outBcast input))
      | .max => .error "grad: max reduction derivative not yet supported"
      | .min => .error "grad: min reduction derivative not yet supported"

  private def accumTensor
      {DType : Type}
      [Datatype DType]
      {shape : Shape}
      (grads : GradMap DType)
      (t : Tensor DType shape)
      (g : Tensor DType shape)
    : Except String (GradMap DType) :=
    match t with
    | .mk node acc => do
      let gNode ← accessorAdjoint acc g
      accumNode grads node gNode
end

/-- Compute symbolic reverse-mode gradients of a scalar `loss` w.r.t. all reachable inputs. -/
def grad
    {DType : Type}
    [Datatype DType]
    (loss : Tensor DType #[])
  : Except String (GradMap DType) :=
  accumTensor Std.HashMap.emptyWithCapacity loss oneScalar

/-- Extract the symbolic gradient tensor for input `id`, checking its expected `shape`. -/
def gradFor
    {DType : Type}
    [Datatype DType]
    (grads : GradMap DType)
    (shape : Shape)
    (id : Nat)
  : Except String (Tensor DType shape) :=
  match grads.get? id with
  | none => .error s!"no gradient for input id {id}"
  | some ⟨s, t⟩ =>
    if h : s = shape then
      .ok (h ▸ t)
    else
      .error s!"gradient shape mismatch for input id {id}"

--
-- Checks
--

private def evalArray
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (env : Env DType)
    (t : Tensor DType shape)
  : Option (Array DType) :=
  (eval env t).toOption.map (·.toArray)

private def evalGrad
    {DType : Type}
    [Datatype DType]
    (env : Env DType)
    (loss : Tensor DType #[])
    (shape : Shape)
    (id : Nat)
  : Option (Array DType) :=
  let res : Except String (Array DType) := do
    let grads ← grad loss
    let g ← gradFor grads shape id
    let v ← eval env g
    .ok v.toArray
  res.toOption

-- Milestone 1 MLP: encoder -> frozen projection -> output -> SSE loss
private def mlpEnc : Tensor Int #[2, 2] :=
  let x : Tensor Int #[2, 2] := .input #[2, 2] 0
  let wEnc : Tensor Int #[2, 2] := .input #[2, 2] 1
  let bEnc : Tensor Int #[2] := .input #[2] 2
  unary .relu (binary .add (matmul x wEnc) (bEnc.broadcast #[2]))

private def mlpProj : Tensor Int #[2, 2] :=
  matmul mlpEnc (.input #[2, 2] 3)

private def mlpPred : Tensor Int #[2, 1] :=
  let wOut : Tensor Int #[2, 1] := .input #[2, 1] 4
  let bOut : Tensor Int #[1] := .input #[1] 5
  binary .add (matmul mlpProj wOut) (bOut.broadcast #[2])

private def mlpLoss : Tensor Int #[] :=
  let diff := binary .sub mlpPred (.input #[2, 1] 6)
  let sq := binary .mul diff diff
  let s1 : Tensor Int #[2] :=
    (by simp [Shape.eraseAxis] : Shape.eraseAxis #[2, 1] ⟨1, by simp⟩ = #[2]) ▸
      .ofNode (.reduce sq .add ⟨1, by simp⟩)
  (by simp [Shape.eraseAxis] : Shape.eraseAxis #[2] ⟨0, by simp⟩ = #[]) ▸
    .ofNode (.reduce s1 .add ⟨0, by simp⟩)

private def mlpWeights : List (Nat × Array Int) :=
  [ (1, #[1, -1, 2, 1])
  , (2, #[0, -2])
  , (3, #[1, 1, 0, 2])
  , (4, #[3, -1])
  , (5, #[1])
  ]

private def batch1 : Env Int :=
  Std.HashMap.ofList ((0, #[1, 1, 0, -1]) :: (6, #[4, 0]) :: mlpWeights)

private def batch2 : Env Int :=
  Std.HashMap.ofList ((0, #[-1, 2, 2, 3]) :: (6, #[10, 20]) :: mlpWeights)

#guard evalArray batch1 mlpEnc == some #[3, 0, 0, 0]
#guard evalArray batch1 mlpProj == some #[3, 3, 0, 0]
#guard evalArray batch1 mlpPred == some #[7, 1]
#guard evalArray batch1 mlpLoss == some #[10]

#guard evalArray batch2 mlpEnc == some #[3, 1, 8, 0]
#guard evalArray batch2 mlpProj == some #[3, 5, 8, 8]
#guard evalArray batch2 mlpPred == some #[5, 17]
#guard evalArray batch2 mlpLoss == some #[34]

-- Exact gradients of `mlpLoss` on `batch1` (flowing through the frozen projection `wProj`):
#guard evalGrad batch1 mlpLoss #[2, 2] 0 == some #[12, 24, 0, 0]
#guard evalGrad batch1 mlpLoss #[2, 2] 1 == some #[12, 0, 12, 0]
#guard evalGrad batch1 mlpLoss #[2] 2 == some #[12, 0]
#guard evalGrad batch1 mlpLoss #[2, 2] 3 == some #[54, -18, 0, 0]
#guard evalGrad batch1 mlpLoss #[2, 1] 4 == some #[18, 18]
#guard evalGrad batch1 mlpLoss #[1] 5 == some #[8]

-- Unreachable parameter gets no gradient:
#guard evalGrad batch1 mlpLoss #[2] 99 == none

-- Parameter used twice: loss = sum(x * x + x), so d(loss)/dx = 2*x + 1
private def sharedParamLoss : Tensor Int #[] :=
  let x : Tensor Int #[2] := .input #[2] 0
  let y := binary .add (binary .mul x x) x
  (by simp [Shape.eraseAxis] : Shape.eraseAxis #[2] ⟨0, by simp⟩ = #[]) ▸
    .ofNode (.reduce y .add ⟨0, by simp⟩)

private def sharedParamEnv : Env Int :=
  Std.HashMap.ofList [(0, #[3, -2])]

#guard evalGrad sharedParamEnv sharedParamLoss #[2] 0 == some #[7, -3]

-- Float32 matmul gradient check: loss = sum(a @ b)
private def matmulF32Loss : Tensor Float32 #[] :=
  let m : Tensor Float32 #[1, 2] := matmul (.input #[1, 2] 0) (.input #[2, 2] 1)
  let s1 : Tensor Float32 #[1] :=
    (by simp [Shape.eraseAxis] : Shape.eraseAxis #[1, 2] ⟨1, by simp⟩ = #[1]) ▸
      .ofNode (.reduce m .add ⟨1, by simp⟩)
  (by simp [Shape.eraseAxis] : Shape.eraseAxis #[1] ⟨0, by simp⟩ = #[]) ▸
    .ofNode (.reduce s1 .add ⟨0, by simp⟩)

private def envMatmulF32 : Env Float32 :=
  Std.HashMap.ofList [(0, #[1.5, 2.0]), (1, #[2.0, 0.0, 0.5, 3.0])]

#guard evalGrad envMatmulF32 matmulF32Loss #[1, 2] 0 == some #[2.0, 3.5]
#guard evalGrad envMatmulF32 matmulF32Loss #[2, 2] 1 == some #[1.5, 1.5, 2.0, 2.0]

end Glean.Tensor.Grad
