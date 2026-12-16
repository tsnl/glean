import Glean.Tensor.IR

namespace Glean.Tensor

--
-- Denotational values for `Ty`
--

mutual
  @[reducible]
  def Ty.Denote : Ty → Type
    | .tensor d shape => Value d.Host shape
    | .tuple ts => Ty.DenoteList ts
    | .sum a b => Sum (Ty.Denote a) (Ty.Denote b)
    | .fn a b => Nat → Ty.Denote a → Except String (Ty.Denote b)

  @[reducible]
  def Ty.DenoteList : List Ty → Type
    | [] => PUnit
    | t :: ts => Ty.Denote t × Ty.DenoteList ts
end

private def lookupEnv
    {Γ : List Ty}
    {ty : Ty}
  : Member ty Γ → Ty.DenoteList Γ → Ty.Denote ty
  | .head, (v, _) => v
  | .tail m, (_, env) => lookupEnv m env

--
-- Scalar and tensor builtin evaluation
--

private def evalArithOp
    {α : Type}
    [Datatype α]
    {k : Nat}
  : Op k → (Fin k → α) → α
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

private def evalArithDType
    (d : DType)
    {k : Nat}
    (op : Op k)
    (args : Fin k → d.Host)
  : Except String d.Host :=
  match d with
  | .f32 => .ok (evalArithOp op args)
  | .f16 => .ok (evalArithOp op args)
  | .bf16 => .ok (evalArithOp op args)
  | .i32 => .ok (evalArithOp op args)
  | .u32 => .ok (evalArithOp op args)
  | .bool => .error "eval: arithmetic operator on bool"

private def evalCmp (d : DType) (op : CmpOp) (a b : d.Host) : Bool :=
  match op with
  | .lt => DType.ltHost d a b
  | .le => DType.ltHost d a b || DType.beqHost d a b
  | .eq => DType.beqHost d a b

private def evalBoolOp {k : Nat} : BoolOp k → (Fin k → Bool) → Bool
  | .not, args => !(args 0)
  | .and, args => args 0 && args 1
  | .or, args => args 0 || args 1

private def evalReduceStep
    {α : Type}
    [Datatype α]
    (op : ReduceOp)
    (a b : α)
  : α :=
  match op with
  | .add => Datatype.add a b
  | .mul => Datatype.mul a b
  | .max => if Datatype.lt a b then b else a
  | .min => if Datatype.lt a b then a else b

private def emptyReduceVal {α : Type} [Datatype α] : ReduceOp → Except String α
  | .add => .ok Datatype.zero
  | .mul => .ok Datatype.one
  | .max => .error "cannot reduce max over size-0 axis"
  | .min => .error "cannot reduce min over size-0 axis"

private def unpackUniformTuple
    {t : Ty}
  : (k : Nat) → Ty.DenoteList (List.replicate k t) → Vector (Ty.Denote t) k
  | 0, _ => ⟨#[], rfl⟩
  | k + 1, (x, rest) =>
    let tail := unpackUniformTuple k rest
    ⟨#[x] ++ tail.toArray, by simp [tail.size_toArray]; omega⟩

private def evalReduceTensor
    {α : Type}
    [Datatype α]
    {shape : Shape}
    (op : ReduceOp)
    (axis : Fin shape.size)
    (input : Value α shape)
  : Except String (Value α (shape.eraseAxis axis)) := do
  let outShape := shape.eraseAxis axis
  let axisDim := shape[axis]
  let innerStride := shape.tailNumel (axis.val + 1)
  if axisDim == 0 then
    let fill ← emptyReduceVal op
    pure (Vector.replicate outShape.numel fill)
  else
    have : Inhabited α := ⟨Datatype.zero⟩
    let arr := input.toArray
    pure <| Vector.ofFn fun outFlat =>
      let atR (r : Nat) : α :=
        let inFlat := (outFlat.val / innerStride * axisDim + r) * innerStride +
          outFlat.val % innerStride
        arr[inFlat]!
      Fin.foldl (axisDim - 1)
        (fun acc r => evalReduceStep op acc (atR (r.val + 1)))
        (atR 0)

private def evalReduceDType
    (d : DType)
    {shape : Shape}
    (op : ReduceOp)
    (axis : Fin shape.size)
    (input : Value d.Host shape)
  : Except String (Value d.Host (shape.eraseAxis axis)) :=
  match d with
  | .f32 => evalReduceTensor op axis input
  | .f16 => evalReduceTensor op axis input
  | .bf16 => evalReduceTensor op axis input
  | .i32 => evalReduceTensor op axis input
  | .u32 => evalReduceTensor op axis input
  | .bool => .error "eval: reduce on bool"

private def evalViewTensor
    {d : DType}
    {raw shape : Shape}
    (axes : AxisMap raw shape)
    (input : Value d.Host raw)
  : Value d.Host shape :=
  have : Inhabited d.Host := ⟨DType.defaultHost d⟩
  let acc := axes.toAccessor
  let strides := (Accessor.contiguous shape).pitch
  let src := input.toArray
  Vector.ofFn fun flat =>
    let coord : Index shape := fun i =>
      let dim := shape[i]
      if h : 0 < dim then
        ⟨(flat.val / strides[i]) % dim, Nat.mod_lt _ h⟩
      else
        -- Unreachable since `flat.val < shape.numel` implies every dimension is positive.
        ⟨0, by
          exfalso
          have hzero : dim = 0 := Nat.eq_zero_of_not_pos h
          have hmem : 0 ∈ shape.toList := by
            rw [← hzero]
            exact Array.getElem_mem_toList i.isLt
          rcases List.append_of_mem hmem with ⟨l₁, l₂, hlist⟩
          have hfoldZero : ∀ l : List Nat, l.foldl (· * ·) 0 = 0 := by
            intro l; induction l with | nil => rfl | cons _ _ ih => simpa using ih
          have hnumel : shape.numel = 0 := by
            rw [Shape.numel, ← Array.foldl_toList, hlist, List.foldl_append, List.foldl_cons,
              Nat.mul_zero, hfoldZero]
          have hlt := flat.isLt
          omega⟩
    src[acc.linearIndex coord]!

private def evalBuiltin {ty : Ty} : Builtin ty → Ty.Denote ty
  | .literal v => v
  | .op (d := d) (shape := shape) (k := k) operator =>
    fun _ argTuple => do
      let args := unpackUniformTuple k argTuple
      Vector.ofFnM fun flat =>
        evalArithDType d operator fun i => (args[i])[flat]
  | .cmp (d := d) (shape := shape) operator =>
    fun _ (a, b, _) =>
      .ok (Vector.ofFn fun flat => evalCmp d operator a[flat] b[flat])
  | .boolOp (shape := shape) (k := k) operator =>
    fun _ argTuple =>
      let args := unpackUniformTuple k argTuple
      .ok (Vector.ofFn fun flat => evalBoolOp operator fun i => (args[i])[flat])
  | .reduce (d := d) operator axis =>
    fun _ input => evalReduceDType d operator axis input
  | .view axes =>
    fun _ input => .ok (evalViewTensor axes input)
  | .inl => fun _ x => .ok (.inl x)
  | .inr => fun _ x => .ok (.inr x)
  | .branch =>
    fun fuel (cond, thenFn, elseFn, _) =>
      if cond[0] then thenFn fuel PUnit.unit else elseFn fuel PUnit.unit
  | .case =>
    fun fuel (scrut, onLeft, onRight, _) =>
      match scrut with
      | .inl a => onLeft fuel a
      | .inr b => onRight fuel b

--
-- Core Term evaluator
--

private def runIter
    {a b : Ty}
    (step : Nat → Ty.Denote a → Except String (Sum (Ty.Denote a) (Ty.Denote b)))
  : Nat → Ty.Denote a → Except String (Ty.Denote b)
  | 0, _ => .error "eval: iter exceeded fuel limit"
  | fuel + 1, state => do
    match ← step fuel state with
    | .inl next => runIter step fuel next
    | .inr res => pure res

mutual
  def evalTerm
      {Γ : List Ty}
      {ty : Ty}
      (fuel : Nat)
      (env : Ty.DenoteList Γ)
    : Term Γ ty → Except String (Ty.Denote ty)
    | .var idx => .ok (lookupEnv idx env)
    | .builtin b => .ok (evalBuiltin b)
    | .tuple elems => evalTerms fuel env elems
    | .proj src idx => do
      let tup ← evalTerm fuel env src
      pure (lookupEnv idx tup)
    | .app fn arg => do
      let f ← evalTerm fuel env fn
      let x ← evalTerm fuel env arg
      f fuel x
    | .lam body => .ok fun fuel' x => evalTerm fuel' (x, env) body
    | .iter body => .ok fun fuel' init =>
      runIter (fun f s => evalTerm f (s, env) body) fuel' init
    | .let_ rhs body => do
      let v ← evalTerm fuel env rhs
      evalTerm fuel (v, env) body

  def evalTerms
      {Γ : List Ty}
      {ts : List Ty}
      (fuel : Nat)
      (env : Ty.DenoteList Γ)
    : Terms Γ ts → Except String (Ty.DenoteList ts)
    | .nil => .ok PUnit.unit
    | .cons head tail => do
      let h ← evalTerm fuel env head
      let t ← evalTerms fuel env tail
      pure (h, t)
end

/-- Evaluate a closed `Term [] (.fn a b)` on input `x` with an iteration fuel bound. -/
def Term.evalClosed
    {a b : Ty}
    (term : Term [] (.fn a b))
    (input : Ty.Denote a)
    (fuel : Nat := 1000000)
  : Except String (Ty.Denote b) := do
  let f ← evalTerm fuel PUnit.unit term
  f fuel input

end Glean.Tensor
