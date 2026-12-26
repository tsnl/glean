import Glean.Graph

namespace Glean.Std

variable {Γ Δ : Context}

--
-- Values and adjoints of a scope
--

/-- A term in the scope `Γ` for each tensor in the scope `Δ`. -/
private abbrev Values (Γ Δ : Context) : Type :=
  HList (fun frame => HList (Term Γ) frame.tys) Δ

private def Values.get (values : Values Γ Δ) {ty : Ty} : Var Δ ty → Term Γ ty
  | .read binder out view inRange =>
    Tensor.through ((HList.get values binder).get out) view inRange

/-- The adjoint accumulated so far for each tensor of a list, or none. -/
private abbrev Adjoints (Γ : Context) : List Ty → Type :=
  HList fun ty => Option (Term Γ ty)

private abbrev ScopeAdjoints (Γ Δ : Context) : Type :=
  HList (fun frame => Adjoints Γ frame.tys) Δ

private def unset (tys : List Ty) : Adjoints Γ tys :=
  (HList.members tys).map fun _ => none

private def Adjoints.isSet {tys : List Ty} (adjoints : Adjoints Γ tys) : Bool :=
  (adjoints.toList Option.isSome).any id

private def add {d : DType} {shape : Shape}
  : Option (Tensor Γ d shape) → Option (Tensor Γ d shape) → Option (Tensor Γ d shape)
  | some a, some b => some (a + b)
  | a, none => a
  | none, b => b

private def orZero {ty : Ty} (adjoint : Option (Term Γ ty)) : Term Γ ty :=
  adjoint.getD (0 : Tensor Γ ty.dtype ty.shape)

/-- Add `g` to the adjoint of `x`: to what `x` views, at the elements that it reads. -/
private def ScopeAdjoints.contribute
    (adjoints : ScopeAdjoints Γ Δ)
    {d : DType}
    {shape : Shape}
  : Var Δ (.tensor d shape) → Tensor Γ d shape → ScopeAdjoints Γ Δ
  | .read binder out view inRange, g =>
    let frame := HList.get adjoints binder
    let g := Tensor.scatterAdd view inRange g
    HList.set adjoints binder (frame.set out (add (frame.get out) (some g)))

/-- Add each adjoint of `seeds` that is set to that of the variable in its place in `vars`. -/
private def ScopeAdjoints.seed (adjoints : ScopeAdjoints Γ Δ)
  : {tys : List Ty} → Vars Δ tys → Adjoints Γ tys → ScopeAdjoints Γ Δ
  | _, .nil, .nil => adjoints
  | _, .cons x vars, .cons (some g) seeds => (ScopeAdjoints.contribute adjoints x g).seed vars seeds
  | _, .cons _ vars, .cons none seeds => adjoints.seed vars seeds

--
-- Adjoints of a branch
--

/--
The adjoints that the arms of a branch give one list of tensors: those that either arm sets, as
what each arm of another branch gives, and `put`, which puts what that branch makes in their places.
-/
private structure Either (Γ : Context) (Whole : Type) where
  tys : List Ty
  ifNonzero : Terms Γ tys
  ifZero : Terms Γ tys
  put : HList (Term Γ) tys → Whole

private def eitherOf : {tys : List Ty} → Adjoints Γ tys → Adjoints Γ tys → Either Γ (Adjoints Γ tys)
  | _, .nil, .nil => { tys := [], ifNonzero := .nil, ifZero := .nil, put := fun _ => .nil }
  | _, .cons a as, .cons b bs =>
    let ⟨tys, ifNonzero, ifZero, put⟩ := eitherOf as bs
    if a.isSome || b.isSome then
      { tys := _ :: tys
        ifNonzero := .cons (orZero a) ifNonzero
        ifZero := .cons (orZero b) ifZero
        put := fun made => .cons (some made.uncons.1) (put made.uncons.2) }
    else { tys, ifNonzero, ifZero, put := fun made => .cons none (put made) }

private def eitherOfScope : {Δ : Context} → ScopeAdjoints Γ Δ → ScopeAdjoints Γ Δ →
    Either Γ (ScopeAdjoints Γ Δ)
  | _, .nil, .nil => { tys := [], ifNonzero := .nil, ifZero := .nil, put := fun _ => .nil }
  | _, .cons a as, .cons b bs =>
    let first := eitherOf a b
    let rest := eitherOfScope as bs
    { tys := first.tys ++ rest.tys
      ifNonzero := .ofHList (first.ifNonzero.toHList.append rest.ifNonzero.toHList)
      ifZero := .ofHList (first.ifZero.toHList.append rest.ifZero.toHList)
      put := fun made =>
        let (front, back) := made.split
        .cons (first.put front) (rest.put back) }

/-- What the arm that `flag` picks gives: one branch, for the tensors that either arm sets. -/
private def pick (flag : Scalar Γ .i32) (ifNonzero ifZero : ScopeAdjoints Γ Δ)
  : ScopeAdjoints Γ Δ :=
  let either := eitherOfScope ifNonzero ifZero
  either.put (Op.results (.branch flag either.ifNonzero either.ifZero))

private def ScopeAdjoints.sum (a b : ScopeAdjoints Γ Δ) : ScopeAdjoints Γ Δ :=
  HList.zipWith (fun as bs => HList.zipWith add as bs) a b

--
-- Reverse mode
--

private theorem insertAxis_eraseAxis
    (shape : Shape)
    (axis : Fin shape.size)
  : (shape.eraseAxis axis).insertAxis
      ⟨axis.val, by simp [Shape.eraseAxis_eq]; omega⟩ shape[axis] = shape := by
  have hlt_axis : axis.val < shape.size := axis.isLt
  apply Array.ext
  · simp [Shape.insertAxis_eq, Shape.eraseAxis_eq]; omega
  · intro i hi₁ hi₂
    simp only [Shape.insertAxis_eq, Shape.eraseAxis_eq]
    rw [Array.getElem_insertIdx]
    by_cases hlt : i < axis.val
    · simp [hlt, Array.getElem_eraseIdx]
    · by_cases heq : i = axis.val
      · subst heq; simp
      · have hgt : axis.val < i := by omega
        have hnotlt : ¬(i - 1 < axis.val) := by omega
        have hadd : i - 1 + 1 = i := by omega
        simp [hlt, heq, Array.getElem_eraseIdx, hnotlt, hadd]

/-- `t`, which a reduction made, at every element along the `axis` that it reduced. -/
private def unreduce
    {d : DType}
    {shape : Shape}
    (axis : Fin shape.size)
    (t : Tensor Γ d (shape.eraseAxis axis))
  : Tensor Γ d shape :=
  insertAxis_eraseAxis shape axis ▸
    t.insertBroadcast ⟨axis.val, by simp [Shape.eraseAxis_eq]; omega⟩ shape[axis]

/-- `g` shared out evenly among the elements of each fold that are the one it gave, by `less`. -/
private def shareOut
    {d : DType}
    {shape : Shape}
    (axis : Fin shape.size)
    (less : Tensor Γ .i32 shape)
    (g : Tensor Γ d (shape.eraseAxis axis))
  : Tensor Γ d shape :=
  let picked : Tensor Γ d shape := less.select 0 1
  picked * unreduce axis (g / picked.reduce .add axis)

private instance {ty : Ty} : Inhabited (Term Γ ty) := ⟨orZero none⟩
private instance {tys : List Ty} : Inhabited (HList (Term Γ) tys) :=
  ⟨(HList.members tys).map fun _ => default⟩
private instance : Inhabited (ScopeAdjoints Γ Δ) :=
  ⟨(HList.members Δ).map fun {frame : Frame} _ => unset frame.tys⟩

private theorem loops_cons {tys : List Ty} (noLoops : Δ.loops = false)
  : Context.loops ({ tys } :: Δ) = false := by
  simpa [Context.loops] using noLoops

mutual
  /-- What `block` makes where the tensors in its scope are `values`. -/
  private partial def valuesOf
      {Δ : Context}
      (values : Values Γ Δ)
      (noLoops : Δ.loops = false)
      {outs : List Ty}
    : Block Δ outs → HList (Term Γ) outs
    | .return results => results.toHList.map values.get
    | .let_ op rest => valuesOf (.cons (madeBy values noLoops op) values) (loops_cons noLoops) rest
    | .lazy value rest =>
      valuesOf (.cons (valuesOf values noLoops value) values) (loops_cons noLoops) rest

  private partial def madeBy
      {Δ : Context}
      (values : Values Γ Δ)
      (noLoops : Δ.loops = false)
      {made : List Ty}
      (op : Op Var Block Δ made)
    : HList (Term Γ) made :=
    Op.results <| Id.run <| op.mapM values.get
      (fun arm => .ofHList (valuesOf values noLoops arm))
      (fun loops _ _ => nomatch noLoops.symm.trans loops)
end

mutual
  /-- The adjoints of the tensors in the scope of `block`, given `seeds`, those of its results. -/
  private partial def adjointsOf
      {Δ : Context}
      (values : Values Γ Δ)
      (noLoops : Δ.loops = false)
      {outs : List Ty}
    : Block Δ outs → (seeds : Adjoints Γ outs) → ScopeAdjoints Γ Δ
    | .return results, seeds => ScopeAdjoints.seed default results seeds
    | .let_ op rest, seeds =>
      let made := madeBy values noLoops op
      let (pulled, adjoints) :=
        (adjointsOf (.cons made values) (loops_cons noLoops) rest seeds).uncons
      if pulled.isSet then pullback values noLoops adjoints op made pulled else adjoints
    | .lazy value rest, seeds =>
      let made := valuesOf values noLoops value
      let (pulled, adjoints) :=
        (adjointsOf (.cons made values) (loops_cons noLoops) rest seeds).uncons
      if pulled.isSet then ScopeAdjoints.sum adjoints (adjointsOf values noLoops value pulled)
      else adjoints

  /--
  Add to `adjoints` what the operands of `op` get from `seeds`, the adjoints of what it `made`. A
  branch gives them what the arm it took does, and nothing to its flag.
  -/
  private partial def pullback
      {Δ : Context}
      (values : Values Γ Δ)
      (noLoops : Δ.loops = false)
      (adjoints : ScopeAdjoints Γ Δ)
    : {tys : List Ty} → Op Var Block Δ tys → (made : HList (Term Γ) tys) →
        (seeds : Adjoints Γ tys) → ScopeAdjoints Γ Δ
    | _, .branch flag ifNonzero ifZero, _, seeds =>
      adjoints.sum (pick (values.get flag) (adjointsOf values noLoops ifNonzero seeds)
        (adjointsOf values noLoops ifZero seeds))
    | _, .loop loops .., _, _ => nomatch noLoops.symm.trans loops
    | _, .copy x, _, .cons (some g) .nil => adjoints.contribute x g
    | _, .unary .neg x, _, .cons (some g) .nil => adjoints.contribute x (-g)
    | _, .unary .exp x, .cons out .nil, .cons (some g) .nil => adjoints.contribute x (g * out)
    | _, .unary .sqrt x, .cons out .nil, .cons (some g) .nil =>
      adjoints.contribute x (g / (out + out))
    | _, .binary .add x y, _, .cons (some g) .nil => (adjoints.contribute x g).contribute y g
    | _, .binary .sub x y, _, .cons (some g) .nil => (adjoints.contribute x g).contribute y (-g)
    | _, .binary .mul x y, _, .cons (some g) .nil =>
      (adjoints.contribute x (g * values.get y)).contribute y (g * values.get x)
    | _, .binary .div x y, .cons out .nil, .cons (some g) .nil =>
      (adjoints.contribute x (g / values.get y)).contribute y (g * -out / values.get y)
    | _, .select mask x y, _, .cons (some g) .nil =>
      let mask := values.get mask
      (adjoints.contribute x (Tensor.select mask g 0)).contribute y (Tensor.select mask 0 g)
    -- A conversion between floats is the identity but for rounding; any other is flat.
    | _, .convert (source := source) how d x, _, .cons (some g) .nil =>
      if how == .value && source.isFloat && d.isFloat then
        adjoints.contribute x (Tensor.cast g source)
      else adjoints
    | _, .reduce .add axis x, _, .cons (some g) .nil => adjoints.contribute x (unreduce axis g)
    | _, .reduce .mul axis x, .cons out .nil, .cons (some g) .nil =>
      adjoints.contribute x (unreduce axis (g * out) / values.get x)
    | _, .reduce .max axis x, .cons out .nil, .cons (some g) .nil =>
      adjoints.contribute x (shareOut axis (Tensor.lt (values.get x) (unreduce axis out)) g)
    | _, .reduce .min axis x, .cons out .nil, .cons (some g) .nil =>
      adjoints.contribute x (shareOut axis (Tensor.lt (unreduce axis out) (values.get x)) g)
    | _, .gather (raw := raw) x indices, _, .cons (some g) .nil =>
      adjoints.contribute x (Tensor.scatterAddAt g raw (values.get indices))
    | _, .scatterAdd into inRange x, _, .cons (some g) .nil =>
      adjoints.contribute x (Tensor.through g into inRange)
    | _, .scatterAddAt x indices, _, .cons (some g) .nil =>
      adjoints.contribute x (Tensor.gather g (values.get indices))
    | _, .literal _, _, _ | _, .coordinate _, _, _ | _, .lt .., _, _ => adjoints
    | _, _, _, .cons none .nil => adjoints
end

--
-- Gradients of pytree functions
--

/--
A loss of the parameters `P` on the batch `B`. As it is written for any scope at all, it can read
nothing else, and it cannot loop.
-/
abbrev Loss (P B : (DType → Shape → Type) → Type) (d : DType) : Type :=
  {Γ : Context} → P (Tensor Γ) → B (Tensor Γ) → Scalar Γ d

/-- The scope that `valueAndGrad` puts a loss of `P` and `B` in. -/
private abbrev LossScope (P B : (DType → Shape → Type) → Type) [PyTree P] [PyTree B] : Context :=
  [{ tys := PyTree.tys P ++ PyTree.tys B, loss := true }]

/--
`loss` at `params` and `batch`, and its gradient with respect to each leaf of `params`. That of a
float is zero for an integer leaf, as only a conversion between floats passes one on. Reverse mode
goes back through every step that the loss takes, and nothing bounds how many a loop takes, so a
loss that loops does not type-check.
-/
def valueAndGrad
    {d : DType}
    {P B : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree B]
    (loss : Loss P B d)
    (params : P (Tensor Γ))
    (batch : B (Tensor Γ))
  : Scalar Γ d × P (Tensor Γ) :=
  let inputs : HList (Term (LossScope P B)) (PyTree.tys P ++ PyTree.tys B) := bound
  let (ofParams, ofBatch) := inputs.split
  let value :=
    loss (PyTree.ofLeaves (F := Tensor _) ofParams) (PyTree.ofLeaves (F := Tensor _) ofBatch)
  have : Inhabited (Scalar Γ d × P (Tensor Γ)) := ⟨0, PyTree.generate fun _ _ _ => 0⟩
  match Terms.block (.cons value .nil) with
  | none => panic! "the graph of a loss has an op that is bound nowhere"
  | some block =>
    let values : Values Γ (LossScope P B) :=
      .cons ((PyTree.leaves params).append (PyTree.leaves batch)) .nil
    let .cons value .nil := valuesOf values rfl block
    let .cons adjoints .nil := adjointsOf values rfl block (.cons (some 1) .nil)
    (value, PyTree.ofLeaves (F := Tensor _) (adjoints.split.1.map orZero))

end Glean.Std
