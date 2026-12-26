import Glean.Basic

namespace Glean

--
-- Totality
--

/--
A term with no `recur`: it runs each of its bindings at most once, and the body of each loop once.
The term of a traced function holds only what its results depend on, so a loop that recurs is no
obstacle unless one of them does.
-/
inductive Term.Total : {c : Context} → {tys : List Ty} → Term c tys → Prop where
  | exit {c : Context} {tys : List Ty} {vars : Vars c.values tys} : Total (.exit vars)
  | let_ {c : Context} {args : List Ty} {res : Ty} {tys : List Ty}
      {p : Prim args res}
      {operands : Vars c.values args}
      {body : Term (c.bind [res]) tys}
      (body_total : body.Total)
    : Total (.let_ p operands body)
  | branch {c : Context} {tys : List Ty}
      {cond : Member (.tensor .i32 #[]) c.values}
      {ifNonzero ifZero : Term c tys}
      (ifNonzero_total : ifNonzero.Total)
      (ifZero_total : ifZero.Total)
    : Total (.branch cond ifNonzero ifZero)
  | loop {c : Context} {state outs tys : List Ty}
      {init : Vars c.values state}
      {body : Term (c.enter state) outs}
      {rest : Term (c.bind outs) tys}
      (body_total : body.Total)
      (rest_total : rest.Total)
    : Total (.loop init body rest)

instance Term.decideTotal
    {c : Context}
    {tys : List Ty}
  : (term : Term c tys) → Decidable term.Total
  | .exit _ => isTrue .exit
  | .let_ _ _ body =>
    match decideTotal body with
    | isTrue total => isTrue (.let_ total)
    | isFalse loops => isFalse fun | .let_ total => loops total
  | .branch _ ifNonzero ifZero =>
    match decideTotal ifNonzero, decideTotal ifZero with
    | isTrue a, isTrue b => isTrue (.branch a b)
    | isFalse recurs, _ => isFalse fun | .branch total _ => recurs total
    | _, isFalse recurs => isFalse fun | .branch _ total => recurs total
  | .loop _ body rest =>
    match decideTotal body, decideTotal rest with
    | isTrue a, isTrue b => isTrue (.loop a b)
    | isFalse recurs, _ => isFalse fun | .loop total _ => recurs total
    | _, isFalse recurs => isFalse fun | .loop _ total => recurs total
  | .recur .. => isFalse nofun

end Glean

namespace Glean.Std

--
-- Adjoints of a context
--

/-- The adjoint accumulated so far for each variable of a context: it has the variable's type. -/
private abbrev Adjoints : List Ty → Type :=
  HList fun ty => Option (Rep ty)

private def unset (tys : List Ty) : Adjoints tys :=
  (HList.members tys).map fun _ => none

private def anySet {tys : List Ty} (adjoints : Adjoints tys) : Bool :=
  (adjoints.toList Option.isSome).any id

/-- Add `g` to the adjoint of `x`. -/
private def contribute
    {Γ : List Ty}
    {d : DType}
    {shape : Shape}
    (adjoints : Adjoints Γ)
    (x : Member (.tensor d shape) Γ)
    (g : Tensor d shape)
  : Adjoints Γ :=
  adjoints.set x (some (match adjoints.get x with
    | some existing => existing + g
    | none => g))

--
-- Pulling a binding's adjoint back onto its operands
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

/-- Add the pullback of `g`, the adjoint of `p`'s result `out`, to the adjoints of `operands`. -/
private def pullback
    {Γ : List Ty}
    (primals : Reps Γ)
    (adjoints : Adjoints Γ)
  : {args : List Ty} → {res : Ty} → Prim args res → Vars Γ args → (out g : Rep res) → Adjoints Γ
  | _, _, .literal _, _, _, _ => adjoints
  | _, _, .view read inRange, .cons x .nil, _, g =>
    contribute adjoints x (Tensor.scatterAdd read inRange g)
  | _, _, .scatterAdd read inRange, .cons x .nil, _, g =>
    contribute adjoints x (Rep.apply (.view read inRange) (.cons g .nil))
  | _, _, .lt, _, _, _ => adjoints
  | _, _, .coordinate _, _, _, _ => adjoints
  -- A conversion between floats is the identity but for rounding; any other is flat or has no
  -- operand to differentiate.
  | _, _, .convert (d := d) (d' := dtype) how, .cons x .nil, _, g =>
    if how == .value && d.isFloat && dtype.isFloat then contribute adjoints x (Tensor.cast g d)
    else adjoints
  | _, _, .gather (raw := raw), .cons x (.cons indices .nil), _, g =>
    contribute adjoints x (Tensor.scatterAddAt g raw (primals.get indices))
  | _, _, .scatterAddAt, .cons x (.cons indices .nil), _, g =>
    contribute adjoints x (Tensor.gather g (primals.get indices))
  | _, _, .select, .cons mask (.cons x (.cons y .nil)), _, g =>
    let adjoints := contribute adjoints x (Tensor.select (primals.get mask) g 0)
    contribute adjoints y (Tensor.select (primals.get mask) 0 g)
  | _, _, .op (k := k) operator, operands, out, g =>
    match k, operator, operands with
    | _, .neg, .cons x .nil => contribute adjoints x (-g)
    | _, .exp, .cons x .nil => contribute adjoints x (g * out)
    | _, .sqrt, .cons x .nil => contribute adjoints x (g / (out + out))
    | _, .add, .cons x (.cons y .nil) => contribute (contribute adjoints x g) y g
    | _, .sub, .cons x (.cons y .nil) => contribute (contribute adjoints x g) y (-g)
    | _, .mul, .cons x (.cons y .nil) =>
      contribute (contribute adjoints x (g * primals.get y)) y (g * primals.get x)
    | _, .div, .cons x (.cons y .nil) =>
      contribute (contribute adjoints x (g / primals.get y)) y (g * -out / primals.get y)
  | _, _, .reduce (d := d) (shape := inputShape) operator axis, .cons x .nil, out, g =>
    let bcastAxis : Fin ((inputShape.eraseAxis axis).size + 1) :=
      ⟨axis.val, by simp [Shape.eraseAxis_eq]; omega⟩
    let broadcast (t : Tensor d (inputShape.eraseAxis axis)) : Tensor d inputShape :=
      insertAxis_eraseAxis inputShape axis ▸ t.insertBroadcast bcastAxis inputShape[axis]
    match operator with
    | .add => contribute adjoints x (broadcast g)
    | .mul => contribute adjoints x (broadcast g * (broadcast out / primals.get x))
    | .max => contribute adjoints x (.error "grad: max reduction derivative not yet supported")
    | .min => contribute adjoints x (.error "grad: min reduction derivative not yet supported")

--
-- Adjoints across a branch
--

/-- The positions among its values of the variables `term` reads, other than a branch's flag. -/
private def reads
    {c : Context}
    {tys : List Ty}
  : Term c tys → List Nat
  | .exit vars => vars.toList (·.position)
  | .let_ _ operands body => operands.toList (·.position) ++ outside 1 (reads body)
  | .branch _ ifNonzero ifZero => reads ifNonzero ++ reads ifZero
  | .loop (state := state) (outs := outs) init body rest =>
    init.toList (·.position) ++ outside state.length (reads body) ++
      outside outs.length (reads rest)
  | .recur _ args => args.toList (·.position)
where
  outside (bound : Nat) (reads : List Nat) : List Nat :=
    reads.filterMap fun i => if i < bound then none else some (i - bound)

/-- The variables of `Γ` at the positions `keep` holds, in order. -/
private def variablesAt : (Γ : List Ty) → (keep : Nat → Bool) → (tys : List Ty) × Vars Γ tys
  | [], _ => ⟨[], .nil⟩
  | ty :: rest, keep =>
    let ⟨tys, vars⟩ := variablesAt rest (keep ·.succ)
    let vars : Vars (ty :: rest) tys := vars.map .tail
    if keep 0 then ⟨ty :: tys, .cons .head vars⟩ else ⟨tys, vars⟩

private def zeroIfUnset {ty : Ty} : Option (Rep ty) → Rep ty
  | some adjoint => adjoint
  | none => fill ty.shape Datatype.zero

/-- Add each seed that is set to the adjoint of the variable in its place in `vars`. -/
private def seed
    {Γ : List Ty}
    (adjoints : Adjoints Γ)
  : {tys : List Ty} → Vars Γ tys → Adjoints tys → Adjoints Γ
  | [], .nil, .nil => adjoints
  | .tensor _ _ :: _, .cons x xs, .cons g gs =>
    seed (match g with
      | some g => contribute adjoints x g
      | none => adjoints) xs gs

private def split
    {F : Ty → Type}
    {ys : List Ty}
  : (xs : List Ty) → HList F (xs ++ ys) → HList F xs × HList F ys
  | [], rest => (.nil, rest)
  | _ :: xs, .cons head rest =>
    let (front, back) := split xs rest
    (.cons head front, back)

--
-- Reverse-mode differentiation
--

/--
The results of `term` over `primals`, and the adjoint of each of `primals` given `seeds`, those
of the results. Trace `term` on the way down, and on the way back up pull each binding's adjoint
onto its operands, so every adjoint is complete before it is pulled back. A branch's arms each
give their results and, if a seed is set, the adjoints of the variables either reads, so those are
the results of a branch on the same flag, whose arms take the primals as the state of their block.
A loop that never recurs traces its body forward to reach `rest`, then pulls the adjoints `rest`
gives its results back through the body, which it traces again. A total term has a way back up:
each of its bindings ran at most once.
-/
private def backward
    {c : Context}
    {tys : List Ty}
  : (term : Term c tys) → term.Total → Reps c.values → Adjoints tys →
      Reps tys × Adjoints c.values
  | .exit vars, _, primals, seeds =>
    (vars.map (primals.get ·), seed (unset c.values) vars seeds)
  | .let_ p operands body, total, primals, seeds =>
    let out := Rep.apply p (operands.map (primals.get ·))
    have body_total : body.Total := by cases total; assumption
    match backward body body_total (.cons out primals) seeds with
    | (results, .cons (some g) adjoints) => (results, pullback primals adjoints p operands out g)
    | (results, .cons none adjoints) => (results, adjoints)
  | .branch cond ifNonzero ifZero, total, primals, seeds =>
    have ⟨ifNonzero_total, ifZero_total⟩ : ifNonzero.Total ∧ ifZero.Total := by
      cases total; exact ⟨by assumption, by assumption⟩
    let positions := if anySet seeds then reads ifNonzero ++ reads ifZero else []
    let ⟨_, read⟩ := variablesAt c.values positions.contains
    let both := iterate primals fun primals =>
      let (nonzero, nonzeroAdjoints) := backward ifNonzero ifNonzero_total primals seeds
      let (zero, zeroAdjoints) := backward ifZero ifZero_total primals seeds
      let gather (adjoints : Adjoints c.values) :=
        read.map (G := Rep) (zeroIfUnset <| adjoints.get ·)
      .branch (primals.get cond)
        (.exit (nonzero.append (gather nonzeroAdjoints)))
        (.exit (zero.append (gather zeroAdjoints)))
    let (results, pulled) := split tys both
    (results, seed (unset c.values) read (pulled.map some))
  | .loop (state := state) (outs := outs) init body rest, total, primals, seeds =>
    have ⟨body_total, rest_total⟩ : body.Total ∧ rest.Total := by
      cases total; exact ⟨by assumption, by assumption⟩
    let start := (init.map (primals.get ·)).append primals
    let (outValues, _) := backward body body_total start (unset outs)
    let (results, adjoints) := backward rest rest_total (outValues.append primals) seeds
    let (outSeeds, adjoints) := split outs adjoints
    if anySet outSeeds then
      let (_, bodyAdjoints) := backward body body_total start outSeeds
      let (stateAdjoints, bodyAdjoints) := split state bodyAdjoints
      let adjoints := seed adjoints (HList.members c.values) bodyAdjoints
      (results, seed adjoints init stateAdjoints)
    else
      (results, adjoints)
  | .recur .., total, _, _ => nomatch total

/-- The one result of `loss` over `primals`, and then its gradient with respect to each. -/
private def gradients
    {d : DType}
    {Γ : List Ty}
    (loss : Term ⟨Γ, []⟩ [.tensor d #[]])
    (total : loss.Total)
    (primals : Reps Γ)
  : Reps (.tensor d #[] :: Γ) :=
  let (results, adjoints) := backward loss total primals (.cons (some 1) .nil)
  results.append (adjoints.map zeroIfUnset)

/--
`loss` and its gradient with respect to each input; an input `loss` ignores gets zero. Only a
total `loss`, one with no `recur`, has a gradient: reverse mode retraces every step, and nothing
bounds how often a loop recurs. A branch passes on the gradient of the arm that ran, and none to
its flag.
-/
def grad
    {d : DType}
    {Γ : List Ty}
    (loss : Term ⟨Γ, []⟩ [.tensor d #[]])
    (total : loss.Total)
  : Except String (Term ⟨Γ, []⟩ (.tensor d #[] :: Γ)) :=
  stageTerm (gradients loss total)

--
-- Gradients of pytree functions
--

private structure LossInputs (P B : (DType → Shape → Type) → Type) (F : DType → Shape → Type)
  where
  params : P F
  batch : B F
deriving PyTree

/--
`loss` at `params` and `batch`, and its gradient with respect to each leaf of `params`, which is
zero for an integer leaf. `loss` is traced on its own, so it reads only its arguments. A loss
that depends on a loop that recurs has no gradient, and both results are then errors: see `grad`.
-/
def valueAndGrad
    {d : DType}
    {P B : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree B]
    (loss : P Tensor → B Tensor → Scalar d)
    (params : P Tensor)
    (batch : B Tensor)
  : Scalar d × P Tensor :=
  let traced : Except String (Scalar d × P Tensor) := do
    let lossTerm ← stageTerm (inputs := PyTree.tys (LossInputs P B)) fun leaves =>
      match PyTree.ofHList (P := LossInputs P B) leaves with
      | .ok inputs => .cons (loss inputs.params inputs.batch) .nil
      | .error message => .cons (.error message) .nil
    if total : lossTerm.Total then
      let leaves ← PyTree.toHList ({ params, batch } : LossInputs P B Tensor)
      let .cons value grads := gradients lossTerm total leaves
      let grads : LossInputs P B Tensor ← PyTree.ofHList grads
      pure (value, grads.params)
    else
      throw "grad: the loss depends on a loop that recurs, and nothing bounds how often"
  match traced with
  | .ok result => result
  | .error message => (.error message, PyTree.error message)

end Glean.Std
