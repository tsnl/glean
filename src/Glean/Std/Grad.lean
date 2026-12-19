import Glean.Basic

namespace Glean.Std

--
-- Adjoints of a context
--

/-- The adjoint accumulated so far for each variable of a context: it has the variable's type. -/
private abbrev Adjoints (σ : Type) : List Ty → Type :=
  HList fun ty => Option (Rep σ ty)

/-- Add `g` to the adjoint of `x`. -/
private def contribute
    {σ : Type}
    {Γ : List Ty}
    {d : DType}
    {shape : Shape}
    (adjoints : Adjoints σ Γ)
    (x : Member (.tensor d shape) Γ)
    (g : Tensor σ d shape)
  : Stage σ (Adjoints σ Γ) := do
  let total ← match adjoints.get x with
    | some existing => existing + g
    | none => pure g
  pure (adjoints.set x (some total))

--
-- View adjoint
--

/-- Find a permutation `p` such that `p.apply src == dst`, if one exists. -/
private def Perm.findMatching
    {α : Type}
    [BEq α]
    {n : Nat}
    (src dst : Vector α n)
  : Option (Perm n) :=
  let claim (target : α) : StateT (List (Fin n)) Option (Fin n) := do
    let used ← get
    let axis ← (List.finRange n).find? fun i => !used.contains i && src[i] == target
    set (axis :: used)
    pure axis
  (dst.mapM claim).run' []

#guard (Perm.findMatching ⟨#[20, 30, 10], rfl⟩ ⟨#[10, 20, 30], rfl⟩).map
  (fun p => (p.apply ⟨#[20, 30, 10], rfl⟩).toArray) == some #[10, 20, 30]

#guard Perm.findMatching ⟨#[1, 2], rfl⟩ ⟨#[1, 3], rfl⟩ == none

/-- A gradient partly summed back toward a view's buffer: `origin` names each axis's view axis. -/
private structure Unbroadcast (σ : Type) (d : DType) where
  shape : Shape
  tensor : Tensor σ d shape
  origin : Vector Nat shape.size

/-- Sum `cur` over each of its first `count` axes that no buffer axis of `axes` maps to. -/
private def sumBroadcastAxes
    {σ : Type}
    {d : DType}
    {raw view : Shape}
    (axes : AxisMap raw view)
  : (count : Nat) → Unbroadcast σ d → Stage σ (Unbroadcast σ d)
  | 0, cur => pure cur
  | i + 1, cur =>
    if h : i < cur.shape.size then
      if axes.axes.any (·.val == cur.origin[i]) then
        sumBroadcastAxes axes i cur
      else do
        let axis : Fin cur.shape.size := ⟨i, h⟩
        let tensor ← cur.tensor.reduce .add axis
        let origin := (cur.origin.eraseIdx i h).cast (by simp [Shape.eraseAxis])
        sumBroadcastAxes axes i ⟨cur.shape.eraseAxis axis, tensor, origin⟩
    else
      sumBroadcastAxes axes i cur

/-- Pull the gradient `g` of the view `axes` back onto the buffer it views. -/
private def viewAdjoint
    {σ : Type}
    {d : DType}
    {raw view : Shape}
    (axes : AxisMap raw view)
    (g : Tensor σ d view)
  : Stage σ (Tensor σ d raw) := do
  let summed ← sumBroadcastAxes axes view.size ⟨view, g, Vector.ofFn (·.val)⟩
  let sources := axes.axes.map (·.val)
  let perm? : Option (Perm summed.shape.size) :=
    if hSize : summed.shape.size = raw.size then
      Perm.findMatching summed.origin (sources.cast hSize.symm)
    else
      none
  let some perm := perm? | throw "grad: view repeats an axis of its buffer"
  if hPerm : summed.shape.permute perm = raw then
    pure (hPerm ▸ (← summed.tensor.permute perm))
  else
    throw "grad: view does not preserve its buffer's extents"

--
-- Pulling a binding's adjoint back onto its operands
--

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

/-- Add the pullback of `g`, the adjoint of `p`'s result `out`, to the adjoints of `operands`. -/
private def pullback
    {σ : Type}
    {Γ : List Ty}
    (primals : Reps σ Γ)
    (adjoints : Adjoints σ Γ)
  : {args : List Ty} → {res : Ty} → Prim args res → Vars Γ args → (out g : Rep σ res) →
    Stage σ (Adjoints σ Γ)
  | _, _, .literal _, _, _, _ => pure adjoints
  | _, _, .view axes, .cons x .nil, _, g => do
    contribute adjoints x (← viewAdjoint axes g)
  -- An integer is a step function of anything cast to it, and has no adjoint to cast back.
  | _, _, .cast (d := d) e, .cons x .nil, _, g =>
    if decide d.Integral || decide e.Integral then pure adjoints
    else do contribute adjoints x (← g.cast d)
  | _, _, .op (k := k) operator, operands, out, g =>
    match k, operator, operands with
    | _, .neg, .cons x .nil => do contribute adjoints x (← g.neg)
    | _, .abs, .cons x .nil => do
      contribute adjoints x (← g * (← (primals.get x).unary .sign))
    | _, .relu, .cons x .nil => do
      contribute adjoints x (← g * (← (primals.get x).unary .step))
    | _, .step, _ => pure adjoints
    | _, .sign, _ => pure adjoints
    | _, .add, .cons x (.cons y .nil) => do
      let adjoints ← contribute adjoints x g
      contribute adjoints y g
    | _, .sub, .cons x (.cons y .nil) => do
      let adjoints ← contribute adjoints x g
      contribute adjoints y (← g.neg)
    | _, .mul, .cons x (.cons y .nil) => do
      let adjoints ← contribute adjoints x (← g * primals.get y)
      contribute adjoints y (← g * primals.get x)
    | _, .div, .cons x (.cons y .nil) => do
      let adjoints ← contribute adjoints x (← g / primals.get y)
      contribute adjoints y (← (← g * (← out.neg)) / primals.get y)
    | _, .lt, _ => pure adjoints
  | _, _, .reduce (d := d) (shape := inputShape) operator axis, .cons x .nil, out, g => do
    let bcastAxis : Fin ((inputShape.eraseAxis axis).size + 1) :=
      ⟨axis.val, by simp [Shape.eraseAxis]; omega⟩
    let hShape := insertAxis_eraseAxis inputShape axis
    let broadcast (t : Tensor σ d (inputShape.eraseAxis axis)) : Stage σ (Tensor σ d inputShape) :=
      do pure (hShape ▸ (← t.insertBroadcast bcastAxis inputShape[axis]))
    match operator with
    | .add => do contribute adjoints x (← broadcast g)
    | .mul => do
      contribute adjoints x (← (← broadcast g) * (← (← broadcast out) / primals.get x))
    | .max => throw "grad: max reduction derivative not yet supported"
    | .min => throw "grad: min reduction derivative not yet supported"

--
-- Adjoints across a branch
--

private def position {α : Type} {x : α} {xs : List α} : Member x xs → Nat
  | .head => 0
  | .tail rest => position rest + 1

/-- The positions in `Γ` of the variables `term` reads, other than a branch's flag. -/
private def reads
    {Δ : List (List Ty)}
    {Γ : List Ty}
    {tys : List Ty}
  : Term Δ Γ tys → List Nat
  | .results vars => vars.toList position
  | .let_ _ operands body => operands.toList position ++ outside 1 (reads body)
  | .branch (outs := outs) _ _ ifNonzero ifZero rest =>
    reads ifNonzero ++ reads ifZero ++ outside outs.length (reads rest)
  | .loop (state := state) (outs := outs) init body rest =>
    init.toList position ++ outside state.length (reads body) ++ outside outs.length (reads rest)
  | .jump _ args => args.toList position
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

private def zeroIfUnset {σ : Type} {ty : Ty} : Option (Rep σ ty) → Stage σ (Rep σ ty)
  | some adjoint => pure adjoint
  | none => fill ty.shape Datatype.zero

/-- Add each seed that is set to the adjoint of the variable in its place in `vars`. -/
private def seed
    {σ : Type}
    {Γ : List Ty}
    (adjoints : Adjoints σ Γ)
  : {tys : List Ty} → Vars Γ tys → Adjoints σ tys → Stage σ (Adjoints σ Γ)
  | [], .nil, .nil => pure adjoints
  | .tensor _ _ :: _, .cons x xs, .cons g gs => do
    let adjoints ← match g with
      | some g => contribute adjoints x g
      | none => pure adjoints
    seed adjoints xs gs

private def splitAdjoints
    {σ : Type}
    {ys : List Ty}
  : (xs : List Ty) → Adjoints σ (xs ++ ys) → Adjoints σ xs × Adjoints σ ys
  | [], rest => (.nil, rest)
  | _ :: xs, .cons adjoint rest =>
    let (front, back) := splitAdjoints xs rest
    (.cons adjoint front, back)

--
-- Reverse-mode differentiation
--

/--
The results of `term` over `primals`, and the adjoint of each of `primals` given `seeds`, those
of the results. Restage `term` on the way down, and on the way back up pull each binding's
adjoint onto its operands, so every adjoint is complete before it is pulled back. A branch pulls
its results' adjoints back through the arm that ran, which it restages: the adjoint of each
variable either arm reads is a result of a branch on the same flag. A total term has a way back
up: each of its bindings ran at most once.
-/
private def backward
    {σ : Type}
    {Γ : List Ty}
    {tys : List Ty}
    (primals : Reps σ Γ)
    (seeds : Adjoints σ tys)
  : (term : Term [] Γ tys) → term.Total → Stage σ (Reps σ tys × Adjoints σ Γ)
  | .results vars, _ => do
    let unset := primals.map (G := fun ty => Option (Rep σ ty)) fun _ => none
    pure (vars.map (primals.get ·), ← seed unset vars seeds)
  | .let_ p operands body, total => do
    let out ← Stage.prim p (operands.map (primals.get ·))
    let body_total : body.Total := by cases total; assumption
    let (results, .cons adjoint adjoints) ← backward (.cons out primals) seeds body body_total
    match adjoint with
    | some g => pure (results, ← pullback primals adjoints p operands out g)
    | none => pure (results, adjoints)
  | .branch (outs := outs) cond integral ifNonzero ifZero rest, total => do
    let flag := primals.get cond
    let ⟨ifNonzero_total, ifZero_total, rest_total⟩ :
        ifNonzero.Total ∧ ifZero.Total ∧ rest.Total := by
      cases total; exact ⟨by assumption, by assumption, by assumption⟩
    let outValues ← Stage.branch flag integral (ifNonzero.inline primals) (ifZero.inline primals)
    let (results, adjoints) ← backward (outValues.append primals) seeds rest rest_total
    let (outSeeds, adjoints) := splitAdjoints outs adjoints
    let armReads := reads ifNonzero ++ reads ifZero
    let ⟨_, read⟩ := variablesAt Γ armReads.contains
    let gather (adjoints : Adjoints σ Γ) := read.mapM (G := Rep σ) (zeroIfUnset <| adjoints.get ·)
    if (outSeeds.toList Option.isSome).any id && !armReads.isEmpty then
      let pulled ← Stage.branch flag integral
        (do gather (← backward primals outSeeds ifNonzero ifNonzero_total).2)
        (do gather (← backward primals outSeeds ifZero ifZero_total).2)
      pure (results, ← seed adjoints read (pulled.map some))
    else
      pure (results, adjoints)
  | .loop .., total => nomatch total
  | .jump .., total => nomatch total
termination_by term => sizeOf term

/--
`loss` and its gradient with respect to each input; an input `loss` ignores gets zero. Only a
total `loss` has a gradient: reverse mode retraces every step, and nothing bounds a loop's. A
branch passes on the gradient of the arm that ran, and none to its flag.
-/
def grad
    {d : DType}
    {Γ : List Ty}
    (loss : Term [] Γ [.tensor d #[]])
    (total : loss.Total)
  : Except String (Term [] Γ (.tensor d #[] :: Γ)) :=
  stageTerm fun primals => do
    let one ← Scalar.lit (d := d) Datatype.one
    let (.cons value .nil, adjoints) ← backward primals (.cons (some one) .nil) loss total
    let grads ← adjoints.mapM (G := Rep _) zeroIfUnset
    pure (.cons value grads)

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
zero for an integer leaf. This fails if `loss` depends on a loop: see `grad`.
-/
def valueAndGrad
    {σ : Type}
    {d : DType}
    {P B : (DType → Shape → Type) → Type}
    [PyTree P]
    [PyTree B]
    (loss : {σ : Type} → P (Tensor σ) → B (Tensor σ) → Stage σ (Scalar σ d))
    (params : P (Tensor σ))
    (batch : B (Tensor σ))
  : Stage σ (Scalar σ d × P (Tensor σ)) := do
  let staged := stageTerm (inputs := PyTree.tys (LossInputs P B)) fun leaves => do
    let inputs : LossInputs P B (Tensor _) ← MonadExcept.ofExcept (PyTree.ofHList leaves)
    pure (.cons (← loss inputs.params inputs.batch) .nil)
  let lossTerm ← MonadExcept.ofExcept staged
  let gradTerm ← if total : lossTerm.Total then MonadExcept.ofExcept (grad lossTerm total)
    else throw "grad: the loss depends on a loop, and nothing bounds how long a loop runs"
  let inputs : LossInputs P B (Tensor σ) := { params, batch }
  let leaves ← MonadExcept.ofExcept (PyTree.toHList inputs)
  let .cons value grads ← gradTerm.inline leaves
  let grads : LossInputs P B (Tensor σ) ← MonadExcept.ofExcept (PyTree.ofHList grads)
  pure (value, grads.params)

end Glean.Std
