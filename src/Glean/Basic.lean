import Glean.PyTree

namespace Glean

variable {Γ Δ Θ : Context}

--
-- Tensors
--

/-- A tensor of a program in the scope `Γ`: the graph that computes one, which holds no numbers. -/
abbrev Tensor (Γ : Context) (d : DType) (shape : Shape) : Type :=
  Term Γ (.tensor d shape)

abbrev Scalar (Γ : Context) (d : DType) : Type :=
  Tensor Γ d #[]

/-- The one tensor that `op` makes. -/
private def made {d : DType} {shape : Shape} (op : Op Term Terms Γ [.tensor d shape])
  : Tensor Γ d shape :=
  .read op .zero .head (.id shape) (.id shape)

--
-- Scopes
--

private def Index.trans : {Γ : Context} → Index Θ Δ → Index Δ Γ → Index Θ Γ
  | _, outer, .zero => outer
  | _, outer, .succ index => .succ (outer.trans index)

private def Member.within {frame : Frame} (binder : Member frame Δ) : {Γ : Context} → Index Δ Γ →
    Member frame Γ
  | _, .zero => binder
  | _, .succ index => .tail (binder.within index)

/-- `Δ` is `Γ` or a scope around it, so a term of `Δ` is one of `Γ`. -/
class Around (Δ Γ : Context) where
  index : Index Δ Γ

-- The default gives a numeral, which could be of any scope, that of what it meets.
@[default_instance] instance : Around Γ Γ := ⟨.zero⟩
instance {frame : Frame} [Around Δ Γ] : Around Δ (frame :: Γ) := ⟨.succ Around.index⟩

/-- `t`, in a scope inside its own. -/
def Term.within {ty : Ty} [Around Δ Γ] : Term Δ ty → Term Γ ty
  | .var (.read binder out view inRange) =>
    .var (.read (binder.within Around.index) out view inRange)
  | .read op index out view inRange => .read op (index.trans Around.index) out view inRange

instance {frame : Frame} {ty : Ty} : Coe (Term Γ ty) (Term (frame :: Γ) ty) := ⟨Term.within⟩

instance {frame : Frame} {P : (DType → Shape → Type) → Type} [PyTree P]
  : Coe (P (Tensor Γ)) (P (Tensor (frame :: Γ))) :=
  ⟨PyTree.map fun _ _ leaf => leaf⟩

/-- `Θ` is the inner one of `Γ` and `Δ`: the scope of an operation on a term of each. -/
class Inner (Γ Δ : Context) (Θ : outParam Context) where
  [left : Around Γ Θ]
  [right : Around Δ Θ]

instance [Around Γ Δ] : Inner Γ Δ Δ := {}
instance [Around Δ Γ] : Inner Γ Δ Γ := {}

/-- A scope that a loop may be in: any but that of a loss. -/
class Loops (Γ : Context) : Prop where
  loops : Γ.loops

instance : Loops [] := ⟨rfl⟩
instance {tys : List Ty} [Loops Γ] : Loops ({ tys } :: Γ) :=
  ⟨by simpa [Context.loops] using Loops.loops (Γ := Γ)⟩

--
-- Literals
--

def literal {d : DType} {shape : Shape} (value : Value d.Host shape) : Tensor Γ d shape :=
  made (.literal value)

def Scalar.lit {d : DType} (value : d.Host) : Scalar Γ d :=
  literal ⟨#[value], rfl⟩

--
-- Views
--

/--
`t` read as `read` reads any view of its shape, which `inRange` says stays inside whatever tensor
that view is inside. If `t` is itself a view, this is one view of what `t` views. No `read` can
flatten `t`, since that would not stay inside for a view whose elements are apart.
-/
def Tensor.view
    {d : DType}
    {shape inner : Shape}
    (t : Tensor Γ d shape)
    (read : View shape → View inner)
    (inRange : {raw : Shape} → {v : View shape} → v.InRange raw → (read v).InRange raw)
  : Tensor Γ d inner :=
  match t with
  | .var (.read binder out view inside) => .var (.read binder out (read view) (inRange inside))
  | .read op index out view inside => .read op index out (read view) (inRange inside)

/-- What `view` reads of `t`, which is copied first if it is itself a view that is not dense. -/
def Tensor.through
    {d : DType}
    {raw shape : Shape}
    (t : Tensor Γ d raw)
    (view : View shape)
    (inRange : view.InRange raw)
  : Tensor Γ d shape :=
  match t with
  | .var (.read (raw := held) binder out whole _) =>
    if same : whole.dense ∧ raw.numel ≤ held.numel then
      .var (.read binder out view (inRange.of_le same.2))
    else copied
  | .read (raw := held) op index out whole _ =>
    if same : whole.dense ∧ raw.numel ≤ held.numel then
      .read op index out view (inRange.of_le same.2)
    else copied
where
  copied : Tensor Γ d shape := .read (.copy t) .zero .head view inRange

/-- `t` with its axis `i` as the axis `f i` of `renamed`, and the same all along any other. -/
private def Tensor.rename
    {d : DType}
    {shape renamed : Shape}
    (t : Tensor Γ d shape)
    (f : Fin shape.size → Fin renamed.size)
    (same : ∀ i, renamed[f i] = shape[i])
  : Tensor Γ d renamed :=
  t.view (·.rename f) (·.rename same)

/-- `counts[i]` elements of `t` along each axis `i`: those that `slices i` says. -/
def Tensor.slice
    {d : DType}
    {shape : Shape}
    (t : Tensor Γ d shape)
    (counts : Vector Nat shape.size)
    (slices : (i : Fin shape.size) → Slice shape[i] counts[i])
  : Tensor Γ d counts.toArray :=
  t.view (·.narrow counts slices) (·.narrow counts slices)

/-- The elements of `t` at `index` of `axis`, without that axis. -/
def Tensor.pick
    {d : DType}
    {shape : Shape}
    (t : Tensor Γ d shape)
    (axis : Fin shape.size)
    (index : Nat)
    (inRange : index < shape[axis] := by simp <;> omega)
  : Tensor Γ d (shape.eraseAxis axis) :=
  t.view (·.pick axis index) (·.pick inRange)

def Tensor.broadcast
    {d : DType}
    {shape : Shape}
    (t : Tensor Γ d shape)
    (leading : Shape)
  : Tensor Γ d (leading ++ shape) :=
  t.rename (fun i => ⟨leading.size + i.val, by simp⟩) (by simp)

/-- `t` with an axis after its own for each of `trailing`, the same all along it. -/
def Tensor.broadcastTrailing
    {d : DType}
    {shape : Shape}
    (t : Tensor Γ d shape)
    (trailing : Shape)
  : Tensor Γ d (shape ++ trailing) :=
  t.rename (fun i => ⟨i.val, by simp; omega⟩) (by simp)

def Tensor.insertBroadcast
    {d : DType}
    {shape : Shape}
    (t : Tensor Γ d shape)
    (axis : Fin (shape.size + 1))
    (dim : Nat)
  : Tensor Γ d (shape.insertAxis axis dim) :=
  t.rename
    (fun i =>
      if i.val < axis.val then
        ⟨i.val, by simp [Shape.insertAxis_eq]⟩
      else
        ⟨i.val + 1, by simp [Shape.insertAxis_eq]⟩)
    (by
      intro i
      simp only [Shape.insertAxis_eq, Fin.getElem_fin]
      split
      · simp [Array.getElem_insertIdx, *]
      · have above : ¬(i.val + 1 < axis.val) := by omega
        have apart : ¬(i.val + 1 = axis.val) := by omega
        simp [Array.getElem_insertIdx, above, apart])

def Tensor.permute
    {d : DType}
    {shape : Shape}
    (t : Tensor Γ d shape)
    (perm : Perm shape.size)
  : Tensor Γ d (shape.permute perm) :=
  t.rename (fun i => ⟨(perm.inv.axes[i]).val, by simp [Shape.permute]⟩)
    (fun i => by simpa [Shape.permute] using congrArg (shape[·]) (perm.axes_inv i))

def Tensor.swapAxes
    {d : DType}
    {shape : Shape}
    (t : Tensor Γ d shape)
    (i j : Fin shape.size)
  : Tensor Γ d (shape.swapAxes i j) :=
  t.permute (Perm.swap i j)

--
-- Transposes of views
--

/-- `t` as the view that undoes `view`, if that one only reorders the axes of its tensor. -/
private def Tensor.reordered
    {d : DType}
    {raw shape : Shape}
    (view : View shape)
    (t : Tensor Γ d shape)
  : Option (Tensor Γ d raw) := do
  let axes ← (Vector.ofFn fun i : Fin shape.size =>
    (List.finRange raw.size).find? fun j =>
      raw[j] == shape[i] && (View.id raw).strides[j] == view.strides[i]).mapM id
  if same : ∀ i : Fin shape.size, raw[axes[i]] = shape[i] then
    guard (view.rename (renamed := raw) (axes[·])).dense
    pure (t.rename (axes[·]) same)
  else none

/-- `Tensor.scatterAdd`, where only the first `count` axes may read an element more than once. -/
private def Tensor.scatterAddFrom
    {d : DType}
    {raw : Shape}
  : {shape : Shape} → (count : Nat) → (view : View shape) → view.InRange raw → Tensor Γ d shape →
      Tensor Γ d raw
  | _, 0, view, inRange, t => (t.reordered view).getD (made (.scatterAdd view inRange t))
  | shape, i + 1, view, inRange, t =>
    if repeated : ∃ inside : i < shape.size, 0 < shape[i] ∧ view.strides[i] = 0 then
      let axis : Fin shape.size := ⟨i, repeated.1⟩
      scatterAddFrom i (view.pick axis 0) (inRange.pick repeated.2.1) (made (.reduce .add axis t))
    else scatterAddFrom i view inRange t

/--
The transpose of reading through `view`: each element is the sum of the elements of `t` that the
view reads there, so 0 where it reads none. Lowering refuses a `view` that slides a window along an
axis, which no operation on views makes.
-/
def Tensor.scatterAdd
    {d : DType}
    {raw shape : Shape}
    (view : View shape)
    (inRange : view.InRange raw)
    (t : Tensor Γ d shape)
  : Tensor Γ d raw :=
  Tensor.scatterAddFrom shape.size view inRange t

--
-- Elementwise arithmetic
--

section

variable {d : DType} {shape : Shape}

instance : Neg (Tensor Γ d shape) := ⟨fun x => made (.unary .neg x)⟩
instance : Add (Tensor Γ d shape) := ⟨fun x y => made (.binary .add x y)⟩
instance : Sub (Tensor Γ d shape) := ⟨fun x y => made (.binary .sub x y)⟩
instance : Mul (Tensor Γ d shape) := ⟨fun x y => made (.binary .mul x y)⟩
instance : Div (Tensor Γ d shape) := ⟨fun x y => made (.binary .div x y)⟩

/-- The remainder of an integer division, which rounds toward zero. -/
private def Tensor.remainder (x y : Tensor Γ d shape) : Tensor Γ d shape :=
  x - x / y * y

instance : Mod (Tensor Γ .i32 shape) := ⟨Tensor.remainder⟩
instance : Mod (Tensor Γ .u32 shape) := ⟨Tensor.remainder⟩

/-- `f` of a term of each of two scopes, one of which is around the other. -/
private def acrossScopes
    [scopes : Inner Γ Δ Θ]
    (f : Tensor Θ d shape → Tensor Θ d shape → Tensor Θ d shape)
    (x : Tensor Γ d shape)
    (y : Tensor Δ d shape)
  : Tensor Θ d shape :=
  have := scopes.left
  have := scopes.right
  f x.within y.within

variable [Inner Γ Δ Θ]

instance (priority := low) : HAdd (Tensor Γ d shape) (Tensor Δ d shape) (Tensor Θ d shape) :=
  ⟨acrossScopes (· + ·)⟩
instance (priority := low) : HSub (Tensor Γ d shape) (Tensor Δ d shape) (Tensor Θ d shape) :=
  ⟨acrossScopes (· - ·)⟩
instance (priority := low) : HMul (Tensor Γ d shape) (Tensor Δ d shape) (Tensor Θ d shape) :=
  ⟨acrossScopes (· * ·)⟩
instance (priority := low) : HDiv (Tensor Γ d shape) (Tensor Δ d shape) (Tensor Θ d shape) :=
  ⟨acrossScopes (· / ·)⟩

end

def Tensor.exp {d : DType} {shape : Shape} (x : Tensor Γ d shape) : Tensor Γ d shape :=
  made (.unary .exp x)

def Tensor.sqrt {d : DType} {shape : Shape} (x : Tensor Γ d shape) : Tensor Γ d shape :=
  made (.unary .sqrt x)

/-- `1` where `x` is less than `y`, and `0` elsewhere. -/
def Tensor.lt {d : DType} {shape : Shape} (x y : Tensor Γ d shape) : Tensor Γ .i32 shape :=
  made (.lt x y)

/-- `ifNonzero` where `mask` is nonzero, and `ifZero` elsewhere. -/
def Tensor.select
    {d : DType}
    {shape : Shape}
    (mask : Tensor Γ .i32 shape)
    (ifNonzero ifZero : Tensor Γ d shape)
  : Tensor Γ d shape :=
  made (.select mask ifNonzero ifZero)

--
-- Conversions
--

private def Tensor.convert
    {d : DType}
    {shape : Shape}
    (how : Conversion)
    (x : Tensor Γ d shape)
    (dtype : DType)
  : Tensor Γ dtype shape :=
  if same : d = dtype then same ▸ x else made (.convert how dtype x)

/-- `x` as the nearest values of `dtype`: toward zero for an integer, which saturates. -/
def Tensor.cast {d : DType} {shape : Shape} (x : Tensor Γ d shape) (dtype : DType)
  : Tensor Γ dtype shape :=
  x.convert .value dtype

/-- The values of `dtype` with the bits of `x`. -/
def Tensor.bitcast {d : DType} {shape : Shape} (x : Tensor Γ d shape) (dtype : DType)
  : Tensor Γ dtype shape :=
  x.convert .bits dtype

--
-- Indexed reads and writes
--

/-- At each element of `shape`, its coordinate along `axis`. -/
def coordinate (shape : Shape) (axis : Fin shape.size) : Tensor Γ .i32 shape :=
  made (.coordinate axis)

/-- The element of `t`, in row-major order, at each of `indices`: 0 where one is outside `t`. -/
def Tensor.gather
    {d : DType}
    {raw shape : Shape}
    (t : Tensor Γ d raw)
    (indices : Tensor Γ .i32 shape)
  : Tensor Γ d shape :=
  made (.gather t indices)

/--
A `raw`-shaped tensor of 0 with each element of `t` added to the element at its index in
`indices`, in row-major order: the transpose of `gather`. An element whose index is outside `raw`
goes nowhere.
-/
def Tensor.scatterAddAt
    {d : DType}
    {shape : Shape}
    (t : Tensor Γ d shape)
    (raw : Shape)
    (indices : Tensor Γ .i32 shape)
  : Tensor Γ d raw :=
  made (.scatterAddAt t indices)

--
-- Reductions and fills
--

def Tensor.reduce
    {d : DType}
    {shape : Shape}
    (t : Tensor Γ d shape)
    (f : ReduceOp)
    (axis : Fin shape.size)
  : Tensor Γ d (shape.eraseAxis axis) :=
  made (.reduce f axis t)

/-- `value` at every coordinate of `shape`: one scalar, broadcast without a copy. -/
def fill {d : DType} (shape : Shape) (value : d.Host) : Tensor Γ d shape :=
  (Array.append_empty : shape ++ #[] = shape) ▸ (Scalar.lit value).broadcast shape

/-- A numeral is a tensor filled with it, by way of `Datatype.ofFloat` and its rounding. -/
instance {d : DType} {shape : Shape} {n : Nat} : OfNat (Tensor Γ d shape) n :=
  ⟨fill shape (Datatype.ofFloat n.toFloat)⟩

instance {d : DType} {shape : Shape} : OfScientific (Tensor Γ d shape) :=
  ⟨fun mantissa exponentSign exponent =>
    fill shape (Datatype.ofFloat (OfScientific.ofScientific mantissa exponentSign exponent))⟩

def Tensor.relu {d : DType} {shape : Shape} (x : Tensor Γ d shape) : Tensor Γ d shape :=
  Tensor.select (Tensor.lt 0 x) x 0

def Tensor.abs {d : DType} {shape : Shape} (x : Tensor Γ d shape) : Tensor Γ d shape :=
  Tensor.select (Tensor.lt x 0) (-x) x

/-- The greater of `x` and `y` at each element. -/
def Tensor.maximum {d : DType} {shape : Shape} (x y : Tensor Γ d shape) : Tensor Γ d shape :=
  Tensor.select (x.lt y) y x

/-- The lesser of `x` and `y` at each element. -/
def Tensor.minimum {d : DType} {shape : Shape} (x y : Tensor Γ d shape) : Tensor Γ d shape :=
  Tensor.select (x.lt y) x y

def Tensor.sum {d : DType} {shape : Shape} (t : Tensor Γ d shape) : Tensor Γ d #[] :=
  if h : 0 < shape.size then
    (t.reduce .add ⟨0, h⟩).sum
  else
    Array.eq_empty_of_size_eq_zero (Nat.eq_zero_of_not_pos h) ▸ t
termination_by shape.size
decreasing_by simp [Shape.eraseAxis_eq]; omega

def Tensor.mean {d : DType} {shape : Shape} (t : Tensor Γ d shape) : Tensor Γ d #[] :=
  t.sum / fill #[] (Datatype.ofFloat shape.numel.toFloat)

--
-- Several tensors
--

/--
`α` is tensors in the scope `Γ`: one, or a tuple or a pytree of them. `tys` are their types, and
`At Δ` is the same in the scope `Δ`.
-/
class Tensors
    (α : Type)
    (Γ : outParam Context)
    (At : outParam (Context → Type))
    (tys : outParam (List Ty)) where
  same : α = At Γ
  terms {Δ : Context} : At Δ → HList (Term Δ) tys
  ofTerms {Δ : Context} : HList (Term Δ) tys → At Δ

namespace Tensors

variable {α β : Type} {At AtA AtB : Context → Type} {tys as bs : List Ty}

instance {d : DType} {shape : Shape}
  : Tensors (Tensor Γ d shape) Γ (Tensor · d shape) [.tensor d shape] where
  same := rfl
  terms x := .cons x .nil
  ofTerms | .cons x .nil => x

instance {P : (DType → Shape → Type) → Type} [PyTree P]
  : Tensors (P (Tensor Γ)) Γ (fun Δ => P (Tensor Δ)) (PyTree.tys P) where
  same := rfl
  terms := PyTree.leaves
  ofTerms := PyTree.ofLeaves (F := Tensor _)

instance [Tensors α Γ AtA as] [Tensors β Γ AtB bs]
  : Tensors (α × β) Γ (fun Δ => AtA Δ × AtB Δ) (as ++ bs) where
  same := by rw [same (α := α), same (α := β)]
  terms | (a, b) => (terms α a).append (terms β b)
  ofTerms both :=
    let (a, b) := both.split
    (ofTerms α a, ofTerms β b)

/-- What `Tensors α` says of `α` in another scope. -/
@[reducible] def within (α : Type) [Tensors α Γ At tys] (Δ : Context)
  : Tensors (At Δ) Δ At tys where
  same := rfl
  terms := terms α
  ofTerms := ofTerms α

end Tensors

/-- The tensors that `op` makes. -/
def Op.results {outs : List Ty} (op : Op Term Terms Γ outs) : HList (Term Γ) outs :=
  (HList.members outs).map fun out => .read op .zero out (.id _) (.id _)

/-- The tensors that the innermost binder brings into scope. -/
def bound {frame : Frame} : HList (Term (frame :: Γ)) frame.tys :=
  (HList.members frame.tys).map fun out => .var (.read .head out (.id _) (.id _))

section

variable {α : Type} {At : Context → Type} {tys : List Ty}

private def termsOf [Tensors α Γ At tys] (x : α) : Terms Γ tys :=
  .ofHList (Tensors.terms α (Tensors.same (α := α) ▸ x))

private def Op.tensors [Tensors α Γ At tys] (op : Op Term Terms Γ tys) : α :=
  Tensors.same (α := α) ▸ Tensors.ofTerms α op.results

--
-- Branches
--

/--
`ifNonzero` if the one element of `flag` is nonzero, and `ifZero` if not. What only the other one
needs is not computed.
-/
def branch
    [Tensors α Γ At tys]
    [Around Δ Γ]
    (flag : Scalar Δ .i32)
    (ifNonzero ifZero : α)
  : α :=
  Op.tensors (.branch flag.within (termsOf ifNonzero) (termsOf ifZero))

--
-- Loops
--

/-- What one iteration of a loop makes: whether there is another, and the state. -/
abbrev Step (Γ : Context) (At : Context → Type) : Type :=
  Scalar Γ .i32 × At Γ

/-- Go round again, with the state `next`. -/
def Step.recur (next : At Γ) : Step Γ At :=
  (1, next)

/-- Stop, with the state `last`. -/
def Step.break (last : At Γ) : Step Γ At :=
  (0, last)

/--
A function of type `F`. Applying one, Lean finds the instances of what is applied before it
elaborates the arguments, so the body of a loop is elaborated knowing the type of the state.
-/
structure Settled (F : Type) where
  apply : F

instance {F : Type} : CoeFun (Settled F) fun _ => F := ⟨Settled.apply⟩

/--
Run the body on `init`, and then on each state that it recurs with, and return the state that it
breaks with.
-/
def loop (init : α) [Tensors α Γ At tys] [Loops Γ]
  : Settled ((At ({ tys } :: Γ) → Step ({ tys } :: Γ) At) → α) where
  apply body :=
    let (again, next) := body (Tensors.ofTerms α bound)
    Op.tensors (.loop Loops.loops (termsOf init) (.cons again (.ofHList (Tensors.terms α next))))

/-- Replace the state by `next` of it while `cond` of it is nonzero. -/
def while_ (init : α) [Tensors α Γ At tys] [Loops Γ]
  : Settled ((cond : At ({ tys } :: Γ) → Scalar ({ tys } :: Γ) .i32) →
      (next : At ({ tys } :: Γ) → At ({ tys } :: Γ)) → α) where
  apply cond next :=
    have := Tensors.within α ({ tys } :: Γ)
    loop init fun state => branch (cond state) (.recur (next state)) (.break state)

/--
`while_`, stopped after `bound` iterations if `cond` has not stopped it. Each iteration is a
`branch` of its own, so a loss can do this, but the graph grows with `bound`.
-/
def whileAtMost
    (bound : Nat)
    (init : α)
    [Tensors α Γ At tys]
    (cond : α → Scalar Γ .i32)
    (next : α → α)
  : α :=
  bound.repeat (fun state => branch (cond state) (next state) state) init

/--
Replace the state by `body` of it `count` times over. `body` is also given how many times it has
run before.
-/
def for_ (count : Scalar Δ .i32) (init : α) [Tensors α Γ At tys] [Around Δ Γ] [Loops Γ]
  : Settled ((body : Scalar ({ tys := .tensor .i32 #[] :: tys } :: Γ) .i32 →
        At ({ tys := .tensor .i32 #[] :: tys } :: Γ) →
        At ({ tys := .tensor .i32 #[] :: tys } :: Γ)) → α) where
  apply body :=
    let start : Scalar Γ .i32 × α := (0, init)
    let count : Scalar Γ .i32 := count.within
    (while_ start (fun (done, _) => done.lt count) fun (done, state) =>
      (done + 1, body done state)).2

end

end Glean
