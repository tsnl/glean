import Lean
import Glean.Next.Core

namespace Glean.Next

/-!
What programs are written in: Lean's own structures and functions, over numbers and arrays that a
device will compute.
-/

--
-- Values
--

/-- What a program can put in an array, carry through a loop, and take the gradient of. -/
class Value (α : Type) where
  ty : Ty
  term : α → Term ty
  ofTerm : Term ty → α

instance {t : Ty} : Value (Term t) := ⟨t, id, id⟩

instance : Value Unit := ⟨.unit, fun _ => .unit, fun _ => ()⟩

instance {α β : Type} [Value α] [Value β] : Value (α × β) where
  ty := .pair (Value.ty α) (Value.ty β)
  term := fun (x, y) => .pair (Value.term x) (Value.term y)
  ofTerm x := (Value.ofTerm x.first, Value.ofTerm x.second)

/-- What has the same parts as a value is one. `deriving Value` says so of a structure's fields. -/
@[reducible] def Value.via {α β : Type} [Value β] (fields : α → β) (make : β → α) : Value α :=
  ⟨Value.ty β, Value.term ∘ fields, make ∘ Value.ofTerm⟩

abbrev f32 : Type := Num .f32
abbrev i32 : Type := Num .i32
abbrev u32 : Type := Num .u32

section

variable {α β : Type} [Value α] [Value β]

/-- `x` if `mask` is not 0, and `y` if it is. -/
def choose (mask : i32) (x y : α) : α :=
  Value.ofTerm (.choose mask (Value.term x) (Value.term y))

/-- Each part of `x` and the same of `y`, added. -/
def Value.plus (x y : α) : α :=
  Value.ofTerm ((Value.term x).plus (Value.term y))

/-- Each float in `x`, times `factor`. -/
def Value.scale (factor : f32) (x : α) : α :=
  Value.ofTerm (go (Value.term x))
where
  go : {t : Ty} → Term t → Term t
    | .num .f32, x => .two .mul factor x
    | .pair _ _, x => .pair (go x.first) (go x.second)
    | _, x => x

--
-- Functions of a variable
--

/--
A function as a term, and the number of the variable that stands for its argument. That is greater
than any in the term, but for those of terms that are functions of it themselves. So nothing that a
variable stands for in `f` is called by its number.
-/
private def asTerm (f : α → β) : Nat × Term (Value.ty β) :=
  let at_ (name : Nat) := Value.term (f (Value.ofTerm (.var name (Value.ty α))))
  let name := (at_ 0).names + 1
  (name, at_ name)

--
-- Arrays
--

/-- An array of `n`. -/
structure Arr (n : Nat) (α : Type) [Value α] where
  term : Term (.array n (Value.ty α))

instance {n : Nat} : Value (Arr n α) := ⟨.array n (Value.ty α), Arr.term, .mk⟩
instance {n : Nat} : Inhabited (Arr n α) := ⟨⟨default⟩⟩

/-- One of the places of an array of `n`. -/
structure Index (n : Nat) where
  number : i32

instance {n : Nat} : Value (Index n) := ⟨.num .i32, Index.number, .mk⟩
instance {n : Nat} : CoeOut (Index n) i32 := ⟨Index.number⟩

/-- `i` is less than `n`, which Lean finds out for two numerals. -/
class IsBelow (i n : Nat) : Prop where
  lt : i < n

instance {i more : Nat} : IsBelow i (more + i + 1) := ⟨by omega⟩

/-- So `x[7]` is a type error if `x` has no more than 7. -/
instance {n i : Nat} [IsBelow i n] : OfNat (Index n) i := ⟨⟨.int i⟩⟩

variable {n : Nat}

/-- The array whose element at each place is what `f` gives for that. -/
def Arr.of (f : Index n → α) : Arr n α :=
  let (place, x) := asTerm f
  ⟨.array n place x⟩

/-- The element of `xs` at `i`, and 0 if there is no such place. -/
def Arr.read (xs : Arr n α) (i : i32) : α :=
  Value.ofTerm (.get xs.term i)

section

open Lean Elab Term Meta

/-- `xs[i]` in a program. -/
syntax:max (name := readTerm) "read% " term:max ppSpace term:max : term

/--
What `xs[i]` is for an array: the type of its elements is known at once, so that the numerals around
it get theirs from that, and `i` is what the arithmetic of `i32`s makes of it. For anything else it
is what it always is.
-/
@[term_elab readTerm]
def elabRead : TermElab := fun stx expected => do
  let `(read% $xs $i) := stx | throwUnsupportedSyntax
  let array ← elabTerm xs none
  let type ← whnfR (← instantiateMVars (← inferType array))
  tryPostponeIfMVar type
  let xs ← exprToSyntax array
  unless type.isAppOf ``Arr do return ← elabTerm (← `(getElem $xs $i (by get_elem_tactic))) expected
  let size := type.getAppArgs[0]!
  let isPlace (index : Expr) : Bool := index.isAppOf ``Index
  if i.raw.isOfKind numLitKind then
    let n ← exprToSyntax size
    return ← elabTerm (← `(Arr.read $xs (Index.number ($i : Index $n)))) expected
  if i.raw.isIdent then
    -- A loop whose length nothing has said yet is over the places of what it reads.
    let index ← instantiateMVars (← inferType (← elabTerm i none))
    if isPlace index && index.appArg!.isMVar then discard <| isDefEq index.appArg! size
  elabTerm (← `(Arr.read $xs $i)) expected

end

scoped macro_rules
  | `($xs[$i]) => `(read% $xs $i)

/-- The array that has `x` at `i`, if there is such a place, and 0 at all others. -/
def oneHot (i : i32) (x : α) : Arr n α :=
  ⟨.oneHot i (Value.term x)⟩

--
-- Lists
--

/-- How many there are, and what each is: nothing that anyone has all of. -/
structure Seq (α : Type) where
  count : i32
  item : i32 → α

/-- What has a value for each of some numbers from 0 on. -/
class Listed (ξ : Type) (α : outParam Type) where
  list : ξ → Seq α
  /-- How many there can be. -/
  most : Nat

instance {α : Type} : Listed (Seq α) α := ⟨id, 4096⟩

instance : Listed (Arr n α) α where
  list xs := { count := .int n, item := fun i => xs[i] }
  most := n

variable {ξ : Type} [Listed ξ α]

/-- The `count` of `xs` from `first` on. -/
def slice (xs : ξ) (first count : i32) : Seq α :=
  { count, item := fun i => (Listed.list xs).item (first + i) }

def Arr.map (xs : Arr n α) (f : α → β) : Arr n β :=
  .of fun i => f ((Listed.list xs).item i)

def Seq.map {α β : Type} (xs : Seq α) (f : α → β) : Seq β :=
  { count := xs.count, item := f ∘ xs.item }

/-- Each float in `x` and the same in `y`, by `f`. What is no float stays as it is in `x`. -/
def Value.zipWith (f : f32 → f32 → f32) (x y : α) : α :=
  Value.ofTerm (go (Value.term x) (Value.term y))
where
  go : {t : Ty} → Term t → Term t → Term t
    | .num .f32, x, y => f x y
    | .pair _ _, x, y => .pair (go x.first y.first) (go x.second y.second)
    | .array n t, x, y =>
      (Arr.of (n := n) (α := Term t) fun i => go (.get x i.number) (.get y i.number)).term
    | _, x, _ => x

/-- All of `xs`, added up. -/
def sum (xs : ξ) : α :=
  let { count, item } := Listed.list xs
  let (place, x) := asTerm item
  Value.ofTerm (.sum place count x)

--
-- Loops
--

/-- What a loop goes through: how many turns it took, the state before each, and the last. -/
structure States (most : Nat) (α : Type) [Value α] where
  turns : i32
  all : Arr (most + 1) α

def States.last {most : Nat} (states : States most α) : α :=
  states.all[states.turns]

/--
`start`, and then `next` of the turn and the state, for `count` turns, until it is `done`, or for
`most` turns.
-/
def statesOf (most : Nat) (count : i32) (start : α) (next : i32 → α → α)
    (done : i32 → α → i32 := fun _ _ => 0)
  : States most α :=
  let at_ (turn state : Nat) :=
    let k : i32 := .var turn _
    let x : α := Value.ofTerm (.var state _)
    (done k x, Value.term (next k x))
  let above (turn : Nat) := let (done, next) := at_ turn 0; max done.names next.names + 1
  let turn := above 0
  -- What is a function of the turn alone has numbers above that one.
  let state := max (turn + 1) (above turn)
  let (done, next) := at_ turn state
  let states := Term.loop most count (Value.term start) turn state done next
  { turns := states.fst, all := ⟨states.snd⟩ }

/--
A function that makes one value of two that are next to each other. It is associative, and leaves a
value as it is with `empty` on either side.
-/
structure Folding (α : Type) where
  empty : α
  both : α → α → α

/--
All of `xs` as one, in order, by `f`. Since that is associative, a long list is folded in parts, and
then what those come to. So many can work on it at once, and whoever goes back over it has to
remember the states of one part, and the parts.
-/
def Seq.fold (xs : Seq α) (f : Folding α) (most : Nat) : α :=
  let longest := 64
  if most ≤ longest then (statesOf most xs.count f.empty fun i x => f.both x (xs.item i)).last else
    let part (p : i32) := slice xs (p * longest) (Numbers.minimum longest (xs.count - p * longest))
    let parts : Seq α :=
      { count := (xs.count + (longest - 1)) / longest, item := fun p => (part p).fold f longest }
    parts.fold f ((most + longest - 1) / longest)
termination_by most
decreasing_by all_goals omega

def fold (f : Folding α) (xs : ξ) (most : Nat := Listed.most ξ) : α :=
  (Listed.list xs).fold f most

end

--
-- Arithmetic of indices
--

/-- What an index can be added to and multiplied with, which makes a number of both. -/
class AsNumber (α : Type) where
  number : α → i32

instance : AsNumber i32 := ⟨id⟩
instance {n : Nat} : AsNumber (Index n) := ⟨Index.number⟩
instance : AsNumber Nat := ⟨.int⟩

section

variable {n : Nat}

local macro "arithmetic " kind:ident f:term : command => `(
  variable {ι : Type} [AsNumber ι] in
  instance : $kind (Index n) ι i32 := ⟨fun i j => $f i.number (AsNumber.number j)⟩
  variable {ι : Type} [AsNumber ι] in
  instance : $kind ι (Index n) i32 := ⟨fun i j => $f (AsNumber.number i) j.number⟩
  instance : $kind i32 Nat i32 := ⟨fun i j => $f i (.int j)⟩
  instance : $kind Nat i32 i32 := ⟨fun i j => $f (.int i) j⟩)

arithmetic HAdd (fun i j : i32 => i + j)
arithmetic HSub (fun i j : i32 => i - j)
arithmetic HMul (fun i j : i32 => i * j)
arithmetic HDiv (fun i j : i32 => i / j)
arithmetic HMod (fun i j : i32 => i % j)

end

--
-- Notation
--

/-- The array of an expression at each index, or of a function of each element. -/
syntax:max (name := forTerm) "for " ident+ " => " term : term
syntax:max (name := forInTerm) "for " term " in " term " => " term : term

macro_rules
  | `(for $i:ident => $x) => `(Arr.of fun $i => $x)
  | `(for $i:ident $is:ident* => $x) => `(Arr.of fun $i => for $is* => $x)
  | `(for $x:term in $xs => $y) => `(($xs).map fun $x => $y)

/-- The last state of a loop that goes from one on until something is not 0. -/
syntax:max "loop " (atomic("(" &"most") " := " term ")")? term:max " from " term " until " term
  " => " term : term

macro_rules
  | `(loop $x from $start until $done => $next) =>
    `(loop (most := 1024) $x from $start until $done => $next)
  | `(loop (most := $most) $x from $start until $done => $next) =>
    `((statesOf $most (.int $most) $start (fun _ $x => $next) (fun _ $x => $done)).last)

syntax:max term noWs "[" term ", " term,+ "]" : term

macro_rules
  | `($x[$i, $j]) => `($x[$i][$j])
  | `($x[$i, $j, $js,*]) => `($x[$i][$j, $js,*])

syntax:max "f32[" term,+ "]" : term
syntax:max "i32[" term,+ "]" : term

macro_rules
  | `(f32[$n]) => `(Arr $n f32)
  | `(f32[$n, $ns,*]) => `(Arr $n f32[$ns,*])
  | `(i32[$n]) => `(Arr $n i32)
  | `(i32[$n, $ns,*]) => `(Arr $n i32[$ns,*])

--
-- `deriving Value`
--

section

open Lean Elab Command Term Meta

private def deriveValue (declNames : Array Name) : CommandElabM Bool := do
  let #[declName] := declNames | return false
  unless isStructure (← getEnv) declName do return false
  let fields := (getStructureFields (← getEnv) declName).map mkIdent
  let command ← liftTermElabM do
    let info ← getConstInfoInduct declName
    forallTelescope info.type fun params _ => do
      let binders ← params.mapM fun param => do
        let decl ← param.fvarId!.getDecl
        let name := mkIdent decl.userName.eraseMacroScopes
        let type ← PrettyPrinter.delab decl.type
        if decl.binderInfo.isInstImplicit then `(bracketedBinder| [$type])
        else `(bracketedBinder| {$name : $type})
      let args ← params.filterMapM fun param => do
        let decl ← param.fvarId!.getDecl
        pure (if decl.binderInfo.isInstImplicit then none
          else some (mkIdent decl.userName.eraseMacroScopes))
      let x := mkIdent `x
      let parts ← fields.mapM fun field => `($x.$field:ident)
      let rec tuple : List Lean.Term → TermElabM Lean.Term
        | [] => `(())
        | [x] => pure x
        | x :: xs => do `(($x, $(← tuple xs)))
      `(instance $binders:bracketedBinder* : Value ($(mkIdent declName) $args*) :=
          Value.via (fun $x => $(← tuple parts.toList))
            (fun $(← tuple (fields.map (⟨·.raw⟩)).toList) => { $[$fields:ident],* }))
  elabCommand command
  return true

initialize registerDerivingHandler ``Value deriveValue

end

end Glean.Next
