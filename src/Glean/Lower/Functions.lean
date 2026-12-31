import Lean.Util.ShareCommon
import Glean.Lower.Formula

namespace Glean.Lower

/-!
# Functions of places

A program as a device sees it: a list of functions, each of which calls only those before it. There
are two kinds.

- A `table` gives the numbers of an element, for each place of an array, or for a single number at
  none. It says what is added to zeros, so that they become that. A device can write a table out,
  once, or compute an element wherever that is called.
- A `loop` goes from one state to the next. It is for what has an order. A sum has none: it is a
  table, to whose one element something is added for each turn.

No loop is inside another. One that a program has inside is a function of the variables around it,
and what is around it calls that. So all that a function means is in it, and in what it calls: it
does not matter where. When a function is made its variables are called by their position, and then
two that do the same are one, wherever a program or its gradient says so.

A call is for any places. Where an array has none, it gives 0, and so does the state of a loop
before a turn that it does not get to.
-/

/--
What is around some values that are added: in the order that they are in, the outermost first.
-/
inductive Step where
  /-- For each `place` from 0 on and below `count`. -/
  | loop (place : Var .i32) (count : Formula .i32)
  /-- If `mask` is not 0. -/
  | only (mask : Formula .i32)
deriving Inhabited

/-- Values that are added to the element at `places`, each with the number of it that it goes to. -/
structure Put where
  places : List (Formula .i32)
  values : List (Nat × AnyFormula)

/-- What is added, for all that the steps say. -/
structure Add where
  steps : List Step
  puts : List Put

/--
What the element at `places` is: its `own` numbers, or what they come to for all turns of a loop,
and what the `others` add to it.
-/
structure Contents where
  places : List (Var .i32) := []
  turns : Option (Var .i32 × Formula .i32) := none
  own : List AnyFormula
  /-- What is added at places that only what adds it knows. -/
  others : List Add := []

/-- Some numbers of a state, or arrays in it that have the same sizes. -/
structure Group where
  vars : List AnyVar
  start : Contents
  next : Contents

/-- The sizes of its arrays. -/
def Group.dims (group : Group) : List Nat :=
  (group.vars.head?.map (·.2.dims)).getD []

inductive Function where
  /-- An array that has `dims`, or one element if these are none. -/
  | table (params : List AnyVar) (dims : List Nat) (contents : Contents)
  /--
  A state from its start on, for `count` turns and at most `most`, or until the turn before which
  `done` is not 0.
  -/
  | loop (params : List AnyVar) (most : Nat) (turn : Var .i32) (count done : Formula .i32)
      (state : List Group)
  /--
  An array of what a program is given: the numbers of its `input` that are in the same arrays.
  -/
  | given (input : Nat) (dims : List Nat) (types : List DType) (members : List Nat)

instance : Inhabited Function := ⟨.table [] [] { own := [] }⟩

/-- All that it is made of. -/
def Add.formulas (add : Add) : List AnyFormula :=
  add.steps.map (fun | .loop _ count => ⟨_, count⟩ | .only mask => ⟨_, mask⟩) ++
    add.puts.flatMap fun { places, values } => places.map (⟨_, ·⟩) ++ values.map (·.2)

/-- The types of the numbers of an element. -/
def Contents.types (contents : Contents) : List DType :=
  contents.own.map (·.1)

def Contents.formulas (contents : Contents) : List AnyFormula :=
  contents.turns.toList.map (⟨_, ·.2⟩) ++ contents.own ++ contents.others.flatMap (·.formulas)

/-- About how many turns there are, where the data says it. -/
def sizeOf (count : Formula .i32) : Nat :=
  match count with
  | .call _ (.turns most) _ => min 32 most
  -- The last part of something may be shorter than the others.
  | .choose _ x y => max (sizeOf x) (sizeOf y)
  | count => (count.int?.map (·.toNat)).getD 32

/-- How often something is done for all `steps`, about. -/
def times (steps : List Step) : Nat :=
  steps.foldl (init := 1) fun times step => match step with
    | .loop _ count => times * sizeOf count
    | .only _ => times

--
-- Going through functions
--

section

variable {M : Type → Type} [Monad M]

/-- What to make of a variable that a function has for itself, and of a formula. -/
private structure Visitor (M : Type → Type) where
  var : {d : DType} → Var d → M (Var d)
  formula : {d : DType} → Formula d → M (Formula d)

variable (visit : Visitor M)

private def Visitor.anyVar : AnyVar → M AnyVar
  | ⟨d, v⟩ => return ⟨d, ← visit.var v⟩

private def Visitor.any : AnyFormula → M AnyFormula
  | ⟨d, x⟩ => return ⟨d, ← visit.formula x⟩

private def Step.mapM : Step → M Step
  | .loop place count => do
    let count ← visit.formula count
    return .loop (← visit.var place) count
  | .only mask => return .only (← visit.formula mask)

private def Add.mapM (add : Add) : M Add := do
  let steps ← add.steps.mapM (Step.mapM visit)
  let puts ← add.puts.mapM fun { places, values } => do
    let places ← places.mapM visit.formula
    return { places, values := ← values.mapM fun (i, x) => return (i, ← visit.any x) : Put }
  return { steps, puts }

private def Contents.mapM (contents : Contents) : M Contents := do
  let places ← contents.places.mapM visit.var
  let turns ← contents.turns.mapM fun (v, count) => do
    let count ← visit.formula count
    return (← visit.var v, count)
  let own ← contents.own.mapM visit.any
  return { places, turns, own, others := ← contents.others.mapM (Add.mapM visit) }

private def Function.mapM : Function → M Function
  | .table params dims contents => return .table params dims (← contents.mapM visit)
  | .loop params most turn count done state => do
    let count ← visit.formula count
    let starts ← state.mapM (·.start.mapM visit)
    let turn ← visit.var turn
    let vars ← state.mapM (·.vars.mapM visit.anyVar)
    let done ← visit.formula done
    let state ← (state.zip (vars.zip starts)).mapM fun (group, vars, start) =>
      return { vars, start, next := ← group.next.mapM visit : Group }
    return .loop params most turn count done state
  | .given input dims types members => pure (.given input dims types members)

end

def Function.params : Function → List AnyVar
  | .table params .. | .loop params .. => params
  | .given .. => []

/-- The variables that the arguments of a call are for. -/
def Function.names : Function → List Nat
  | .table params _ contents => params.map (·.2.id) ++ contents.places.map (·.id)
  | .loop params .. => params.map (·.2.id)
  | .given .. => []

/--
The sizes of the axes of an array: a table's parameters, as far as they are places, and its own.
-/
def Function.sizes : Function → List Nat
  | .table params dims _ => params.map (fun ⟨_, v⟩ => v.bound.getD 1) ++ dims
  | .given _ dims _ _ => dims
  | .loop .. => []

private def Function.withParams (params : List AnyVar) : Function → Function
  | .table _ dims contents => .table params dims contents
  | .loop _ most turn count done state => .loop params most turn count done state
  | .given input dims types members => .given input dims types members

--
-- Making functions
--

-- Of functions that share all that is equal, those that are equal are one in memory.
private instance : BEq Function := ⟨fun f g => address f == address g⟩
private instance : Hashable Function := ⟨fun f => hash (address f)⟩

structure Functions where
  all : Array Function := #[]
  /-- The number of each. -/
  private numbers : Std.HashMap Function Nat := {}
  private shared : ShareCommon.State Lean.ShareCommon.objectFactory := default
  /-- What the next variable is called. -/
  private next : Nat := 0

abbrev MakeM := StateM Functions

/-- A variable that is not any other. -/
def newVar
    (d : DType)
    (dims : List Nat := [])
    (bound : Option Nat := none)
    (isWhole : Bool := false)
  : MakeM (Var d) :=
  modifyGet fun made =>
    ({ id := made.next, dims, bound, isWhole }, { made with next := made.next + 1 })

/-- The variables that `f` has for itself, and all formulas that it is made of, in order. -/
def Function.parts (f : Function) : List AnyVar × List AnyFormula :=
  let visit : Visitor (StateM (List AnyVar × List AnyFormula)) :=
    { var := fun v => do modify (fun (own, xs) => (⟨_, v⟩ :: own, xs)); pure v
      formula := fun x => do modify (fun (own, xs) => (own, ⟨_, x⟩ :: xs)); pure x }
  let (own, formulas) := ((f.mapM visit).run ([], [])).2
  (own.reverse, formulas.reverse)

/--
`f` as a function of the variables in it that are not its own: its number, and those variables,
which are the arguments of a call from where it was made.
-/
def Function.close (f : Function) : MakeM (Nat × List AnyFormula) := do
  let (own, formulas) := f.parts
  let free := (varsOf formulas).filter fun ⟨_, v⟩ => !own.any (·.2.id == v.id)
  let names := (free ++ own).zipIdx.map fun (⟨_, v⟩, name) => (v.id, name)
  let renamed {d : DType} (v : Var d) : Var d := { v with id := (names.lookup v.id).getD v.id }
  let meaning : Meaning := (free ++ own).map fun ⟨d, v⟩ => (v.id, ⟨d, .var (renamed v) []⟩)
  let visit : Visitor (StateM (Std.HashMap AnyFormula AnyFormula)) :=
    { var := fun v => pure (renamed v), formula := meaning.putIn }
  let f := ((f.mapM visit).run {}).1.withParams (free.map fun ⟨d, v⟩ => ⟨d, renamed v⟩)
  let number ← modifyGet fun made =>
    let (f, shared) := made.shared.shareCommon f
    match made.numbers[f]? with
    | some number => (number, { made with shared })
    | none =>
      let number := made.all.size
      let numbers := made.numbers.insert f number
      (number, { made with shared, all := made.all.push f, numbers })
  pure (number, free.map fun ⟨d, v⟩ => ⟨d, .var v []⟩)

end Glean.Lower
