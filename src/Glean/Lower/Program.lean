import Glean.Lower.Functions
import Glean.Terms

namespace Glean.Lower

/-!
# From terms to functions

This goes through a program as the evaluator does, for places that nobody knows yet: where that has
numbers, this has formulas. What takes a loop is made a function, and is a call from then on.

Of a value one can ask two things: what is at some places of it, and what is added to zeros, and
where, so that they become it. Each construct answers one of them:

| What is there                                       | What is added                          |
|-----------------------------------------------------|----------------------------------------|
| a number, a variable, an element or a part of a     | `for i => e`: for each `i`, `e` at `i` |
| value, the states of a loop                         | `oneHot i e`: `e` at `i`               |
|                                                     | `sum`: what each turn adds             |
|                                                     | `x + y`: what both add                 |

The other answer follows. To add a value is to add what it has at each place. To know what is at a
place is to call a table, which says all that is added. There are two laws for that:

- What is added at `i + r` for each turn `i` is, for the element at `p`, what the turn `p - r` adds,
  if there is one. So where it can be found out which turn that is, there is nothing to look for,
  and nobody else adds to that element.
- What is added at the same place for many turns can be summed first, and added once.

Gradients put something wherever a program reads. By these laws the gradient of a product of
matrices is two of them, and that of a blur is a blur.
-/

--
-- The numbers of a value
--

end Glean.Lower

namespace Glean.Ty

/-- A number of a value. -/
structure Leaf where
  dtype : DType
  /-- The sizes of the arrays that it is in. -/
  dims : List Nat := []
  /-- Where it is among the words of the value, in the first element of each of these arrays. -/
  first : Nat := 0
  /-- How many words on it is in the next element of each. -/
  strides : List Nat := []
deriving Inhabited

def leaves : Ty → List Leaf
  | .num dtype => [{ dtype }]
  | .unit => []
  | .pair s t => s.leaves ++ t.leaves.map fun leaf => { leaf with first := s.words + leaf.first }
  | .array n t => t.leaves.map fun leaf =>
    { leaf with dims := n :: leaf.dims, strides := t.words :: leaf.strides }

/-- Which numbers are in the same arrays, by the sizes of these. -/
def groups (t : Ty) : List (List Nat × List Nat) :=
  let (own, inner) := go t 0
  if own.isEmpty then inner else ([], own) :: inner
where
  /-- The numbers of `t` from `first` on that are in no array, and the groups of the others. -/
  go : (t : Ty) → (first : Nat) → List Nat × List (List Nat × List Nat)
    | .num _, first => ([first], [])
    | .unit, _ => ([], [])
    | .pair s t, first =>
      let (own, inner) := go s first
      let (own', inner') := go t (first + s.leaves.length)
      (own ++ own', inner ++ inner')
    | .array n t, first =>
      let (own, inner) := go t first
      let inner := inner.map fun (dims, members) => (n :: dims, members)
      ([], if own.isEmpty then inner else ([n], own) :: inner)

private def typesOf (t : Ty) (members : List Nat) : List DType :=
  members.map (t.leaves[·]!.dtype)

end Glean.Ty

namespace Glean.Lower

/-- What a value is: its `i`th number, at some places of the arrays that it is in. -/
private abbrev Reading := (i : Nat) → (places : List (Formula .i32)) → AnyFormula

private def AnyFormula.as (x : AnyFormula) (d : DType) : Formula d :=
  if same : x.1 = d then same ▸ x.2 else panic! "lower: a number is of another type"

/-- A value of which each group of numbers is a call of its own, for some places. -/
private def Reading.ofGroups
    (groups : List (List Nat × (List (Formula .i32) → List AnyFormula)))
  : Reading :=
  fun i places =>
    let found := groups.findSome? fun (members, call) => do (call places)[← members.idxOf? i]?
    found.getD (panic! "lower: a value has no such number")

--
-- What is added
--

/-- What is at each place of a value, added there. -/
private def whole (t : Ty) (x : Reading) : MakeM (List Add) :=
  t.groups.mapM fun (dims, members) => do
    let vars ← dims.mapM fun n => newVar .i32 (bound := some n) (isWhole := true)
    let places := vars.map fun v => Formula.var v []
    let steps := (vars.zip dims).map fun (v, n) => Step.loop v (.int n)
    let values := members.map fun i => (i, x i places)
    return { steps, puts := [{ places, values }] }

/-- Those of `adds` that are for `members`, which are called by their position among these. -/
private def addsOf (members : List Nat) (adds : List Add) : List Add :=
  adds.filterMap fun add =>
    let puts := add.puts.filterMap fun put =>
      let values := put.values.filterMap fun (i, x) => (members.idxOf? i).map (·, x)
      if values.isEmpty then none else some { put with values }
    if puts.isEmpty then none else some { add with puts }

private def Step.isSame : Step → Step → Bool
  | .loop v _, .loop v' _ => v.id == v'.id
  | .only mask, .only mask' => mask == mask'
  | _, _ => false

/-- `adds` with one for all that is in the same loops, if they come one after another. -/
private def gathered (adds : List Add) : List Add :=
  adds.foldr (init := []) fun add adds => match adds with
    | next :: rest =>
      let isSame := add.steps.length == next.steps.length &&
        (add.steps.zip next.steps).all fun (x, y) => x.isSame y
      if isSame then { add with puts := add.puts ++ next.puts } :: rest else add :: adds
    | [] => [add]

--
-- The laws
--

/-- `steps` in an order in which each is a formula of places before it, if there is one. -/
private partial def ordered (steps : List Step) (done : List Step := []) : Option (List Step) :=
  if steps.isEmpty then some done else do
    let isLater (x : Formula .i32) : Bool := steps.any fun
      | .loop v _ => x.uses v.id
      | .only _ => false
    let i ← steps.findIdx? fun
      | .loop _ count => !isLater count
      | .only mask => !isLater mask
    ordered (steps.eraseIdx i) (done ++ [steps[i]!])

/--
What `values`, which are added at `places` for all `steps`, are for the element at `asked`: the
first law, for one place after another, and for each by the longest loop that it holds for. The
turns of another loop are left alone, as its states are known in their order only.
-/
private def solved
  : List Step → List (Formula .i32) → List (Nat × AnyFormula) → (asked : List (Formula .i32)) →
    Option (List Step × List (Nat × AnyFormula))
  | steps, place :: places, values, p :: asked =>
    let around := steps.filterMap fun
      | .loop v count => if place.uses v.id then some (v, count) else none
      | .only _ => none
    if around.isEmpty then do
      solved (← ordered (.only (.isSame place p) :: steps)) places values asked else
    let byLength := around.mergeSort fun (_, count) (_, count') => sizeOf count ≥ sizeOf count'
    byLength.findSome? fun (v, count) => do
      guard !(count matches .call _ (.turns _) _)
      let turn ← solve v place p
      let meaning : Meaning := [(v.id, ⟨_, turn⟩)]
      let steps ← ordered <| steps.map fun
        | .loop v' count' =>
          if v'.id == v.id then .only (.isPlace turn count) else .loop v' (meaning.put count')
        | .only mask => .only (meaning.put mask)
      let values := values.map fun (i, ⟨d, x⟩) => (i, (⟨d, meaning.put x⟩ : AnyFormula))
      solved steps (places.map meaning.put) values asked
  | steps, _, values, _ => some (steps, values)

/-- The numbers of an element of a new table, which has `dims`. -/
private def tableOf (dims : List Nat) (contents : Contents)
  : MakeM (List (Formula .i32) → List AnyFormula) := do
  let (table, args) ← (Function.table [] dims contents).close
  pure fun places => contents.types.zipIdx.map fun (d, i) =>
    ⟨d, .call table (.value i) (args ++ places.map (⟨_, ·⟩))⟩

/-- How many numbers one thread adds up, before others help. -/
private def longest : Nat := 512

/-- The sums of `values` for all `steps`: a table for each loop. -/
private def reduce : List Step → List AnyFormula → MakeM (List AnyFormula)
  | [], values => pure values
  | .only mask :: steps, values =>
    return (← reduce steps values).map fun ⟨d, x⟩ => ⟨d, .only mask x⟩
  | .loop place count :: steps, values => do
    let sumOver (place : Var .i32) (count : Formula .i32) (values : List AnyFormula)
      : MakeM (List AnyFormula) :=
      return (← tableOf [] { turns := some (place, count), own := values }) []
    let values ← reduce steps values
    let turns := (count.int?.getD 0).toNat
    if turns ≤ longest || (varsOf values).any (·.2.id != place.id) then
      return ← sumOver place count values
    -- One thread would take long: a thread for each part of it, and then one for these, which has
    -- about as much to do.
    let longest := 2 ^ ((turns.log2 + 1) / 2)
    let parts := (turns + longest - 1) / longest
    let part ← newVar .i32 (bound := some parts) (isWhole := true)
    let inner ← newVar .i32 (bound := some longest) (isWhole := turns % longest == 0)
    let start : Formula .i32 := .var part [] * .int longest
    let left := .int turns - start
    let count := .mkChoose (.mk₂ .lt (.int longest) left) (.int longest) left
    let meaning : Meaning := [(place.id, ⟨_, start + .var inner []⟩)]
    sumOver part (.int parts) (← sumOver inner count (meaning.putInAll values))

/-- `add`, by the second law: the loops that say nothing about where are summed over first. -/
private partial def summed (add : Add) : MakeM Add := do
  let idsOf (xs : List AnyFormula) : List Nat := (varsOf xs).map (·.2.id)
  let loops := add.steps.filterMap fun
    | .loop v count => some (v.id, idsOf [⟨_, count⟩])
    | .only _ => none
  -- A loop is needed for the places, or for how many turns another one of these has.
  let rec needed (ids : List Nat) : List Nat :=
    let others := loops.flatMap fun (id, ids') => if ids.contains id then ids' else []
    let more := (ids ++ others).eraseDups
    if more.length == ids.length then ids else needed more
  let ids := needed (idsOf (add.puts.flatMap (·.places.map (⟨_, ·⟩))))
  let (around, inside) := add.steps.partition fun
    | .loop v _ => ids.contains v.id
    | .only mask => (idsOf [⟨_, mask⟩]).all fun id => ids.contains id || !loops.any (·.1 == id)
  let puts ← add.puts.mapM fun put => do
    let (numbers, values) := put.values.unzip
    return { put with values := numbers.zip (← reduce inside values) }
  return { steps := around, puts }

/-- What `adds` come to, in an array that has `dims`, of numbers of some `types`. -/
private def contentsOf (dims : List Nat) (types : List DType) (adds : List Add)
  : MakeM Contents := do
  let places ← dims.mapM fun n => newVar .i32 (bound := some n) (isWhole := true)
  let asked := places.map fun v => Formula.var v []
  let elements := dims.foldl (· * ·) 1
  let mut own : List AnyFormula := types.map fun d => ⟨d, .lit (DType.ofFloat 0)⟩
  let mut others : List Add := []
  for { steps, puts } in adds do
    for put in puts do
      -- To go over all places can be much more work than to add up what there is.
      let isLess (steps' : List Step) : Bool :=
        elements * times steps' ≤ 2 * (times steps + elements)
      match (solved steps put.places put.values asked).filter (isLess ·.1) with
      | some (steps', values) =>
        let sums := (values.map (·.1)).zip (← reduce steps' (values.map (·.2)))
        own := sums.foldl (init := own) fun own (i, x) =>
          own.modify i fun ⟨d, known⟩ => ⟨d, known + x.as d⟩
      | none => others := others ++ [{ steps, puts := [put] }]
  return { places, own, others := ← (gathered others).mapM summed }

--
-- Terms
--

/-- What a variable of a term is, and what tells it from others. -/
private structure Slot where
  ids : List Nat
  reading : Reading

private def Slot.ofVars (vars : List AnyVar) : Slot :=
  { ids := vars.map (·.2.id)
    reading := fun i places => match vars[i]? with
      | some ⟨d, v⟩ => ⟨d, .var v places⟩
      | none => panic! "lower: a variable has no such number" }

private abbrev Env := List (Nat × Slot)

/-- What `i` is, if that is a place of some loop, and always one of an array of `n`. -/
private def placeIn (env : Env) (n : Nat) (i : Num .i32) : Option Slot := do
  let .var name _ := i | none
  let slot ← env.lookup name
  let ⟨.i32, .var v []⟩ := slot.reading 0 [] | none
  guard (v.bound.any (· ≤ n))
  some slot

/-- What is known of terms, by what the variables in them are. -/
private structure Known where
  values : Std.HashMap (AnyTerm × List Nat) Reading := {}
  /-- The function of each loop, and what it is called with. -/
  loops : Std.HashMap (AnyTerm × List Nat) (Nat × List AnyFormula) := {}

/-- What is there to read is which terms are a part of more than one. -/
private abbrev LowerM := ReaderT (Std.HashSet AnyTerm) (StateT Known MakeM)

private def keyOf {t : Ty} (env : Env) (x : Term t) : AnyTerm × List Nat :=
  (⟨x⟩, (env.filter (x.uses ·.1)).flatMap (·.2.ids))

mutual
  /-- What `x` is, where its variables are what `env` says. -/
  private partial def valueOf {t : Ty} (env : Env) (x : Term t) : LowerM Reading := do
    let key := keyOf env x
    if let some known := (← get).values[key]? then return known
    let made ← compute env x
    modify fun known => { known with values := known.values.insert key made }
    pure made

  private partial def numberOf {d : DType} (env : Env) (x : Num d) : LowerM (Formula d) :=
    return ((← valueOf env x) 0 []).as d

  private partial def compute (env : Env) : {t : Ty} → Term t → LowerM Reading
    | _, .var name _ => match env.lookup name with
      | some slot => pure slot.reading
      | none => panic! s!"lower: nothing gives the variable {name}"
    | _, .lit x => pure fun _ _ => ⟨_, .lit x⟩
    | _, .one f x => do
      let x ← numberOf env x
      pure fun _ _ => ⟨_, .one f x⟩
    | _, .two f x y => do
      let made := Formula.mk₂ f (← numberOf env x) (← numberOf env y)
      pure fun _ _ => ⟨_, made⟩
    | _, .choose mask x y => do
      let (mask, x, y) := (← numberOf env mask, ← valueOf env x, ← valueOf env y)
      pure fun i places =>
        let ⟨d, x⟩ := x i places
        ⟨d, .mkChoose mask x ((y i places).as d)⟩
    | _, .unit => pure fun _ _ => panic! "lower: nothing has no numbers"
    | _, .pair (s := s) x y => do
      let (x, y) := (← valueOf env x, ← valueOf env y)
      pure fun i => if i < s.leaves.length then x i else y (i - s.leaves.length)
    | _, .fst x => valueOf env x
    | _, .snd (s := s) x => do
      let x ← valueOf env x
      pure fun i => x (i + s.leaves.length)
    | _, .get (n := n) xs i => do
      if let .snd made := xs then
        if let some ⟨_, loop⟩ := made.loop? then
          if i.turnsOf? == some ⟨made⟩ then return ← lastOf env made loop
      -- The element at `i` of `for i => e` is `e`.
      if let .array _ place x := xs then
        if !(← read).contains ⟨xs⟩ then
          if let some slot := placeIn env n i then return ← valueOf ((place, slot) :: env) x
      let (xs, i) := (← valueOf env xs, ← numberOf env i)
      pure fun number places => xs number (i :: places)
    | .pair (.num .i32) (.array _ s), .loop most count start turn state done next => do
      let made : Term (.pair (.num .i32) (.array (most + 1) s)) :=
        .loop most count start turn state done next
      let (loop, args) ← loopOf env made { most, count, start, turn, state, done, next }
      let order := s.groups.flatMap (·.2)
      pure fun
        | 0, _ => ⟨.i32, .call loop (.turns most) args⟩
        | i + 1, places =>
          let part := Part.state ((order.idxOf? i).getD 0)
          ⟨s.leaves[i]!.dtype, .call loop part (args ++ places.map (⟨_, ·⟩))⟩
    -- What is left says what is added.
    | t, x => do
      let adds ← added env x
      let groups ← t.groups.mapM fun (dims, members) => do
        let contents ← contentsOf dims (t.typesOf members) (addsOf members adds)
        return (members, ← tableOf dims contents)
      pure (.ofGroups groups)

  /-- What is added to zeros so that they become `x`, or its table if it is used more than once. -/
  private partial def adds {t : Ty} (env : Env) (x : Term t) : LowerM (List Add) := do
    if t.hasArray && (← read).contains ⟨x⟩ then whole t (← valueOf env x) else added env x

  private partial def added {t : Ty} (env : Env) (x : Term t) : LowerM (List Add) := do
    let inside (step : Step) (add : Add) : Add := { add with steps := step :: add.steps }
    let at_ (place : Formula .i32) (add : Add) : Add :=
      let puts := add.puts.map fun put => { put with places := place :: put.places }
      { add with puts }
    match t, x with
    | .array n _, .array _ place x => do
      let v ← newVar .i32 (bound := some n) (isWhole := true)
      let adds ← adds ((place, .ofVars [⟨_, v⟩]) :: env) x
      return adds.map fun add => inside (.loop v (.int n)) (at_ (.var v []) add)
    | _, .oneHot i x => return (← adds env x).map (at_ (← numberOf env i))
    | _, .add x y => return (← adds env x) ++ (← adds env y)
    | _, .sum place count x => do
      let count ← numberOf env count
      let bound := match count with
        | .call _ (.turns most) _ => most
        | count => (count.int?.map (·.toNat)).getD (2 ^ 31 - 1)
      let v ← newVar .i32 (bound := some bound) (isWhole := count.int?.isSome)
      return (← adds ((place, .ofVars [⟨_, v⟩]) :: env) x).map (inside (.loop v count))
    | t, x => do
      if !t.hasArray then return ← whole t (← valueOf env x)
      match t, x with
      | .pair s _, .pair x y =>
        let after (add : Add) : Add := { add with puts := add.puts.map fun put =>
          { put with values := put.values.map fun (i, x) => (i + s.leaves.length, x) } }
        return (← adds env x) ++ (← adds env y).map after
      | _, .choose mask x y => do
        let mask ← numberOf env mask
        return (← adds env x).map (inside (.only mask)) ++
          (← adds env y).map (inside (.only (.isSame mask (.int 0))))
      | t, .get (n := n) xs i => do
        if let .array _ place x := xs then
          if let some slot := placeIn env n i then return ← adds ((place, slot) :: env) x
        whole t (← valueOf env (.get xs i))
      | t, x => whole t (← valueOf env x)

  /-- The function of a loop, and what it is called with. -/
  private partial def loopOf {p s : Ty} (env : Env) (made : Term p) (loop : Term.Loop s)
    : LowerM (Nat × List AnyFormula) := do
    let key := keyOf env made
    if let some known := (← get).loops[key]? then return known
    let count ← numberOf env loop.count
    let turn ← newVar .i32 (bound := some loop.most)
      (isWhole := loop.done.isZero && count.int? == some loop.most)
    let vars : List AnyVar ← s.leaves.mapM fun { dtype, dims, .. } =>
      return ⟨dtype, ← newVar dtype dims⟩
    let inner := (loop.turn, .ofVars [⟨_, turn⟩]) :: (loop.state, .ofVars vars) :: env
    let stateOf (env : Env) (x : Term s) : LowerM (List Contents) := do
      let adds ← adds env x
      s.groups.mapM fun (dims, members) => contentsOf dims (s.typesOf members) (addsOf members adds)
    let done ← numberOf inner loop.done
    let (starts, nexts) := (← stateOf env loop.start, ← stateOf inner loop.next)
    let state := (s.groups.zip (starts.zip nexts)).map fun ((_, members), start, next) =>
      { vars := members.filterMap (vars[·]?), start, next : Group }
    let known ← (Function.loop [] loop.most turn count done state).close
    modify fun all => { all with loops := all.loops.insert key known }
    pure known

  /-- The last state of a loop, whose numbers are in tables, so that they can be kept. -/
  private partial def lastOf {p s : Ty} (env : Env) (made : Term p) (loop : Term.Loop s)
    : LowerM Reading := do
    let (function, args) ← loopOf env made loop
    let order := s.groups.flatMap (·.2)
    let groups ← s.groups.mapM fun (dims, members) => do
      let places ← dims.mapM fun n => newVar .i32 (bound := some n) (isWhole := true)
      let args := args ++ places.map fun v => (⟨_, .var v []⟩ : AnyFormula)
      let types := s.typesOf members
      let values := (members.zip types).map fun (i, d) =>
        (⟨d, .call function (.last ((order.idxOf? i).getD 0)) args⟩ : AnyFormula)
      return (members, ← tableOf dims { places, own := values })
    pure (.ofGroups groups)
end

--
-- Programs
--

/-- A program as functions, and those that give its results: a list for each component of these. -/
structure Lowered where
  functions : Array Function
  results : List (Ty × List Nat)

/--
`x` as functions. Its only variable is `name`, which is what the program is given, of type `input`.
-/
def _root_.Glean.Term.lowered {t : Ty} (x : Term t) (name : Nat) (input : Ty) : Lowered :=
  let all := x.components.foldr (init := (⟨.unit⟩ : AnyTerm)) fun ⟨x⟩ ⟨rest⟩ => ⟨.pair x rest⟩
  let (all, terms) := Terms.of all.term
  let none : Std.HashSet AnyTerm × Std.HashSet AnyTerm := ({}, {})
  let (shared, _) := terms.all.foldl (init := none) fun known ⟨x⟩ =>
    x.parts.foldl (init := known) fun (shared, seen) (_, part) =>
      if seen.contains part then (shared.insert part, seen) else (shared, seen.insert part)
  let make : LowerM (List (Ty × List Nat)) := do
    let parts := input.components.zipIdx
    let (groups, _) ← parts.foldlM (init := ([], 0)) fun (known, first) (t, component) => do
      let groups ← t.groups.mapM fun (dims, members) => do
        let types := t.typesOf members
        let (function, _) ← (Function.given component dims types members).close
        let call (places : List (Formula .i32)) := types.zipIdx.map fun (d, i) =>
          (⟨d, .call function (.value i) (places.map (⟨_, ·⟩))⟩ : AnyFormula)
        return (members.map (first + ·), call)
      return (known ++ groups, first + t.leaves.length)
    let env : Env := [(name, { ids := [], reading := .ofGroups groups })]
    (listed all).mapM fun { t, term := x } => do
      let adds ← added env x
      let tables ← t.groups.mapM fun (dims, members) => do
        let contents ← contentsOf dims (t.typesOf members) (addsOf members adds)
        return (← (Function.table [] dims contents).close).1
      return ((t, tables) : Ty × List Nat)
  let ((results, _), made) := ((make.run shared).run {}).run {}
  { functions := made.all, results }
where
  listed : {t : Ty} → Term t → List AnyTerm
    | _, .pair x rest => ⟨x⟩ :: listed rest
    | _, _ => []

end Glean.Lower
