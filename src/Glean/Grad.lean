import Std.Data.TreeMap
import Glean.Terms
import Glean.Value

namespace Glean

/-!
# Gradients

How fast does a number change with each value on the way to it? That is the *slope* of the value: a
value of the same type, with a number for each number in it. Start with the number itself, whose
slope is 1. Each rule says what the slope of a term gives those that it is made of, and a term that
is used more than once gets the sum.

For numbers this is calculus. For the pieces of a program, each rule is another piece:

| Term           | What its slope `g` gives                                                    |
|----------------|-----------------------------------------------------------------------------|
| `for i => e`   | at each `i`, `g[i]` to `e`, and so to all that is outside of the `for` a sum |
| `sum` of `e`   | the same with `g` at each place                                             |
| `x[i]`         | `oneHot i g` to `x`                                                         |
| `oneHot i e`   | `g[i]` to `e`                                                               |

A loop makes each state of the one before. So its slopes come from the last one, and go back: that
of a state is what the slope of the next one gives it. That is a loop again, which takes the turns
in the other order, and reads the state at each. What a turn gives to what is outside of the loop is
a sum over these turns.

Every rule answers in the pieces of a program, so a gradient is one, and has gradients of its own.
-/

--
-- Slopes
--

/-- The slopes of some terms, by the number of each. -/
private abbrev Slopes := Std.TreeMap Nat AnyTerm

private def Slopes.add (slopes : Slopes) : Nat × AnyTerm → Slopes
  | (number, ⟨x⟩) => slopes.alter number fun
    | some known => some ⟨(known.as _).plus x⟩
    | none => some ⟨x⟩

/-- `slopes` with `value` in place of the variable `name`, in all of them at once. -/
private def Slopes.replace {t : Ty} (slopes : Slopes) (name : Nat) (value : Term t) : Slopes :=
  .ofList (slopes.keys.zip (unpacked ((packed slopes.values).term.replace name value)))
where
  packed : List AnyTerm → AnyTerm
    | [] => ⟨.unit⟩
    | ⟨x⟩ :: rest => ⟨.pair x (packed rest).term⟩
  unpacked : {t : Ty} → Term t → List AnyTerm
    | .pair _ _, x => ⟨x.first⟩ :: unpacked x.second
    | _, _ => []

/-- What slopes are asked for. -/
private structure Asked where
  terms : Terms
  /-- The variables that they are for, as the bits of a number. -/
  wanted : Nat
  /-- No variable has a greater number where the slopes are. -/
  above : Nat

private def Asked.wants (asked : Asked) {t : Ty} (x : Term t) : Bool :=
  x.free &&& asked.wanted != 0

private def Asked.with (asked : Asked) (name : Nat) (isWanted : Bool) : Asked :=
  let others := unbound name asked.wanted
  { asked with wanted := if isWanted then others ||| 1 <<< name else others }

/-- `slope` for `x`, if one is asked for of what `x` is made of. -/
private def Asked.to (asked : Asked) {t : Ty} (x slope : Term t) : List (Nat × AnyTerm) :=
  if asked.wants x then [(asked.terms.number x, ⟨slope⟩)] else []

/-- The slope of the variable `name`, a `t`, among `slopes`, and the others. -/
private def Asked.split (asked : Asked) (name : Nat) (t : Ty) (slopes : Slopes)
  : Term t × Slopes :=
  let isVariable (number : Nat) : Bool := asked.terms.all[number]?.any fun ⟨x⟩ =>
    x matches .var .. && x.uses name
  let (own, others) := slopes.toList.partition (isVariable ·.1)
  (own.head?.elim (.zero t) (·.2.as t), .ofList others)

--
-- Slopes of numbers
--

-- An integer has no slope: it does not change a little.

private def ofUnary {a d : DType} (f : Unary a d) (x : Num a) (slope : Num d) : Option (Num a) :=
  match a, d, f with
  | .f32, _, .neg => some (-slope)
  | _, _, .exp => some (slope * Numbers.exp x)
  | _, _, .log => some (slope / x)
  | _, _, .sqrt => some (slope / (Numbers.sqrt x + Numbers.sqrt x))
  | _, _, .neg | _, _, .convert .. => none

private def ofBinary {a d : DType} (f : Binary a d) (x y : Num a) (slope : Num d)
  : Option (Num a × Num a) :=
  match a, d, f with
  | .f32, _, .add => some (slope, slope)
  | .f32, _, .sub => some (slope, -slope)
  | .f32, _, .mul => some (slope * y, slope * x)
  | .f32, _, .div => some (slope / y, slope * -(x / y) / y)
  | _, _, _ => none

--
-- Slopes of arrays
--

/--
What `plus` makes of `f` of each array that is added in `slope`. A sum that is in others twice is
gone through once.
-/
private def ofAdded {α : Type} {n : Nat} {t : Ty} (plus : α → α → α) (f : Term (.array n t) → α)
    (slope : Term (.array n t))
  : α :=
  ((go slope).run {}).1
where
  go (x : Term (.array n t)) : StateM (Std.HashMap AnyTerm α) α := do
    if let some known := (← get)[AnyTerm.mk x]? then return known
    let made ← match x with
      | .add x y => pure (plus (← go x) (← go y))
      | x => pure (f x)
    modify (·.insert ⟨x⟩ made)
    pure made

/-- The element of an array of slopes at the place that the variable `place` stands for. -/
private def element {n : Nat} {t : Ty} (place : Nat) : Term (.array n t) → Term t :=
  ofAdded .plus fun
    | .array _ other x => if other == place then x else .get (.array n other x) (.var place _)
    | x => .get x (.var place _)

/-- What `slope` gives the state of a loop at `last`, and what it gives those before that. -/
private def atLast {n : Nat} {t : Ty} (isLast : Num .i32 → Bool) (last : Num .i32)
  : Term (.array n t) → Term t × Term (.array n t) :=
  ofAdded (fun (x, x') (y, y') => (x.plus y, x'.plus y')) fun
    | .oneHot i x =>
      if isLast i then (x, .zero _) else (.get (.oneHot (n := n) i x) last, .oneHot i x)
    | x => if x.isZero then (.zero _, x) else (.get x last, x)

--
-- What a slope gives
--

mutual
  /--
  What `slopes` come to for the terms that are no function of the variables in `inside`, and for
  these variables themselves.
  -/
  private partial def back (asked : Asked) (inside : Nat) (slopes : Slopes) (done : Slopes := {})
    : Slopes :=
    match slopes.maxEntry? with
    | none => done
    | some (number, slope) =>
      let rest := slopes.erase number
      let ⟨x⟩ := asked.terms.all[number]!
      if x.free &&& inside == 0 || x matches .var .. then
        back asked inside rest (done.insert number slope)
      else back asked inside ((give asked x (slope.as _)).foldl Slopes.add rest) done

  /-- What the slope of `x` gives the terms that it is made of. -/
  private partial def give (asked : Asked) {t : Ty} (x slope : Term t) : List (Nat × AnyTerm) :=
    match x, slope with
    | .var .., _ | .lit _, _ | .unit, _ => []
    | .one f x, slope => (ofUnary f x slope).elim [] (asked.to x)
    | .two f x y, slope => match ofBinary f x y slope with
      | some (forX, forY) => asked.to x forX ++ asked.to y forY
      | none => []
    | .pair x y, slope => asked.to x slope.first ++ asked.to y slope.second
    | .fst x, slope => asked.to x (.pair slope (.zero _))
    | .snd x, slope => asked.to x (.pair (.zero _) slope)
    | .choose mask x y, slope =>
      asked.to x (.choose mask slope (.zero _)) ++ asked.to y (.choose mask (.zero _) slope)
    | .array n place x, slope => ofPlaces asked place (.int n) x (element place slope)
    | .sum place count x, slope => ofPlaces asked place count x slope
    | .get xs i, slope => asked.to xs (.oneHot i slope)
    | .oneHot i x, slope => asked.to x (.get slope i)
    | .add x y, slope => asked.to x slope ++ asked.to y slope
    | .loop most count start turn state done next, slope =>
      ofLoop asked (AnyTerm.mk x |>.as _)
        { most, count, start, turn, state, done, next } slope.second

  /-- What `slope`, of `x` at each `place` below `count`, gives what is outside. -/
  private partial def ofPlaces (asked : Asked) {t : Ty} (place : Nat) (count : Num .i32)
      (x slope : Term t)
    : List (Nat × AnyTerm) :=
    let asked := asked.with place false
    (back asked (1 <<< place) (.ofList (asked.to x slope))).toList.map
      fun (number, ⟨x⟩) => (number, ⟨.sum place count x⟩)

  /-- What `slope`, of the states of `forth`, which is the loop `made`, gives what is outside. -/
  private partial def ofLoop (asked : Asked) {s : Ty} {n : Nat}
      (forth : Term (.pair (.num .i32) (.array n s))) (made : Term.Loop s)
      (slope : Term (.array n s))
    : List (Nat × AnyTerm) :=
    let { most, start, turn, state, next, .. } := made
    let turns : Num .i32 := .fst forth
    let (last, others) := atLast (·.turnsOf? == some ⟨forth⟩) turns slope
    -- Turn `j` of the way back is turn `k` of the loop.
    let (j, behind) := (asked.above + 1, asked.above + 2)
    let k : Num .i32 := turns - .int 1 - .var j _
    let within := { asked.with turn false with above := asked.above + 2 }
    let within := within.with state (asked.wants start || (within.with state false).wants next)
    let slopes : Slopes := .ofList (within.to next (.var behind s))
    let slopes := back within (1 <<< turn ||| 1 <<< state) slopes
    let slopes := (slopes.replace state (.get (.snd forth) k)).replace turn k
    let (front, slopes) := asked.split state s slopes
    let front := front.plus (if others.isZero then .zero s else .get others k)
    let way := Term.loop most turns last j behind (.int 0) front
    let slopes := slopes.replace behind (.get (.snd way) (.var j _))
    asked.to start (.get (.snd way) (.fst way)) ++
      slopes.toList.map fun (number, ⟨x⟩) => (number, ⟨.sum j (.fst way) x⟩)
end

--
-- Gradients
--

/-- What `slope`, of `f x`, gives `x`. -/
def pull {α β : Type} [Value α] [Value β] (f : α → β) (x : α) (slope : β) : α :=
  let name := max (Value.term (f x)).names (Value.term slope).names + 1
  let (y, terms) := Terms.of (Value.term (f (Value.ofTerm (.var name (Value.ty α)))))
  let asked : Asked := { terms, wanted := 1 <<< name, above := y.names }
  let slopes := back asked (1 <<< name) (.ofList (asked.to y (Value.term slope)))
  let (own, _) := asked.split name _ slopes
  Value.ofTerm (own.replace name (Value.term x))

/-- How fast `f` changes with each number of `x`. -/
def grad {α : Type} [Value α] (f : α → f32) (x : α) : α :=
  pull f x 1

end Glean
