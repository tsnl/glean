import Glean.Core

namespace Glean.Lower

/-!
# Formulas

A number of a program, without the loops, arrays and pairs of that: a formula of the places that it
is for. What takes a loop to know is a call of a function, by its number, at some places.
`Functions` says what those are.

A formula binds no variables. So nothing in it means something else where the formula is put, and to
put a formula in place of a variable is to write it there.
-/

/--
What stands for a number: a place of an array, a turn of a loop, or a part of its state. No two
loops have the same variable, and all that is known of one is in it.
-/
structure Var (d : DType) where
  id : Nat
  /-- The sizes of an array in a thread's memory that it stands for. A number has none. -/
  dims : List Nat := []
  /-- What it is below, if it is a place or a turn. -/
  bound : Option Nat := none
  /-- Whether it takes every value from 0 on below that, whatever the data says. -/
  isWhole : Bool := false
deriving BEq, Repr

/-- One of the numbers that a function gives. -/
inductive Part where
  /-- Of a table, a number of an element. -/
  | value (number : Nat)
  /-- Of a loop, how many turns it takes: no more than `most`. -/
  | turns (most : Nat)
  /-- Of a loop, a number of the last state. -/
  | last (number : Nat)
  /-- Of a loop, a number of the state before a turn, which is an argument after all others. -/
  | state (number : Nat)
deriving BEq, Hashable, Repr

/-- The least and the greatest that a number can be, if that is known: of an `i32`, and no other. -/
abbrev Range := Option (Int × Int)

def Range.ofLit : {d : DType} → d.Host → Range
  | .i32, value => some (Int32.toInt value, Int32.toInt value)
  | .f32, _ | .u32, _ => none

/--
What is known of `f x y` from what is known of these. An `i32` that gets past one end goes on from
the other, so nothing is known of what may do so.
-/
def Range.of {a d : DType} : Binary a d → (x y : Range) → Range
  | .lt, _, _ => some (0, 1)
  | .add, some (low, high), some (low', high') => within (low + low') (high + high')
  | .sub, some (low, high), some (low', high') => within (low - high') (high - low')
  | .mul, some (low, high), some (low', high') =>
    let products := [low * high', high * low', high * high']
    within (products.foldl min (low * low')) (products.foldl max (low * low'))
  | .div, some (low, high), some (low', high') =>
    if 0 ≤ low && 0 < low' then some (low / high', high / low') else none
  | _, _, _ => none
where
  within (low high : Int) : Range :=
    if -2 ^ 31 ≤ low && high < 2 ^ 31 then some (low, high) else none

def Range.ofCall : Part → Range
  | .turns most => some (0, most)
  | _ => none

inductive Formula : DType → Type where
  | lit {d : DType} (value : d.Host) : Formula d
  /-- A number, or that at some places of an array. Without the places it is all of the array. -/
  | var {d : DType} (v : Var d) (places : List (Formula .i32)) : Formula d
  | one {a d : DType} (f : Unary a d) (x : Formula a) : Formula d
  | two {a d : DType} (f : Binary a d) (x y : Formula a) : Formula d
  /-- `x` if `mask` is not 0, and `y` if it is. -/
  | choose {d : DType} (mask : Formula .i32) (x y : Formula d) : Formula d
  | call {d : DType} (function : Nat) (part : Part) (args : List ((d : DType) × Formula d))
    : Formula d
with
  /-- The least and the greatest that it can be, whatever the data says. -/
  @[computed_field] range : (d : DType) → Formula d → Range
    | _, .lit value => .ofLit value
    | _, .var v _ => v.bound.map fun bound => (0, bound - 1)
    | _, .call _ part _ => .ofCall part
    | _, .two f x y => .of f (range _ x) (range _ y)
    | _, .choose _ x y => do
      let (low, high) ← range _ x
      let (low', high') ← range _ y
      return (min low low', max high high')
    | _, .one _ _ => none

/-- A number that a program is made of, or an argument of a call. -/
abbrev AnyFormula := (d : DType) × Formula d
abbrev AnyVar := (d : DType) × Var d

instance {d : DType} : Inhabited (Formula d) := ⟨.lit (DType.ofFloat 0)⟩
instance : Inhabited AnyFormula := ⟨⟨.i32, default⟩⟩

-- Two formulas are the same if they are one in memory: to compare all that is in them can take too
-- long. A table by formulas has them, so nothing else can come to be where one of them was.
instance {d : DType} : BEq (Formula d) := ⟨fun x y => address x == address y⟩
instance : BEq AnyFormula := ⟨fun x y => address x.2 == address y.2⟩
instance : Hashable AnyFormula := ⟨fun x => hash (address x.2)⟩

namespace Formula

variable {d : DType}

def int (value : Int) : Formula .i32 := .lit (d := .i32) (Int32.ofInt value)

def int? : Formula .i32 → Option Int
  | .lit (d := .i32) value => some value.toInt
  | _ => none

def isZero : Formula d → Bool
  | .lit value => DType.toFloat value == 0
  | _ => false

private def isOne : Formula d → Bool
  | .lit value => DType.toFloat value == 1
  | _ => false

/-- Whether `x` is less than `y`, if that is so whatever the data says. -/
private def isBelow? (x y : Formula d) : Option Bool := do
  let (low, high) ← x.range
  let (low', high') ← y.range
  if high < low' then some true else if high' ≤ low then some false else none

private def onInts : Binary .i32 .i32 → Int32 → Int32 → Int32
  | .add, x, y => x + y
  | .sub, x, y => x - y
  | .mul, x, y => x * y
  | .div, x, y => if y == 0 then x else x / y
  | .lt, x, y => if x < y then 1 else 0

/-- `f x y`, or something simpler that is always the same. -/
def mk₂ : {a d : DType} → Binary a d → (x y : Formula a) → Formula d
  | .i32, .i32, f, .lit x, .lit y => .lit (d := .i32) (onInts f x y)
  | _, _, .add, x, y => if x.isZero then y else if y.isZero then x else .two .add x y
  | _, _, .sub, x, y => if y.isZero then x else .two .sub x y
  | _, _, .mul, x, y => if isOne x then y else if isOne y then x else .two .mul x y
  | _, _, .div, x, y => if isOne y then x else .two .div x y
  | _, _, .lt, x, y => ((isBelow? x y).map fun isBelow => int isBelow.toNat).getD (.two .lt x y)

/-- `x` if `mask` is not 0, and `y` if it is. -/
def mkChoose (mask : Formula .i32) (x y : Formula d) : Formula d :=
  match mask.int? with
  | some mask => if mask == 0 then y else x
  | none => if x == y || x.isZero && y.isZero then x else .choose mask x y

instance : Numbers Formula := ⟨.lit, .one, mk₂, mkChoose⟩

/-- `x` if `mask` is not 0, and 0 if it is. -/
def only (mask : Formula .i32) (x : Formula d) : Formula d :=
  mkChoose mask x (.lit (DType.ofFloat 0))

/-- Whether both of two masks are not 0. -/
def both (x y : Formula .i32) : Formula .i32 := mk₂ .mul x y

/-- Whether there is a place `i` among `count`. -/
def isPlace (i count : Formula .i32) : Formula .i32 :=
  both (mk₂ .lt (int (-1)) i) (mk₂ .lt i count)

/-- Whether `i` and `j` are the same. -/
def isSame (i j : Formula .i32) : Formula .i32 :=
  if i == j then int 1 else
  mk₂ .lt (mk₂ .add (mk₂ .lt i j) (mk₂ .lt j i)) (int 1)

--
-- Going through formulas
--

/-- `x`, made again of what `f` makes of its parts. -/
def mapM {M : Type → Type} [Monad M] (f : {d : DType} → Formula d → M (Formula d))
  : {d : DType} → Formula d → M (Formula d)
  | _, .lit value => pure (.lit value)
  | _, .var v places => return .var v (← places.mapM f)
  | _, .one g x => return .one g (← f x)
  | _, .two g x y => return mk₂ g (← f x) (← f y)
  | _, .choose mask x y => return mkChoose (← f mask) (← f x) (← f y)
  | _, .call function part args =>
    return .call function part (← args.mapM fun ⟨d, x⟩ => return ⟨d, ← f x⟩)

def parts : Formula d → List AnyFormula
  | .lit _ => []
  | .var _ places => places.map (⟨_, ·⟩)
  | .one _ x => [⟨_, x⟩]
  | .two _ x y => [⟨_, x⟩, ⟨_, y⟩]
  | .choose mask x y => [⟨_, mask⟩, ⟨_, x⟩, ⟨_, y⟩]
  | .call _ _ args => args

end Formula

/-- What stands in place of some variables. -/
abbrev Meaning := List (Nat × AnyFormula)

partial def Meaning.putIn (meaning : Meaning) {d : DType} (x : Formula d)
  : StateM (Std.HashMap AnyFormula AnyFormula) (Formula d) := do
  if let some ⟨d', known⟩ := (← get)[(⟨d, x⟩ : AnyFormula)]? then
    if same : d' = d then return same ▸ known
  let made : Formula d ← match x with
    | .var v places => do
      let places ← places.mapM meaning.putIn
      match meaning.lookup v.id with
      | some ⟨d', new⟩ =>
        if same : d' = d then
          -- An array is only ever called by another name.
          match (same ▸ new : Formula d) with
          | .var v' [] => pure (.var v' places)
          | new => pure new
        else panic! "formula: a variable stands for a number of another type"
      | none => pure (.var v places)
    | x => x.mapM meaning.putIn
  modify fun known => known.insert ⟨d, x⟩ (⟨d, made⟩ : AnyFormula)
  pure made

/-- `xs` with what `meaning` says in place of its variables. -/
def Meaning.putInAll (meaning : Meaning) (xs : List AnyFormula) : List AnyFormula :=
  let put : StateM (Std.HashMap AnyFormula AnyFormula) (List AnyFormula) :=
    xs.mapM fun ⟨d, x⟩ => return ⟨d, ← meaning.putIn x⟩
  if meaning.isEmpty then xs else (put.run {}).1

def Meaning.put (meaning : Meaning) {d : DType} (x : Formula d) : Formula d :=
  if meaning.isEmpty then x else ((meaning.putIn x).run {}).1

private partial def varsIn {d : DType} (x : Formula d)
  : StateM (Std.HashSet AnyFormula × Std.HashSet Nat × Array AnyVar) Unit := do
  if (← get).1.contains ⟨d, x⟩ then return
  modify fun (seen, known, vars) => (seen.insert ⟨d, x⟩, known, vars)
  if let .var v _ := x then
    unless (← get).2.1.contains v.id do
      modify fun (seen, known, vars) => (seen, known.insert v.id, vars.push ⟨_, v⟩)
  x.parts.forM fun ⟨_, part⟩ => varsIn part

/-- The variables that `xs` are formulas of, in the order in which they come up. -/
def varsOf (xs : List AnyFormula) : List AnyVar :=
  ((xs.forM fun ⟨_, x⟩ => varsIn x).run ({}, {}, #[])).2.2.2.toList

def Formula.uses {d : DType} (x : Formula d) (id : Nat) : Bool :=
  (varsOf [⟨d, x⟩]).any (·.2.id == id)

--
-- One law
--

/-- What `v` is where `i` is `place`, if `i` is `v` and other numbers, added. -/
partial def solve (v : Var .i32) (i place : Formula .i32) : Option (Formula .i32) :=
  let go (inside outside place : Formula .i32) : Option (Formula .i32) :=
    if outside.uses v.id then none else solve v inside place
  match i with
  | .var other _ => if other.id == v.id then some place else none
  | .two .add x y => go x y (place - y) <|> go y x (place - x)
  | .two .sub x y => go x y (place + y) <|> go y x (x - place)
  | _ => none

end Glean.Lower
