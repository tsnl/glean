import Glean.Numbers
import Std.Data.HashMap
import Lean.Util.ShareCommon

namespace Glean

/-!
# What one element is

A program computes values from values. A value is a number, some values together, or an array of
values of one type. Nothing changes a value, and a program does not say where one is kept, or which
thread computes it.

An algorithm on arrays is mostly a formula for one element, and something that says for which. So
that is how programs are written here, in five pieces:

| Piece        | What it is                                                              |
|--------------|-------------------------------------------------------------------------|
| `for i => e` | the array whose element at each `i` is `e`                              |
| `x[i]`       | the element of `x` at `i`                                               |
| `sum`        | the values of a list added up, in whatever order                        |
| `oneHot i e` | the array that has `e` at `i`, and 0 at all other places                |
| `loop`       | the states that something goes through, each made of the one before it  |

All else is Lean's: functions, structures, and names for what is used twice.

## Lists

A list is how many there are, and a formula for each. The number may be one that the program
computes, so a list is as long as the data says. It is not an array. Nobody has all of it at once,
and there is no place that it would have to fit in.

## Two pairs

`for` makes a value for each `i`, and `sum` makes one of all of them. `x[i]` takes one element out
of an array, and `oneHot i e` puts one into an array of zeros. In each pair, one is the other the
other way around. That is what gradients are made of: where a program reads, its gradient puts, and
where it makes many of one, its gradient makes one of many.

`sum` adds whatever there is: numbers, some values each to each, and arrays element by element. With
`oneHot` it says where values go. A histogram is `sum for p => oneHot (cellOf p) 1`: each point is
an array with a single 1, and these add up. No device would make those arrays. It adds 1 at a place,
once for each point.

## What has an order

A sum can be added up from any end, by many at once. What cannot is a `loop`: a state, and what the
next one is. It goes on for as many turns as a number says, or until the state itself says that it
is done. It gives all the states that it went through. The last one is one of them, and what a
program wants of each turn is a sum over them.
-/

--
-- Types
--

/-- The type of a value: a number, nothing, two values, or an array of `n`. -/
inductive Ty where
  | num (d : DType)
  | unit
  | pair (s t : Ty)
  | array (n : Nat) (t : Ty)
deriving DecidableEq, Repr

/-- How many words a value takes, one after another. -/
def Ty.words : Ty → Nat
  | .num _ => 1
  | .unit => 0
  | .pair s t => s.words + t.words
  | .array n t => n * t.words

def Ty.hasArray : Ty → Bool
  | .num _ | .unit => false
  | .pair s t => s.hasArray || t.hasArray
  | .array .. => true

--
-- Terms
--

/-- Where `x` is in memory. -/
@[implemented_by ptrAddrUnsafe]
opaque address.{u} {α : Type u} (x : @& α) : USize

/-- Some variables, as the bits of a number, without the variable `name`. -/
def unbound (name names : Nat) : Nat :=
  if names.testBit name then names - 1 <<< name else names

/--
A value as what it is computed from. What a piece does for each element or turn is a term too, in
which variables stand for the element's place, or the turn and the state. A variable is a number.
-/
inductive Term : Ty → Type where
  | var (name : Nat) (t : Ty) : Term t
  | lit {d : DType} (value : d.Host) : Term (.num d)
  | one {a d : DType} (f : ScalarFn [a] d) (x : Term (.num a)) : Term (.num d)
  | two {a b d : DType} (f : ScalarFn [a, b] d) (x : Term (.num a)) (y : Term (.num b))
    : Term (.num d)
  | unit : Term .unit
  | pair {s t : Ty} (x : Term s) (y : Term t) : Term (.pair s t)
  | fst {s t : Ty} (x : Term (.pair s t)) : Term s
  | snd {s t : Ty} (x : Term (.pair s t)) : Term t
  /-- `x` if `mask` is not 0, and `y` if it is. -/
  | choose {t : Ty} (mask : Term (.num .i32)) (x y : Term t) : Term t
  /-- The array of `x` at each `place`, from 0 on and below `n`. -/
  | array {t : Ty} (n place : Nat) (x : Term t) : Term (.array n t)
  /-- The element of `xs` at `i`, or 0 where there is none. -/
  | get {n : Nat} {t : Ty} (xs : Term (.array n t)) (i : Term (.num .i32)) : Term t
  /-- `x` at `i`, if there is such a place, and 0 at all others. -/
  | oneHot {n : Nat} {t : Ty} (i : Term (.num .i32)) (x : Term t) : Term (.array n t)
  /-- Two arrays, added element by element. -/
  | add {n : Nat} {t : Ty} (x y : Term (.array n t)) : Term (.array n t)
  /-- The sum of `x` at each `place`, from 0 on and below `count`. -/
  | sum {t : Ty} (place : Nat) (count : Term (.num .i32)) (x : Term t) : Term t
  /--
  A loop from `start` on, whose `next` state is a function of the `turn`, from 0 on, and of the
  `state` before it. It stops after `count` turns, or before a turn whose `done` is not 0, or after
  `most` turns. It gives how many turns it took, and the states: the one before each turn, and at
  that number the last. There are zeros after that.
  -/
  | loop {s : Ty} (most : Nat) (count : Term (.num .i32)) (start : Term s) (turn state : Nat)
      (done : Term (.num .i32)) (next : Term s)
    : Term (.pair (.num .i32) (.array (most + 1) s))
with
  /-- The greatest number that a variable in it has. -/
  @[computed_field] names : (t : Ty) → Term t → Nat
    | _, .var name _ => name
    | _, .lit _ | _, .unit => 0
    | _, .one _ x | _, .fst x | _, .snd x => names _ x
    | _, .two _ x y => max (names _ x) (names _ y)
    | _, .pair x y => max (names _ x) (names _ y)
    | _, .choose mask x y => max (names _ mask) (max (names _ x) (names _ y))
    | _, .array _ place x => max place (names _ x)
    | _, .get xs i => max (names _ xs) (names _ i)
    | _, .oneHot i x => max (names _ i) (names _ x)
    | _, .add x y => max (names _ x) (names _ y)
    | _, .sum place count x => max place (max (names _ count) (names _ x))
    | _, .loop _ count start turn state done next =>
      max (max turn state)
        (max (max (names _ count) (names _ start)) (max (names _ done) (names _ next)))
  /-- The variables that it is a function of, as the bits of a number. -/
  @[computed_field] free : (t : Ty) → Term t → Nat
    | _, .var name _ => 1 <<< name
    | _, .lit _ | _, .unit => 0
    | _, .one _ x | _, .fst x | _, .snd x => free _ x
    | _, .two _ x y => free _ x ||| free _ y
    | _, .pair x y => free _ x ||| free _ y
    | _, .choose mask x y => free _ mask ||| free _ x ||| free _ y
    | _, .array _ place x => unbound place (free _ x)
    | _, .get xs i => free _ xs ||| free _ i
    | _, .oneHot i x => free _ i ||| free _ x
    | _, .add x y => free _ x ||| free _ y
    | _, .sum place count x => free _ count ||| unbound place (free _ x)
    | _, .loop _ count start turn state done next =>
      free _ count ||| free _ start ||| unbound turn (unbound state (free _ done ||| free _ next))

/-- The numbers of a program, for which there is the arithmetic of `Numbers`. -/
abbrev Num (d : DType) : Type := Term (.num d)

private def Num.apply : {args : List DType} → {d : DType} → ScalarFn args d → HList Num args → Num d
  | _, _, .const value, _ => .lit value
  | _, _, .select, .cons mask (.cons x (.cons y .nil)) => .choose mask x y
  | [_], _, f, .cons x .nil => .one f x
  | [_, _], _, f, .cons x (.cons y .nil) => .two f x y

instance : Numbers Num := ⟨Num.apply⟩

-- The same for numbers that Lean knows to be such only by the type of their term.
section

variable {d : DType}

instance : Neg (Term (.num d)) := inferInstanceAs (Neg (Num d))
instance : Add (Term (.num d)) := inferInstanceAs (Add (Num d))
instance : Sub (Term (.num d)) := inferInstanceAs (Sub (Num d))
instance : Mul (Term (.num d)) := inferInstanceAs (Mul (Num d))
instance : Div (Term (.num d)) := inferInstanceAs (Div (Num d))

end

/-- An `i32` that Lean knows. -/
def Term.int (value : Nat) : Num .i32 :=
  .lit (d := .i32) value.toInt32

/-- An `f32` that Lean knows. -/
def Term.float (value : Float) : Num .f32 :=
  .lit (d := .f32) value.toFloat32

/--
A term of whatever type. It is the same as another if both are one in memory, as equal terms are
after `Terms.of`. A table by terms has them, so nothing else can come to be where one of them was.
-/
structure AnyTerm where
  {t : Ty}
  term : Term t

instance : BEq AnyTerm := ⟨fun x y => address x.term == address y.term⟩
instance : Hashable AnyTerm := ⟨fun x => hash (address x.term)⟩

namespace Term

variable {s t : Ty}

/-- Whether it is a function of the variable `name`. -/
def uses (x : Term t) (name : Nat) : Bool :=
  x.free.testBit name

/-- What a loop is made of, whose states are values of type `s`. -/
structure Loop (s : Ty) where
  most : Nat
  count : Num .i32
  start : Term s
  turn : Nat
  state : Nat
  done : Num .i32
  next : Term s

/-- `x` as a loop, if it is one. -/
def loop? : {t : Ty} → Term t → Option ((s : Ty) × Loop s)
  | _, .loop (s := s) most count start turn state done next =>
    some ⟨s, { most, count, start, turn, state, done, next }⟩
  | _, _ => none

/-- The loop that `count` is the number of turns of. -/
def turnsOf? (count : Num .i32) : Option AnyTerm :=
  match count with
  | .fst made => if made matches .loop .. then some ⟨made⟩ else none
  | _ => none

--
-- Parts of terms
--

/--
`x` with `f` of each term that it is made of, and of the variables that stand for something there.
-/
def mapM {M : Type → Type} [Monad M] (f : {s : Ty} → (bound : List Nat) → Term s → M (Term s))
  : Term t → M (Term t)
  | .var name t => pure (.var name t)
  | .lit value => pure (.lit value)
  | .one g x => return .one g (← f [] x)
  | .two g x y => return .two g (← f [] x) (← f [] y)
  | .unit => pure .unit
  | .pair x y => return .pair (← f [] x) (← f [] y)
  | .fst x => return .fst (← f [] x)
  | .snd x => return .snd (← f [] x)
  | .choose mask x y => return .choose (← f [] mask) (← f [] x) (← f [] y)
  | .array n place x => return .array n place (← f [place] x)
  | .get xs i => return .get (← f [] xs) (← f [] i)
  | .oneHot i x => return .oneHot (← f [] i) (← f [] x)
  | .add x y => return .add (← f [] x) (← f [] y)
  | .sum place count x => return .sum place (← f [] count) (← f [place] x)
  | .loop most count start turn state done next =>
    return .loop most (← f [] count) (← f [] start) turn state (← f [turn, state] done)
      (← f [turn, state] next)

end Term

instance {t : Ty} : Inhabited (Term t) := ⟨.var 0 t⟩
instance : Inhabited AnyTerm := ⟨⟨.unit⟩⟩

def AnyTerm.as (any : AnyTerm) (t : Ty) : Term t :=
  if same : any.t = t then same ▸ any.term
  else panic! s!"term: a {repr any.t} is not a {repr t}"

namespace Term

variable {s t : Ty}

private partial def replaceIn (name : Nat) (by_ : AnyTerm) {t : Ty} (x : Term t)
  : StateM (Std.HashMap AnyTerm AnyTerm) (Term t) := do
  if !x.uses name then return x
  if x matches .var .. then return by_.as t
  if let some done := (← getThe (Std.HashMap AnyTerm AnyTerm))[AnyTerm.mk x]? then return done.as t
  let made ← x.mapM fun bound part =>
    if bound.contains name then pure part else replaceIn name by_ part
  modify (·.insert ⟨x⟩ ⟨made⟩)
  pure made

/--
`x` with `value` in place of the variable `name`. No variable inside `x` may stand for something in
one of its parts under a number that `value` is a function of.
-/
def replace (x : Term t) (name : Nat) (value : Term s) : Term t :=
  ((replaceIn name ⟨value⟩ x).run {}).1

--
-- Values of any type
--

def first : Term (.pair s t) → Term s
  | .pair x _ => x
  | x => .fst x

def second : Term (.pair s t) → Term t
  | .pair _ y => y
  | x => .snd x

def zero : (t : Ty) → Term t
  | .num _ => .lit (DType.ofFloat 0)
  | .unit => .unit
  | .pair s t => .pair (zero s) (zero t)
  | .array n t => .array n ((zero t).names + 1) (zero t)

/-- Whether it is written as 0, or as an array or a pair of zeros. -/
def isZero : {t : Ty} → Term t → Bool
  | _, .lit value => DType.toBits value == 0
  | _, .unit => true
  | _, .pair x y => x.isZero && y.isZero
  | _, .array _ _ x | _, .oneHot _ x | _, .sum _ _ x => x.isZero
  | _, _ => false

/-- `x` and `y` added: numbers, some values each to each, or arrays element by element. -/
def plus {t : Ty} (x y : Term t) : Term t :=
  if x.isZero then y else if y.isZero then x else
  match t with
  | .num _ => .two .add x y
  | .unit => .unit
  | .pair _ _ => .pair (x.first.plus y.first) (x.second.plus y.second)
  | .array _ _ => .add x y

end Term

end Glean
