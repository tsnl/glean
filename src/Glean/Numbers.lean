import Glean.Scalar

namespace Glean

/-!
Arithmetic for whatever a `ScalarFn` can be applied to: the numbers of a program, and the formulas
that the compiler makes of them. What is written with it is a formula for both.
-/

/-- One `F x` for each entry `x` of `xs`. -/
inductive HList {α : Type} (F : α → Type) : List α → Type where
  | nil : HList F []
  | cons {x : α} {xs : List α} (head : F x) (tail : HList F xs) : HList F (x :: xs)

class Numbers (T : DType → Type) where
  apply {args : List DType} {d : DType} (f : ScalarFn args d) (xs : HList T args) : T d

namespace Numbers

variable {T : DType → Type} [Numbers T] {d : DType}

private def one {a : DType} (f : ScalarFn [a] d) (x : T a) : T d :=
  apply f (.cons x .nil)

private def two {a b : DType} (f : ScalarFn [a, b] d) (x : T a) (y : T b) : T d :=
  apply f (.cons x (.cons y .nil))

def lit (value : d.Host) : T d := apply (.const value) .nil

instance {n : Nat} : OfNat (T d) n := ⟨lit (DType.numeral n)⟩
instance : NatCast (T .i32) := ⟨fun n => lit (DType.numeral n)⟩
/-- No integer is a fraction. -/
instance : OfScientific (T .f32) :=
  ⟨fun mantissa exponentSign exponent =>
    lit (d := .f32) (OfScientific.ofScientific mantissa exponentSign exponent)⟩
instance : Neg (T d) := ⟨one .neg⟩
instance : Add (T d) := ⟨two .add⟩
instance : Sub (T d) := ⟨two .sub⟩
instance : Mul (T d) := ⟨two .mul⟩
instance : Div (T d) := ⟨two .div⟩
instance : Mod (T .i32) := ⟨fun x y => x - x / y * y⟩

def exp (x : T d) : T d := one .exp x
def log (x : T d) : T d := one .log x
def sqrt (x : T d) : T d := one .sqrt x
def lt (x y : T d) : T .i32 := two .lt x y

def select (mask : T .i32) (x y : T d) : T d :=
  apply .select (.cons mask (.cons x (.cons y .nil)))

def maximum (x y : T d) : T d := select (lt x y) y x
def minimum (x y : T d) : T d := select (lt x y) x y

def cast (dtype : DType) (x : T d) : T dtype :=
  if same : d = dtype then same ▸ x else one (.convert .value dtype) x

/-- The `dtype` that has the bits of `x`. -/
def bitcast (dtype : DType) (x : T d) : T dtype := one (.convert .bits dtype) x

def abs (x : T d) : T d := maximum x (-x)

/-- What the slope `g` of `f` of `xs` gives each of `xs`, with that beside it. -/
def slopes (g : T d)
  : {args : List DType} → ScalarFn args d → HList T args → List ((e : DType) × T e × T e)
  | _, .neg, .cons x .nil => [⟨_, x, -g⟩]
  | _, .exp, .cons x .nil => [⟨_, x, g * exp x⟩]
  | _, .log, .cons x .nil => [⟨_, x, g / x⟩]
  | _, .sqrt, .cons x .nil => [⟨_, x, g / (sqrt x + sqrt x)⟩]
  | _, .add, .cons x (.cons y .nil) => [⟨_, x, g⟩, ⟨_, y, g⟩]
  | _, .sub, .cons x (.cons y .nil) => [⟨_, x, g⟩, ⟨_, y, -g⟩]
  | _, .mul, .cons x (.cons y .nil) => [⟨_, x, g * y⟩, ⟨_, y, g * x⟩]
  | _, .div, .cons x (.cons y .nil) => [⟨_, x, g / y⟩, ⟨_, y, g * -(x / y) / y⟩]
  | _, .select, .cons mask (.cons x (.cons y .nil)) =>
    [⟨_, x, select mask g 0⟩, ⟨_, y, select mask 0 g⟩]
  -- A conversion between floats is the identity but for rounding; any other is flat.
  | _, .convert (source := source) .value d, .cons x .nil =>
    if source == d || source.isFloat && d.isFloat then [⟨_, x, cast source g⟩] else []
  | _, .const _, _ | _, .lt, _ | _, .convert .bits _, _ => []

end Numbers

end Glean
