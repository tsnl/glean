import Glean.Scalar

namespace Glean

/-!
Arithmetic for the numbers of a program, and for the formulas that the compiler makes of them. What
is written with it is a formula for both.
-/

class Numbers (T : DType → Type) where
  lit {d : DType} (value : d.Host) : T d
  protected one {a d : DType} (f : Unary a d) (x : T a) : T d
  protected two {a d : DType} (f : Binary a d) (x y : T a) : T d
  /-- `x` if `mask` is not 0, and `y` if it is. -/
  protected choose {d : DType} (mask : T .i32) (x y : T d) : T d

namespace Numbers

variable {T : DType → Type} [Numbers T] {d : DType}

instance {n : Nat} : OfNat (T d) n := ⟨lit (DType.numeral n)⟩
instance : NatCast (T .i32) := ⟨fun n => lit (DType.numeral n)⟩
/-- No integer is a fraction. -/
instance : OfScientific (T .f32) :=
  ⟨fun mantissa exponentSign exponent =>
    lit (d := .f32) (OfScientific.ofScientific mantissa exponentSign exponent)⟩
instance : Neg (T d) := ⟨Numbers.one .neg⟩
instance : Add (T d) := ⟨Numbers.two .add⟩
instance : Sub (T d) := ⟨Numbers.two .sub⟩
instance : Mul (T d) := ⟨Numbers.two .mul⟩
instance : Div (T d) := ⟨Numbers.two .div⟩
instance : Mod (T .i32) := ⟨fun x y => x - x / y * y⟩

def exp (x : T .f32) : T .f32 := Numbers.one .exp x
def log (x : T .f32) : T .f32 := Numbers.one .log x
def sqrt (x : T .f32) : T .f32 := Numbers.one .sqrt x
def lt (x y : T d) : T .i32 := Numbers.two .lt x y
/-- `1` if `x` and `y` are the same, and `0` if not. -/
def eq (x y : T d) : T .i32 := 1 - lt x y - lt y x

def maximum (x y : T d) : T d := Numbers.choose (lt x y) y x
def minimum (x y : T d) : T d := Numbers.choose (lt x y) x y

def cast (dtype : DType) (x : T d) : T dtype :=
  if same : d = dtype then same ▸ x else Numbers.one (.convert .value dtype) x

/-- The `dtype` that has the bits of `x`. -/
def bitcast (dtype : DType) (x : T d) : T dtype := Numbers.one (.convert .bits dtype) x

def abs (x : T d) : T d := maximum x (-x)

end Numbers

end Glean
