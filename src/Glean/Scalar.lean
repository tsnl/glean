namespace Glean

/-! The numbers of a program, and what is computed of them. -/

--
-- DType
--

inductive DType where
  | f32
  | i32
  | u32
deriving DecidableEq, Repr, Inhabited

abbrev DType.Host : DType → Type
  | .f32 => Float32
  | .i32 => Int32
  | .u32 => UInt32

/-- The value as a `Float`, which holds every value of each dtype exactly. -/
def DType.toFloat : {d : DType} → d.Host → Float
  | .f32 => Float32.toFloat
  | .i32 => Int32.toFloat
  | .u32 => UInt32.toFloat

/-- The value of a numeral. An integer that is too large wraps around, as its arithmetic does. -/
def DType.numeral : {d : DType} → Nat → d.Host
  | .f32 => Float32.ofNat
  | .i32 => Int32.ofNat
  | .u32 => UInt32.ofNat

/--
The value nearest a `Float`, rounding to nearest-even for a float and toward zero for an integer,
which saturates. A device takes a NaN to any integer that it likes.
-/
def DType.ofFloat : {d : DType} → Float → d.Host
  | .f32 => Float.toFloat32
  | .i32 => Float.toInt32
  | .u32 => Float.toUInt32

/-- The bits a buffer stores for the value, in the low bits of the word. -/
def DType.toBits : {d : DType} → d.Host → UInt32
  | .f32 => Float32.toBits
  | .i32 => Int32.toUInt32
  | .u32 => id

/-- The value whose bits are the low bits of the word. -/
def DType.ofBits : {d : DType} → UInt32 → d.Host
  | .f32 => Float32.ofBits
  | .i32 => UInt32.toInt32
  | .u32 => id

--
-- Functions of numbers
--

/-- How a value of one dtype becomes one of another. -/
inductive Conversion where
  /-- The nearest value: `DType.ofFloat` of its `DType.toFloat`. -/
  | value
  /-- The value with the same bits: `DType.ofBits` of its `DType.toBits`. -/
  | bits
deriving BEq

/-- A function of a number, which makes one. -/
inductive Unary : DType → DType → Type where
  | neg {d : DType} : Unary d d
  -- A device computes these three to within the last bits that WGSL lets them be off by.
  | exp : Unary .f32 .f32
  /-- To the base e. -/
  | log : Unary .f32 .f32
  | sqrt : Unary .f32 .f32
  | convert {source : DType} (how : Conversion) (d : DType) : Unary source d

/-- A function of two numbers of one type, which makes another. -/
inductive Binary : DType → DType → Type where
  | add {d : DType} : Binary d d
  | sub {d : DType} : Binary d d
  | mul {d : DType} : Binary d d
  | div {d : DType} : Binary d d
  /-- `1` if the first is less than the second, and `0` if not: a mask. -/
  | lt {d : DType} : Binary d .i32

end Glean
