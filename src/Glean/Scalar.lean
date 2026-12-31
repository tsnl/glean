namespace Glean

/-! The numbers of a program, and what is computed of them. -/

--
-- DType
--

inductive DType where
  | f32
  | i32
  | u32
deriving DecidableEq, Repr

def DType.isFloat : DType → Bool
  | .f32 => true
  | .i32 | .u32 => false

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

/--
A function of one value of each dtype in a list, which makes one of another. One of no values is a
constant.
-/
inductive ScalarFn : List DType → DType → Type where
  | const {d : DType} (value : d.Host) : ScalarFn [] d
  | neg {d : DType} : ScalarFn [d] d
  /--
  `exp`, `log` and `sqrt` are those of the value as an `f32`, rounded as `DType.ofFloat` does. A
  device computes them to within the last bits that WGSL lets them be off by.
  -/
  | exp {d : DType} : ScalarFn [d] d
  /-- To the base e. -/
  | log {d : DType} : ScalarFn [d] d
  | sqrt {d : DType} : ScalarFn [d] d
  | add {d : DType} : ScalarFn [d, d] d
  | sub {d : DType} : ScalarFn [d, d] d
  | mul {d : DType} : ScalarFn [d, d] d
  | div {d : DType} : ScalarFn [d, d] d
  /-- `1` if the first is less than the second, and `0` if not: a mask. -/
  | lt {d : DType} : ScalarFn [d, d] .i32
  /-- The second if the first is nonzero, and the third if it is 0. -/
  | select {d : DType} : ScalarFn [.i32, d, d] d
  | convert {source : DType} (how : Conversion) (d : DType) : ScalarFn [source] d

end Glean
