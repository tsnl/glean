import FloatLib.Floats.Formats.BinaryInterchange.Configured.Instances
import FloatLib.Floats.Formats.BinaryInterchange.Configured.Plan.Instances
import Glean.Tensor.Basic

namespace Glean.Tensor

--
-- 16-bit floating-point datatypes (backed by FloatLib)
--

/-- IEEE 754 binary16 (5 exponent bits, 10 fraction bits). -/
abbrev Float16 := FloatLib.Floats.Binary16

/-- Brain floating-point bfloat16 (8 exponent bits, 7 fraction bits). -/
abbrev BFloat16 := FloatLib.Floats.BFloat16

def Float16.toBits (x : Float16) : UInt16 :=
  (FloatLib.Floats.ExecFloat.Binary.toNatBits x).toUInt16

def Float16.ofBits (bits : UInt16) : Float16 :=
  FloatLib.Floats.ExecFloat.Binary.ofNatBits bits.toNat

def BFloat16.toBits (x : BFloat16) : UInt16 :=
  (FloatLib.Floats.ExecFloat.Binary.toNatBits x).toUInt16

def BFloat16.ofBits (bits : UInt16) : BFloat16 :=
  FloatLib.Floats.ExecFloat.Binary.ofNatBits bits.toNat

instance : Datatype Float16 where
  zero := 0
  one := 1
  neg a := -a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)

instance : Datatype BFloat16 where
  zero := 0
  one := 1
  neg a := -a
  add a b := a + b
  sub a b := a - b
  mul a b := a * b
  div a b := a / b
  lt a b := decide (a < b)

end Glean.Tensor
