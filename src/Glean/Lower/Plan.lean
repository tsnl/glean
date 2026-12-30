import Lean.Data.Json
import Glean.Lower.WGSL

namespace Glean.Lower

/-- One run of the kernel `kernel`, which binds each of `buffers` at the binding of its index. -/
structure Dispatch where
  kernel : Nat
  buffers : Array Nat
  workgroups : Workgroups

/--
What Glean exports for a program, and what the runtime loads: the bytes of each of `buffers`, WGSL
`kernels`, and the `dispatches` that run them, in order. The caller fills the buffers of `inputs`,
which a run may overwrite, and reads those of `outputs`.
-/
structure Plan where
  buffers : Array Nat
  kernels : Array String := #[]
  dispatches : Array Dispatch := #[]
  inputs : Array Nat
  outputs : Array Nat

deriving instance Lean.ToJson for Workgroups, Dispatch, Plan

def Plan.toJson (plan : Plan) : String :=
  (Lean.toJson plan).compress

end Glean.Lower
