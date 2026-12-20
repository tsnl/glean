import Glean.Lower.Fuse
import Glean.Lower.Interp
import Glean.Lower.Program
import Glean.Lower.WebGPU

namespace Glean.Lower

/-- Where a staged function runs. -/
inductive Backend where
  | cpu
  | webgpu (device : WebGPU.Device)

def Backend.name : Backend → IO String
  | .cpu => pure "CPU interpreter"
  | .webgpu device => do pure s!"WebGPU device {← device.name}"

/-- Stage `f` once, fuse it, and load it where `backend` runs it. -/
def Backend.compile
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (backend : Backend)
    (f : {σ : Type} → I (Tensor σ) → Stage σ (O (Tensor σ)))
  : IO (I Data → IO (O Data)) := do
  let program ← IO.ofExcept (Program.stage f)
  let fused := program.fuse
  match backend with
  | .cpu => pure fun inputs => IO.ofExcept (Interp.run fused inputs)
  | .webgpu device => do pure (← WebGPU.compile device fused).run

end Glean.Lower
