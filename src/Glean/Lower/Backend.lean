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

/-- `tree` where `backend` runs programs, so that each run need not send it there again. -/
def Backend.put
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (backend : Backend)
    (tree : P Imm.HostTensor)
  : IO (P Imm.Tensor) :=
  match backend with
  | .cpu => pure tree
  | .webgpu device =>
    PyTree.mapM (fun _ _ values => .webgpu <$> device.bufferOf (.host values)) tree

/--
Stage `f` once and load it where `backend` runs it. What a run gives stays there: it can go into
other runs as it is, and `Imm.Tensor.read` and `PyTree.read` bring it to the host.
-/
def Backend.compile
    {I O : (DType → Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (backend : Backend)
    (f : I Sym.Tensor → O Sym.Tensor)
  : IO (I Imm.Tensor → IO (O Imm.Tensor)) := do
  let program ← IO.ofExcept (Program.stage f)
  match backend with
  | .cpu => pure fun inputs => do IO.ofExcept (Interp.run program (← PyTree.read inputs))
  | .webgpu device => do pure (← WebGPU.compile device program).run

end Glean.Lower
