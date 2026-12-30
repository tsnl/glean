import Examples
import Programs

open Glean

/-- `tests [count]` checks the examples, the library and `count` random programs. -/
def main (args : List String) : IO Unit := do
  let device ← Runtime.Device.create
  IO.println s!"running on {← device.name}"
  Tests.checkPrograms device ((args.findSome? String.toNat?).getD 100)
  Tests.checkExamples device
  IO.println "All tests passed!"
