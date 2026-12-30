import Glean.Lower.Reuse
import Glean.Util.Print

namespace Glean.Lower

/-!
A program as text: what its buffers take, and then a line for each parameter and each kernel. A line
starts with what its values take, so `sort -rn` puts the largest first. Such as

    8 kB %13 :: f32[2, 1000] = 1 over [2, 1000], after a fold of 3 over [2, 2, 1000] of %10, %11

for a matmul of `%10` and `%11`, whose kernel has 3 instructions in its loop and 1 after it. The
numbers of values are not those of the graph.
-/

private def kilobytes (bytes : Nat) : String :=
  s!"{(bytes + 999) / 1000} kB"

/-- How many instructions `expr` has, where it computes them, and what it reads. -/
private def Expr.text {space : Shape} (expr : Expr space) : String :=
  let values := (expr.toList.filterMap (·.reads?.map (·.1))).eraseDups
  let read := if values.isEmpty then "" else s!" of {commas (values.map (s!"%{·}"))}"
  s!"{expr.size} over {space.text}{read}"

private def Program.line (program : Program) (values : List ValueId) (made : String) : String :=
  let types := values.map fun value => s!"%{value} :: {(program.typeOf value).text}"
  s!"{kilobytes (values.map program.bytesOf).sum} {commas types} = {made}"

private def Kernel.text (kernel : Kernel) : String :=
  let atomics := if kernel.writes.all (·.target matches .here) then "" else ", by atomics"
  let fold := kernel.fold.elim "" fun fold => s!", after a fold of {fold.body.text}"
  kernel.expr.text ++ atomics ++ fold

instance : ToString Program where
  toString program :=
    let bytes := program.storage.bytes
    let total :=
      s!"{kilobytes bytes.sum} in all, buffers: {bytes.size}, kernels: {program.kernels.size}"
    let inputs := program.inputs.toList.map fun (number, value) =>
      program.line [value] s!"param {number}"
    let kernels := program.kernels.toList.map fun kernel =>
      program.line (kernel.writes.toList.map (·.value)) kernel.text
    "\n".intercalate (total :: inputs ++ kernels)

end Glean.Lower
