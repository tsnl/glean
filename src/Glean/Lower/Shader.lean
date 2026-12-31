import Glean.Lower.Elements
import Glean.Lower.Groups

namespace Glean.Lower

/-!
# Shaders

A kernel writes a table out, with a thread for each element, or for each turn of the loops around
what is added to it.
-/

/-- A shader, and the buffer that it reads at each binding after the first, which it writes. -/
structure KernelShader where
  shader : Shader
  reads : Array Nat

/--
No thread has more words in arrays of its own than this. NVIDIA's compiler takes some seconds for so
many, and four times as long for twice as many.
-/
private def mostOwnWords : Nat := 1 <<< 12

/--
The shader with a thread for each place of `axes`, of which each does `body`, if there are any.
-/
private def Stored.kernel (program : Stored) (axes : List (Var .i32 × Nat)) (words : Nat)
    (isAtomic : Bool) (body : Call → EmitM Unit) (group : Option Nat := none)
  : Except String (Option KernelShader) := do
  let count := axes.foldl (fun count (_, n) => count * n) 1
  if count == 0 then return none
  let threads : EmitM Unit := do
    let strides := stridesOf (axes.map (·.2))
    let places ← (axes.zip strides).zipIdx.mapM fun (((v, n), stride), axis) => do
      let steps := if stride == 1 then "gid" else s!"(gid / {stride}u)"
      -- Nothing is further than the first axis goes.
      let text := if axis == 0 then s!"i32({steps})" else s!"i32({steps} % {n}u)"
      return (v.id, Operand.number (← define "i32" text [] (range := some (0, n - 1))))
    body (← newCall places)
  let ((), { blocks, reads, declared, .. }) ← (threads.run program).run {}
  let lines := (blocks[0]?.map (·.lines)).getD #[]
  let needed := neededIn lines
  let reads := reads.filter (needed.contains <| nameOf ·)
  if reads.size > 7 then
    throw <| s!"shader: a kernel reads {reads.size} buffers, " ++
      "and a device may bind no more than 8 in all"
  let own := declared.toList.filter (needed.contains ·.1)
  let ownWords := (own.map (·.2.2)).sum
  if ownWords > mostOwnWords then
    throw <| s!"shader: a thread would have {ownWords} words for the states of its loops " ++
      s!"and the arrays that it puts together, and may have no more than {mostOwnWords}"
  let help := own.map fun (name, type, _) => s!"var<private> {name}: {type};"
  let written := s!"@group(0) @binding(0) var<storage, read_write> b0: " ++
    if isAtomic then "array<atomic<u32>>;" else "array<u32>;"
  let bindings := written :: reads.toList.zipIdx.map fun (buffer, i) =>
    s!"@group(0) @binding({i + 1}) var<storage, read> {nameOf buffer}: array<u32>;"
  let (help, main, last, size) := match group with
    | none => (help, flatMain count, [], workgroupSize)
    | some size =>
      ( help ++ groupHelp words size (columnsOf size)
      , [ s!"@compute @workgroup_size({size})"
        , "fn main(@builtin(global_invocation_id) gid3: vec3<u32>, " ++
            "@builtin(workgroup_id) group: vec3<u32>, " ++
            "@builtin(local_invocation_index) local: u32, " ++
            "@builtin(num_workgroups) nwg: vec3<u32>) {"
        , s!"  let first = (group.x + group.y * nwg.x) * {size}u;"
        , s!"  if (first >= {count}u) \{ return; }"
        , "  let gid = first + local;" ]
      , ["  settle(local);"], size )
  let text := bindings ++ help ++ main ++ (textOf needed lines).map ("  " ++ ·) ++
    last ++ ["}", ""]
  let shader := { wgsl := "\n".intercalate text, workgroups := flatWorkgroups count size }
  return some { shader, reads }

/--
The shaders that write the function `table` to where `layout` says, among `words` words, in order.
-/
def Stored.kernelsOf (program : Stored) (table : Nat) (layout : Layout) (words : Nat)
    (isCopy : Bool)
  : Except String (List KernelShader) := do
  let f := program.functions[table]!
  let .table params dims contents := f | throw "shader: only tables are kept"
  let params ← params.mapM fun
    | ⟨.i32, v⟩ => pure (v, v.bound.getD 1)
    | _ => throw "shader: a table that is kept has a parameter that is no place"
  let axes := params ++ contents.places.zip dims
  let element (call : Call) : EmitM Unit := do
    let places ← call.codesOf (axes.map (·.1.id))
    let xs ← match isCopy, program.layouts[table]? with
      | true, some kept =>
        contents.types.zipIdx.mapM fun (d, i) => loadStored d kept f.sizes i places
      | _, _ => ownOf call contents (← innermost)
    let address ← addressOf layout.strides places
    for ((d, x), first) in (contents.types.zip xs).zip layout.firsts do
      let word := after address first
      write (.line none s!"b0[{word}] = {emitAs .u32 d x.text};" [address.text, x.text])
  let asked := if isCopy then [] else f.askedOfLoop program.functions
  let (inside, threads) := axes.partition (asked.contains ·.1.id)
  let own ← program.kernel threads words false fun call => everywhere call inside element
  if isCopy then return own.toList
  let others ← contents.others.mapM fun { steps, puts } => do
    let threads := (steps.map fun
      | .loop v count => count.int?.map fun n => (v, n.toNat)
      | .only _ => none).takeWhile (·.isSome) |>.filterMap id
    let steps := steps.drop threads.length
    let group := program.groupOf threads steps puts
    program.kernel (params ++ threads) words true (group := group) fun call => do
      let around ← call.codesOf (params.map (·.1.id))
      putAll call { steps, puts } dims fun places xs => do
        let address ← addressOf layout.strides (around ++ places)
        let xs := xs.map fun (i, d, x) => (after address (layout.firsts.getD i 0), d, x)
        if let some size := group then return ← putInRow (columnsOf size) address xs
        for (word, d, x) in xs do
          for text in emitAtomicAdd d words word x.text do
            write (.line none text [address.text, x.text])
  return (own :: others).filterMap id

end Glean.Lower
