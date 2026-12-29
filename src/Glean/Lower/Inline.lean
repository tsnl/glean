import Glean.Lower.IR

namespace Glean.Lower

/-!
What a program stores. Lowering makes each value once, and all that read it load it. But what a map
makes at a place takes only what its operands have there, so what reads it can compute it too: in
place, or through a view that goes along its axes, since a view of a map is then a map of views.

That does work again. But to store a value is work as well: it has to be written, and loaded by each
reader, and a device computes hundreds of instructions in the time that it moves one element. So a
map is stored only if that saves work. Either it is, and all that read it load it, or all of them
compute it, and each has the same bits.
-/

--
-- Work
--

/--
How many instructions weigh as much as a byte that moves to or from memory. An RTX 5090 computes
about 30 in that time. A byte weighs more here since kernels that compute one map often fuse, and
then do so once, and since what is stored also takes up memory.
-/
private def instsPerByte : Nat := 160

/-- How many threads keep a device busy. A loop of fewer takes as long as one of so many. -/
private def lanes : Nat := 4096

/-- How long a kernel may get by work that is done twice. A compiler takes ever longer over more. -/
private def longest : Nat := 1024

/-- How many instructions as short as a sum take as long as `inst`. -/
private def Inst.cost {space : Shape} : Inst space → Nat
  | .apply .exp .. | .apply .log .. | .apply .sqrt .. | .apply .div .. => 8
  | _ => 1

/-- The bytes that `inst` loads for all places of `space`, each element of a value once. -/
private def Inst.bytes {space : Shape} : Inst space → Nat
  | .load d { raw, view, .. } =>
    let along (axis : Fin space.size) : Nat := if view.strides[axis] = 0 then 1 else space[axis]
    d.elemBytes * min raw.numel ((List.finRange space.size).map along).prod
  | .gather (d := d) _ numel .. => d.elemBytes * min numel space.numel
  | .spread (d := d) (inner := inner) .. => d.elemBytes * inner.numel
  | .place _ | .folded .. | .apply .. => 0

/-- The work of `kernel`, in instructions: those that it computes, and what it loads and writes. -/
private def Program.work (program : Program) (kernel : Kernel) : Nat :=
  let threads := kernel.shape.numel
  let loaded {space : Shape} (expr : Expr space) : Nat := (expr.map (·.bytes)).sum
  let written := (kernel.writes.map (program.bytesOf ·.value)).sum
  let (folding, folded) := kernel.fold.elim (0, 0) fun fold =>
    let rounds := fold.space.numel / threads
    let costs := (fold.body.zip fold.steady).map fun (inst, steady) =>
      if steady then inst.cost else inst.cost * rounds
    (costs.sum * max threads lanes, loaded fold.body)
  let computing := (kernel.expr.map (·.cost)).sum * threads
  folding + computing + instsPerByte * (folded + loaded kernel.expr + written)

private def Kernel.length (kernel : Kernel) : Nat :=
  kernel.expr.size + kernel.fold.elim 0 (·.body.size)

--
-- Maps where they are read
--

/-- `inst` of a map, where `after` reads what the map makes. -/
private def Inst.after? {inner space : Shape} (after : View.After inner space)
  : Inst inner → Option (Inst space)
  | .load d { raw, value, view, inRange } =>
    some (.load d { raw, value, view := after.1 view, inRange := after.2 inRange })
  | .place view => some (.place (after.1 view))
  | .gather value numel x outside => some (.gather value numel x outside)
  | .apply .index .. | .spread .. | .folded .. => none
  | .apply f xs apart => some (.apply f xs apart)

/--
`expr`, which a map computes at each place of `inner`, where `view` reads what the map makes, with
what each local of it became.
-/
private def Expr.through? {inner space : Shape} (expr : Expr inner) (view : View space)
  : Option (Expr space × (LocalId → LocalId)) :=
  if here : inner = space ∧ view.dense then some (here.1 ▸ expr, id) else do
    let after ← view.after? inner
    let start : Expr space × Array LocalId := (#[], #[])
    let (made, names) ← expr.foldlM (init := start) fun (made, names) inst => do
      let (made, name) := made.add (← (inst.rename (names.getD · 0)).after? after)
      some (made, names.push name)
    some (made, (names.getD · 0))

/--
`expr` with what `map` makes, `value`, computed wherever it loads that, if it can be, with what each
local of it became.
-/
private def Expr.computing {space : Shape} (value : ValueId) (map : Kernel) (expr : Expr space)
  : Option (Expr space × (LocalId → LocalId)) := do
  let #[{ source, .. }] := map.writes | none
  let loads := expr.filter fun inst => (inst.reads?.map (·.1)) == some value
  let start : Expr space × List (Inst space × LocalId) := (#[], [])
  let (maps, made) ← loads.foldlM (init := start) fun (maps, made) load => do
    guard (made.isEmpty || maps.size ≤ longest)
    let .load _ { view, .. } := load | none
    let (there, name) ← map.expr.through? view
    let (maps, renamed) := maps.append (fun _ => none) there
    some (maps, (load, renamed (name source)) :: made)
  some (maps.append (fun inst => (made.find? (·.1.same inst)).map (·.2)) expr)

/-- `kernel` with what `map` makes, `value`, computed wherever it loads that, if it can be. -/
private def Kernel.computing (kernel : Kernel) (value : ValueId) (map : Kernel)
  : Option Kernel := do
  let (expr, name) ← Expr.computing value map kernel.expr
  let fold ← kernel.fold.mapM fun fold => do
    let (body, name) ← Expr.computing value map fold.body
    some { fold with body, values := fold.values.map fun (x, f) => (name x, f) }
  some { kernel with fold, expr, writes := kernel.writes.map (·.rename name) }

/-- The value that `kernel` makes, if it is a map. -/
private def Kernel.mapped? (kernel : Kernel) : Option ValueId :=
  match kernel.fold, kernel.writes with
  | none, #[{ value, target := .here, .. }] => some value
  | _, _ => none

--
-- Who reads a value
--

/-- What reads each value, and how: kernels by number, and the caller as one past them all. -/
private abbrev Readers := Array (List (Nat × Reach))

private def Program.readers (program : Program) : Readers :=
  let caller := (program.kernels.size, Reach.here)
  let unread : Readers := Array.replicate program.types.size []
  let start := program.outputs.foldl (·.modify · (caller :: ·)) unread
  program.kernels.zipIdx.foldr (init := start) fun (kernel, number) readers =>
    kernel.reads.foldl (init := readers) fun readers (value, reach) =>
      readers.modify value ((number, reach) :: ·)

/-- `program` without the kernels that make nothing that is read. -/
private def Program.withoutUnread (program : Program) : Program :=
  let unread := Array.replicate program.types.size false
  let start := (program.outputs.foldl (·.set! · true) unread, (#[] : Array Kernel))
  let (_, kernels) := program.kernels.foldr (init := start) fun kernel (read, later) =>
    if kernel.writes.any (read[·.value]!) then
      (kernel.reads.foldl (fun read (value, _) => read.set! value true) read, later.push kernel)
    else (read, later)
  { program with kernels := kernels.reverse }

--
-- What is computed once either way
--

/--
`program`, where a kernel computes each map that it alone reads, and in place. It goes from the last
map on, so that one that several maps read is read by a single kernel once that has them all.
-/
private def Program.computingOnce (program : Program) : Program :=
  let computing? (readers : Readers) (kernels : Array Kernel) (number : Nat)
    : Option (Readers × Array Kernel) := do
    let map ← kernels[number]?
    let value ← map.mapped?
    let [(reader, reach)] := readers[value]! | none
    let kernel ← (← kernels[reader]?).computing value map
    guard (reach != .elsewhere && kernel.fits)
    let readers := kernel.reads.foldl (init := readers) fun readers (value, reach) =>
      readers.modify value fun others =>
        (reader, reach) :: others.filter fun (other, _) => other != reader && other != number
    some (readers, kernels.set! reader kernel)
  let (_, kernels) := (List.range program.kernels.size).foldr
    (fun number (readers, kernels) => (computing? readers kernels number).getD (readers, kernels))
    (program.readers, program.kernels)
  { program with kernels }.withoutUnread

--
-- What is less work to compute again than to store
--

/-- Whether what `f` gives is rounded, and a compiler might round it together with what reads it. -/
private def isRounded {args : List DType} {d : DType} : ScalarFn args d → Bool
  | .exp | .log | .sqrt | .add | .sub | .mul | .div | .convert .value _ => d.isFloat
  | .const _ | .index | .neg | .lt | .select | .convert .bits _ => false

/--
`kernel` with all that it rounds rounded apart. WGSL lets a compiler round `a * b + c` once, or take
`x - (x - y)` for `y`, and one does so by what else is computed there, so without this a map that
several places compute could have other bits at each: `x * x` less the `x * x` of an equal neighbour
would not be 0.
-/
private def Kernel.roundedApart (kernel : Kernel) : Kernel :=
  { kernel with expr := kernel.expr.map fun
      | .apply f xs apart => .apply f xs (apart || isRounded f)
      | inst => inst }

/-- What reads a map: a kernel by number, as it loads that, and as it computes it for itself. -/
private structure Reader where
  number : Nat
  loading : Kernel
  computing : Kernel

/--
`program`, where all that read a map compute it, if they have room for what it reads, and if that is
no more work in all than to store it: to compute it once, and to write it. It goes from the first
map on, so that one has others in it already when it is computed in what reads it.
-/
private def Program.computingAgain (program : Program) : Program :=
  let readers := program.readers
  let work (kernels : List Kernel) : Nat := (kernels.map program.work).sum
  let computing? (kernels : Array Kernel) (number : Nat) : Option (List Reader) := do
    let map ← kernels[number]?
    let value ← map.mapped?
    let readers ← readers[value]!.mapM fun (number, _) => do
      let loading ← kernels[number]?
      let computing ← loading.computing value map.roundedApart
      guard (computing.fits && computing.length ≤ longest)
      some { number, loading, computing := { computing with again := value :: computing.again } }
    guard (work (readers.map (·.computing)) ≤ work (map :: readers.map (·.loading)))
    some readers
  let kernels := (List.range program.kernels.size).foldl (init := program.kernels)
    fun kernels number => ((computing? kernels number).getD []).foldl (init := kernels)
      fun kernels { number, computing, .. } => kernels.set! number computing
  { program with kernels }.withoutUnread

/-- `program`, which has a kernel for each value, storing fewer. -/
def Program.inline (program : Program) : Program :=
  program.computingOnce.computingAgain

end Glean.Lower
