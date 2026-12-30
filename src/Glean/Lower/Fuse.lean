import Glean.Lower.IR

namespace Glean.Lower

/-!
Which kernels of a program are better as one, by ordered typed fusion (Kennedy and McKinley, "Typed
Fusion with Applications to Parallel and Sequential Code Generation", 1993; `docs/typed-fusion.html`
explains it). Kernels of one type may fuse. The types are ranked, and each gets one greedy pass,
which gives it the fewest kernels that the passes before it leave possible, if none reaches its
limit of buffers and one loop can do all that they fold.

What a kernel makes and reads itself, at the place it is at, is a local, and it computes no local
twice. It writes a value only if another kernel reads it or the caller takes it.
-/

--
-- One kernel of two
--

/-- The body of `other`, if that folds over the space of `fold`, along the same axes. -/
private def FoldLoop.bodyOf? {shape : Shape} (fold other : FoldLoop shape)
  : Option (Expr fold.space) :=
  if same : other.space = fold.space then
    let alike := (List.finRange shape.size).all fun i => (other.axes i).val == (fold.axes i).val
    if alike then some (same ▸ other.body) else none
  else none

/--
What `first` folds and then what `second` does, in one loop, if both read some value in it. Else one
loop would save nothing, and keep all that the two read until it runs.
-/
private def FoldLoop.then {shape : Shape} (first second : FoldLoop shape)
  : Option (FoldLoop shape) := do
  let after ← first.bodyOf? second
  let valuesOf (body : Expr first.space) := body.toList.filterMap fun inst => inst.reads?.map (·.1)
  guard ((valuesOf first.body).any (valuesOf after).contains)
  let (body, name) := Expr.append first.body (fun _ => none) after
  some { first with body, values := first.values ++ second.values.map fun (x, f) => (name x, f) }

/--
`first` and then `second` as one kernel, if one loop has what both fold, and it has few enough
buffers. It writes those of their values that `isRead`. Nothing may have to run between the two.
-/
private def Kernel.then (isRead : ValueId → Bool) (first second : Kernel) : Option Kernel := do
  if same : second.shape = first.shape then
    let fold ← match first.fold, (same ▸ second.fold : Option (FoldLoop first.shape)) with
      | some first, some second => (first.then second).map some
      | first, second => some (first <|> second)
    let folded := first.fold.elim 0 (·.values.size)
    let after := (same ▸ second.expr : Expr first.shape).map fun
      | .folded d index => .folded d (folded + index)
      | inst => inst
    let written : Inst first.shape → Option LocalId
      | .load _ { value, .. } => (first.writes.find? (·.value == value)).map (·.source)
      | _ => none
    let (expr, name) := Expr.append first.expr written after
    let writes := first.writes ++ second.writes.map (·.rename name)
    let again := first.again ++ second.again
    let fused : Kernel := { fold, expr, writes := writes.filter (isRead ·.value), again }
    guard fused.fits
    some fused
  else none

/-- A kernel to fuse, and what it reads. Those of one `type` are over one space, and may fuse. -/
private structure Candidate where
  kernel : Kernel
  reads : Reads := kernel.reads
  type : Nat := 0

/-- Whether `value` needs a buffer: one of `kernels` reads it, or the caller takes it. -/
private def isRead (outputs : Array ValueId) (kernels : Array Candidate) (value : ValueId) : Bool :=
  outputs.contains value || kernels.any fun kernel => (kernel.reads.lookup value).isSome

--
-- Types
--

/-- Whether `later` reads a value that `earlier` makes, and so cannot run before it. -/
private def Candidate.feeds (earlier later : Candidate) : Bool :=
  later.reads.any fun (value, _) => earlier.kernel.writes.any (·.value == value)

/--
Whether `later` reads what `earlier` makes, and can compute in one kernel with it: it reads that
only at its own place, and `earlier` puts it there.
-/
private def Candidate.extendedBy (earlier later : Candidate) : Bool :=
  earlier.feeds later && earlier.kernel.shape == later.kernel.shape &&
    earlier.kernel.writes.all fun { value, target, .. } =>
      (later.reads.lookup value).all fun reach => reach == .here && target matches .here

/-- Whether `a` and `b` compute a value that one kernel of both would compute once. -/
private def Candidate.computesWith (a b : Candidate) : Bool :=
  a.kernel.shape == b.kernel.shape && a.kernel.again.any b.kernel.again.contains

/-- Whether one loop folds for both `a` and `b`. -/
private def Candidate.foldsWith (a b : Candidate) : Bool :=
  if same : b.kernel.shape = a.kernel.shape then
    match a.kernel.fold, (same ▸ b.kernel.fold : Option (FoldLoop a.kernel.shape)) with
    | some first, some second => (first.then second).isSome
    | _, _ => false
  else false

/--
`kernels` with their types: two have one type if a chain of kernels leads from one to the other,
each next to one that it extends, that extends it, that it can fold with, or that computes a value
that it does. That two maps read one value does not give them one type: what reads either would then
wait for both. A type is named by the index of a kernel of it.
-/
private def typeKernels (kernels : Array Candidate) : Array Candidate :=
  kernels.foldl (init := #[]) fun typed kernel =>
    let type := typed.size
    let next := typed.filter fun other =>
      other.extendedBy kernel || other.computesWith kernel || other.foldsWith kernel
    let shared := next.map (·.type)
    let typed := typed.map fun other =>
      if shared.contains other.type then { other with type } else other
    typed.push { kernel with type }

/-- The types that have kernels to fuse, those over the most elements first. -/
private def rankTypes (kernels : Array Candidate) : List Nat :=
  let types := kernels.zipIdx.toList.filter fun (kernel, id) =>
    kernel.type == id && kernels.countP (·.type == id) > 1
  let ranked := types.mergeSort fun (a, _) (b, _) => a.kernel.shape.numel ≥ b.kernel.shape.numel
  ranked.map (·.2)

--
-- The greedy pass
--

/-- The index of the kernel of `kernels` that makes each of `count` values, if one does. -/
private def writersOf (count : Nat) (kernels : Array Candidate) : Array (Option Nat) :=
  kernels.zipIdx.foldl (init := Array.replicate count none) fun writers (kernel, index) =>
    kernel.kernel.writes.foldl (·.set! ·.value (some index)) writers

/--
The least level that `kernel` can be at, given that of each kernel `placed` so far, which `writers`
finds by what it makes: where one of `type` is fused, or before which another runs. It is no less
than the level of anything that feeds `kernel`, and more than that of a kernel of `type` that it
cannot fuse with.

So levels never fall along a path, and rise along one that leaves a level's kernels: no path comes
back to those it left, whichever level from the least on `kernel` joins.
-/
private def leastLevel
    (type : Nat)
    (writers : Array (Option Nat))
    (placed : Array (Candidate × Nat))
    (kernel : Candidate)
  : Nat :=
  kernel.reads.foldl (init := 0) fun least (value, _) =>
    match writers[value]! >>= (placed[·]?) with
    | none => least
    | some (earlier, level) =>
      let leaves := earlier.type == type && !earlier.extendedBy kernel
      max least (if leaves then level + 1 else level)

/--
`kernels`, which make `count` values in an order they can run in, with those of `type` fused: each
joins the first level that it can and that has room for it, or else starts one. The result is in
such an order too.
-/
private def fuseType
    (count : Nat)
    (outputs : Array ValueId)
    (kernels : Array Candidate)
    (type : Nat)
  : Array Candidate :=
  let writers := writersOf count kernels
  let start : Array (Candidate × Nat) × Array Kernel := (#[], #[])
  let (placed, levels) := kernels.foldl (init := start) fun (placed, levels) kernel =>
    let least := leastLevel type writers placed kernel
    if kernel.type != type then (placed.push (kernel, least), levels) else
    let joined := (List.range' least (levels.size - least)).findSome? fun level => do
      let elsewhere := placed.filter fun (other, at_) => other.type != type || at_ != level
      let others := elsewhere.map (·.1) ++ kernels.extract (placed.size + 1)
      some (level, ← (← levels[level]?).then (isRead outputs others) kernel.kernel)
    match joined with
    | some (level, fused) => (placed.push (kernel, level), levels.set! level fused)
    | none => (placed.push (kernel, levels.size), levels.push kernel.kernel)
  (Array.range (levels.size + 1)).flatMap fun level =>
    let before := placed.filter fun (kernel, at_) => kernel.type != type && at_ == level
    before.map (·.1) ++ levels[level]?.toArray.map ({ type, kernel := · })

--
-- The pass
--

/-- `program` in fewer kernels, which bind fewer buffers. -/
def Program.fuse (program : Program) : Program :=
  let typed := typeKernels (program.kernels.map ({ kernel := · }))
  let fused := (rankTypes typed).foldl (fuseType program.types.size program.outputs) typed
  { program with kernels := fused.map (·.kernel) }

end Glean.Lower
