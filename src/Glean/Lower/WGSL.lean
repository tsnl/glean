import Glean.Lower.IR

namespace Glean.Lower

--
-- WGSL scalar types
--

private def wgslType : DType → String
  | .f32 => "f32"
  | .f16 => "f16"
  | .i32 => "i32"
  | .u32 => "u32"

/-- `value` by its bits. So is a `u32`, since naga takes no division by a literal that is 0. -/
private def wgslLiteral (d : DType) (value : d.Host) : String :=
  let bits := s!"{DType.toBits value}u"
  if d == .f16 then s!"bitcast<vec2<f16>>({bits}).x" else s!"bitcast<{wgslType d}>({bits})"

private def wgslNeg : DType → String → String
  | .u32, a => s!"(0u - {a})"
  | _, a => s!"(-{a})"

private def wgslDiv : DType → String → String → String
  -- Divide in `f32` and round once.
  | .f16, a, b => s!"f16(f32({a}) / f32({b}))"
  | _, a, b => s!"({a} / {b})"

--
-- Shaders
--

structure Workgroups where
  x : Nat
  y : Nat := 1

/-- What a shader binds at the binding of its index: an array of values of `dtype`. -/
structure Binding where
  dtype : DType
  writable : Bool
  /-- Whether a scatter folds into it, as atomic words. -/
  atomic : Bool := false

/--
What an array of `d` is declared as. All that is 32 bits wide goes through words, bit for bit, where
a device may flush a denormal that goes through floats. So a kernel can write any such value in
place of any other.
-/
private def storedAs (d : DType) : DType :=
  if d == .f16 then .f16 else .u32

/-- A compute shader, and how many workgroups it runs in. -/
structure Shader where
  wgsl : String
  workgroups : Workgroups

private def workgroupSize : Nat := 64

/-- WebGPU's default `maxComputeWorkgroupsPerDimension`. -/
private def maxWorkgroupsPerDimension : Nat := 65535

private def ceilDiv (a b : Nat) : Nat :=
  (a + b - 1) / b

/-- One invocation per element, spilling into a second dimension past the per-dimension cap. -/
private def flatWorkgroups (numel : Nat) : Workgroups :=
  let groups := ceilDiv numel workgroupSize
  if groups ≤ maxWorkgroupsPerDimension then { x := groups }
  else { x := maxWorkgroupsPerDimension, y := ceilDiv groups maxWorkgroupsPerDimension }

/-- The declarations of `bindings`, in a shader whose locals have `dtypes`. -/
private def header (bindings : Array Binding) (dtypes : Array DType) : List String :=
  -- `f16` is a WGSL extension, behind the device's `shader-f16` feature.
  let f16 := dtypes.contains .f16 || bindings.any (·.dtype == .f16)
  (if f16 then ["enable f16;"] else []) ++
  bindings.toList.zipIdx.map fun (binding, i) =>
    let access := if binding.writable then "read_write" else "read"
    let element := if binding.atomic then "atomic<u32>" else wgslType (storedAs binding.dtype)
    s!"@group(0) @binding({i}) var<storage, {access}> b{i}: array<{element}>;"

/-- Opening lines of a shader with one invocation for each of `numel` places, called `gid`. -/
private def flatMain (numel : Nat) : List String :=
  [ s!"@compute @workgroup_size({workgroupSize})"
  , "fn main(@builtin(global_invocation_id) gid3: vec3<u32>, " ++
      "@builtin(num_workgroups) nwg: vec3<u32>) {"
  , s!"  let gid = gid3.x + gid3.y * nwg.x * {workgroupSize}u;"
  , s!"  if (gid >= {numel}u) \{ return; }"
  ]

/-- The coordinate of element `flatVar` along an axis of extent `dim` whose stride is `stride`. -/
private def emitCoord (flatVar : String) (stride dim : Nat) : String :=
  if stride == 1 then s!"({flatVar} % {dim}u)" else s!"(({flatVar} / {stride}u) % {dim}u)"

/-- `address`, and `distance` on from there, the way that `stride` goes. -/
private def emitStep (address : String) (stride : Int) (distance : String) : String :=
  s!"{address} {if stride < 0 then "-" else "+"} {distance}"

/--
`offset + Σ ((flat / stride) % dim) * step` over `axes`, each a `(stride, dim, step)`. Every partial
sum is the address of an element, whose other coordinates are 0, so none is below 0.
-/
private def emitStridedIndex
    (flatVar : String)
    (offset : Int)
    (axes : List (Nat × Nat × Int))
  : String :=
  let start := if offset == 0 then none else some s!"{offset.toNat}u"
  let address := axes.foldl (init := start) fun address (stride, dim, step) =>
    let coord := emitCoord flatVar stride dim
    let distance := if step.natAbs == 1 then coord else s!"({coord} * {step.natAbs}u)"
    if step == 0 || dim == 1 then address
    else if address.isNone && 0 < step then some distance
    else some (emitStep (address.getD "0u") step distance)
  address.getD "0u"

/-- `value`, which is a `held`, as a `wanted` of the same bits. -/
private def emitAs (wanted held : DType) (value : String) : String :=
  if wanted == held then value else s!"bitcast<{wgslType wanted}>({value})"

/--
`value`, a `d`, as the nearest `f32`, and back: toward zero for an integer, which saturates at
the ends of its range as `DType.ofFloat` does, where WGSL stops at the last `f32` inside it.
WGSL does not say what a NaN makes as an integer, or a value past the range of `f16` as one, where
`DType.ofFloat` gives 0 and an infinity.
-/
private def emitToF32 (d : DType) (value : String) : String :=
  if d == .f32 then value else s!"f32({value})"

private def emitOfF32 (d : DType) (value : String) : String :=
  match d with
  | .f32 => value
  | .f16 => s!"f16({value})"
  | .i32 => s!"select(i32({value}), 2147483647i, {value} >= 2147483648.0f)"
  | .u32 => s!"select(u32({value}), 4294967295u, {value} >= 4294967296.0f)"

/-- `value`, a `held`, as the nearest `wanted`, as `DType.ofFloat` of `DType.toFloat` is. -/
private def emitNearest (wanted held : DType) (value : String) : String :=
  match held, wanted with
  | .i32, .u32 => s!"u32(max({value}, 0i))"
  | .u32, .i32 => s!"i32(min({value}, 2147483647u))"
  | _, _ => if wanted == held then value else emitOfF32 wanted (emitToF32 held value)

/-- `value`, a `held`, as the `wanted` with its bits: the low ones, or with 0 above them. -/
private def emitBits (wanted held : DType) (value : String) : String :=
  match held, wanted with
  | .f16, .f16 => value
  | .f16, _ => emitAs wanted .u32 s!"bitcast<u32>(vec2<f16>({value}, 0.0h))"
  | _, .f16 => s!"bitcast<vec2<f16>>({emitAs .u32 held value}).x"
  | _, _ => emitAs wanted held value

/-- `a` where one of `masks` is nonzero, and `b` elsewhere. -/
private def emitSelect (masks : List String) (a b : String) : String :=
  s!"select({b}, {a}, {" | ".intercalate (masks.map (s!"({·} != 0i)"))})"

/-- `f` of `xs`, at the place `place`. -/
private def emitScalarFn (place : String) (xs : List String)
  : {args : List DType} → {d : DType} → ScalarFn args d → String :=
  let (x, y, z) := (xs.getD 0 "", xs.getD 1 "", xs.getD 2 "")
  fun
  | .const value => wgslLiteral _ value
  | .index => s!"i32({place})"
  | .neg (d := d) => wgslNeg d x
  -- In `f32`, and rounded once to `d`.
  | .exp (d := d) => emitOfF32 d s!"exp({emitToF32 d x})"
  | .sqrt (d := d) => emitOfF32 d s!"sqrt({emitToF32 d x})"
  | .add => s!"({x} + {y})"
  | .sub => s!"({x} - {y})"
  | .mul => s!"({x} * {y})"
  | .div (d := d) => wgslDiv d x y
  | .lt => s!"select(0i, 1i, {x} < {y})"
  | .select => emitSelect [x] y z
  | .convert (source := held) .value d => emitNearest d held x
  | .convert (source := held) .bits d => emitBits d held x

/-- Element `index` of `binding`, an array of `d`. -/
private def emitElement (binding : Nat) (d : DType) (index : String) : String :=
  emitAs d (storedAs d) s!"b{binding}[{index}]"

/--
`read` where every one of `conditions` holds, and `outside` elsewhere. The conditions are joined
without short-circuiting: a chain of `&&` in two such selects miscompiled on an NVIDIA device.
-/
private def emitGuarded (read outside : String) (conditions : List String) : String :=
  if conditions.isEmpty then read
  else
    let all := " & ".intercalate (conditions.map (s!"({·})"))
    s!"select({outside}, {read}, {all})"

--
-- Expressions
--

/--
The element of `source` that `into` sends to `place`, or `outside` where it sends none: `element` is
the one of the value that `source` views at an address of it.
-/
private def emitSpread
    {inner : Shape}
    (element : String → String)
    (source : ValueView inner)
    (into : View inner)
    (nest : List (Fin inner.size))
    (outside place : String)
  : String :=
  -- Below the least, the unsigned difference wraps, to more than any axis reaches.
  let start := (s!"({place} - {into.least.toNat}u)", [], s!"{source.view.offset.toNat}u")
  let (left, conditions, address) := nest.foldl (init := start)
    fun (left, conditions, address) axis =>
      let stride := into.strides[axis]
      let steps := s!"({left} / {stride.natAbs}u)"
      -- The least address is at the end of an axis with a negative stride.
      let coord := if stride < 0 then s!"({inner[axis] - 1}u - {steps})" else steps
      let further := source.view.strides[axis]
      (s!"({left} % {stride.natAbs}u)", conditions ++ [s!"{steps} < {inner[axis]}u"],
        emitStep address further s!"{coord} * {further.natAbs}u")
  -- Clamped, since `select` evaluates the read where a condition fails too.
  emitGuarded (element s!"min({address}, {source.raw.numel - 1}u)") outside
    (conditions ++ [s!"{left} == 0u"])

/--
The masks of the selects that pick the local `a`, in turn from the local `rest` on, and what is
picked where none of them is nonzero: `rest`, unless that is itself a select of `a`. No local reads
a later one, so there are fewer of them than `fuel`, the number of the local that asks.

This is here only to circumvent a bug in NVIDIA's driver, which `docs/nvidia-select-bug.md` has in
full. Its compiler makes `(c2 && !c1) ? a : b` of `c2 ? a : (c1 ? a : b)`, two selects of one value,
where `c1` is a comparison and `c2` tests a mask that no comparison made, as one that a kernel reads
from a buffer. So `mask.select x x.relu` was 0 at every positive `x`. An `if` in place of either
select is compiled the same way. One select of both masks is not, so that is what a kernel has.
-/
private def pickedBy {space : Shape} (expr : Expr space) (a : LocalId)
  : (fuel : Nat) → (rest : LocalId) → List LocalId × LocalId
  | fuel + 1, rest =>
    match expr[rest]? with
    | some (.apply .select [mask, picked, others]) =>
      if picked == a then (pickedBy expr a fuel others).map (mask :: ·) id else ([], rest)
    | _ => ([], rest)
  | 0, rest => ([], rest)

/--
The locals of `expr`, each called `pfx` and its number, at a place of `space`: `address` gives where
a view reads there, for the instruction of a number, and `element` what a value has at an address.
What a loop carries is called `c` and its number.
-/
private def emitExpr
    {space : Shape}
    (element : ValueId → DType → String → String)
    (address : Nat → View space → String)
    (indent pfx : String)
    (expr : Expr space)
  : List String :=
  expr.toList.zipIdx.map fun (inst, number) =>
    let place := address number (.id space)
    let computed := match inst with
      | .load d { value, view, .. } => element value d (address number view)
      | .place view => s!"i32({address number view})"
      | .gather (d := d) value numel x outside =>
        let at_ := s!"u32({pfx}{x})"
        emitGuarded (element value d at_) (wgslLiteral d outside) [s!"{at_} < {numel}u"]
      | .spread (d := d) source into nest outside =>
        emitSpread (element source.value d) source into nest (wgslLiteral d outside) place
      | .carried _ number => s!"c{number}"
      -- One select of every mask that picks `a`: NVIDIA's driver gets a select of a select wrong.
      | .apply .select [mask, a, rest] =>
        let (masks, b) := pickedBy expr a number rest
        emitSelect ((mask :: masks).map (s!"{pfx}{·}")) s!"{pfx}{a}" s!"{pfx}{b}"
      | .apply f xs => emitScalarFn place (xs.map (s!"{pfx}{·}")) f
    s!"{indent}let {pfx}{number}: {wgslType inst.dtype} = {computed};"

/-- Where `view` reads at the place `gid` of `shape`. -/
private def emitAddress {shape : Shape} (view : View shape) : String :=
  if view.dense then "gid" else
  let strides := shape.strides
  emitStridedIndex "gid" view.offset <|
    (List.finRange shape.size).map fun i => (strides[i], shape[i], view.strides[i])

--
-- Writes
--

/-- The fold by `f` of `x` and `y`. -/
private def emitFold (x y : String) : Fold → String
  | .add => s!"({x} + {y})"
  | .mul => s!"({x} * {y})"
  | .max => s!"select({x}, {y}, {x} < {y})"
  | .min => s!"select({y}, {x}, {x} < {y})"

/--
The lines that fold `value`, a `d`, into the atomic word at the place `at_` of `binding`, if that is
one of its `numel`.
-/
private def emitScatter (d : DType) (binding numel : Nat) (at_ value : String) (f : Fold)
  : List String :=
  let word := s!"b{binding}[u32({at_})]"
  let folded := match d, f with
    | .i32, .add | .u32, .add => [s!"    atomicAdd(&{word}, {emitAs .u32 d value});"]
    -- There is no other atomic fold for every dtype, so one swaps in what it folds to, until no
    -- other thread has changed what it folded with.
    | _, _ =>
      let next := emitAs .u32 d (emitFold (emitAs d .u32 "old") value f)
      [ s!"    var old = atomicLoad(&{word});"
      , "    loop {"
      , s!"      let swapped = atomicCompareExchangeWeak(&{word}, old, {next});"
      , "      if (swapped.exchanged) { break; }"
      , "      old = swapped.old_value;"
      , "    }" ]
  [s!"  if (u32({at_}) < {numel}u) \{"] ++ folded ++ ["  }"]

private def dtypeOf {space : Shape} (expr : Expr space) (x : LocalId) : DType :=
  (expr[x]?.map (·.dtype)).getD .f32

/--
The lines that keep `writes`, locals of `expr` that are each called `pfx` and its number, at `place`
or where each says: `bindingOf` is where the value of each is bound.
-/
private def emitWrites
    {space : Shape}
    (bindingOf : ValueId → Nat)
    (expr : Expr space)
    (indent pfx place : String)
    (writes : Array Write)
  : List String :=
  writes.toList.flatMap fun { value, source, target } =>
    let binding := bindingOf value
    let d := dtypeOf expr source
    match target with
    | .here => [s!"{indent}b{binding}[{place}] = {emitAs (storedAs d) d s!"{pfx}{source}"};"]
    | .there at_ numel f => emitScatter d binding numel s!"{pfx}{at_}" s!"{pfx}{source}" f

--
-- Loops
--

/-- The view that `inst` needs an address through, if it needs one: that of its place, for some. -/
private def addressed {space : Shape} : Inst space → Option (View space)
  | .load _ { view, .. } | .place view => some view
  | .spread .. | .apply .index _ => some (.id space)
  | _ => none

/-- Where `view` reads at the first place that the thread at `gid` has of the space of `loop`. -/
private def emitBase {shape : Shape} (loop : Loop shape) (view : View loop.space) : String :=
  emitStridedIndex "gid" view.offset <| (List.finRange shape.size).map fun i =>
    (shape.strides[i], shape[i], loop.part i * view.strides[loop.axes i])

/-- How many steps the thread at `gid` takes along `axis`, which may be parts of its axis `own`. -/
private def emitCount
    {shape : Shape}
    (loop : Loop shape)
    (axis : Fin loop.space.size)
    (own : Option (Fin shape.size))
  : String :=
  let all := s!"{loop.space[axis]}u"
  match own with
  | none => all
  | some own =>
    -- The last part of an axis may be short.
    let (part, number) := (s!"{loop.part own}u", emitCoord "gid" shape.strides[own] shape[own])
    if shape[own] == 1 then all else s!"min({part}, {all} - {number} * {part})"

/--
Lines that walk `loop` from the place `gid` of `shape`, and leave what it carries in `c0` and so on.
There is a loop for each axis that it walks along, of `n0` steps that `r0` numbers, and so on. What
of an address the walk does not change is worked out before it: `base_` and the number of the
instruction that reads there, and `base_here` for the place itself, where the walk writes.
-/
private def emitLoop
    {shape : Shape}
    (element : ValueId → DType → String → String)
    (bindingOf : ValueId → Nat)
    (loop : Loop shape)
  : List String :=
  let over := loop.over.zipIdx
  let from_ (base : String) (view : View loop.space) : String :=
    let address := over.foldl (init := base) fun address ((axis, _), depth) =>
      let step := if loop.backward then s!"(n{depth} - 1u - r{depth})" else s!"r{depth}"
      let stride := view.strides[axis]
      if stride == 0 then address else emitStep address stride s!"{step} * {stride.natAbs}u"
    s!"({address})"
  let bases := loop.body.toList.zipIdx.filterMap fun (inst, number) =>
    (addressed inst).map fun view => s!"  let base_{number} = {emitBase loop view};"
  let carries := loop.carries.toList.zipIdx
  let starts := carries.map fun (carry, number) =>
    let start := match carry.start with
      | .const value => wgslLiteral carry.d value
      | .own value => element value carry.d "gid"
    s!"  var c{number}: {wgslType carry.d} = {start};"
  bases ++ [s!"  let base_here = {emitBase loop (.id _)};"] ++ starts ++
    over.map (fun ((axis, own), depth) => s!"  let n{depth} = {emitCount loop axis own};") ++
    over.map (fun (_, depth) =>
      s!"  for (var r{depth} = 0u; r{depth} < n{depth}; r{depth} = r{depth} + 1u) \{") ++
    emitExpr element (fun number => from_ s!"base_{number}") "    " "x" loop.body ++
    emitWrites bindingOf loop.body "    " "x" (from_ "base_here" (.id _)) loop.writes ++
    carries.map (fun (carry, number) => s!"    c{number} = x{carry.next};") ++
    List.replicate over.length "  }"

--
-- Shaders of kernels
--

/-- A shader that sets the `numel` words at binding 0 to `bits`. -/
private def Shader.fill (numel : Nat) (bits : UInt32) : Shader where
  wgsl := String.intercalate "\n" (header #[{ dtype := .u32, writable := true }] #[] ++
    flatMain numel ++ [s!"  b0[gid] = {bits}u;", "}", ""])
  workgroups := flatWorkgroups numel

/-- `kernel`, a thread for each place, which reads and keeps each value at the binding of it. -/
private def Shader.threads
    (bindings : Array Binding)
    (bindingOf : ValueId → Nat)
    (kernel : Kernel)
  : Shader :=
  let element (value : ValueId) := emitElement (bindingOf value)
  let walked := kernel.loop.elim [] (emitLoop element bindingOf)
  let lines := emitExpr element (fun _ => emitAddress) "  " "v" kernel.expr
  let writes := emitWrites bindingOf kernel.expr "  " "v" "gid" kernel.writes
  let dtypes := kernel.expr.map (·.dtype) ++ kernel.loop.elim #[] (·.body.map (·.dtype))
  { wgsl := String.intercalate "\n" (header bindings dtypes ++
      flatMain kernel.shape.numel ++ walked ++ lines ++ writes ++ ["}", ""])
    workgroups := flatWorkgroups kernel.shape.numel }

/--
The shaders that compute `kernel`, in the order they run, each with those of `bindings` it binds, in
its own order: what a scatter folds into starts as the identity of its fold. A value that replaces
one that `kernel` reads is written through the binding that reads that.
-/
def Shader.ofKernel
    (bindings : Array Binding)
    (bindingOf : ValueId → Nat)
    (kernel : Kernel)
  : Array (Shader × Array Nat) :=
  let starts := kernel.writes.filterMap fun { value, source, target } => do
    let .there _ numel f := target | none
    guard (numel != 0)
    pure (.fill numel (DType.toBits (f.identity (dtypeOf kernel.expr source))), #[bindingOf value])
  if kernel.shape.numel == 0 then starts
  else starts.push (.threads bindings bindingOf kernel, Array.range bindings.size)

end Glean.Lower
