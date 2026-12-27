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

private def wgslLiteral : (d : DType) → d.Host → String
  | .f32, v => s!"bitcast<f32>({v.toBits}u)"
  | .f16, v => s!"bitcast<vec2<f16>>({v.toBits.toNat}u).x"
  | .i32, v => s!"bitcast<i32>({v.toUInt32}u)"
  | .u32, v => s!"{v}u"

private def wgslNeg : DType → String → String
  | .u32, a => s!"(0u - {a})"
  | _, a => s!"(-{a})"

private def wgslDiv : DType → String → String → String
  -- Divide in `f32` and round once.
  | .f16, a, b => s!"f16(f32({a}) / f32({b}))"
  | _, a, b => s!"({a} / {b})"

/-- The contents of the buffer that holds `values`: the bits of each, little-endian. -/
def encodeData (d : DType) (values : Array d.Host) : ByteArray :=
  let bytes := values.foldl (init := .empty) fun bytes value =>
    let bits := DType.toBits value
    (List.range d.elemBytes).foldl (fun bytes k => bytes.push (bits >>> (8 * k).toUInt32).toUInt8)
      bytes
  (List.range (d.bufferBytes values.size - bytes.size)).foldl (fun bytes _ => bytes.push 0) bytes

def decodeData (d : DType) (count : Nat) (bytes : ByteArray) : Vector d.Host count :=
  Vector.ofFn fun i =>
    DType.ofBits <| (List.range d.elemBytes).foldl (init := 0) fun bits k =>
      bits ||| (bytes.get! (i.val * d.elemBytes + k)).toUInt32 <<< (8 * k).toUInt32

--
-- Shaders
--

structure Workgroups where
  x : Nat
  y : Nat := 1
  z : Nat := 1

/-- What a shader binds at the binding of its index: an array of `dtype`. -/
structure Binding where
  dtype : DType
  writable : Bool
  /-- Whether it holds the bits of what a scatter folds into, as atomic words. -/
  atomic : Bool := false

/--
The dtype of a binding through which a kernel writes a value of `written` in place of one of `read`
that is as wide: an integer's if either is one. A float goes through an integer binding bit for bit,
but an integer through a float one need not, as a device may flush a denormal.
-/
def Binding.dtypeOver (written read : DType) : DType :=
  if written matches .f32 | .f16 then read else written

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
    let element := if binding.atomic then "atomic<u32>" else wgslType binding.dtype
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
    if step == 0 then address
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

/-- `f` of `xs`, at the place `place`. -/
private def emitOperator (place : String) (xs : List String)
  : {args : List DType} → {d : DType} → Operator args d → String :=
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
  | .select => s!"select({z}, {y}, {x} != 0i)"
  | .convert (source := held) .value d => emitNearest d held x
  | .convert (source := held) .bits d => emitBits d held x

/-- The fold by `f` of `x` and `y`. -/
private def emitFold (x y : String) : ReduceOp → String
  | .add => s!"({x} + {y})"
  | .mul => s!"({x} * {y})"
  | .max => s!"select({x}, {y}, {x} < {y})"
  | .min => s!"select({y}, {x}, {x} < {y})"

private def declared (bindings : Array Binding) (binding : Nat) : DType :=
  (bindings[binding]?.map (·.dtype)).getD .f32

/-- Element `index` of `binding` as a `dtype`, which is what the kernel that wrote it stored. -/
private def emitElement (bindings : Array Binding) (binding : Nat) (dtype : DType) (index : String)
  : String :=
  emitAs dtype (declared bindings binding) s!"b{binding}[{index}]"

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
  let least := into.least.toNat
  -- Clamped, so that below the least, where a condition fails, the unsigned difference is still 0.
  let shifted := if least == 0 then place else s!"(max({place}, {least}u) - {least}u)"
  let above := if least == 0 then [] else [s!"{place} >= {least}u"]
  let start := (shifted, above, s!"{source.view.offset.toNat}u")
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
The locals of `expr`, each called `pfx` and its number, at a place of `space`: `address` gives where
a view reads there, for the instruction of a number, and `element` what a value has at an address.
-/
private def emitExpr
    {space : Shape}
    (element : ValueId → DType → String → String)
    (address : Nat → View space → String)
    (indent pfx folded : String)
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
      | .folded _ => folded
      | .apply f xs => emitOperator place (xs.map (s!"{pfx}{·}")) f
    s!"{indent}let {pfx}{number}: {wgslType inst.dtype} = {computed};"

/-- Where `view` reads at the place `gid` of `shape`. -/
private def emitAddress {shape : Shape} (view : View shape) : String :=
  if view.dense then "gid" else
  let strides := shape.strides
  emitStridedIndex "gid" view.offset <|
    (List.finRange shape.size).map fun i => (strides[i], shape[i], view.strides[i])

--
-- Folds
--

/-- The view that `inst` reads through, by which its address is known before a fold's loop. -/
private def viewOf {space : Shape} : Inst space → View space
  | .load _ { view, .. } | .place view => view
  | _ => .id space

/--
Lines that leave in `acc` what `fold` comes to at the place `gid` of `shape`. The part of an address
that no axis it goes over changes is worked out once, before the loop.
-/
private def emitFolded
    {shape : Shape}
    (element : ValueId → DType → String → String)
    (fold : Fold shape)
  : List String :=
  let over := fold.over
  let count := over.foldl (fun count axis => count * fold.space[axis]) 1
  let strides := shape.strides
  let bases := fold.body.toList.zipIdx.map fun (inst, number) =>
    let view := viewOf inst
    let base := emitStridedIndex "gid" view.offset <| (List.finRange shape.size).map fun i =>
      (strides[i], shape[i], view.strides[fold.axes i])
    s!"  let base_{number} = {base};"
  -- The round `r` of the loop, as the coordinate along each axis of `over`, the last the fastest.
  let coords (r : String) : List (Fin fold.space.size × String) :=
    let (_, coords) := over.foldr (init := (1, [])) fun axis (step, coords) =>
      let coord := if over.length == 1 then r else emitCoord r step fold.space[axis]
      (step * fold.space[axis], (axis, coord) :: coords)
    coords
  let bodyAt (indent pfx r : String) : List String :=
    let address (number : Nat) (view : View fold.space) : String :=
      (coords r).foldl (init := s!"base_{number}") fun address (axis, coord) =>
        let stride := view.strides[axis]
        if stride == 0 then address else emitStep address stride s!"{coord} * {stride.natAbs}u"
    emitExpr element (fun number view => s!"({address number view})") indent pfx "" fold.body
  let type := wgslType ((fold.body[fold.value]?.map (·.dtype)).getD .f32)
  bases ++ bodyAt "  " "b0_" "0u" ++
    [ s!"  var acc: {type} = b0_{fold.value};"
    , s!"  for (var r = 1u; r < {count}u; r = r + 1u) \{" ] ++
    bodyAt "    " "br_" "r" ++ [s!"    acc = {emitFold "acc" s!"br_{fold.value}" fold.f};", "  }"]

--
-- Writes
--

/--
The lines that fold `value`, a `d`, into the atomic word at the place `at_` of `binding`, if that is
one of its `numel`.
-/
private def emitScatter (d : DType) (binding numel : Nat) (at_ value : String) (f : ReduceOp)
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

/-- A shader that sets the `numel` words at binding 0 to `bits`. -/
private def Shader.fill (numel : Nat) (bits : UInt32) : Shader where
  wgsl := String.intercalate "\n" (header #[{ dtype := .u32, writable := true }] #[] ++
    flatMain numel ++ [s!"  b0[gid] = {bits}u;", "}", ""])
  workgroups := flatWorkgroups numel

--
-- Shaders of kernels
--

/-- `kernel`, a thread for each place, which reads and keeps each value at the binding of it. -/
private def Shader.threads
    (bindings : Array Binding)
    (bindingOf : ValueId → Nat)
    (kernel : Kernel)
  : Shader :=
  let element (value : ValueId) := emitElement bindings (bindingOf value)
  let folded := kernel.fold.elim [] (emitFolded element)
  let lines := emitExpr element (fun _ => emitAddress) "  " "v" "acc" kernel.expr
  let writes := kernel.writes.toList.flatMap fun { value, source, target } =>
    let binding := bindingOf value
    let d := (kernel.expr[source]?.map (·.dtype)).getD .f32
    match target with
    | .here => [s!"  b{binding}[gid] = {emitAs (declared bindings binding) d s!"v{source}"};"]
    | .there place numel f => emitScatter d binding numel s!"v{place}" s!"v{source}" f
  let dtypes := kernel.expr.map (·.dtype) ++ kernel.fold.elim #[] (·.body.map (·.dtype))
  { wgsl := String.intercalate "\n" (header bindings dtypes ++
      flatMain kernel.shape.numel ++ folded ++ lines ++ writes ++ ["}", ""])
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
    let d := (kernel.expr[source]?.map (·.dtype)).getD .f32
    pure (.fill numel (DType.toBits (f.identity d)), #[bindingOf value])
  if kernel.shape.numel == 0 then starts
  else starts.push (.threads bindings bindingOf kernel, Array.range bindings.size)

end Glean.Lower
