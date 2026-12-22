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

private def wgslZero : DType → String
  | .f32 => "0.0f"
  | .f16 => "0.0h"
  | .i32 => "0i"
  | .u32 => "0u"

private def wgslOne : DType → String
  | .f32 => "1.0f"
  | .f16 => "1.0h"
  | .i32 => "1i"
  | .u32 => "1u"

private def wgslLiteral : (d : DType) → d.Host → String
  | .f32, v => s!"bitcast<f32>({v.toBits}u)"
  | .f16, v => s!"bitcast<vec2<f16>>({v.toBits.toNat}u).x"
  | .i32, v => s!"bitcast<i32>({v.toUInt32}u)"
  | .u32, v => s!"{v}u"

private def wgslNeg : DType → String → String
  | .u32, a => s!"(0u - {a})"
  | _, a => s!"(-{a})"

private def wgslDiv : DType → String → String → String
  -- Divide in `f32` and round once, as the CPU interpreter does.
  | .f16, a, b => s!"f16(f32({a}) / f32({b}))"
  | _, a, b => s!"({a} / {b})"

/-- The little-endian bits a buffer stores for `value`. -/
private def toBits : (d : DType) → d.Host → UInt32
  | .f32, v => v.toBits
  | .f16, v => v.toBits.toUInt32
  | .i32, v => v.toUInt32
  | .u32, v => v

private def ofBits : (d : DType) → UInt32 → d.Host
  | .f32, b => Float32.ofBits b
  | .f16, b => Float16.ofBits b.toUInt16
  | .i32, b => b.toInt32
  | .u32, b => b

/-- The contents of the buffer that holds `values`. -/
def encodeData (d : DType) (values : Array d.Host) : ByteArray :=
  let bytes := values.foldl (init := .empty) fun bytes value =>
    let bits := toBits d value
    (List.range d.elemBytes).foldl (fun bytes k => bytes.push (bits >>> (8 * k).toUInt32).toUInt8)
      bytes
  (List.range (d.bufferBytes values.size - bytes.size)).foldl (fun bytes _ => bytes.push 0) bytes

def decodeData (d : DType) (count : Nat) (bytes : ByteArray) : Vector d.Host count :=
  Vector.ofFn fun i =>
    ofBits d <| (List.range d.elemBytes).foldl (init := 0) fun bits k =>
      bits ||| (bytes.get! (i.val * d.elemBytes + k)).toUInt32 <<< (8 * k).toUInt32

--
-- Kernels
--

structure Workgroups where
  x : Nat
  y : Nat := 1
  z : Nat := 1

/-- What a kernel binds at the binding of its index: an array of `dtype`, which it may write. -/
structure Binding where
  dtype : DType
  writable : Bool

/--
The dtype of a binding through which a kernel writes a buffer of `written` in place of one of
`read` that is as wide: an integer's if either is one. A float goes through an integer binding
bit for bit, but an integer through a float one need not, as a device may flush a denormal.
-/
def Binding.dtypeOver (written read : DType) : DType :=
  if written matches .f32 | .f16 then read else written

/-- A compute kernel, and how many workgroups it runs in. -/
structure Kernel where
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

/-- The declarations of `bindings`, in a kernel whose locals have `dtypes`. -/
private def header (bindings : Array Binding) (dtypes : Array DType) : List String :=
  -- `f16` is a WGSL extension, behind the device's `shader-f16` feature.
  let f16 := dtypes.contains .f16 || bindings.any (·.dtype == .f16)
  (if f16 then ["enable f16;"] else []) ++
  bindings.toList.zipIdx.map fun (binding, i) =>
    let access := if binding.writable then "read_write" else "read"
    s!"@group(0) @binding({i}) var<storage, {access}> b{i}: array<{wgslType binding.dtype}>;"

/-- Opening lines of a kernel with one invocation per element, binding `gid` to its element. -/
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

/-- `offset + Σ ((flat / stride) % dim) * pitch` over `axes`, each a `(stride, dim, pitch)`. -/
private def emitStridedIndex
    (flatVar : String)
    (offset : Nat)
    (axes : List (Nat × Nat × Nat))
  : String :=
  let terms := axes.filterMap fun (stride, dim, pitch) =>
    let coord := emitCoord flatVar stride dim
    if pitch == 0 then none
    else some (if pitch == 1 then coord else s!"({coord} * {pitch}u)")
  let terms := if offset == 0 then terms else s!"{offset}u" :: terms
  if terms.isEmpty then "0u" else " + ".intercalate terms

private def emitViewIndex
    {shape : Shape}
    (flatVar : String)
    (strides : Vector Nat shape.size)
    (view : BufferView shape)
  : String :=
  if view.contiguous then flatVar
  else emitStridedIndex flatVar view.offset <|
    (List.finRange shape.size).map fun i => (strides[i], shape[i], view.pitch[i])

private def emitOpExpr
    (d : DType)
    {k : Nat}
    (arg : Fin k → String)
  : Op k → String
  | .neg => wgslNeg d (arg 0)
  | .add => s!"({arg 0} + {arg 1})"
  | .sub => s!"({arg 0} - {arg 1})"
  | .mul => s!"({arg 0} * {arg 1})"
  | .div => wgslDiv d (arg 0) (arg 1)

private def emitReduceExpr : ReduceOp → String
  | .add => "(acc + step_val)"
  | .mul => "(acc * step_val)"
  | .max => "select(acc, step_val, acc < step_val)"
  | .min => "select(step_val, acc, acc < step_val)"

/-- `value`, which is a `held`, as a `wanted` of the same bits. -/
private def emitAs (wanted held : DType) (value : String) : String :=
  if wanted == held then value else s!"bitcast<{wgslType wanted}>({value})"

private def declared (bindings : Array Binding) (binding : Nat) : DType :=
  (bindings[binding]?.map (·.dtype)).getD .f32

/-- Element `index` of `binding` as a `dtype`, which is what the kernel that wrote it stored. -/
private def emitElement (bindings : Array Binding) (binding : Nat) (dtype : DType) (index : String)
  : String :=
  emitAs dtype (declared bindings binding) s!"b{binding}[{index}]"

/--
Store each of `writes`, a binding and the local it takes, at element `gid`. `dtypes` has the
dtype of each local.
-/
private def emitWrites
    (bindings : Array Binding)
    (dtypes : Array DType)
    (pfx : String)
    (writes : Array (Nat × LocalId))
  : List String :=
  writes.toList.map fun (binding, value) =>
    let stored := emitAs (declared bindings binding) (dtypes.getD value .f32) s!"{pfx}{value}"
    s!"  b{binding}[gid] = {stored};"

/--
`read` where every one of `conditions` holds, and 0 elsewhere. The conditions are joined without
short-circuiting: a chain of `&&` in two such selects miscompiled on an NVIDIA device.
-/
private def emitGuarded (dtype : DType) (read : String) (conditions : List String) : String :=
  if conditions.isEmpty then read
  else
    let all := " & ".intercalate (conditions.map (s!"({·})"))
    s!"select({wgslZero dtype}, {read}, {all})"

/--
The element of the buffer `source` views, which `element` reads at an index, that a view through
`axes` reads at the coordinate `coord` gives, or 0 where it reads none.
-/
private def emitScatter
    {shape inner : Shape}
    (element : String → String)
    (dtype : DType)
    (source : BufferView inner)
    (axes : View shape inner)
    (coord : Fin shape.size → String)
  : String :=
  -- Clamped, so that below the offset, where a condition fails, the unsigned difference is still 0.
  let shifted (j : Fin shape.size) :=
    let offset := (axes.axes[j]).offset
    if offset == 0 then coord j else s!"(max({coord j}, {offset}u) - {offset}u)"
  -- The coordinate of the source that axis `j` of the space says.
  let along (j : Fin shape.size) :=
    if (axes.axes[j]).step == 1 then shifted j else s!"({shifted j} / {(axes.axes[j]).step}u)"
  let conditions := (List.finRange shape.size).flatMap fun j =>
    let read := axes.axes[j]
    match read.along with
    | none => [s!"{coord j} == {read.offset}u"]
    | some axis =>
      (if read.offset == 0 then [] else [s!"{coord j} >= {read.offset}u"]) ++
      (if read.step == 1 then [] else [s!"{shifted j} % {read.step}u == 0u"]) ++
      match scatterSupplier axes axis with
      | some first =>
        if first == j then [s!"{along j} < {source.bound axis}u"]
        else [s!"{along j} == {along first}"]
      | none => []
  let terms := (List.finRange inner.size).filterMap fun axis =>
    (scatterSupplier axes axis).map fun j => s!"{along j} * {source.pitch[axis]}u"
  let index := " + ".intercalate (s!"{source.offset}u" :: terms)
  emitGuarded dtype (element index) conditions

private def emitExprLines
    {shape : Shape}
    (element : BufferId → DType → String → String)
    (indent pfx reducedVar : String)
    (loadIndex : Nat → BufferView shape → String)
    (coord : Fin shape.size → String)
    (expr : Expr shape)
  : List String :=
  let dtypes := expr.dtypes
  expr.toList.zipIdx.map fun (inst, idx) =>
    let d := dtypes[idx]?.getD .f32
    let rhs := match inst with
      | .load dtype view =>
        if view.reach == Reach.nowhere then wgslZero dtype else
        emitGuarded dtype (element view.buffer dtype (loadIndex idx view)) <|
          (List.finRange shape.size).filterMap fun i =>
            if view.bound i < shape[i] then some s!"{coord i} < {view.bound i}u" else none
      | .scatter dtype inner axes => emitScatter (element inner.buffer dtype) dtype inner axes coord
      | .const value => wgslLiteral _ value
      | .reduced _ => reducedVar
      | .op operator args => emitOpExpr d (fun i => s!"{pfx}{args[i]}") operator
      | .lt a b => s!"select(0i, 1i, {pfx}{a} < {pfx}{b})"
      | .select mask ifNonzero ifZero =>
        s!"select({pfx}{ifZero}, {pfx}{ifNonzero}, {pfx}{mask} != 0i)"
    s!"{indent}let {pfx}{idx}: {wgslType d} = {rhs};"

/-- One invocation per element of `shape`, reading through `bindingOf` and storing `writes`. -/
private def elementwiseKernel
    {shape : Shape}
    (bindings : Array Binding)
    (bindingOf : BufferId → Nat)
    (expr : Expr shape)
    (writes : Array (Nat × LocalId))
  : Kernel :=
  let strides := strides shape
  let lines := emitExprLines (emitElement bindings <| bindingOf ·) "  " "v" ""
    (fun _ => emitViewIndex "gid" strides) (fun i => emitCoord "gid" strides[i] shape[i]) expr
  { wgsl := String.intercalate "\n" (header bindings expr.dtypes ++
      flatMain shape.numel ++ lines ++ emitWrites bindings expr.dtypes "v" writes ++ ["}", ""])
    workgroups := flatWorkgroups shape.numel }

--
-- Reductions
--

private def outAxisToIn
    {inputShape : Shape}
    (kAxis : Fin inputShape.size)
    (outIdx : Fin (inputShape.eraseAxis kAxis).size)
  : Fin inputShape.size :=
  have hOut : (inputShape.eraseAxis kAxis).size = inputShape.size - 1 := by
    simp [Shape.eraseAxis]
  if h : outIdx.val < kAxis.val then
    ⟨outIdx.val, by omega⟩
  else
    ⟨outIdx.val + 1, by omega⟩

/-- Where `view` reads for output element `gid`, at index 0 of the reduced `axis`. -/
private def emitReduceViewBase
    {inputShape : Shape}
    (axis : Fin inputShape.size)
    (outStrides : Vector Nat (inputShape.eraseAxis axis).size)
    (view : BufferView inputShape)
  : String :=
  let outShape := inputShape.eraseAxis axis
  emitStridedIndex "gid" view.offset <|
    (List.finRange outShape.size).map fun j =>
      (outStrides[j], outShape[j], view.pitch[outAxisToIn axis j])

private def reduceKernel
    {inputShape : Shape}
    (bindings : Array Binding)
    (bindingOf : BufferId → Nat)
    (body : Expr inputShape)
    (folded : LocalId)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (epilogue : Expr (inputShape.eraseAxis axis))
    (writes : Array (Nat × LocalId))
  : Kernel :=
  let outShape := inputShape.eraseAxis axis
  let outStrides := strides outShape
  let accType := body.dtypes.getD folded .f32
  let ty := wgslType accType
  let element := (emitElement bindings <| bindingOf ·)
  let baseLines := body.toList.zipIdx.filterMap fun
    | (.load _ view, idx) => some s!"  let base_{idx} = {emitReduceViewBase axis outStrides view};"
    | _ => none
  let outCoord (i : Fin outShape.size) := emitCoord "gid" outStrides[i] outShape[i]
  -- The body is at the output's coordinates but along `axis`, where it is at `r`.
  let bodyCoord (r : String) (j : Fin inputShape.size) : String :=
    if j == axis then r
    else
      let out := if j.val < axis.val then j.val else j.val - 1
      emitCoord "gid" (outStrides.toArray.getD out 1) inputShape[j]
  let bodyAt (indent pfx r : String) :=
    emitExprLines element indent pfx (wgslZero accType)
      (fun idx view => s!"base_{idx} + {r} * {view.pitch[axis]}u") (bodyCoord r) body
  let initLines := bodyAt "  " "b0_" "0u"
  let loopLines := bodyAt "    " "br_" "r"
  let epiLines := emitExprLines element "  " "e" "acc" (fun _ => emitViewIndex "gid" outStrides)
    outCoord epilogue
  { wgsl := String.intercalate "\n" (header bindings (body.dtypes ++ epilogue.dtypes) ++
      flatMain outShape.numel ++ baseLines ++ initLines ++
      [ s!"  var acc: {ty} = b0_{folded};"
      , s!"  for (var r = 1u; r < {inputShape[axis]}u; r = r + 1u) \{"
      ] ++ loopLines ++
      [ s!"    let step_val: {ty} = br_{folded};"
      , s!"    acc = {emitReduceExpr operator};"
      , "  }"
      ] ++ epiLines ++ emitWrites bindings epilogue.dtypes "e" writes ++ ["}", ""])
    workgroups := flatWorkgroups outShape.numel }

--
-- Kernels of steps
--

/--
The kernel that computes `step`, if it needs one: inputs and literals need none. It binds
`bindings`, and reads and writes each buffer at the binding `bindingOf` gives it, so that a
buffer it updates in place is read through the binding it is written through.
-/
def Kernel.ofStep
    {In : DType → Shape → Type}
    (bindings : Array Binding)
    (bindingOf : BufferId → Nat)
  : Step In → Option Kernel
  | .input .. | .literal .. => none
  | .elementwise (shape := shape) expr writes =>
    if shape.numel == 0 then none else
    some (elementwiseKernel bindings bindingOf expr (resolve writes))
  | .reduce (inputShape := inputShape) body folded operator axis epilogue writes =>
    if (inputShape.eraseAxis axis).numel == 0 then none else
    some (reduceKernel bindings bindingOf body folded operator axis epilogue (resolve writes))
where
  resolve (writes : Array Write) : Array (Nat × LocalId) :=
    writes.map fun write => (bindingOf write.buffer, write.value)

/--
A kernel that copies `view` to a whole buffer at binding 0, and whether it binds the buffer that
`view` reads, at binding 1: a view that reads nowhere is all 0, and binds nothing.
-/
def Kernel.copy {shape : Shape} (d : DType) (view : BufferView shape) : Option (Kernel × Bool) :=
  let reads := view.reach != Reach.nowhere
  let bindings := #[⟨d, true⟩] ++ (if reads then #[⟨d, false⟩] else #[])
  if shape.numel == 0 then none else
  some (elementwiseKernel bindings (fun _ => 1) #[.load d view] #[(0, 0)], reads)

end Glean.Lower
