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

/-- The contents of the buffer that holds `values`: the bits of each, little-endian. -/
def encodeData (d : DType) (values : Array d.Host) : ByteArray :=
  let bytes := values.foldl (init := .empty) fun bytes value =>
    let bits := Datatype.toBits value
    (List.range d.elemBytes).foldl (fun bytes k => bytes.push (bits >>> (8 * k).toUInt32).toUInt8)
      bytes
  (List.range (d.bufferBytes values.size - bytes.size)).foldl (fun bytes _ => bytes.push 0) bytes

def decodeData (d : DType) (count : Nat) (bytes : ByteArray) : Vector d.Host count :=
  Vector.ofFn fun i =>
    Datatype.ofBits <| (List.range d.elemBytes).foldl (init := 0) fun bits k =>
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

/--
The declarations of `bindings`, in a kernel whose locals have `dtypes`. The binding `summed`, if
any, holds the bits of what a scatter adds to, as atomic words.
-/
private def header
    (bindings : Array Binding)
    (dtypes : Array DType)
    (summed : Option Nat := none)
  : List String :=
  -- `f16` is a WGSL extension, behind the device's `shader-f16` feature.
  let f16 := dtypes.contains .f16 || bindings.any (·.dtype == .f16)
  (if f16 then ["enable f16;"] else []) ++
  bindings.toList.zipIdx.map fun (binding, i) =>
    let access := if binding.writable then "read_write" else "read"
    let element := if summed == some i then "atomic<u32>" else wgslType binding.dtype
    s!"@group(0) @binding({i}) var<storage, {access}> b{i}: array<{element}>;"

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

/-- `value`, which is a `held`, as a `wanted` of the same bits. -/
private def emitAs (wanted held : DType) (value : String) : String :=
  if wanted == held then value else s!"bitcast<{wgslType wanted}>({value})"

/--
`value`, a `d`, as the nearest `f32`, and back: toward zero for an integer, which saturates at
the ends of its range as `Datatype.ofFloat` does, where WGSL stops at the last `f32` inside it.
WGSL does not say what a NaN makes as an integer, or a value past the range of `f16` as one, where
`Datatype.ofFloat` gives 0 and an infinity.
-/
private def emitToF32 (d : DType) (value : String) : String :=
  if d == .f32 then value else s!"f32({value})"

private def emitOfF32 (d : DType) (value : String) : String :=
  match d with
  | .f32 => value
  | .f16 => s!"f16({value})"
  | .i32 => s!"select(i32({value}), 2147483647i, {value} >= 2147483648.0f)"
  | .u32 => s!"select(u32({value}), 4294967295u, {value} >= 4294967296.0f)"

/-- `value`, a `held`, as the nearest `wanted`, as `Datatype.ofFloat` of `Datatype.toFloat` is. -/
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

private def emitOpExpr
    (d : DType)
    {k : Nat}
    (arg : Fin k → String)
  : Op k → String
  | .neg => wgslNeg d (arg 0)
  -- In `f32`, as the CPU interpreter does.
  | .exp => emitOfF32 d s!"exp({emitToF32 d (arg 0)})"
  | .sqrt => emitOfF32 d s!"sqrt({emitToF32 d (arg 0)})"
  | .add => s!"({arg 0} + {arg 1})"
  | .sub => s!"({arg 0} - {arg 1})"
  | .mul => s!"({arg 0} * {arg 1})"
  | .div => wgslDiv d (arg 0) (arg 1)

private def emitReduceExpr : ReduceOp → String
  | .add => "(acc + step_val)"
  | .mul => "(acc * step_val)"
  | .max => "select(acc, step_val, acc < step_val)"
  | .min => "select(step_val, acc, acc < step_val)"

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
      | .gather dtype buffer numel index =>
        let index := s!"u32({pfx}{index})"
        emitGuarded dtype (element buffer dtype index) [s!"{index} < {numel}u"]
      | .const value => wgslLiteral _ value
      | .coord axis => s!"i32({coord axis})"
      | .convert how dtype value =>
        let held := dtypes[value]?.getD .f32
        match how with
        | .value => emitNearest dtype held s!"{pfx}{value}"
        | .bits => emitBits dtype held s!"{pfx}{value}"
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
-- Scatters
--

/-- The lines that add `value`, a `d`, to the element at `index` of `summed`, an atomic word. -/
private def emitAtomicAdd (d : DType) (summed value : String) : List String :=
  match d with
  | .i32 | .u32 => [s!"    atomicAdd(&{summed}, {emitAs .u32 d value});"]
  -- Floats have no atomic sum, so one swaps in a new sum until no other has changed the old one.
  | _ =>
    [ s!"    var old = atomicLoad(&{summed});"
    , "    loop {"
    , s!"      let sum = bitcast<u32>(bitcast<{wgslType d}>(old) + {value});"
    , s!"      let swapped = atomicCompareExchangeWeak(&{summed}, old, sum);"
    , "      if (swapped.exchanged) { break; }"
    , "      old = swapped.old_value;"
    , "    }"
    ]

/--
One invocation per element of `shape`, adding its local `value` to the element of binding
`summed`, which has `numel` of them, at its local `index`.
-/
private def scatterKernel
    {shape : Shape}
    (bindings : Array Binding)
    (bindingOf : BufferId → Nat)
    (expr : Expr shape)
    (value index : LocalId)
    (summed numel : Nat)
  : Kernel :=
  let strides := strides shape
  let dtypes := expr.dtypes
  let lines := emitExprLines (emitElement bindings <| bindingOf ·) "  " "v" ""
    (fun _ => emitViewIndex "gid" strides) (fun i => emitCoord "gid" strides[i] shape[i]) expr
  let add := emitAtomicAdd (dtypes.getD value .f32) s!"b{summed}[at]" s!"v{value}"
  { wgsl := String.intercalate "\n" (header bindings dtypes (some summed) ++
      flatMain shape.numel ++ lines ++
      [s!"  let at = u32(v{index});", s!"  if (at < {numel}u) \{"] ++ add ++ ["  }", "}", ""])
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
    simp [Shape.eraseAxis_eq]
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

/-- A kernel that sets the `numel` elements at binding 0 to 0, whatever their dtype. -/
private def Kernel.zeros (numel : Nat) : Kernel :=
  elementwiseKernel (shape := #[numel]) #[⟨.u32, true⟩] (fun _ => 0) #[.const (0 : UInt32)]
    #[(0, 0)]

/--
The kernels that compute `step`, in the order they run, each with those of `bindings` it binds, in
its own order: inputs and literals need none, and a scatter clears its buffer before it adds to
it. A kernel reads and writes each buffer at the binding `bindingOf` gives it, so that a buffer it
updates in place is read through the binding it is written through.
-/
def Kernel.ofStep
    {In : DType → Shape → Type}
    (bindings : Array Binding)
    (bindingOf : BufferId → Nat)
  : Step In → Array (Kernel × Array Nat)
  | .input .. | .literal .. => #[]
  | .scatter (shape := shape) expr value index buffer numel =>
    let summed := bindingOf buffer
    (unlessEmpty numel (Kernel.zeros numel) #[summed]) ++
      unlessEmpty shape.numel
        (scatterKernel bindings bindingOf expr value index summed numel) all
  | .elementwise (shape := shape) expr writes =>
    unlessEmpty shape.numel (elementwiseKernel bindings bindingOf expr (resolve writes)) all
  | .reduce (inputShape := inputShape) body folded operator axis epilogue writes =>
    unlessEmpty (inputShape.eraseAxis axis).numel
      (reduceKernel bindings bindingOf body folded operator axis epilogue (resolve writes)) all
where
  resolve (writes : Array Write) : Array (Nat × LocalId) :=
    writes.map fun write => (bindingOf write.buffer, write.value)
  all : Array Nat :=
    Array.range bindings.size
  /-- `kernel`, unless it is over no element. -/
  unlessEmpty (numel : Nat) (kernel : Kernel) (bound : Array Nat) : Array (Kernel × Array Nat) :=
    if numel == 0 then #[] else #[(kernel, bound)]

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
