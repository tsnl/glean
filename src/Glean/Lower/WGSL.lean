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

/--
A compute kernel: its output is bound at `@binding(0)`, then `inputs` in order. A kernel that
updates a buffer in place reads it through the output's binding, so it is not among `inputs`.
-/
structure Kernel where
  wgsl : String
  inputs : Array BufferId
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

/-- The bindings of a kernel into a buffer of dtype `out` from `inputs`, which use `dtypes`. -/
private def header (out : DType) (inputs : Array (BufferId × DType)) (dtypes : Array DType)
  : List String :=
  -- `f16` is a WGSL extension, behind the device's `shader-f16` feature.
  (if dtypes.contains .f16 then ["enable f16;"] else []) ++
  [ s!"@group(0) @binding(0) var<storage, read_write> out_buf: array<{wgslType out}>;" ] ++
  inputs.toList.zipIdx.map fun ((_, d), i) =>
    s!"@group(0) @binding({i + 1}) var<storage, read> in{i}: array<{wgslType d}>;"

/-- Opening lines of a kernel with one invocation per element, binding `gid` to its element. -/
private def flatMain (numel : Nat) : List String :=
  [ s!"@compute @workgroup_size({workgroupSize})"
  , "fn main(@builtin(global_invocation_id) gid3: vec3<u32>, " ++
      "@builtin(num_workgroups) nwg: vec3<u32>) {"
  , s!"  let gid = gid3.x + gid3.y * nwg.x * {workgroupSize}u;"
  , s!"  if (gid >= {numel}u) \{ return; }"
  ]

/-- `offset + Σ ((flat / stride) % dim) * pitch` over `axes`, each a `(stride, dim, pitch)`. -/
private def emitStridedIndex
    (flatVar : String)
    (offset : Nat)
    (axes : List (Nat × Nat × Nat))
  : String :=
  let terms := axes.filterMap fun (stride, dim, pitch) =>
    let coord :=
      if stride == 1 then s!"({flatVar} % {dim}u)" else s!"(({flatVar} / {stride}u) % {dim}u)"
    if pitch == 0 then none
    else some (if pitch == 1 then coord else s!"({coord} * {pitch}u)")
  let terms := if offset == 0 then terms else s!"{offset}u" :: terms
  if terms.isEmpty then "0u" else " + ".intercalate terms

private def emitViewIndex
    {shape : Shape}
    (flatVar : String)
    (strides : Vector Nat shape.size)
    (view : View shape)
  : String :=
  if view.contiguous then flatVar
  else emitStridedIndex flatVar view.accessor.offset <|
    (List.finRange shape.size).map fun i => (strides[i], shape[i], view.accessor.pitch[i])

private def emitOpExpr
    (d : DType)
    {k : Nat}
    (arg : Fin k → String)
  : Op k → String
  | .neg => wgslNeg d (arg 0)
  | .abs => s!"select({arg 0}, {wgslNeg d (arg 0)}, {arg 0} < {zero})"
  | .relu => s!"select({zero}, {arg 0}, {zero} < {arg 0})"
  | .step => s!"select({zero}, {one}, {zero} < {arg 0})"
  | .sign =>
    let negative := s!"select({zero}, {wgslNeg d one}, {arg 0} < {zero})"
    s!"select({negative}, {one}, {zero} < {arg 0})"
  | .add => s!"({arg 0} + {arg 1})"
  | .sub => s!"({arg 0} - {arg 1})"
  | .mul => s!"({arg 0} * {arg 1})"
  | .div => wgslDiv d (arg 0) (arg 1)
  | .lt => s!"select({zero}, {one}, {arg 0} < {arg 1})"
where
  zero := wgslZero d
  one := wgslOne d

private def emitReduceExpr : ReduceOp → String
  | .add => "(acc + step_val)"
  | .mul => "(acc * step_val)"
  | .max => "select(acc, step_val, acc < step_val)"
  | .min => "select(step_val, acc, acc < step_val)"

/-- The buffers `loads` names that a kernel binds as inputs: all but the one it updates in place. -/
private def kernelInputs
    (loads : Array (BufferId × DType))
    (inPlace : Option BufferId)
  : Array (BufferId × DType) :=
  loads.filter (some ·.1 != inPlace)

/-- The WGSL array a kernel reads `buffer` from. -/
private def bufferSource
    (inputs : Array (BufferId × DType))
    (inPlace : Option BufferId)
    (buffer : BufferId)
  : String :=
  if inPlace == some buffer then "out_buf" else s!"in{(inputs.findIdx? (·.1 == buffer)).getD 0}"

/--
`x` of dtype `source` as a value of dtype `target`, as `DType.cast` takes it. WGSL clamps a float
to the floats within an integer's range, the largest of which is below its maximum, so a float
past that range takes the maximum here.
-/
private def emitCast (source target : DType) (x : String) : String :=
  let converted := s!"{wgslType target}({x})"
  match decide source.Integral, target with
  | false, .i32 => s!"select({converted}, 2147483647i, f32({x}) >= 2147483648.0f)"
  | false, .u32 => s!"select({converted}, 4294967295u, f32({x}) >= 4294967296.0f)"
  | _, _ => converted

private def emitExprLines
    {shape : Shape}
    (source : BufferId → String)
    (indent pfx reducedVar : String)
    (loadIndex : Nat → View shape → String)
    (expr : Expr shape)
  : List String × String :=
  let dtypes := expr.dtypes
  let lines := expr.toList.zipIdx.map fun (inst, idx) =>
    let d := dtypes[idx]?.getD .f32
    let rhs := match inst with
      | .load _ view => s!"{source view.buffer}[{loadIndex idx view}]"
      | .const value => wgslLiteral _ value
      | .reduced _ => reducedVar
      | .op operator args => emitOpExpr d (fun i => s!"{pfx}{args i}") operator
      | .cast dtype arg => emitCast (dtypes[arg]?.getD .f32) dtype s!"{pfx}{arg}"
    s!"{indent}let {pfx}{idx}: {wgslType d} = {rhs};"
  (lines, s!"{pfx}{expr.size - 1}")

/-- One invocation per element of `expr`, with `reducedVar` standing for any `.reduced`. -/
private def elementwiseKernel
    {shape : Shape}
    (out : DType)
    (expr : Expr shape)
    (numel : Nat)
    (strides : Vector Nat shape.size)
    (inPlace : Option BufferId)
    (reducedVar : String := "")
  : Kernel :=
  let inputs := kernelInputs expr.loads inPlace
  let (lines, result) := emitExprLines (bufferSource inputs inPlace) "  " "v" reducedVar
    (fun _ => emitViewIndex "gid" strides) expr
  { wgsl := String.intercalate "\n" (header out inputs (expr.dtypes.push out) ++
      flatMain numel ++ lines ++ [s!"  out_buf[gid] = {result};", "}", ""])
    inputs := inputs.map (·.1)
    workgroups := flatWorkgroups numel }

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
    (view : View inputShape)
  : String :=
  let outShape := inputShape.eraseAxis axis
  emitStridedIndex "gid" view.accessor.offset <|
    (List.finRange outShape.size).map fun j =>
      (outStrides[j], outShape[j], view.accessor.pitch[outAxisToIn axis j])

private def emptyReduction (d : DType) : ReduceOp → Except String String
  | .add => pure (wgslZero d)
  | .mul => pure (wgslOne d)
  | .max => throw "cannot reduce max over a size-0 axis"
  | .min => throw "cannot reduce min over a size-0 axis"

private def reduceKernel
    {inputShape : Shape}
    (out : DType)
    (inputs : Array (BufferId × DType))
    (inPlace : Option BufferId)
    (body : Expr inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (outNumel : Nat)
    (outStrides : Vector Nat (inputShape.eraseAxis axis).size)
    (epilogue : Expr (inputShape.eraseAxis axis))
  : Kernel :=
  let accType := body.dtypes.back?.getD out
  let ty := wgslType accType
  let source := bufferSource inputs inPlace
  let baseLines := body.toList.zipIdx.filterMap fun
    | (.load _ view, idx) => some s!"  let base_{idx} = {emitReduceViewBase axis outStrides view};"
    | _ => none
  let bodyAt (indent pfx r : String) :=
    emitExprLines source indent pfx (wgslZero accType)
      (fun idx view => s!"base_{idx} + {r} * {view.accessor.pitch[axis]}u") body
  let (initLines, initVar) := bodyAt "  " "b0_" "0u"
  let (loopLines, loopVar) := bodyAt "    " "br_" "r"
  let (epiLines, epiResult) :=
    emitExprLines source "  " "e" "acc" (fun _ => emitViewIndex "gid" outStrides) epilogue
  let dtypes := (body.dtypes ++ epilogue.dtypes).push out
  { wgsl := String.intercalate "\n" (header out inputs dtypes ++ flatMain outNumel ++
      baseLines ++ initLines ++
      [ s!"  var acc: {ty} = {initVar};"
      , s!"  for (var r = 1u; r < {inputShape[axis]}u; r = r + 1u) \{"
      ] ++ loopLines ++
      [ s!"    let step_val: {ty} = {loopVar};"
      , s!"    acc = {emitReduceExpr operator};"
      , "  }"
      ] ++ epiLines ++ [s!"  out_buf[gid] = {epiResult};", "}", ""])
    inputs := inputs.map (·.1)
    workgroups := flatWorkgroups outNumel }

--
-- Kernels of lowered operations
--

/--
The kernel that computes `op`'s buffer, if it needs one: inputs and literals are uploaded, and a
block's parameters are assigned by jumps. With `inPlace`, the output's buffer starts as that
operand, which `op` updates in place.
-/
def Kernel.ofOp
    {In : DType → Shape → Type}
    {d : DType}
    {shape : Shape}
    (numel : Nat)
    (strides : Vector Nat shape.size)
    (op : LowerOp In d shape)
    (inPlace : Option BufferId)
  : Except String (Option Kernel) :=
  if numel == 0 then pure none else
  match op with
  | .input _ | .literal _ | .param => pure none
  | .elementwise expr => pure (some (elementwiseKernel d expr numel strides inPlace))
  | .reduce (inputShape := inputShape) body operator axis _ _ _ epilogue => do
    if inputShape[axis] == 0 then
      let empty ← emptyReduction (body.dtypes.back?.getD d) operator
      pure (some (elementwiseKernel d epilogue numel strides inPlace empty))
    else
      pure (some (reduceKernel d (kernelInputs op.loads inPlace) inPlace body operator axis numel
        strides epilogue))

end Glean.Lower
