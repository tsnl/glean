import Glean.Lower.IR

namespace Glean.Lower

--
-- WGSL scalar types
--

/-- How a host scalar type is written in WGSL and stored, little-endian, in a buffer. -/
class WgslScalar (α : Type) where
  wgslType : String
  zero : String
  one : String
  literal : α → String
  elemBytes : Nat
  bits : α → UInt32
  ofBits : UInt32 → α
  /-- The bits of an element that are set in some nonzero value: all but a float's sign. -/
  nonzeroMask : Nat
  neg : String → String := fun a => s!"(-{a})"
  div : String → String → String := fun a b => s!"({a} / {b})"

instance : WgslScalar Float32 where
  wgslType := "f32"
  zero := "0.0f"
  one := "1.0f"
  literal v := s!"bitcast<f32>({v.toBits}u)"
  elemBytes := 4
  bits := Float32.toBits
  ofBits := Float32.ofBits
  nonzeroMask := 0x7fffffff

instance : WgslScalar Float16 where
  wgslType := "f16"
  zero := "0.0h"
  one := "1.0h"
  literal v := s!"bitcast<vec2<f16>>({v.toBits.toNat}u).x"
  elemBytes := 2
  bits v := v.toBits.toUInt32
  ofBits b := Float16.ofBits b.toUInt16
  nonzeroMask := 0x7fff
  -- Divide in `f32` and round once, as the CPU interpreter does.
  div a b := s!"f16(f32({a}) / f32({b}))"

instance : WgslScalar Int32 where
  wgslType := "i32"
  zero := "0i"
  one := "1i"
  literal v := s!"bitcast<i32>({v.toUInt32}u)"
  elemBytes := 4
  bits := Int32.toUInt32
  ofBits := UInt32.toInt32
  nonzeroMask := 0xffffffff

instance : WgslScalar UInt32 where
  wgslType := "u32"
  zero := "0u"
  one := "1u"
  literal v := s!"{v}u"
  elemBytes := 4
  bits := id
  ofBits := id
  nonzeroMask := 0xffffffff
  neg a := s!"(0u - {a})"

/-- A buffer of `numel` elements: a positive multiple of 4 bytes, as WebGPU binds and copies. -/
def WgslScalar.bufferBytes (α : Type) [WgslScalar α] (numel : Nat) : Nat :=
  max 4 ((numel * WgslScalar.elemBytes α + 3) / 4 * 4)

/-- The contents of the buffer that holds `values`. -/
def WgslScalar.encode {α : Type} [WgslScalar α] (values : Array α) : ByteArray :=
  let width := WgslScalar.elemBytes α
  let bytes := values.foldl (init := .empty) fun bytes value =>
    let bits := WgslScalar.bits value
    (List.range width).foldl (fun bytes k => bytes.push (bits >>> (8 * k).toUInt32).toUInt8) bytes
  (List.range (bufferBytes α values.size - bytes.size)).foldl (fun bytes _ => bytes.push 0) bytes

def WgslScalar.decode
    {α : Type}
    [WgslScalar α]
    (count : Nat)
    (bytes : ByteArray)
  : Vector α count :=
  let width := WgslScalar.elemBytes α
  Vector.ofFn fun i =>
    WgslScalar.ofBits <| (List.range width).foldl (init := 0) fun bits k =>
      bits ||| (bytes.get! (i.val * width + k)).toUInt32 <<< (8 * k).toUInt32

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

private def header {DType : Type} [WgslScalar DType] (numInputs : Nat) : List String :=
  let ty := WgslScalar.wgslType DType
  -- `f16` is a WGSL extension, behind the device's `shader-f16` feature.
  (if ty == "f16" then ["enable f16;"] else []) ++
  [ s!"@group(0) @binding(0) var<storage, read_write> out_buf: array<{ty}>;" ] ++
  (List.range numInputs).map fun i =>
    s!"@group(0) @binding({i + 1}) var<storage, read> in{i}: array<{ty}>;"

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
    {DType : Type}
    [WgslScalar DType]
    {k : Nat}
    (arg : Fin k → String)
  : Op k → String
  | .neg => WgslScalar.neg DType (arg 0)
  | .abs => s!"select({arg 0}, {WgslScalar.neg DType (arg 0)}, {arg 0} < {zero})"
  | .relu => s!"select({zero}, {arg 0}, {zero} < {arg 0})"
  | .step => s!"select({zero}, {one}, {zero} < {arg 0})"
  | .sign =>
    let negative := s!"select({zero}, {WgslScalar.neg DType one}, {arg 0} < {zero})"
    s!"select({negative}, {one}, {zero} < {arg 0})"
  | .add => s!"({arg 0} + {arg 1})"
  | .sub => s!"({arg 0} - {arg 1})"
  | .mul => s!"({arg 0} * {arg 1})"
  | .div => WgslScalar.div DType (arg 0) (arg 1)
  | .lt => s!"select({zero}, {one}, {arg 0} < {arg 1})"
where
  zero := WgslScalar.zero DType
  one := WgslScalar.one DType

private def emitReduceExpr : ReduceOp → String
  | .add => "(acc + step_val)"
  | .mul => "(acc * step_val)"
  | .max => "select(acc, step_val, acc < step_val)"
  | .min => "select(step_val, acc, acc < step_val)"

/-- The buffers `loads` names that a kernel binds as inputs: all but the one it updates in place. -/
private def kernelInputs (loads : Array BufferId) (inPlace : Option BufferId) : Array BufferId :=
  loads.filter (some · != inPlace)

/-- The WGSL array a kernel reads `buffer` from. -/
private def bufferSource
    (inputs : Array BufferId)
    (inPlace : Option BufferId)
    (buffer : BufferId)
  : String :=
  if inPlace == some buffer then "out_buf" else s!"in{(inputs.idxOf? buffer).getD 0}"

private def emitExprLines
    {DType : Type}
    [WgslScalar DType]
    {shape : Shape}
    (source : BufferId → String)
    (indent pfx reducedVar : String)
    (loadIndex : Nat → View shape → String)
    (expr : Expr DType shape)
  : List String × String :=
  let ty := WgslScalar.wgslType DType
  let lines := expr.toList.zipIdx.map fun (inst, idx) =>
    let rhs := match inst with
      | .load view => s!"{source view.buffer}[{loadIndex idx view}]"
      | .const value => WgslScalar.literal value
      | .reduced => reducedVar
      | .op operator args => emitOpExpr (DType := DType) (fun i => s!"{pfx}{args i}") operator
    s!"{indent}let {pfx}{idx}: {ty} = {rhs};"
  (lines, s!"{pfx}{expr.size - 1}")

/-- One invocation per element of `expr`, with `reducedVar` standing for any `.reduced`. -/
private def elementwiseKernel
    {DType : Type}
    [WgslScalar DType]
    {shape : Shape}
    (expr : Expr DType shape)
    (numel : Nat)
    (strides : Vector Nat shape.size)
    (inPlace : Option BufferId)
    (reducedVar : String := "")
  : Kernel :=
  let inputs := kernelInputs expr.loadBuffers inPlace
  let (lines, result) := emitExprLines (bufferSource inputs inPlace) "  " "v" reducedVar
    (fun _ => emitViewIndex "gid" strides) expr
  { wgsl := String.intercalate "\n" (header (DType := DType) inputs.size ++ flatMain numel ++
      lines ++ [s!"  out_buf[gid] = {result};", "}", ""])
    inputs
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

private def emptyReduction {DType : Type} [WgslScalar DType] : ReduceOp → Except String String
  | .add => pure (WgslScalar.zero DType)
  | .mul => pure (WgslScalar.one DType)
  | .max => throw "cannot reduce max over a size-0 axis"
  | .min => throw "cannot reduce min over a size-0 axis"

private def reduceKernel
    {DType : Type}
    [WgslScalar DType]
    {inputShape : Shape}
    (inputs : Array BufferId)
    (inPlace : Option BufferId)
    (body : Expr DType inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (outNumel : Nat)
    (outStrides : Vector Nat (inputShape.eraseAxis axis).size)
    (epilogue : Expr DType (inputShape.eraseAxis axis))
  : Kernel :=
  let ty := WgslScalar.wgslType DType
  let source := bufferSource inputs inPlace
  let baseLines := body.toList.zipIdx.filterMap fun
    | (.load view, idx) => some s!"  let base_{idx} = {emitReduceViewBase axis outStrides view};"
    | _ => none
  let bodyAt (indent pfx r : String) :=
    emitExprLines source indent pfx (WgslScalar.zero DType)
      (fun idx view => s!"base_{idx} + {r} * {view.accessor.pitch[axis]}u") body
  let (initLines, initVar) := bodyAt "  " "b0_" "0u"
  let (loopLines, loopVar) := bodyAt "    " "br_" "r"
  let (epiLines, epiResult) :=
    emitExprLines source "  " "e" "acc" (fun _ => emitViewIndex "gid" outStrides) epilogue
  { wgsl := String.intercalate "\n" (header (DType := DType) inputs.size ++ flatMain outNumel ++
      baseLines ++ initLines ++
      [ s!"  var acc: {ty} = {initVar};"
      , s!"  for (var r = 1u; r < {inputShape[axis]}u; r = r + 1u) \{"
      ] ++ loopLines ++
      [ s!"    let step_val: {ty} = {loopVar};"
      , s!"    acc = {emitReduceExpr operator};"
      , "  }"
      ] ++ epiLines ++ [s!"  out_buf[gid] = {epiResult};", "}", ""])
    inputs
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
    {In : Shape → Type}
    {DType : Type}
    [WgslScalar DType]
    {shape : Shape}
    (numel : Nat)
    (strides : Vector Nat shape.size)
    (op : LowerOp In DType shape)
    (inPlace : Option BufferId)
  : Except String (Option Kernel) :=
  if numel == 0 then pure none else
  match op with
  | .input _ | .literal _ | .param => pure none
  | .elementwise expr => pure (some (elementwiseKernel expr numel strides inPlace))
  | .reduce (inputShape := inputShape) body operator axis _ _ _ epilogue => do
    if inputShape[axis] == 0 then
      let empty ← emptyReduction (DType := DType) operator
      pure (some (elementwiseKernel epilogue numel strides inPlace empty))
    else
      let inputs := kernelInputs op.loadBuffers inPlace
      pure (some (reduceKernel inputs inPlace body operator axis numel strides epilogue))

end Glean.Lower
