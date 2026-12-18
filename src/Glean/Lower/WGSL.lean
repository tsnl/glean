import Glean.Lower.Contraction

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

instance : WgslScalar Float16 where
  wgslType := "f16"
  zero := "0.0h"
  one := "1.0h"
  literal v := s!"bitcast<vec2<f16>>({v.toBits.toNat}u).x"
  elemBytes := 2
  bits v := v.toBits.toUInt32
  ofBits b := Float16.ofBits b.toUInt16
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

instance : WgslScalar UInt32 where
  wgslType := "u32"
  zero := "0u"
  one := "1u"
  literal v := s!"{v}u"
  elemBytes := 4
  bits := id
  ofBits := id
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

/-- A compute kernel: its output is bound at `@binding(0)`, then `inputs` in order. -/
structure Kernel where
  wgsl : String
  inputs : Array BufferId
  workgroups : Nat × Nat × Nat

private def workgroupSize : Nat := 64

/-- WebGPU's default `maxComputeWorkgroupsPerDimension`. -/
private def maxWorkgroupsPerDimension : Nat := 65535

private def ceilDiv (a b : Nat) : Nat :=
  (a + b - 1) / b

/-- One invocation per element, spilling into a second dimension past the per-dimension cap. -/
private def flatWorkgroups (numel : Nat) : Nat × Nat × Nat :=
  let groups := ceilDiv numel workgroupSize
  if groups ≤ maxWorkgroupsPerDimension then (groups, 1, 1)
  else (maxWorkgroupsPerDimension, ceilDiv groups maxWorkgroupsPerDimension, 1)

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
where
  zero := WgslScalar.zero DType
  one := WgslScalar.one DType

private def emitReduceExpr : ReduceOp → String
  | .add => "(acc + step_val)"
  | .mul => "(acc * step_val)"
  | .max => "select(acc, step_val, acc < step_val)"
  | .min => "select(step_val, acc, acc < step_val)"

private def emitExprLines
    {DType : Type}
    [WgslScalar DType]
    {shape : Shape}
    (inputs : Array BufferId)
    (indent pfx reducedVar : String)
    (loadIndex : Nat → View shape → String)
    (expr : Expr DType shape)
  : List String × String :=
  let ty := WgslScalar.wgslType DType
  let lines := expr.toList.zipIdx.map fun (inst, idx) =>
    let rhs := match inst with
      | .load view => s!"in{(inputs.idxOf? view.buffer).getD 0}[{loadIndex idx view}]"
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
    (reducedVar : String := "")
  : Kernel :=
  let inputs := expr.loadBuffers
  let (lines, result) :=
    emitExprLines inputs "  " "v" reducedVar (fun _ => emitViewIndex "gid" strides) expr
  { wgsl := String.intercalate "\n" (header (DType := DType) inputs.size ++ flatMain numel ++
      lines ++ [s!"  out_buf[gid] = {result};", "}", ""])
    inputs
    workgroups := flatWorkgroups numel }

--
-- Reductions
--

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
    (body : Expr DType inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (outNumel : Nat)
    (outStrides : Vector Nat (inputShape.eraseAxis axis).size)
    (epilogue : Expr DType (inputShape.eraseAxis axis))
  : Kernel :=
  let ty := WgslScalar.wgslType DType
  let baseLines := body.toList.zipIdx.filterMap fun
    | (.load view, idx) => some s!"  let base_{idx} = {emitReduceViewBase axis outStrides view};"
    | _ => none
  let bodyAt (indent pfx r : String) :=
    emitExprLines inputs indent pfx (WgslScalar.zero DType)
      (fun idx view => s!"base_{idx} + {r} * {view.accessor.pitch[axis]}u") body
  let (initLines, initVar) := bodyAt "  " "b0_" "0u"
  let (loopLines, loopVar) := bodyAt "    " "br_" "r"
  let (epiLines, epiResult) :=
    emitExprLines inputs "  " "e" "acc" (fun _ => emitViewIndex "gid" outStrides) epilogue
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
-- Tiled, register-blocked GEMM
--

private structure GemmTile where
  bm : Nat
  bn : Nat
  bk : Nat
  tm : Nat
  tn : Nat

private def GemmTile.threadsM (t : GemmTile) : Nat := t.bm / t.tm
private def GemmTile.threadsN (t : GemmTile) : Nat := t.bn / t.tn
private def GemmTile.workgroupThreads (t : GemmTile) : Nat := t.threadsM * t.threadsN

private def selectGemmTile (m n : Nat) : GemmTile :=
  if m <= 16 || n <= 16 then
    { bm := 16, bn := 16, bk := 16, tm := 2, tn := 2 }
  else if m <= 64 && n <= 64 then
    { bm := 32, bn := 32, bk := 16, tm := 4, tn := 4 }
  else
    { bm := 64, bn := 64, bk := 16, tm := 4, tn := 4 }

private def paddedTileStride (cols : Nat) : Nat := cols + 1

private def emitTileLoad
    {DType : Type}
    [WgslScalar DType]
    (tileName baseVar rowBaseVar colBaseVar : String)
    (slot rows cols rowBound colBound rowStride colStride wgThreads : Nat)
  : List String :=
  -- Traverse along whichever dimension is unit-stride in global memory so loads coalesce.
  let colMajor := rowStride == 1 && colStride != 1
  let (rExpr, cExpr) :=
    if colMajor then (s!"idx % {rows}u", s!"idx / {rows}u")
    else (s!"idx / {cols}u", s!"idx % {cols}u")
  [ s!"    for (var idx = tid; idx < {rows * cols}u; idx = idx + {wgThreads}u) \{"
  , s!"      let r = {rExpr};"
  , s!"      let c = {cExpr};"
  , s!"      let gRow = {rowBaseVar} + r;"
  , s!"      let gCol = {colBaseVar} + c;"
  , s!"      var v: {WgslScalar.wgslType DType} = {WgslScalar.zero DType};"
  , s!"      if (gRow < {rowBound}u && gCol < {colBound}u) \{"
  , s!"        v = in{slot}[{baseVar} + gRow * {rowStride}u + gCol * {colStride}u];"
  , "      }"
  , s!"      {tileName}[r * {paddedTileStride cols}u + c] = v;"
  , "    }"
  ]

private def gemmKernel
    {DType : Type}
    [WgslScalar DType]
    {outShape : Shape}
    (inputs : Array BufferId)
    (c : Contraction)
    (outStrides : Vector Nat outShape.size)
    (epilogue : Expr DType outShape)
  : Kernel :=
  let tile := selectGemmTile c.m c.n
  let ty := WgslScalar.wgslType DType
  let slotA := (inputs.idxOf? c.bufA).getD 0
  let slotB := (inputs.idxOf? c.bufB).getD 0
  let strideAShared := paddedTileStride tile.bk
  let strideBShared := paddedTileStride tile.bn
  let batchBase (offset : Nat) (stride : BatchAxis → Nat) :=
    emitStridedIndex "batchIdx" offset (c.batch.toList.map fun b => (b.strideOut, b.dim, stride b))
  let loadA := emitTileLoad (DType := DType) "tileA" "baseA" "tileRow" "k0"
    slotA tile.bm tile.bk c.m c.k c.strideAM c.strideAK tile.workgroupThreads
  let loadB := emitTileLoad (DType := DType) "tileB" "baseB" "k0" "tileCol"
    slotB tile.bk tile.bn c.k c.n c.strideBK c.strideBN tile.workgroupThreads
  let (epiLines, epiResult) := emitExprLines inputs "          " "e" "acc[i][j]"
    (fun _ => emitViewIndex "gid" outStrides) epilogue
  let wgsl := String.intercalate "\n" (
    header (DType := DType) inputs.size ++
    [ s!"var<workgroup> tileA: array<{ty}, {tile.bm * strideAShared}>;"
    , s!"var<workgroup> tileB: array<{ty}, {tile.bk * strideBShared}>;"
    , s!"@compute @workgroup_size({tile.threadsN}, {tile.threadsM}, 1)"
    , "fn main(@builtin(local_invocation_id) lid: vec3<u32>, " ++
        "@builtin(workgroup_id) wid: vec3<u32>) {"
    , "  let tx = lid.x;"
    , "  let ty_id = lid.y;"
    , s!"  let tid = ty_id * {tile.threadsN}u + tx;"
    , s!"  let tileCol = wid.x * {tile.bn}u;"
    , s!"  let tileRow = wid.y * {tile.bm}u;"
    , "  let batchIdx = wid.z;"
    , s!"  let baseA = {batchBase c.offsetA (·.strideA)};"
    , s!"  let baseB = {batchBase c.offsetB (·.strideB)};"
    , s!"  let outBatchBase = batchIdx * {c.m * c.n}u;"
    , s!"  var acc: array<array<{ty}, {tile.tn}>, {tile.tm}>;"
    , s!"  for (var k0 = 0u; k0 < {c.k}u; k0 = k0 + {tile.bk}u) \{"
    ] ++ loadA ++ loadB ++
    [ "    workgroupBarrier();"
    , s!"    let kLim = select({c.k}u - k0, {tile.bk}u, k0 + {tile.bk}u <= {c.k}u);"
    , "    for (var kk = 0u; kk < kLim; kk = kk + 1u) {"
    , s!"      var aReg: array<{ty}, {tile.tm}>;"
    , s!"      var bReg: array<{ty}, {tile.tn}>;"
    , s!"      for (var i = 0u; i < {tile.tm}u; i = i + 1u) \{"
    , s!"        aReg[i] = tileA[(ty_id * {tile.tm}u + i) * {strideAShared}u + kk];"
    , "      }"
    , s!"      for (var j = 0u; j < {tile.tn}u; j = j + 1u) \{"
    , s!"        bReg[j] = tileB[kk * {strideBShared}u + (tx * {tile.tn}u + j)];"
    , "      }"
    , s!"      for (var i = 0u; i < {tile.tm}u; i = i + 1u) \{"
    , s!"        for (var j = 0u; j < {tile.tn}u; j = j + 1u) \{"
    , "          acc[i][j] = acc[i][j] + aReg[i] * bReg[j];"
    , "        }"
    , "      }"
    , "    }"
    , "    workgroupBarrier();"
    , "  }"
    , s!"  for (var i = 0u; i < {tile.tm}u; i = i + 1u) \{"
    , s!"    let row = tileRow + ty_id * {tile.tm}u + i;"
    , s!"    if (row < {c.m}u) \{"
    , s!"      for (var j = 0u; j < {tile.tn}u; j = j + 1u) \{"
    , s!"        let col = tileCol + tx * {tile.tn}u + j;"
    , s!"        if (col < {c.n}u) \{"
    , s!"          let gid = outBatchBase + row * {c.n}u + col;"
    ] ++ epiLines ++
    [ s!"          out_buf[gid] = {epiResult};"
    , "        }"
    , "      }"
    , "    }"
    , "  }"
    , "}"
    , ""
    ])
  { wgsl, inputs, workgroups := (ceilDiv c.n tile.bn, ceilDiv c.m tile.bm, c.batchNumel) }

--
-- Kernels of lowered operations
--

/-- The kernel that computes `op`'s buffer, if it needs one: inputs and literals are uploaded. -/
def Kernel.ofOp
    {In : Shape → Type}
    {DType : Type}
    [WgslScalar DType]
    {shape : Shape}
    (numel : Nat)
    (strides : Vector Nat shape.size)
    (op : LowerOp In DType shape)
  : Except String (Option Kernel) :=
  if numel == 0 then pure none else
  let inputs := op.loadBuffers
  match op with
  | .input _ | .literal _ => pure none
  | .elementwise expr => pure (some (elementwiseKernel expr numel strides))
  | .reduce (inputShape := inputShape) body operator axis _ _ _ epilogue => do
    if inputShape[axis] == 0 then
      let empty ← emptyReduction (DType := DType) operator
      pure (some (elementwiseKernel epilogue numel strides empty))
    else
      let contraction := (matchContraction body operator axis).filter
        (·.batchNumel ≤ maxWorkgroupsPerDimension)
      pure <| some <| match contraction with
        | some c => gemmKernel inputs c strides epilogue
        | none => reduceKernel inputs body operator axis numel strides epilogue

end Glean.Lower
