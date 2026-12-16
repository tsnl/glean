import Glean.Lower.Contraction
import Glean.Lower.Program
import Glean.Tensor.Float

namespace Glean.Lower.Vulkan

open Glean.Tensor Glean.Lower

--
-- Opaque Vulkan handles
--

private opaque ContextPointed : NonemptyType
def Context : Type := ContextPointed.type
instance : Nonempty Context := ContextPointed.property

private opaque BufferPointed : NonemptyType
def Buffer : Type := BufferPointed.type
instance : Nonempty Buffer := BufferPointed.property

private opaque GraphBuilderPointed : NonemptyType
def GraphBuilder : Type := GraphBuilderPointed.type
instance : Nonempty GraphBuilder := GraphBuilderPointed.property

private opaque GraphPointed : NonemptyType
def Graph : Type := GraphPointed.type
instance : Nonempty Graph := GraphPointed.property

--
-- Context
--

@[extern "glean_vk_context_create"]
opaque Context.create : IO Context

@[extern "glean_vk_context_device_name"]
opaque Context.deviceName (ctx : @& Context) : IO String

--
-- Memory-mapped buffer
--

@[extern "glean_vk_buffer_alloc"]
opaque Context.allocBuffer (ctx : @& Context) (byteSize : USize) : IO Buffer

@[extern "glean_vk_buffer_alloc_device"]
opaque Context.allocDeviceBuffer (ctx : @& Context) (byteSize : USize) : IO Buffer

@[extern "glean_vk_buffer_byte_size"]
opaque Buffer.byteSize (buf : @& Buffer) : USize

@[extern "glean_vk_buffer_write_bytes"]
opaque Buffer.writeBytes (buf : @& Buffer) (bytes : @& ByteArray) : IO Unit

@[extern "glean_vk_buffer_read_bytes"]
opaque Buffer.readBytes (buf : @& Buffer) : IO ByteArray

@[extern "glean_vk_buffer_write_f32"]
opaque Buffer.writeFloat32 (buf : @& Buffer) (data : @& Array Float32) : IO Unit

@[extern "glean_vk_buffer_read_f32"]
opaque Buffer.readFloat32 (buf : @& Buffer) (count : USize) : IO (Array Float32)

@[extern "glean_vk_buffer_write_u32"]
opaque Buffer.writeUInt32 (buf : @& Buffer) (data : @& Array UInt32) : IO Unit

@[extern "glean_vk_buffer_read_u32"]
opaque Buffer.readUInt32 (buf : @& Buffer) (count : USize) : IO (Array UInt32)

@[extern "glean_vk_buffer_write_u16"]
opaque Buffer.writeUInt16 (buf : @& Buffer) (data : @& Array UInt16) : IO Unit

@[extern "glean_vk_buffer_read_u16"]
opaque Buffer.readUInt16 (buf : @& Buffer) (count : USize) : IO (Array UInt16)

--
-- Explicit compute graph
--

@[extern "glean_vk_graph_builder_new"]
opaque Context.newGraph (ctx : @& Context) : IO GraphBuilder

@[extern "glean_vk_graph_builder_add_dispatch"]
opaque GraphBuilder.addDispatch
    (gb : @& GraphBuilder)
    (glsl : @& String)
    (buffers : @& Array Buffer)
    (groupsX groupsY groupsZ : UInt32)
  : IO Unit

@[extern "glean_vk_graph_builder_finalize"]
opaque GraphBuilder.finalize (gb : @& GraphBuilder) : IO Graph

@[extern "glean_vk_graph_dispatch"]
opaque Graph.dispatch (graph : @& Graph) : IO Unit

--
-- GPU scalar mapping
--

class GpuScalar (DType : Type) where
  glslExtensions : List String := []
  glslPreamble : List String := []
  glslStorageType : String
  glslType : String
  glslZero : String
  glslOne : String
  glslConst : DType → String
  glslLoad : String → String := id
  glslStore : String → String := id
  glslRound : String → String := id
  glslDiv : String → String → String := fun a b => s!"({a} / {b})"
  elemBytes : Nat
  writeBuffer : Buffer → Array DType → IO Unit
  readBuffer : Buffer → USize → IO (Array DType)

instance : GpuScalar Float32 where
  glslStorageType := "float"
  glslType := "float"
  glslZero := "0.0"
  glslOne := "1.0"
  glslConst v := s!"uintBitsToFloat({v.toBits}u)"
  elemBytes := 4
  writeBuffer := Buffer.writeFloat32
  readBuffer := Buffer.readFloat32

instance : GpuScalar Float16 where
  glslExtensions :=
    [ "#extension GL_EXT_shader_16bit_storage : require"
    , "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require"
    , "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require"
    ]
  glslStorageType := "float16_t"
  glslType := "float16_t"
  glslZero := "float16_t(0.0)"
  glslOne := "float16_t(1.0)"
  glslConst v := s!"uint16BitsToFloat16(uint16_t({v.toBits.toNat}u))"
  glslDiv a b := s!"float16_t(float({a}) / float({b}))"
  elemBytes := 2
  writeBuffer buf arr := buf.writeUInt16 (arr.map Float16.toBits)
  readBuffer buf n := do
    let raw ← buf.readUInt16 n
    pure (raw.map Float16.ofBits)

private def bfloat16Preamble : List String :=
  [ "float bf16_to_f32(uint16_t bits) {"
  , "  return uintBitsToFloat(uint(bits) << 16u);"
  , "}"
  , "uint16_t f32_to_bf16(float x) {"
  , "  uint u = floatBitsToUint(x);"
  , "  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {"
  , "    return uint16_t((u >> 16u) | 0x0040u);"
  , "  }"
  , "  uint lsb = (u >> 16u) & 1u;"
  , "  return uint16_t((u + 0x7FFFu + lsb) >> 16u);"
  , "}"
  , "float bf16_round(float x) {"
  , "  return bf16_to_f32(f32_to_bf16(x));"
  , "}"
  ]

instance : GpuScalar BFloat16 where
  glslExtensions :=
    [ "#extension GL_EXT_shader_16bit_storage : require"
    , "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require"
    ]
  glslPreamble := bfloat16Preamble
  glslStorageType := "uint16_t"
  glslType := "float"
  glslZero := "0.0"
  glslOne := "1.0"
  glslConst v := s!"bf16_to_f32(uint16_t({v.toBits.toNat}u))"
  glslLoad expr := s!"bf16_to_f32({expr})"
  glslStore expr := s!"f32_to_bf16({expr})"
  glslRound expr := s!"bf16_round({expr})"
  elemBytes := 2
  writeBuffer buf arr := buf.writeUInt16 (arr.map BFloat16.toBits)
  readBuffer buf n := do
    let raw ← buf.readUInt16 n
    pure (raw.map BFloat16.ofBits)

instance : GpuScalar Int32 where
  glslStorageType := "int"
  glslType := "int"
  glslZero := "0"
  glslOne := "1"
  glslConst v := s!"int({v.toUInt32}u)"
  elemBytes := 4
  writeBuffer buf arr := buf.writeUInt32 (arr.map Int32.toUInt32)
  readBuffer buf n := do
    let raw ← buf.readUInt32 n
    pure (raw.map UInt32.toInt32)

--
-- GLSL code generation
--

private def workgroupSize : Nat := 64

private def ceilDiv (a b : Nat) : UInt32 :=
  ((a + b - 1) / b).toUInt32

private def groupsFor (numel : Nat) : UInt32 :=
  ceilDiv numel workgroupSize

private def emitViewIndex
    {shape : Shape}
    (flatVar : String)
    (strides : Vector Nat shape.size)
    (view : View shape)
  : String :=
  if view.contiguous then
    flatVar
  else
    let base := if view.accessor.offset == 0 then [] else [s!"{view.accessor.offset}u"]
    let terms := (List.finRange shape.size).foldl (init := base) fun acc i =>
      let pitch := view.accessor.pitch[i]
      if pitch == 0 then
        acc
      else
        let stride := strides[i]
        let dim := shape[i]
        let coord :=
          if stride == 1 then s!"({flatVar} % {dim}u)"
          else s!"(({flatVar} / {stride}u) % {dim}u)"
        let term := if pitch == 1 then coord else s!"({coord} * {pitch}u)"
        acc ++ [term]
    match terms with
    | [] => "0u"
    | _ => String.intercalate " + " terms

private def emitOpExpr
    {DType : Type}
    [GpuScalar DType]
    {k : Nat}
    (arg : Fin k → String)
  : Op k → String
  | .neg => s!"(-{arg 0})"
  | .abs =>
    let z := GpuScalar.glslZero (DType := DType)
    s!"({arg 0} < {z} ? -{arg 0} : {arg 0})"
  | .relu =>
    let z := GpuScalar.glslZero (DType := DType)
    s!"({z} < {arg 0} ? {arg 0} : {z})"
  | .step =>
    let z := GpuScalar.glslZero (DType := DType)
    let o := GpuScalar.glslOne (DType := DType)
    s!"({z} < {arg 0} ? {o} : {z})"
  | .sign =>
    let z := GpuScalar.glslZero (DType := DType)
    let o := GpuScalar.glslOne (DType := DType)
    s!"({z} < {arg 0} ? {o} : ({arg 0} < {z} ? -{o} : {z}))"
  | .add => GpuScalar.glslRound (DType := DType) s!"({arg 0} + {arg 1})"
  | .sub => GpuScalar.glslRound (DType := DType) s!"({arg 0} - {arg 1})"
  | .mul => GpuScalar.glslRound (DType := DType) s!"({arg 0} * {arg 1})"
  | .div =>
    GpuScalar.glslRound (DType := DType) (GpuScalar.glslDiv (DType := DType) (arg 0) (arg 1))

private def emitReduceExpr {DType : Type} [GpuScalar DType] : ReduceOp → String
  | .add => GpuScalar.glslRound (DType := DType) "(acc + val)"
  | .mul => GpuScalar.glslRound (DType := DType) "(acc * val)"
  | .max => "(acc < val ? val : acc)"
  | .min => "(acc < val ? acc : val)"

private def emitBufferDecls
    {DType : Type}
    [GpuScalar DType]
    (numInputs : Nat)
    (localX : Nat := workgroupSize)
    (localY : Nat := 1)
    (localZ : Nat := 1)
  : List String :=
  let sty := GpuScalar.glslStorageType (DType := DType)
  [ "#version 450" ] ++
  GpuScalar.glslExtensions (DType := DType) ++
  [ s!"layout(local_size_x = {localX}, local_size_y = {localY}, local_size_z = {localZ}) in;"
  , s!"layout(std430, binding = 0) writeonly buffer Out \{ {sty} data[]; } out_buf;"
  ] ++
  ((List.range numInputs).map fun i =>
    s!"layout(std430, binding = {i + 1}) readonly buffer In{i} \{ {sty} data[]; } in{i};") ++
  GpuScalar.glslPreamble (DType := DType)

private def emitExprLines
    {DType : Type}
    [GpuScalar DType]
    {shape : Shape}
    (inBufIds : Array BufferId)
    (indent pfx flatVar reducedVar : String)
    (strides : Vector Nat shape.size)
    (expr : Expr DType shape)
  : List String × String :=
  let ty := GpuScalar.glslType (DType := DType)
  let lines := expr.toList.zipIdx.map fun (inst, idx) =>
    let rhs := match inst with
      | .load view =>
        let slot := (inBufIds.idxOf? view.buffer).getD 0
        GpuScalar.glslLoad (DType := DType) s!"in{slot}.data[{emitViewIndex flatVar strides view}]"
      | .const value => GpuScalar.glslConst value
      | .reduced => reducedVar
      | .op operator args => emitOpExpr (DType := DType) (fun i => s!"{pfx}{args i}") operator
    s!"{indent}{ty} {pfx}{idx} = {rhs};"
  (lines, s!"{pfx}{expr.size - 1}")

private def emitElementwiseGlsl
    {DType : Type}
    [GpuScalar DType]
    {shape : Shape}
    (inBufIds : Array BufferId)
    (expr : Expr DType shape)
    (numel : Nat)
    (strides : Vector Nat shape.size)
  : String :=
  let (lines, resultVar) := emitExprLines inBufIds "  " "v" "gid" "" strides expr
  let stored := GpuScalar.glslStore (DType := DType) resultVar
  String.intercalate "\n" (
    emitBufferDecls (DType := DType) inBufIds.size ++
    [ "void main() {"
    , "  uint gid = gl_GlobalInvocationID.x;"
    , s!"  if (gid >= {numel}u) return;"
    ] ++ lines ++
    [ s!"  out_buf.data[gid] = {stored};"
    , "}"
    ])

private def emitReduceViewBase
    {inputShape : Shape}
    (axis : Fin inputShape.size)
    (outStrides : Vector Nat (inputShape.eraseAxis axis).size)
    (view : View inputShape)
  : String × Nat :=
  if view.contiguous then
    ("in_base", inputShape.tailNumel (axis.val + 1))
  else
    let outShape := inputShape.eraseAxis axis
    have hOut : outShape.size = inputShape.size - 1 := by simp [outShape, Shape.eraseAxis]
    let base := if view.accessor.offset == 0 then [] else [s!"{view.accessor.offset}u"]
    let terms := (List.finRange outShape.size).foldl (init := base) fun acc j =>
      let inJ : Fin inputShape.size :=
        if h : j.val < axis.val then ⟨j.val, by omega⟩ else ⟨j.val + 1, by omega⟩
      let pitch := view.accessor.pitch[inJ]
      if pitch == 0 then
        acc
      else
        let stride := outStrides[j]
        let dim := outShape[j]
        let coord :=
          if stride == 1 then s!"(gid % {dim}u)"
          else s!"((gid / {stride}u) % {dim}u)"
        let term := if pitch == 1 then coord else s!"({coord} * {pitch}u)"
        acc ++ [term]
    let baseExpr := match terms with
      | [] => "0u"
      | _ => String.intercalate " + " terms
    (baseExpr, view.accessor.pitch[axis])

private def emitReduceHoistedBases
    {DType : Type}
    {inputShape : Shape}
    (axis : Fin inputShape.size)
    (outStrides : Vector Nat (inputShape.eraseAxis axis).size)
    (body : Expr DType inputShape)
  : List String × Array Nat :=
  body.toList.zipIdx.foldl (init := ([], #[])) fun (lines, steps) (inst, idx) =>
    match inst with
    | .load view =>
      let (baseExpr, step) := emitReduceViewBase axis outStrides view
      (lines ++ [s!"  uint base_{idx} = {baseExpr};"], steps.push step)
    | _ =>
      (lines, steps.push 0)

private def emitReduceBodyLines
    {DType : Type}
    [GpuScalar DType]
    {inputShape : Shape}
    (inBufIds : Array BufferId)
    (indent pfx : String)
    (stepVar? : Option String)
    (loadSteps : Array Nat)
    (body : Expr DType inputShape)
  : List String × String :=
  let ty := GpuScalar.glslType (DType := DType)
  let lines := body.toList.zipIdx.map fun (inst, idx) =>
    let rhs := match inst with
      | .load view =>
        let slot := (inBufIds.idxOf? view.buffer).getD 0
        let step := loadSteps[idx]!
        let idxExpr := match stepVar? with
          | none => s!"base_{idx}"
          | some rVar =>
            if step == 0 then s!"base_{idx}"
            else if step == 1 then s!"base_{idx} + {rVar}"
            else s!"base_{idx} + {rVar} * {step}u"
        GpuScalar.glslLoad (DType := DType) s!"in{slot}.data[{idxExpr}]"
      | .const value => GpuScalar.glslConst value
      | .reduced => ""
      | .op operator args => emitOpExpr (DType := DType) (fun i => s!"{pfx}{args i}") operator
    s!"{indent}{ty} {pfx}{idx} = {rhs};"
  (lines, s!"{pfx}{body.size - 1}")

private def emitReduceGlsl
    {DType : Type}
    [GpuScalar DType]
    {inputShape : Shape}
    (inBufIds : Array BufferId)
    (body : Expr DType inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (axisDim innerStride outNumel : Nat)
    (outStrides : Vector Nat (inputShape.eraseAxis axis).size)
    (epilogue : Expr DType (inputShape.eraseAxis axis))
  : IO String := do
  let ty := GpuScalar.glslType (DType := DType)
  let (epiLines, epiResult) := emitExprLines inBufIds "  " "e" "gid" "acc" outStrides epilogue
  let stored := GpuScalar.glslStore (DType := DType) epiResult
  if axisDim == 0 then
    let fill ← match operator with
      | .add => pure (GpuScalar.glslZero (DType := DType))
      | .mul => pure (GpuScalar.glslOne (DType := DType))
      | .max => throw (.userError "cannot reduce max over size-0 axis")
      | .min => throw (.userError "cannot reduce min over size-0 axis")
    pure <| String.intercalate "\n" (
      emitBufferDecls (DType := DType) inBufIds.size ++
      [ "void main() {"
      , "  uint gid = gl_GlobalInvocationID.x;"
      , s!"  if (gid >= {outNumel}u) return;"
      , s!"  {ty} acc = {fill};"
      ] ++ epiLines ++
      [ s!"  out_buf.data[gid] = {stored};"
      , "}"
      ])
  else
    let (baseLines, loadSteps) := emitReduceHoistedBases axis outStrides body
    let (initLines, initVar) := emitReduceBodyLines inBufIds "  " "b0_" none loadSteps body
    let (loopLines, loopVar) := emitReduceBodyLines inBufIds "    " "br_" (some "r") loadSteps body
    let stepExpr := emitReduceExpr (DType := DType) operator
    let needsInBase := body.any fun
      | .load view => view.contiguous
      | _ => false
    let inBaseLines :=
      if needsInBase then
        [ s!"  uint outer = gid / {innerStride}u;"
        , s!"  uint inner = gid % {innerStride}u;"
        , s!"  uint in_base = (outer * {axisDim}u) * {innerStride}u + inner;"
        ]
      else []
    pure <| String.intercalate "\n" (
      emitBufferDecls (DType := DType) inBufIds.size ++
      [ "void main() {"
      , "  uint gid = gl_GlobalInvocationID.x;"
      , s!"  if (gid >= {outNumel}u) return;"
      ] ++ inBaseLines ++ baseLines ++ initLines ++
      [ s!"  {ty} acc = {initVar};"
      , s!"  for (uint r = 1u; r < {axisDim}u; r++) \{"
      ] ++ loopLines ++
      [ s!"    {ty} val = {loopVar};"
      , s!"    acc = {stepExpr};"
      , "  }"
      ] ++ epiLines ++
      [ s!"  out_buf.data[gid] = {stored};"
      , "}"
      ])

--
-- Tiled + register-blocked GEMM code generation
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

private def emitBatchBase (offset : Nat) (batch : Array BatchAxis) (isA : Bool) : String :=
  let init := if offset == 0 then [] else [s!"{offset}u"]
  let terms := batch.toList.foldl (init := init) fun acc b =>
    let stride := if isA then b.strideA else b.strideB
    if stride == 0 then
      acc
    else
      let coord :=
        if b.strideOut == 1 then s!"(batchIdx % {b.dim}u)"
        else s!"((batchIdx / {b.strideOut}u) % {b.dim}u)"
      let term := if stride == 1 then coord else s!"({coord} * {stride}u)"
      acc ++ [term]
  match terms with
  | [] => "0u"
  | _ => String.intercalate " + " terms

private def emitTileLoad
    {DType : Type}
    [GpuScalar DType]
    (tileName baseVar rowBaseVar colBaseVar : String)
    (slot rows cols rowBound colBound rowStride colStride wgThreads : Nat)
  : List String :=
  let ty := GpuScalar.glslType (DType := DType)
  let zero := GpuScalar.glslZero (DType := DType)
  let total := rows * cols
  let tileStride := cols + 1
  -- Traverse along whichever dimension is unit-stride in global memory so loads coalesce.
  let colMajor := rowStride == 1 && colStride != 1
  let (rExpr, cExpr) :=
    if colMajor then (s!"idx % {rows}u", s!"idx / {rows}u")
    else (s!"idx / {cols}u", s!"idx % {cols}u")
  let rowTerm := if rowStride == 1 then "gRow" else s!"gRow * {rowStride}u"
  let colTerm := if colStride == 1 then "gCol" else s!"gCol * {colStride}u"
  let addrExpr :=
    if rowStride == 0 && colStride == 0 then baseVar
    else if rowStride == 0 then s!"{baseVar} + {colTerm}"
    else if colStride == 0 then s!"{baseVar} + {rowTerm}"
    else s!"{baseVar} + {rowTerm} + {colTerm}"
  let loaded := GpuScalar.glslLoad (DType := DType) s!"in{slot}.data[{addrExpr}]"
  [ s!"    for (uint idx = tid; idx < {total}u; idx += {wgThreads}u) \{"
  , s!"      uint r = {rExpr};"
  , s!"      uint c = {cExpr};"
  , s!"      uint gRow = {rowBaseVar} + r;"
  , s!"      uint gCol = {colBaseVar} + c;"
  , s!"      {ty} v = (gRow < {rowBound}u && gCol < {colBound}u)"
  , s!"        ? {loaded} : {zero};"
  , s!"      {tileName}[r * {tileStride}u + c] = v;"
  , "    }"
  ]

private def emitGemmGlsl
    {DType : Type}
    [GpuScalar DType]
    {outShape : Shape}
    (inBufIds : Array BufferId)
    (c : Contraction)
    (tile : GemmTile)
    (outStrides : Vector Nat outShape.size)
    (epilogue : Expr DType outShape)
  : String :=
  let ty := GpuScalar.glslType (DType := DType)
  let zero := GpuScalar.glslZero (DType := DType)
  let slotA := (inBufIds.idxOf? c.bufA).getD 0
  let slotB := (inBufIds.idxOf? c.bufB).getD 0
  let strideAShared := tile.bk + 1
  let strideBShared := tile.bn + 1
  let baseAExpr := emitBatchBase c.offsetA c.batch true
  let baseBExpr := emitBatchBase c.offsetB c.batch false
  let loadA := emitTileLoad (DType := DType) "tileA" "baseA" "tileRow" "k0"
    slotA tile.bm tile.bk c.m c.k c.strideAM c.strideAK tile.workgroupThreads
  let loadB := emitTileLoad (DType := DType) "tileB" "baseB" "k0" "tileCol"
    slotB tile.bk tile.bn c.k c.n c.strideBK c.strideBN tile.workgroupThreads
  let prod := GpuScalar.glslRound (DType := DType) "(aReg[i] * bReg[j])"
  let accum := GpuScalar.glslRound (DType := DType) s!"(acc[i][j] + {prod})"
  let (epiLines, epiResult) :=
    emitExprLines inBufIds "          " "e" "gid" "red_val" outStrides epilogue
  let stored := GpuScalar.glslStore (DType := DType) epiResult
  String.intercalate "\n" (
    emitBufferDecls (DType := DType) inBufIds.size tile.threadsN tile.threadsM 1 ++
    [ s!"shared {ty} tileA[{tile.bm * strideAShared}u];"
    , s!"shared {ty} tileB[{tile.bk * strideBShared}u];"
    , "void main() {"
    , "  uint tx = gl_LocalInvocationID.x;"
    , "  uint ty_id = gl_LocalInvocationID.y;"
    , s!"  uint tid = ty_id * {tile.threadsN}u + tx;"
    , s!"  uint tileCol = gl_WorkGroupID.x * {tile.bn}u;"
    , s!"  uint tileRow = gl_WorkGroupID.y * {tile.bm}u;"
    , "  uint batchIdx = gl_WorkGroupID.z;"
    , s!"  uint baseA = {baseAExpr};"
    , s!"  uint baseB = {baseBExpr};"
    , s!"  uint outBatchBase = batchIdx * {c.m * c.n}u;"
    , s!"  {ty} acc[{tile.tm}][{tile.tn}];"
    , s!"  for (uint i = 0u; i < {tile.tm}u; i++) \{"
    , s!"    for (uint j = 0u; j < {tile.tn}u; j++) \{"
    , s!"      acc[i][j] = {zero};"
    , "    }"
    , "  }"
    , s!"  for (uint k0 = 0u; k0 < {c.k}u; k0 += {tile.bk}u) \{"
    ] ++ loadA ++ loadB ++
    [ "    barrier();"
    , s!"    uint kLim = (k0 + {tile.bk}u <= {c.k}u) ? {tile.bk}u : ({c.k}u - k0);"
    , "    for (uint kk = 0u; kk < kLim; kk++) {"
    , s!"      {ty} aReg[{tile.tm}];"
    , s!"      {ty} bReg[{tile.tn}];"
    , s!"      for (uint i = 0u; i < {tile.tm}u; i++) \{"
    , s!"        aReg[i] = tileA[(ty_id * {tile.tm}u + i) * {strideAShared}u + kk];"
    , "      }"
    , s!"      for (uint j = 0u; j < {tile.tn}u; j++) \{"
    , s!"        bReg[j] = tileB[kk * {strideBShared}u + (tx * {tile.tn}u + j)];"
    , "      }"
    , s!"      for (uint i = 0u; i < {tile.tm}u; i++) \{"
    , s!"        for (uint j = 0u; j < {tile.tn}u; j++) \{"
    , s!"          acc[i][j] = {accum};"
    , "        }"
    , "      }"
    , "    }"
    , "    barrier();"
    , "  }"
    , s!"  for (uint i = 0u; i < {tile.tm}u; i++) \{"
    , s!"    uint row = tileRow + ty_id * {tile.tm}u + i;"
    , s!"    if (row < {c.m}u) \{"
    , s!"      for (uint j = 0u; j < {tile.tn}u; j++) \{"
    , s!"        uint col = tileCol + tx * {tile.tn}u + j;"
    , s!"        if (col < {c.n}u) \{"
    , s!"          uint gid = outBatchBase + row * {c.n}u + col;"
    , s!"          {ty} red_val = acc[i][j];"
    ] ++ epiLines ++
    [ s!"          out_buf.data[gid] = {stored};"
    , "        }"
    , "      }"
    , "    }"
    , "  }"
    , "}"
    ])

private def emitCopyViewGlsl
    {DType : Type}
    [GpuScalar DType]
    {shape : Shape}
    (view : View shape)
    (numel : Nat)
    (strides : Vector Nat shape.size)
  : String :=
  let idx := emitViewIndex "gid" strides view
  String.intercalate "\n" (
    emitBufferDecls (DType := DType) 1 ++
    [ "void main() {"
    , "  uint gid = gl_GlobalInvocationID.x;"
    , s!"  if (gid >= {numel}u) return;"
    , s!"  out_buf.data[gid] = in0.data[{idx}];"
    , "}"
    ])

--
-- Compilation and execution
--

/-- A compiled Vulkan compute graph with persistently mapped input and output buffers. -/
structure Executable (DType : Type) (I O : (Shape → Type) → Type) [PyTree I] where
  graph : Graph
  inputBuffers : Array ((shape : Shape) × PyTree.Pos I shape × Buffer)
  outputBuffers : O fun _ => Buffer

private def getBuffer (buffers : Array Buffer) (id : BufferId) : IO Buffer :=
  match buffers[id]? with
  | some buf => pure buf
  | none => throw (.userError s!"compile: buffer {id} out of range")

private def compileStepOp
    {DType : Type}
    [GpuScalar DType]
    {I : (Shape → Type) → Type}
    [PyTree I]
    {shape : Shape}
    (gb : GraphBuilder)
    (buffers : Array Buffer)
    (outBuf : Buffer)
    (inputBindings : Array ((shape : Shape) × PyTree.Pos I shape × Buffer))
  : LowerOp (PyTree.Pos I) DType shape →
    (numel : Nat) →
    Vector Nat shape.size →
    IO (Array ((shape : Shape) × PyTree.Pos I shape × Buffer))
  | .input name, _, _ =>
    pure (inputBindings.push ⟨shape, name, outBuf⟩)
  | .literal value, _, _ => do
    GpuScalar.writeBuffer outBuf value.toArray
    pure inputBindings
  | .elementwise expr, numel, strides => do
    if numel > 0 then
      let inIds := expr.loadBuffers
      let inBufs ← inIds.mapM (getBuffer buffers)
      let glsl := emitElementwiseGlsl (DType := DType) inIds expr numel strides
      gb.addDispatch glsl (#[outBuf] ++ inBufs) (groupsFor numel) 1 1
    pure inputBindings
  | .reduce body operator axis _ axisDim innerStride epilogue, numel, strides => do
    if numel > 0 then
      let inIds :=
        if axisDim == 0 then epilogue.loadBuffers
        else epilogue.loadBuffers.foldl (init := body.loadBuffers) fun acc b =>
          if acc.contains b then acc else acc.push b
      let inBufs ← inIds.mapM (getBuffer buffers)
      match matchContraction body operator axis with
      | some c =>
        let tile := selectGemmTile c.m c.n
        let glsl := emitGemmGlsl (DType := DType) inIds c tile strides epilogue
        gb.addDispatch glsl (#[outBuf] ++ inBufs)
          (ceilDiv c.n tile.bn) (ceilDiv c.m tile.bm) c.batchNumel.toUInt32
      | none =>
        let glsl ← emitReduceGlsl (DType := DType) inIds body operator axis
          axisDim innerStride numel strides epilogue
        gb.addDispatch glsl (#[outBuf] ++ inBufs) (groupsFor numel) 1 1
    pure inputBindings

private def needsHostBuffer
    {In : Shape → Type}
    {DType : Type}
    {shape : Shape}
    (isDirectOutput : Bool)
  : LowerOp In DType shape → Bool
  | .input _ => true
  | .literal _ => true
  | _ => isDirectOutput

private def directOutputFlags
    {O : (Shape → Type) → Type}
    [PyTree O]
    (numSteps : Nat)
    (outputs : O View)
  : Array Bool :=
  (PyTree.toList (fun shape v => (shape.numel > 0 && v.contiguous, v.buffer)) outputs).foldl
    (init := Array.replicate numSteps false) fun flags (isDirect, b) =>
      if isDirect then flags.set! b true else flags

/-- Compile each step of `program` to its own Vulkan compute pipeline in one reusable `Graph`. -/
def compile
    {DType : Type}
    [GpuScalar DType]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (ctx : Context)
    (program : Program DType I O)
  : IO (Executable DType I O) := do
  let gb ← ctx.newGraph
  let elemBytes := GpuScalar.elemBytes (DType := DType)
  let directOutputs := directOutputFlags program.steps.size program.outputs
  let mut buffers : Array Buffer := #[]
  let mut inputBuffers : Array ((shape : Shape) × PyTree.Pos I shape × Buffer) := #[]
  for (step, id) in program.steps.zipIdx do
    let byteSize := (step.numel * elemBytes).toUSize
    let outBuf ←
      if needsHostBuffer directOutputs[id]! step.op then ctx.allocBuffer byteSize
      else ctx.allocDeviceBuffer byteSize
    inputBuffers ← compileStepOp gb buffers outBuf inputBuffers step.op step.numel step.strides
    buffers := buffers.push outBuf
  let outputBuffers ← PyTree.mapM (fun shape view => do
    if shape.numel == 0 then
      ctx.allocBuffer 0
    else
      let srcBuf ← getBuffer buffers view.buffer
      if view.contiguous then
        pure srcBuf
      else
        let numel := shape.numel
        let dstBuf ← ctx.allocBuffer (numel * elemBytes).toUSize
        let strides := (Accessor.contiguous shape).pitch
        let glsl := emitCopyViewGlsl (DType := DType) view numel strides
        gb.addDispatch glsl #[dstBuf, srcBuf] (groupsFor numel) 1 1
        pure dstBuf) program.outputs
  let graph ← gb.finalize
  pure { graph, inputBuffers, outputBuffers }

/-- Upload `inputs` into mapped buffers, dispatch the pre-recorded graph, and read `outputs`. -/
def Executable.run
    {DType : Type}
    [GpuScalar DType]
    {I O : (Shape → Type) → Type}
    [PyTree I]
    [PyTree O]
    (exec : Executable DType I O)
    (inputs : I (Value DType))
  : IO (O (Value DType)) := do
  for ⟨_, pos, buf⟩ in exec.inputBuffers do
    GpuScalar.writeBuffer buf (PyTree.get inputs pos).toArray
  exec.graph.dispatch
  PyTree.mapM (fun shape buf => do
    let arr ← GpuScalar.readBuffer buf shape.numel.toUSize
    if h : arr.size = shape.numel then
      pure ⟨arr, h⟩
    else
      throw (.userError s!"vulkan: output buffer size {arr.size} != expected {shape.numel}"))
    exec.outputBuffers

end Glean.Lower.Vulkan
