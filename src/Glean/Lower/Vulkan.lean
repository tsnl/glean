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
    (groupsX : UInt32)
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

private def groupsFor (numel : Nat) : UInt32 :=
  ((numel + workgroupSize - 1) / workgroupSize).toUInt32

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
  : List String :=
  let sty := GpuScalar.glslStorageType (DType := DType)
  [ "#version 450" ] ++
  GpuScalar.glslExtensions (DType := DType) ++
  [ s!"layout(local_size_x = {workgroupSize}) in;"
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

private def emitReduceGlsl
    {DType : Type}
    [GpuScalar DType]
    {inputShape : Shape}
    (inBufIds : Array BufferId)
    (body : Expr DType inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (inputStrides : Vector Nat inputShape.size)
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
    let (initLines, initVar) := emitExprLines inBufIds "  " "b0_" "in_flat" "" inputStrides body
    let (loopLines, loopVar) := emitExprLines inBufIds "    " "br_" "in_flat" "" inputStrides body
    let stepExpr := emitReduceExpr (DType := DType) operator
    pure <| String.intercalate "\n" (
      emitBufferDecls (DType := DType) inBufIds.size ++
      [ "void main() {"
      , "  uint gid = gl_GlobalInvocationID.x;"
      , s!"  if (gid >= {outNumel}u) return;"
      , s!"  uint outer = gid / {innerStride}u;"
      , s!"  uint inner = gid % {innerStride}u;"
      , s!"  uint in_flat = (outer * {axisDim}u) * {innerStride}u + inner;"
      ] ++ initLines ++
      [ s!"  {ty} acc = {initVar};"
      , s!"  for (uint r = 1u; r < {axisDim}u; r++) \{"
      , s!"    in_flat = (outer * {axisDim}u + r) * {innerStride}u + inner;"
      ] ++ loopLines ++
      [ s!"    {ty} val = {loopVar};"
      , s!"    acc = {stepExpr};"
      , "  }"
      ] ++ epiLines ++
      [ s!"  out_buf.data[gid] = {stored};"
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
      gb.addDispatch glsl (#[outBuf] ++ inBufs) (groupsFor numel)
    pure inputBindings
  | .reduce body operator axis inputStrides axisDim innerStride epilogue, numel, strides => do
    if numel > 0 then
      let inIds :=
        if axisDim == 0 then epilogue.loadBuffers
        else epilogue.loadBuffers.foldl (init := body.loadBuffers) fun acc b =>
          if acc.contains b then acc else acc.push b
      let inBufs ← inIds.mapM (getBuffer buffers)
      let glsl ← emitReduceGlsl (DType := DType) inIds body operator axis inputStrides
        axisDim innerStride numel strides epilogue
      gb.addDispatch glsl (#[outBuf] ++ inBufs) (groupsFor numel)
    pure inputBindings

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
  let mut buffers : Array Buffer := #[]
  let mut inputBuffers : Array ((shape : Shape) × PyTree.Pos I shape × Buffer) := #[]
  for step in program.steps do
    let outBuf ← ctx.allocBuffer (step.numel * elemBytes).toUSize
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
        gb.addDispatch glsl #[dstBuf, srcBuf] (groupsFor numel)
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
