import Glean.Lower.Program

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
  glslType : String
  glslZero : String
  glslOne : String
  elemBytes : Nat
  writeBuffer : Buffer → Array DType → IO Unit
  readBuffer : Buffer → USize → IO (Array DType)

instance : GpuScalar Float32 where
  glslType := "float"
  glslZero := "0.0"
  glslOne := "1.0"
  elemBytes := 4
  writeBuffer := Buffer.writeFloat32
  readBuffer := Buffer.readFloat32

instance : GpuScalar Int32 where
  glslType := "int"
  glslZero := "0"
  glslOne := "1"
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
  : Op k → String
  | .neg => "(-a0)"
  | .abs =>
    let z := GpuScalar.glslZero (DType := DType)
    s!"(a0 < {z} ? -a0 : a0)"
  | .relu =>
    let z := GpuScalar.glslZero (DType := DType)
    s!"({z} < a0 ? a0 : {z})"
  | .step =>
    let z := GpuScalar.glslZero (DType := DType)
    let o := GpuScalar.glslOne (DType := DType)
    s!"({z} < a0 ? {o} : {z})"
  | .sign =>
    let z := GpuScalar.glslZero (DType := DType)
    let o := GpuScalar.glslOne (DType := DType)
    s!"({z} < a0 ? {o} : (a0 < {z} ? -{o} : {z}))"
  | .add => "(a0 + a1)"
  | .sub => "(a0 - a1)"
  | .mul => "(a0 * a1)"
  | .div => "(a0 / a1)"

private def emitReduceExpr : ReduceOp → String
  | .add => "(acc + val)"
  | .mul => "(acc * val)"
  | .max => "(acc < val ? val : acc)"
  | .min => "(acc < val ? acc : val)"

private def emitElementwiseGlsl
    {DType : Type}
    [GpuScalar DType]
    {shape : Shape}
    {k : Nat}
    (operator : Op k)
    (inputs : Fin k → View shape)
    (numel : Nat)
    (strides : Vector Nat shape.size)
  : String :=
  let ty := GpuScalar.glslType (DType := DType)
  let inDecls := (List.finRange k).map fun i =>
    s!"layout(std430, binding = {i.val + 1}) readonly buffer In{i.val} \{ {ty} data[]; } in{i.val};"
  let loads := (List.finRange k).map fun i =>
    let idx := emitViewIndex "gid" strides (inputs i)
    s!"  {ty} a{i.val} = in{i.val}.data[{idx}];"
  let expr := emitOpExpr (DType := DType) operator
  String.intercalate "\n" (
    [ "#version 450"
    , s!"layout(local_size_x = {workgroupSize}) in;"
    , s!"layout(std430, binding = 0) writeonly buffer Out \{ {ty} data[]; } out_buf;"
    ] ++ inDecls ++
    [ "void main() {"
    , "  uint gid = gl_GlobalInvocationID.x;"
    , s!"  if (gid >= {numel}u) return;"
    ] ++ loads ++
    [ s!"  out_buf.data[gid] = {expr};"
    , "}"
    ])

private def emitEmptyReduceGlsl
    {DType : Type}
    [GpuScalar DType]
    (operator : ReduceOp)
    (outNumel : Nat)
  : IO String := do
  let ty := GpuScalar.glslType (DType := DType)
  let fill ← match operator with
    | .add => pure (GpuScalar.glslZero (DType := DType))
    | .mul => pure (GpuScalar.glslOne (DType := DType))
    | .max => throw (.userError "cannot reduce max over size-0 axis")
    | .min => throw (.userError "cannot reduce min over size-0 axis")
  pure <| String.intercalate "\n"
    [ "#version 450"
    , s!"layout(local_size_x = {workgroupSize}) in;"
    , s!"layout(std430, binding = 0) writeonly buffer Out \{ {ty} data[]; } out_buf;"
    , "void main() {"
    , "  uint gid = gl_GlobalInvocationID.x;"
    , s!"  if (gid >= {outNumel}u) return;"
    , s!"  out_buf.data[gid] = {fill};"
    , "}"
    ]

private def emitReduceGlsl
    {DType : Type}
    [GpuScalar DType]
    {inputShape : Shape}
    (input : View inputShape)
    (operator : ReduceOp)
    (inputStrides : Vector Nat inputShape.size)
    (axisDim innerStride outNumel : Nat)
  : String :=
  let ty := GpuScalar.glslType (DType := DType)
  let idx := emitViewIndex "in_flat" inputStrides input
  let stepExpr := emitReduceExpr operator
  String.intercalate "\n"
    [ "#version 450"
    , s!"layout(local_size_x = {workgroupSize}) in;"
    , s!"layout(std430, binding = 0) writeonly buffer Out \{ {ty} data[]; } out_buf;"
    , s!"layout(std430, binding = 1) readonly buffer In0 \{ {ty} data[]; } in0;"
    , "void main() {"
    , "  uint gid = gl_GlobalInvocationID.x;"
    , s!"  if (gid >= {outNumel}u) return;"
    , s!"  uint outer = gid / {innerStride}u;"
    , s!"  uint inner = gid % {innerStride}u;"
    , s!"  uint in_flat = (outer * {axisDim}u) * {innerStride}u + inner;"
    , s!"  {ty} acc = in0.data[{idx}];"
    , s!"  for (uint r = 1u; r < {axisDim}u; r++) \{"
    , s!"    in_flat = (outer * {axisDim}u + r) * {innerStride}u + inner;"
    , s!"    {ty} val = in0.data[{idx}];"
    , s!"    acc = {stepExpr};"
    , "  }"
    , "  out_buf.data[gid] = acc;"
    , "}"
    ]

private def emitCopyViewGlsl
    {DType : Type}
    [GpuScalar DType]
    {shape : Shape}
    (view : View shape)
    (numel : Nat)
    (strides : Vector Nat shape.size)
  : String :=
  let ty := GpuScalar.glslType (DType := DType)
  let idx := emitViewIndex "gid" strides view
  String.intercalate "\n"
    [ "#version 450"
    , s!"layout(local_size_x = {workgroupSize}) in;"
    , s!"layout(std430, binding = 0) writeonly buffer Out \{ {ty} data[]; } out_buf;"
    , s!"layout(std430, binding = 1) readonly buffer In0 \{ {ty} data[]; } in0;"
    , "void main() {"
    , "  uint gid = gl_GlobalInvocationID.x;"
    , s!"  if (gid >= {numel}u) return;"
    , s!"  out_buf.data[gid] = in0.data[{idx}];"
    , "}"
    ]

--
-- Compilation and execution
--

/-- A compiled Vulkan compute graph with persistently mapped input and output buffers. -/
structure Executable (DType : Type) (I O : (Shape → Type) → Type) [Pytree I] where
  graph : Graph
  inputBuffers : Array ((shape : Shape) × Pytree.Pos I shape × Buffer)
  outputBuffers : O fun _ => Buffer

private def getBuffer (buffers : Array Buffer) (id : BufferId) : IO Buffer :=
  match buffers[id]? with
  | some buf => pure buf
  | none => throw (.userError s!"compile: buffer {id} out of range")

private def compileStepOp
    {DType : Type}
    [GpuScalar DType]
    {I : (Shape → Type) → Type}
    [Pytree I]
    {shape : Shape}
    (gb : GraphBuilder)
    (buffers : Array Buffer)
    (outBuf : Buffer)
    (inputBindings : Array ((shape : Shape) × Pytree.Pos I shape × Buffer))
  : LowerOp (Pytree.Pos I) DType shape →
    (numel : Nat) →
    Vector Nat shape.size →
    IO (Array ((shape : Shape) × Pytree.Pos I shape × Buffer))
  | .input name, _, _ =>
    pure (inputBindings.push ⟨shape, name, outBuf⟩)
  | .literal value, _, _ => do
    GpuScalar.writeBuffer outBuf value.toArray
    pure inputBindings
  | .elementwise operator operands, numel, strides => do
    if numel > 0 then
      let inBufs ← Array.ofFnM fun i => getBuffer buffers (operands i).buffer
      let glsl := emitElementwiseGlsl (DType := DType) operator operands numel strides
      gb.addDispatch glsl (#[outBuf] ++ inBufs) (groupsFor numel)
    pure inputBindings
  | .reduce input operator _ inputStrides axisDim innerStride, numel, _ => do
    if numel > 0 then
      if axisDim == 0 then
        let glsl ← emitEmptyReduceGlsl (DType := DType) operator numel
        gb.addDispatch glsl #[outBuf] (groupsFor numel)
      else
        let inBuf ← getBuffer buffers input.buffer
        let glsl := emitReduceGlsl (DType := DType) input operator inputStrides
          axisDim innerStride numel
        gb.addDispatch glsl #[outBuf, inBuf] (groupsFor numel)
    pure inputBindings

/-- Compile each step of `program` to its own Vulkan compute pipeline in one reusable `Graph`. -/
def compile
    {DType : Type}
    [GpuScalar DType]
    {I O : (Shape → Type) → Type}
    [Pytree I]
    [Pytree O]
    (ctx : Context)
    (program : Program DType I O)
  : IO (Executable DType I O) := do
  let gb ← ctx.newGraph
  let elemBytes := GpuScalar.elemBytes (DType := DType)
  let mut buffers : Array Buffer := #[]
  let mut inputBuffers : Array ((shape : Shape) × Pytree.Pos I shape × Buffer) := #[]
  for step in program.steps do
    let outBuf ← ctx.allocBuffer (step.numel * elemBytes).toUSize
    inputBuffers ← compileStepOp gb buffers outBuf inputBuffers step.op step.numel step.strides
    buffers := buffers.push outBuf
  let outputBuffers ← Pytree.mapM (fun shape view => do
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
    [Pytree I]
    [Pytree O]
    (exec : Executable DType I O)
    (inputs : I (Value DType))
  : IO (O (Value DType)) := do
  for ⟨_, pos, buf⟩ in exec.inputBuffers do
    GpuScalar.writeBuffer buf (Pytree.get inputs pos).toArray
  exec.graph.dispatch
  Pytree.mapM (fun shape buf => do
    let arr ← GpuScalar.readBuffer buf shape.numel.toUSize
    if h : arr.size = shape.numel then
      pure ⟨arr, h⟩
    else
      throw (.userError s!"vulkan: output buffer size {arr.size} != expected {shape.numel}"))
    exec.outputBuffers

end Glean.Lower.Vulkan
