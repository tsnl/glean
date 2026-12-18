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
  /-- Needs WGSL's `f16` extension, and so the device's `shader-f16` feature. -/
  f16 : Bool := false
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
  f16 := true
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

def WgslScalar.encode {α : Type} [WgslScalar α] (values : Array α) : ByteArray :=
  let width := WgslScalar.elemBytes α
  values.foldl (init := .empty) fun bytes value =>
    let bits := WgslScalar.bits value
    (List.range width).foldl (fun bytes k => bytes.push (bits >>> (8 * k).toUInt32).toUInt8) bytes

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
  (if WgslScalar.f16 DType then ["enable f16;"] else []) ++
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
    (inBufIds : Array BufferId)
    (indent pfx flatVar reducedVar : String)
    (strides : Vector Nat shape.size)
    (expr : Expr DType shape)
  : List String × String :=
  let ty := WgslScalar.wgslType DType
  let lines := expr.toList.zipIdx.map fun (inst, idx) =>
    let rhs := match inst with
      | .load view =>
        let slot := (inBufIds.idxOf? view.buffer).getD 0
        s!"in{slot}[{emitViewIndex flatVar strides view}]"
      | .const value => WgslScalar.literal value
      | .reduced => reducedVar
      | .op operator args => emitOpExpr (DType := DType) (fun i => s!"{pfx}{args i}") operator
    s!"{indent}let {pfx}{idx}: {ty} = {rhs};"
  (lines, s!"{pfx}{expr.size - 1}")

private def elementwiseKernel
    {DType : Type}
    [WgslScalar DType]
    {shape : Shape}
    (expr : Expr DType shape)
    (numel : Nat)
    (strides : Vector Nat shape.size)
  : Kernel :=
  let inputs := expr.loadBuffers
  let (lines, result) := emitExprLines inputs "  " "v" "gid" "" strides expr
  { wgsl := String.intercalate "\n" (header (DType := DType) inputs.size ++ flatMain numel ++
      lines ++ [s!"  out_buf[gid] = {result};", "}", ""])
    inputs
    workgroups := flatWorkgroups numel }

--
-- Reductions
--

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
      (lines ++ [s!"  let base_{idx} = {baseExpr};"], steps.push step)
    | _ =>
      (lines, steps.push 0)

private def emitReduceBodyLines
    {DType : Type}
    [WgslScalar DType]
    {inputShape : Shape}
    (inBufIds : Array BufferId)
    (indent pfx : String)
    (stepVar? : Option String)
    (loadSteps : Array Nat)
    (body : Expr DType inputShape)
  : List String × String :=
  let ty := WgslScalar.wgslType DType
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
        s!"in{slot}[{idxExpr}]"
      | .const value => WgslScalar.literal value
      | .reduced => WgslScalar.zero DType
      | .op operator args => emitOpExpr (DType := DType) (fun i => s!"{pfx}{args i}") operator
    s!"{indent}let {pfx}{idx}: {ty} = {rhs};"
  (lines, s!"{pfx}{body.size - 1}")

private def emptyReduction {DType : Type} [WgslScalar DType] : ReduceOp → Except String String
  | .add => pure (WgslScalar.zero DType)
  | .mul => pure (WgslScalar.one DType)
  | .max => throw "cannot reduce max over a size-0 axis"
  | .min => throw "cannot reduce min over a size-0 axis"

private def reduceKernel
    {DType : Type}
    [WgslScalar DType]
    {inputShape : Shape}
    (body : Expr DType inputShape)
    (operator : ReduceOp)
    (axis : Fin inputShape.size)
    (axisDim innerStride outNumel : Nat)
    (outStrides : Vector Nat (inputShape.eraseAxis axis).size)
    (epilogue : Expr DType (inputShape.eraseAxis axis))
  : Except String Kernel := do
  let ty := WgslScalar.wgslType DType
  let inputs :=
    if axisDim == 0 then epilogue.loadBuffers
    else epilogue.loadBuffers.foldl (init := body.loadBuffers) fun acc b =>
      if acc.contains b then acc else acc.push b
  let (epiLines, epiResult) := emitExprLines inputs "  " "e" "gid" "acc" outStrides epilogue
  let accumulate ←
    if axisDim == 0 then do
      pure [s!"  var acc: {ty} = {← emptyReduction (DType := DType) operator};"]
    else
      let (baseLines, loadSteps) := emitReduceHoistedBases axis outStrides body
      let (initLines, initVar) := emitReduceBodyLines inputs "  " "b0_" none loadSteps body
      let (loopLines, loopVar) := emitReduceBodyLines inputs "    " "br_" (some "r") loadSteps body
      let needsInBase := body.any fun
        | .load view => view.contiguous
        | _ => false
      let inBaseLines :=
        if needsInBase then
          [ s!"  let outer = gid / {innerStride}u;"
          , s!"  let inner = gid % {innerStride}u;"
          , s!"  let in_base = (outer * {axisDim}u) * {innerStride}u + inner;"
          ]
        else []
      pure (inBaseLines ++ baseLines ++ initLines ++
        [ s!"  var acc: {ty} = {initVar};"
        , s!"  for (var r = 1u; r < {axisDim}u; r = r + 1u) \{"
        ] ++ loopLines ++
        [ s!"    let step_val: {ty} = {loopVar};"
        , s!"    acc = {emitReduceExpr operator};"
        , "  }"
        ])
  pure
    { wgsl := String.intercalate "\n" (header (DType := DType) inputs.size ++ flatMain outNumel ++
        accumulate ++ epiLines ++ [s!"  out_buf[gid] = {epiResult};", "}", ""])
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
    [WgslScalar DType]
    (tileName baseVar rowBaseVar colBaseVar : String)
    (slot rows cols rowBound colBound rowStride colStride wgThreads : Nat)
  : List String :=
  let ty := WgslScalar.wgslType DType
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
  [ s!"    for (var idx = tid; idx < {total}u; idx = idx + {wgThreads}u) \{"
  , s!"      let r = {rExpr};"
  , s!"      let c = {cExpr};"
  , s!"      let gRow = {rowBaseVar} + r;"
  , s!"      let gCol = {colBaseVar} + c;"
  , s!"      var v: {ty} = {WgslScalar.zero DType};"
  , s!"      if (gRow < {rowBound}u && gCol < {colBound}u) \{"
  , s!"        v = in{slot}[{addrExpr}];"
  , "      }"
  , s!"      {tileName}[r * {tileStride}u + c] = v;"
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
  let strideAShared := tile.bk + 1
  let strideBShared := tile.bn + 1
  let loadA := emitTileLoad (DType := DType) "tileA" "baseA" "tileRow" "k0"
    slotA tile.bm tile.bk c.m c.k c.strideAM c.strideAK tile.workgroupThreads
  let loadB := emitTileLoad (DType := DType) "tileB" "baseB" "k0" "tileCol"
    slotB tile.bk tile.bn c.k c.n c.strideBK c.strideBN tile.workgroupThreads
  let (epiLines, epiResult) :=
    emitExprLines inputs "          " "e" "gid" "red_val" outStrides epilogue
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
    , s!"  let baseA = {emitBatchBase c.offsetA c.batch true};"
    , s!"  let baseB = {emitBatchBase c.offsetB c.batch false};"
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
    , s!"          let red_val: {ty} = acc[i][j];"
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
  : LowerOp In DType shape → Except String (Option Kernel)
  | .input _ => pure none
  | .literal _ => pure none
  | .elementwise expr =>
    pure (if numel == 0 then none else some (elementwiseKernel expr numel strides))
  | .reduce body operator axis _ axisDim innerStride epilogue =>
    if numel == 0 then
      pure none
    else
      match matchContraction body operator axis with
      | some c =>
        let inputs := epilogue.loadBuffers.foldl (init := body.loadBuffers) fun acc b =>
          if acc.contains b then acc else acc.push b
        pure (some (gemmKernel inputs c strides epilogue))
      | none =>
        some <$> reduceKernel body operator axis axisDim innerStride numel strides epilogue

/-- A kernel that copies the strided `view` into a contiguous buffer of its shape. -/
def Kernel.copyView
    {DType : Type}
    [WgslScalar DType]
    {shape : Shape}
    (view : View shape)
  : Kernel :=
  let numel := shape.numel
  let index := emitViewIndex "gid" (Accessor.contiguous shape).pitch view
  { wgsl := String.intercalate "\n" (header (DType := DType) 1 ++ flatMain numel ++
      [s!"  out_buf[gid] = in0[{index}];", "}", ""])
    inputs := #[view.buffer]
    workgroups := flatWorkgroups numel }

end Glean.Lower
