import Glean.Lower.Vulkan
import Glean.Tensor.Eval

namespace Glean.Lower.TermVulkan

open Glean.Tensor Glean.Lower.Vulkan

--
-- Scalar dtype word packing (uniform uint32 SSBO layout)
--

private def glslScalarType : DType → Except String String
  | .f32 => .ok "float"
  | .i32 => .ok "int"
  | .u32 => .ok "uint"
  | .bool => .ok "bool"
  | d => .error s!"TermVulkan: unsupported scalar dtype {repr d}"

private def glslScalarZero : DType → Except String String
  | .f32 => .ok "0.0"
  | .i32 => .ok "0"
  | .u32 => .ok "0u"
  | .bool => .ok "false"
  | d => .error s!"TermVulkan: unsupported scalar dtype {repr d}"

private def glslScalarOne : DType → Except String String
  | .f32 => .ok "1.0"
  | .i32 => .ok "1"
  | .u32 => .ok "1u"
  | .bool => .ok "true"
  | d => .error s!"TermVulkan: unsupported scalar dtype {repr d}"

private def glslScalarConst : (d : DType) → d.Host → Except String String
  | .f32, v => .ok s!"uintBitsToFloat({v.toBits}u)"
  | .i32, v => .ok s!"int({v.toUInt32}u)"
  | .u32, v => .ok s!"{v}u"
  | .bool, v => .ok (if v then "true" else "false")
  | d, _ => .error s!"TermVulkan: unsupported scalar dtype {repr d}"

private def glslUnpackWord (d : DType) (wordExpr : String) : Except String String :=
  match d with
  | .f32 => .ok s!"uintBitsToFloat({wordExpr})"
  | .i32 => .ok s!"int({wordExpr})"
  | .u32 => .ok wordExpr
  | .bool => .ok s!"({wordExpr} != 0u)"
  | _ => .error s!"TermVulkan: unsupported scalar dtype {repr d}"

private def glslPackWord (d : DType) (varExpr : String) : Except String String :=
  match d with
  | .f32 => .ok s!"floatBitsToUint({varExpr})"
  | .i32 => .ok s!"uint({varExpr})"
  | .u32 => .ok varExpr
  | .bool => .ok s!"({varExpr} ? 1u : 0u)"
  | _ => .error s!"TermVulkan: unsupported scalar dtype {repr d}"

private def encodeScalarWord : (d : DType) → d.Host → Except String UInt32
  | .f32, v => .ok v.toBits
  | .i32, v => .ok v.toUInt32
  | .u32, v => .ok v
  | .bool, v => .ok (if v then 1 else 0)
  | d, _ => .error s!"TermVulkan: unsupported scalar dtype {repr d}"

private def decodeScalarWord : (d : DType) → UInt32 → Except String d.Host
  | .f32, w => .ok (Float32.ofBits w)
  | .i32, w => .ok w.toInt32
  | .u32, w => .ok w
  | .bool, w => .ok (w != 0)
  | d, _ => .error s!"TermVulkan: unsupported scalar dtype {repr d}"

mutual
  private def flatWordCount : Ty → Except String Nat
    | .tensor d shape =>
      if shape == #[] then do
        let _ ← glslScalarType d
        pure 1
      else
        .error s!"TermVulkan: non-scalar tensor shape {shape} not supported"
    | .tuple ts => flatWordCountList ts
    | .sum a b => do
      let na ← flatWordCount a
      let nb ← flatWordCount b
      pure (1 + na + nb)
    | .fn _ _ => .error "TermVulkan: function values cannot cross GPU buffer boundary"

  private def flatWordCountList : List Ty → Except String Nat
    | [] => .ok 0
    | t :: ts => do
      let n ← flatWordCount t
      let rest ← flatWordCountList ts
      pure (n + rest)
end

mutual
  private def encodeDenote : {ty : Ty} → Ty.Denote ty → Except String (Array UInt32)
    | .tensor d shape, v =>
      if h : shape = #[] then do
        let scalar : Value d.Host #[] := h ▸ v
        let w ← encodeScalarWord d scalar[0]
        pure #[w]
      else
        .error s!"TermVulkan: non-scalar tensor shape {shape} not supported"
    | .tuple ts, vs => encodeDenoteList ts vs
    | .sum a b, s => do
      let na ← flatWordCount a
      let nb ← flatWordCount b
      match s with
      | .inl va => do
        let wa ← encodeDenote va
        pure (#[0] ++ wa ++ Array.replicate nb 0)
      | .inr vb => do
        let wb ← encodeDenote vb
        pure (#[1] ++ Array.replicate na 0 ++ wb)
    | .fn _ _, _ => .error "TermVulkan: cannot encode function value"

  private def encodeDenoteList
    : (ts : List Ty) → Ty.DenoteList ts → Except String (Array UInt32)
    | [], _ => .ok #[]
    | _ :: ts, (v, rest) => do
      let w ← encodeDenote v
      let ws ← encodeDenoteList ts rest
      pure (w ++ ws)
end

private abbrev DecodeM := StateT Nat (Except String)

private def readWord (words : Array UInt32) : DecodeM UInt32 := do
  let idx ← modifyGet fun i => (i, i + 1)
  match words[idx]? with
  | some w => pure w
  | none => throw s!"TermVulkan: output buffer truncated at word {idx}"

mutual
  private def decodeDenote (words : Array UInt32) : (ty : Ty) → DecodeM (Ty.Denote ty)
    | .tensor d shape =>
      if h : shape = #[] then do
        let w ← readWord words
        let v ← MonadExcept.ofExcept (decodeScalarWord d w)
        let vec : Value d.Host #[] := ⟨#[v], rfl⟩
        pure (h ▸ vec)
      else
        throw s!"TermVulkan: non-scalar tensor shape {shape} not supported"
    | .tuple ts => decodeDenoteList words ts
    | .sum a b => do
      let tag ← readWord words
      let va ← decodeDenote words a
      let vb ← decodeDenote words b
      pure (if tag == 0 then .inl va else .inr vb)
    | .fn _ _ => throw "TermVulkan: cannot decode function value"

  private def decodeDenoteList
      (words : Array UInt32)
    : (ts : List Ty) → DecodeM (Ty.DenoteList ts)
    | [] => pure PUnit.unit
    | t :: ts => do
      let v ← decodeDenote words t
      let rest ← decodeDenoteList words ts
      pure (v, rest)
end

--
-- GLSL value representation and code generation
--

mutual
  private inductive GlslVal : Ty → Type where
    | scalar {d : DType} (varName : String) : GlslVal (.tensor d #[])
    | tuple {ts : List Ty} (elems : GlslEnv ts) : GlslVal (.tuple ts)
    | sum {a b : Ty} (tagVar : String) (left : GlslVal a) (right : GlslVal b) : GlslVal (.sum a b)
    | closure {Γ : List Ty} {a b : Ty} (env : GlslEnv Γ) (body : Term (a :: Γ) b)
      : GlslVal (.fn a b)
    | iterClosure {Γ : List Ty} {a b : Ty} (env : GlslEnv Γ) (body : Term (a :: Γ) (.sum a b))
      : GlslVal (.fn a b)
    | builtinFn {a b : Ty} (b' : Builtin (.fn a b)) : GlslVal (.fn a b)

  private inductive GlslEnv : List Ty → Type where
    | nil : GlslEnv []
    | cons {t : Ty} {ts : List Ty} (head : GlslVal t) (tail : GlslEnv ts) : GlslEnv (t :: ts)
end

private def lookupGlslEnv
    {Γ : List Ty}
    {ty : Ty}
  : Member ty Γ → GlslEnv Γ → GlslVal ty
  | .head, .cons v _ => v
  | .tail m, .cons _ rest => lookupGlslEnv m rest

private structure CodegenState where
  nextVar : Nat := 0
  lines : Array String := #[]

private abbrev CodegenM := StateT CodegenState (Except String)

private def freshVar (pfx : String) : CodegenM String :=
  modifyGet fun st => (s!"{pfx}{st.nextVar}", { st with nextVar := st.nextVar + 1 })

private def emitLine (indent line : String) : CodegenM Unit :=
  modify fun st => { st with lines := st.lines.push s!"{indent}{line}" }

mutual
  private def declareFresh (indent pfx : String) : (ty : Ty) → CodegenM (GlslVal ty)
    | .tensor d shape =>
      if h : shape = #[] then do
        let tyStr ← MonadExcept.ofExcept (glslScalarType d)
        let zStr ← MonadExcept.ofExcept (glslScalarZero d)
        let v ← freshVar pfx
        emitLine indent s!"{tyStr} {v} = {zStr};"
        pure (h ▸ GlslVal.scalar v)
      else
        throw s!"TermVulkan: non-scalar tensor shape {shape} not supported"
    | .tuple ts => do
      pure (.tuple (← declareFreshList indent pfx ts))
    | .sum a b => do
      let tag ← freshVar s!"{pfx}tag_"
      emitLine indent s!"bool {tag} = false;"
      let l ← declareFresh indent pfx a
      let r ← declareFresh indent pfx b
      pure (.sum tag l r)
    | .fn _ _ => throw "TermVulkan: cannot declare mutable local for function type"

  private def declareFreshList (indent pfx : String) : (ts : List Ty) → CodegenM (GlslEnv ts)
    | [] => pure .nil
    | t :: ts => do
      let h ← declareFresh indent pfx t
      let rest ← declareFreshList indent pfx ts
      pure (.cons h rest)
end

mutual
  private def assignVal (indent : String) : {ty : Ty} → GlslVal ty → GlslVal ty → CodegenM Unit
    | _, .scalar dst, .scalar src => emitLine indent s!"{dst} = {src};"
    | _, .tuple dsts, .tuple srcs => assignEnv indent dsts srcs
    | _, .sum dTag dL dR, .sum sTag sL sR => do
      emitLine indent s!"{dTag} = {sTag};"
      assignVal indent dL sL
      assignVal indent dR sR
    | _, _, _ => throw "TermVulkan: cannot assign function values"

  private def assignEnv (indent : String) : {ts : List Ty} → GlslEnv ts → GlslEnv ts → CodegenM Unit
    | [], .nil, .nil => pure ()
    | _ :: _, .cons d ds, .cons s ss => do
      assignVal indent d s
      assignEnv indent ds ss
end

mutual
  private def loadInputVal
      (indent : String)
      (slot : Nat)
    : (ty : Ty) → CodegenM (GlslVal ty × Nat)
    | .tensor d shape =>
      if h : shape = #[] then do
        let tyStr ← MonadExcept.ofExcept (glslScalarType d)
        let unpack ← MonadExcept.ofExcept (glslUnpackWord d s!"in_buf.data[{slot}u]")
        let v ← freshVar "in_"
        emitLine indent s!"{tyStr} {v} = {unpack};"
        pure (h ▸ GlslVal.scalar v, slot + 1)
      else
        throw s!"TermVulkan: non-scalar input shape {shape} not supported"
    | .tuple ts => do
      let (env, nextSlot) ← loadInputList indent slot ts
      pure (.tuple env, nextSlot)
    | .sum a b => do
      let tag ← freshVar "in_tag_"
      emitLine indent s!"bool {tag} = (in_buf.data[{slot}u] != 0u);"
      let (l, slot1) ← loadInputVal indent (slot + 1) a
      let (r, slot2) ← loadInputVal indent slot1 b
      pure (.sum tag l r, slot2)
    | .fn _ _ => throw "TermVulkan: function input not supported"

  private def loadInputList
      (indent : String)
      (slot : Nat)
    : (ts : List Ty) → CodegenM (GlslEnv ts × Nat)
    | [] => pure (.nil, slot)
    | t :: ts => do
      let (h, slot1) ← loadInputVal indent slot t
      let (rest, slot2) ← loadInputList indent slot1 ts
      pure (.cons h rest, slot2)
end

mutual
  private def storeOutputVal
      (indent : String)
      (slot : Nat)
    : {ty : Ty} → GlslVal ty → CodegenM Nat
    | _, .scalar (d := d) v => do
      let packed ← MonadExcept.ofExcept (glslPackWord d v)
      emitLine indent s!"out_buf.data[{slot}u] = {packed};"
      pure (slot + 1)
    | _, .tuple elems => storeOutputList indent slot elems
    | _, .sum tag l r => do
      emitLine indent s!"out_buf.data[{slot}u] = ({tag} ? 1u : 0u);"
      let slot1 ← storeOutputVal indent (slot + 1) l
      storeOutputVal indent slot1 r
    | _, _ => throw "TermVulkan: function output not supported"

  private def storeOutputList
      (indent : String)
      (slot : Nat)
    : {ts : List Ty} → GlslEnv ts → CodegenM Nat
    | [], .nil => pure slot
    | _ :: _, .cons h rest => do
      let slot1 ← storeOutputVal indent slot h
      storeOutputList indent slot1 rest
end

private def emitArithGlsl
    (d : DType)
    {k : Nat}
    (arg : Fin k → String)
  : Op k → Except String String
  | .neg => .ok s!"(-{arg 0})"
  | .abs => do
    let z ← glslScalarZero d
    .ok s!"({arg 0} < {z} ? -{arg 0} : {arg 0})"
  | .relu => do
    let z ← glslScalarZero d
    .ok s!"({z} < {arg 0} ? {arg 0} : {z})"
  | .step => do
    let z ← glslScalarZero d
    let o ← glslScalarOne d
    .ok s!"({z} < {arg 0} ? {o} : {z})"
  | .sign => do
    let z ← glslScalarZero d
    let o ← glslScalarOne d
    .ok s!"({z} < {arg 0} ? {o} : ({arg 0} < {z} ? -{o} : {z}))"
  | .add => .ok s!"({arg 0} + {arg 1})"
  | .sub => .ok s!"({arg 0} - {arg 1})"
  | .mul => .ok s!"({arg 0} * {arg 1})"
  | .div => .ok s!"({arg 0} / {arg 1})"

private def emitCmpGlsl (a b : String) : CmpOp → String
  | .lt => s!"({a} < {b})"
  | .le => s!"({a} <= {b})"
  | .eq => s!"({a} == {b})"

private def emitBoolGlsl {k : Nat} (arg : Fin k → String) : BoolOp k → String
  | .not => s!"(!{arg 0})"
  | .and => s!"({arg 0} && {arg 1})"
  | .or => s!"({arg 0} || {arg 1})"

private def extractScalarArgs
    {d : DType}
  : (k : Nat) → GlslEnv (List.replicate k (.tensor d #[])) → Vector String k
  | 0, .nil => ⟨#[], rfl⟩
  | k + 1, .cons (.scalar v) rest =>
    let tail := extractScalarArgs k rest
    ⟨#[v] ++ tail.toArray, by simp [tail.size_toArray]; omega⟩

private def emitBuiltinVal
    (indent : String)
  : {ty : Ty} → Builtin ty → CodegenM (GlslVal ty)
  | _, .literal (d := d) (shape := shape) value =>
    if h : shape = #[] then do
      let tyStr ← MonadExcept.ofExcept (glslScalarType d)
      let scalar : Value d.Host #[] := h ▸ value
      let cStr ← MonadExcept.ofExcept (glslScalarConst d scalar[0])
      let v ← freshVar "c_"
      emitLine indent s!"{tyStr} {v} = {cStr};"
      pure (h ▸ GlslVal.scalar v)
    else
      throw s!"TermVulkan: non-scalar literal shape {shape} not supported"
  | _, .op op => pure (.builtinFn (.op op))
  | _, .cmp op => pure (.builtinFn (.cmp op))
  | _, .boolOp op => pure (.builtinFn (.boolOp op))
  | _, .reduce op axis => pure (.builtinFn (.reduce op axis))
  | _, .view axes => pure (.builtinFn (.view axes))
  | _, .inl => pure (.builtinFn .inl)
  | _, .inr => pure (.builtinFn .inr)
  | _, .branch => pure (.builtinFn .branch)
  | _, .case => pure (.builtinFn .case)

mutual
  private def emitTerm
      {Γ : List Ty}
      {ty : Ty}
      (fuel : Nat)
      (indent : String)
      (env : GlslEnv Γ)
      (t : Term Γ ty)
    : CodegenM (GlslVal ty) :=
    match fuel with
    | 0 => throw "TermVulkan: exceeded codegen fuel"
    | fuel' + 1 =>
      match t with
      | .var idx => pure (lookupGlslEnv idx env)
      | .builtin b => emitBuiltinVal indent b
      | .tuple elems => do pure (.tuple (← emitTerms fuel' indent env elems))
      | .proj src idx => do
        match ← emitTerm fuel' indent env src with
        | .tuple elems => pure (lookupGlslEnv idx elems)
      | .lam body => pure (.closure env body)
      | .iter body => pure (.iterClosure env body)
      | .let_ rhs body => do
        let v ← emitTerm fuel' indent env rhs
        emitTerm fuel' indent (.cons v env) body
      | .app fn arg => do
        let fnVal ← emitTerm fuel' indent env fn
        let argVal ← emitTerm fuel' indent env arg
        emitApp fuel' indent fnVal argVal
  termination_by fuel

  private def emitTerms
      {Γ : List Ty}
      {ts : List Ty}
      (fuel : Nat)
      (indent : String)
      (env : GlslEnv Γ)
      (tsTerm : Terms Γ ts)
    : CodegenM (GlslEnv ts) :=
    match fuel with
    | 0 => throw "TermVulkan: exceeded codegen fuel"
    | fuel' + 1 =>
      match tsTerm with
      | .nil => pure .nil
      | .cons head tail => do
        let h ← emitTerm fuel' indent env head
        let t ← emitTerms fuel' indent env tail
        pure (.cons h t)
  termination_by fuel

  private def emitApp
      (fuel : Nat)
      (indent : String)
    : {a b : Ty} → GlslVal (.fn a b) → GlslVal a → CodegenM (GlslVal b)
    | _, _, fnVal, argVal =>
      match fuel with
      | 0 => throw "TermVulkan: exceeded codegen fuel"
      | fuel' + 1 =>
        match fnVal, argVal with
        | .closure cloEnv body, argVal =>
          emitTerm fuel' indent (.cons argVal cloEnv) body
        | .iterClosure (a := a) (b := b) cloEnv body, initVal => do
          let stateVars ← declareFresh indent "st_" a
          assignVal indent stateVars initVal
          let resVars ← declareFresh indent "res_" b
          emitLine indent "while (true) {"
          let innerIndent := indent ++ "  "
          let stepVal ← emitTerm fuel' innerIndent (.cons stateVars cloEnv) body
          match stepVal with
          | .sum tagVar leftVal rightVal =>
            emitLine innerIndent s!"if (!{tagVar}) \{"
            assignVal (innerIndent ++ "  ") stateVars leftVal
            emitLine (innerIndent ++ "  ") "continue;"
            emitLine innerIndent "} else {"
            assignVal (innerIndent ++ "  ") resVars rightVal
            emitLine (innerIndent ++ "  ") "break;"
            emitLine innerIndent "}"
          emitLine indent "}"
          pure resVars
        | .builtinFn b, argVal => emitBuiltinApp fuel' indent b argVal
  termination_by fuel

  private def emitBuiltinApp
      (fuel : Nat)
      (indent : String)
    : {a b : Ty} → Builtin (.fn a b) → GlslVal a → CodegenM (GlslVal b)
    | _, _, fnBuiltin, argVal =>
      match fuel with
      | 0 => throw "TermVulkan: exceeded codegen fuel"
      | fuel' + 1 =>
        match fnBuiltin with
        | .op (d := d) (shape := shape) (k := k) operator =>
          match argVal with
          | .tuple argEnv =>
            if h : shape = #[] then do
              let args := extractScalarArgs k (h ▸ argEnv)
              let tyStr ← MonadExcept.ofExcept (glslScalarType d)
              let exprStr ← MonadExcept.ofExcept (emitArithGlsl d (fun i => args[i]) operator)
              let v ← freshVar "v_"
              emitLine indent s!"{tyStr} {v} = {exprStr};"
              pure (h ▸ GlslVal.scalar v)
            else
              throw s!"TermVulkan: non-scalar op shape {shape} not supported"
        | .cmp (d := d) (shape := shape) operator =>
          match argVal with
          | .tuple argEnv =>
            if h : shape = #[] then
              match h ▸ argEnv with
              | .cons (.scalar aVar) (.cons (.scalar bVar) .nil) => do
                let v ← freshVar "cmp_"
                emitLine indent s!"bool {v} = {emitCmpGlsl aVar bVar operator};"
                pure (h ▸ GlslVal.scalar v)
            else
              throw s!"TermVulkan: non-scalar cmp shape {shape} not supported"
        | .boolOp (shape := shape) (k := k) operator =>
          match argVal with
          | .tuple argEnv =>
            if h : shape = #[] then do
              let args := extractScalarArgs k (h ▸ argEnv)
              let v ← freshVar "b_"
              emitLine indent s!"bool {v} = {emitBoolGlsl (fun i => args[i]) operator};"
              pure (h ▸ GlslVal.scalar v)
            else
              throw s!"TermVulkan: non-scalar boolOp shape {shape} not supported"
        | .inl (b := b) => do
          let tag ← freshVar "tag_"
          emitLine indent s!"bool {tag} = false;"
          let rightDefault ← declareFresh indent "def_" b
          pure (.sum tag argVal rightDefault)
        | .inr (a := a) => do
          let tag ← freshVar "tag_"
          emitLine indent s!"bool {tag} = true;"
          let leftDefault ← declareFresh indent "def_" a
          pure (.sum tag leftDefault argVal)
        | .branch (r := r) =>
          match argVal with
          | .tuple (.cons (.scalar condVar) (.cons thenFn (.cons elseFn .nil))) => do
            let resVars ← declareFresh indent "br_" r
            emitLine indent s!"if ({condVar}) \{"
            let thenRes ← emitApp fuel' (indent ++ "  ") thenFn (.tuple .nil)
            assignVal (indent ++ "  ") resVars thenRes
            emitLine indent "} else {"
            let elseRes ← emitApp fuel' (indent ++ "  ") elseFn (.tuple .nil)
            assignVal (indent ++ "  ") resVars elseRes
            emitLine indent "}"
            pure resVars
        | .case (r := r) =>
          match argVal with
          | .tuple (.cons (.sum tagVar leftVal rightVal) (.cons onLeft (.cons onRight .nil))) => do
            let resVars ← declareFresh indent "cs_" r
            emitLine indent s!"if (!{tagVar}) \{"
            let leftRes ← emitApp fuel' (indent ++ "  ") onLeft leftVal
            assignVal (indent ++ "  ") resVars leftRes
            emitLine indent "} else {"
            let rightRes ← emitApp fuel' (indent ++ "  ") onRight rightVal
            assignVal (indent ++ "  ") resVars rightRes
            emitLine indent "}"
            pure resVars
        | .reduce .. => throw "TermVulkan: reduce is not supported in scalar Term shader"
        | .view .. => throw "TermVulkan: view is not supported in scalar Term shader"
  termination_by fuel
end

--
-- Shader assembly, compilation, and execution
--

/-- Emit a standalone Vulkan GLSL 450 compute shader for a closed scalar `Term`. -/
def emitGlsl {a b : Ty} (term : Term [] (.fn a b)) : Except String String := do
  let build : CodegenM Unit := do
    let (inVal, _) ← loadInputVal "  " 0 a
    let fnVal ← emitTerm 100000 "  " .nil term
    let outVal ← emitApp 100000 "  " fnVal inVal
    let _ ← storeOutputVal "  " 0 outVal
    pure ()
  let ((), st) ← build.run {}
  let header :=
    [ "#version 450"
    , "layout(local_size_x = 1) in;"
    , "layout(std430, binding = 0) writeonly buffer Out { uint data[]; } out_buf;"
    , "layout(std430, binding = 1) readonly buffer In { uint data[]; } in_buf;"
    , "void main() {"
    ]
  pure (String.intercalate "\n" (header ++ st.lines.toList ++ ["}"]))

/-- A compiled single-shader Vulkan executable for a closed scalar `Term`. -/
structure Executable (a b : Ty) where
  graph : Vulkan.Graph
  inBuf : Vulkan.Buffer
  outBuf : Vulkan.Buffer
  outWords : Nat

def compile
    {a b : Ty}
    (ctx : Vulkan.Context)
    (term : Term [] (.fn a b))
  : IO (Executable a b) := do
  let glsl ← IO.ofExcept (emitGlsl term)
  let inWords ← IO.ofExcept (flatWordCount a)
  let outWords ← IO.ofExcept (flatWordCount b)
  let inBuf ← ctx.allocBuffer ((max 1 inWords) * 4).toUSize
  let outBuf ← ctx.allocBuffer ((max 1 outWords) * 4).toUSize
  let gb ← ctx.newGraph
  gb.addDispatch glsl #[outBuf, inBuf] 1 1 1
  let graph ← gb.finalize
  pure { graph, inBuf, outBuf, outWords }

def Executable.run
    {a b : Ty}
    (exec : Executable a b)
    (input : Ty.Denote a)
  : IO (Ty.Denote b) := do
  let words ← IO.ofExcept (encodeDenote input)
  if words.size > 0 then
    exec.inBuf.writeUInt32 words
  exec.graph.dispatch
  let outArr ←
    if exec.outWords > 0 then exec.outBuf.readUInt32 exec.outWords.toUSize
    else pure #[]
  IO.ofExcept ((decodeDenote outArr b).run' 0)

end Glean.Lower.TermVulkan
