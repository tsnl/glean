import Glean.Graph

namespace Glean

/-!
A graph as text, a line for each op, with what it makes in front of it: `%4, %5 = loop %0, %1`. The
arms of a branch and the body of a loop are indented under it, so an op is where it is computed.
What is under `lazy` is computed when something first reads it.
-/

--
-- Values and types
--

private def commas {α : Type} [ToString α] (parts : List α) : String :=
  ", ".intercalate (parts.map toString)

private def DType.name : DType → String
  | .f32 => "f32"
  | .f16 => "f16"
  | .i32 => "i32"
  | .u32 => "u32"

private def Ty.text (ty : Ty) : String :=
  s!"{ty.dtype.name}[{commas ty.shape.toList}]"

private instance {d : DType} : ToString d.Host :=
  match d with
  | .f32 => inferInstanceAs (ToString Float32)
  | .f16 => ⟨fun value => toString (Datatype.toFloat value)⟩
  | .i32 => inferInstanceAs (ToString Int32)
  | .u32 => inferInstanceAs (ToString UInt32)

private def Unary.name : Unary → String
  | .neg => "neg"
  | .exp => "exp"
  | .sqrt => "sqrt"

private def Binary.name : Binary → String
  | .add => "add"
  | .sub => "sub"
  | .mul => "mul"
  | .div => "div"

private def ReduceOp.name : ReduceOp → String
  | .add => "add"
  | .mul => "mul"
  | .max => "max"
  | .min => "min"

private def View.text {raw shape : Shape} (view : View raw shape) : String :=
  s!"[{view.offset}; {commas view.strides.toList}]"

--
-- Blocks
--

/-- What each tensor in scope is called. -/
private abbrev Names := List (List String)

private def Names.get {Γ : Context} (names : Names) {ty : Ty} : Var Γ ty → String
  | .read (raw := raw) (shape := shape) binder out view =>
    let name := ((names[binder.position]?.bind (·[out.position]?))).getD "?"
    if raw == shape && view.dense then name else name ++ view.text

private def Names.getAll {Γ : Context} (names : Names) {tys : List Ty} (vars : Vars Γ tys)
  : String :=
  commas (vars.toHList.toList names.get)

private abbrev Printer := StateM Nat

private def newNames (tys : List Ty) : Printer (List String) :=
  tys.mapM fun _ => modifyGet fun next => (s!"%{next}", next + 1)

private def indent (lines : List String) : List String :=
  lines.map ("  " ++ ·)

/-- `made = text :: types`, and then what the op runs. -/
private def line (tys : List Ty) (made : List String) (text : String) (runs : List String := [])
  : List String :=
  s!"{commas made} = {text} :: {commas (tys.map Ty.text)}" :: indent runs

/-- A literal of one element is written where it is read, by its value. -/
private def scalar? {Γ : Context} {made : List Ty} : Op Var Block Γ made → Option String
  | .literal (d := d) value =>
    match value.toList with
    | [one] => some (toString (one : d.Host))
    | _ => none
  | _ => none

mutual
  private partial def Block.lines {Γ : Context} {outs : List Ty} (names : Names)
    : Block Γ outs → Printer (List String)
    | .return results => return [s!"return {names.getAll results}"]
    | .let_ (made := made) op rest => do
      match scalar? op with
      | some value => rest.lines ([value] :: names)
      | none =>
        let here ← newNames made
        let (text, runs) ← op.lines names
        return line made here text runs ++ (← rest.lines (here :: names))
    | .lazy (made := made) value rest => do
      let here ← newNames made
      return line made here "lazy" (← value.lines names) ++ (← rest.lines (here :: names))

  /-- What an op is, and the lines of what it runs. -/
  private partial def Op.lines {Γ : Context} {made : List Ty} (names : Names)
    : Op Var Block Γ made → Printer (String × List String)
    | .literal (shape := shape) value =>
      let shown := commas (value.toList.take 8) ++ if shape.numel > 8 then ", …" else ""
      return (s!"literal {shown}", [])
    | .coordinate axis => return (s!"coordinate({axis})", [])
    | .copy x => return (s!"copy {names.get x}", [])
    | .unary f x => return (s!"{f.name} {names.get x}", [])
    | .binary f x y => return (s!"{f.name} {names.get x}, {names.get y}", [])
    | .lt x y => return (s!"lt {names.get x}, {names.get y}", [])
    | .select mask x y => return (s!"select {names.get mask}, {names.get x}, {names.get y}", [])
    | .convert .value d x => return (s!"cast({d.name}) {names.get x}", [])
    | .convert .bits d x => return (s!"bitcast({d.name}) {names.get x}", [])
    | .reduce f axis x => return (s!"reduce({f.name}, {axis}) {names.get x}", [])
    | .gather x indices => return (s!"gather {names.get x}, {names.get indices}", [])
    | .scatterAdd into x => return (s!"scatterAdd({into.text}) {names.get x}", [])
    | .scatterAddAt x indices => return (s!"scatterAddAt {names.get x}, {names.get indices}", [])
    | .branch flag ifNonzero ifZero => do
      let nonzero ← ifNonzero.lines names
      let zero ← ifZero.lines names
      return (s!"branch {names.get flag}", "nonzero:" :: indent nonzero ++ "zero:" :: indent zero)
    | .loop (state := state) _ init body => do
      let here ← newNames state
      let step ← body.lines (here :: names)
      return (s!"loop {names.getAll init}", line state here "state" ++ step)
end

private def Block.text {Γ : Context} {outs : List Ty} (block : Block Γ outs) : Printer String := do
  let names ← Γ.mapM fun frame => newNames frame.tys
  let inputs := (Γ.zip names).flatMap fun (frame, names) => line frame.tys names "inputs"
  return "\n".intercalate (inputs ++ (← block.lines names))

instance {Γ : Context} {outs : List Ty} : ToString (Block Γ outs) :=
  ⟨fun block => (block.text.run 0).1⟩

end Glean
