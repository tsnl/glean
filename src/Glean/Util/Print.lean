import Glean.Util.Graph

namespace Glean

/-!
A graph as text: a line for each `Fn`, by its number, such as `%2 = add %0, %1 :: f32[4]`. A map of
no operands is written where it is read instead: a constant by its value, and `index` by its name.
-/

private def commas {α : Type} [ToString α] (parts : List α) : String :=
  ", ".intercalate (parts.map toString)

--
-- Names
--

private def DType.name : DType → String
  | .f32 => "f32"
  | .f16 => "f16"
  | .i32 => "i32"
  | .u32 => "u32"

private instance {d : DType} : ToString d.Host :=
  match d with
  | .f32 => inferInstanceAs (ToString Float32)
  | .f16 => ⟨fun value => toString (DType.toFloat value)⟩
  | .i32 => inferInstanceAs (ToString Int32)
  | .u32 => inferInstanceAs (ToString UInt32)

private def ScalarFn.name {args : List DType} {d : DType} : ScalarFn args d → String
  | .const value => toString value
  | .index => "index"
  | .neg => "neg"
  | .exp => "exp"
  | .sqrt => "sqrt"
  | .add => "add"
  | .sub => "sub"
  | .mul => "mul"
  | .div => "div"
  | .lt => "lt"
  | .select => "select"
  | .convert .value _ => "cast"
  | .convert .bits _ => "bitcast"

private def Fold.name : Fold → String
  | .add => "add"
  | .mul => "mul"
  | .max => "max"
  | .min => "min"

--
-- Graphs
--

private def View.text {shape : Shape} (view : View shape) : String :=
  s!"[{view.offset}; {commas view.strides.toList}]"

/-- The function of a map of no operands. -/
private def Fn.source? {d : DType} {shape : Shape} : Fn d shape → Option (ScalarFn [] d)
  | .map f .nil => some f
  | _ => none

/-- What something in `graph` reads as `t`: a `Fn`, through a view if not all of it in order. -/
private def Graph.nameOf (graph : Graph) {d : DType} {shape : Shape} (t : Tensor d shape)
  : String :=
  let name := (t.fn.source?.map (·.name)).getD s!"%{graph.number t.fn}"
  match t.fn.source? with
  | some (.const _) => name
  | _ => if t.raw == shape && t.view.dense then name else name ++ t.view.text

private def Graph.namesOf (graph : Graph) {args : List DType} {shape : Shape}
  : TensorsOfShape args shape → List String
  | .nil => []
  | .cons x rest => graph.nameOf x :: graph.namesOf rest

/-- The line of `fn`, if it has one. -/
private def Graph.line (graph : Graph) : AnyFn → Option String := fun { d, shape, fn } => do
  let text ← match fn with
    | .param number => some s!"param {number}"
    | .map _ .nil => none
    | .map f xs => some s!"{f.name} {commas (graph.namesOf xs)}"
    | .remap (space := space) f x source target =>
      some (s!"remap({f.name}) {graph.nameOf x.whole} over [{commas space.toList}] " ++
        s!"from {graph.nameOf source} to {graph.nameOf target}")
    | .scan a b axis backward start =>
      some (s!"scan {graph.nameOf a}, {graph.nameOf b} along {axis} from {start}" ++
        (if backward then " backward" else ""))
  pure s!"%{graph.number fn} = {text} :: {d.name}[{commas shape.toList}]"

instance : ToString Graph :=
  ⟨fun graph => "\n".intercalate (graph.fns.toList.filterMap graph.line)⟩

end Glean
