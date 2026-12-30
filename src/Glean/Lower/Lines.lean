import Std.Data.HashSet

namespace Glean.Lower

/-!
# Lines of a shader

A shader as what it is made of, until it is all there. Whoever writes a line does not ask whether
someone will want what it gives. At the end the lines are kept that something needs, from what is
seen outside back to where it comes from. So a loop has all of its state at first, and in the end
only the parts that are read, and those that make them.
-/

inductive Line where
  /--
  It gives `name` a value, or changes it, and is made of `uses`. Without a name it does something
  that is seen outside.
  -/
  | line (name : Option String) (text : String) (uses : List String)
  /-- It ends the block that it is in, and is needed if that is. -/
  | leave (text : String) (uses : List String)
  | block (head : String) (uses : List String) (lines : Array Line)
  /--
  What makes the next state of a loop. It is not needed after the last turn, if `last` is not.
  -/
  | next (isLast last : String) (uses : List String) (lines : Array Line)

/--
Whether something in `lines` is needed by `needed`, and what that is with all that these need.
-/
private partial def mark (needed : Std.HashSet String) (lines : Array Line)
  : Bool × Std.HashSet String :=
  let add (needed : Std.HashSet String) (uses : List String) := needed.insertMany uses
  let (isNeeded, needed) := lines.foldr (init := (false, needed)) fun line (isNeeded, needed) =>
    match line with
    | .line name _ uses =>
      if name.all needed.contains then (true, add needed uses) else (isNeeded, needed)
    | .leave .. => (isNeeded, needed)
    | .block _ uses lines =>
      let (isInner, needed) := mark needed lines
      if isInner then (true, add needed uses) else (isNeeded, needed)
    | .next _ _ uses lines =>
      let (isInner, needed) := mark needed lines
      if isInner then (true, add needed uses) else (isNeeded, needed)
  if !isNeeded then (false, needed) else
  (true, lines.foldl (init := needed) fun needed line => match line with
    | .leave _ uses => add needed uses
    | _ => needed)

/-- All that is needed in `lines`. What one turn of a loop makes may be needed by the next. -/
partial def neededIn (lines : Array Line) (known : Std.HashSet String := {}) : Std.HashSet String :=
  let (_, needed) := mark known lines
  if needed.size == known.size then needed else neededIn lines needed

/-- The text of those of `lines` that `needed` has a use for. -/
partial def textOf (needed : Std.HashSet String) (lines : Array Line) : List String :=
  let indent (lines : List String) : List String := lines.map ("  " ++ ·)
  let isNeeded := lines.any fun line => (mark needed #[line]).1
  if !isNeeded then [] else
  lines.toList.flatMap fun
    | .line name text _ => if name.all needed.contains then [text] else []
    | .leave text _ => [text]
    | .block head _ lines => match textOf needed lines with
      | [] => []
      | inner => (head ++ " {") :: indent inner ++ ["}"]
    | .next isLast last _ lines => match textOf needed lines with
      | [] => []
      | inner =>
        let head := if needed.contains last then "{" else s!"if (!({isLast})) \{"
        head :: indent inner ++ ["}"]

end Glean.Lower
