import Glean.Next.Value

namespace Glean.Next

/-!
Terms as text, to read what a gradient or a law made. What is used more than once gets a name, in
the scope of the innermost variable that it is a function of.
-/

private structure Scope where
  name : Nat
  known : Std.HashMap AnyTerm String := {}
  lines : Array String := #[]
deriving Inhabited

private structure Printing where
  scopes : Array Scope := #[{ name := 0 }]
  uses : Std.HashMap AnyTerm Nat := {}
  named : Nat := 0

private abbrev PrintM := StateM Printing

private partial def countUses {t : Ty} (x : Term t) : PrintM Unit := do
  let seen := (← get).uses.getD ⟨x⟩ 0
  modify fun printing => { printing with uses := printing.uses.insert ⟨x⟩ (seen + 1) }
  if seen == 0 then let _ ← x.mapM fun _ part => do countUses part; pure part

private def isPlain {t : Ty} : Term t → Bool
  | .var .. | .lit _ | .unit | .fst (.var ..) | .snd (.var ..) => true
  | _ => false

private def literal : {d : DType} → d.Host → String
  | .i32, value => toString value.toInt
  | .u32, value => s!"{value}u"
  | _, value => toString (repr (DType.toFloat value))

private def symbol {a b d : DType} : ScalarFn [a, b] d → String
  | .add => "+" | .sub => "-" | .mul => "*" | .div => "/" | .lt => "<"

private def function {a d : DType} : ScalarFn [a] d → String
  | .neg => "-" | .exp => "exp " | .log => "log " | .sqrt => "sqrt "
  | .convert .value d => s!"{(repr d).pretty.replace "Glean.DType." ""} "
  | .convert .bits d => s!"{(repr d).pretty.replace "Glean.DType." ""}bits "

private def indented (lines : Array String) : Array String :=
  lines.map ("  " ++ ·)

/-- The lines of a scope that `x` ends, whose variable is `name`. -/
private def inScope (name : Nat) (x : PrintM String) : PrintM (Array String) := do
  modify fun printing => { printing with scopes := printing.scopes.push { name } }
  let last ← x
  let lines := ((← get).scopes.back?.map (·.lines)).getD #[]
  modify fun printing => { printing with scopes := printing.scopes.pop }
  pure (lines.push last)

private def block (head : String) (body : Array String) : String :=
  if body.size == 1 && !body[0]!.contains '\n' then s!"{head} {body[0]!}"
  else
    let lines := body.flatMap fun line => (line.splitOn "\n").toArray
    "\n".intercalate (head :: (indented lines).toList)

mutual
  private partial def print {t : Ty} (x : Term t) : PrintM String := do
    if isPlain x || (← get).uses.getD ⟨x⟩ 0 ≤ 1 then return ← expression x
    let scopes := (← get).scopes
    let scope := (List.range scopes.size).reverse.find? (scopes[·]?.any (x.uses ·.name)) |>.getD 0
    if let some known := scopes[scope]?.bind (·.known[AnyTerm.mk x]?) then return known
    -- What a term of an outer scope is made of has to be printed there.
    let inner := scopes.extract (scope + 1) scopes.size
    modify fun printing => { printing with scopes := printing.scopes.take (scope + 1) }
    let made ← expression x
    let name := s!"t{(← get).named}"
    modify fun printing =>
      { printing with
        named := printing.named + 1
        scopes := printing.scopes.modify scope (fun scope =>
          { scope with known := scope.known.insert ⟨x⟩ name
                       lines := scope.lines.push (block s!"let {name} :=" #[made]) }) ++ inner }
    pure name

  private partial def expression : {t : Ty} → Term t → PrintM String
    | _, .var name _ => pure s!"x{name}"
    | _, .lit value => pure (literal value)
    | _, .one f x => return s!"{function f}{← atom x}"
    | _, .two f x y => return s!"{← atom x} {symbol f} {← atom y}"
    | _, .unit => pure "()"
    | _, .pair x y => return s!"({← print x}, {← print y})"
    | _, .fst x => return s!"{← atom x}.1"
    | _, .snd x => return s!"{← atom x}.2"
    | _, .choose mask x y => return s!"if {← print mask} then {← print x} else {← print y}"
    | _, .array n place x => return block s!"for x{place} < {n} =>" (← inScope place (print x))
    | _, .get xs i => return s!"{← atom xs}[{← print i}]"
    | _, .oneHot i x => return s!"oneHot {← atom i} {← atom x}"
    | _, .add x y => return s!"{← atom x} + {← atom y}"
    | _, .sum place count x =>
      return block s!"sum x{place} < {← atom count} =>" (← inScope place (print x))
    | _, .loop most count start turn state done next => do
      let head := s!"loop x{state} from {← atom start} for x{turn} < {← atom count}, {most} =>"
      let body ← inScope turn do
        let lines ← inScope state do
          let done ← if done.isZero then pure "" else return s!"until {← print done}\n"
          return done ++ (← print next)
        return "\n".intercalate lines.toList
      return block head body

  private partial def atom {t : Ty} (x : Term t) : PrintM String := do
    let text ← print x
    pure (if text.contains ' ' && !text.startsWith "(" then s!"({text})" else text)
end

/-- `x` as text. -/
def Term.pretty {t : Ty} (x : Term t) : String :=
  let x := ShareCommon.shareCommon' x
  let (last, { scopes, .. }) := (do countUses x; print x : PrintM String).run {}
  "\n".intercalate (scopes[0]!.lines.push last).toList

end Glean.Next
