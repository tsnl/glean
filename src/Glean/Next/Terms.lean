import Glean.Next.Core

namespace Glean.Next

/-!
The terms that a program is made of, each once and after its own parts. A term holds its parts as a
tree does, in which one that is used twice is there twice, so whatever goes through a program goes
through these.
-/

structure Terms where
  all : Array AnyTerm := #[]
  /-- The number of each. -/
  private numbers : Std.HashMap AnyTerm Nat := {}

private partial def Terms.push {t : Ty} (x : Term t) : StateM Terms Unit := do
  if (← get).numbers.contains ⟨x⟩ then return
  let _ ← x.mapM fun _ part => do push part; pure part
  modify fun { all, numbers } =>
    let number := all.size
    { all := all.push ⟨x⟩, numbers := numbers.insert ⟨x⟩ number }

/-- The number of `x`, which has to be the very one that is among `terms`, and no copy. -/
def Terms.number (terms : Terms) {t : Ty} (x : Term t) : Nat :=
  terms.numbers[AnyTerm.mk x]?.getD (panic! "terms: a term is not among those of the program")

/-- `x` with one term for all that are equal, and what it is made of. -/
def Terms.of {t : Ty} (x : Term t) : Term t × Terms :=
  let x := ShareCommon.shareCommon' x
  (x, ((Terms.push x).run {}).2)

/-- What `x` is made of, each with the variables that stand for something in it. -/
def Term.parts {t : Ty} (x : Term t) : List (List Nat × AnyTerm) :=
  let parts : StateM (Array (List Nat × AnyTerm)) (Term t) :=
    x.mapM fun bound part => do modify (·.push (bound, ⟨part⟩)); pure part
  (parts.run #[]).2.toList

/-- The parts of a value that are kept one by one: each array, and numbers that are not in one. -/
def Ty.components (t : Ty) : List Ty :=
  if !t.hasArray then if t.words == 0 then [] else [t] else
  match t with
  | .pair s t => s.components ++ t.components
  | t => [t]

def Term.components {t : Ty} (x : Term t) : List AnyTerm :=
  if !t.hasArray then if t.words == 0 then [] else [⟨x⟩] else
  match t with
  | .pair _ _ => x.first.components ++ x.second.components
  | _ => [⟨x⟩]

end Glean.Next
