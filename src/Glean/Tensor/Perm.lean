import Std

namespace Glean.Tensor

--
-- Perm
--

/-- A permutation of `n` axes. -/
abbrev Perm (n : Nat) := Vector (Fin n) n

def Perm.swap {n : Nat} (i j : Fin n) : Perm n :=
  Vector.ofFn fun k => if k == i then j else if k == j then i else k

def Perm.apply
    {α : Type}
    {n : Nat}
    (perm : Perm n)
    (v : Vector α n)
  : Vector α n :=
  Vector.ofFn fun i => v[perm[i]]

/-- Inverse permutation mapping each old axis index to its new position. -/
def Perm.inv {n : Nat} (perm : Perm n) : Perm n :=
  Vector.ofFn fun oldAxis =>
    ((List.finRange n).find? fun newAxis => perm[newAxis] == oldAxis).getD oldAxis

/-- Find a permutation `p` such that `p.apply src == dst`, if one exists. -/
def Perm.findMatching
    {α : Type}
    [BEq α]
    {n : Nat}
    (src dst : Vector α n)
  : Option (Perm n) :=
  let claim (target : α) : StateT (List (Fin n)) Option (Fin n) := do
    let used ← get
    let axis ← (List.finRange n).find? fun i => !used.contains i && src[i] == target
    set (axis :: used)
    pure axis
  (dst.mapM claim).run' []

--
-- Checks
--

#guard ((Perm.swap (n := 3) ⟨0, by decide⟩ ⟨2, by decide⟩).apply
  ⟨#[10, 20, 30], rfl⟩).toArray == #[30, 20, 10]

#guard (Perm.findMatching ⟨#[20, 30, 10], rfl⟩ ⟨#[10, 20, 30], rfl⟩).map
  (fun p => (p.apply ⟨#[20, 30, 10], rfl⟩).toArray) == some #[10, 20, 30]

#guard Perm.findMatching ⟨#[1, 2], rfl⟩ ⟨#[1, 3], rfl⟩ == none
#guard ((Perm.inv (n := 3)
  ⟨#[⟨1, by decide⟩, ⟨2, by decide⟩, ⟨0, by decide⟩], rfl⟩).toArray.map (·.val)) == #[2, 0, 1]

end Glean.Tensor
