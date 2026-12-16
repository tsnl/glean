import Std

namespace Glean.Tensor.Perm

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

/-- Find a permutation `p` such that `p.apply src == dst`, if one exists. -/
def Perm.findMatching
    {α : Type}
    [BEq α]
    {n : Nat}
    (src dst : Vector α n)
  : Option (Perm n) :=
  let rec go
      (j : Nat)
      (used : Array Bool)
      (acc : Array (Fin n))
    : Option (Array (Fin n)) :=
    if hj : j < n then
      let target := dst[j]
      let rec findAxis (i : Nat) : Option (Fin n) :=
        if hi : i < n then
          if !used.getD i false && src[i] == target then
            some ⟨i, hi⟩
          else
            findAxis (i + 1)
        else
          none
      match findAxis 0 with
      | none => none
      | some axis => go (j + 1) (used.set! axis.val true) (acc.push axis)
    else
      some acc
  match go 0 (Array.replicate n false) #[] with
  | none => none
  | some arr =>
    if hlen : arr.size = n then
      some ⟨arr, hlen⟩
    else
      none

--
-- Checks
--

#guard ((Perm.swap (n := 3) ⟨0, by decide⟩ ⟨2, by decide⟩).apply
  ⟨#[10, 20, 30], rfl⟩).toArray == #[30, 20, 10]

#guard (Perm.findMatching ⟨#[20, 30, 10], rfl⟩ ⟨#[10, 20, 30], rfl⟩).map
  (fun p => (p.apply ⟨#[20, 30, 10], rfl⟩).toArray) == some #[10, 20, 30]

#guard Perm.findMatching ⟨#[1, 2], rfl⟩ ⟨#[1, 3], rfl⟩ == none

end Glean.Tensor.Perm
