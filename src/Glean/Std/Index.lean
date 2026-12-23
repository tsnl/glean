import Glean.Std.Scan

namespace Glean.Std

--
-- Take
--

/--
The entries of `t` along its first axis that `indices` name, one for each index: all 0 where an
index names none.
-/
def _root_.Glean.Rep.take
    {d : DType}
    {shape among : Shape}
    (t : Tensor d shape)
    (indices : Tensor .i32 among)
    (nonempty : 0 < shape.size := by simp)
  : Tensor d (among ++ shape.eraseAxis ⟨0, nonempty⟩) :=
  let entry := shape.eraseAxis ⟨0, nonempty⟩
  -- Row-major order: an element is past those of the entries before its own, and of the rows
  -- of its entry before its own, and so on.
  let position := (List.finRange entry.size).foldl (init := indices.broadcastTrailing entry)
    fun position axis =>
      position * fill _ entry[axis].toInt32 + coordinate _ ⟨among.size + axis.val, by simp [entry]⟩
  t.gather position

--
-- Stack
--

private theorem eraseAxis_insertAxis (shape : Shape) (axis : Fin (shape.size + 1)) (count : Nat)
  : (shape.insertAxis axis count).eraseAxis ⟨axis.val, by simp [Shape.insertAxis_eq]; omega⟩
      = shape := by
  simp [Shape.eraseAxis, Shape.insertAxis]

/-- `parts` next to each other along a new axis `axis`, along which each is one element. -/
def stack
    {d : DType}
    {shape : Shape}
    {count : Nat}
    (parts : Vector (Tensor d shape) count)
    (axis : Fin (shape.size + 1))
  : Tensor d (shape.insertAxis axis count) :=
  let whole := shape.insertAxis axis count
  let along : Fin whole.size := ⟨axis.val, by simp [whole, Shape.insertAxis_eq]; omega⟩
  (List.finRange count).foldl (init := 0) fun stacked i =>
    stacked + Rep.scatterAdd (View.pick whole along i.val)
      ((eraseAxis_insertAxis shape axis count).symm ▸ parts[i])

--
-- Compaction
--

/--
For each row of `mask`, where its first `count` nonzero elements are, in order, and then -1: a
scan counts the nonzero elements before each one, which is where it goes.
-/
def _root_.Glean.Rep.nonzeroIndices
    {rows n : Nat}
    (mask : Tensor .i32 #[rows, n])
    (count : Nat)
  : Tensor .i32 #[rows, count] :=
  let set : Tensor .i32 #[rows, n] := Rep.select mask 1 0
  let before := set.scanBefore .add 1 0
  let slot := coordinate #[rows, n] 0 * fill _ count.toInt32 + before
  let kept := set * before.lt (fill _ count.toInt32)
  let found := (coordinate #[rows, n] 1 + 1).scatterAddAt #[rows, count] (Rep.select kept slot (-1))
  found - 1

--
-- Stacked trees
--

/-- `P` with one more axis in front of every leaf, `count` long: `count` of `P` at once. -/
def Stacked
    (count : Nat)
    (P : (DType → Shape → Type) → Type)
    (F : DType → Shape → Type)
  : Type :=
  P fun d shape => F d (#[count] ++ shape)

inductive Stacked.Pos (count : Nat) (P : (DType → Shape → Type) → Type) [PyTree P]
  : DType → Shape → Type where
  | of {d : DType} {shape : Shape} (pos : PyTree.Pos P d shape)
    : Stacked.Pos count P d (#[count] ++ shape)

instance {count : Nat} {P : (DType → Shape → Type) → Type} [PyTree P]
  : PyTree (Stacked count P) where
  Pos := Stacked.Pos count P
  get {F} {_ _} tree
    | .of pos => PyTree.get (P := P) (F := fun d shape => F d (#[count] ++ shape)) tree pos
  generateM leaf :=
    PyTree.generateM (P := P) fun d shape pos => leaf d (#[count] ++ shape) (.of pos)

private theorem eraseAxis_stacked (count : Nat) (shape : Shape)
  : #[] ++ Shape.eraseAxis (#[count] ++ shape) ⟨0, by simp⟩ = shape := by
  simp [Shape.eraseAxis]

private theorem numel_stacked (count : Nat) (shape : Shape)
  : Shape.numel (#[count] ++ shape) = count * shape.numel := by
  have scaled (dims : List Nat) (factor : Nat)
    : dims.foldl (· * ·) factor = factor * dims.foldl (· * ·) 1 := by
    induction dims generalizing factor with
    | nil => simp
    | cons dim dims ih => simp only [List.foldl_cons]; rw [ih, ih (1 * dim)]; simp [Nat.mul_assoc]
  simp only [Shape.numel, ← Array.foldl_toList, Array.toList_append, List.foldl_append]
  simpa using scaled shape.toList count

/-- The one of the `count` that `index` names. -/
def Stacked.at
    {count : Nat}
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (stacked : Stacked count P Tensor)
    (index : Scalar .i32)
  : P Tensor :=
  PyTree.generate fun _ shape pos =>
    eraseAxis_stacked count shape ▸ (PyTree.get (P := P) stacked pos).take index (by simp)

/-- `parts` as one tree: each leaf holds that leaf of each part, one after another. -/
def Stacked.ofParts
    {count : Nat}
    {P : (DType → Shape → Type) → Type}
    [PyTree P]
    (parts : Vector (P HostData) count)
  : Stacked count P HostData :=
  PyTree.generate (P := P) fun _ shape pos =>
    ((parts.map (PyTree.get · pos)).flatten.cast (numel_stacked count shape).symm)

end Glean.Std
