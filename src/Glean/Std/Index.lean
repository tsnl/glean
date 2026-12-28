import Glean.Std.Scan

namespace Glean.Std

--
-- Take
--

/--
The entries of `t` along its first axis that `indices` name, one for each index: all 0 where an
index names none.
-/
def _root_.Glean.Tensor.take
    {d : DType}
    {shape among : Shape}
    (t : Tensor d shape)
    (indices : Tensor .i32 among)
    (nonempty : 0 < shape.size := by simp)
  : Tensor d (among ++ shape.eraseAxis ⟨0, nonempty⟩) :=
  let entry := shape.eraseAxis ⟨0, nonempty⟩
  -- One past either end at most: an index that names no entry then stays outside as it multiplies.
  let index := indices.broadcastTrailing entry
  let held := (index.maximum (fill _ (-1))).minimum (fill _ shape[0].toInt32)
  -- Row-major order: an element is past those of the entries before its own, and of the rows
  -- of its entry before its own, and so on.
  let position := (List.finRange entry.size).foldl (init := held) fun position axis =>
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
  (List.finRange count).foldl (init := 0) fun stacked (i : Fin count) =>
    have inside : i.val < whole[along] := by
      simp [whole, along, Shape.insertAxis_eq, Array.getElem_insertIdx]
    let part : Tensor d (whole.eraseAxis along) :=
      (eraseAxis_insertAxis shape axis count).symm ▸ parts[i]
    stacked + part.scatterAdd ((View.id whole).pick along i) ((View.InRange.id whole).pick inside)

--
-- Compaction
--

/--
For each row of `mask`, where its first `count` nonzero elements are, in order, and then -1: a
scan counts the nonzero elements before each one, which is where it goes.
-/
def _root_.Glean.Tensor.nonzeroIndices
    {rows n : Nat}
    (mask : Tensor .i32 #[rows, n])
    (count : Nat)
  : Tensor .i32 #[rows, count] :=
  let set : Tensor .i32 #[rows, n] := Tensor.select mask 1 0
  let before := set.scanBefore .add 1 0
  let slot := coordinate #[rows, n] 0 * fill _ count.toInt32 + before
  let kept := set * before.lt (fill _ count.toInt32)
  let found := (coordinate #[rows, n] 1 + 1).scatter .add #[rows, count] (kept.select slot (-1))
  found - 1

end Glean.Std
