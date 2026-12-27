import Glean.Lower.IR

namespace Glean.Lower

--
-- Folds of several axes
--

/-- What is left of `fold` once `value` has the folds of its body along `axis`. -/
private def FoldLoop.after
    {shape : Shape}
    (fold : FoldLoop shape)
    (d : DType)
    (axis : Fin fold.space.size)
    (apart : ∀ i, fold.axes i ≠ axis)
    (value : ValueId)
  : FoldLoop shape where
  axes i := fold.space.unskip (apart i)
  same i := (fold.space.getElem_unskip (apart i)).trans (fold.same i)
  body := #[.load d (.whole value (fold.space.eraseAxis axis))]
  value := 0
  f := fold.f

/--
`kernel` as kernels that each fold one axis, the first of its axes first: a thread for each place
along the others does that, where one for each place that is left would go over all of them alone.
-/
private partial def foldInTurn (kernel : Kernel) : StateM (Array Ty) (List Kernel) := do
  let some fold := kernel.fold | return [kernel]
  match fold.over with
  | axis :: _ :: _ =>
    if apart : ∀ i, fold.axes i ≠ axis then
      let d := (fold.body[fold.value]?.map (·.dtype)).getD .f32
      let inner := fold.space.eraseAxis axis
      let value := (← get).size
      let rest := { kernel with fold := some (fold.after d axis apart value) }
      -- What the first leaves takes a buffer, which the kernel may have no room for.
      if rest.reads.size + rest.writes.size > maxBindings then return [kernel]
      modify (·.push (.tensor d inner))
      let first : Kernel := {
        fold := some { fold with
          axes := fold.space.skip axis
          same := fold.space.getElem_skip axis }
        expr := (#[.folded d] : Expr inner)
        writes := #[{ value, source := 0, target := .here }] }
      return first :: (← foldInTurn rest)
    else return [kernel]
  | _ => return [kernel]

--
-- The pass
--

/--
`program`, with each kernel as those that compute it well. For now that is only to fold one axis at
a time, and each kernel has a thread for each place that it writes.
-/
def Program.schedule (program : Program) : Program :=
  let (kernels, types) := (program.kernels.toList.mapM foldInTurn).run program.types
  { program with kernels := kernels.flatten.toArray, types }

end Glean.Lower
