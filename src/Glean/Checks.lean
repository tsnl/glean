import Glean
open Glean

theorem compile_correct (e : Expr α) (mem : List Int) (s : σ) :
    e.compile.run mem s = (e.eval mem).map (fun x => (x, s)) := by
  induction e generalizing σ <;> simp [Expr.compile, Code.run, Expr.eval, *]
  case load i => cases mem[i]? <;> rfl
  case add a b _ _ | mul a b _ _ | lt a b _ _ =>
    cases a.eval mem <;> cases b.eval mem <;> rfl
  case branch c t f _ _ _ =>
    cases c.eval mem with
    | none => rfl
    | some b => cases b <;> rfl

def guarded : Expr Int :=
  gpu_if Expr.lt 0 (.load 0) then .load 1 else 0

#guard guarded.compile.run [0] () == some (0, ())
#guard guarded.compile.run [1] () == none
#guard guarded.compile.run [1, 42] () == some (42, ())

def model (activate : Bool) : Expr Int :=
  let x : Matrix 1 2 := fun _ j => .load j.val
  let w : Matrix 2 2 := fun i j => .load (2 + 2 * i.val + j.val)
  let v : Matrix 2 1 := fun i _ => .load (6 + i.val)
  network activate x w v 0 0

-- [2, -1] × [[1, 2], [1, 5]] = [1, -1]
def batch : List Int := [2, -1, 1, 2, 1, 5, 3, 4]

#guard (model true).compile.run batch () == some (3, ())
#guard (model false).compile.run batch () == some (-1, ())
