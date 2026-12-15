import Std

namespace Glean

inductive Expr : Type → Type 1 where
  | lit : Int → Expr Int
  | load : Nat → Expr Int
  | add : Expr Int → Expr Int → Expr Int
  | mul : Expr Int → Expr Int → Expr Int
  | lt : Expr Int → Expr Int → Expr Bool
  | branch : Expr Bool → Expr α → Expr α → Expr α
  deriving Repr

instance : Add (Expr Int) := ⟨.add⟩
instance : Mul (Expr Int) := ⟨.mul⟩
instance (n : Nat) : OfNat (Expr Int) n := ⟨.lit n⟩

macro "gpu_if " c:term " then " t:term " else " f:term : term =>
  `(Expr.branch $c $t $f)

abbrev Matrix (m n : Nat) := Fin m → Fin n → Expr Int

def matmul (a : Matrix m k) (b : Matrix k n) : Matrix m n :=
  fun i j => (List.finRange k).foldl (fun s p => s + a i p * b p j) 0

def relu (x : Expr Int) : Expr Int :=
  gpu_if Expr.lt 0 x then x else 0

def network (activate : Bool) (x : Matrix 1 2) (w : Matrix 2 2)
    (v : Matrix 2 1) : Matrix 1 1 :=
  let hidden := matmul x w
  let h := if activate then fun i j => relu (hidden i j) else hidden
  matmul h v

def Expr.eval (mem : List Int) : Expr α → Option α
  | .lit x => some x
  | .load i => mem[i]?
  | .add a b => do return (← a.eval mem) + (← b.eval mem)
  | .mul a b => do return (← a.eval mem) * (← b.eval mem)
  | .lt a b => do return decide ((← a.eval mem) < (← b.eval mem))
  | .branch c t f => do
    if ← c.eval mem then t.eval mem else f.eval mem

-- Each instruction names its input and output stack types.
inductive Code : Type → Type → Type 1 where
  | push : Int → Code σ (Int × σ)
  | load : Nat → Code σ (Int × σ)
  | add : Code (Int × Int × σ) (Int × σ)
  | mul : Code (Int × Int × σ) (Int × σ)
  | lt : Code (Int × Int × σ) (Bool × σ)
  | seq : Code σ τ → Code τ υ → Code σ υ
  | branch : Code σ τ → Code σ τ → Code (Bool × σ) τ

def Code.run (mem : List Int) : Code σ τ → σ → Option τ
  | .push x, s => some (x, s)
  | .load i, s => do return (← mem[i]?, s)
  | .add, (b, a, s) => some (a + b, s)
  | .mul, (b, a, s) => some (a * b, s)
  | .lt, (b, a, s) => some (decide (a < b), s)
  | .seq a b, s => (a.run mem s).bind (b.run mem)
  | .branch t f, (c, s) => if c then t.run mem s else f.run mem s

def Expr.compile : Expr α → Code σ (α × σ)
  | .lit x => .push x
  | .load i => .load i
  | .add a b => .seq a.compile (.seq b.compile .add)
  | .mul a b => .seq a.compile (.seq b.compile .mul)
  | .lt a b => .seq a.compile (.seq b.compile .lt)
  | .branch c t f => .seq c.compile (.branch t.compile f.compile)

end Glean
