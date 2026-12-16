import Glean.Tensor.Basic
import Glean.Tensor.Float

namespace Glean.Tensor

--
-- Scalar datatypes
--

inductive DType where
  | f32
  | f16
  | bf16
  | i32
  | u32
  | bool
deriving BEq, DecidableEq, Repr

abbrev DType.Host : DType → Type
  | .f32 => Float32
  | .f16 => Float16
  | .bf16 => BFloat16
  | .i32 => Int32
  | .u32 => UInt32
  | .bool => Bool

/-- Maps a numeric `DType` to its `Datatype` instance. -/
class NumericDType (d : DType) where
  datatype : Datatype d.Host

instance : NumericDType .f32 := ⟨inferInstance⟩
instance : NumericDType .f16 := ⟨inferInstance⟩
instance : NumericDType .bf16 := ⟨inferInstance⟩
instance : NumericDType .i32 := ⟨inferInstance⟩
instance : NumericDType .u32 := ⟨inferInstance⟩

instance {d : DType} [NumericDType d] : Datatype d.Host :=
  NumericDType.datatype

def DType.beqHost : (d : DType) → d.Host → d.Host → Bool
  | .f32, a, b => a == b
  | .f16, a, b => a == b
  | .bf16, a, b => a == b
  | .i32, a, b => a == b
  | .u32, a, b => a == b
  | .bool, a, b => a == b

def DType.ltHost : (d : DType) → d.Host → d.Host → Bool
  | .f32, a, b => Datatype.lt a b
  | .f16, a, b => Datatype.lt a b
  | .bf16, a, b => Datatype.lt a b
  | .i32, a, b => Datatype.lt a b
  | .u32, a, b => Datatype.lt a b
  | .bool, a, b => !a && b

def DType.defaultHost : (d : DType) → d.Host
  | .f32 => 0.0
  | .f16 => 0
  | .bf16 => 0
  | .i32 => 0
  | .u32 => 0
  | .bool => false

--
-- Type universe
--

inductive Ty where
  | tensor (dtype : DType) (shape : Shape)
  | tuple (elems : List Ty)
  | sum (left right : Ty)
  | fn (dom cod : Ty)
deriving BEq, Repr

mutual
  private def Ty.decEq : (a b : Ty) → Decidable (a = b)
    | .tensor d1 s1, .tensor d2 s2 =>
      match _root_.decEq d1 d2, _root_.decEq s1 s2 with
      | isTrue hd, isTrue hs => isTrue (by subst hd; subst hs; rfl)
      | isFalse hd, _ => isFalse (by intro h; cases h; exact hd rfl)
      | _, isFalse hs => isFalse (by intro h; cases h; exact hs rfl)
    | .tuple ts1, .tuple ts2 =>
      match Ty.decEqList ts1 ts2 with
      | isTrue h => isTrue (by subst h; rfl)
      | isFalse h => isFalse (by intro heq; cases heq; exact h rfl)
    | .sum a1 b1, .sum a2 b2 =>
      match Ty.decEq a1 a2, Ty.decEq b1 b2 with
      | isTrue ha, isTrue hb => isTrue (by subst ha; subst hb; rfl)
      | isFalse ha, _ => isFalse (by intro h; cases h; exact ha rfl)
      | _, isFalse hb => isFalse (by intro h; cases h; exact hb rfl)
    | .fn a1 b1, .fn a2 b2 =>
      match Ty.decEq a1 a2, Ty.decEq b1 b2 with
      | isTrue ha, isTrue hb => isTrue (by subst ha; subst hb; rfl)
      | isFalse ha, _ => isFalse (by intro h; cases h; exact ha rfl)
      | _, isFalse hb => isFalse (by intro h; cases h; exact hb rfl)
    | .tensor _ _, .tuple _ => isFalse (by intro h; cases h)
    | .tensor _ _, .sum _ _ => isFalse (by intro h; cases h)
    | .tensor _ _, .fn _ _ => isFalse (by intro h; cases h)
    | .tuple _, .tensor _ _ => isFalse (by intro h; cases h)
    | .tuple _, .sum _ _ => isFalse (by intro h; cases h)
    | .tuple _, .fn _ _ => isFalse (by intro h; cases h)
    | .sum _ _, .tensor _ _ => isFalse (by intro h; cases h)
    | .sum _ _, .tuple _ => isFalse (by intro h; cases h)
    | .sum _ _, .fn _ _ => isFalse (by intro h; cases h)
    | .fn _ _, .tensor _ _ => isFalse (by intro h; cases h)
    | .fn _ _, .tuple _ => isFalse (by intro h; cases h)
    | .fn _ _, .sum _ _ => isFalse (by intro h; cases h)

  private def Ty.decEqList : (a b : List Ty) → Decidable (a = b)
    | [], [] => isTrue rfl
    | [], _ :: _ => isFalse (by intro h; cases h)
    | _ :: _, [] => isFalse (by intro h; cases h)
    | x :: xs, y :: ys =>
      match Ty.decEq x y, Ty.decEqList xs ys with
      | isTrue hx, isTrue hxs => isTrue (by subst hx; subst hxs; rfl)
      | isFalse hx, _ => isFalse (by intro h; cases h; exact hx rfl)
      | _, isFalse hxs => isFalse (by intro h; cases h; exact hxs rfl)
end

instance : DecidableEq Ty := Ty.decEq

abbrev Ty.unit : Ty := .tuple []
abbrev Ty.pair (a b : Ty) : Ty := .tuple [a, b]
abbrev Ty.bool : Ty := .tensor .bool #[]

--
-- Typed built-in constants
--

/-- Every primitive operator is a typed constant invoked via `Term.app`. -/
inductive Builtin : Ty → Type where
  | literal {d : DType} {shape : Shape} (value : Value d.Host shape)
    : Builtin (.tensor d shape)
  | op {d : DType} {shape : Shape} {k : Nat} (operator : Op k)
    : Builtin (.fn (.tuple (List.replicate k (.tensor d shape))) (.tensor d shape))
  | cmp {d : DType} {shape : Shape} (operator : CmpOp)
    : Builtin (.fn (.tuple [.tensor d shape, .tensor d shape]) (.tensor .bool shape))
  | boolOp {shape : Shape} {k : Nat} (operator : BoolOp k)
    : Builtin (.fn (.tuple (List.replicate k (.tensor .bool shape))) (.tensor .bool shape))
  | reduce {d : DType} {shape : Shape} (operator : ReduceOp) (axis : Fin shape.size)
    : Builtin (.fn (.tensor d shape) (.tensor d (shape.eraseAxis axis)))
  | view {d : DType} {raw shape : Shape} (axes : AxisMap raw shape)
    : Builtin (.fn (.tensor d raw) (.tensor d shape))
  | inl {a b : Ty}
    : Builtin (.fn a (.sum a b))
  | inr {a b : Ty}
    : Builtin (.fn b (.sum a b))
  | branch {r : Ty}
    : Builtin (.fn (.tuple [Ty.bool, .fn Ty.unit r, .fn Ty.unit r]) r)
  | case {a b r : Ty}
    : Builtin (.fn (.tuple [.sum a b, .fn a r, .fn b r]) r)

--
-- Intrinsically typed core IR
--

/-- De Bruijn index witnessing that `x` appears in `xs`. -/
inductive Member {α : Type} : α → List α → Type where
  | head {x : α} {xs : List α} : Member x (x :: xs)
  | tail {x y : α} {xs : List α} : Member x xs → Member x (y :: xs)

mutual
  /--
  Intrinsically typed, lexically scoped core IR: STLC with tuples, tagged sums, explicit DAG
  sharing (`let_`), non-recursive lambdas (`lam`), and strictly tail-recursive Elgot loops (`iter`).
  -/
  inductive Term : List Ty → Ty → Type where
    | var {Γ : List Ty} {ty : Ty} (idx : Member ty Γ) : Term Γ ty
    | builtin {Γ : List Ty} {ty : Ty} (b : Builtin ty) : Term Γ ty
    | tuple {Γ : List Ty} {ts : List Ty} (elems : Terms Γ ts) : Term Γ (.tuple ts)
    | proj {Γ : List Ty} {ts : List Ty} {ty : Ty}
        (src : Term Γ (.tuple ts))
        (idx : Member ty ts)
      : Term Γ ty
    | app {Γ : List Ty} {a b : Ty}
        (fn : Term Γ (.fn a b))
        (arg : Term Γ a)
      : Term Γ b
    | lam {Γ : List Ty} {a b : Ty} (body : Term (a :: Γ) b) : Term Γ (.fn a b)
    | iter {Γ : List Ty} {a b : Ty} (body : Term (a :: Γ) (.sum a b)) : Term Γ (.fn a b)
    | let_ {Γ : List Ty} {a b : Ty} (rhs : Term Γ a) (body : Term (a :: Γ) b) : Term Γ b

  inductive Terms : List Ty → List Ty → Type where
    | nil {Γ : List Ty} : Terms Γ []
    | cons {Γ : List Ty} {t : Ty} {ts : List Ty}
        (head : Term Γ t)
        (tail : Terms Γ ts)
      : Terms Γ (t :: ts)
end

end Glean.Tensor
