import Glean.Tensor.Basic
import Glean.Tensor.Float
import Glean.Tensor.PyTree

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
deriving BEq, DecidableEq, Repr

abbrev DType.Host : DType → Type
  | .f32 => Float32
  | .f16 => Float16
  | .bf16 => BFloat16
  | .i32 => Int32
  | .u32 => UInt32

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

--
-- First-order type universe
--

inductive Ty where
  | tensor (dtype : DType) (shape : Shape)
  | tuple (elems : List Ty)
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
    | .tensor _ _, .tuple _ => isFalse (by intro h; cases h)
    | .tuple _, .tensor _ _ => isFalse (by intro h; cases h)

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

def PyTree.ty (d : DType) (P : (Shape → Type) → Type) [PyTree P] : Ty :=
  .tuple ((PyTree.leafShapes P).map (.tensor d))

--
-- Saturated primitive operators
--

/-- A first-order primitive operator indexed by its operand types and result type. -/
inductive Prim : List Ty → Ty → Type where
  | literal {d : DType} {shape : Shape} (value : Value d.Host shape)
    : Prim [] (.tensor d shape)
  | op {d : DType} [NumericDType d] {shape : Shape} {k : Nat} (operator : Op k)
    : Prim (List.replicate k (.tensor d shape)) (.tensor d shape)
  | reduce {d : DType} [NumericDType d] {shape : Shape}
      (operator : ReduceOp)
      (axis : Fin shape.size)
    : Prim [.tensor d shape] (.tensor d (shape.eraseAxis axis))
  | view {d : DType} {raw shape : Shape} (axes : AxisMap raw shape)
    : Prim [.tensor d raw] (.tensor d shape)

--
-- Intrinsically typed first-order core IR
--

/-- Type-safe de Bruijn index witnessing that `x` appears in `xs`. -/
inductive Member {α : Type} : α → List α → Type where
  | head {x : α} {xs : List α} : Member x (x :: xs)
  | tail {x y : α} {xs : List α} : Member x xs → Member x (y :: xs)

mutual
  /--
  Intrinsically typed, lexically scoped first-order IR with saturated primitives, tuples, and
  explicit DAG sharing (`let_`).
  -/
  inductive Term : List Ty → Ty → Type where
    | var {Γ : List Ty} {ty : Ty} (idx : Member ty Γ) : Term Γ ty
    | prim {Γ : List Ty} {args : List Ty} {res : Ty}
        (p : Prim args res)
        (operands : Terms Γ args)
      : Term Γ res
    | tuple {Γ : List Ty} {ts : List Ty} (elems : Terms Γ ts) : Term Γ (.tuple ts)
    | proj {Γ : List Ty} {ts : List Ty} {ty : Ty}
        (src : Term Γ (.tuple ts))
        (idx : Member ty ts)
      : Term Γ ty
    | let_ {Γ : List Ty} {a b : Ty} (rhs : Term Γ a) (body : Term (a :: Γ) b) : Term Γ b

  inductive Terms : List Ty → List Ty → Type where
    | nil {Γ : List Ty} : Terms Γ []
    | cons {Γ : List Ty} {t : Ty} {ts : List Ty}
        (head : Term Γ t)
        (tail : Terms Γ ts)
      : Terms Γ (t :: ts)
end

end Glean.Tensor
