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

instance {d : DType} : Datatype d.Host :=
  match d with
  | .f32 => inferInstanceAs (Datatype Float32)
  | .f16 => inferInstanceAs (Datatype Float16)
  | .bf16 => inferInstanceAs (Datatype BFloat16)
  | .i32 => inferInstanceAs (Datatype Int32)
  | .u32 => inferInstanceAs (Datatype UInt32)

--
-- Dtypes written as the Lean types that host them
--

/-- A `DType` can be written as its host type: `Tensor Float32 shape` is `Tensor .f32 shape`. -/
instance : CoeDep Type Float32 DType := ⟨.f32⟩
instance : CoeDep Type Float16 DType := ⟨.f16⟩
instance : CoeDep Type BFloat16 DType := ⟨.bf16⟩
instance : CoeDep Type Int32 DType := ⟨.i32⟩
instance : CoeDep Type UInt32 DType := ⟨.u32⟩

-- A host value fixes its dtype, so `Scalar.lit (0.5 : Float32)` needs no `(d := Float32)`.
unif_hint (d : DType) where d =?= DType.f32 ⊢ DType.Host d =?= Float32
unif_hint (d : DType) where d =?= DType.f16 ⊢ DType.Host d =?= Float16
unif_hint (d : DType) where d =?= DType.bf16 ⊢ DType.Host d =?= BFloat16
unif_hint (d : DType) where d =?= DType.i32 ⊢ DType.Host d =?= Int32
unif_hint (d : DType) where d =?= DType.u32 ⊢ DType.Host d =?= UInt32

--
-- First-order type universe
--

inductive Ty where
  | tensor (dtype : DType) (shape : Shape)
deriving DecidableEq, Repr

/-- The type of each leaf of the pytree `P`, in traversal order. -/
def PyTree.tys (d : DType) (P : (Shape → Type) → Type) [PyTree P] : List Ty :=
  (PyTree.leafShapes P).map (.tensor d)

--
-- Saturated primitive operators
--

/-- A first-order primitive operator indexed by its operand types and result type. -/
inductive Prim : List Ty → Ty → Type where
  | literal {d : DType} {shape : Shape} (value : Value d.Host shape)
    : Prim [] (.tensor d shape)
  | op {d : DType} {shape : Shape} {k : Nat} (operator : Op k)
    : Prim (List.replicate k (.tensor d shape)) (.tensor d shape)
  | reduce {d : DType} {shape : Shape} (operator : ReduceOp) (axis : Fin shape.size)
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

/-- One variable of `Γ` for each entry of `tys`. -/
inductive Vars (Γ : List Ty) : List Ty → Type where
  | nil : Vars Γ []
  | cons {ty : Ty} {tys : List Ty} (head : Member ty Γ) (tail : Vars Γ tys) : Vars Γ (ty :: tys)

/--
Intrinsically typed, lexically scoped first-order IR in let-normal form: each `let_` binds a
saturated primitive applied to variables, and the body ends in its results.

A term has several results although every primitive returns one tensor. There is no product
type, and the outputs of a staged function share its bindings, so they leave together at the tail.
-/
inductive Term : List Ty → List Ty → Type where
  | results {Γ : List Ty} {tys : List Ty} (vars : Vars Γ tys) : Term Γ tys
  | let_ {Γ : List Ty} {args : List Ty} {res : Ty} {tys : List Ty}
      (p : Prim args res)
      (operands : Vars Γ args)
      (body : Term (res :: Γ) tys)
    : Term Γ tys

end Glean.Tensor
