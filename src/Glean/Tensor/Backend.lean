import Glean.Tensor.Basic

namespace Glean.Tensor

--
-- Backend
--

/--
The contract between the tensor library and whatever runs it. A backend holds a tensor's buffers
as `S`, and handles one primitive at a time: from its own `State` to a new state and the buffer
the primitive made, in a base monad `M` that every backend in a stack shares.
-/
class Backend (S : Shape → Type) (DType : outParam Type) (M : outParam (Type → Type)) where
  [monad : Monad M]
  [except : MonadExceptOf String M]
  State : Type
  prim {shape : Shape} : Prim DType S shape → StateT State M (S shape)

attribute [instance_reducible, instance] Backend.monad Backend.except

abbrev Backend.Run
    (S : Shape → Type)
    {DType : Type}
    {M : Type → Type}
    [Backend S DType M]
  : Type → Type :=
  StateT (Backend.State S) M

end Glean.Tensor
