import Glean.Next.Value

namespace Glean.Next

/-- Three numbers of the host or of a program, by axis. For a color: its red, green and blue. -/
structure Vec3 (α : Type) where
  x : α
  y : α
  z : α
deriving Inhabited

namespace Vec3

variable {α β γ : Type}

instance [Value α] : Value (Vec3 α) := .via (fun v => (v.x, v.y, v.z)) fun (x, y, z) => ⟨x, y, z⟩

def all (x : α) : Vec3 α := ⟨x, x, x⟩

def map (f : α → β) (v : Vec3 α) : Vec3 β := ⟨f v.x, f v.y, f v.z⟩

def zipWith (f : α → β → γ) (v : Vec3 α) (w : Vec3 β) : Vec3 γ :=
  ⟨f v.x w.x, f v.y w.y, f v.z w.z⟩

instance [Neg α] : Neg (Vec3 α) := ⟨map (- ·)⟩
instance [Add α] : Add (Vec3 α) := ⟨zipWith (· + ·)⟩
instance [Sub α] : Sub (Vec3 α) := ⟨zipWith (· - ·)⟩
/-- Number by number, as colors are multiplied. -/
instance [Mul α] : Mul (Vec3 α) := ⟨zipWith (· * ·)⟩
instance [Mul α] : HMul α (Vec3 α) (Vec3 α) := ⟨fun s => map (s * ·)⟩

def sum [Add α] (v : Vec3 α) : α := v.x + v.y + v.z

def dot [Add α] [Mul α] (v w : Vec3 α) : α := (v * w).sum

def cross [Sub α] [Mul α] (v w : Vec3 α) : Vec3 α :=
  ⟨v.y * w.z - v.z * w.y, v.z * w.x - v.x * w.z, v.x * w.y - v.y * w.x⟩

def toList (v : Vec3 α) : List α := [v.x, v.y, v.z]

end Glean.Next.Vec3
