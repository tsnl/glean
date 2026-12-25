namespace Splat

structure Vec3 where
  x : Float
  y : Float
  z : Float
deriving Inhabited

instance : Add Vec3 := ⟨fun a b => ⟨a.x + b.x, a.y + b.y, a.z + b.z⟩⟩
instance : Sub Vec3 := ⟨fun a b => ⟨a.x - b.x, a.y - b.y, a.z - b.z⟩⟩
instance : HMul Float Vec3 Vec3 := ⟨fun s a => ⟨s * a.x, s * a.y, s * a.z⟩⟩

def Vec3.dot (a b : Vec3) : Float :=
  a.x * b.x + a.y * b.y + a.z * b.z

def Vec3.cross (a b : Vec3) : Vec3 :=
  ⟨a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x⟩

def Vec3.length (a : Vec3) : Float :=
  (a.dot a).sqrt

def Vec3.toArray (a : Vec3) : Array Float :=
  #[a.x, a.y, a.z]

/-- `v` turned by the quaternion `q`, which is w, x, y, z. -/
def Vec3.turned (v : Vec3) (q : Array Float) : Vec3 :=
  let length : Float := (q.foldl (fun sum x => sum + x * x) 0).sqrt
  let w : Float := q[0]! / length
  let axis : Vec3 := ⟨q[1]! / length, q[2]! / length, q[3]! / length⟩
  let once := axis.cross v
  v + (2 * w) * once + (2 : Float) * axis.cross once

end Splat
