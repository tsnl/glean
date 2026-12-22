namespace Splat

--
-- Vectors
--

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

def Vec3.normalized (a : Vec3) : Vec3 :=
  (1 / (a.dot a).sqrt) * a

def Vec3.toArray (a : Vec3) : Array Float :=
  #[a.x, a.y, a.z]

--
-- Cameras
--

-- ANCHOR: lens
/-- What every camera of a scene shares: the size of its images, and its focal length in pixels. -/
structure Lens where
  width : Nat
  height : Nat
  focal : Float
-- ANCHOR_END: lens

-- ANCHOR: pose
/-- Where a camera is, and which way are its right, its down and the way it looks. -/
structure Pose where
  eye : Vec3
  right : Vec3
  down : Vec3
  ahead : Vec3
deriving Inhabited

/-- A camera at `eye` that looks at the origin, with the world's y axis up in its image. -/
def Pose.lookingAtOrigin (eye : Vec3) : Pose :=
  let ahead := ((-1 : Float) * eye).normalized
  let right := (ahead.cross ⟨0, 1, 0⟩).normalized
  { eye, right, down := ahead.cross right, ahead }

/-- `count` cameras around the origin, `distance` away, on a spiral from below it to above it. -/
def Pose.spiral (count : Nat) (distance : Float) (turn : Float) : Vector Pose count :=
  Vector.ofFn fun i =>
    let along := (i.val.toFloat + 0.5) / count.toFloat
    let height := -0.35 + 1.15 * along
    let radius := (1 - height * height).sqrt
    let angle := turn + 2.399963 * i.val.toFloat
    Pose.lookingAtOrigin (distance * (⟨radius * angle.cos, height, radius * angle.sin⟩ : Vec3))
-- ANCHOR_END: pose

--
-- A scene to photograph
--

private structure Sphere where
  center : Vec3
  radius : Float
  color : Vec3
  /-- How many bands of a darker shade go around it. -/
  bands : Float := 0

private def spheres : Array Sphere := #[
  { center := ⟨0, -0.15, 0⟩, radius := 0.55, color := ⟨0.9, 0.25, 0.2⟩, bands := 6 },
  { center := ⟨0.75, 0.2, 0.3⟩, radius := 0.35, color := ⟨0.2, 0.55, 0.9⟩ },
  { center := ⟨-0.7, 0.1, -0.35⟩, radius := 0.4, color := ⟨0.95, 0.8, 0.2⟩, bands := 4 },
  { center := ⟨-0.2, 0.6, 0.55⟩, radius := 0.28, color := ⟨0.3, 0.8, 0.4⟩ },
  { center := ⟨0.35, 0.55, -0.6⟩, radius := 0.3, color := ⟨0.7, 0.35, 0.85⟩ },
  { center := ⟨0.1, -0.75, 0.7⟩, radius := 0.25, color := ⟨0.95, 0.55, 0.15⟩ }]

def background : Float := 1

private def light : Vec3 :=
  (⟨0.5, 0.8, 0.3⟩ : Vec3).normalized

/-- How far along the ray from `origin` toward `direction`, a unit vector, it meets `sphere`. -/
private def Sphere.hit (sphere : Sphere) (origin direction : Vec3) : Option Float :=
  let toCenter := sphere.center - origin
  let along := toCenter.dot direction
  let miss := toCenter.dot toCenter - along * along
  if along > 0 && miss < sphere.radius * sphere.radius then
    some (along - (sphere.radius * sphere.radius - miss).sqrt)
  else none

private def Sphere.shade (sphere : Sphere) (point : Vec3) : Vec3 :=
  let normal := (point - sphere.center).normalized
  let band := (sphere.bands * normal.y * 3.14159).sin
  let shade := if sphere.bands > 0 && band > 0 then 0.55 else 1
  (shade * (0.35 + 0.65 * max 0 (normal.dot light))) * sphere.color

/-- The color that the ray from `origin` toward `direction` meets first. -/
private def trace (origin direction : Vec3) : Vec3 :=
  let nearest := spheres.foldl (init := none) fun nearest sphere =>
    match sphere.hit origin direction, nearest with
    | some distance, some (best, _) => if distance < best then some (distance, sphere) else nearest
    | some distance, none => some (distance, sphere)
    | none, _ => nearest
  match nearest with
  | some (distance, sphere) => sphere.shade (origin + distance * direction)
  | none => ⟨background, background, background⟩

-- ANCHOR: photograph
/-- A photograph of the scene by a camera at `pose`: each pixel is the mean of 3 × 3 rays. -/
def photograph (lens : Lens) (pose : Pose) : Array Float :=
  let samples := 3
  let pixel (x y : Nat) : Vec3 :=
    let rays := (List.range (samples * samples)).map fun sample =>
      let across := x.toFloat + ((sample % samples).toFloat + 0.5) / samples.toFloat
      let down := y.toFloat + ((sample / samples).toFloat + 0.5) / samples.toFloat
      let direction := ((across - lens.width.toFloat / 2) / lens.focal) * pose.right +
        ((down - lens.height.toFloat / 2) / lens.focal) * pose.down + pose.ahead
      trace pose.eye direction.normalized
    (1 / (samples * samples).toFloat) * rays.foldl (· + ·) ⟨0, 0, 0⟩
  (Array.range (lens.width * lens.height)).flatMap fun i =>
    (pixel (i % lens.width) (i / lens.width)).toArray
-- ANCHOR_END: photograph

end Splat
