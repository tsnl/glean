import Glean.Scalar

namespace Glean.Lower

/-! The text of single operations in WGSL, and of what is around a kernel. -/

--
-- Numbers
--

def wgslType : DType → String
  | .f32 => "f32"
  | .i32 => "i32"
  | .u32 => "u32"

/-- `value` by its bits. So is a `u32`, since naga takes no division by a literal that is 0. -/
def wgslLiteral (d : DType) (value : d.Host) : String :=
  s!"bitcast<{wgslType d}>({DType.toBits value}u)"

/-- `value`, which is a `held`, as a `wanted` of the same bits. -/
def emitAs (wanted held : DType) (value : String) : String :=
  if wanted == held then value else s!"bitcast<{wgslType wanted}>({value})"

/--
`value`, a `held`, as the nearest `wanted`, as `DType.ofFloat` of `DType.toFloat` is. An integer
saturates at the ends of its range, where WGSL stops at the last `f32` inside it.
-/
private def emitNearest (wanted held : DType) (value : String) : String :=
  match held, wanted with
  | .i32, .u32 => s!"u32(max({value}, 0i))"
  | .u32, .i32 => s!"i32(min({value}, 2147483647u))"
  | .f32, .i32 => s!"select(i32({value}), 2147483647i, {value} >= 2147483648.0f)"
  | .f32, .u32 => s!"select(u32({value}), 4294967295u, {value} >= 4294967296.0f)"
  | .i32, .f32 | .u32, .f32 => s!"f32({value})"
  | .f32, .f32 | .i32, .i32 | .u32, .u32 => value

/-- `function` of `value`, a `d`, worked out in `f32`. -/
private def emitInF32 (function : String) (d : DType) (value : String) : String :=
  emitNearest d .f32 s!"{function}({emitNearest .f32 d value})"

/-- `a` where `mask` is not 0, and `b` where it is. -/
def emitSelect (mask a b : String) : String :=
  s!"select({b}, {a}, ({mask} != 0i))"

/-- `f` of `xs`. -/
def emitScalarFn (xs : List String)
  : {args : List DType} → {d : DType} → ScalarFn args d → String :=
  let (x, y, z) := (xs.getD 0 "", xs.getD 1 "", xs.getD 2 "")
  fun
  | .const value => wgslLiteral _ value
  | .neg (d := .u32) => s!"(0u - {x})"
  | .neg => s!"(-{x})"
  | .exp (d := d) => emitInF32 "exp" d x
  | .log (d := d) => emitInF32 "log" d x
  | .sqrt (d := d) => emitInF32 "sqrt" d x
  | .add => s!"({x} + {y})"
  | .sub => s!"({x} - {y})"
  | .mul => s!"({x} * {y})"
  | .div => s!"({x} / {y})"
  | .lt => s!"select(0i, 1i, {x} < {y})"
  | .select => emitSelect x y z
  | .convert (source := held) .value d => emitNearest d held x
  | .convert (source := held) .bits d => emitAs d held x

--
-- Kernels
--

structure Workgroups where
  x : Nat
  y : Nat := 1

/-- A compute shader, and how many workgroups it runs in. -/
structure Shader where
  wgsl : String
  workgroups : Workgroups

def workgroupSize : Nat := 64

/-- WebGPU's default `maxComputeWorkgroupsPerDimension`. -/
private def maxWorkgroupsPerDimension : Nat := 65535

/-- One thread for each of `count`, in a second dimension past what one can have. -/
def flatWorkgroups (count : Nat) (size : Nat := workgroupSize) : Workgroups :=
  let groups := (count + size - 1) / size
  if groups ≤ maxWorkgroupsPerDimension then { x := groups }
  else
    let rows := (groups + maxWorkgroupsPerDimension - 1) / maxWorkgroupsPerDimension
    { x := maxWorkgroupsPerDimension, y := rows }

/-- The first lines of a shader with a thread for each of `count` places, called `gid`. -/
def flatMain (count : Nat) : List String :=
  [ s!"@compute @workgroup_size({workgroupSize})"
  , "fn main(@builtin(global_invocation_id) gid3: vec3<u32>, " ++
      "@builtin(num_workgroups) nwg: vec3<u32>) {"
  , s!"  let gid = gid3.x + gid3.y * nwg.x * {workgroupSize}u;"
  , s!"  if (gid >= {count}u) \{ return; }"
  ]

/--
The lines that add `value`, a `d`, to the atomic word `place` of the first binding, if that is one
of its `words`.
-/
def emitAtomicAdd (d : DType) (words : Nat) (place value : String) : List String :=
  let word := s!"b0[u32({place})]"
  let added := match d with
    | .i32 | .u32 => [s!"    atomicAdd(&{word}, {emitAs .u32 d value});"]
    -- There is no atomic sum of floats, so one swaps in what it adds up to, until no other thread
    -- has changed what it added to.
    | .f32 =>
      let next := emitAs .u32 d s!"({emitAs d .u32 "old"} + {value})"
      [ s!"    var old = atomicLoad(&{word});"
      , "    loop {"
      , s!"      let swapped = atomicCompareExchangeWeak(&{word}, old, {next});"
      , "      if (swapped.exchanged) { break; }"
      , "      old = swapped.old_value;"
      , "    }" ]
  [s!"  if (u32({place}) < {words}u) \{"] ++ added ++ ["  }"]

end Glean.Lower
