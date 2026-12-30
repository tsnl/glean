import Glean.Lower.Plan
import Glean.Next.Shader
import Glean.Next.Eval
import Glean.Runtime

namespace Glean.Next

open Glean.Runtime (Device)
open Glean.Lower (Plan)

/-!
Programs that a device runs: a buffer for each table that is kept, and the shaders that write them,
one after another.
-/

/-- A value on a device: a buffer for each of its components. -/
structure Buffers (α : Type) [Value α] where
  bytes : Array Runtime.Buffer
deriving Inhabited

/--
`x` and `y` as one value. One of them has to have an array, as all numbers that are in none share a
buffer.
-/
def Buffers.pair {α β : Type} [Value α] [Value β] (x : Buffers α) (y : Buffers β)
  : Buffers (α × β) :=
  if (Value.ty (α × β)).hasArray then { bytes := x.bytes ++ y.bytes }
  else panic! "buffers: these numbers are in two buffers"

def Buffers.fst {α β : Type} [Value α] [Value β] (x : Buffers (α × β)) : Buffers α :=
  { bytes := x.bytes.extract 0 (Value.ty α).components.length }

def Buffers.snd {α β : Type} [Value α] [Value β] (x : Buffers (α × β)) : Buffers β :=
  { bytes := x.bytes.extract (Value.ty α).components.length x.bytes.size }

private def Plan.add (written : Nat) (plan : Plan) (kernel : KernelShader) : Plan :=
  let { shader := { wgsl, workgroups }, reads } := kernel
  let (kernels, number) := match plan.kernels.idxOf? wgsl with
    | some number => (plan.kernels, number)
    | none => (plan.kernels.push wgsl, plan.kernels.size)
  let dispatch := { kernel := number, buffers := #[written] ++ reads, workgroups }
  { plan with kernels, dispatches := plan.dispatches.push dispatch }

/-- The plan of `f`, whose inputs and results are the components of its argument and its result. -/
def planOf {α β : Type} [Value α] [Value β] (f : α → β) : Except String Plan := do
  let at_ (name : Nat) := Value.term (f (Value.ofTerm (.var name (Value.ty α))))
  -- No loop in the program has the number of what it is given.
  let name := (at_ 0).names + 1
  let lowered := (at_ name).lowered name (Value.ty α)
  let inputs := (Value.ty α).components
  let stored := lowered.stored inputs
  let program := lowered.program stored
  let start : Plan :=
    { buffers := stored.buffers.map fun words => 4 * max 1 words
      inputs := Array.range inputs.length
      outputs := stored.results.toArray }
  let written ← (stored.writes.map (·, false) ++ stored.copies.map (·, true)).mapM
    fun ((table, layout), isCopy) => do
      let kernels ← program.kernelsOf table layout (stored.buffers[layout.buffer]?.getD 0) isCopy
      pure (layout.buffer, kernels)
  pure (written.foldl (fun plan (buffer, kernels) => kernels.foldl (Plan.add buffer) plan) start)

/-- `f` as something that `device` runs. -/
def _root_.Glean.Runtime.Device.compileNext {α β : Type} [Value α] [Value β] (device : Device)
    (f : α → β)
  : IO (Buffers α → IO (Buffers β)) := do
  let plan ← IO.ofExcept (planOf f)
  let session ← device.load plan.toJson
  pure fun x => return { bytes := ← session.run x.bytes plan.outputs.size.toUSize }

--
-- Values that go to a device and come back
--

/-- The words of `x` after `words`, whose floats are rounded to what a device has. -/
private def pushWords : (t : Ty) → t.Host → Array UInt32 → Array UInt32
  | .num .f32, x, words | .num .f16, x, words => words.push (Float.toFloat32 x).toBits
  | .num .i32, x, words => words.push (Int32.toUInt32 x)
  | .num .u32, x, words => words.push x
  | .unit, _, words => words
  | .pair s t, x, words => pushWords t x.2 (pushWords s x.1 words)
  | .array _ t, x, words => Vector.foldl (fun words x => pushWords t x words) words x

/-- The value that has the words from `place` on. -/
private def ofWords (words : Array UInt32) : (t : Ty) → (place : Nat) → t.Host
  | .num .f32, place | .num .f16, place => (Float32.ofBits words[place]!).toFloat
  | .num .i32, place => words[place]!.toInt32
  | .num .u32, place => words[place]!
  | .unit, _ => ()
  | .pair s t, place => (ofWords words s place, ofWords words t (place + s.words))
  | .array _ t, place => Vector.ofFn fun i => ofWords words t (place + i.val * t.words)

/-- `x` by its components. -/
private def hosts (t : Ty) (x : t.Host) : List ((s : Ty) × s.Host) :=
  if !t.hasArray then if t.words == 0 then [] else [⟨t, x⟩] else
  match t, x with
  | .pair s t, x => hosts s x.1 ++ hosts t x.2
  | t, x => [⟨t, x⟩]

private def ofHosts (t : Ty) (xs : List ((s : Ty) × s.Host)) : t.Host × List ((s : Ty) × s.Host) :=
  let next (t : Ty) : t.Host := match xs with
    | ⟨s, x⟩ :: _ => if same : s = t then same ▸ x else t.zero
    | [] => t.zero
  if !t.hasArray then if t.words == 0 then (t.zero, xs) else (next t, xs.tail) else
  match t with
  | .pair s t =>
    let (x, xs) := ofHosts s xs
    let (y, xs) := ofHosts t xs
    ((x, y), xs)
  | t => (next t, xs.tail)

private def toBytes (words : Array UInt32) : ByteArray :=
  words.foldl push (.emptyWithCapacity (4 * words.size))
where
  push (bytes : ByteArray) (word : UInt32) : ByteArray :=
    (((bytes.push word.toUInt8).push (word >>> 8).toUInt8).push (word >>> 16).toUInt8).push
      (word >>> 24).toUInt8

private def toWords (bytes : ByteArray) : Array UInt32 :=
  (Array.range (bytes.size / 4)).map fun i =>
    (List.range 4).foldl (init := 0) fun word k =>
      word ||| (bytes.get! (4 * i + k)).toUInt32 <<< (8 * k).toUInt32

/-- `x` on `device`. -/
def _root_.Glean.Runtime.Device.put {α : Type} [Value α] (device : Device) (x : (Value.ty α).Host)
  : IO (Buffers α) := do
  let bytes ← (hosts (Value.ty α) x).mapM fun ⟨t, x⟩ => do
    let words := pushWords t x #[]
    -- No buffer is empty, so that of an empty array has a word, too.
    device.uploadBytes (toBytes (if words.isEmpty then #[0] else words))
  pure { bytes := bytes.toArray }

/-- What a device has of `x`. -/
def Buffers.get {α : Type} [Value α] (x : Buffers α) : IO (Value.ty α).Host := do
  let values ← (Value.ty α).components.zip x.bytes.toList |>.mapM fun (t, bytes) => do
    pure (⟨t, ofWords (toWords (← bytes.readBytes)) t 0⟩ : (s : Ty) × s.Host)
  pure (ofHosts (Value.ty α) values).1

end Glean.Next
