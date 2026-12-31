import Glean.Lower.WGSL
import Glean.Lower.Lines
import Glean.Lower.Stored

namespace Glean.Lower

/-!
# Code

The numbers and the arrays of a shader, and the blocks that its lines are in.

A line is written once, in the outermost block that knows all that it is made of. For that, each
piece of code says which block it is known in. No name is used twice, so the same text is the same
number, and where it was written before, it is not written again.
-/

--
-- Code
--

/-- A number in a shader: a local, or a literal. -/
structure Code where
  text : String
  /-- The innermost block that it is known in. -/
  depth : Nat := 0
  /-- The least and the greatest that it can be there. -/
  range : Range := none
  /-- What it is less than, if it counts the turns of a loop. -/
  below : String := ""
  /-- Whether it is one of two. -/
  isChoice : Bool := false
deriving Inhabited

/-- An array that a thread has. -/
structure Memory where
  /-- What a shader calls it, or the array that it is a part of. -/
  name : Code
  /-- Where in that it starts. -/
  first : Code := { text := "0u" }
  dims : List Nat
  /-- Masks, all of which hold if it is there. If one does not, it is zeros. -/
  inside : List Code := []
  /-- What else has to be there if it is read. -/
  needs : List String := []

inductive Operand where
  | number (code : Code)
  | array (memory : Memory)

private instance : Inhabited Operand := ⟨.number default⟩

def Operand.code : Operand → Code
  | .number code => code
  | .array { name, first, inside, .. } =>
    let depth := inside.foldl (max · ·.depth) (max name.depth first.depth)
    { text := s!"{name.text}+{first.text}", depth }

private def deepest (codes : List Code) : Nat := codes.foldl (max · ·.depth) 0

/-- What a loop came to. -/
structure Run where
  turns : Code
  last : List Operand
  /-- For each number of its state, the array in which the thread remembers it, for each turn. -/
  states : List Code
  /-- What has to be there if the last state may be read. -/
  lastly : String

/-- What something is known by: a number in some call as its formula, all else as text. -/
inductive Key where
  | formula (call : Nat) (x : AnyFormula)
  | text (text : String)
deriving BEq, Hashable

structure Block where
  lines : Array Line := #[]
  /--
  What is known in it: numbers, elements of tables by their call, and locals by what they are.
  -/
  known : Std.HashMap Key (List Operand) := {}
  runs : Std.HashMap String Run := {}
  /-- The states of the loops that something runs along with here, by their calls. -/
  running : Std.HashMap String (List Operand) := {}
  /-- Whether it may be left out, so that nothing should be done for it before. -/
  isBranch : Bool := false

structure Emitting where
  blocks : Array Block := #[{}]
  count : Nat := 0
  /-- The buffers that it reads, if what it reads there is needed. -/
  reads : Array Nat := #[]
  /-- The arrays of a thread, by their name: the type of each, and how many words it has. -/
  declared : Array (String × String × Nat) := #[]

abbrev EmitM := ReaderT Stored (StateT Emitting (Except String))

/-- The variables of a function in one call of it, and what they are there. -/
structure Call where
  id : Nat
  vars : List (Nat × Operand)

--
-- Blocks
--

def fresh (letter : String) : EmitM String :=
  modifyGet fun emitting =>
    (s!"{letter}{emitting.count}", { emitting with count := emitting.count + 1 })

def newCall (vars : List (Nat × Operand)) : EmitM Call :=
  modifyGet fun emitting =>
    ({ id := emitting.count, vars }, { emitting with count := emitting.count + 1 })

def innermost : EmitM Nat := return (← get).blocks.size - 1

def onBlock (depth : Nat) (change : Block → Block) : EmitM Unit :=
  modify fun emitting => { emitting with blocks := emitting.blocks.modify depth change }

def write (line : Line) : EmitM Unit := do
  onBlock (← innermost) fun block => { block with lines := block.lines.push line }

/-- What a block around here has, the innermost first. -/
def find? {α : Type} (get? : Block → Option α) : EmitM (Option α) :=
  return (← get).blocks.foldr (init := none) fun block found => found <|> get? block

/-- What `make` gives, which is known by its `key` from then on where all that it is made of is. -/
def once (key : Key) (make : EmitM (List Operand)) : EmitM (List Operand) := do
  if let some known ← find? (·.known[key]?) then return known
  let made ← make
  onBlock (made.foldl (max · ·.code.depth) 0) fun block =>
    { block with known := block.known.insert key made }
  pure made

def once₁ (key : Key) (make : EmitM Operand) : EmitM Operand :=
  return (← once key (return [← make])).headD default

/-- `make`, as if the blocks inside the one at `depth` had not begun. -/
def within {α : Type} (depth : Nat) (make : EmitM α) : EmitM α := do
  let inner := (← get).blocks.extract (depth + 1) (← get).blocks.size
  modify fun emitting => { emitting with blocks := emitting.blocks.take (depth + 1) }
  let made ← make
  modify fun emitting => { emitting with blocks := emitting.blocks ++ inner }
  pure made

/-- The block for what is known at `depth`: that, or a branch in it, if only that asks for it. -/
def blockFor (depth : Nat) : EmitM Nat := do
  let inner := (← get).blocks.extract (depth + 1) (← get).blocks.size
  pure (depth + (inner.toList.takeWhile (·.isBranch)).length)

/-- The lines that `body` writes. -/
def linesOf (body : EmitM Unit) (isBranch : Bool := false) : EmitM (Array Line) := do
  modify fun emitting => { emitting with blocks := emitting.blocks.push { isBranch } }
  body
  let lines := ((← get).blocks.back?.map (·.lines)).getD #[]
  modify fun emitting => { emitting with blocks := emitting.blocks.pop }
  pure lines

/-- A new local in the innermost block, which can change if it is a `var`. -/
def newLocal (letter type text : String) (uses : List String) (word : String := "var")
  : EmitM String := do
  let name ← fresh letter
  write (.line name s!"{word} {name}: {type} = {text};" uses)
  pure name

/-- A local for `text`, which is made of `parts`, and of `needs` besides. -/
def define (type text : String) (parts : List Code) (needs : List String := [])
    (range : Range := none) (isChoice : Bool := false)
  : EmitM Code := do
  return (← once₁ (.text text) do
    let depth ← blockFor (deepest parts)
    let name ← fresh "v"
    within depth do
      write (.line name s!"let {name}: {type} = {text};" (parts.map (·.text) ++ needs))
    return .number { text := name, depth, range, isChoice }).code

--
-- Places
--

def isWithin (code : Code) (n : Nat) : Bool :=
  code.range.any fun (low, high) => 0 ≤ low && high < n

/-- Masks for the places that may not be in an array that has `dims`. -/
def insideOf (dims : List Nat) (places : List Code) : EmitM (List Code) :=
  (dims.zip places).filterMapM fun (n, place) => do
    if isWithin place n then pure none else
      some <$> define "bool" s!"u32({place.text}) < {n}u" [place]

/-- The word at some places, which are `strides` words apart. -/
def addressOf (strides : List Nat) (places : List Code) : EmitM Code := do
  let steps := (strides.zip places).map fun (stride, { text, .. }) =>
    if stride == 1 then s!"u32({text})" else s!"u32({text}) * {stride}u"
  if steps.isEmpty then pure { text := "0u" } else define "u32" (" + ".intercalate steps) places

def after (address : Code) (words : Nat) : String :=
  if words == 0 then address.text
  else if address.text == "0u" then s!"{words}u" else s!"{address.text} + {words}u"

def zeroOf (d : DType) : String := wgslLiteral d (DType.ofFloat 0)

/-- `text` if all of `inside` hold, and 0 if not. -/
def onlyIf (d : DType) (inside : List Code) (text : String) : String :=
  if inside.isEmpty then text
  else s!"select({zeroOf d}, {text}, {" & ".intercalate (inside.map (·.text))})"

def load (d : DType) (memory : Memory) (places : List Code) : EmitM Code := do
  let inside := memory.inside ++ (← insideOf memory.dims places)
  let address ← addressOf (stridesOf memory.dims) places
  let word :=
    if memory.first.text == "0u" then address.text else s!"{memory.first.text} + {address.text}"
  define (wgslType d) (onlyIf d inside s!"{memory.name.text}[{word}]")
    (memory.name :: memory.first :: address :: inside) memory.needs

/-- What a shader calls a buffer that it reads. -/
def nameOf (buffer : Nat) : String := s!"read{buffer}"

/-- A number of an element that is kept. -/
def loadStored (d : DType) (layout : Layout) (sizes : List Nat) (number : Nat)
    (places : List Code)
  : EmitM Code := do
  unless (← get).reads.contains layout.buffer do
    modify fun emitting => { emitting with reads := emitting.reads.push layout.buffer }
  let inside ← insideOf sizes places
  let address ← addressOf layout.strides places
  let name := nameOf layout.buffer
  let word := emitAs d .u32 s!"{name}[{after address (layout.firsts.getD number 0)}]"
  define (wgslType d) (onlyIf d inside word) (address :: inside) [name]

/--
An array of a thread, for `count` values, each a number or an array that has `dims`: one after
another in it. NVIDIA's driver reads arrays of arrays wrongly (`docs/nvidia-loops.md`).
-/
def newMemory (d : DType) (dims : List Nat) (count : Nat := 1) : EmitM String := do
  let name ← fresh "a"
  let words := max 1 (count * dims.foldl (· * ·) 1)
  modify fun emitting => { emitting with
    declared := emitting.declared.push (name, s!"array<{wgslType d}, {words}>", words) }
  pure name

/--
A line that puts `x`, a local or an array that has `dims`, into the array `name`, as the value at
`place` there.
-/
def store (name place : String) (dims : List Nat) (x : String) (uses : List String)
  : EmitM Unit :=
  let size := dims.foldl (· * ·) 1
  let text := if dims.isEmpty then s!"{name}[{place}] = {x};" else
    s!"for (var j = 0u; j < {size}u; j = j + 1u) \{ {name}[u32({place}) * {size}u + j] = {x}[j]; }"
  write (.line name text (x :: uses))

end Glean.Lower
