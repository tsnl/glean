import Glean.Lower.WGSL
import Glean.Next.Lines
import Glean.Next.Stored

namespace Glean.Next

open Glean.Lower (Shader wgslType wgslLiteral emitScalarFn emitSelect emitAs)

/-!
# Shaders

A kernel writes a table out, with a thread for each element, or for each turn of the loops around
what is added to it. A call of a table that is kept is a load. All else is computed where it is
called, with the code of the arguments in place of the parameters.

A line is written once, in the outermost block that knows all that it is made of. For that, each
piece of code says which block it is known in. No name is used twice, so the same text is the same
number, and where it was written before, it is not written again.

A loop runs once for all that is asked of it. One over the turns of another runs along with it, and
sees each state as it comes. For what asks for states in another order, a thread remembers them.
-/

--
-- Code
--

/-- A number in a shader: a local, or a literal. -/
private structure Code where
  text : String
  /-- The innermost block that it is known in. -/
  depth : Nat := 0
  /-- The least and the greatest that it can be there. -/
  range : Option (Int × Int) := none
  /-- What it is less than, if it counts the turns of a loop. -/
  below : String := ""
  /-- Whether it is one of two. -/
  isChoice : Bool := false
deriving Inhabited

/-- An array that a thread has. -/
private structure Memory where
  /-- What a shader calls it, or the array that it is a part of. -/
  name : Code
  /-- Where in that it starts. -/
  first : Code := { text := "0u" }
  dims : List Nat
  /-- Masks, all of which hold if it is there. If one does not, it is zeros. -/
  inside : List Code := []
  /-- What else has to be there if it is read. -/
  needs : List String := []

private inductive Held where
  | number (code : Code)
  | array (memory : Memory)

private instance : Inhabited Held := ⟨.number default⟩

private def Held.code : Held → Code
  | .number code => code
  | .array { name, first, inside, .. } =>
    let depth := inside.foldl (max · ·.depth) (max name.depth first.depth)
    { text := s!"{name.text}+{first.text}", depth }

private def deepest (codes : List Code) : Nat := codes.foldl (max · ·.depth) 0

/-- What a loop came to. -/
private structure Run where
  turns : Code
  last : List Held
  /-- For each number of its state, the array in which the thread remembers it, for each turn. -/
  states : List Code
  /-- What has to be there if the last state may be read. -/
  lastly : String

/-- What something is known by: a number in some call as its formula, all else as text. -/
private inductive Key where
  | formula (call : Nat) (x : AnyFormula)
  | text (text : String)
deriving BEq, Hashable

private structure Block where
  lines : Array Line := #[]
  /--
  What is known in it: numbers, elements of tables by their call, and locals by what they are.
  -/
  known : Std.HashMap Key (List Held) := {}
  runs : Std.HashMap String Run := {}
  /-- The states of the loops that something runs along with here, by their calls. -/
  running : Std.HashMap String (List Held) := {}
  /-- Whether it may be left out, so that nothing should be done for it before. -/
  isBranch : Bool := false

private structure Emitting where
  blocks : Array Block := #[{}]
  count : Nat := 0
  /-- The buffers that it reads, if what it reads there is needed. -/
  reads : Array Nat := #[]
  /-- The arrays of a thread, by their name: the type of each, and how many words it has. -/
  declared : Array (String × String × Nat) := #[]

private structure Program where
  functions : Array Function
  layouts : Std.HashMap Nat Layout

/--
Whether `xs`, and what they call, ask for states of the loop `f`, which has so many `params`, and
only for that before the turn `v`.
-/
private partial def Program.asksInOrder (program : Program) (f params v : Nat)
    (xs : List AnyFormula)
  : Bool :=
  let (_, asked) := (xs.forM (go (some v))).run ({}, [])
  !asked.2.isEmpty && asked.2.all id
where
  /--
  Whether each state that is asked for is that, where the turn is called `v`, if it is known at all.
  -/
  go (v : Option Nat) : AnyFormula → StateM (Std.HashSet (AnyFormula × Option Nat) × List Bool) Unit
    | ⟨d, x⟩ => do
      if (← get).1.contains (⟨d, x⟩, v) then return
      modify fun (seen, asked) => (seen.insert (⟨d, x⟩, v), asked)
      x.parts.forM (go v)
      let .call g part args := x | return
      let isTurn : AnyFormula → Bool
        | ⟨_, .var v' []⟩ => some v'.id == v
        | _ => false
      if g == f then
        unless part matches .turns _ do
          let isNow := part matches .state _ && args[params]?.any isTurn
          modify fun (seen, asked) => (seen, isNow :: asked)
      else unless program.layouts.contains g do
        let callee := program.functions[g]!
        let inside := ((callee.names.zip args).find? fun (_, arg) => isTurn arg).map (·.1)
        callee.parts.2.forM (go inside)

private abbrev EmitM := ReaderT Program (StateT Emitting (Except String))

/-- The variables of a function in one call of it, and what they are there. -/
private structure Call where
  id : Nat
  vars : List (Nat × Held)

--
-- Blocks
--

private def fresh (letter : String) : EmitM String :=
  modifyGet fun emitting =>
    (s!"{letter}{emitting.count}", { emitting with count := emitting.count + 1 })

private def newCall (vars : List (Nat × Held)) : EmitM Call :=
  modifyGet fun emitting =>
    ({ id := emitting.count, vars }, { emitting with count := emitting.count + 1 })

private def innermost : EmitM Nat := return (← get).blocks.size - 1

private def onBlock (depth : Nat) (change : Block → Block) : EmitM Unit :=
  modify fun emitting => { emitting with blocks := emitting.blocks.modify depth change }

private def write (line : Line) : EmitM Unit := do
  onBlock (← innermost) fun block => { block with lines := block.lines.push line }

/-- What a block around here has, the innermost first. -/
private def find? {α : Type} (get? : Block → Option α) : EmitM (Option α) :=
  return (← get).blocks.foldr (init := none) fun block found => found <|> get? block

/-- What `make` gives, which is known by its `key` from then on where all that it is made of is. -/
private def once (key : Key) (make : EmitM (List Held)) : EmitM (List Held) := do
  if let some known ← find? (·.known[key]?) then return known
  let made ← make
  onBlock (made.foldl (max · ·.code.depth) 0) fun block =>
    { block with known := block.known.insert key made }
  pure made

private def once₁ (key : Key) (make : EmitM Held) : EmitM Held :=
  return (← once key (return [← make])).headD default

/-- `make`, as if the blocks inside the one at `depth` had not begun. -/
private def within {α : Type} (depth : Nat) (make : EmitM α) : EmitM α := do
  let inner := (← get).blocks.extract (depth + 1) (← get).blocks.size
  modify fun emitting => { emitting with blocks := emitting.blocks.take (depth + 1) }
  let made ← make
  modify fun emitting => { emitting with blocks := emitting.blocks ++ inner }
  pure made

/-- The block for what is known at `depth`: that, or a branch in it, if only that asks for it. -/
private def blockFor (depth : Nat) : EmitM Nat := do
  let inner := (← get).blocks.extract (depth + 1) (← get).blocks.size
  pure (depth + (inner.toList.takeWhile (·.isBranch)).length)

/-- The lines that `body` writes. -/
private def linesOf (body : EmitM Unit) (isBranch : Bool := false) : EmitM (Array Line) := do
  modify fun emitting => { emitting with blocks := emitting.blocks.push { isBranch } }
  body
  let lines := ((← get).blocks.back?.map (·.lines)).getD #[]
  modify fun emitting => { emitting with blocks := emitting.blocks.pop }
  pure lines

/-- A new local in the innermost block, which can change if it is a `var`. -/
private def newLocal (letter type text : String) (uses : List String) (word : String := "var")
  : EmitM String := do
  let name ← fresh letter
  write (.line name s!"{word} {name}: {type} = {text};" uses)
  pure name

/-- A local for `text`, which is made of `parts`, and of `needs` besides. -/
private def define (type text : String) (parts : List Code) (needs : List String := [])
    (range : Option (Int × Int) := none) (isChoice : Bool := false)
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

private def isWithin (code : Code) (n : Nat) : Bool :=
  code.range.any fun (low, high) => 0 ≤ low && high < n

/-- Masks for the places that may not be in an array that has `dims`. -/
private def insideOf (dims : List Nat) (places : List Code) : EmitM (List Code) :=
  (dims.zip places).filterMapM fun (n, place) => do
    if isWithin place n then pure none else
      some <$> define "bool" s!"u32({place.text}) < {n}u" [place]

/-- The word at some places, which are `strides` words apart. -/
private def addressOf (strides : List Nat) (places : List Code) : EmitM Code := do
  let steps := (strides.zip places).map fun (stride, { text, .. }) =>
    if stride == 1 then s!"u32({text})" else s!"u32({text}) * {stride}u"
  if steps.isEmpty then pure { text := "0u" } else define "u32" (" + ".intercalate steps) places

private def after (address : Code) (words : Nat) : String :=
  if words == 0 then address.text
  else if address.text == "0u" then s!"{words}u" else s!"{address.text} + {words}u"

private def stridesOf (dims : List Nat) : List Nat :=
  (dims.foldr (init := ([], 1)) fun n (strides, stride) => (stride :: strides, stride * n)).1

private def zeroOf (d : DType) : String := wgslLiteral d (DType.ofFloat 0)

/-- `text` if all of `inside` hold, and 0 if not. -/
private def onlyIf (d : DType) (inside : List Code) (text : String) : String :=
  if inside.isEmpty then text
  else s!"select({zeroOf d}, {text}, {" & ".intercalate (inside.map (·.text))})"

private def load (d : DType) (memory : Memory) (places : List Code) : EmitM Code := do
  let inside := memory.inside ++ (← insideOf memory.dims places)
  let address ← addressOf (stridesOf memory.dims) places
  let word :=
    if memory.first.text == "0u" then address.text else s!"{memory.first.text} + {address.text}"
  define (wgslType d) (onlyIf d inside s!"{memory.name.text}[{word}]")
    (memory.name :: memory.first :: address :: inside) memory.needs

/-- What a shader calls a buffer that it reads. -/
private def nameOf (buffer : Nat) : String := s!"read{buffer}"

/-- A number of an element that is kept. -/
private def loadStored (d : DType) (layout : Layout) (sizes : List Nat) (number : Nat)
    (places : List Code)
  : EmitM Code := do
  unless (← get).reads.contains layout.buffer do
    modify fun emitting => { emitting with reads := emitting.reads.push layout.buffer }
  let inside ← insideOf sizes places
  let address ← addressOf layout.strides places
  let name := nameOf layout.buffer
  let word := emitAs d .u32 s!"{name}[{after address (layout.firsts.getD number 0)}]"
  define (wgslType d) (onlyIf d inside word) (address :: inside) [name]

/-- The type of a number, or of an array that has `dims`. -/
private def typeOf (d : DType) (dims : List Nat) : String :=
  if dims.isEmpty then wgslType d else s!"array<{wgslType d}, {max 1 (dims.foldl (· * ·) 1)}>"

/--
A name for `count` values of a thread, each a number or an array that has `dims`: one after another
in one array. NVIDIA's driver reads arrays of arrays wrongly (`docs/nvidia-loops.md`).
-/
private def newMemory (d : DType) (dims : List Nat) (count : Nat) : EmitM String := do
  let name ← fresh "a"
  let words := max 1 (count * dims.foldl (· * ·) 1)
  modify fun emitting => { emitting with
    declared := emitting.declared.push (name, s!"array<{wgslType d}, {words}>", words) }
  pure name

/--
A line that puts what the local `x` is into the array `name`, as what a state has before a turn.
-/
private def remember (name turn : String) (dims : List Nat) (x : String) (uses : List String)
  : EmitM Unit :=
  let size := dims.foldl (· * ·) 1
  let text := if dims.isEmpty then s!"{name}[{turn}] = {x};" else
    s!"for (var j = 0u; j < {size}u; j = j + 1u) \{ {name}[u32({turn}) * {size}u + j] = {x}[j]; }"
  write (.line name text (x :: uses))

--
-- Numbers
--

/-- What is known of `f x y` from what is known of these. -/
private def rangeOf {a b d : DType} (f : ScalarFn [a, b] d) (x y : Code) : Option (Int × Int) :=
  match a, b, d with
  | .i32, .i32, .i32 => Formula.onRanges f x.range y.range
  | _, _, _ => none

private def callText (f : Nat) (args : List Held) : String :=
  s!"f{f}({", ".intercalate (args.map (·.code.text))})"

private def codesOf (args : List Held) : EmitM (List Code) :=
  args.mapM fun
    | .number code => pure code
    | .array _ => throw "shader: a number is an array"

private def Held.at (d : DType) (held : Held) (places : List Code) : EmitM Held :=
  match held with
  | .number _ => pure held
  | .array memory => if places.isEmpty then pure held else return .number (← load d memory places)

/-- A 0 that no compiler knows: no dispatch has threads along `z`. -/
private def unknownZero : String := "gid3.z"

/-- Another, that none can tell to be the same. -/
private def otherZero : String := "(nwg.z - 1u)"

/--
`x`, so that it can be one of two. If it is a choice itself, NVIDIA's driver gets the two of them
wrong (`docs/nvidia-select-bug.md`), but for a `zero` in between that it does not know.
-/
private def hidden (zero : String) (d : DType) (x : Code) : String :=
  if x.isChoice then emitAs d .u32 s!"({emitAs .u32 d x.text} | {zero})" else x.text

mutual
  private partial def held (call : Call) {d : DType} (x : Formula d) : EmitM Held :=
    once₁ (.formula call.id ⟨d, x⟩) (compute call x)

  private partial def number (call : Call) {d : DType} (x : Formula d) : EmitM Code :=
    return (← codesOf [← held call x]).headD default

  private partial def numbers (call : Call) (xs : List (Formula .i32)) : EmitM (List Code) :=
    xs.mapM (number call)

  private partial def compute (call : Call) : {d : DType} → Formula d → EmitM Held
    | d, .lit value => pure <| .number
      { text := wgslLiteral d value
        range := match d, value with
          | .i32, value => some (Int32.toInt value, Int32.toInt value)
          | _, _ => none }
    | d, .var v places => do
      let some known := call.vars.lookup v.id
        | throw s!"shader: nothing gives a variable of {call.id}"
      known.at d (← numbers call places)
    | d, .one f x => do
      let x ← number call x
      return .number (← define (wgslType d) (emitScalarFn "" [x.text] f) [x])
    | d, .two f x y => do
      let (x, y) := (← number call x, ← number call y)
      let text := emitScalarFn "" [x.text, y.text] f
      return .number (← define (wgslType d) text [x, y] (range := rangeOf f x y))
    | d, .choose mask x y => do
      let (mask, x, y) := (← number call mask, ← number call x, ← number call y)
      let text := emitSelect [mask.text] (hidden unknownZero d x) (hidden otherZero d y)
      return .number (← define (wgslType d) text [mask, x, y] (isChoice := true))
    | d, .call f part args => do
      let formulas := args
      let args ← args.mapM fun ⟨_, x⟩ => held call x
      let { functions, layouts } ← read
      match functions[f]!, part, layouts[f]? with
      | f, .value i, some layout =>
        return .number (← loadStored d layout f.sizes i (← codesOf args))
      | .table .., .value i, none => return (← element f args).getD i default
      | .loop params _ _ _ done _, part, _ =>
        let (own, places) := args.splitAt params.length
        let places ← codesOf places
        match part with
        | .turns _ =>
          return .number (← if done.isZero then limitOf f own else (·.turns) <$> runOf f own)
        | .last i => ((← runOf f own).last.getD i default).at d places
        | .state i => stateAt call d f own i (formulas.drop params.length) places
        | .value _ => throw "shader: a loop has no elements"
      | _, _, _ => throw "shader: a function has no such number"

  --
  -- Tables
  --

  /-- The numbers of an element of a table that is not kept, from its parameters and places. -/
  private partial def element (f : Nat) (args : List Held) : EmitM (List Held) :=
    once (.text (callText f args)) do
      let .table params dims types contents := (← read).functions[f]!
        | throw "shader: it is no table"
      let (own, places) := args.splitAt params.length
      let places ← codesOf places
      let params := params.map (·.2.id)
      if contents.others.isEmpty then
        let call ← newCall ((params ++ contents.places.map (·.id)).zip args)
        let inside ← insideOf dims places
        let depth ← blockFor (args.foldl (max · ·.code.depth) 0)
        (types.zip (← ownOf call types contents depth)).mapM fun (d, x) => do
          if inside.isEmpty then return .number x
          let text := onlyIf d inside (hidden unknownZero d x)
          return .number (← define (wgslType d) text (x :: inside) (isChoice := true))
      else
        -- It is put together once for all of its elements.
        let all ← once (.text s!"all of {callText f own}") do
          let depth ← blockFor (own.foldl (max · ·.code.depth) 0)
          within depth do
            let names : List String ← types.mapM fun d =>
              newLocal "s" (typeOf d dims) s!"{typeOf d dims}()" []
            fill (← newCall (params.zip own)) dims types contents names
            return names.map fun (name : String) => .array { name := { text := name, depth }, dims }
        (types.zip all).mapM fun (d, array) => array.at d places

  /-- The numbers of the element that is asked for, whose places `call` has. -/
  private partial def ownOf (call : Call) (types : List DType) (contents : Contents) (depth : Nat)
    : EmitM (List Code) := do
    let sums ← contents.own.mapM fun { steps, puts } => do
      let values : List (Nat × AnyFormula) := puts.flatMap (·.values)
      if steps.isEmpty then return ← values.mapM fun (i, ⟨_, x⟩) => return (i, ← number call x)
      let names : List String ← within depth do
        let names : List String ← values.mapM fun (_, ⟨d, _⟩) =>
          newLocal "s" (wgslType d) (zeroOf d) []
        around call { steps, puts } fun call => do
          for (name, _, ⟨_, x⟩) in names.zip values do
            let x ← number call x
            write (.line name s!"{name} = {name} + {x.text};" [x.text])
        pure names
      return (names.zip values).map fun (name, i, _) => (i, ({ text := name, depth } : Code))
    types.zipIdx.mapM fun (d, i) => do
      match (sums.flatten.filter (·.1 == i)).map (·.2) with
      | [] => pure { text := zeroOf d }
      | x :: xs =>
        xs.foldlM (init := x) fun x y => define (wgslType d) s!"({x.text} + {y.text})" [x, y]

  /-- Make the arrays `names`, one for each number of an element, what `contents` are. -/
  private partial def fill (call : Call) (dims : List Nat) (types : List DType)
      (contents : Contents) (names : List String)
    : EmitM Unit := do
    let put (places : List Code) (x : Nat × DType × Code) (isAdded : Bool) : EmitM Unit := do
      let address ← addressOf (stridesOf dims) places
      let (i, _, x) := x
      let name := names.getD i ""
      let word := s!"{name}[{address.text}]"
      let before := if isAdded then s!"{word} + " else ""
      write (.line name s!"{word} = {before}{x.text};" [address.text, x.text])
    everywhere call (contents.places.zip dims) fun call places => do
      let xs ← ownOf call types contents (← innermost)
      for ((d, x), i) in (types.zip xs).zipIdx do put places (i, d, x) false
    for add in contents.others do
      putAll call add dims fun places xs => do for x in xs do put places x true

  /-- `body` for all places of some axes, one after another. -/
  private partial def everywhere (call : Call) (axes : List (Var .i32 × Nat))
      (body : Call → List Code → EmitM Unit) (places : List Code := [])
    : EmitM Unit :=
    match axes with
    | [] => body call places
    | (v, n) :: axes => forEach v (.int n) call [] fun k =>
      everywhere { call with vars := (v.id, .number k) :: call.vars } axes body (places ++ [k])

  /--
  `put` for each element that something is added to, with that: the number that each value is for.
  -/
  private partial def putAll (call : Call) (add : Add) (dims : List Nat)
      (put : List Code → List (Nat × DType × Code) → EmitM Unit)
    : EmitM Unit :=
    around call add fun call => do
      for { places, values } in add.puts do
        let places ← numbers call (places.getD [])
        let inside := (← insideOf dims places).map (·.text)
        let xs ← values.mapM fun (i, ⟨d, x⟩) => return (i, d, ← number call x)
        if inside.isEmpty then put places xs
        else write (.block s!"if ({" & ".intercalate inside})" inside (← linesOf (put places xs)))

  --
  -- Loops
  --

  /-- `body` for all that the steps of `add` say. -/
  private partial def around (call : Call) (add : Add) (body : Call → EmitM Unit) : EmitM Unit := do
    match add.steps with
    | [] => body call
    | .only mask :: steps =>
      let mask ← number call mask
      if mask.range == some (1, 1) then return ← around call { add with steps } body
      let lines ← linesOf (isBranch := true) (around call { add with steps } body)
      write (.block s!"if ({mask.text} != 0i)" [mask.text] lines)
    | .loop v count :: steps =>
      let add := { add with steps }
      forEach v count call add.formulas fun k =>
        around { call with vars := (v.id, .number k) :: call.vars } add body

  /--
  `body` for each turn `v` from 0 on and below `count`. If a loop has these turns, and `xs`, of
  which the body is made, ask for its states as they come, that runs along.
  -/
  private partial def forEach (v : Var .i32) (count : Formula .i32) (call : Call)
      (xs : List AnyFormula) (body : Code → EmitM Unit)
    : EmitM Unit := do
    if let .call f (.turns _) args := count then
      let own ← args.mapM fun ⟨_, x⟩ => held call x
      let key := callText f own
      if (← find? (·.runs[key]?)).isNone && (← read).asksInOrder f args.length v.id xs then
        let run ← go f own fun k now => do
          onBlock (← innermost) fun block => { block with running := block.running.insert key now }
          body k
        return ← onBlock (← innermost) fun block => { block with runs := block.runs.insert key run }
    forBelow (← number call count) body

  private partial def forBelow (count : Code) (body : Code → EmitM Unit) : EmitM Unit := do
    let k ← fresh "k"
    let depth := (← innermost) + 1
    let range : Option (Int × Int) := some (0, (count.range.map (·.2)).getD (2 ^ 31 - 1) - 1)
    let lines ← linesOf (body { text := k, depth, range, below := count.text })
    write (.block s!"for (var {k} = 0i; {k} < {count.text}; {k} = {k} + 1i)" [count.text] lines)

  /-- How many turns a loop takes at most, and just as many if its state does not end it. -/
  private partial def limitOf (f : Nat) (own : List Held) : EmitM Code :=
    return (← once₁ (.text s!"turns of {callText f own}") do
      let .loop params most _ count _ _ := (← read).functions[f]! | throw "shader: it is no loop"
      let count ← number (← newCall ((params.map (·.2.id)).zip own)) count
      if isWithin count (most + 1) then return .number count
      let text := s!"clamp({count.text}, 0i, {most}i)"
      return .number (← define "i32" text [count] (range := some (0, most)))).code

  /-- What a loop comes to, which runs in the outermost block that knows its arguments. -/
  private partial def runOf (f : Nat) (own : List Held) : EmitM Run := do
    let key := callText f own
    if let some known ← find? (·.runs[key]?) then return known
    let depth ← blockFor (own.foldl (max · ·.code.depth) 0)
    let run ← within depth (go f own fun _ _ => pure ())
    onBlock depth fun block => { block with runs := block.runs.insert key run }
    pure run

  /-- A number of the state before a turn, which is the first of `places`, by those `formulas`. -/
  private partial def stateAt (call : Call) (d : DType) (f : Nat) (own : List Held) (i : Nat)
      (formulas : List AnyFormula) (places : List Code)
    : EmitM Held := do
    let k :: places := places | throw "shader: a state is for no turn"
    -- What runs along with a loop asks for its states as they come.
    if let some now ← find? (·.running[callText f own]?) then
      return ← (now.getD i default).at d places
    let { turns, states, lastly, .. } ← runOf f own
    let array := states.getD i default
    -- The way back goes over the turns from the last one on, and never asks for the state after it.
    let isTurn ← match formulas with
      | ⟨.i32, .two (a := .i32) (b := .i32) .sub
          (.two (a := .i32) (b := .i32) .sub count one) (.var v _)⟩ :: _ => do
        let isBelow := match call.vars.lookup v.id with
          | some (.number j) => j.below == turns.text
          | _ => false
        pure (isBelow && one.int? == some 1 && (← number call count).text == turns.text)
      | _ => pure false
    let inside ← if isTurn then pure [] else
      pure [← define "bool" s!"u32({k.text}) <= u32({turns.text})" [k, turns]]
    let needs := if isTurn then [] else [lastly]
    let .loop _ _ _ _ _ state := (← read).functions[f]! | throw "shader: it is no loop"
    let dims := ((state.flatMap (·.vars))[i]?.map (·.2.dims)).getD []
    let first ← addressOf [dims.foldl (· * ·) 1] [k]
    let memory : Memory := { name := array, first, dims, inside, needs }
    if dims.isEmpty then return .number (← load d memory [])
    (Held.array memory).at d places

  /-- Run a loop, with `each` for each of its turns and the state before that. -/
  private partial def go (f : Nat) (own : List Held) (each : Code → List Held → EmitM Unit)
    : EmitM Run := do
    let .loop params most turn count done state := (← read).functions[f]!
      | throw "shader: it is no loop"
    let call ← newCall ((params.map (·.2.id)).zip own)
    let vars := state.flatMap (·.vars)
    let isCounted := done.isZero
    -- The state is in locals, and what each turn has of it in others, so that the next can be made
    -- of them.
    let locals ← state.mapM fun { vars, .. } => vars.mapM fun ⟨d, { dims, .. }⟩ =>
      newLocal "s" (typeOf d dims) s!"{typeOf d dims}()" []
    let become (call : Call) (contents : Group → Contents) : EmitM Unit := do
      let numbers ← (state.zip locals).mapM fun (group, names) => do
        let types := group.vars.map (·.1)
        match (group.vars.head?.map (·.2.dims)).getD [] with
        | [] => return names.zip (← ownOf call types (contents group) (← innermost))
        | dims => do fill call dims types (contents group) names; return []
      for (name, x) in numbers.flatten do write (.line name s!"{name} = {x.text};" [x.text])
    let states ← vars.mapM fun ⟨d, { dims, .. }⟩ => return (← newMemory d dims (most + 1), dims)
    -- Each state is put there as it is made. NVIDIA's driver goes wrong if the last one is only put
    -- there after the loop (`docs/nvidia-loops.md`).
    let rememberAt (turn : String) (uses : List String) : EmitM Unit := do
      for ((array, dims), name) in states.zip locals.flatten do remember array turn dims name uses
    become call (·.start)
    rememberAt "0i" []
    let copies (needs : List String) : EmitM (List Held) := do
      let depth ← innermost
      (vars.zip locals.flatten).mapM fun (⟨d, { dims, .. }⟩, name) => do
        -- An array can only be read at any place if it is a `var`.
        let word := if dims.isEmpty then "let" else "var"
        let copy ← newLocal "v" (typeOf d dims) name (name :: needs) word
        let name : Code := { text := copy, depth }
        return if dims.isEmpty then .number name else .array { name, dims }
    let taken ← if isCounted then pure "" else newLocal "t" "i32" "0i" []
    let lastly ← fresh "l"
    let body (k : Code) : EmitM Unit := do
      let now ← copies []
      let own := (turn.id, .number k) :: (vars.map (·.2.id)).zip now
      let call := { call with vars := own ++ call.vars }
      unless isCounted do
        let done ← number call done
        write (.leave s!"if ({done.text} != 0i) \{ break; }" [done.text])
      each k now
      let next ← linesOf (isBranch := true) do
        become call (·.next)
        rememberAt s!"{k.text} + 1i" [k.text]
      write (.next s!"{k.text} + 1i == {k.below}" lastly [k.text, k.below] next)
      unless isCounted do write (.line taken s!"{taken} = {k.text} + 1i;" [k.text])
    match count with
    | .call _ (.turns other) _ =>
      let xs := ⟨_, done⟩ :: state.flatMap (·.next.adds.flatMap (·.formulas))
      if other ≤ most then forEach turn count call xs body else forBelow (← limitOf f own) body
    | _ => forBelow (← limitOf f own) body
    let depth ← innermost
    let turns : Code ← if isCounted then limitOf f own else
      pure { text := ← newLocal "v" "i32" taken [taken] "let", depth, range := some (0, most) }
    let last ← copies [lastly]
    return { turns, last, states := states.map fun (array, _) => { text := array, depth }, lastly }
end

--
-- Groups
--

/--
The variables that `x` is a matter of. How many turns a loop takes is none of its state, if nothing
but a number ends it.
-/
private partial def Program.varsFor (program : Program) (xs : List AnyFormula) : List Nat :=
  let ((), _, names) := (xs.forM go).run ({}, {})
  names.toList
where
  go : AnyFormula → StateM (Std.HashSet AnyFormula × Std.HashSet Nat) Unit
    | ⟨d, x⟩ => do
      if (← get).1.contains ⟨d, x⟩ then return
      modify fun (seen, names) => (seen.insert ⟨d, x⟩, names)
      if let .var v _ := x then modify fun (seen, names) => (seen, names.insert v.id)
      if let .call f (.turns _) args := x then
        if let .loop params _ _ count done _ := program.functions[f]! then
          if done.isZero then
            let used := program.varsFor [⟨_, count⟩]
            let asked := (params.zip args).filter fun (⟨_, v⟩, _) => used.contains v.id
            return ← asked.forM fun (_, arg) => go arg
      x.parts.forM go

/-- WebGPU's default `maxComputeInvocationsPerWorkgroup`. -/
private def maxWorkgroupSize : Nat := 256

/-- WebGPU's default `maxComputeWorkgroupStorageSize`, in words. -/
private def maxWorkgroupWords : Nat := 4096

/-- How many numbers each thread of a group of `size` can hold for the others. -/
private def columnsOf (size : Nat) : Nat :=
  min size (maxWorkgroupWords / size)

/--
How many threads of the last of `axes` can be a group that adds up what it has, if any: those that
add to the same places at the same time.
-/
private def Program.groupOf (program : Program) (axes : List (Var .i32 × Nat)) (steps : List Step)
    (puts : List Put)
  : Option Nat := do
  let names := program.varsFor <|
    steps.map (fun | .loop _ count => ⟨_, count⟩ | .only mask => ⟨_, mask⟩) ++
      puts.flatMap fun put => (put.places.getD []).map (⟨_, ·⟩)
  let alike := axes.reverse.takeWhile fun (v, _) => !names.contains v.id
  let count := alike.foldl (fun count (_, n) => count * n) 1
  let size ← ((List.range (min count maxWorkgroupSize)).reverse.map (· + 1)).find? (count % · == 0)
  let most := puts.foldl (fun most put => max most put.values.length) 0
  guard (8 ≤ size && most ≤ columnsOf size && puts.all (·.values.all (·.2.1 == .f32)))
  pure size

/--
What a group of `size` threads declares to add what they have for the same places: each has a row of
`columns` numbers, no more than there are threads. `settle` adds up the columns, a thread for each,
which has noted where that goes.
-/
private def groupHelp (words size columns : Nat) : List String :=
  [ s!"var<workgroup> held: array<f32, {size * columns}>;"
  , "var<private> mine: u32;"
  , "var<private> used: u32;"
  , "fn settle(local: u32) {"
  , "  workgroupBarrier();"
  , "  if (local < used) {"
  , "    var total = held[local];"
  , s!"    for (var q = 1u; q < {size}u; q = q + 1u) \{"
  , s!"      total = total + held[q * {columns}u + local];"
  , "    }" ] ++
  (Lower.emitScatter .f32 0 words "mine" "total" .add).map ("  " ++ ·) ++
  [ "  }"
  , "  workgroupBarrier();"
  , "  used = 0u;"
  , "}" ]

/--
Lines that give `values`, each with the word that it goes to, to the group, which adds them up.
-/
private def hold (columns : Nat) (address : Code) (values : List (String × DType × Code))
  : EmitM Unit := do
  let count := values.length
  let effect (text : String) (uses : List String := []) : EmitM Unit := write (.line none text uses)
  effect s!"if (used + {count}u > {columns}u) \{ settle(local); }"
  for ((word, _, x), i) in values.zipIdx do
    effect s!"held[local * {columns}u + used + {i}u] = {x.text};" [x.text]
    -- This thread will add up one of the columns, if there are so many.
    effect s!"if (local == used + {i}u) \{ mine = {word}; }" [address.text]
  effect s!"used = used + {count}u;"

--
-- Kernels
--

/-- A shader, and the buffer that it reads at each binding after the first, which it writes. -/
structure KernelShader where
  shader : Shader
  reads : Array Nat

/-- No thread has more words of its own than this. -/
private def mostOwnWords : Nat := 1 <<< 14

/--
The shader with a thread for each place of `axes`, of which each does `body`, if there are any.
-/
private def Program.kernel (program : Program) (axes : List (Var .i32 × Nat)) (words : Nat)
    (isAtomic : Bool) (body : Call → EmitM Unit) (group : Option Nat := none)
  : Except String (Option KernelShader) := do
  let count := axes.foldl (fun count (_, n) => count * n) 1
  if count == 0 then return none
  let threads : EmitM Unit := do
    let strides := stridesOf (axes.map (·.2))
    let places ← (axes.zip strides).zipIdx.mapM fun (((v, n), stride), axis) => do
      let steps := if stride == 1 then "gid" else s!"(gid / {stride}u)"
      -- Nothing is further than the first axis goes.
      let text := if axis == 0 then s!"i32({steps})" else s!"i32({steps} % {n}u)"
      return (v.id, Held.number (← define "i32" text [] (range := some (0, n - 1))))
    body (← newCall places)
  let ((), { blocks, reads, declared, .. }) ← (threads.run program).run {}
  let lines := (blocks[0]?.map (·.lines)).getD #[]
  let needed := neededIn lines
  let reads := reads.filter (needed.contains <| nameOf ·)
  if reads.size > 7 then
    throw <| s!"shader: a kernel reads {reads.size} buffers, " ++
      "and a device may bind no more than 8 in all"
  let own := declared.toList.filter (needed.contains ·.1)
  if (own.map (·.2.2)).sum > mostOwnWords then
    throw s!"shader: a loop has more states, or larger ones, than a thread can remember"
  let help := own.map fun (name, type, _) => s!"var<private> {name}: {type};"
  let written := s!"@group(0) @binding(0) var<storage, read_write> b0: " ++
    if isAtomic then "array<atomic<u32>>;" else "array<u32>;"
  let bindings := written :: reads.toList.zipIdx.map fun (buffer, i) =>
    s!"@group(0) @binding({i + 1}) var<storage, read> {nameOf buffer}: array<u32>;"
  let (help, main, last, size) := match group with
    | none => (help, Lower.flatMain count, [], Lower.workgroupSize)
    | some size =>
      ( help ++ groupHelp words size (columnsOf size)
      , [ s!"@compute @workgroup_size({size})"
        , "fn main(@builtin(global_invocation_id) gid3: vec3<u32>, " ++
            "@builtin(workgroup_id) group: vec3<u32>, " ++
            "@builtin(local_invocation_index) local: u32, " ++
            "@builtin(num_workgroups) nwg: vec3<u32>) {"
        , s!"  let first = (group.x + group.y * nwg.x) * {size}u;"
        , s!"  if (first >= {count}u) \{ return; }"
        , "  let gid = first + local;" ]
      , ["  settle(local);"], size )
  let text := bindings ++ help ++ main ++ (textOf needed lines).map ("  " ++ ·) ++
    last ++ ["}", ""]
  let shader := { wgsl := "\n".intercalate text, workgroups := Lower.flatWorkgroups count size }
  return some { shader, reads }

private def Call.codesOf (call : Call) (vars : List Nat) : EmitM (List Code) :=
  Glean.Next.codesOf (vars.filterMap (call.vars.lookup ·))

/-- Whether each element of a table is one of an array that a loop has in its last state. -/
private def Program.isOfLoop (program : Program) (places : List (Var .i32)) (contents : Contents)
  : Bool :=
  !places.isEmpty && contents.own.any (·.puts.any (·.values.any fun (_, ⟨_, x⟩) => match x with
    | .call f (.last _) args => match program.functions[f]! with
      | .loop params .. => args.length > params.length &&
        (varsOf (args.take params.length)).all fun ⟨_, v⟩ => !places.any (·.id == v.id)
      | _ => false
    | _ => false))

/--
The shaders that write the function `table` to where `layout` says, among `words` words, in order.
-/
def Program.kernelsOf (program : Program) (table : Nat) (layout : Layout) (words : Nat)
    (isCopy : Bool)
  : Except String (List KernelShader) := do
  let f := program.functions[table]!
  let .table params dims types contents := f | throw "shader: only tables are kept"
  let params ← params.mapM fun
    | ⟨.i32, v⟩ => pure (v, v.bound.getD 1)
    | _ => throw "shader: a table that is kept has a parameter that is no place"
  let axes := params ++ contents.places.zip dims
  let element (call : Call) (_ : List Code) : EmitM Unit := do
    let places ← call.codesOf (axes.map (·.1.id))
    let xs ← match isCopy, program.layouts[table]? with
      | true, some kept => types.zipIdx.mapM fun (d, i) => loadStored d kept f.sizes i places
      | _, _ => ownOf call types contents (← innermost)
    let address ← addressOf layout.strides places
    for ((d, x), first) in (types.zip xs).zip layout.firsts do
      let word := after address first
      write (.line none s!"b0[{word}] = {emitAs .u32 d x.text};" [address.text, x.text])
  -- A loop with an array in its state has all of it at once.
  let threads := if program.isOfLoop contents.places contents then params.length else axes.length
  let own ← program.kernel (axes.take threads) words false fun call =>
    everywhere call (axes.drop threads) element
  if isCopy then return own.toList
  let others ← contents.others.mapM fun { steps, puts } => do
    let threads := (steps.map fun
      | .loop v count => count.int?.map fun n => (v, n.toNat)
      | .only _ => none).takeWhile (·.isSome) |>.filterMap id
    let steps := steps.drop threads.length
    let group := program.groupOf (params ++ threads) steps puts
    program.kernel (params ++ threads) words true (group := group) fun call => do
      let around ← call.codesOf (params.map (·.1.id))
      putAll call { steps, puts } dims fun places xs => do
        let address ← addressOf layout.strides (around ++ places)
        let xs := xs.map fun (i, d, x) => (after address (layout.firsts.getD i 0), d, x)
        if let some size := group then return ← hold (columnsOf size) address xs
        for (word, d, x) in xs do
          for text in Lower.emitScatter d 0 words word x.text .add do
            write (.line none text [address.text, x.text])
  return (own :: others).filterMap id

/-- What a shader needs to know of all functions. -/
def Lowered.program (lowered : Lowered) (stored : Stored) : Program :=
  { functions := lowered.functions, layouts := stored.layouts }

end Glean.Next
