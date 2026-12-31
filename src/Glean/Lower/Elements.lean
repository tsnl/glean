import Glean.Lower.Code

namespace Glean.Lower

/-!
# Elements

The lines that compute an element of a table, and those that go through a loop.

A call of a table that is kept is a load. All else is computed where it is called, with the code of
the arguments in place of the parameters.

A loop runs once for all that is asked of it. One over the turns of another runs along with it, and
sees each state as it comes. For what asks for states in another order, a thread remembers them.
-/

--
-- Numbers
--

private def callText (f : Nat) (args : List Operand) : String :=
  s!"f{f}({", ".intercalate (args.map (·.code.text))})"

def codesOf (args : List Operand) : EmitM (List Code) :=
  args.mapM fun
    | .number code => pure code
    | .array _ => throw "shader: a number is an array"

/-- What some variables are in a call that has numbers for them. -/
def Call.codesOf (call : Call) (vars : List Nat) : EmitM (List Code) :=
  Glean.Lower.codesOf (vars.filterMap (call.vars.lookup ·))

private def Operand.at (d : DType) (operand : Operand) (places : List Code) : EmitM Operand :=
  match operand with
  | .number _ => pure operand
  | .array memory =>
    if places.isEmpty then pure operand else return .number (← load d memory places)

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

/--
Whether `xs`, and what they call, ask for states of the loop `f`, which has so many `params`, and
only for that before the turn `v`.
-/
private partial def Stored.asksInOrder (program : Stored) (f params v : Nat)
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

mutual
  private partial def operand (call : Call) {d : DType} (x : Formula d) : EmitM Operand :=
    once₁ (.formula call.id ⟨d, x⟩) (compute call x)

  private partial def number (call : Call) {d : DType} (x : Formula d) : EmitM Code :=
    return (← codesOf [← operand call x]).headD default

  private partial def numbers (call : Call) (xs : List (Formula .i32)) : EmitM (List Code) :=
    xs.mapM (number call)

  private partial def compute (call : Call) : {d : DType} → Formula d → EmitM Operand
    | d, .lit value => pure <| .number { text := wgslLiteral d value, range := .ofLit value }
    | d, .var v places => do
      let some known := call.vars.lookup v.id
        | throw s!"shader: nothing gives a variable of {call.id}"
      known.at d (← numbers call places)
    | d, .one f x => do
      let x ← number call x
      return .number (← define (wgslType d) (emitUnary f x.text) [x])
    | d, .two f x y => do
      let (x, y) := (← number call x, ← number call y)
      let text := emitBinary f x.text y.text
      return .number (← define (wgslType d) text [x, y] (range := .of f x.range y.range))
    | d, .choose mask x y => do
      let (mask, x, y) := (← number call mask, ← number call x, ← number call y)
      let text := emitSelect mask.text (hidden unknownZero d x) (hidden otherZero d y)
      return .number (← define (wgslType d) text [mask, x, y] (isChoice := true))
    | d, .call f part args => do
      let args ← args.mapM fun ⟨_, x⟩ => operand call x
      let { functions, layouts, .. } ← read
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
        | .state i => stateAt d f own i places
        | .value _ => throw "shader: a loop has no elements"
      | _, _, _ => throw "shader: a function has no such number"

  --
  -- Tables
  --

  /-- The numbers of an element of a table that is not kept, from its parameters and places. -/
  private partial def element (f : Nat) (args : List Operand) : EmitM (List Operand) :=
    once (.text (callText f args)) do
      let .table params dims contents := (← read).functions[f]!
        | throw "shader: it is no table"
      let (own, places) := args.splitAt params.length
      let places ← codesOf places
      let params := params.map (·.2.id)
      if contents.others.isEmpty then
        let call ← newCall ((params ++ contents.places.map (·.id)).zip args)
        let inside ← insideOf dims places
        let depth ← blockFor (args.foldl (max · ·.code.depth) 0)
        (contents.types.zip (← ownOf call contents depth)).mapM fun (d, x) => do
          if inside.isEmpty then return .number x
          let text := onlyIf d inside (hidden unknownZero d x)
          return .number (← define (wgslType d) text (x :: inside) (isChoice := true))
      else
        -- It is put together once for all of its elements.
        let all ← once (.text s!"all of {callText f own}") do
          let depth ← blockFor (own.foldl (max · ·.code.depth) 0)
          within depth do
            let names : List String ← contents.types.mapM (newMemory · dims)
            fill (← newCall (params.zip own)) dims contents names
            return names.map fun (name : String) => .array { name := { text := name, depth }, dims }
        (contents.types.zip all).mapM fun (d, array) => array.at d places

  /-- The numbers of the element that is asked for, whose places `call` has. -/
  partial def ownOf (call : Call) (contents : Contents) (depth : Nat)
    : EmitM (List Code) := do
    let { turns, own, .. } := contents
    let some (v, count) := turns | own.mapM fun ⟨_, x⟩ => number call x
    within depth do
      let names : List String ← own.mapM fun ⟨d, _⟩ => newLocal "s" (wgslType d) (zeroOf d) []
      forEach v count call own fun k => do
        let call := { call with vars := (v.id, .number k) :: call.vars }
        for (name, ⟨_, x⟩) in names.zip own do
          let x ← number call x
          write (.line name s!"{name} = {name} + {x.text};" [x.text])
      return names.map ({ text := ·, depth })

  /-- Make the arrays `names`, one for each number of an element, what `contents` are. -/
  private partial def fill (call : Call) (dims : List Nat) (contents : Contents)
      (names : List String)
    : EmitM Unit := do
    let put (places : List Code) (x : Nat × DType × Code) (isAdded : Bool) : EmitM Unit := do
      let address ← addressOf (stridesOf dims) places
      let (i, _, x) := x
      let name := names.getD i ""
      let word := s!"{name}[{address.text}]"
      let before := if isAdded then s!"{word} + " else ""
      write (.line name s!"{word} = {before}{x.text};" [address.text, x.text])
    everywhere call (contents.places.zip dims) fun call => do
      let places ← call.codesOf (contents.places.map (·.id))
      let xs ← ownOf call contents (← innermost)
      for ((d, x), i) in (contents.types.zip xs).zipIdx do put places (i, d, x) false
    for add in contents.others do
      putAll call add dims fun places xs => do for x in xs do put places x true

  /-- `body` for all places of some axes, one after another. -/
  partial def everywhere (call : Call) (axes : List (Var .i32 × Nat)) (body : Call → EmitM Unit)
    : EmitM Unit :=
    match axes with
    | [] => body call
    | (v, n) :: axes => forEach v (.int n) call [] fun k =>
      everywhere { call with vars := (v.id, .number k) :: call.vars } axes body

  /--
  `put` for each element that something is added to, with that: the number that each value is for.
  -/
  partial def putAll (call : Call) (add : Add) (dims : List Nat)
      (put : List Code → List (Nat × DType × Code) → EmitM Unit)
    : EmitM Unit :=
    around call add fun call => do
      for { places, values } in add.puts do
        let places ← numbers call places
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
  which the body is made, ask for its states as they come, that runs along. So `body` may not end
  the turns: that would end them for both.
  -/
  private partial def forEach (v : Var .i32) (count : Formula .i32) (call : Call)
      (xs : List AnyFormula) (body : Code → EmitM Unit)
    : EmitM Unit := do
    if let .call f (.turns _) args := count then
      let own ← args.mapM fun ⟨_, x⟩ => operand call x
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
    let range : Range := some (0, (count.range.map (·.2)).getD (2 ^ 31 - 1) - 1)
    let lines ← linesOf (body { text := k, depth, range, below := count.text })
    write (.block s!"for (var {k} = 0i; {k} < {count.text}; {k} = {k} + 1i)" [count.text] lines)

  /-- How many turns a loop takes at most, and just as many if its state does not end it. -/
  private partial def limitOf (f : Nat) (own : List Operand) : EmitM Code :=
    return (← once₁ (.text s!"turns of {callText f own}") do
      let .loop params most _ count _ _ := (← read).functions[f]! | throw "shader: it is no loop"
      let count ← number (← newCall ((params.map (·.2.id)).zip own)) count
      if isWithin count (most + 1) then return .number count
      let text := s!"clamp({count.text}, 0i, {most}i)"
      return .number (← define "i32" text [count] (range := some (0, most)))).code

  /-- What a loop comes to, which runs in the outermost block that knows its arguments. -/
  private partial def runOf (f : Nat) (own : List Operand) : EmitM Run := do
    let key := callText f own
    if let some known ← find? (·.runs[key]?) then return known
    let depth ← blockFor (own.foldl (max · ·.code.depth) 0)
    let run ← within depth (go f own fun _ _ => pure ())
    onBlock depth fun block => { block with runs := block.runs.insert key run }
    pure run

  /-- A number of the state before a turn, which is the first of `places`. -/
  private partial def stateAt (d : DType) (f : Nat) (own : List Operand) (i : Nat)
      (places : List Code)
    : EmitM Operand := do
    let k :: places := places | throw "shader: a state is for no turn"
    -- What runs along with a loop asks for its states as they come.
    if let some now ← find? (·.running[callText f own]?) then
      return ← (now.getD i default).at d places
    let { turns, states, lastly, .. } ← runOf f own
    let array := states.getD i default
    let inside := [← define "bool" s!"u32({k.text}) <= u32({turns.text})" [k, turns]]
    let .loop _ _ _ _ _ state := (← read).functions[f]! | throw "shader: it is no loop"
    let dims := ((state.flatMap (·.vars))[i]?.map (·.2.dims)).getD []
    let first ← addressOf [dims.foldl (· * ·) 1] [k]
    let memory : Memory := { name := array, first, dims, inside, needs := [lastly] }
    if dims.isEmpty then return .number (← load d memory [])
    (Operand.array memory).at d places

  /-- Run a loop, with `each` for each of its turns and the state before that. -/
  private partial def go (f : Nat) (own : List Operand) (each : Code → List Operand → EmitM Unit)
    : EmitM Run := do
    let .loop params most turn count done state := (← read).functions[f]!
      | throw "shader: it is no loop"
    let call ← newCall ((params.map (·.2.id)).zip own)
    let vars := state.flatMap (·.vars)
    let isCounted := done.isZero
    -- The state is in locals, and what each turn has of it in others, so that the next can be made
    -- of them.
    let locals ← state.mapM fun { vars, .. } => vars.mapM fun ⟨d, { dims, .. }⟩ =>
      if dims.isEmpty then newLocal "s" (wgslType d) (zeroOf d) [] else newMemory d dims
    let become (call : Call) (contents : Group → Contents) : EmitM Unit := do
      let numbers ← (state.zip locals).mapM fun (group, names) => do
        match group.dims with
        | [] => return names.zip (← ownOf call (contents group) (← innermost))
        | dims => do fill call dims (contents group) names; return []
      for (name, x) in numbers.flatten do write (.line name s!"{name} = {x.text};" [x.text])
    let states ← vars.mapM fun ⟨d, { dims, .. }⟩ => return (← newMemory d dims (most + 1), dims)
    -- Each state is put there as it is made. NVIDIA's driver goes wrong if the last one is only put
    -- there after the loop (`docs/nvidia-loops.md`).
    let rememberAt (turn : String) (uses : List String) : EmitM Unit := do
      for ((array, dims), name) in states.zip locals.flatten do store array turn dims name uses
    become call (·.start)
    rememberAt "0i" []
    let copies (needs : List String) : EmitM (List Operand) := do
      let depth ← innermost
      (vars.zip locals.flatten).mapM fun (⟨d, { dims, .. }⟩, name) => do
        if dims.isEmpty then
          return .number { text := ← newLocal "v" (wgslType d) name (name :: needs) "let", depth }
        let copy ← newMemory d dims
        store copy "0i" dims name needs
        return .array { name := { text := copy, depth }, dims }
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
    let runsAlong := match count with
      | .call _ (.turns other) _ => isCounted && other ≤ most
      | _ => false
    if runsAlong then
      forEach turn count call (state.flatMap (·.next.formulas)) body
    else forBelow (← limitOf f own) body
    let depth ← innermost
    let turns : Code ← if isCounted then limitOf f own else
      pure { text := ← newLocal "v" "i32" taken [taken] "let", depth, range := some (0, most) }
    let last ← copies [lastly]
    return { turns, last, states := states.map fun (array, _) => { text := array, depth }, lastly }
end

end Glean.Lower
