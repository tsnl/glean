# `AGENTS.md`

`CLAUDE.md` is symlinked to `AGENTS.md`; keep all agent instructions in `AGENTS.md`.

## Lean style and formatting

- Format Lean code by hand (do not add `lean-fmt`).
- Cap lines at **100 columns**.
- Use **2-space indentation**, including indenting the contents of `mutual ... end` blocks by 2 spaces.
- **`autoImplicit = false`** is set in `lakefile.toml`: always bind every type and value parameter explicitly (`{shape : Shape}`, `{DType : Type}`, etc.).
- Follow standard Lean 4 naming: `UpperCamelCase` for types, namespaces, and `Prop` predicates; `lowerCamelCase` for functions, fields, and constructors; `lower_snake_case` for theorems.
- Delineate major type/API sections with three-line comment blocks (`--`, `-- Title`, `--`).
- Keep short single-argument headers on one line; spill multi-argument `def` signatures and `inductive` constructors across lines with binders indented 4 spaces and the return type `: ...` indented 2 spaces:

```lean
def Tensor.broadcast
    {DType : Type}
    [Datatype DType]
    {shape : Shape}
    (t : Tensor DType shape)
    (leading : Shape)
  : Tensor DType (leading ++ shape) :=
  match t with
  | .mk node acc => .mk node (acc.broadcast leading)

mutual
  inductive Node (DType : Type) [Datatype DType] : Shape → Type where
    | literal {shape : Shape} (value : Value DType shape) : Node DType shape
    | elementwise
        {shape : Shape}
        {k : Nat}
        (operator : Op k)
        (inputs : Fin k → Tensor DType shape)
      : Node DType shape
end
```
