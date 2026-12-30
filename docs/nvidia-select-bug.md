# A bug in NVIDIA's driver that Glean circumvents

NVIDIA's Vulkan driver 595.104.02 (seen on an RTX 5090 under Linux, in December 2026) compiles some
pairs of selects wrongly. `Glean.Lower.WGSL` emits such a pair as one select (`pickedBy`), and
`Glean.Next.Shader` hides one from the other (`hidden`). The bug is the only reason for either. This
page has what was measured, so that both can be taken out once a driver no longer needs them.

## What goes wrong

Two selects that pick the same value `a`, the inner one in the other arm of the outer one:

```
out = c2 ? a : (c1 ? a : b)
```

The driver computes `(c2 && !c1) ? a : b` instead, so wherever `c1` holds the result is `b`. In
Glean that is `mask.select a (comparison.select a b)`, as in `mask.select x x.relu`, which was 0 at
every positive `x`.

It happens where all of these hold:

- `c2` is an inequality of two integers (`m != k`, `(m + k) != 0`), whatever buffers they are read
  from, or of an integer that is read from a read-only buffer and a constant (`m != 0`, which is how
  a kernel tests a mask). An equality with the arms the other way round is the same.
- `c1` is any other comparison.
- The values are integers or `f16`. Values that are `f32` are wrong only where `c1` does not compare
  `f32`s.

It does not happen where `c2` is an ordered comparison, a test of one bit, or arithmetic over the
results of comparisons, as Glean's `equal` is.

Of the other seven ways to nest two selects over two values, two are wrong as well where both
conditions are tests of masks, for integers and `f16`: `c2 ? a : (c1 ? b : a)` and its mirror image,
`c2 ? (c1 ? a : b) : a`. An earlier version of this page had them for right, as it was only tried
with a comparison inside. Deeper nests go wrong in more ways, as the driver first brings them to one
of these.

The fault is in the driver's compiler. The SPIR-V below is valid, it is wrong when it is handed to
the driver as it is, with nothing of Glean, naga or wgpu in between, and Mesa's `llvmpipe` runs the
same module right.

## What does not avoid it

The driver brings each of these to the same form before it goes wrong, and gets all of them wrong:

- one nested expression, or a `let` for each select;
- an `if` and `else` in place of either select, or of both;
- a blend by bits, `b ^ ((a ^ b) & mask)`, or by arithmetic, `b + (a - b) * i32(c2)`;
- the mask tested as `bool(m)`, `u32(m) > 0u`, `!(m == 0)`, `f32(m) != 0.0` or `(m < k) | (k < m)`.

Binding the mask's buffer `read_write` avoids only the form with a constant, and binding every
buffer so takes read-only away from the driver, which it leans on: MNIST's 2000 steps took 13.0 s
in place of 2.3 s.

## What avoids it

- One select of both conditions, `select(b, a, c1 | c2)`. This is what `Glean.Lower` emits, at no
  cost that the examples show. It is right for a pair, but of 500 random programs of nested selects
  18 were wrong with it.
- The inner select behind a zero that the driver cannot know, `(c1 ? a : b) | z`. This is what
  `Glean.Next` emits: `z` is the thread's place along an axis that no dispatch has threads along. Of
  10,000 random programs of nested selects none was wrong with it, in any of four types.
- For two selects as the arms of a third, a zero for each that the driver cannot tell to be the
  same. Behind one zero, `select(p | z, q | z, c)`, it moves the zero out, and is back where it was.
  Nor will `p ^ z` do in place of either, since two of them cancel.

## What Glean leaves

A kernel of `Glean.Lower` has one select where both pick the same local. The driver also finds two
values equal that are two locals in a kernel, as `y + 1` and `1 + y`, and two selects of those are
still wrong on it.

`emitGuarded` joins its conditions with `&` for a miscompilation on an NVIDIA device that was seen
earlier. Whether that is this bug was not checked.

## How to check a driver

The test `pickedByEither` in `tests/Main.lean` fails on a driver with the bug once the case for
`.select` is taken out of `emitExpr`, and passes on one without. Or run this module on five storage
buffers of 32-bit integers, `x`, `y`, `m`, `k` and `out`, and look at an element where `x < 1`:

```
; out[i] = (m[i] != k[i]) ? y[i] : ((x[i] < 1) ? y[i] : x[i])
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %gid %bx %by %bm %bk %bo
               OpExecutionMode %main LocalSize 64 1 1
               OpDecorate %gid BuiltIn GlobalInvocationId
               OpDecorate %arr ArrayStride 4
               OpDecorate %buf Block
               OpMemberDecorate %buf 0 Offset 0
               OpDecorate %bx DescriptorSet 0
               OpDecorate %bx Binding 0
               OpDecorate %by DescriptorSet 0
               OpDecorate %by Binding 1
               OpDecorate %bm DescriptorSet 0
               OpDecorate %bm Binding 2
               OpDecorate %bk DescriptorSet 0
               OpDecorate %bk Binding 3
               OpDecorate %bo DescriptorSet 0
               OpDecorate %bo Binding 4
       %void = OpTypeVoid
       %bool = OpTypeBool
        %int = OpTypeInt 32 1
       %uint = OpTypeInt 32 0
     %v3uint = OpTypeVector %uint 3
        %arr = OpTypeRuntimeArray %int
        %buf = OpTypeStruct %arr
    %ptr_buf = OpTypePointer StorageBuffer %buf
    %ptr_int = OpTypePointer StorageBuffer %int
    %ptr_gid = OpTypePointer Input %v3uint
         %bx = OpVariable %ptr_buf StorageBuffer
         %by = OpVariable %ptr_buf StorageBuffer
         %bm = OpVariable %ptr_buf StorageBuffer
         %bk = OpVariable %ptr_buf StorageBuffer
         %bo = OpVariable %ptr_buf StorageBuffer
        %gid = OpVariable %ptr_gid Input
      %int_0 = OpConstant %int 0
      %int_1 = OpConstant %int 1
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
       %gidv = OpLoad %v3uint %gid
          %i = OpCompositeExtract %uint %gidv 0
         %px = OpAccessChain %ptr_int %bx %int_0 %i
          %x = OpLoad %int %px
         %py = OpAccessChain %ptr_int %by %int_0 %i
          %y = OpLoad %int %py
         %pm = OpAccessChain %ptr_int %bm %int_0 %i
          %m = OpLoad %int %pm
         %pk = OpAccessChain %ptr_int %bk %int_0 %i
          %k = OpLoad %int %pk
         %c1 = OpSLessThan %bool %x %int_1
      %inner = OpSelect %int %c1 %y %x
         %c2 = OpINotEqual %bool %m %k
        %out = OpSelect %int %c2 %y %inner
         %po = OpAccessChain %ptr_int %bo %int_0 %i
               OpStore %po %out
               OpReturn
               OpFunctionEnd
```

`spirv-as --target-env vulkan1.2` assembles it. With `m = k = 0`, `x = -2` and `y = -3`, the right
result is `-3`, and the driver gives `-2`.
