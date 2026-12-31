# Two bugs in NVIDIA's driver around loops

NVIDIA's Vulkan driver 595.104.02 (seen on an RTX 5090 under Linux, in December 2026) compiles two
kinds of loops wrongly that end with a `break`. `Glean.Lower.Elements` circumvents both, and they are
the only reason for what it does there. Mesa's `llvmpipe` runs all shaders below right.

## Arrays of arrays

A thread remembers the states of a loop. If a state is an array, that could be an array of arrays,
but the driver reads the wrong element of it. This gives 0.0, and has to give what `read0[0]` is:

```wgsl
@group(0) @binding(0) var<storage, read_write> b0: array<u32>;
@group(0) @binding(1) var<storage, read> read0: array<u32>;
var<private> a: array<array<f32, 1>, 3>;
@compute @workgroup_size(1)
fn main() {
  let x = bitcast<f32>(read0[0u]);
  var n = 1i;
  var t = 0i;
  for (var k = 0i; k < 2i; k = k + 1i) {
    var v: array<f32, 1>; v[0] = x;
    if (k + n < k * 2i) { break; }
    a[k] = v;
    var m = 0i;
    for (var i = 0i; i < n + 1i; i = i + 1i) { m = m + i; }
    n = m;
    t = k + 1i;
  }
  b0[0] = bitcast<u32>(a[t - 1i][0]);
}
```

So Glean has one flat array, with an address for each number. With inner arrays of 1, 2, 3, 4 and 8
numbers, loops of 2, 3 and 5 turns, and an `n` that starts at 1 and at 3, arrays of arrays were
wrong in 10 of 30 cases, and flat ones in none.

- Inner arrays of 1 are wrong in all six cases, of 2 to 4 only where a loop has enough turns.
- It is the same if the inner array is copied number by number, if the array is a `var` of the
  function, if there is a check around the read, or if another condition on `n` ends the loop.
- It goes away without the `break`, or with one that only `k` decides, without the loop inside, and
  if the place that is read is a constant.

## A store after a loop

If a turn starts by storing the state that it has, the last state has to be stored after the loop.
But that store can change the state before the last one, too. This gives a fourth of what `read0[0]`
is, and has to give half of it:

```wgsl
@group(0) @binding(0) var<storage, read_write> b0: array<u32>;
@group(0) @binding(1) var<storage, read> read0: array<u32>;
var<private> a: array<f32, 3>;
@compute @workgroup_size(1)
fn main() {
  var s = bitcast<f32>(read0[0u]);
  var t = 0i;
  for (var k = 0i; k < 2i; k = k + 1i) {
    if (select(0i, 1i, i32(read0[0u] >> 29u) + 1i < (k * 2i)) != 0i) { break; }
    a[k] = s;
    s = 0.5 * s;
    t = k + 1i;
  }
  a[t] = s;
  b0[0] = bitcast<u32>(select(0.0, a[u32(t - 1i)], u32(t - 1i) <= u32(t)));
}
```

So in Glean each turn stores the state that it makes, and the first one is stored before the loop.
Then there is nothing to store after it. Of 1,260 random programs that are mostly loops, 3 were
wrong with the store after the loop. Without it none is, of the same ones and of 14,400 others. A
loop of at most one turn shows it best: of 672 small programs that read a state before the last, 68
were wrong, all of them with such a loop. Without the store after the loop none is.

What does not help is to hide from the compiler how many turns there can be, as in `k < (2i | zero)`
with a `zero` that it does not know. That makes this shader right, but others of its kind are still
wrong. How the check around the read is written makes no difference.

## How to check a driver

`checkDriver` in `tests/Programs.lean` has a program for each. On a driver with the bugs, the first
fails once `newMemory` declares an array of arrays, and the second once a loop stores its last state
after it. Both pass on a driver without them.
