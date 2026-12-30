# Appendix: the Glean operations we used

These are the pieces that the book's code is made of, each with the module it comes from. `grad`
differentiates through every one that has a slope to pass back. Whole numbers, such as those that
`argsort` gives, have none.

## Arrays and lists

| | What it is | Module |
|---|---|---|
| `for i => e` | the array that has `e` at each place `i` | `Glean.Next.Value` |
| `x[i]`, `x[i, j]` | an element of `x`, or 0 where there is none | `Glean.Next.Value` |
| `x.map f` | the array or the list of `f` of each element | `Glean.Next.Value` |
| `slice x first count` | the list of `count` elements of `x`, from `first` on | `Glean.Next.Value` |
| `sum x` | all elements of `x`, added up | `Glean.Next.Value` |
| `oneHot i e` | the array that has `e` at `i`, and 0 elsewhere | `Glean.Next.Value` |
| `fold f x` | all elements of `x` as one, in order, by `f` | `Glean.Next.Value` |
| `sumsBefore x` | for each element, the sum of those before it | `Glean.Next.Std.Lists` |
| `argsort bits keys` | the order that sorts `keys`: the place of the least, then of the next | `Glean.Next.Std.Lists` |
| `Rows.of room holds` | for each of many, the list of the numbers for which `holds` is 1 | `Glean.Next.Std.Lists` |

## Numbers

| | What it is | Module |
|---|---|---|
| `+`, `-`, `*`, `/`, `%` | arithmetic; `%` is for whole numbers | `Glean.Next.Numbers` |
| `exp x`, `log x`, `sqrt x`, `abs x` | the exponential, the logarithm, the square root, the size | `Glean.Next.Numbers` |
| `lt a b` | 1 where `a < b`, and 0 elsewhere | `Glean.Next.Numbers` |
| `maximum a b`, `minimum a b` | the greater, or the lesser, of the two | `Glean.Next.Numbers` |
| `choose mask x y` | `x` where `mask` is not 0, and `y` where it is, for values of any type | `Glean.Next.Value` |
| `cast dtype x`, `bitcast dtype x` | the same value as another type of number, or the same bits | `Glean.Next.Numbers` |
| `Vec3` | three numbers by axis, with their arithmetic, `dot` and `cross` | `Glean.Next.Std.Vec3` |

## Images and training

| | What it is | Module |
|---|---|---|
| `blur weights image` | each pixel blended with its neighbours, along both axes | `Glean.Next.Std.Image` |
| `ssim a b` | the structural similarity of two images | `Glean.Next.Std.Image` |
| `grad f x` | the slope of `f x`, one number, along every number of `x` | `Glean.Next.Grad` |
| `Adam.step` | a step of the Adam optimizer, with a rate for each number | `Glean.Next.Std.Train` |
| `device.compileNext f` | `f` as a compiled program, to call with buffers | `Glean.Next.Compile` |
| `device.put x`, `x.get` | a value of the host on the GPU, and back | `Glean.Next.Compile` |

## How the running sums and the sort work

They are written in Glean itself, out of the smaller pieces above.

`sumsBefore` takes the elements in parts of 16. It sums each part, takes the running sums of these
sums the same way, and then each element adds up those before it in its own part. For `n` elements
that is about `log₁₆ n` rounds, in each of which every element works by itself, so it suits a GPU.

`argsort` is a radix sort. It sorts by the lowest 8 bits of the keys, then by the next 8, and so
on, in four passes. Each pass must keep the order of equal digits from the pass before. It counts
how often each digit comes up in each block of the keys, and the running sums of those counts say
where every key goes. `oneHot` puts it there.

Both are in `src/Glean/Next/Std/Lists.lean`, in about 60 lines.
