# Photographs and cameras

Gaussian splatting learns a scene from photographs of it. It also needs to know where each
photograph was taken from, and a camera does not record that. A separate tool works it out,
and the usual one is [COLMAP](https://colmap.github.io). COLMAP finds points that several
photographs show, and solves for the cameras and the points together: the arrangement in which
each camera sees each point as close as can be to where its photograph shows it.

We do not run COLMAP. We download a set of photographs that has been through it already: the
*truck* of the [Tanks and Temples](https://www.tanksandtemples.org) benchmark, with the cameras
and points that the authors of Gaussian splatting published for it.

![Four photographs of a truck parked in a square, from different sides](images/photographs.png)

The photographs are by Arno Knapitsch, Jaesik Park, Qian-Yi Zhou and Vladlen Koltun, from
[*Tanks and Temples: Benchmarking Large-Scale Scene
Reconstruction*](https://www.tanksandtemples.org) (2017). Its
[licence page](https://www.tanksandtemples.org/license/) publishes them under the
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) licence. Here
they are made much smaller. Every picture of the truck in this book is made from them, and is
under the same licence.

## Fetching it

```sh
examples/fetch-truck.sh
```

This downloads an archive of about 650 MB into `data/truck`, and takes the truck out of it: 251
photographs of 979 by 546 pixels, and three files from COLMAP. It then makes every photograph
256 pixels wide and 144 high, and stores it as a PPM file, which is a short header followed by
one byte for each red, green and blue. Lean can read that without a decoder. The archive stays
in `data/truck`, so that running the script again does not download it again. It can be
deleted.

The photographs are small so that training is quick. The program is told their size:

```lean
{{#include ../../../examples/Splat/Project.lean:frame}}
```

## What a camera is

```lean
{{#include ../../../examples/Splat/Project.lean:camera}}
```

A camera does two things to a point of the world.

First it changes coordinates, from the world's to its own: x to its right, y down, z the way
it looks. That is a rotation and a translation. COLMAP gives both for each photograph, with the
rotation as a quaternion.

Then it flattens. A point at `(x, y, z)` in the camera's coordinates lands on the image at

```text
pixel x = focalX · x / z + centreX
pixel y = focalY · y / z + centreY
```

Things twice as far look half as big. The focal length says how many pixels wide something
looks that is as wide as it is far. The centre is the pixel that the camera looks straight at,
close to the middle of the image. COLMAP gives these four numbers too. A camera with only these
is called a *pinhole* camera: it keeps straight lines straight.

![A camera, its image, and a point ahead of it and to one side](images/perspective.svg)

The picture looks down on a camera from above. The image sits `focal` ahead of it. A point that
is `z` ahead and `x` to the side is seen along the blue line, which crosses the image
`focal · x / z` from its centre: the small triangle and the large one have the same shape.

## What COLMAP wrote

Each of COLMAP's three files is a count followed by that many records.

- `cameras.bin` has one record for each kind of camera: how large its images are, its focal
  lengths, and its centre. The truck was photographed with one camera, so it has one record.
- `images.bin` has one record for each photograph: its file name, its rotation and translation,
  and which kind of camera took it.
- `points3D.bin` has one record for each point that COLMAP found: where it is, and its color.
  There are 136,029 of them.

Reading them is ordinary Lean, about a hundred lines at the top of `examples/Splat/Colmap.lean`,
and has nothing to do with Glean. What comes out is a capture:

```lean
{{#include ../../../examples/Splat/Colmap.lean:point}}
```

```lean
{{#include ../../../examples/Splat/Colmap.lean:capture}}
```

A photograph keeps the bytes of its file. Training looks at one photograph in each step, and
turns that one into numbers between 0 and 1:

```lean
{{#include ../../../examples/Splat/Colmap.lean:photographShot}}
```

A `Shot` is what the device is handed: a camera, and its photograph as a table of
`height × width × 3` numbers. The [training](training.md) chapter defines it.

## Moving and scaling the scene

COLMAP cannot know how large the truck is, or which way is up. Its coordinates are its own, and
one unit is whatever length made the numbers work out. Later chapters have
numbers that are lengths: how small a Gaussian starts, how far a step of training moves it.
Those should mean the same for any capture. So loading a capture moves and scales it: the
cameras end up around the origin, with the farthest of them 1 away.

```lean
{{#include ../../../examples/Splat/Colmap.lean:load}}
```

A camera is at the point that it sees at `(0, 0, 0)`. With rotation `R` and translation `t`,
that is the point `p` with `R p + t = 0`:

```lean
{{#include ../../../examples/Splat/Colmap.lean:eye}}
```

`turned` rotates a vector by a quaternion. Rotating the world's three axes gives the three
columns of the rotation matrix.

Moving the scene by `origin` and scaling it by `scale` leaves every rotation as it was, and
changes only the translations:

```lean
{{#include ../../../examples/Splat/Colmap.lean:poseCamera}}
```

The last two lines deal with our small photographs. COLMAP saw the truck at 1957 by 1091
pixels, twice the size of the photographs in the archive, and its focal lengths and centre
count those pixels. Ours are 256 by 144, so each number is scaled by how much smaller the image
is along its axis.

## Holding some back

We do not train on every photograph:

```lean
{{#include ../../../examples/Splat.lean:held}}
```

Every eighth photograph is held back, which is the convention the paper follows. That leaves
219 to train on and 32 that training never sees. The [evaluation](evaluation.md) chapter draws
those 32 views and compares them with the photographs. COLMAP did see them: it found its
cameras and points from all 251 photographs, as it did for the paper's own scores.

From here on, the job is to rebuild the square and the truck from 219 small pictures.
