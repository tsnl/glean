# A scene to photograph

Gaussian splatting learns a scene from photographs of it, taken from places we know. With a
real camera, working out where each photograph was taken from is a job for a separate tool, and
it brings data to download and formats to parse.

We skip all of that and make our own scene: six spheres, some of them striped, in front of a
white background. A small ray tracer, written in ordinary Lean, photographs them. It lives in
`examples/Splat/Scene.lean`, it runs on the CPU, and it has nothing to do with Glean. The
splatting code never sees a sphere. It only sees what a real capture would give it: pictures,
and where the camera was for each.

## Cameras

Every camera in our scene has the same lens:

```lean
{{#include ../../../examples/Splat/Scene.lean:lens}}
```

The focal length is in pixels. A point that is 1 unit to the side of where the camera looks, and
`d` units ahead of it, lands `focal / d` pixels from the middle of the image. Ours is 128 by 128
pixels with a focal length of 180.

A camera also has a pose: where it is and which way it faces.

```lean
{{#include ../../../examples/Splat/Scene.lean:pose}}
```

`Pose.spiral` puts cameras on a sphere around the scene, winding from below it to above it. Each
camera is a little higher than the last and 137.5° further around (2.4 radians, the golden
angle), which spreads them evenly. We take 32 cameras to train on, and 8 more to test on. The 8
come from the same spiral started at another angle, so they sit between the training cameras and
see the scene from places training never did.

## Photographs

A photograph is `width × height × 3` numbers between 0 and 1: the red, green and blue of each
pixel, row by row from the top.

```lean
{{#include ../../../examples/Splat/Scene.lean:photograph}}
```

For each pixel, `photograph` sends nine rays through it and averages what they see. `trace`
finds the first sphere along a ray and shades it as a light from above would. A ray that hits
nothing sees the background, which is white: `background` is 1. The renderer we build will need
that number too.

Here are six of the 32 training photographs:

![Six photographs of colored spheres from different sides](images/photographs.png)

That is the whole dataset. From here on, the spheres are gone, and the job is to rebuild them
from these pictures.
