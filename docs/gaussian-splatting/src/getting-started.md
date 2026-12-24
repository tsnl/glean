# Getting started

Everything here runs from the root of the repository, inside `nix-shell`, which provides the
tools. Training needs a GPU.

## The photographs

The book uses photographs of a truck, from the archive that the authors of Gaussian splatting
published. It is about 650 MB:

```sh
mkdir -p data
curl -fL -o data/tandt_db.zip \
  https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip data/tandt_db.zip 'tandt/truck/*' -d data
```

That leaves 251 photographs in `data/tandt/truck/images`, and what COLMAP worked out about them
in `data/tandt/truck/sparse`. The archive can be deleted.

The photographs are JPEG files of 979 by 546 pixels. The program reads PPM files of 256 by 144:
small, so that training is quick, and uncompressed, so that Lean can read them without a decoder.
ImageMagick writes one next to each photograph:

```sh
mogrify -format ppm -resize '256x144!' data/tandt/truck/images/*.jpg
```

## Training

```sh
lake build splat
.lake/build/bin/splat
```

This trains for 3000 steps, prints its progress, and writes the pictures in this book to `out/`.
A first argument sets another number of steps, and a second another directory. On an NVIDIA RTX
5090 the 3000 steps take 40 seconds, and the model reaches a PSNR of 22.6 dB on the views it was
not trained on. The last chapters explain what that means.

## The code

Every block of Lean in this book is included from the program that made these pictures:
`examples/Splat.lean`, and the modules under `examples/Splat/`. Most chapters cover one module.
