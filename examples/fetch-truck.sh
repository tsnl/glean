#!/usr/bin/env sh
# Download the "truck" scene of Tanks and Temples (Knapitsch et al., 2017, CC BY 4.0), with the
# cameras and points that COLMAP found for the Gaussian splatting paper, into data/truck (or the
# directory given). Its photographs are made small and plain: PPM files of 256 by 144 pixels (or
# the size given), which the example reads without a decoder. Needs curl, unzip and ImageMagick.
set -eu
dir="${1:-data/truck}"
size="${2:-256x144}"
url=https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
archive="$dir/tandt_db.zip"
mkdir -p "$dir/images" "$dir/sparse/0"
if [ ! -f "$archive" ]; then
  curl -fL -o "$archive.part" "$url"
  mv "$archive.part" "$archive"
fi
unzip -q -o -j "$archive" 'tandt/truck/sparse/0/*.bin' -d "$dir/sparse/0"
unzip -q -o -j "$archive" 'tandt/truck/images/*' -d "$dir/jpg"
# ImageMagick 7 runs its tools as `magick mogrify`, and 6 has only `mogrify`.
mogrify=mogrify
if command -v magick > /dev/null; then mogrify="magick mogrify"; fi
$mogrify -path "$dir/images" -format ppm -resize "$size!" "$dir"/jpg/*.jpg
rm -r "$dir/jpg"
