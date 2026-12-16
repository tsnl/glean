#!/usr/bin/env sh
# Download and unpack MNIST into data/mnist (or the directory given).
set -eu
dir="${1:-data/mnist}"
base=https://ossci-datasets.s3.amazonaws.com/mnist
mkdir -p "$dir"
for name in train-images-idx3-ubyte train-labels-idx1-ubyte \
            t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  [ -f "$dir/$name" ] || curl -fsSL "$base/$name.gz" | gunzip > "$dir/$name"
done
