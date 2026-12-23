{ pkgs ? import <nixpkgs> { } }:

pkgs.mkShell {
  packages = [
    pkgs.elan
    pkgs.cargo
    pkgs.rustc
    pkgs.mesa
    pkgs.mdbook
    pkgs.unzip
    pkgs.imagemagick
  ];
  # wgpu opens the Vulkan loader with `dlopen`; Mesa's `lavapipe` ICD lives in `pkgs.mesa`.
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ];
}
