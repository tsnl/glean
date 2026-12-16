{ pkgs ? import <nixpkgs> { } }:

let
  pinned = pkgs.lib.removePrefix "leanprover/lean4:v" (pkgs.lib.fileContents ./lean-toolchain);
in
assert pkgs.lib.assertMsg (pkgs.lean4.version == pinned)
  "nixpkgs has Lean ${pkgs.lean4.version}, but lean-toolchain pins ${pinned}";
pkgs.mkShell {
  packages = [ pkgs.lean4 ];
}
