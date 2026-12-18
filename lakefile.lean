import Lake
open Lake DSL

package glean where
  leanOptions := #[⟨`autoImplicit, false⟩]
  -- What Rust's standard library needs from a program that links it statically.
  moreLinkArgs := #["-ldl", "-lgcc_s", "-lutil", "-lrt", "-lpthread", "-lm"]

require floatlib from git
  "https://github.com/lean-dojo/FloatLib.git" @ "v4.5.0"

/-- The Rust runtime in `runtime/`, with the Lean shim its build script compiles in. -/
extern_lib libglean_runtime pkg := Job.async do
  let crate := pkg.dir / "runtime"
  proc {
    cmd := "cargo"
    args := #["build", "--release", "--features", "lean", "--manifest-path",
      (crate / "Cargo.toml").toString]
    env := #[("LEAN_INCLUDE_DIR", some (← getLeanIncludeDir).toString)]
  }
  let lib := pkg.staticLibDir / nameToStaticLib "glean_runtime"
  IO.FS.createDirAll pkg.staticLibDir
  IO.FS.writeBinFile lib (← IO.FS.readBinFile (crate / "target" / "release" / "libglean.a"))
  setTrace (← computeTrace lib)
  return lib

@[default_target]
lean_lib Glean where
  srcDir := "src"
  globs := #[.submodules `Glean]

lean_exe mnist where
  srcDir := "examples"
  root := `Mnist

@[test_driver]
lean_exe tests where
  srcDir := "tests"
  root := `Main

/-- Generate `compile_flags.txt` for clangd on the runtime's Lean shim. -/
script compile_flags do
  let lean ← getLeanInstall
  let flags := #[s!"-I{lean.includeDir}", "-Wall", "-Wextra"]
  IO.FS.writeFile "compile_flags.txt" (String.intercalate "\n" flags.toList ++ "\n")
  IO.println "Wrote compile_flags.txt"
  return 0
