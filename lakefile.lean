import Lake
open Lake DSL

package glean where
  leanOptions := #[⟨`autoImplicit, false⟩]
  -- What Rust's standard library needs from a program that links it statically.
  moreLinkArgs := #["-ldl", "-lgcc_s", "-lutil", "-lrt", "-lpthread", "-lm"]

require floatlib from git
  "https://github.com/lean-dojo/FloatLib.git" @ "v4.5.0"

/-- `Glean.Lower.WebGPU`'s `@[extern]` entry points, over the runtime's C ABI. -/
extern_lib libglean_webgpu_shim pkg := do
  let src ← inputTextFile <| pkg.dir / "src" / "Glean" / "Lower" / "WebGPUShim.c"
  let runtimeInclude := pkg.dir / "runtime" / "include"
  let weakArgs := #["-I", (← getLeanIncludeDir).toString, "-I", runtimeInclude.toString]
  let obj ← buildO (pkg.buildDir / "c" / "WebGPUShim.o") src weakArgs
    #["-fPIC", "-O2", "-Wall", "-Wextra"]
    (extraDepTrace := computeTrace (runtimeInclude / "glean.h"))
  buildStaticLib (pkg.staticLibDir / nameToStaticLib "glean_webgpu_shim") #[obj]

/-- The Rust runtime in `runtime/`. -/
extern_lib libglean_runtime pkg := Job.async do
  let cargoDir := pkg.buildDir / "runtime"
  proc (quiet := true) {
    cmd := "cargo"
    args := #["build", "--release",
      "--manifest-path", (pkg.dir / "runtime" / "Cargo.toml").toString,
      "--target-dir", cargoDir.toString]
  }
  let lib := cargoDir / "release" / nameToStaticLib "glean"
  setTrace (← computeTrace lib)
  return lib

@[default_target]
lean_lib Glean where
  srcDir := "src"
  globs := #[.submodules `Glean]

lean_exe mnist where
  srcDir := "examples"
  root := `Mnist

lean_lib Splat where
  srcDir := "examples"
  globs := #[.submodules `Splat]

lean_exe splat where
  srcDir := "examples"
  root := `Splat

@[test_driver]
lean_exe tests where
  srcDir := "tests"
  root := `Main

/-- Generate `compile_flags.txt` for clangd on `WebGPUShim.c`. -/
script compile_flags do
  let lean ← getLeanInstall
  let flags := #[s!"-I{lean.includeDir}", "-Iruntime/include", "-Wall", "-Wextra"]
  IO.FS.writeFile "compile_flags.txt" (String.intercalate "\n" flags.toList ++ "\n")
  IO.println "Wrote compile_flags.txt"
  return 0
