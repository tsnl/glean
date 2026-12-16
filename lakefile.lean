import Lake
import Lean
open Lake DSL

private def findSharedLib (pkg libFile : String) : IO String := do
  let out ← IO.Process.output { cmd := "pkg-config", args := #["--variable=libdir", pkg] }
  if out.exitCode == 0 then
    let dir := out.stdout.trimAscii.toString
    if !dir.isEmpty then
      return s!"{dir}/{libFile}"
  return s!"-l{pkg}"

open Lean Elab Term in
elab "vulkan_link_args%" : term => do
  let vk ← liftM (findSharedLib "vulkan" "libvulkan.so")
  let sc ← liftM (findSharedLib "shaderc" "libshaderc_shared.so")
  let lits := #["-Wl,--allow-shlib-undefined", vk, sc].map Syntax.mkStrLit
  elabTerm (← `(#[$lits,*])) (some (mkApp (mkConst ``Array [Level.zero]) (mkConst ``String)))

package glean where
  leanOptions := #[⟨`autoImplicit, false⟩]
  moreLinkArgs := vulkan_link_args%

require floatlib from git
  "https://github.com/lean-dojo/FloatLib.git" @ "v4.5.0"

target vulkan_runtime.o pkg : System.FilePath := do
  let src ← inputTextFile <| pkg.dir / "src" / "Glean" / "Lower" / "VulkanRuntime.c"
  let oFile := pkg.buildDir / "c" / "VulkanRuntime.o"
  let weakArgs := #["-I", (← getLeanIncludeDir).toString]
  buildO oFile src weakArgs #["-fPIC", "-O2", "-Wall", "-Wextra"] "cc"

extern_lib libglean_vk pkg := do
  let obj ← vulkan_runtime.o.fetch
  let name := nameToStaticLib "glean_vk"
  buildStaticLib (pkg.staticLibDir / name) #[obj]

@[default_target]
lean_lib Glean where
  srcDir := "src"
  globs := #[.one `Glean, .submodules `Glean]

lean_exe mnist where
  srcDir := "examples"
  root := `Mnist

lean_lib FuseProof where
  srcDir := "tests"

@[test_driver]
lean_exe tests where
  srcDir := "tests"
  root := `Main

/-- Generate `compile_flags.txt` for clangd / C IDE support. -/
script compile_flags do
  let lean ← getLeanInstall
  let mut flags : Array String := #[s!"-I{lean.includeDir}", "-Wall", "-Wextra"]
  let out ← IO.Process.output {
    cmd := "pkg-config"
    args := #["--cflags-only-I", "vulkan", "shaderc"]
  }
  if out.exitCode == 0 then
    for tok in out.stdout.trimAscii.toString.splitOn " " do
      if !tok.isEmpty && !flags.contains tok then
        flags := flags.push tok
  IO.FS.writeFile "compile_flags.txt" (String.intercalate "\n" flags.toList ++ "\n")
  IO.println "Wrote compile_flags.txt"
  return 0
