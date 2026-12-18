// With the `lean` feature, compile the Lean shim into this crate's static library, so Lake links
// one archive. Lake passes Lean's include directory in `LEAN_INCLUDE_DIR`; outside Lake, ask `lean`.
fn main() {
    #[cfg(feature = "lean")]
    {
        println!("cargo:rerun-if-changed=src/lean_shim.c");
        println!("cargo:rerun-if-env-changed=LEAN_INCLUDE_DIR");
        let include = std::env::var("LEAN_INCLUDE_DIR").unwrap_or_else(|_| {
            let prefix = std::process::Command::new("lean")
                .arg("--print-prefix")
                .output()
                .expect("LEAN_INCLUDE_DIR is unset and `lean` is not on PATH");
            format!("{}/include", String::from_utf8_lossy(&prefix.stdout).trim())
        });
        cc::Build::new()
            .file("src/lean_shim.c")
            .include(include)
            .compile("glean_lean_shim");
    }
}
