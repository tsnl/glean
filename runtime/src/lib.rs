//! Loads programs staged by Glean and runs them on a wgpu device.
//!
//! A `Plan` is the data Glean exports: WGSL kernels, constants, buffers, and the ops that dispatch,
//! copy and jump. A `Program` compiles a plan's kernels for a device and uploads its constants,
//! and records its ops into a command encoder over a set of `Buffers`, which may include buffers
//! the application already owns. A
//! plan allocates nothing as it runs, however long it loops: every buffer is one of `Buffers`.
//! Natively, `Runtime` opens a device of its own for callers that have none, and
//! `include/glean.h` declares its C ABI, which Glean's Lean library calls.

#[cfg(not(target_arch = "wasm32"))]
mod ffi;
mod plan;
mod program;
#[cfg(not(target_arch = "wasm32"))]
mod session;

pub use plan::{Attachment, BufferPlan, Op, PLAN_VERSION, Plan, Resource, Workgroups};
pub use program::{Branch, Buffers, Program};
#[cfg(not(target_arch = "wasm32"))]
pub use session::{Runtime, Session};

#[derive(Debug, Clone)]
pub struct Error(String);

impl Error {
    pub fn new(message: impl Into<String>) -> Error {
        Error(message.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}
