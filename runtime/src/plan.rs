use serde::Deserialize;

use crate::Error;

/// A program staged by Glean: WGSL kernels, the buffers they bind, and the dispatches that run them.
///
/// Every index is in range: `Plan::from_json` rejects a plan that refers to a missing buffer or
/// kernel.
#[derive(Debug, Deserialize)]
pub struct Plan {
    /// The bytes of each buffer: a multiple of 4, as WebGPU requires of storage bindings and copies.
    pub buffers: Vec<u64>,
    pub kernels: Vec<String>,
    /// What to run, in order.
    pub dispatches: Vec<Dispatch>,
    /// The buffer that holds each input, in the order the program's caller supplies them. A run
    /// may overwrite one, so the caller writes every input before each run.
    pub inputs: Vec<usize>,
    /// The buffer that holds each output, in the order the program's caller reads them.
    pub outputs: Vec<usize>,
}

/// One run of `kernel`, with each of `attachments` bound to group 0 at the binding of its index.
#[derive(Debug, Deserialize)]
pub struct Dispatch {
    pub kernel: usize,
    pub attachments: Vec<Attachment>,
    pub workgroups: Workgroups,
}

/// What a kernel binds: a buffer that it reads, or one that it writes.
#[derive(Debug, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum Attachment {
    Read { buffer: usize },
    Write { buffer: usize },
}

impl Attachment {
    pub fn buffer(self) -> usize {
        match self {
            Attachment::Read { buffer } | Attachment::Write { buffer } => buffer,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct Workgroups {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl Plan {
    pub fn from_json(json: &str) -> Result<Plan, Error> {
        let plan: Plan =
            serde_json::from_str(json).map_err(|e| Error::new(format!("plan: {e}")))?;
        let has_buffer = |id: &usize| *id < plan.buffers.len();
        let in_range = |dispatch: &Dispatch| {
            dispatch.kernel < plan.kernels.len()
                && (dispatch.attachments.iter()).all(|attachment| has_buffer(&attachment.buffer()))
        };
        if plan.dispatches.iter().all(in_range)
            && plan.inputs.iter().all(has_buffer)
            && plan.outputs.iter().all(has_buffer)
        {
            Ok(plan)
        } else {
            Err(Error::new(
                "plan: an index refers to a missing buffer or kernel",
            ))
        }
    }
}
