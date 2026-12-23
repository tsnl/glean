use serde::Deserialize;

use crate::Error;

/// A program staged by Glean: WGSL kernels, the constants and buffers they bind, and the ops that
/// run them.
///
/// Every index is in range, and every loop of jumps passes a condition: `Plan::from_json` rejects
/// a plan that refers to a missing constant, buffer, kernel or op, or that jumps in a circle
/// unconditionally.
#[derive(Debug, Deserialize)]
pub struct Plan {
    /// The contents of each literal, uploaded once with the kernels. Nothing writes one.
    pub constants: Vec<Vec<u8>>,
    pub buffers: Vec<BufferPlan>,
    pub kernels: Vec<String>,
    /// What to do, in order from the first, until one runs off the last.
    pub ops: Vec<Op>,
    /// The buffer that holds each input, in the order the program's caller supplies them. A run
    /// may overwrite one, so the caller writes every input before each run.
    pub inputs: Vec<usize>,
    /// The buffer that holds each output, in the order the program's caller reads them.
    pub outputs: Vec<usize>,
}

#[derive(Debug, Deserialize)]
pub struct BufferPlan {
    /// A multiple of 4, as WebGPU requires of storage bindings and copies.
    pub size: u64,
}

/// What an op reads or writes: a buffer, or a constant, which nothing writes.
#[derive(Debug, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum Resource {
    Buffer { id: usize },
    Constant { id: usize },
}

/// What a kernel binds: a resource it reads, or a buffer it writes.
#[derive(Debug, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum Attachment {
    Read { resource: Resource },
    Write { buffer: usize },
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Op {
    /// Run `kernel` with each of `attachments` bound to group 0 at the binding of its index.
    Dispatch {
        kernel: usize,
        attachments: Vec<Attachment>,
        workgroups: Workgroups,
    },
    /// Copy as many bytes of `src` as buffer `dst` has, which `src` has at least.
    Copy { src: Resource, dst: usize },
    /// Go on from op `target`.
    Jump { target: usize },
    /// Go on from op `target` if the first 4 bytes of `cond`, a 32-bit integer, are zero.
    JumpIfZero { cond: Resource, target: usize },
}

#[derive(Debug, Deserialize)]
pub struct Workgroups {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl Op {
    /// The buffers the op uses, each with whether it writes it. A jump's condition is not one,
    /// since the caller reads it.
    pub(crate) fn uses(&self) -> Vec<(usize, bool)> {
        let read = |resource: &Resource| match resource {
            Resource::Buffer { id } => Some((*id, false)),
            Resource::Constant { .. } => None,
        };
        match self {
            Op::Dispatch { attachments, .. } => attachments
                .iter()
                .filter_map(|attachment| match attachment {
                    Attachment::Read { resource } => read(resource),
                    Attachment::Write { buffer } => Some((*buffer, true)),
                })
                .collect(),
            Op::Copy { src, dst } => read(src).into_iter().chain([(*dst, true)]).collect(),
            Op::Jump { .. } | Op::JumpIfZero { .. } => vec![],
        }
    }
}

impl Plan {
    pub fn from_json(json: &str) -> Result<Plan, Error> {
        let plan: Plan =
            serde_json::from_str(json).map_err(|e| Error::new(format!("plan: {e}")))?;
        let buffer_in_range = |id: &usize| *id < plan.buffers.len();
        let resource_in_range = |resource: &Resource| match resource {
            Resource::Buffer { id } => buffer_in_range(id),
            Resource::Constant { id } => *id < plan.constants.len(),
        };
        let attachment_in_range = |attachment: &Attachment| match attachment {
            Attachment::Read { resource } => resource_in_range(resource),
            Attachment::Write { buffer } => buffer_in_range(buffer),
        };
        let op_in_range = |op: &Op| match op {
            Op::Dispatch {
                kernel,
                attachments,
                ..
            } => *kernel < plan.kernels.len() && attachments.iter().all(attachment_in_range),
            Op::Copy { src, dst } => resource_in_range(src) && buffer_in_range(dst),
            Op::Jump { target } => *target <= plan.ops.len(),
            Op::JumpIfZero { cond, target, .. } => {
                resource_in_range(cond) && *target <= plan.ops.len()
            }
        };
        if !plan.ops.iter().all(op_in_range)
            || !plan.inputs.iter().all(buffer_in_range)
            || !plan.outputs.iter().all(buffer_in_range)
        {
            return Err(Error::new(
                "plan: an index refers to a missing constant, buffer, kernel or op",
            ));
        }
        if (0..plan.ops.len()).any(|start| plan.run_from(start).is_none()) {
            return Err(Error::new("plan: a loop of jumps passes no condition"));
        }
        Ok(plan)
    }

    /// The dispatches and copies from op `start` on to a condition or the end of the plan, and the
    /// op that stops them, which is past the last at the end. None if they never stop.
    pub(crate) fn run_from(&self, start: usize) -> Option<(Vec<usize>, usize)> {
        let mut ops = Vec::new();
        let mut pc = start;
        for _ in 0..=self.ops.len() {
            match self.ops.get(pc) {
                None | Some(Op::JumpIfZero { .. }) => return Some((ops, pc)),
                Some(Op::Jump { target }) => pc = *target,
                Some(_) => {
                    ops.push(pc);
                    pc += 1;
                }
            }
        }
        None
    }
}
