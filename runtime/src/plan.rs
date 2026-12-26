use serde::Deserialize;

use crate::Error;

/// A program staged by Glean: WGSL kernels, the constants and buffers they bind, and the ops that
/// run them.
///
/// Every index is in range, and every loop of ops passes a condition: `Plan::from_json` rejects
/// a plan that refers to a missing constant, buffer, kernel or op, or that goes in a circle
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
    /// Go on from op `target`. The ops between are a thunk, named by the first, and not run yet.
    Defer { target: usize },
    /// Run `thunk` to its `resume`, unless it has run since it was last deferred.
    Demand { thunk: usize },
    /// End a thunk, and go on after the `demand` that it runs for.
    Resume,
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
            Op::Jump { target } | Op::Defer { target } | Op::Demand { thunk: target } => {
                *target <= plan.ops.len()
            }
            Op::JumpIfZero { cond, target } => resource_in_range(cond) && *target <= plan.ops.len(),
            Op::Resume => true,
        };
        if !plan.ops.iter().all(op_in_range)
            || !plan.inputs.iter().all(buffer_in_range)
            || !plan.outputs.iter().all(buffer_in_range)
        {
            return Err(Error::new(
                "plan: an index refers to a missing constant, buffer, kernel or op",
            ));
        }
        if plan.loops_unconditionally() {
            return Err(Error::new("plan: a loop of ops passes no condition"));
        }
        Ok(plan)
    }

    /// The ops that op `index` can go on to without a condition, whatever thunks have run. Where a
    /// `resume` goes is after a `demand`, which goes there too.
    fn successors(&self, index: usize) -> Vec<usize> {
        match &self.ops[index] {
            Op::Jump { target } | Op::Defer { target } => vec![*target],
            Op::Demand { thunk } => vec![*thunk, index + 1],
            Op::JumpIfZero { .. } | Op::Resume => vec![],
            Op::Dispatch { .. } | Op::Copy { .. } => vec![index + 1],
        }
    }

    /// Whether some op can come back to itself without a condition: whether any are left once each
    /// that no other goes on to is taken away, over and over.
    fn loops_unconditionally(&self) -> bool {
        let mut predecessors = vec![0; self.ops.len() + 1];
        for index in 0..self.ops.len() {
            for next in self.successors(index) {
                predecessors[next] += 1;
            }
        }
        let mut first: Vec<usize> = (0..self.ops.len())
            .filter(|&index| predecessors[index] == 0)
            .collect();
        let mut taken = 0;
        while let Some(index) = first.pop() {
            taken += 1;
            for next in self.successors(index) {
                predecessors[next] -= 1;
                if predecessors[next] == 0 && next < self.ops.len() {
                    first.push(next);
                }
            }
        }
        taken < self.ops.len()
    }
}
