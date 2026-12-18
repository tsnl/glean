use serde::Deserialize;

use crate::Error;

/// The plan version this runtime loads.
pub const PLAN_VERSION: u32 = 2;

/// A program staged by Glean: WGSL kernels, the buffers they bind and the ops that run them.
///
/// Every index is in range, and every loop of jumps passes a condition: `Plan::from_json` rejects
/// a plan that refers to a missing buffer, kernel or op, or that jumps in a circle
/// unconditionally.
#[derive(Debug, Deserialize)]
pub struct Plan {
    version: u32,
    pub buffers: Vec<BufferPlan>,
    pub kernels: Vec<String>,
    /// What to do, in order from the first, until one runs off the last.
    pub ops: Vec<Op>,
    /// The buffer that holds each input, in the order the program's caller supplies them. No op
    /// writes one.
    pub inputs: Vec<usize>,
    /// The buffer that holds each output, in the order the program's caller reads them.
    pub outputs: Vec<usize>,
}

#[derive(Debug, Deserialize)]
pub struct BufferPlan {
    /// A multiple of 4, as WebGPU requires of storage bindings and copies.
    pub size: u64,
    /// Contents to upload once, for a buffer that holds a literal. No op writes one.
    pub init: Option<Vec<u8>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Op {
    /// Run `kernel` over `bindings`, the buffer at each `@binding` of group 0 in binding order.
    Dispatch {
        kernel: usize,
        bindings: Vec<usize>,
        workgroups: Workgroups,
    },
    /// Copy all of buffer `src` over buffer `dst`, which is as large.
    Copy { src: usize, dst: usize },
    /// Go on from op `target`.
    Jump { target: usize },
    /// Go on from op `target` if the first 4 bytes of buffer `cond`, as a little-endian `u32`,
    /// have none of the bits of `mask`.
    JumpIfZero {
        cond: usize,
        mask: u32,
        target: usize,
    },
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
        if plan.version != PLAN_VERSION {
            return Err(Error::new(format!(
                "plan: version {} is not the supported version {PLAN_VERSION}",
                plan.version
            )));
        }
        let buffer_in_range = |id: &usize| *id < plan.buffers.len();
        let op_in_range = |op: &Op| match op {
            Op::Dispatch {
                kernel, bindings, ..
            } => *kernel < plan.kernels.len() && bindings.iter().all(buffer_in_range),
            Op::Copy { src, dst } => buffer_in_range(src) && buffer_in_range(dst),
            Op::Jump { target } => *target <= plan.ops.len(),
            Op::JumpIfZero { cond, target, .. } => {
                buffer_in_range(cond) && *target <= plan.ops.len()
            }
        };
        if !plan.ops.iter().all(op_in_range)
            || !plan.inputs.iter().all(buffer_in_range)
            || !plan.outputs.iter().all(buffer_in_range)
        {
            return Err(Error::new(
                "plan: an index refers to a missing buffer, kernel or op",
            ));
        }
        if (0..plan.ops.len()).any(|start| !plan.reaches_a_stop(start)) {
            return Err(Error::new("plan: a loop of jumps passes no condition"));
        }
        Ok(plan)
    }

    /// Whether the ops from `start` on come to a condition or to the end of the plan.
    fn reaches_a_stop(&self, start: usize) -> bool {
        let mut pc = start;
        for _ in 0..=self.ops.len() {
            match self.ops.get(pc) {
                None | Some(Op::JumpIfZero { .. }) => return true,
                Some(Op::Jump { target }) => pc = *target,
                Some(_) => pc += 1,
            }
        }
        false
    }
}
