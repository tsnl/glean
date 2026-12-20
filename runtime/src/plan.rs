use serde::Deserialize;

use crate::Error;

/// The plan version this runtime loads.
pub const PLAN_VERSION: u32 = 4;

/// A program staged by Glean: WGSL kernels, the constants and buffers they bind, and the ops that
/// run them.
///
/// Every index is in range, and every loop of jumps passes a condition: `Plan::from_json` rejects
/// a plan that refers to a missing constant, buffer, kernel or op, or that jumps in a circle
/// unconditionally.
#[derive(Debug, Deserialize)]
pub struct Plan {
    version: u32,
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

/// What an op reads: a buffer, or a constant.
#[derive(Debug, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum Resource {
    Buffer { id: usize },
    Constant { id: usize },
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Op {
    /// Run `kernel` into buffer `output`, at `@binding(0)` of group 0, reading `inputs` at the
    /// bindings after it, in order.
    Dispatch {
        kernel: usize,
        output: usize,
        inputs: Vec<Resource>,
        workgroups: Workgroups,
    },
    /// Copy all of `src` over buffer `dst`, which is as large.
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
        let resource_in_range = |resource: &Resource| match resource {
            Resource::Buffer { id } => buffer_in_range(id),
            Resource::Constant { id } => *id < plan.constants.len(),
        };
        let op_in_range = |op: &Op| match op {
            Op::Dispatch {
                kernel,
                output,
                inputs,
                ..
            } => {
                *kernel < plan.kernels.len()
                    && buffer_in_range(output)
                    && inputs.iter().all(resource_in_range)
            }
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
