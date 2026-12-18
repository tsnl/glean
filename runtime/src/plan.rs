use serde::Deserialize;

use crate::Error;

/// The plan version this runtime loads.
pub const PLAN_VERSION: u32 = 1;

/// A program staged by Glean: WGSL kernels and the buffers and dispatches that run them.
///
/// Every index is in range: `Plan::from_json` rejects a plan that refers to a missing buffer or
/// kernel.
#[derive(Debug, Deserialize)]
pub struct Plan {
    version: u32,
    pub buffers: Vec<BufferPlan>,
    pub kernels: Vec<String>,
    pub dispatches: Vec<Dispatch>,
    /// The buffer that holds each input, in the order the program's caller supplies them.
    pub inputs: Vec<usize>,
    /// The buffer that holds each output, in the order the program's caller reads them.
    pub outputs: Vec<usize>,
}

#[derive(Debug, Deserialize)]
pub struct BufferPlan {
    /// A multiple of 4, as WebGPU requires of storage bindings and copies.
    pub size: u64,
    /// Contents to upload once, for a buffer that holds a literal.
    #[serde(default, deserialize_with = "hex_bytes")]
    pub init: Option<Vec<u8>>,
}

#[derive(Debug, Deserialize)]
pub struct Dispatch {
    pub kernel: usize,
    /// The buffer at each `@binding` of group 0, in binding order.
    pub bindings: Vec<usize>,
    pub workgroups: [u32; 3],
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
        let dispatches_in_range = plan.dispatches.iter().all(|dispatch| {
            dispatch.kernel < plan.kernels.len() && dispatch.bindings.iter().all(buffer_in_range)
        });
        if !dispatches_in_range
            || !plan.inputs.iter().all(buffer_in_range)
            || !plan.outputs.iter().all(buffer_in_range)
        {
            return Err(Error::new(
                "plan: an index refers to a missing buffer or kernel",
            ));
        }
        Ok(plan)
    }
}

fn hex_bytes<'de, D: serde::Deserializer<'de>>(hex: D) -> Result<Option<Vec<u8>>, D::Error> {
    let nibble = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    String::deserialize(hex)?
        .as_bytes()
        .chunks(2)
        .map(|pair| match pair {
            [hi, lo] => Some(nibble(*hi)? << 4 | nibble(*lo)?),
            _ => None,
        })
        .collect::<Option<Vec<u8>>>()
        .map(Some)
        .ok_or_else(|| serde::de::Error::custom("buffer contents are not hex bytes"))
}
