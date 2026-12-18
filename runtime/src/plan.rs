use serde::Deserialize;

use crate::Error;

/// The plan version this runtime loads.
pub const PLAN_VERSION: u32 = 1;

/// A program staged by Glean: WGSL kernels and the buffers and dispatches that run them.
///
/// Every index is in range: `Plan::from_json` rejects a plan that refers to a missing buffer or
/// kernel.
#[derive(Debug)]
pub struct Plan {
    pub features: Vec<Feature>,
    pub buffers: Vec<BufferPlan>,
    pub kernels: Vec<String>,
    pub dispatches: Vec<Dispatch>,
    /// The buffer that holds each input, in the order the program's caller supplies them.
    pub inputs: Vec<usize>,
    /// The buffer that holds each output, in the order the program's caller reads them.
    pub outputs: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feature {
    ShaderF16,
}

impl Feature {
    pub fn wgpu(self) -> wgpu::Features {
        match self {
            Feature::ShaderF16 => wgpu::Features::SHADER_F16,
        }
    }
}

#[derive(Debug)]
pub struct BufferPlan {
    /// A multiple of 4, as WebGPU requires of storage bindings and copies.
    pub size: u64,
    /// Contents to upload once, for a buffer that holds a literal.
    pub init: Option<Vec<u8>>,
}

#[derive(Debug, Deserialize)]
pub struct Dispatch {
    pub kernel: usize,
    /// The buffer at each `@binding` of group 0, in binding order.
    pub bindings: Vec<usize>,
    pub workgroups: [u32; 3],
}

#[derive(Deserialize)]
struct RawPlan {
    version: u32,
    features: Vec<String>,
    buffers: Vec<RawBuffer>,
    kernels: Vec<String>,
    dispatches: Vec<Dispatch>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
}

#[derive(Deserialize)]
struct RawBuffer {
    size: u64,
    #[serde(default)]
    init: Option<String>,
}

impl Plan {
    pub fn from_json(json: &str) -> Result<Plan, Error> {
        let raw: RawPlan =
            serde_json::from_str(json).map_err(|e| Error::new(format!("plan: {e}")))?;
        if raw.version != PLAN_VERSION {
            return Err(Error::new(format!(
                "plan: version {} is not the supported version {PLAN_VERSION}",
                raw.version
            )));
        }
        let features = raw
            .features
            .iter()
            .map(|name| parse_feature(name))
            .collect::<Result<_, _>>()?;
        let buffers = raw
            .buffers
            .into_iter()
            .map(parse_buffer)
            .collect::<Result<Vec<_>, _>>()?;
        let buffer_in_range = |id: &usize| *id < buffers.len();
        let dispatches_in_range = raw.dispatches.iter().all(|dispatch| {
            dispatch.kernel < raw.kernels.len() && dispatch.bindings.iter().all(buffer_in_range)
        });
        if !dispatches_in_range
            || !raw.inputs.iter().all(buffer_in_range)
            || !raw.outputs.iter().all(buffer_in_range)
        {
            return Err(Error::new(
                "plan: an index refers to a missing buffer or kernel",
            ));
        }
        Ok(Plan {
            features,
            buffers,
            kernels: raw.kernels,
            dispatches: raw.dispatches,
            inputs: raw.inputs,
            outputs: raw.outputs,
        })
    }

    /// The most storage buffers any one kernel binds.
    pub fn widest_binding(&self) -> usize {
        self.dispatches
            .iter()
            .map(|dispatch| dispatch.bindings.len())
            .max()
            .unwrap_or(0)
    }
}

fn parse_feature(name: &str) -> Result<Feature, Error> {
    match name {
        "shader-f16" => Ok(Feature::ShaderF16),
        _ => Err(Error::new(format!("plan: unknown feature {name:?}"))),
    }
}

fn parse_buffer(raw: RawBuffer) -> Result<BufferPlan, Error> {
    if !raw.size.is_multiple_of(4) {
        return Err(Error::new(format!(
            "plan: buffer size {} is not a multiple of 4",
            raw.size
        )));
    }
    let init = raw.init.as_deref().map(parse_hex).transpose()?;
    Ok(BufferPlan {
        size: raw.size,
        init,
    })
}

fn parse_hex(hex: &str) -> Result<Vec<u8>, Error> {
    let nibble = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    hex.as_bytes()
        .chunks(2)
        .map(|pair| match pair {
            [hi, lo] => Some(nibble(*hi)? << 4 | nibble(*lo)?),
            _ => None,
        })
        .collect::<Option<Vec<u8>>>()
        .ok_or_else(|| Error::new("plan: buffer contents are not hex bytes"))
}
