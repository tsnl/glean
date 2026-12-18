use crate::{Error, Plan};

/// A plan's kernels compiled for one device. It owns no buffers, so one `Program` can run over
/// many sets of `Buffers`, including buffers an application already has.
pub struct Program {
    plan: Plan,
    pipelines: Vec<wgpu::ComputePipeline>,
}

/// A buffer for each of a program's plan buffers, with the bind group of each dispatch.
pub struct Buffers {
    buffers: Vec<wgpu::Buffer>,
    bind_groups: Vec<wgpu::BindGroup>,
}

const BUFFER_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

impl Program {
    /// Compile `plan`'s kernels for `device`. Shader errors surface through the device's error
    /// handling (an error scope, or its uncaptured-error handler).
    pub fn new(device: &wgpu::Device, plan: Plan) -> Result<Program, Error> {
        if let Some(missing) = plan
            .features
            .iter()
            .find(|f| !device.features().contains(f.wgpu()))
        {
            return Err(Error::new(format!(
                "device lacks the {missing:?} feature the plan needs"
            )));
        }
        let limit = device.limits().max_storage_buffers_per_shader_stage as usize;
        if plan.widest_binding() > limit {
            return Err(Error::new(format!(
                "a kernel binds {} storage buffers; the device allows {limit}",
                plan.widest_binding()
            )));
        }
        let pipelines = plan
            .kernels
            .iter()
            .enumerate()
            .map(|(index, wgsl)| compile_kernel(device, index, wgsl))
            .collect();
        Ok(Program { plan, pipelines })
    }

    pub fn input_count(&self) -> usize {
        self.plan.inputs.len()
    }

    pub fn output_count(&self) -> usize {
        self.plan.outputs.len()
    }

    /// Allocate every buffer the plan needs and upload its literals.
    pub fn buffers(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Buffers {
        self.buffers_with(device, queue, &[], &[])
    }

    /// Like `buffers`, but bind the application's own buffers to the inputs and outputs it
    /// supplies. A supplied buffer needs `STORAGE` usage and at least the planned size.
    pub fn buffers_with(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: &[Option<wgpu::Buffer>],
        outputs: &[Option<wgpu::Buffer>],
    ) -> Buffers {
        let supplied = |id: usize| {
            let find = |slots: &[usize], given: &[Option<wgpu::Buffer>]| {
                slots
                    .iter()
                    .zip(given)
                    .find(|(slot, _)| **slot == id)
                    .and_then(|(_, b)| b.clone())
            };
            find(&self.plan.outputs, outputs).or_else(|| find(&self.plan.inputs, inputs))
        };
        let buffers: Vec<wgpu::Buffer> = self
            .plan
            .buffers
            .iter()
            .enumerate()
            .map(|(id, planned)| {
                supplied(id).unwrap_or_else(|| {
                    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("glean buffer"),
                        size: planned.size,
                        usage: BUFFER_USAGE,
                        mapped_at_creation: false,
                    });
                    if let Some(init) = &planned.init {
                        queue.write_buffer(&buffer, 0, &padded(init));
                    }
                    buffer
                })
            })
            .collect();
        let bind_groups = self
            .plan
            .dispatches
            .iter()
            .map(|dispatch| {
                let entries: Vec<wgpu::BindGroupEntry> = dispatch
                    .bindings
                    .iter()
                    .enumerate()
                    .map(|(binding, &id)| wgpu::BindGroupEntry {
                        binding: binding as u32,
                        resource: buffers[id].as_entire_binding(),
                    })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("glean dispatch"),
                    layout: &self.pipelines[dispatch.kernel].get_bind_group_layout(0),
                    entries: &entries,
                })
            })
            .collect();
        Buffers {
            buffers,
            bind_groups,
        }
    }

    /// Record every dispatch, in order, into one compute pass of `encoder`.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, buffers: &Buffers) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glean"),
            timestamp_writes: None,
        });
        for (dispatch, bind_group) in self.plan.dispatches.iter().zip(&buffers.bind_groups) {
            let [x, y, z] = dispatch.workgroups;
            pass.set_pipeline(&self.pipelines[dispatch.kernel]);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(x, y, z);
        }
    }

    pub fn input<'b>(&self, buffers: &'b Buffers, index: usize) -> &'b wgpu::Buffer {
        &buffers.buffers[self.plan.inputs[index]]
    }

    pub fn output<'b>(&self, buffers: &'b Buffers, index: usize) -> &'b wgpu::Buffer {
        &buffers.buffers[self.plan.outputs[index]]
    }
}

fn compile_kernel(device: &wgpu::Device, index: usize, wgsl: &str) -> wgpu::ComputePipeline {
    let label = format!("glean kernel {index}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(&label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(&label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// `bytes` extended with zeros to a multiple of 4, as WebGPU copies require.
pub(crate) fn padded(bytes: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    if bytes.len().is_multiple_of(4) {
        bytes.into()
    } else {
        let mut copy = bytes.to_vec();
        copy.resize(bytes.len().next_multiple_of(4), 0);
        copy.into()
    }
}
