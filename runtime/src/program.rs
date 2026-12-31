use crate::{Dispatch, Plan, Workgroups};

/// A plan's kernels compiled for one device. It owns no buffers, so one `Program` can run over many
/// sets of `Buffers`.
pub struct Program {
    plan: Plan,
    pipelines: Vec<wgpu::ComputePipeline>,
}

/// A buffer for each of a program's plan buffers, with the bind group of each dispatch.
pub struct Buffers {
    buffers: Vec<wgpu::Buffer>,
    bind_groups: Vec<wgpu::BindGroup>,
}

pub(crate) const BUFFER_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

impl Program {
    /// Compile `plan`'s kernels for `device`. Shader errors surface through the device's error
    /// handling (an error scope, or its uncaptured-error handler).
    pub fn new(device: &wgpu::Device, plan: Plan) -> Program {
        let pipelines = plan
            .kernels
            .iter()
            .enumerate()
            .map(|(index, wgsl)| compile_kernel(device, index, wgsl))
            .collect();
        Program { plan, pipelines }
    }

    /// Allocate every buffer the plan needs.
    pub fn buffers(&self, device: &wgpu::Device) -> Buffers {
        let allocate = |&size: &u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("glean buffer"),
                size,
                usage: BUFFER_USAGE,
                mapped_at_creation: false,
            })
        };
        let buffers: Vec<wgpu::Buffer> = self.plan.buffers.iter().map(allocate).collect();
        let bind_group = |dispatch: &Dispatch| {
            let entries: Vec<wgpu::BindGroupEntry> = (dispatch.buffers.iter().enumerate())
                .map(|(binding, &buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffers[buffer].as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glean dispatch"),
                layout: &self.pipelines[dispatch.kernel].get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let bind_groups = self.plan.dispatches.iter().map(bind_group).collect();
        Buffers {
            buffers,
            bind_groups,
        }
    }

    /// Record a run of the plan into `encoder`.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, buffers: &Buffers) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glean"),
            timestamp_writes: None,
        });
        for (dispatch, bind_group) in self.plan.dispatches.iter().zip(&buffers.bind_groups) {
            let Workgroups { x, y } = dispatch.workgroups;
            pass.set_pipeline(&self.pipelines[dispatch.kernel]);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
    }

    /// The buffer that holds each input, in order.
    pub fn inputs<'b>(&self, buffers: &'b Buffers) -> impl Iterator<Item = &'b wgpu::Buffer> {
        self.plan.inputs.iter().map(|&id| &buffers.buffers[id])
    }

    /// The buffer that holds each output, in order.
    pub fn outputs<'b>(&self, buffers: &'b Buffers) -> impl Iterator<Item = &'b wgpu::Buffer> {
        self.plan.outputs.iter().map(|&id| &buffers.buffers[id])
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
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    })
}
