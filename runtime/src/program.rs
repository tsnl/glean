use wgpu::util::DeviceExt;

use crate::batch::command_buffers;
use crate::{Attachment, Op, Plan, Resource, Workgroups};

/// A plan's kernels compiled for one device, with its constants, which nothing writes. It owns no
/// other buffers, so one `Program` can run over many sets of `Buffers`, including buffers an
/// application already has.
pub struct Program {
    plan: Plan,
    pipelines: Vec<wgpu::ComputePipeline>,
    constants: Vec<wgpu::Buffer>,
}

/// A buffer for each of a program's plan buffers, with the bind group of each op that dispatches.
pub struct Buffers {
    buffers: Vec<wgpu::Buffer>,
    bind_groups: Vec<Option<wgpu::BindGroup>>,
    /// Supplied inputs that share a plan buffer with a supplied output, and that buffer: each run
    /// starts by copying them in.
    inputs_in: Vec<(wgpu::Buffer, usize)>,
}

/// Where `Program::encode` stopped: the op the plan goes on from depends on a buffer.
pub struct Branch<'b> {
    /// The buffer whose first 4 bytes decide, once the commands recorded so far have run.
    pub cond: &'b wgpu::Buffer,
    if_zero: usize,
    otherwise: usize,
}

impl Branch<'_> {
    /// The op to go on from, given the first 4 bytes of `cond` as a little-endian `u32`.
    pub fn next(&self, bits: u32) -> usize {
        if bits == 0 {
            self.if_zero
        } else {
            self.otherwise
        }
    }
}

const BUFFER_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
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
        let constants = plan
            .constants
            .iter()
            .map(|contents| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("glean constant"),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                })
            })
            .collect();
        Program {
            plan,
            pipelines,
            constants,
        }
    }

    /// Allocate every buffer the plan needs.
    pub fn buffers(&self, device: &wgpu::Device) -> Buffers {
        self.buffers_with(device, &[], &[])
    }

    /// Like `buffers`, but bind the application's own buffers to the inputs and outputs it
    /// supplies. A supplied buffer needs `STORAGE` usage and at least the planned size, and
    /// `COPY_SRC` and `COPY_DST` if the plan has a copy or a condition. Inputs and outputs that
    /// share one plan buffer all take the first buffer supplied for it, outputs before inputs; a
    /// supplied input that does not is copied into it at the start of each run, and needs
    /// `COPY_SRC`. A run may overwrite an input.
    pub fn buffers_with(
        &self,
        device: &wgpu::Device,
        inputs: &[Option<wgpu::Buffer>],
        outputs: &[Option<wgpu::Buffer>],
    ) -> Buffers {
        let supplied = |id: usize| {
            (self.plan.outputs.iter().zip(outputs))
                .chain(self.plan.inputs.iter().zip(inputs))
                .filter(|(slot, _)| **slot == id)
                .find_map(|(_, given)| given.clone())
        };
        let buffers: Vec<wgpu::Buffer> = self
            .plan
            .buffers
            .iter()
            .enumerate()
            .map(|(id, planned)| {
                supplied(id).unwrap_or_else(|| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("glean buffer"),
                        size: planned.size,
                        usage: BUFFER_USAGE,
                        mapped_at_creation: false,
                    })
                })
            })
            .collect();
        let bind_group = |kernel: usize, attachments: &[Attachment]| {
            let entries: Vec<wgpu::BindGroupEntry> = attachments
                .iter()
                .enumerate()
                .map(|(binding, attachment)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: match attachment {
                        Attachment::Read { resource } => self.resolve(&buffers, resource),
                        Attachment::Write { buffer } => &buffers[*buffer],
                    }
                    .as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glean dispatch"),
                layout: &self.pipelines[kernel].get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let bind_groups = self
            .plan
            .ops
            .iter()
            .map(|op| match op {
                Op::Dispatch {
                    kernel,
                    attachments,
                    ..
                } => Some(bind_group(*kernel, attachments)),
                _ => None,
            })
            .collect();
        let inputs_in = (self.plan.inputs.iter().zip(inputs))
            .filter_map(|(&slot, given)| {
                let given = given.as_ref()?;
                (supplied(slot).as_ref() != Some(given)).then(|| (given.clone(), slot))
            })
            .collect();
        Buffers {
            buffers,
            bind_groups,
            inputs_in,
        }
    }

    /// Record the plan's ops from op `start` on into `encoder`, to the end of the plan or to the
    /// first condition on the way. A plan without conditions, started at 0, is recorded
    /// whole.
    ///
    /// Where starting a command buffer lets the device run more at once, `encoder` is finished and
    /// pushed on `finished`, and a new one takes its place: submit `finished`, and then `encoder`.
    ///
    /// Given a `Branch`, submit what was recorded, read the first 4 bytes of its `cond`, and
    /// call `encode` again from its `next`: the data stays on the device, and only that word
    /// comes back to decide whether a loop goes round again.
    pub fn encode<'b>(
        &'b self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        finished: &mut Vec<wgpu::CommandBuffer>,
        buffers: &'b Buffers,
        start: usize,
    ) -> Option<Branch<'b>> {
        if start == 0 {
            for (src, slot) in &buffers.inputs_in {
                let size = self.plan.buffers[*slot].size;
                encoder.copy_buffer_to_buffer(src, 0, &buffers.buffers[*slot], 0, size);
            }
        }
        let (ops, stop) = self.plan.run_from(start).expect("a plan's loops all stop");
        for (index, ops) in command_buffers(&self.plan, &ops).iter().enumerate() {
            if index > 0 {
                let next = device.create_command_encoder(&Default::default());
                finished.push(std::mem::replace(encoder, next).finish());
            }
            self.encode_ops(encoder, buffers, ops);
        }
        match self.plan.ops.get(stop) {
            Some(Op::JumpIfZero { cond, target }) => Some(Branch {
                cond: self.resolve(&buffers.buffers, cond),
                if_zero: *target,
                otherwise: stop + 1,
            }),
            _ => None,
        }
    }

    /// Record `ops`, which are dispatches and copies.
    fn encode_ops(&self, encoder: &mut wgpu::CommandEncoder, buffers: &Buffers, ops: &[usize]) {
        // A pass locks its encoder, which a copy needs, so the pass in progress ends at a copy.
        let mut pass: Option<wgpu::ComputePass<'static>> = None;
        for &index in ops {
            match &self.plan.ops[index] {
                Op::Dispatch {
                    kernel, workgroups, ..
                } => {
                    let pass = pass.get_or_insert_with(|| {
                        encoder
                            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("glean"),
                                timestamp_writes: None,
                            })
                            .forget_lifetime()
                    });
                    let Workgroups { x, y, z } = *workgroups;
                    pass.set_pipeline(&self.pipelines[*kernel]);
                    pass.set_bind_group(0, buffers.bind_groups[index].as_ref(), &[]);
                    pass.dispatch_workgroups(x, y, z);
                }
                Op::Copy { src, dst } => {
                    pass = None;
                    let size = self.plan.buffers[*dst].size;
                    let (src, dst) = (self.resolve(&buffers.buffers, src), &buffers.buffers[*dst]);
                    encoder.copy_buffer_to_buffer(src, 0, dst, 0, size);
                }
                Op::Jump { .. } | Op::JumpIfZero { .. } => unreachable!("not in a run"),
            }
        }
    }

    pub fn input<'b>(&self, buffers: &'b Buffers, index: usize) -> Option<&'b wgpu::Buffer> {
        self.plan.inputs.get(index).map(|&id| &buffers.buffers[id])
    }

    pub fn output<'b>(&self, buffers: &'b Buffers, index: usize) -> Option<&'b wgpu::Buffer> {
        self.plan.outputs.get(index).map(|&id| &buffers.buffers[id])
    }

    fn resolve<'b>(&'b self, buffers: &'b [wgpu::Buffer], resource: &Resource) -> &'b wgpu::Buffer {
        match resource {
            Resource::Buffer { id } => &buffers[*id],
            Resource::Constant { id } => &self.constants[*id],
        }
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
