use std::collections::HashSet;

use wgpu::util::DeviceExt;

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

/// How far one run of a program has come. A new one is at the start.
#[derive(Default)]
pub struct Run {
    /// The op to go on from.
    next: usize,
    /// The op to go on from instead if the condition that `Program::encode` came to is zero.
    if_zero: usize,
    /// The thunks that have run since each was last deferred.
    done: HashSet<usize>,
    /// The op to go on from after each thunk that is running, the innermost last.
    returns: Vec<usize>,
}

impl Run {
    /// Go on, given the first 4 bytes of the condition as a little-endian `u32`.
    pub fn decide(&mut self, bits: u32) {
        if bits == 0 {
            self.next = self.if_zero;
        }
    }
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

    /// Record what is left of `run` into `encoder`, to the end of the plan or to the first
    /// condition on the way, whose buffer this gives. A plan without conditions is recorded whole.
    ///
    /// Given a condition, submit what was recorded, read the first 4 bytes of the buffer, `decide`
    /// with them, and call `encode` again: the data stays on the device, and only that word comes
    /// back to say whether a loop goes round again.
    pub fn encode<'b>(
        &'b self,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &'b Buffers,
        run: &mut Run,
    ) -> Option<&'b wgpu::Buffer> {
        if run.next == 0 {
            for (src, slot) in &buffers.inputs_in {
                let size = self.plan.buffers[*slot].size;
                encoder.copy_buffer_to_buffer(src, 0, &buffers.buffers[*slot], 0, size);
            }
        }
        // A pass locks its encoder, which a copy needs, so the pass in progress ends at a copy.
        let mut pass: Option<wgpu::ComputePass<'static>> = None;
        while let Some(op) = self.plan.ops.get(run.next) {
            let index = run.next;
            run.next += 1;
            match op {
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
                Op::Jump { target } => run.next = *target,
                Op::JumpIfZero { cond, target } => {
                    run.if_zero = *target;
                    return Some(self.resolve(&buffers.buffers, cond));
                }
                Op::Defer { target } => {
                    run.done.remove(&run.next);
                    run.next = *target;
                }
                Op::Demand { thunk } => {
                    if run.done.insert(*thunk) {
                        run.returns.push(run.next);
                        run.next = *thunk;
                    }
                }
                Op::Resume => run.next = run.returns.pop().unwrap_or(self.plan.ops.len()),
            }
        }
        None
    }

    /// The buffer that holds each input, in order.
    pub fn inputs<'b>(&self, buffers: &'b Buffers) -> impl Iterator<Item = &'b wgpu::Buffer> {
        self.plan.inputs.iter().map(|&id| &buffers.buffers[id])
    }

    /// The buffer that holds each output, in order.
    pub fn outputs<'b>(&self, buffers: &'b Buffers) -> impl Iterator<Item = &'b wgpu::Buffer> {
        self.plan.outputs.iter().map(|&id| &buffers.buffers[id])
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
