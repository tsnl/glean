use wgpu::util::DeviceExt;

use crate::program::BUFFER_USAGE;
use crate::{Buffers, Error, Plan, Program};

/// A device of its own, for callers without one, with blocking upload, run and readback. Other
/// code can use the device and its queue too.
#[derive(Clone)]
pub struct Runtime {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

/// A buffer on a `Runtime`'s device. Runs only read the buffers they are given, and other code can
/// bind `buffer` as it can one of its own: ordering what that writes with the runs is up to it.
pub struct DeviceBuffer {
    pub runtime: Runtime,
    pub buffer: wgpu::Buffer,
}

/// A program loaded on a `Runtime`'s device, with buffers of its own.
pub struct Session {
    runtime: Runtime,
    program: Program,
    buffers: Buffers,
    /// Where `run` reads a loop's condition back from.
    condition: wgpu::Buffer,
}

impl Runtime {
    /// Open the high-performance adapter with all its limits and, where it has it, `shader-f16`.
    pub fn new() -> Result<Runtime, Error> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| Error::new(format!("no WebGPU adapter: {e}")))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("glean"),
            required_features: adapter.features() & wgpu::Features::SHADER_F16,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| Error::new(format!("cannot open the WebGPU device: {e}")))?;
        Ok(Runtime { device, queue })
    }

    pub fn name(&self) -> String {
        self.device.adapter_info().name
    }

    /// Run `work`, failing with any validation error the device reports while it runs.
    fn checked<T>(&self, work: impl FnOnce() -> T) -> Result<T, Error> {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = work();
        match pollster::block_on(scope.pop()) {
            Some(error) => Err(Error::new(error.to_string())),
            None => Ok(result),
        }
    }

    /// Wait until the device has run everything submitted to it.
    fn wait(&self) -> Result<(), Error> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| Error::new(format!("waiting for the device: {e}")))
    }

    /// A new buffer that holds `bytes`, a positive multiple of 4 long.
    pub fn upload(&self, bytes: &[u8]) -> Result<DeviceBuffer, Error> {
        let buffer = self.checked(|| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("glean data"),
                    contents: bytes,
                    usage: BUFFER_USAGE,
                })
        })?;
        Ok(self.own(buffer))
    }

    fn own(&self, buffer: wgpu::Buffer) -> DeviceBuffer {
        DeviceBuffer {
            runtime: self.clone(),
            buffer,
        }
    }

    pub fn load(&self, plan_json: &str) -> Result<Session, Error> {
        let plan = Plan::from_json(plan_json)?;
        let (program, buffers) = self.checked(|| {
            let program = Program::new(&self.device, plan);
            let buffers = program.buffers(&self.device);
            (program, buffers)
        })?;
        let condition = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("glean condition"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Session {
            runtime: self.clone(),
            program,
            buffers,
            condition,
        })
    }
}

impl DeviceBuffer {
    pub fn size(&self) -> usize {
        self.buffer.size() as usize
    }

    /// Read the buffer into `bytes`, which is `size` long.
    pub fn read_into(&self, bytes: &mut [u8]) -> Result<(), Error> {
        if bytes.len() != self.size() {
            return Err(Error::new(format!(
                "the buffer has {} bytes; asked for {}",
                self.size(),
                bytes.len()
            )));
        }
        let Runtime { device, queue } = &self.runtime;
        let (sender, receiver) = std::sync::mpsc::channel();
        let send = move |downloaded| {
            let _ = sender.send(downloaded);
        };
        wgpu::util::DownloadBuffer::read_buffer(device, queue, &self.buffer.slice(..), send);
        self.runtime.wait()?;
        let downloaded = receiver
            .recv()
            .map_err(|_| Error::new("readback was dropped"))?
            .map_err(|e| Error::new(format!("cannot map the buffer: {e}")))?;
        bytes.copy_from_slice(&downloaded);
        Ok(())
    }
}

impl Session {
    /// Run the plan to its end on the contents of `inputs`, and give each output a new buffer.
    ///
    /// This waits for the device, so that runs no one reads the outputs of do not pile up on it.
    /// Each time a loop's condition decides where the plan goes on, one word is read back; nothing
    /// else leaves the device.
    pub fn run(&self, inputs: &[&DeviceBuffer]) -> Result<Vec<DeviceBuffer>, Error> {
        let slots: Vec<_> = self.program.inputs(&self.buffers).collect();
        if inputs.len() != slots.len() {
            return Err(Error::new(format!(
                "the plan has {} inputs; given {}",
                slots.len(),
                inputs.len()
            )));
        }
        let Runtime { device, queue } = &self.runtime;
        let outputs = self.runtime.checked(|| {
            let mut encoder = device.create_command_encoder(&Default::default());
            // A run may overwrite the buffer that an input is in, so each has a copy of its own.
            for (input, slot) in inputs.iter().zip(slots) {
                encoder.copy_buffer_to_buffer(&input.buffer, 0, slot, 0, slot.size());
            }
            let mut start = 0;
            while let Some(branch) = self.program.encode(&mut encoder, &self.buffers, start) {
                encoder.copy_buffer_to_buffer(branch.cond, 0, &self.condition, 0, 4);
                let next = device.create_command_encoder(&Default::default());
                queue.submit([std::mem::replace(&mut encoder, next).finish()]);
                start = branch.next(self.read_condition()?);
            }
            let outputs = self
                .program
                .outputs(&self.buffers)
                .map(|slot| {
                    let output = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("glean data"),
                        size: slot.size(),
                        usage: BUFFER_USAGE,
                        mapped_at_creation: false,
                    });
                    encoder.copy_buffer_to_buffer(slot, 0, &output, 0, slot.size());
                    self.runtime.own(output)
                })
                .collect();
            queue.submit([encoder.finish()]);
            Ok(outputs)
        })??;
        self.runtime.wait()?;
        Ok(outputs)
    }

    /// The word last copied to `condition`, once the device has run what was submitted.
    fn read_condition(&self) -> Result<u32, Error> {
        self.condition.map_async(wgpu::MapMode::Read, .., |_| ());
        self.runtime.wait()?;
        let word = {
            let mapped = self
                .condition
                .get_mapped_range(..)
                .map_err(|e| Error::new(format!("cannot read a loop's condition: {e}")))?;
            u32::from_le_bytes([mapped[0], mapped[1], mapped[2], mapped[3]])
        };
        self.condition.unmap();
        Ok(word)
    }
}
