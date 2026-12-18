use crate::program::padded;
use crate::{Buffers, Error, Plan, Program};

/// A device of its own, for callers without one, with blocking upload, run and readback.
pub struct Runtime {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
}

/// A program loaded on a `Runtime`'s device, with buffers of its own.
pub struct Session {
    device: wgpu::Device,
    queue: wgpu::Queue,
    program: Program,
    buffers: Buffers,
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
        Ok(Runtime {
            device,
            queue,
            name: adapter.get_info().name,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn load(&self, plan_json: &str) -> Result<Session, Error> {
        let plan = Plan::from_json(plan_json)?;
        let (program, buffers) = checked(&self.device, || {
            let program = Program::new(&self.device, plan)?;
            let buffers = program.buffers(&self.device, &self.queue);
            Ok((program, buffers))
        })?;
        Ok(Session {
            device: self.device.clone(),
            queue: self.queue.clone(),
            program,
            buffers,
        })
    }
}

impl Session {
    pub fn input_count(&self) -> usize {
        self.program.input_count()
    }

    pub fn output_count(&self) -> usize {
        self.program.output_count()
    }

    pub fn write(&self, input: usize, bytes: &[u8]) -> Result<(), Error> {
        if input >= self.input_count() {
            return Err(Error::new(format!("input {input} out of range")));
        }
        let buffer = self.program.input(&self.buffers, input);
        if bytes.len().next_multiple_of(4) as u64 > buffer.size() {
            return Err(Error::new(format!(
                "input {input} takes {} bytes; got {}",
                buffer.size(),
                bytes.len()
            )));
        }
        self.queue.write_buffer(buffer, 0, &padded(bytes));
        Ok(())
    }

    pub fn run(&self) -> Result<(), Error> {
        checked(&self.device, || {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.program.encode(&mut encoder, &self.buffers);
            self.queue.submit([encoder.finish()]);
            Ok(())
        })
    }

    pub fn output_size(&self, output: usize) -> Result<usize, Error> {
        if output >= self.output_count() {
            return Err(Error::new(format!("output {output} out of range")));
        }
        Ok(self.program.output(&self.buffers, output).size() as usize)
    }

    /// Copy output `output` into `bytes`, which must be `output_size(output)` long.
    pub fn read_into(&self, output: usize, bytes: &mut [u8]) -> Result<(), Error> {
        let size = self.output_size(output)?;
        if bytes.len() != size {
            return Err(Error::new(format!(
                "output {output} has {size} bytes; asked for {}",
                bytes.len()
            )));
        }
        let source = self.program.output(&self.buffers, output);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("glean readback"),
            size: size as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, size as u64);
        self.queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::new(format!("waiting for the device: {e}")))?;
        receiver
            .recv()
            .map_err(|_| Error::new("readback was dropped"))?
            .map_err(|e| Error::new(format!("cannot map output {output}: {e}")))?;
        bytes.copy_from_slice(
            &staging
                .get_mapped_range(..)
                .map_err(|e| Error::new(e.to_string()))?,
        );
        staging.unmap();
        Ok(())
    }
}

/// Run `work`, failing with any validation error the device reports while it runs.
fn checked<T>(device: &wgpu::Device, work: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let result = work();
    match pollster::block_on(scope.pop()) {
        Some(error) => Err(Error::new(error.to_string())),
        None => result,
    }
}
