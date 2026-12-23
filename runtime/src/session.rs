use crate::{Buffers, Error, Plan, Program};

/// A device of its own, for callers without one, with blocking upload, run and readback.
#[derive(Clone)]
pub struct Runtime {
    device: wgpu::Device,
    queue: wgpu::Queue,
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

impl Session {
    /// Upload `bytes`, a multiple of 4 long, to the start of input `input`.
    pub fn write(&self, input: usize, bytes: &[u8]) -> Result<(), Error> {
        let buffer = self
            .program
            .input(&self.buffers, input)
            .ok_or_else(|| Error::new(format!("input {input} out of range")))?;
        let Runtime { queue, .. } = &self.runtime;
        self.runtime
            .checked(|| queue.write_buffer(buffer, 0, bytes))
    }

    /// Run the plan to its end. Each time a loop's condition decides where the plan goes on,
    /// this waits for the device and reads that one word back; nothing else leaves the device.
    pub fn run(&self) -> Result<(), Error> {
        let Runtime { device, queue } = &self.runtime;
        self.runtime.checked(|| {
            let mut next = Some(0);
            while let Some(start) = next {
                let mut encoder = device.create_command_encoder(&Default::default());
                let mut commands = Vec::new();
                let branch =
                    self.program
                        .encode(device, &mut encoder, &mut commands, &self.buffers, start);
                if let Some(branch) = &branch {
                    encoder.copy_buffer_to_buffer(branch.cond, 0, &self.condition, 0, 4);
                }
                commands.push(encoder.finish());
                queue.submit(commands);
                next = match branch {
                    Some(branch) => Some(branch.next(self.read_condition()?)),
                    None => None,
                };
            }
            Ok(())
        })?
    }

    /// The word last copied to `condition`, once the device has run what was submitted.
    fn read_condition(&self) -> Result<u32, Error> {
        self.condition.map_async(wgpu::MapMode::Read, .., |_| ());
        self.runtime
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::new(format!("waiting for the device: {e}")))?;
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

    pub fn output_size(&self, output: usize) -> Result<usize, Error> {
        Ok(self.output(output)?.size() as usize)
    }

    /// Read output `output` into `bytes`, which is `output_size(output)` long.
    pub fn read_into(&self, output: usize, bytes: &mut [u8]) -> Result<(), Error> {
        let source = self.output(output)?;
        if bytes.len() as u64 != source.size() {
            return Err(Error::new(format!(
                "output {output} has {} bytes; asked for {}",
                source.size(),
                bytes.len()
            )));
        }
        let Runtime { device, queue } = &self.runtime;
        let (sender, receiver) = std::sync::mpsc::channel();
        let send = move |downloaded| {
            let _ = sender.send(downloaded);
        };
        wgpu::util::DownloadBuffer::read_buffer(device, queue, &source.slice(..), send);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::new(format!("waiting for the device: {e}")))?;
        let downloaded = receiver
            .recv()
            .map_err(|_| Error::new("readback was dropped"))?
            .map_err(|e| Error::new(format!("cannot map output {output}: {e}")))?;
        bytes.copy_from_slice(&downloaded);
        Ok(())
    }

    fn output(&self, output: usize) -> Result<&wgpu::Buffer, Error> {
        self.program
            .output(&self.buffers, output)
            .ok_or_else(|| Error::new(format!("output {output} out of range")))
    }
}
