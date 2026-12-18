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
            let buffers = program.buffers(&self.device, &self.queue);
            (program, buffers)
        })?;
        Ok(Session {
            runtime: self.clone(),
            program,
            buffers,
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

    pub fn run(&self) -> Result<(), Error> {
        let Runtime { device, queue } = &self.runtime;
        self.runtime.checked(|| {
            let mut encoder = device.create_command_encoder(&Default::default());
            self.program.encode(&mut encoder, &self.buffers);
            queue.submit([encoder.finish()]);
        })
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
