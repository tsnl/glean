use std::sync::LazyLock;

use glean::{DeviceBuffer, Runtime};
use serde_json::{Value, json};

// Creating devices concurrently in one process can deadlock NVIDIA's driver (595.104).
static RUNTIME: LazyLock<Runtime> = LazyLock::new(|| Runtime::new().expect("device"));

const SCALE: &str = "\
@group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(1) var<storage, read> in0: array<f32>;
@group(0) @binding(2) var<storage, read> in1: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
  let gid = gid3.x;
  if (gid >= 4u) { return; }
  out_buf[gid] = in0[gid] * in1[0];
}
";

fn scale_plan() -> Value {
    json!({
        "buffers": [16, 16, 4],
        "kernels": [SCALE],
        "dispatches": [dispatch(0, json!([write(0), read(1), read(2)]))],
        "inputs": [1, 2],
        "outputs": [0]
    })
}

const DOUBLE: &str = "\
@group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
  let gid = gid3.x;
  if (gid >= 4u) { return; }
  out_buf[gid] = out_buf[gid] * 2.0;
}
";

fn dispatch(kernel: usize, attachments: Value) -> Value {
    json!({"kernel": kernel, "attachments": attachments, "workgroups": {"x": 1, "y": 1, "z": 1}})
}

fn write(buffer: usize) -> Value {
    json!({"write": {"buffer": buffer}})
}

fn read(buffer: usize) -> Value {
    json!({"read": {"buffer": buffer}})
}

fn upload(values: &[f32]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    RUNTIME.upload(&bytes).unwrap()
}

fn floats(buffer: &DeviceBuffer) -> Vec<f32> {
    let mut bytes = vec![0; buffer.size()];
    buffer.read_into(&mut bytes).unwrap();
    bytes
        .chunks(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

#[test]
fn scales_an_input_by_another() {
    let session = RUNTIME.load(&scale_plan().to_string()).expect("plan loads");
    let input = upload(&[1.0, -2.0, 0.5, 3.0]);
    let out = session.run(&[&input, &upload(&[5.0])]).unwrap();
    assert_eq!(floats(&out[0]), vec![5.0, -10.0, 2.5, 15.0]);
}

#[test]
fn reports_a_shader_error() {
    let mut plan = scale_plan();
    plan["kernels"][0] = json!(SCALE.replace("in1[0]", "in1[0] + true"));
    assert!(RUNTIME.load(&plan.to_string()).is_err());
}

#[test]
fn rejects_an_out_of_range_binding() {
    let mut plan = scale_plan();
    plan["dispatches"][0]["attachments"][2] = read(7);
    assert!(RUNTIME.load(&plan.to_string()).is_err());
}

const SPLIT: &str = "\
@group(0) @binding(0) var<storage, read_write> doubled: array<f32>;
@group(0) @binding(1) var<storage, read_write> negated: array<f32>;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
  let gid = gid3.x;
  if (gid >= 4u) { return; }
  let x = input[gid];
  doubled[gid] = x * 2.0;
  negated[gid] = -x;
}
";

#[test]
fn writes_two_buffers_in_one_dispatch() {
    let plan = json!({
        "buffers": [16, 16, 16],
        "kernels": [SPLIT],
        "dispatches": [dispatch(0, json!([write(0), write(1), read(2)]))],
        "inputs": [2],
        "outputs": [0, 1]
    });
    let session = RUNTIME.load(&plan.to_string()).expect("plan loads");
    let out = session.run(&[&upload(&[1.0, -2.0, 0.5, 3.0])]).unwrap();
    assert_eq!(floats(&out[0]), vec![2.0, -4.0, 1.0, 6.0]);
    assert_eq!(floats(&out[1]), vec![-1.0, 2.0, -0.5, -3.0]);
}

/// A plan that doubles its input `times` over, where it is.
fn doubling_plan(times: usize) -> Value {
    json!({
        "buffers": [16],
        "kernels": [DOUBLE],
        "dispatches": vec![dispatch(0, json!([write(0)])); times],
        "inputs": [0],
        "outputs": [0]
    })
}

#[test]
fn leaves_its_inputs_and_earlier_outputs_as_they_are() {
    let session = RUNTIME.load(&doubling_plan(1).to_string()).unwrap();
    let input = upload(&[1.0, -2.0, 0.5, 3.0]);
    let once = session.run(&[&input]).unwrap();
    let twice = session.run(&[&once[0]]).unwrap();
    assert_eq!(floats(&input), vec![1.0, -2.0, 0.5, 3.0]);
    assert_eq!(floats(&once[0]), vec![2.0, -4.0, 1.0, 6.0]);
    assert_eq!(floats(&twice[0]), vec![4.0, -8.0, 2.0, 12.0]);
}

#[test]
fn runs_on_what_other_code_writes_to_a_buffer() {
    let session = RUNTIME.load(&doubling_plan(1).to_string()).unwrap();
    let input = upload(&[0.0; 4]);
    let threes = [3.0f32; 4].map(f32::to_le_bytes);
    RUNTIME
        .queue
        .write_buffer(&input.buffer, 0, threes.as_flattened());
    let out = session.run(&[&input]).unwrap();
    assert_eq!(floats(&out[0]), vec![6.0; 4]);
}

#[test]
fn rejects_inputs_that_are_not_the_plans() {
    let session = RUNTIME.load(&doubling_plan(1).to_string()).unwrap();
    assert!(session.run(&[]).is_err());
    assert!(session.run(&[&upload(&[1.0])]).is_err());
    assert!(session.run(&[&upload(&[1.0; 8])]).is_err());
}

#[test]
fn takes_turns_when_threads_run_one_session() {
    let session = RUNTIME.load(&doubling_plan(3).to_string()).unwrap();
    std::thread::scope(|threads| {
        for first in 1..5u32 {
            let session = &session;
            threads.spawn(move || {
                let values = [1.0, -2.0, 0.5, 3.0].map(|x| x * first as f32);
                let input = upload(&values);
                for _ in 0..50 {
                    let out = session.run(&[&input]).unwrap();
                    assert_eq!(floats(&out[0]), values.map(|x| x * 8.0));
                }
            });
        }
    });
}

#[test]
fn reports_a_buffer_that_does_not_fit() {
    let mut plan = doubling_plan(1);
    plan["buffers"][0] = json!(1u64 << 44);
    assert!(RUNTIME.load(&plan.to_string()).is_err());
}
