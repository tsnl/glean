use std::sync::LazyLock;

use glean::Runtime;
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
        "version": 5,
        "constants": [[0, 0, 160, 64]],
        "buffers": [{"size": 16}, {"size": 16}],
        "kernels": [SCALE],
        "ops": [dispatch(0, json!([write(buffer(0)), read(buffer(1)), read(constant(0))]))],
        "inputs": [1],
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

const COUNT_DOWN: &str = "\
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid3: vec3<u32>) {
  if (gid3.x >= 1u) { return; }
  out_buf[0] = out_buf[0] - 1u;
}
";

/// Copy input 0 to the output, then double the output as many times as input 1 says.
fn doubling_plan() -> Value {
    json!({
        "version": 5,
        "constants": [],
        "buffers": [{"size": 16}, {"size": 4}, {"size": 16}, {"size": 4}],
        "kernels": [DOUBLE, COUNT_DOWN],
        "ops": [
            {"copy": {"src": buffer(0), "dst": 2}},
            {"copy": {"src": buffer(1), "dst": 3}},
            {"jumpIfZero": {"cond": buffer(3), "target": 6}},
            dispatch(0, json!([write(buffer(2))])),
            dispatch(1, json!([write(buffer(3))])),
            {"jump": {"target": 2}}
        ],
        "inputs": [0, 1],
        "outputs": [2]
    })
}

fn buffer(id: usize) -> Value {
    json!({"buffer": {"id": id}})
}

fn constant(id: usize) -> Value {
    json!({"constant": {"id": id}})
}

fn dispatch(kernel: usize, attachments: Value) -> Value {
    json!({"dispatch": {"kernel": kernel, "attachments": attachments, "workgroups": one_group()}})
}

fn write(resource: Value) -> Value {
    json!({"resource": resource, "writable": true})
}

fn read(resource: Value) -> Value {
    json!({"resource": resource, "writable": false})
}

fn one_group() -> Value {
    json!({"x": 1, "y": 1, "z": 1})
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

#[test]
fn scales_an_input_by_a_literal() {
    let session = RUNTIME.load(&scale_plan().to_string()).expect("plan loads");
    let input: Vec<u8> = [1.0f32, -2.0, 0.5, 3.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    session.write(0, &input).unwrap();
    session.run().unwrap();
    let mut out = vec![0; session.output_size(0).unwrap()];
    session.read_into(0, &mut out).unwrap();
    assert_eq!(floats(&out), vec![5.0, -10.0, 2.5, 15.0]);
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
    plan["ops"][0]["dispatch"]["attachments"][2] = read(constant(7));
    assert!(RUNTIME.load(&plan.to_string()).is_err());
}

#[test]
fn rejects_a_writable_constant() {
    let mut plan = scale_plan();
    plan["ops"][0]["dispatch"]["attachments"][2] = write(constant(0));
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
        "version": 5,
        "constants": [],
        "buffers": [{"size": 16}, {"size": 16}, {"size": 16}],
        "kernels": [SPLIT],
        "ops": [dispatch(0, json!([write(buffer(0)), write(buffer(1)), read(buffer(2))]))],
        "inputs": [2],
        "outputs": [0, 1]
    });
    let session = RUNTIME.load(&plan.to_string()).expect("plan loads");
    let input: Vec<u8> = [1.0f32, -2.0, 0.5, 3.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    session.write(0, &input).unwrap();
    session.run().unwrap();
    let read = |index: usize| {
        let mut out = vec![0; session.output_size(index).unwrap()];
        session.read_into(index, &mut out).unwrap();
        floats(&out)
    };
    assert_eq!(read(0), vec![2.0, -4.0, 1.0, 6.0]);
    assert_eq!(read(1), vec![-1.0, 2.0, -0.5, -3.0]);
}

#[test]
fn loops_until_a_condition_is_zero() {
    let session = RUNTIME
        .load(&doubling_plan().to_string())
        .expect("plan loads");
    let input: Vec<u8> = [1.0f32, -2.0, 0.5, 3.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    session.write(0, &input).unwrap();
    for (times, scale) in [(3u32, 8.0f32), (0, 1.0), (10, 1024.0)] {
        session.write(1, &times.to_le_bytes()).unwrap();
        session.run().unwrap();
        let mut out = vec![0; session.output_size(0).unwrap()];
        session.read_into(0, &mut out).unwrap();
        let expected: Vec<f32> = [1.0f32, -2.0, 0.5, 3.0].iter().map(|x| x * scale).collect();
        assert_eq!(floats(&out), expected);
    }
}

#[test]
fn rejects_a_loop_without_a_condition() {
    let mut plan = doubling_plan();
    plan["ops"][2] = json!({"jump": {"target": 3}});
    assert!(RUNTIME.load(&plan.to_string()).is_err());
}
