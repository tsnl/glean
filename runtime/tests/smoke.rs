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
        "version": 1,
        "buffers": [{"size": 16}, {"size": 16}, {"size": 4, "init": [0, 0, 160, 64]}],
        "kernels": [SCALE],
        "dispatches": [{"kernel": 0, "bindings": [0, 1, 2], "workgroups": {"x": 1, "y": 1, "z": 1}}],
        "inputs": [1],
        "outputs": [0]
    })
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
    plan["dispatches"][0]["bindings"] = json!([0, 1, 7]);
    assert!(RUNTIME.load(&plan.to_string()).is_err());
}
