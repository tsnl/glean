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
        "constants": [[0, 0, 160, 64]],
        "buffers": [{"size": 16}, {"size": 16}],
        "kernels": [SCALE],
        "ops": [dispatch(0, json!([write(0), read(buffer(1)), read(constant(0))]))],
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
        "constants": [],
        "buffers": [{"size": 16}, {"size": 4}, {"size": 16}, {"size": 4}],
        "kernels": [DOUBLE, COUNT_DOWN],
        "ops": [
            {"copy": {"src": buffer(0), "dst": 2}},
            {"copy": {"src": buffer(1), "dst": 3}},
            {"jumpIfZero": {"cond": buffer(3), "target": 6}},
            dispatch(0, json!([write(2)])),
            dispatch(1, json!([write(3)])),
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

fn write(buffer: usize) -> Value {
    json!({"write": {"buffer": buffer}})
}

fn read(resource: Value) -> Value {
    json!({"read": {"resource": resource}})
}

fn one_group() -> Value {
    json!({"x": 1, "y": 1, "z": 1})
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
fn scales_an_input_by_a_literal() {
    let session = RUNTIME.load(&scale_plan().to_string()).expect("plan loads");
    let out = session.run(&[&upload(&[1.0, -2.0, 0.5, 3.0])]).unwrap();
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
    plan["ops"][0]["dispatch"]["attachments"][2] = read(constant(7));
    assert!(RUNTIME.load(&plan.to_string()).is_err());
}

#[test]
fn rejects_a_write_to_a_constant() {
    let mut plan = scale_plan();
    plan["ops"][0]["dispatch"]["attachments"][2] = json!({"write": constant(0)});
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
        "constants": [],
        "buffers": [{"size": 16}, {"size": 16}, {"size": 16}],
        "kernels": [SPLIT],
        "ops": [dispatch(0, json!([write(0), write(1), read(buffer(2))]))],
        "inputs": [2],
        "outputs": [0, 1]
    });
    let session = RUNTIME.load(&plan.to_string()).expect("plan loads");
    let out = session.run(&[&upload(&[1.0, -2.0, 0.5, 3.0])]).unwrap();
    assert_eq!(floats(&out[0]), vec![2.0, -4.0, 1.0, 6.0]);
    assert_eq!(floats(&out[1]), vec![-1.0, 2.0, -0.5, -3.0]);
}

/// A plan that doubles its input where it is.
fn in_place_plan() -> Value {
    json!({
        "constants": [],
        "buffers": [{"size": 16}],
        "kernels": [DOUBLE],
        "ops": [dispatch(0, json!([write(0)]))],
        "inputs": [0],
        "outputs": [0]
    })
}

#[test]
fn leaves_its_inputs_and_earlier_outputs_as_they_are() {
    let session = RUNTIME.load(&in_place_plan().to_string()).unwrap();
    let input = upload(&[1.0, -2.0, 0.5, 3.0]);
    let once = session.run(&[&input]).unwrap();
    let twice = session.run(&[&once[0]]).unwrap();
    assert_eq!(floats(&input), vec![1.0, -2.0, 0.5, 3.0]);
    assert_eq!(floats(&once[0]), vec![2.0, -4.0, 1.0, 6.0]);
    assert_eq!(floats(&twice[0]), vec![4.0, -8.0, 2.0, 12.0]);
}

#[test]
fn runs_on_what_other_code_writes_to_a_buffer() {
    let session = RUNTIME.load(&in_place_plan().to_string()).unwrap();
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
    let session = RUNTIME.load(&in_place_plan().to_string()).unwrap();
    assert!(session.run(&[]).is_err());
    assert!(session.run(&[&upload(&[1.0])]).is_err());
    assert!(session.run(&[&upload(&[1.0; 8])]).is_err());
}

#[test]
fn takes_turns_when_threads_run_one_session() {
    let session = RUNTIME.load(&doubling_plan().to_string()).unwrap();
    std::thread::scope(|threads| {
        for times in 1..5u32 {
            let session = &session;
            threads.spawn(move || {
                let input = upload(&[1.0, -2.0, 0.5, 3.0]);
                let count = RUNTIME.upload(&times.to_le_bytes()).unwrap();
                let expected = [1.0, -2.0, 0.5, 3.0].map(|x| x * f32::powi(2.0, times as i32));
                for _ in 0..50 {
                    let out = session.run(&[&input, &count]).unwrap();
                    assert_eq!(floats(&out[0]), expected);
                }
            });
        }
    });
}

#[test]
fn reports_a_buffer_that_does_not_fit() {
    let mut plan = in_place_plan();
    plan["buffers"][0]["size"] = json!(1u64 << 44);
    assert!(RUNTIME.load(&plan.to_string()).is_err());
}

#[test]
fn loops_until_a_condition_is_zero() {
    let session = RUNTIME
        .load(&doubling_plan().to_string())
        .expect("plan loads");
    let input = upload(&[1.0, -2.0, 0.5, 3.0]);
    for (times, scale) in [(3u32, 8.0f32), (0, 1.0), (10, 1024.0)] {
        let times = RUNTIME.upload(&times.to_le_bytes()).unwrap();
        let out = session.run(&[&input, &times]).unwrap();
        assert_eq!(floats(&out[0]), [1.0, -2.0, 0.5, 3.0].map(|x| x * scale));
    }
}

#[test]
fn rejects_a_loop_without_a_condition() {
    let mut plan = doubling_plan();
    plan["ops"][2] = json!({"jump": {"target": 3}});
    assert!(RUNTIME.load(&plan.to_string()).is_err());
}

/// As many rounds as input 1 says, each with two thunks that double the output, and `demands`.
fn thunk_plan(demands: &[Value]) -> Value {
    let mut ops = vec![
        json!({"copy": {"src": buffer(0), "dst": 2}}),
        json!({"copy": {"src": buffer(1), "dst": 3}}),
        json!({"defer": {"target": 5}}),
        dispatch(0, json!([write(2)])),
        json!("resume"),
        // A thunk that demands the one before it.
        json!({"defer": {"target": 9}}),
        json!({"demand": {"thunk": 3}}),
        dispatch(0, json!([write(2)])),
        json!("resume"),
    ];
    ops.push(json!({"jumpIfZero": {"cond": buffer(3), "target": 12 + demands.len()}}));
    ops.extend(demands.iter().cloned());
    ops.push(dispatch(1, json!([write(3)])));
    ops.push(json!({"jump": {"target": 2}}));
    let mut plan = doubling_plan();
    plan["ops"] = json!(ops);
    plan
}

#[test]
fn runs_a_thunk_once_each_time_it_is_deferred_and_demanded() {
    let outer = json!({"demand": {"thunk": 6}});
    let inner = json!({"demand": {"thunk": 3}});
    let input = upload(&[1.0, -2.0, 0.5, 3.0]);
    for (demands, doublings) in [
        (vec![], 0),
        (vec![inner.clone(), inner.clone()], 1),
        (vec![outer.clone()], 2),
        (vec![inner.clone(), outer.clone(), inner, outer], 2),
    ] {
        let session = RUNTIME
            .load(&thunk_plan(&demands).to_string())
            .expect("plan loads");
        for rounds in [0u32, 1, 3] {
            let count = RUNTIME.upload(&rounds.to_le_bytes()).unwrap();
            let out = session.run(&[&input, &count]).unwrap();
            let scale = f32::powi(2.0, doublings * rounds as i32);
            assert_eq!(floats(&out[0]), [1.0, -2.0, 0.5, 3.0].map(|x| x * scale));
        }
    }
}

#[test]
fn rejects_a_thunk_that_demands_itself() {
    let mut plan = thunk_plan(&[]);
    plan["ops"][3] = json!({"demand": {"thunk": 6}});
    assert!(RUNTIME.load(&plan.to_string()).is_err());
}
