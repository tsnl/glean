use std::sync::LazyLock;

use glean::Runtime;

// Creating devices concurrently in one process can deadlock NVIDIA's driver (595.104).
static RUNTIME: LazyLock<Runtime> = LazyLock::new(|| Runtime::new().expect("device"));

const PLAN: &str = r#"{
  "version": 1,
  "features": [],
  "buffers": [{"size": 16}, {"size": 16}, {"size": 4, "init": "0000a040"}],
  "kernels": ["@group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;\n@group(0) @binding(1) var<storage, read> in0: array<f32>;\n@group(0) @binding(2) var<storage, read> in1: array<f32>;\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid3: vec3<u32>) {\n  let gid = gid3.x;\n  if (gid >= 4u) { return; }\n  out_buf[gid] = in0[gid] * in1[0];\n}\n"],
  "dispatches": [{"kernel": 0, "bindings": [0, 1, 2], "workgroups": [1, 1, 1]}],
  "inputs": [1],
  "outputs": [0]
}"#;

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

#[test]
fn scales_an_input_by_a_literal() {
    let runtime = &*RUNTIME;
    let session = runtime.load(PLAN).expect("plan loads");
    let input: Vec<u8> = [1.0f32, -2.0, 0.5, 3.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    session.write(0, &input).unwrap();
    session.run().unwrap();
    let mut out = vec![0u8; session.output_size(0).unwrap()];
    session.read_into(0, &mut out).unwrap();
    assert_eq!(floats(&out), vec![5.0, -10.0, 2.5, 15.0]);
}

#[test]
fn reports_a_shader_error() {
    let runtime = &*RUNTIME;
    let broken = PLAN.replace("in1[0]", "in1[0] + true");
    assert!(runtime.load(&broken).is_err());
}

#[test]
fn rejects_an_out_of_range_binding() {
    let runtime = &*RUNTIME;
    assert!(
        runtime
            .load(&PLAN.replace("[0, 1, 2]", "[0, 1, 7]"))
            .is_err()
    );
}
