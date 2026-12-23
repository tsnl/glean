//! The C ABI that `include/glean.h` declares.

use std::ffi::{CString, c_char};
use std::ptr::null_mut;

use crate::{DeviceBuffer, Error, Runtime, Session};

pub struct GleanRuntime {
    runtime: Runtime,
    name: CString,
}

pub struct GleanError(CString);

fn c_string(text: String) -> CString {
    CString::new(text.replace('\0', " ")).expect("NULs were replaced")
}

fn status(result: Result<(), Error>) -> *mut GleanError {
    match result {
        Ok(()) => null_mut(),
        Err(error) => Box::into_raw(Box::new(GleanError(c_string(error.to_string())))),
    }
}

/// Store `value` through `out`, or fail with `result`'s error.
unsafe fn give<T>(out: *mut *mut T, result: Result<T, Error>) -> *mut GleanError {
    status(result.map(|value| unsafe { *out = Box::into_raw(Box::new(value)) }))
}

// Safety, here and below: every pointer is one `glean.h` describes, live and correctly sized.

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_error_message(error: *const GleanError) -> *const c_char {
    unsafe { &*error }.0.as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_error_free(error: *mut GleanError) {
    drop(unsafe { Box::from_raw(error) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_runtime_new(runtime: *mut *mut GleanRuntime) -> *mut GleanError {
    let opened = Runtime::new().map(|opened| GleanRuntime {
        name: c_string(opened.name()),
        runtime: opened,
    });
    unsafe { give(runtime, opened) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_runtime_free(runtime: *mut GleanRuntime) {
    drop(unsafe { Box::from_raw(runtime) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_runtime_name(runtime: *const GleanRuntime) -> *const c_char {
    unsafe { &*runtime }.name.as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_session_new(
    runtime: *const GleanRuntime,
    plan_json: *const u8,
    len: usize,
    session: *mut *mut Session,
) -> *mut GleanError {
    let json = std::str::from_utf8(unsafe { std::slice::from_raw_parts(plan_json, len) })
        .map_err(|e| Error::new(format!("plan: {e}")));
    let loaded = json.and_then(|json| unsafe { &*runtime }.runtime.load(json));
    unsafe { give(session, loaded) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_session_free(session: *mut Session) {
    drop(unsafe { Box::from_raw(session) });
}

/// `inputs` points to `input_count` buffers, and `outputs` to room for `output_count`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_session_run(
    session: *const Session,
    inputs: *const *const DeviceBuffer,
    input_count: usize,
    outputs: *mut *mut DeviceBuffer,
    output_count: usize,
) -> *mut GleanError {
    let inputs: Vec<&DeviceBuffer> = (0..input_count)
        .map(|index| unsafe { &**inputs.add(index) })
        .collect();
    let made = unsafe { &*session }.run(&inputs).and_then(|made| {
        if made.len() == output_count {
            Ok(made)
        } else {
            let asked = format!("asked for {output_count}");
            Err(Error::new(format!(
                "the plan has {} outputs; {asked}",
                made.len()
            )))
        }
    });
    status(made.map(|made| {
        for (index, buffer) in made.into_iter().enumerate() {
            unsafe { *outputs.add(index) = Box::into_raw(Box::new(buffer)) };
        }
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_buffer_new(
    runtime: *const GleanRuntime,
    bytes: *const u8,
    len: usize,
    buffer: *mut *mut DeviceBuffer,
) -> *mut GleanError {
    let bytes = unsafe { std::slice::from_raw_parts(bytes, len) };
    unsafe { give(buffer, (*runtime).runtime.upload(bytes)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_buffer_free(buffer: *mut DeviceBuffer) {
    drop(unsafe { Box::from_raw(buffer) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_buffer_size(buffer: *const DeviceBuffer) -> usize {
    unsafe { &*buffer }.size()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_buffer_read(
    buffer: *const DeviceBuffer,
    bytes: *mut u8,
    len: usize,
) -> *mut GleanError {
    let bytes = unsafe { std::slice::from_raw_parts_mut(bytes, len) };
    status(unsafe { &*buffer }.read_into(bytes))
}
