//! The C ABI that `include/glean.h` declares.

use std::ffi::{CString, c_char};
use std::ptr::null_mut;

use crate::{Error, Runtime, Session};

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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_session_write(
    session: *const Session,
    input: usize,
    bytes: *const u8,
    len: usize,
) -> *mut GleanError {
    let bytes = unsafe { std::slice::from_raw_parts(bytes, len) };
    status(unsafe { &*session }.write(input, bytes))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_session_run(session: *const Session) -> *mut GleanError {
    status(unsafe { &*session }.run())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_session_output_size(
    session: *const Session,
    output: usize,
    size: *mut usize,
) -> *mut GleanError {
    let found = unsafe { &*session }.output_size(output);
    status(found.map(|found| unsafe { *size = found }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_session_read(
    session: *const Session,
    output: usize,
    bytes: *mut u8,
    len: usize,
) -> *mut GleanError {
    let bytes = unsafe { std::slice::from_raw_parts_mut(bytes, len) };
    status(unsafe { &*session }.read_into(output, bytes))
}
