//! The C ABI that `lean_shim.c` wraps for Glean's Lean library. A failing call returns null or
//! `false`, and `glean_rt_last_error` describes the failure.

use std::cell::RefCell;
use std::ffi::{CString, c_char};

use crate::{Error, Runtime, Session};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    static LAST_NAME: RefCell<CString> = RefCell::new(CString::default());
}

fn remember(error: Error) {
    let message = CString::new(error.to_string().replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|slot| *slot.borrow_mut() = message);
}

fn succeeded(result: Result<(), Error>) -> bool {
    result.map_err(remember).is_ok()
}

fn boxed<T>(result: Result<T, Error>) -> *mut T {
    result
        .map(|value| Box::into_raw(Box::new(value)))
        .map_err(remember)
        .unwrap_or(std::ptr::null_mut())
}

/// Valid until the next failing call on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn glean_rt_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn glean_rt_runtime_new() -> *mut Runtime {
    boxed(Runtime::new())
}

/// # Safety
/// `runtime` came from `glean_rt_runtime_new` and is not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_rt_runtime_free(runtime: *mut Runtime) {
    drop(unsafe { Box::from_raw(runtime) });
}

/// # Safety
/// `runtime` is live. The name is valid until the next call of this function on this thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_rt_runtime_name(runtime: *const Runtime) -> *const c_char {
    let name = CString::new(unsafe { &*runtime }.name().replace('\0', " ")).unwrap_or_default();
    LAST_NAME.with(|slot| {
        *slot.borrow_mut() = name;
        slot.borrow().as_ptr()
    })
}

/// # Safety
/// `runtime` is live and `json` points to `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_rt_session_new(
    runtime: *const Runtime,
    json: *const u8,
    len: usize,
) -> *mut Session {
    let bytes = unsafe { std::slice::from_raw_parts(json, len) };
    boxed(
        std::str::from_utf8(bytes)
            .map_err(|_| Error::new("plan: not UTF-8"))
            .and_then(|json| unsafe { &*runtime }.load(json)),
    )
}

/// # Safety
/// `session` came from `glean_rt_session_new` and is not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_rt_session_free(session: *mut Session) {
    drop(unsafe { Box::from_raw(session) });
}

/// # Safety
/// `session` is live and `bytes` points to `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_rt_session_write(
    session: *const Session,
    input: usize,
    bytes: *const u8,
    len: usize,
) -> bool {
    let bytes = unsafe { std::slice::from_raw_parts(bytes, len) };
    succeeded(unsafe { &*session }.write(input, bytes))
}

/// # Safety
/// `session` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_rt_session_run(session: *const Session) -> bool {
    succeeded(unsafe { &*session }.run())
}

/// The byte size of output `output`, or `usize::MAX` if there is no such output.
///
/// # Safety
/// `session` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_rt_session_output_size(
    session: *const Session,
    output: usize,
) -> usize {
    unsafe { &*session }
        .output_size(output)
        .map_err(remember)
        .unwrap_or(usize::MAX)
}

/// # Safety
/// `session` is live and `bytes` points to `len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_rt_session_read(
    session: *const Session,
    output: usize,
    bytes: *mut u8,
    len: usize,
) -> bool {
    let bytes = unsafe { std::slice::from_raw_parts_mut(bytes, len) };
    succeeded(unsafe { &*session }.read_into(output, bytes))
}
