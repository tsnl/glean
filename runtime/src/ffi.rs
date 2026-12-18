//! Lean's `@[extern]` entry points for `Glean.Lower.WebGPU`. `lean_shim.c` exports the parts of
//! Lean's C API that `lean.h` defines inline.

use std::any::Any;
use std::ffi::c_void;

use crate::{Error, Runtime, Session};

/// A `lean_object`.
#[repr(C)]
pub struct Object {
    _opaque: [u8; 0],
}

/// What a Lean `Device` or `Session` points to.
type Handle = Box<dyn Any>;

unsafe extern "C" {
    fn lean_mk_string_from_bytes(bytes: *const u8, len: usize) -> *mut Object;
    fn glean_lean_ok(value: *mut Object) -> *mut Object;
    fn glean_lean_unit() -> *mut Object;
    fn glean_lean_error(message: *mut Object) -> *mut Object;
    fn glean_lean_external(handle: *mut c_void) -> *mut Object;
    fn glean_lean_external_data(external: *const Object) -> *mut c_void;
    fn glean_lean_string_bytes(string: *const Object, len: *mut usize) -> *const u8;
    fn glean_lean_byte_array(bytes: *const u8, len: usize) -> *mut Object;
    fn glean_lean_byte_array_bytes(array: *const Object, len: *mut usize) -> *const u8;
}

fn string(text: &str) -> *mut Object {
    unsafe { lean_mk_string_from_bytes(text.as_ptr(), text.len()) }
}

fn io(result: Result<*mut Object, Error>) -> *mut Object {
    match result {
        Ok(value) => unsafe { glean_lean_ok(value) },
        Err(error) => unsafe { glean_lean_error(string(&error.to_string())) },
    }
}

fn io_unit(result: Result<(), Error>) -> *mut Object {
    io(result.map(|()| unsafe { glean_lean_unit() }))
}

fn external<T: 'static>(value: T) -> *mut Object {
    let handle: Handle = Box::new(value);
    unsafe { glean_lean_external(Box::into_raw(Box::new(handle)).cast()) }
}

unsafe fn handle<'a, T: 'static>(external: *const Object) -> &'a T {
    let handle = unsafe { &*glean_lean_external_data(external).cast::<Handle>() };
    handle.downcast_ref().expect("a handle of another type")
}

unsafe fn str_of<'a>(string: *const Object) -> &'a str {
    let mut len = 0;
    let bytes = unsafe { glean_lean_string_bytes(string, &mut len) };
    unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(bytes, len)) }
}

unsafe fn bytes_of<'a>(array: *const Object) -> &'a [u8] {
    let mut len = 0;
    let bytes = unsafe { glean_lean_byte_array_bytes(array, &mut len) };
    unsafe { std::slice::from_raw_parts(bytes, len) }
}

/// Lean's finalizer for a `Device` or `Session`.
///
/// # Safety
/// `handle` came from `external` and is not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_webgpu_finalize(handle: *mut c_void) {
    drop(unsafe { Box::from_raw(handle.cast::<Handle>()) });
}

#[unsafe(no_mangle)]
pub extern "C" fn glean_webgpu_device_create() -> *mut Object {
    io(Runtime::new().map(external))
}

/// # Safety
/// Here and below, each `*const Object` is the live Lean object its `@[extern]` declares.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_webgpu_device_name(device: *const Object) -> *mut Object {
    io(Ok(string(&unsafe { handle::<Runtime>(device) }.name())))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_webgpu_session_load(
    device: *const Object,
    plan: *const Object,
) -> *mut Object {
    io(unsafe { handle::<Runtime>(device).load(str_of(plan)) }.map(external))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_webgpu_session_write(
    session: *const Object,
    input: usize,
    bytes: *const Object,
) -> *mut Object {
    io_unit(unsafe { handle::<Session>(session).write(input, bytes_of(bytes)) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_webgpu_session_run(session: *const Object) -> *mut Object {
    io_unit(unsafe { handle::<Session>(session) }.run())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glean_webgpu_session_read(
    session: *const Object,
    output: usize,
) -> *mut Object {
    let bytes = unsafe { handle::<Session>(session) }.read(output);
    io(bytes.map(|bytes| unsafe { glean_lean_byte_array(bytes.as_ptr(), bytes.len()) }))
}
