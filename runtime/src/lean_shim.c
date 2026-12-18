// The parts of Lean's C API that `lean.h` defines inline, as functions `ffi.rs` can call.
#include <lean/lean.h>
#include <string.h>

extern void glean_webgpu_finalize(void *handle);

static void no_children(void *handle, b_lean_obj_arg f) {
  (void)handle;
  (void)f;
}

lean_obj_res glean_lean_ok(lean_obj_arg value) { return lean_io_result_mk_ok(value); }

lean_obj_res glean_lean_unit(void) { return lean_box(0); }

lean_obj_res glean_lean_error(lean_obj_arg message) {
  return lean_io_result_mk_error(lean_mk_io_user_error(message));
}

lean_obj_res glean_lean_external(void *handle) {
  static lean_external_class *class = NULL;
  if (class == NULL) class = lean_register_external_class(glean_webgpu_finalize, no_children);
  return lean_alloc_external(class, handle);
}

void *glean_lean_external_data(b_lean_obj_arg external) { return lean_get_external_data(external); }

const char *glean_lean_string_bytes(b_lean_obj_arg string, size_t *len) {
  *len = lean_string_size(string) - 1;
  return lean_string_cstr(string);
}

lean_obj_res glean_lean_byte_array(const uint8_t *bytes, size_t len) {
  lean_object *array = lean_alloc_sarray(1, len, len);
  memcpy(lean_sarray_cptr(array), bytes, len);
  return array;
}

const uint8_t *glean_lean_byte_array_bytes(b_lean_obj_arg array, size_t *len) {
  *len = lean_sarray_size(array);
  return lean_sarray_cptr(array);
}
