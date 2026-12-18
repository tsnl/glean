// `Glean.Lower.WebGPU`'s `@[extern]` entry points, over the Rust runtime's C ABI.
#include <glean.h>
#include <lean/lean.h>

static void runtime_finalize(void *runtime) { glean_runtime_free(runtime); }
static void session_finalize(void *session) { glean_session_free(session); }
static void no_children(void *handle, b_lean_obj_arg f) {
  (void)handle;
  (void)f;
}

static lean_external_class *runtime_class = NULL;
static lean_external_class *session_class = NULL;

static lean_obj_res external(lean_external_class **class, void (*finalize)(void *), void *handle) {
  if (*class == NULL) *class = lean_register_external_class(finalize, no_children);
  return lean_alloc_external(*class, handle);
}

static lean_obj_res io_error(GleanError *error) {
  lean_object *message = lean_mk_string(glean_error_message(error));
  glean_error_free(error);
  return lean_io_result_mk_error(lean_mk_io_user_error(message));
}

static lean_obj_res io_unit(GleanError *error) {
  return error ? io_error(error) : lean_io_result_mk_ok(lean_box(0));
}

lean_obj_res glean_webgpu_device_create(void) {
  GleanRuntime *runtime;
  GleanError *error = glean_runtime_new(&runtime);
  if (error) return io_error(error);
  return lean_io_result_mk_ok(external(&runtime_class, runtime_finalize, runtime));
}

lean_obj_res glean_webgpu_device_name(b_lean_obj_arg device) {
  return lean_io_result_mk_ok(lean_mk_string(glean_runtime_name(lean_get_external_data(device))));
}

lean_obj_res glean_webgpu_session_load(b_lean_obj_arg device, b_lean_obj_arg plan_json) {
  GleanSession *session;
  GleanError *error = glean_session_new(lean_get_external_data(device),
                                        lean_string_cstr(plan_json),
                                        lean_string_size(plan_json) - 1, &session);
  if (error) return io_error(error);
  return lean_io_result_mk_ok(external(&session_class, session_finalize, session));
}

lean_obj_res glean_webgpu_session_write(b_lean_obj_arg session, size_t input,
                                        b_lean_obj_arg bytes) {
  return io_unit(glean_session_write(lean_get_external_data(session), input,
                                     lean_sarray_cptr(bytes), lean_sarray_size(bytes)));
}

lean_obj_res glean_webgpu_session_run(b_lean_obj_arg session) {
  return io_unit(glean_session_run(lean_get_external_data(session)));
}

lean_obj_res glean_webgpu_session_read(b_lean_obj_arg session, size_t output) {
  size_t size;
  GleanError *error = glean_session_output_size(lean_get_external_data(session), output, &size);
  if (error) return io_error(error);
  lean_object *bytes = lean_alloc_sarray(1, size, size);
  error = glean_session_read(lean_get_external_data(session), output, lean_sarray_cptr(bytes),
                             size);
  if (error) {
    lean_dec(bytes);
    return io_error(error);
  }
  return lean_io_result_mk_ok(bytes);
}
