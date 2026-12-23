// `Glean.Lower.WebGPU`'s `@[extern]` entry points, over the Rust runtime's C ABI.
#include <glean.h>
#include <lean/lean.h>
#include <stdlib.h>

static void runtime_finalize(void *runtime) { glean_runtime_free(runtime); }
static void session_finalize(void *session) { glean_session_free(session); }
static void buffer_finalize(void *buffer) { glean_buffer_free(buffer); }
static void no_children(void *handle, b_lean_obj_arg f) {
  (void)handle;
  (void)f;
}

static lean_external_class *runtime_class = NULL;
static lean_external_class *session_class = NULL;
static lean_external_class *buffer_class = NULL;

static lean_obj_res external(lean_external_class **class, void (*finalize)(void *), void *handle) {
  if (*class == NULL) *class = lean_register_external_class(finalize, no_children);
  return lean_alloc_external(*class, handle);
}

static lean_obj_res io_error(GleanError *error) {
  lean_object *message = lean_mk_string(glean_error_message(error));
  glean_error_free(error);
  return lean_io_result_mk_error(lean_mk_io_user_error(message));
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

lean_obj_res glean_webgpu_session_run(b_lean_obj_arg session, b_lean_obj_arg inputs,
                                      size_t output_count) {
  size_t input_count = lean_array_size(inputs);
  const GleanBuffer **given = malloc(input_count * sizeof *given);
  GleanBuffer **made = malloc(output_count * sizeof *made);
  for (size_t i = 0; i < input_count; i++)
    given[i] = lean_get_external_data(lean_array_get_core(inputs, i));
  GleanError *error =
      glean_session_run(lean_get_external_data(session), given, input_count, made, output_count);
  lean_object *result;
  if (error) {
    result = io_error(error);
  } else {
    lean_object *outputs = lean_alloc_array(output_count, output_count);
    for (size_t i = 0; i < output_count; i++)
      lean_array_set_core(outputs, i, external(&buffer_class, buffer_finalize, made[i]));
    result = lean_io_result_mk_ok(outputs);
  }
  free(given);
  free(made);
  return result;
}

lean_obj_res glean_webgpu_buffer_new(b_lean_obj_arg device, b_lean_obj_arg bytes) {
  GleanBuffer *buffer;
  GleanError *error = glean_buffer_new(lean_get_external_data(device), lean_sarray_cptr(bytes),
                                       lean_sarray_size(bytes), &buffer);
  if (error) return io_error(error);
  return lean_io_result_mk_ok(external(&buffer_class, buffer_finalize, buffer));
}

lean_obj_res glean_webgpu_buffer_read(b_lean_obj_arg buffer) {
  size_t size = glean_buffer_size(lean_get_external_data(buffer));
  lean_object *bytes = lean_alloc_sarray(1, size, size);
  GleanError *error =
      glean_buffer_read(lean_get_external_data(buffer), lean_sarray_cptr(bytes), size);
  if (error) {
    lean_dec(bytes);
    return io_error(error);
  }
  return lean_io_result_mk_ok(bytes);
}
