// Lean's `@[extern]` entry points for `Glean.Lower.WebGPU`, over the C ABI in `ffi.rs`.
#include <lean/lean.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct GleanRuntime GleanRuntime;
typedef struct GleanSession GleanSession;

extern const char *glean_rt_last_error(void);
extern GleanRuntime *glean_rt_runtime_new(void);
extern void glean_rt_runtime_free(GleanRuntime *runtime);
extern const char *glean_rt_runtime_name(const GleanRuntime *runtime);
extern GleanSession *glean_rt_session_new(const GleanRuntime *runtime, const uint8_t *json,
                                          size_t len);
extern void glean_rt_session_free(GleanSession *session);
extern bool glean_rt_session_write(const GleanSession *session, size_t input,
                                   const uint8_t *bytes, size_t len);
extern bool glean_rt_session_run(const GleanSession *session);
extern size_t glean_rt_session_output_size(const GleanSession *session, size_t output);
extern bool glean_rt_session_read(const GleanSession *session, size_t output, uint8_t *bytes,
                                  size_t len);

static void runtime_finalize(void *runtime) { glean_rt_runtime_free(runtime); }
static void session_finalize(void *session) { glean_rt_session_free(session); }
static void no_children(void *object, b_lean_obj_arg f) {
  (void)object;
  (void)f;
}

static lean_external_class *runtime_class = NULL;
static lean_external_class *session_class = NULL;

static lean_external_class *class_of(lean_external_class **slot, void (*finalize)(void *)) {
  if (*slot == NULL) *slot = lean_register_external_class(finalize, no_children);
  return *slot;
}

static lean_obj_res last_error(void) {
  return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(glean_rt_last_error())));
}

static lean_obj_res done(bool ok) {
  return ok ? lean_io_result_mk_ok(lean_box(0)) : last_error();
}

static GleanRuntime *runtime_of(b_lean_obj_arg device) { return lean_get_external_data(device); }
static GleanSession *session_of(b_lean_obj_arg session) {
  return lean_get_external_data(session);
}

LEAN_EXPORT lean_obj_res glean_webgpu_device_create(lean_obj_arg world) {
  (void)world;
  GleanRuntime *runtime = glean_rt_runtime_new();
  if (runtime == NULL) return last_error();
  return lean_io_result_mk_ok(
      lean_alloc_external(class_of(&runtime_class, runtime_finalize), runtime));
}

LEAN_EXPORT lean_obj_res glean_webgpu_device_name(b_lean_obj_arg device, lean_obj_arg world) {
  (void)world;
  return lean_io_result_mk_ok(lean_mk_string(glean_rt_runtime_name(runtime_of(device))));
}

LEAN_EXPORT lean_obj_res glean_webgpu_session_load(b_lean_obj_arg device, b_lean_obj_arg plan,
                                                   lean_obj_arg world) {
  (void)world;
  GleanSession *session = glean_rt_session_new(
      runtime_of(device), (const uint8_t *)lean_string_cstr(plan), lean_string_size(plan) - 1);
  if (session == NULL) return last_error();
  return lean_io_result_mk_ok(
      lean_alloc_external(class_of(&session_class, session_finalize), session));
}

LEAN_EXPORT lean_obj_res glean_webgpu_session_write(b_lean_obj_arg session, size_t input,
                                                    b_lean_obj_arg bytes, lean_obj_arg world) {
  (void)world;
  return done(glean_rt_session_write(session_of(session), input, lean_sarray_cptr(bytes),
                                     lean_sarray_size(bytes)));
}

LEAN_EXPORT lean_obj_res glean_webgpu_session_run(b_lean_obj_arg session, lean_obj_arg world) {
  (void)world;
  return done(glean_rt_session_run(session_of(session)));
}

LEAN_EXPORT lean_obj_res glean_webgpu_session_read(b_lean_obj_arg session, size_t output,
                                                   lean_obj_arg world) {
  (void)world;
  size_t size = glean_rt_session_output_size(session_of(session), output);
  if (size == SIZE_MAX) return last_error();
  lean_object *bytes = lean_alloc_sarray(1, size, size);
  if (!glean_rt_session_read(session_of(session), output, lean_sarray_cptr(bytes), size)) {
    lean_dec(bytes);
    return last_error();
  }
  return lean_io_result_mk_ok(bytes);
}
