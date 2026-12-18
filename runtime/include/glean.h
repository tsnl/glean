// The C ABI of Glean's Rust runtime: load a plan's JSON on a WebGPU device of the runtime's own,
// upload inputs, run, and read outputs back.
//
// A call that can fail returns NULL on success, or an error the caller frees with
// `glean_error_free`. Handles are freed with their `_free` function; a session may outlive the
// runtime it was loaded on.
#ifndef GLEAN_H
#define GLEAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GleanRuntime GleanRuntime;
typedef struct GleanSession GleanSession;
typedef struct GleanError GleanError;

const char *glean_error_message(const GleanError *error);
void glean_error_free(GleanError *error);

GleanError *glean_runtime_new(GleanRuntime **runtime);
void glean_runtime_free(GleanRuntime *runtime);
// The adapter's name, which lives as long as `runtime`.
const char *glean_runtime_name(const GleanRuntime *runtime);

GleanError *glean_session_new(
    const GleanRuntime *runtime, const char *plan_json, size_t len, GleanSession **session);
void glean_session_free(GleanSession *session);
// Upload `len` bytes, a multiple of 4, to the start of input `input`.
GleanError *glean_session_write(
    const GleanSession *session, size_t input, const uint8_t *bytes, size_t len);
GleanError *glean_session_run(const GleanSession *session);
GleanError *glean_session_output_size(const GleanSession *session, size_t output, size_t *size);
// Read output `output` into `bytes`, which is `glean_session_output_size` long.
GleanError *glean_session_read(
    const GleanSession *session, size_t output, uint8_t *bytes, size_t len);

#ifdef __cplusplus
}
#endif

#endif
