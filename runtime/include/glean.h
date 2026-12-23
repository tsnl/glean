// The C ABI of Glean's Rust runtime: load a plan's JSON on a WebGPU device of the runtime's own,
// upload buffers, run the plan on them, and read back the buffers it makes.
//
// A call that can fail returns NULL on success, or an error the caller frees with
// `glean_error_free`. Handles are freed with their `_free` function; a session or a buffer may
// outlive the runtime it was made on.
#ifndef GLEAN_H
#define GLEAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GleanRuntime GleanRuntime;
typedef struct GleanSession GleanSession;
// The crate's `DeviceBuffer`. Rust that is built with the crate can take its `wgpu::Buffer`.
typedef struct GleanBuffer GleanBuffer;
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
// Run the plan on the contents of `inputs`, of which it writes none, and give each of its outputs a
// new buffer. The counts are those of the plan. Runs of one session take turns.
GleanError *glean_session_run(
    const GleanSession *session, const GleanBuffer *const *inputs, size_t input_count,
    GleanBuffer **outputs, size_t output_count);

// Upload `len` bytes, a positive multiple of 4, to a new buffer.
GleanError *glean_buffer_new(
    const GleanRuntime *runtime, const uint8_t *bytes, size_t len, GleanBuffer **buffer);
void glean_buffer_free(GleanBuffer *buffer);
size_t glean_buffer_size(const GleanBuffer *buffer);
// Read `buffer` into `bytes`, which is `glean_buffer_size` long.
GleanError *glean_buffer_read(const GleanBuffer *buffer, uint8_t *bytes, size_t len);

#ifdef __cplusplus
}
#endif

#endif
