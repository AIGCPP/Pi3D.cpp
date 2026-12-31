#ifndef PI3D_PI3D_H
#define PI3D_PI3D_H

#include <stddef.h>
#include <stdint.h>

#define PI3D_VERSION_MAJOR 0
#define PI3D_VERSION_MINOR 1
#define PI3D_VERSION_PATCH 1
#define PI3D_ABI_VERSION 1
#define PI3D_PROTOCOL_VERSION 2
#if defined(_WIN32)
#  ifdef PI3D_BUILDING_LIBRARY
#    define PI3D_API __declspec(dllexport)
#  else
#    define PI3D_API __declspec(dllimport)
#  endif
#else
#  define PI3D_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

/* ABI 1: 64-bit platforms, UTF-8 paths, all sizes in bytes. Initialize structs before use.
 * Fields grow only at the end. A result owns its strings independently of the engine. */
typedef int32_t pi3d_status;
enum {
    PI3D_OK = 0, PI3D_CANCELLED = 1,
    PI3D_ERR_INVALID_ARGUMENT = -1, PI3D_ERR_ABI_MISMATCH = -2, PI3D_ERR_NOT_SUPPORTED = -3,
    PI3D_ERR_BUSY = -4, PI3D_ERR_OUT_OF_MEMORY = -5, PI3D_ERR_MODEL = -6, PI3D_ERR_IO = -7,
    PI3D_ERR_CUDA = -8, PI3D_ERR_INTERNAL = -9
};
typedef struct pi3d_engine pi3d_engine;
typedef struct pi3d_result pi3d_result;
typedef struct pi3d_weight {
    const char* name;
    const char* path;
} pi3d_weight;
typedef struct pi3d_engine_params {
    size_t struct_size;
    const char* family; /* trellis or pixal */
    const char* model;  /* models root */
    const pi3d_weight* weights; /* optional canonical basenames and absolute path overrides */
    size_t weight_count;
    uint64_t vram_budget_bytes; /* engine allocations only; 0 = automatic */
    int32_t device;
    uint32_t reserved;
} pi3d_engine_params;
typedef struct pi3d_progress {
    size_t struct_size;
    const char* phase;
    int32_t step;
    int32_t total_steps;
    double fraction;
    double elapsed_seconds;
} pi3d_progress;
/* Called on the generating thread. Return nonzero to cancel. Do not throw or destroy the engine here. */
typedef int32_t (*pi3d_progress_fn)(const pi3d_progress*, void* user);
typedef struct pi3d_gen_params {
    size_t struct_size;
    const char* image;
    const char* output;
    const char* preview_output;
    const char* stages;
    const char* reuse; /* saved cells and shape samples, for painting */
    double fill;
    uint32_t seed;
    uint32_t resolution;
    uint32_t texture;
    uint32_t faces;
    pi3d_progress_fn progress;
    void* user;
} pi3d_gen_params;
typedef struct pi3d_device_info {
    size_t struct_size;
    uint64_t total_bytes;
    uint64_t free_bytes;
    int32_t index;
    int32_t device_count;
    int32_t major;
    int32_t minor;
    char name[256];
} pi3d_device_info;

PI3D_API const char* pi3d_version(void);
PI3D_API int32_t pi3d_abi_version(void);
PI3D_API const char* pi3d_status_string(pi3d_status status);
/* Valid up to the next failure on this thread. */
PI3D_API const char* pi3d_last_error_message(void);
PI3D_API pi3d_status pi3d_probe_device(int32_t index, pi3d_device_info* info);
PI3D_API pi3d_status pi3d_engine_params_init(pi3d_engine_params* params, size_t size);
PI3D_API pi3d_status pi3d_gen_params_init(pi3d_gen_params* params, size_t size);
PI3D_API pi3d_status pi3d_gen_params_validate(const pi3d_gen_params* params);
/* Inspect and check never create outputs. A completed check returns PI3D_OK even for a refused
 * configuration: read ok, refused_by and error in the JSON report before submitting a generation. */
PI3D_API pi3d_status pi3d_inspect_file(const char* path, pi3d_result** result);
PI3D_API pi3d_status pi3d_check(const pi3d_engine_params* engine, const pi3d_gen_params* gen, pi3d_result** result);
PI3D_API pi3d_status pi3d_engine_create(const pi3d_engine_params* params, pi3d_engine** engine);
/* One active job per engine. Preload caches a bounded prefix of the diffusion weights in host memory. */
PI3D_API pi3d_status pi3d_engine_preload(pi3d_engine* engine, uint64_t host_budget_bytes, pi3d_result** result);
PI3D_API pi3d_status pi3d_generate(pi3d_engine* engine, const pi3d_gen_params* params, pi3d_result** result);
PI3D_API pi3d_status pi3d_engine_release(pi3d_engine* engine, int32_t keep_host_copy, pi3d_result** result);
/* Cancellation is thread-safe; PI3D_ERR_BUSY means there is no active operation to cancel.
 * Stop starting new calls before free; free waits for active work. */
PI3D_API pi3d_status pi3d_cancel(pi3d_engine* engine);
PI3D_API void pi3d_engine_free(pi3d_engine* engine);
PI3D_API uint32_t pi3d_result_seed(const pi3d_result* result);
PI3D_API const char* pi3d_result_report_json(const pi3d_result* result);
PI3D_API void pi3d_result_free(pi3d_result* result);
#ifdef __cplusplus
}
#endif
#endif
