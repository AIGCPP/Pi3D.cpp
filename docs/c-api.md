# Pi3D C API

[`<pi3d/pi3d.h>`](../include/pi3d/pi3d.h) is the public C99 interface to `libpi3d.so.1`. Use it to run Pi3D in your process. For a child process, see the [server protocol](server-protocol.md). For package selection and deployment, see the [integration guide](integration.md).

## Quick start

Set `PI3D` to the absolute path of an extracted release or install prefix, not its `lib/` directory. From the source root, build the [standalone consumer](../examples/consumer-cmake/) against that SDK:

```sh
cmake -S examples/consumer-cmake -B build-consumer -DCMAKE_PREFIX_PATH="$PI3D"
cmake --build build-consumer
ctest --test-dir build-consumer --output-on-failure
```

The `consumer` test runs `pi3d_consumer`, checks the ABI and prints the generation defaults. It needs the package's shared libraries, but no CUDA toolkit, GPU or weights. In your own CMake project, link the installed target:

```cmake
find_package(Pi3D 0.1 CONFIG REQUIRED)
add_executable(reconstruct main.c)
target_link_libraries(reconstruct PRIVATE Pi3D::pi3d)
```

The [CMake package](../cmake/Pi3DConfig.cmake.in) also sets `Pi3D_RUNTIME_DIR` to the installed `bin/` directory and `Pi3D_CUDA_MAJOR` to the CUDA major used for the build.

For reconstruction, use a supported GPU, [local weights](integration.md#model-files) under `models/`, an `input.png` and a **new** output path. This `main.c` runs one generation and reads the report after freeing the engine:

```c
#include <pi3d/pi3d.h>
#include <stdio.h>

int main(void) {
    if (pi3d_abi_version() != PI3D_ABI_VERSION) return 1;
    pi3d_engine_params config;
    pi3d_gen_params gen;
    pi3d_engine *engine = NULL;
    pi3d_result *result = NULL;
    pi3d_status s = pi3d_engine_params_init(&config, sizeof config);
    if (s == PI3D_OK) s = pi3d_gen_params_init(&gen, sizeof gen);
    if (s == PI3D_OK) {
        config.family = "trellis";
        config.model = "models";
        gen.image = "input.png";
        gen.output = "model.glb";
        s = pi3d_engine_create(&config, &engine);
    }
    if (s == PI3D_OK) s = pi3d_generate(engine, &gen, &result);
    if (s < 0) fprintf(stderr, "%s: %s\n", pi3d_status_string(s), pi3d_last_error_message());
    pi3d_engine_free(engine);
    if (result) puts(pi3d_result_report_json(result));
    pi3d_result_free(result);
    return s == PI3D_OK ? 0 : 1;
}
```

The in-tree [C example](../examples/c/minimal.c) (`pi3d_example_c`) also shows progress. Run it without arguments to probe device 0, or pass `trellis models input.png model.glb` to generate.

## Conventions

- **Versions.** `pi3d_version()` returns the loaded library's version string (for example, `0.1.1`). The [build](../cmake/version.cmake) reads the same `PI3D_VERSION_*` macros from the header. Compare `pi3d_abi_version()` with `PI3D_ABI_VERSION` (1) before passing structs. `PI3D_PROTOCOL_VERSION` (2) is for the sidecar, not the ABI.
- **Structs.** Initialize both parameter structs with their `*_init` functions and check the return status. Pass `sizeof` of the struct, not its pointer. See [ABI 1 sizes and offsets](#frozen-layout-abi-1).
- **Inputs.** Strings are NUL-terminated UTF-8, paths included. Keep input structs, arrays, strings and callback data valid until the call returns. The engine copies the configuration it retains; keep the weight files available and unchanged while using it.
- **Outputs.** Pass a non-NULL address for every `pi3d_engine **` and `pi3d_result **`. The call clears the slot first; it does not free a previous handle. Free each returned handle once, including [cancellation results](#results).
- **Errors.** `pi3d_status_string(s)` returns the symbolic name or `PI3D_UNKNOWN_STATUS`. Version and status names are static strings. For a negative status, read `pi3d_last_error_message()` on the failing thread. Its buffer is never NULL and lasts until the next failure on that thread. Success and cancellation do not clear it. Do not free strings returned by the library.

| `pi3d_status` | Value | Meaning |
|---|---:|---|
| `PI3D_OK` | 0 | Call completed. For inspection and check, read the JSON verdict. |
| `PI3D_CANCELLED` | 1 | The job stopped at a cancellation checkpoint. |
| `PI3D_ERR_INVALID_ARGUMENT` | -1 | Missing argument, invalid option, conflicting paths or existing output. |
| `PI3D_ERR_ABI_MISMATCH` | -2 | Unsupported struct size. |
| `PI3D_ERR_NOT_SUPPORTED` | -3 | Defined in ABI 1; no current C entry point returns it. |
| `PI3D_ERR_BUSY` | -4 | A job was refused because the engine is busy or closing. For `pi3d_cancel`, the engine is idle. |
| `PI3D_ERR_OUT_OF_MEMORY` | -5 | Host allocation failure, device allocation failure or engine budget exceeded. |
| `PI3D_ERR_MODEL` | -6 | Missing, malformed or mismatched weights during model validation. |
| `PI3D_ERR_IO` | -7 | File-system or I/O error, for example a missing input image. |
| `PI3D_ERR_CUDA` | -8 | No CUDA device, failed kernel probe or other CUDA error. |
| `PI3D_ERR_INTERNAL` | -9 | Other engine failures, for example a GLB over the export size limit. |

## Threading model

- Run **one job per engine**: `pi3d_generate`, `pi3d_engine_preload` and `pi3d_engine_release` block the calling thread. A second job on the same engine returns `PI3D_ERR_BUSY` rather than queuing.
- `pi3d_cancel(engine)` is thread-safe. `PI3D_OK` acknowledges a request to stop the active job, not completion. Cancellation is cooperative: a request after the last checkpoint may arrive too late. Wait for the job's return status. An idle cancel returns `PI3D_ERR_BUSY` and never cancels the next job.
- Stop starting calls, including cancellation, before `pi3d_engine_free(engine)`. It requests cancellation, waits for active work and destroys the engine. Never call it from that engine's callback. `pi3d_engine_free(NULL)` is safe.

## Engine

`pi3d_engine_params_init(&config, sizeof config)` sets `struct_size` and zeroes the remaining fields. Set `family` and `model` before calling `pi3d_engine_create(&config, &engine)`.

| `pi3d_engine_params` field | Meaning |
|---|---|
| `family` | `"trellis"` (TRELLIS.2) or `"pixal"` (Pixal3D). |
| `model` | Nonempty model root, required even with overrides. |
| `weights`, `weight_count` | Optional array of `pi3d_weight` pairs. Each `name` is a canonical basename for the selected family, each `path` an absolute file path. No duplicates; at most five roles for `trellis`, six for `pixal`. |
| `vram_budget_bytes` | Limit for engine allocations, not the CUDA context or external library allocations. `0` selects automatic budgeting. |
| `device` | Zero-based CUDA device index, default `0`. |
| `reserved` | Must be `0`. |

Creation checks the diffusion family and stages, both VAEs, vision weights, the Pixal3D camera weights and any supplied foreground weights, then probes the device. This is not a full inference pass: some layer checks happen only during generation. The engine keeps the diffusion file open and reads tensor data on demand.

### Preload and soft unload

- `pi3d_engine_preload(engine, host_budget_bytes, &result)` caches a prefix of the diffusion tensor data in **host RAM**, up to the smaller of the budget and the data size. Zero drops the cache. Resizing discards the previous prefix before reading the new one. Cancellation is checked between reads of up to 4 MiB; a partial prefix is not installed.
- `pi3d_engine_release(engine, keep_host_copy, &result)` keeps the engine usable. Pass `1` to retain the prefix or `0` to discard it; other values are invalid. There are no persistent device buffers to release. The CUDA context is unchanged.

## Generation

`pi3d_gen_params_init(&gen, sizeof gen)` sets `struct_size` and the defaults below. `pi3d_generate(engine, &gen, &result)` writes files, not in-memory mesh data. Use the files only on `PI3D_OK`.

| `pi3d_gen_params` field | Default | Meaning |
|---|---|---|
| `image` | NULL | Required PNG or JPEG, 32–8192 pixels per side and at most 16,777,216 pixels. A PNG with transparency supplies its mask; opaque inputs require BiRefNet. |
| `output` | NULL | New GLB path. May be omitted only for `pi3d_check`. The GLB size limit is 96 MiB. |
| `preview_output` | NULL | Separate new path for a 768 × 768 PNG preview. |
| `stages` | NULL | New directory for intermediate tensors, including the foreground crop. Files may remain after failure or cancellation. |
| `reuse` | NULL | Repaint from a previous stages directory, not a GLB. Mutually exclusive with `stages`. |
| `fill` | `1.0 / 1.1` | Subject framing, 0.5 to 1 inclusive. |
| `seed` | `42` | Any `uint32_t`, including zero. |
| `resolution` | `1024` | Shape resolution: `512` or `1024`. The latter refines the 512 pass. |
| `texture` | `2048` | Texture side in pixels: `1024`, `2048` or `4096`. |
| `faces` | `180000` | Positive triangle target, not an exact count. |
| `progress`, `user` | NULL | Optional `pi3d_progress_fn` and caller-owned context. |

Use NULL, not `""`, for omitted paths. For repainting, keep the original family, resolution and face target to preserve the shape. Pi3D reads `<resolution>-cells.safetensors` and `<resolution>-slat.safetensors` from `reuse`; it still needs `image` for texturing.

`pi3d_gen_params_validate(&gen)` checks the struct, options, path conflicts and that `image` is a regular file. It does not decode the image, open saved samples, test output writability, load models or probe CUDA. Use [check](#check) for a specific model and device.

### Callbacks

`int32_t progress(const pi3d_progress *p, void *user)` runs synchronously on the generating thread. Return `0` to continue or nonzero to cancel. Keep it short; do not throw or free the engine. Copy any data you need after the callback returns, including `p->phase`.

- `fraction` is overall progress from 0 to 1, not a time estimate. `elapsed_seconds` is time since the job started. The last callback need not reach 1; the call's return signals completion.
- `step` and `total_steps` are local to `phase`. Sampling phases report step 0 and then each completed step. Other phases report 0 of 1 on entry.
- Phases in order: `foreground`, `vision`, `structure`, `shape_512`, `shape_1024`, `decode`, `texture`, `texture_decode`, `uv`, `bake`, `preview`. Repainting skips structure and both shape passes. A 512 request skips `shape_1024`; `preview` requires `preview_output`.

## Results

`pi3d_result` owns its report independently of the engine and other results. `pi3d_result_report_json(result)` returns a borrowed string valid until `pi3d_result_free(result)`. `pi3d_result_seed(result)` returns the requested seed for check and generation, otherwise 0. With a NULL result the accessors return NULL and 0 respectively, and `pi3d_result_free(NULL)` is safe.

Generation, preload and release return a result on both `PI3D_OK` and `PI3D_CANCELLED`. All three report `cancelled`, `seconds` and `host_copy_bytes` (the prefix actually retained).

| Job | Additional JSON fields |
|---|---|
| Generation | `family`, `mode` (`image` or `paint`), `device`, `vram_budget_bytes`, `resolution`, `texture`, `faces`, `fill`, `seed_used`, `output` and, if requested, `preview_output`. Paths describe the request, not proof of completion. |
| Preload | `host_budget_bytes`, `vram_released_bytes` (0). |
| Release | `keep_host_copy`, `vram_released_bytes` (0), `note`. |

## File inspection

`pi3d_inspect_file(path, &result)` identifies a local weight file by tensor content, without an engine or GPU. A missing file returns `PI3D_ERR_IO`; a directory or empty path returns `PI3D_ERR_INVALID_ARGUMENT`. An unrecognized or malformed file can return **`PI3D_OK` with `loadable: false`**. Read `note` for the reason.

The report includes `path`, `file_bytes`, `tensors`, `kind`, `loadable` and `note`, plus `data_bytes` when the header was parsed. Kinds are `diffusion`, `shape_vae`, `texture_vae`, `vision`, `foreground`, `camera` and `unknown`. A loadable diffusion file also reports `family`, `quantization` (`int8_convrot256`) and `structure_min_bytes`. Identifying a component by its header does not validate every layer.

## Check

`pi3d_check(&config, &gen, &result)` takes **parameters**, not a live engine. It checks model loading and the device, then validates generation, reads any saved shape, decodes the image and checks the foreground requirement. It writes no outputs. Only this call accepts `gen.output = NULL`.

Check the C status first. For example, a wrong struct size returns `PI3D_ERR_ABI_MISMATCH` without a result. On **`PI3D_OK`**, parse the report before submitting work:

- `ok: false`: `planned` is false, `plan` is null and `refused_by` is `load` or `generate`. Show `error.code` and `error.message`, not the thread's last error.
- `ok: true`: `planned` is true. `plan` includes the settings, `image_width`, `image_height`, `foreground` (whether BiRefNet is needed), `available_bytes` and `structure_min_bytes` (0 for repainting). The check leaves 256 MiB of free device memory aside, then applies the requested cap. A passing plan does **not** guarantee that later sparse and decoder allocations fit: they depend on the generated cells.

## Device probe

Set `struct_size` yourself for this output struct. No engine or model files are needed:

```c
pi3d_device_info info = {.struct_size = sizeof info};
pi3d_status status = pi3d_probe_device(0, &info);
```

`pi3d_probe_device(index, &info)` enumerates CUDA devices and runs a small kernel on the requested device. On `PI3D_OK`, read `index`, `device_count`, `name`, compute capability (`major`, `minor`), `total_bytes` and `free_bytes`. Free memory is a snapshot, not a reservation.

A negative index or an index outside a nonempty device list is `PI3D_ERR_INVALID_ARGUMENT`. No visible device is `PI3D_ERR_CUDA`. If enumeration succeeded but the kernel failed, `device_count` is still available: probe the remaining indices separately. Do not treat enumeration alone as proof that the build can run on that GPU.

## Frozen layout (ABI 1)

ABI 1 uses 64-bit pointers and `size_t`, natural alignment and a 4-byte signed `pi3d_status`. `pi3d_engine` and `pi3d_result` are opaque. Fields grow only at the end, but this release accepts **only the exact sizes below**. Do not pack the structs. The [C ABI test](../tests/c/abi.c) checks the sizes and offsets against the public header.

| Struct | Bytes | Fields and byte offsets |
|---|---:|---|
| `pi3d_weight` | 16 | `name` 0, `path` 8 (array element, no `struct_size`) |
| `pi3d_engine_params` | 56 | `struct_size` 0, `family` 8, `model` 16, `weights` 24, `weight_count` 32, `vram_budget_bytes` 40, `device` 48, `reserved` 52 |
| `pi3d_gen_params` | 88 | `struct_size` 0, `image` 8, `output` 16, `preview_output` 24, `stages` 32, `reuse` 40, `fill` 48, `seed` 56, `resolution` 60, `texture` 64, `faces` 68, `progress` 72, `user` 80 |
| `pi3d_progress` | 40 | `struct_size` 0, `phase` 8, `step` 16, `total_steps` 20, `fraction` 24, `elapsed_seconds` 32 |
| `pi3d_device_info` | 296 | `struct_size` 0, `total_bytes` 8, `free_bytes` 16, `index` 24, `device_count` 28, `major` 32, `minor` 36, `name[256]` 40 |
