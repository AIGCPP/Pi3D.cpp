# Integrating Pi3D.cpp into a launcher

For a desktop launcher, run [`pi3d-server`](server-protocol.md) as a child process. The host chooses the GPU, resolves local weights, queues jobs and owns the output files.

## Support status

Pi3D.cpp 0.1.1 reconstructs one PNG or JPEG into a Y-up GLB with embedded PBR textures. The optional 768 × 768 PNG is a final preview, not a live stream. Both interfaces take file paths, not image buffers. Inference needs neither Python nor PyTorch.

## Supported models

| Model | `family` | Required weights |
|---|---|---|
| TRELLIS.2 | `trellis` | TRELLIS.2 INT8 ConvRot diffusion, both BF16 VAEs and DINOv3 |
| Pixal3D | `pixal` | Pixal3D INT8 ConvRot diffusion, the same VAEs and vision file, plus MoGe |

Require BiRefNet for JPEGs and fully opaque PNGs. A PNG with transparency supplies its own mask.

## Choosing the integration surface

- **Sidecar:** exchange JSON Lines over pipes. Use this when the host must recover from a GPU fault or return the entire CUDA context to the system.
- **[C library](c-api.md):** use blocking calls and callbacks when a native application can share the engine's process lifetime.
- **CLI:** use `pi3d probe` for installation checks and `pi3d image` to reproduce a single request. Do not parse human-readable progress from stderr as a protocol.

## System requirements

Release packages target Linux x86-64 with an NVIDIA GPU. The host supplies the driver, standard C/C++ runtime libraries, libpng16 and zlib. There is no CPU inference fallback.

## Getting the binaries

Follow the [download and build instructions](../README.md). Verify the selected `.tar.gz` or `.zip` against `SHA256SUMS` from the same release. Extract into a fresh directory and check it before switching the active installation.

### Package contents

Keep `bin/pi3d`, `bin/pi3d-server` and the adjacent `lib/` tree together. The latter includes `libpi3d.so.1` and TurboJPEG 3. Native consumers also need `include/pi3d/pi3d.h` and, for CMake, `lib/cmake/Pi3D/`.

## Model files

Pass the root directory as `model`. A full installation for both families looks like this:

```text
models/
  diffusion_models/trellis_2_int8_convrot.safetensors
  diffusion_models/pixal3d_int8_convrot.safetensors
  vae/trellis_2_shape_vae_bf16.safetensors
  vae/trellis_2_texture_vae_bf16.safetensors
  clip_vision/dino_v3_L_naf_fp32.safetensors
  geometry_estimation/moge_2_vitl_normal_fp16.safetensors
  background_removal/birefnet.safetensors
```

For weights stored elsewhere, map each canonical basename to its absolute path in `load.weights`, supply a `pi3d_weight` array in C, or repeat `--weight BASENAME=ABSOLUTE_PATH` on the CLI. Only override files for the selected family. `inspect` identifies a file by its tensors; `loadable:true` does not verify every layer or replace a download checksum.

## Performance

PiCreation ran each model once through `pi3d-server` on Arch Linux (RTX 4090 Laptop, CUDA 13.5). Both runs used the same steam engine PNG, seed 42, resolution 1024, texture 2048, default fill and face target, and a 3072 MiB engine budget.

| Model | Elapsed | Peak process VRAM sampled with NVML |
|---|---:|---:|
| TRELLIS.2 | 242.3 s | 2728 MiB |
| Pixal3D | 182.7 s | 2412 MiB |

These measurements do not establish that either job fits a physical 3 GiB GPU.

**VRAM budgets.** Start with `vram_budget_bytes: 0` (automatic). For a shared GPU, convert a MiB setting to bytes by multiplying by 1,048,576. The budget covers engine allocations, not the CUDA context or library allocations. `check` leaves 256 MiB of free memory aside and applies any lower budget. It checks the structure pass, not the peak: later sparse passes and decoding depend on the generated geometry.

A tight cap can move [sparse decoder features](../ARCHITECTURE.md#shape-repainting-and-export) to host RAM without reducing the resolution. Large shapes can then need several extra GiB of host RAM and take longer to decode. This memory is separate from the optional `preload` cache. Cell indices, weights and working tiles still need to fit on the GPU.

## Picking the build: cu12 or cu13

Choose `cu13` for a driver compatible with the CUDA 13.3.1 build, or `cu12` for CUDA 12.8.1. Prefer the full archive, as PiCreation does. Choose `-system-cuda` only if the loader can already find compatible CUDA runtime, cuBLAS and cuBLASLt libraries for that major.

`pi3d-server --version` checks startup, not GPU execution. `pi3d probe` runs a kernel on device 0.

## Driving the sidecar

1. Start `pi3d-server --parent-pid PID` with the launcher's PID. Keep stdin open, read stdout by line and drain stderr separately. Match replies and events by request ID.
2. Send `hello` with `protocol_version:2` and `devices:true`. Verify required capabilities and `supported` on the exact device index the host reserves (0 in PiCreation).
3. After acquiring the GPU, recheck the selected files. Send `check` with the intended `load` and `generate` objects. Require `result.ok` and `result.planned` to be true. This writes nothing and does not change the loaded engine.
4. Send `load` if the configuration or file identities changed, even when paths stayed the same. Wait for `loaded:true`. A failed replacement leaves the previous engine loaded.
5. Subscribe to events **before** awaiting `generate` acceptance. `accepted:true` and `done` can arrive in one read. Display `progress.phase` and `fraction`. Queue the next job until `done`.
6. To cancel, target the job ID in `cancel.params.id`. Drain both the acknowledgement and `done`: cancellation can race with success. Use `done.status` for the outcome.

### Fast switching

`preload` caches a bounded prefix of diffusion weights in host RAM. When idle, `release` keeps the engine and returns one reply, not `done`. Use `keep_host_copy:false` to drop the cache. `unload` destroys the engine. Neither resets CUDA; send `shutdown` and wait for exit when another backend needs the GPU.

## Using the library directly

Link `Pi3D::pi3d` as in the [installed SDK consumer](../examples/consumer-cmake/). Run one job per engine on a worker thread. Check the JSON `ok` field even when `pi3d_check` returns `PI3D_OK`. See the [C example](../examples/c/minimal.c) for initialization, progress and result ownership.

## Settings to expose in the launcher

- Use `hello.values` for family, shape resolution and texture size. Keep these separate from preview dimensions. Offer subject `fill` (0.5–1), a positive triangle target (`faces`) and a 32-bit unsigned seed.
- Accept images with each side 32–8192 pixels and at most 4096 × 4096 pixels total. Allocate a private job directory and distinct, unused output paths. PiCreation keeps `scene.glb` as the asset and `render.png` as its preview.
- For repainting, save `stages` to a new directory on the first run. Later pass that directory as `reuse`, not the GLB. Keep the original family, resolution and face target. Do not send both options together.

## Reports and diagnostics

Only publish results after `done.status` is `ok` and the requested files are present and nonempty. Keep `report.seed_used` with the asset. If cleanup fails, restart the child without discarding a verified result.

| Failure | Host action |
|---|---|
| `check` returns `ok:false` | Read `refused_by` and `error` to distinguish load problems from generation settings. |
| Request error or `done.status:error` | Use `error.code`. Correct paths, weights or settings before retrying. Redact paths from messages and stderr. |
| `out_of_memory` | Check host RAM, free VRAM and the configured cap. Offer 512 resolution for a new reconstruction. |
| Unexpected EOF or timeout | Stop the child, invalidate the cached load state and repeat the handshake before another job. |

### Integration checks

From the source root, set `PI3D` to the extracted package directory. The first check hides GPUs. The second also needs compatible weights, an input and a supported GPU; it tests cancellation, reconstruction, GLB contents and preview dimensions.

```sh
python3 tests/server/protocol.py "$PI3D/bin/pi3d-server"
python3 tests/server/protocol.py "$PI3D/bin/pi3d-server" --model models --image input.png --family trellis
```

## Versioning

Require [server protocol **2**](server-protocol.md) and [C ABI **1**](c-api.md). The CLI's `probe` JSON has its own `protocol:1`; it is not the sidecar handshake.

## Licensing and redistribution

Preserve `share/licenses/pi3d/`, including the CUDA EULA for bundled builds. Model weights are separate and have their own terms. See [third-party notices](../THIRD_PARTY_NOTICES.md).
