# Pi3D.cpp

Pi3D.cpp reconstructs one PNG or JPEG as a Y-up GLB with embedded base color, occlusion/roughness/metallic and normal maps. It runs TRELLIS.2 (`trellis`) or Pixal3D (`pixal`) locally on NVIDIA GPUs. Inference does not require Python or PyTorch.

Version **0.1.0** ships three entry points: [the CLI](#command-line) for individual files, [the C SDK](#c-sdk-abi-1) for in-process calls and [a JSON Lines sidecar](#json-lines-sidecar-protocol-2) for applications that manage a child process.

## Choose a package

From [GitHub Releases](https://github.com/AIGCPP/Pi3D.cpp/releases), get **one archive and `SHA256SUMS` from the same release**. Both `.tar.gz` and `.zip` contain the CLI, sidecar, shared library, header and CMake package.

- **Linux x86_64 only.** Choose `cu13` for a driver compatible with CUDA 13.3.1, or `cu12` for CUDA 12.8.1. Release builds target `sm_75`, `sm_80`, `sm_89`, `sm_90` and `sm_120`, with PTX for compute 12.0. Use `pi3d probe` to check the actual device.
- **Default:** `pi3d-0.1.0-linux-cu13-x86_64.tar.gz` (or `cu12`) bundles the CUDA runtime, cuBLAS and cuBLASLt. Choose the smaller `-system-cuda` variant only if the system loader can already find compatible versions of all three libraries for that CUDA major.
- Both variants include TurboJPEG 3. The host supplies the NVIDIA driver, standard Linux C/C++ runtime libraries, libpng16 and zlib. The [release build](.github/workflows/build.yml) uses Ubuntu 22.04 and GCC 12.

In the download directory, change `name` to match your archive. Extract only if the checksum passes. Keep `bin/` and `lib/` together.

```sh
name=pi3d-0.1.0-linux-cu13-x86_64
awk -v file="$name.tar.gz" '$2 == file' SHA256SUMS | sha256sum -c - &&
  tar -xzf "$name.tar.gz" && export PI3D="$PWD/$name"
"$PI3D/bin/pi3d" --version
"$PI3D/bin/pi3d-server" --version
"$PI3D/bin/pi3d" probe
```

`probe` runs a CUDA kernel on device 0 and reports memory in MiB. A version check alone does not establish GPU support. To compile instead, see [Build from source](#build-from-source).

## Local weights

Supply compatible safetensors files under one model root. Pi3D.cpp neither ships nor downloads weights. Use the diffusion file for your chosen family, both VAEs and the vision model. Pixal3D also needs MoGe. JPEGs and fully opaque PNGs need BiRefNet; a PNG with transparency supplies its own foreground mask.

```text
models/
  diffusion_models/trellis_2_int8_convrot.safetensors       # trellis
  diffusion_models/pixal3d_int8_convrot.safetensors         # pixal
  vae/trellis_2_shape_vae_bf16.safetensors
  vae/trellis_2_texture_vae_bf16.safetensors
  clip_vision/dino_v3_L_naf_fp32.safetensors
  geometry_estimation/moge_2_vitl_normal_fp16.safetensors   # pixal
  background_removal/birefnet.safetensors                   # opaque inputs
```

To use a file elsewhere, repeat `--weight BASENAME.safetensors=ABSOLUTE_PATH` once per override. Use the same canonical basenames and absolute paths in the SDK's `pi3d_weight` array or the sidecar's `load.weights` object.

## Command line

From a directory containing `models/` and `input.png`, choose **new** paths for the GLB, optional 768 × 768 PNG preview and optional stages directory:

```sh
"$PI3D/bin/pi3d" image trellis models input.png model.glb \
  --resolution 512 --texture 1024 --seed 42 --preview model.png --stages stages
"$PI3D/bin/pi3d" paint trellis models input.png stages repainted.glb \
  --resolution 512 --texture 2048 --seed 43
```

`paint` reuses the saved cells and shape samples, not the GLB. Match the original family, resolution and `--faces` target (default 180000). `--stages` also saves intermediate tensors and the foreground crop locally.

Shape resolution is 512 or 1024 (default, refines the 512 pass); texture size is 1024, 2048 (default) or 4096. `--fill` controls subject framing from 0.5 to 1. `--vram-mib` limits engine allocations, **not** the CUDA context or library allocations. The SDK and sidecar use `vram_budget_bytes` in bytes, with 0 for automatic budgeting. See `pi3d --help` for lower-level tensor and mesh commands.

## C SDK (ABI 1)

Include [`<pi3d/pi3d.h>`](include/pi3d/pi3d.h) and link `libpi3d.so.1` via `find_package(Pi3D CONFIG REQUIRED)` and `target_link_libraries(my_app PRIVATE Pi3D::pi3d)`. From the source root, build the [standalone C99 consumer](examples/c/main.c) against the extracted or installed SDK, without building the engine:

```sh
cmake -S examples/c -B build/consumer -DCMAKE_PREFIX_PATH="$PI3D"
cmake --build build/consumer
build/consumer/pi3d-example-c --version
build/consumer/pi3d-example-c trellis models input.png from-c.glb
```

1. Compare `pi3d_abi_version()` with `PI3D_ABI_VERSION`. Initialize parameters with `pi3d_engine_params_init` and `pi3d_gen_params_init`, passing each struct's `sizeof`. Paths are UTF-8. Read `pi3d_last_error_message()` on the failing thread before another failure.
2. Optionally call `pi3d_inspect_file` for one weight or `pi3d_check` for a request without writing outputs. A completed check can return `PI3D_OK` **and** JSON `ok:false`; read `refused_by` and `error`. A successful plan cannot guarantee that later, geometry-dependent allocations fit.
3. Call `pi3d_engine_create`, optionally `pi3d_engine_preload` to cache a bounded prefix of diffusion weights in host RAM, then `pi3d_generate`. Calls block; run one job per engine. Return nonzero from the progress callback or call `pi3d_cancel` from another thread. Wait for the call to return; `PI3D_CANCELLED` indicates cancellation. For `pi3d_cancel`, `PI3D_ERR_BUSY` means no job is active.
4. Read `pi3d_result_report_json` before `pi3d_result_free`. Free every returned result, including cancellation reports. Results outlive the engine.
5. While idle, `pi3d_engine_release` keeps the engine usable; pass `1` to keep the host cache or `0` to drop it. It does not reset the CUDA context. Stop issuing calls before `pi3d_engine_free`, which waits for active work. Never free the engine inside a callback.

## JSON Lines sidecar (protocol 2)

Launch `pi3d-server` with pipes, optionally adding `--parent-pid PID` to exit with the launcher. Send one UTF-8 JSON object per line on stdin (maximum 1 MiB per request). Read replies and events on stdout, diagnostics on stderr. No port is opened.

This handshake works without weights or a visible GPU:

```sh
"$PI3D/bin/pi3d-server" <<'JSONL'
{"id":1,"method":"hello","params":{"protocol_version":2,"devices":true}}
{"id":2,"method":"status"}
{"id":3,"method":"shutdown"}
JSONL
```

Check `result.protocol_version`, `result.abi_version` and `result.probe.devices`. For generation, start `"$PI3D/bin/pi3d-server"` interactively in the same directory as the CLI example. Send these lines **one at a time**, waiting for `result.ok:true` from `check` and `result.loaded:true` from `load`. Use a supported device index (default 0).

```jsonl
{"id":4,"method":"check","params":{"load":{"family":"trellis","model":"models"},"generate":{"image":"input.png","resolution":512,"texture":1024}}}
{"id":5,"method":"load","params":{"family":"trellis","model":"models","device":0}}
{"id":6,"method":"generate","params":{"image":"input.png","output":"sidecar.glb","preview_output":"sidecar.png","resolution":512,"texture":1024,"seed":42}}
```

- Match replies by `id`, not arrival order. A request returns `result` or `error` with `code` and `message`. `inspect` takes `{"path":"..."}`. `check` takes `load` and `generate` parameters without replacing the engine; only for `check` may `output` be omitted.
- `generate` and optional `preload` (`host_budget_bytes`, default 64 MiB) return `accepted:true`, then emit `progress` and a final `done` for that ID. Read `fraction` (0–1) for progress and `done.status` (`ok`, `error` or `cancelled`) for the outcome. `generate` accepts `fill`, `faces`, and either `stages` to save or `reuse` to repaint.
- Keep stdin open. Query `status` or send `{"id":7,"method":"cancel","params":{"id":6}}` during generation. `cancelling:true` acknowledges the request, not completion. Wait for `done` before another job, `release` or `unload`.
- `release` returns one reply and keeps the loaded engine. Set `keep_host_copy:false` to drop the host cache (default: keep). `unload` frees the engine. `shutdown` or EOF cancels active work and exits. See [the protocol client](tests/server.py) for a complete session.

## Build from source

Use CMake 3.28+, Ninja, a C++20 compiler, the matching CUDA toolkit (including cuBLAS and cuRAND headers), pkg-config, libpng development files, shared libturbojpeg 3+ and nlohmann/json 3.10+. CMake fetches pinned meshoptimizer and xatlas sources. Python 3 enables the sidecar test. See [the build workflow](.github/workflows/build.yml) for dependency versions and installation paths.

Run from the source root. Select `linux-cuda12` or `linux-cuda13` to match `nvcc`. If the license files are not in the [default locations](cmake/Install.cmake), set `PI3D_TURBOJPEG_LICENSE_DIR` (containing `LICENSE.md` and `README.ijg`), `PI3D_JSON_LICENSE` (`LICENSE.MIT`) and `PI3D_CUDA_EULA` (`EULA.txt`) with `-D` at configure time.

```sh
preset=linux-cuda13
export PI3D="$PWD/build/$preset/install"
cmake --preset "$preset"
cmake --build --preset "$preset"
CUDA_VISIBLE_DEVICES='' ctest --preset "$preset"
cmake --install "build/$preset" --prefix "$PI3D"
"$PI3D/bin/pi3d" probe
```

The presets bundle CUDA. For a system-CUDA install, add `-DPI3D_BUNDLE_CUDA=OFF` at configure time and install into a fresh prefix. The test presets exclude GPU tests. With a supported GPU and local weights, run `python3 tests/server.py "$PI3D/bin/pi3d-server" --model models --image input.png` to exercise cancellation, reconstruction and preview output.

## Licenses

Pi3D.cpp is licensed under [Apache-2.0](LICENSE). [NOTICE](NOTICE) lists third-party components; binary packages include their terms under `share/licenses/pi3d/`. Bundled CUDA libraries are covered by NVIDIA's CUDA Toolkit EULA. Model weights, including DINOv3, remain subject to their own licenses.
