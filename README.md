# Pi3D (`Pi3D.cpp`)

[简体中文](README.zh-CN.md) · [Releases](https://github.com/AIGCPP/Pi3D.cpp/releases) · [Launcher integration](docs/integration.md) · [C API](docs/c-api.md) · [Server protocol](docs/server-protocol.md)

Turn one PNG or JPEG into a Y-up GLB with embedded PBR textures. Pi3D runs TRELLIS.2 and Pixal3D locally on NVIDIA GPUs. The CLI, C library and sidecar do not need Python, PyTorch or a running ComfyUI instance.

## Capabilities

- Reconstruct a single subject at 512 or 1024 grid resolution. Export base color, occlusion/roughness/metallic and tangent-space normal maps at 1024, 2048 or 4096 pixels.
- Use image alpha or remove the background with BiRefNet. Write an optional 768 × 768 preview. Save stages to repaint a shape without resampling it.
- Use `pi3d` for individual jobs, `pi3d-server` for a supervised JSON Lines process or `libpi3d.so.1` for in-process generation. Version **0.1.1** retains ABI 1 and protocol 2.

## Backends and releases

[Download a Linux x86-64 archive and its `SHA256SUMS`](https://github.com/AIGCPP/Pi3D.cpp/releases/tag/v0.1.1). Choose `cu12` or `cu13` for the installed NVIDIA driver. By default the archive includes the CUDA runtime and cuBLAS. Choose `-system-cuda` only if the loader can find the matching libraries. Neither package includes model weights. See [build selection and prerequisites](docs/integration.md).

```sh
name=pi3d-0.1.1-linux-cu13-x86_64
awk -v file="$name.tar.gz" '$2 == file' SHA256SUMS | sha256sum -c - &&
  tar -xzf "$name.tar.gz" && export PI3D="$PWD/$name"
"$PI3D/bin/pi3d" probe
```

Keep `bin/` and `lib/` together. With [the model files](docs/integration.md#model-files) under `models/`, use **new** paths for outputs and saved stages:

```sh
"$PI3D/bin/pi3d" image trellis models input.png scene.glb --preview render.png --stages shape --seed 42
"$PI3D/bin/pi3d" paint trellis models input.png shape repaint.glb --texture 1024 --seed 7
```

Use `pixal` for Pixal3D. `pi3d --help` lists the flags. `--vram-mib` limits engine allocations, not the CUDA context, library overhead or other applications.

## Benchmarks

[Measured reconstruction time and peak memory](docs/integration.md#performance) and [how to reproduce a comparison](bench/README.md). Output detail and memory use depend on the subject's geometry.

## Documentation

| Need | Start here |
| --- | --- |
| Integrate a launcher, choose a package or locate weights | [Integration guide](docs/integration.md) |
| Run a child process and handle progress, errors and cancellation | [Server protocol](docs/server-protocol.md) · [Protocol client](tests/server/protocol.py) |
| Embed the shared library | [C API](docs/c-api.md) · [Public header](include/pi3d/pi3d.h) · [Minimal C](examples/c/minimal.c) · [CMake consumer](examples/consumer-cmake/) |
| Work on the engine | [Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md) |

## Build from source

Use CMake 3.28+, Ninja, a C++20 compiler, CUDA with cuBLAS, pkg-config, libpng, shared libturbojpeg 3+ and nlohmann/json 3.10+. Tests need Python 3. CMake fetches pinned meshoptimizer and xatlas sources. The `dev` preset targets compute capability 8.9; override `CMAKE_CUDA_ARCHITECTURES` for another device.

```sh
cmake --preset dev
cmake --build --preset dev
ctest --preset dev -L cpu
build/dev/pi3d probe
```

For redistributable builds see [Contributing](CONTRIBUTING.md#build-and-test) and the [release workflow](.github/workflows/build.yml).

## Supported models

TRELLIS.2 (`trellis`) and Pixal3D (`pixal`) use INT8 ConvRot diffusion weights, DINOv3 features and BF16 shape and texture decoders. Pixal3D also uses MoGe. A matching filename alone does not make an arbitrary checkpoint compatible. See [model files and overrides](docs/integration.md#model-files).

## Community and contributors

[Report a reproducible problem](https://github.com/AIGCPP/Pi3D.cpp/issues) or follow the [contribution guide](CONTRIBUTING.md). Include the build, GPU, input settings and an example you have permission to share, not model weights or private project data.

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [third-party terms](THIRD_PARTY_NOTICES.md). Model weights retain their own licenses.
