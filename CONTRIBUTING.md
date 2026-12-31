# Contributing

Start with the relevant section of [the architecture guide](ARCHITECTURE.md). For changes visible to
applications, check the [C API](docs/c-api.md) and [sidecar protocol](docs/server-protocol.md).

## Build and test

Run from the source root on Linux x86-64. Use the [source build dependencies](README.md#build-from-source)
and Python 3 for the sidecar tests. The `dev` preset builds in Release mode for compute capability 8.9.
For another GPU, add `-DCMAKE_CUDA_ARCHITECTURES=<cc>` at configure time. The CPU tests need the CUDA
toolkit to build but no GPU or weights to run.

```sh
cmake --preset dev && cmake --build --preset dev
CUDA_VISIBLE_DEVICES='' ctest --test-dir build/dev -L '^cpu$' --no-tests=error --output-on-failure
```

Pick the checks that exercise your change:

- **CUDA kernels.** List the [GPU tests](cmake/modules/test_labels.cmake), then run the affected cases
  on a supported GPU. These use synthetic inputs. For example, to check attention:

  ```sh
  ctest --test-dir build/dev -N -L '^gpu$'
  ctest --test-dir build/dev -L '^gpu$' -R '^attention$' --no-tests=error --output-on-failure
  ```

- **End-to-end generation.** With [local weights](docs/integration.md#model-files) in `models/` and an `input.png`,
  run the [protocol client](tests/server/protocol.py). It checks preflight, preload, cancellation, a 512
  reconstruction and the GLB and PNG preview. Use `--family pixal` for Pixal3D. To inspect the outputs,
  add `--out-dir` with a fresh directory.

  ```sh
  python3 tests/server/protocol.py build/dev/pi3d-server --family trellis --model models --image input.png
  ```

- **Structure prediction and sampling.** For both families, [the parity script](tools/reference/parity.sh)
  compares automatic and 512 MiB runs byte for byte, then compares native tensors with a Python reference.
  Set `COMFY_ROOT` to a local ComfyUI checkout with TRELLIS.2 support and put its `python` on `PATH`.
  The reference needs CUDA, both diffusion models, DINOv3, MoGe and BiRefNet, even for a transparent PNG.

  ```sh
  out=$(mktemp -d) &&
    bash tools/reference/parity.sh build/dev/pi3d "$COMFY_ROOT" models input.png "$out/parity"
  ```

- **SDK and packaging.** Install into a fresh prefix. `dev` uses system CUDA, so make the matching shared
  libraries available to the loader or set `CUDA_PATH` to the toolkit root. The [package check](.github/scripts/check_package.py)
  checks the exports, runtime links, versions, handshake and [standalone consumer](examples/consumer-cmake).
  Use `12` instead of `13` for CUDA 12.

  ```sh
  prefix=$(mktemp -d) && cmake --install build/dev --prefix "$prefix" &&
    python3 .github/scripts/check_package.py --prefix "$prefix" --cuda-major 13 --system-cuda
  ```

[CI](.github/workflows/build.yml) builds and checks both package variants for CUDA 12 and 13. It has no
GPU. Report skips separately from passes. If you cannot run an affected GPU path, name the device or
model run you need help with in the pull request.

## Branches

Branch from `main`. Use a prefix that describes the change: `feat/`, `fix/`, `perf/`, `refactor/`, `docs/`,
`ci/` or `test/`. Use `release/X.Y.Z` for a version bump.

## Commits

Use `area: what changes` in the imperative, without a final period. For example:

```text
kernels: reuse idle scratch for long attention rows
server: reject a preview path that matches the GLB
```

Explain why in the body, including any speed or memory trade-off.

## Pull requests

Open a pull request against `main`. Explain the constraint behind the change and what must keep working.
For a fix, give a case that fails before and passes after. For a new path, compare it with the old one and
exercise a boundary, such as a budget that forces two layers to share a weight slot. For an interface
change, show how an existing caller behaves. Update the affected guide and regression test together.
Keep model files, generated stages and private inputs out of the pull request.

### Performance and quality

For a hot path, follow the [benchmark protocol](bench/README.md). Report before and after timings for the
affected stage and the whole job, peak VRAM and any shift to host memory. For an exact optimization,
compare the affected tensors byte for byte; a similar preview is not evidence of equality. For an intentional
approximation, name the reference, metric and observed error, and check the default path with it disabled.

## Releases

1. Open a `release/X.Y.Z` pull request. Set `PI3D_VERSION_MAJOR`, `PI3D_VERSION_MINOR` and
   `PI3D_VERSION_PATCH` in [the public header](include/pi3d/pi3d.h) and update versioned examples.
   CMake and the release scripts read the header. The ABI and protocol versions are separate.
2. After merge, wait for a successful [CI run](.github/workflows/ci.yml) on the exact commit on `main`.
   A pull request run does not satisfy the [release gate](.github/scripts/release_gate.sh). To rehearse,
   dispatch [the release workflow](.github/workflows/release.yml) with `dry_run` checked and inspect
   `release-assets`. A dispatch never publishes.
3. Push a new `vX.Y.Z` tag on that commit to publish, or `vX.Y.Z-rcN` (`N` starts at 1) for a pre-release
   before the final tag. Candidate binaries and filenames use `X.Y.Z`. The workflow rejects moved tags
   and existing releases. Check that the release contains `SHA256SUMS` and eight Linux x86-64 archives:
   `cu12` and `cu13`, each bundled and `-system-cuda`, in both `.tar.gz` and `.zip` formats.
