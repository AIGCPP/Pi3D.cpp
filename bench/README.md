# Benchmarks

Use [pi3d_profile](profile.cpp) to isolate self-attention or shape decoding. Use
[pi3d_vram_trial](vram_trial.cpp) to measure a whole CLI or sidecar process, including CUDA overhead.
The two tools report different peaks.

## Build

From the source root, use the [development build dependencies](../CONTRIBUTING.md#build-and-test) plus
NVML headers and a linkable NVIDIA Management Library. Run on Linux x86-64 with an NVIDIA driver and
GPU. The `dev` preset targets compute capability 8.9; override `CMAKE_CUDA_ARCHITECTURES` if needed.

```sh
cmake --preset dev -B build/bench -DPI3D_BUILD_BENCHMARKS=ON
cmake --build build/bench --target pi3d_profile pi3d_vram_trial pi3d pi3d-server
build/bench/pi3d probe
```

## Scenarios

### Self-attention

No weights are needed. Compare compact scratch with the space available when reusing idle MLP buffers.
Use the same token count (1–65536) for both. For example, 8193 exercises the long-row path just above
8192 tokens:

```sh
build/bench/pi3d_profile attention 8193
build/bench/pi3d_profile attention 8193 arena
```

Each invocation warms up three times, then reports the median of five device-synchronized calls
(`median_ms`), `tokens`, `scratch_bytes` and `peak_bytes`. This measures self-attention, not a sampling
step or cross-attention. Check numerical results separately with the `attention` test.

### Shape decoder

With [local weights](../docs/integration.md#model-files) in `models/` and an `input.png`, save stages once and
reuse the **same** directory for both revisions. `pi3d image` prepares the inputs; it is not part of
the decoder measurement.

```sh
run=$(mktemp -d) &&
  build/bench/pi3d image trellis models input.png "$run/model.glb" \
    --seed 42 --resolution 1024 --texture 2048 --stages "$run/stages" &&
  build/bench/pi3d_profile shape models/vae/trellis_2_shape_vae_bf16.safetensors "$run/stages"
```

`shape` reads `1024-cells.safetensors` and `1024-slat.safetensors` and reports the decoded field's
`cells`, `peak_bytes` and `decode_ms`. The timer covers one shape decode including parameter transfers
and the return of host tensors, not the input file reads or meshing. A 512-only run lacks these inputs.
In both profiler modes,
`peak_bytes` is the high-water mark of live allocations tracked through the linked engine's `cudaMalloc`
and `cudaFree` calls. It excludes the CUDA context and internal cuBLAS buffers.

### Process VRAM and wall time

Pass a positive limit in MiB and an **absolute** executable path. Use a fresh output path for each run.
This example gives the engine a 3072 MiB allocation budget and the monitor a separate 4096 MiB limit:

```sh
run=$(mktemp -d) &&
  build/bench/pi3d_vram_trial 4096 "$PWD/build/bench/pi3d" image trellis models input.png "$run/model.glb" \
    --seed 42 --resolution 1024 --texture 2048 --vram-mib 3072
```

For a [sidecar session](../docs/server-protocol.md), launch the monitor in place of the server:

```sh
build/bench/pi3d_vram_trial 4096 "$PWD/build/bench/pi3d-server"
```

Send `load` and `generate` through the protocol, wait for `done` and send `shutdown`. Set the engine
budget in `load` (`vram_budget_bytes: 3221225472` for 3072 MiB). For the CLI the monitor writes its final
JSON to stdout and routes child output to stderr. For `pi3d-server` it leaves stdin/stdout for the protocol
and writes its summary to stderr. Check `done.status` separately: a successful process exit does not prove
that generation succeeded.

- `elapsed_ms` covers the child process lifetime, including startup and any time waiting for requests.
  Automate sidecar requests for timing comparisons; do not time an interactive session as inference.
- `peak_bytes` is the largest sampled sum for the child PID across physical GPUs. `samples` counts polls.
  NVML is polled about every 8 ms and can miss short spikes. The monitor kills the child if a sample
  exceeds `budget_mib`; this is not a hard allocator cap or proof that a smaller card can run the job.
- Check `result` and `child_status`. Only `ok` passes. `over_budget` means the sampled limit was exceeded;
  `no_gpu_memory` means no positive usage was observed, not a zero-memory success. For `monitor_error`,
  check stderr and NVML access. For `child_failed`, inspect the engine diagnostics.

## Reporting a comparison

1. Give both revisions and exact commands. Fix the GPU, driver, CUDA toolkit, build flags and power profile.
   Avoid competing jobs and start runs at comparable temperatures.
2. Keep the model family and weight files, input image, seed, resolution, texture size, fill, face target,
   preview, stage writes and memory budgets fixed except for the variable under test.
3. Separate fresh processes from warm requests. Record filesystem cache state if known, host preload and
   stage reuse. Report warmups, repeat count, median and range; label a single observation as such.
4. Compare like measurements. Give stage and whole-job times where relevant, peak definition and units,
   and host RAM if work moved there. Report failures and the [output comparison](../CONTRIBUTING.md#performance-and-quality)
   alongside the timings. See [integration measurements](../docs/integration.md) for a sidecar example.
