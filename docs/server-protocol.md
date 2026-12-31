# pi3d-server protocol (version 2)

`pi3d-server` runs the [C API](c-api.md) in a child process. The launcher sends **JSON lines over stdin/stdout**. Models, images and results stay on the local file system. See the [integration guide](integration.md) for deployment and [model files](integration.md#model-files).

```sh
pi3d-server                    # read requests on stdin
pi3d-server --parent-pid PID   # also exit if the launcher dies
pi3d-server --version          # pi3d-server 0.1.1 (protocol 2, ABI 1)
pi3d-server --help             # usage on stderr; -h also works
```

Start with `hello`, optionally `inspect` or `check`, then `load`. Submit one `generate` at a time. **Keep stdin open until `done`**: `accepted` confirms submission, not that the GLB is ready. Reuse the loaded engine or send `shutdown`. See the [Python client](#client-sketch-python).

### `--parent-pid`

Pass the launcher's positive decimal PID if another process could inherit the pipe and keep stdin open. The watched process need not be the immediate parent. On Linux the server watches a pidfd when available; otherwise it polls every 250 ms for reparenting (immediate parent) or process existence (other PID).

A bad command line exits with status 2. A PID not running at startup, a protocol stream setup failure or an incompatible library ABI exits with status 1. If the watched process dies during the session, the watchdog exits immediately with status 3, **without** waiting for results. Use `shutdown` for an orderly exit.

## Security

- The server opens no network port. It trusts the writer of stdin and runs with the launcher's file permissions. Run it unprivileged and validate paths before forwarding requests from other users or workflows.
- Paths are nonempty UTF-8 strings. Relative paths resolve from the server's working directory, except that weight overrides must be absolute. The server does not confine reads or writes to a project directory. It decodes images and reads weights and saved tensors in-process.
- Choose distinct new paths for the GLB, preview and stages. Create the parent directories for the GLB and PNG first. Files are not published by atomic rename: use them only after `done.status` is `ok`. A failed or cancelled job can leave a stages directory containing the foreground crop and intermediate tensors.

## Framing

- Each message is a UTF-8 JSON object followed by `\n`. Flush after each request. CRLF is accepted on input. Empty lines and lines containing only spaces, tabs or CR are ignored within the size limit. A final nonempty line at EOF is processed before shutdown.
- A request may contain at most **1 MiB (1,048,576 bytes) before LF**, including any CR. An oversized line is drained and rejected as one request. JSON is limited to 128 nested containers and 65,536 values, counting objects and arrays but not keys.
- Read protocol messages from stdout only. The server keeps a private descriptor for the protocol and redirects other stdout writes to stderr. Inherit or drain stderr separately; merging it into the same pipe discards diagnostics. Drain stdout throughout a job.
- `shutdown` or EOF on stdin cancels active work, waits for workers, frees the engine and exits with status 0. Closing stdin right after submitting a generation can cancel it.

## Messages

| Direction | Example |
|---|---|
| Request | `{"id":1,"method":"status","params":{}}` |
| Success response | `{"id":1,"result":{"state":"unloaded"}}` |
| Error response | `{"id":2,"error":{"code":"no_engine","message":"no model loaded; send load first"}}` |
| Event | `{"event":"progress","id":"g1","phase":"foreground","step":0,"total_steps":1,"fraction":0.0,"elapsed_seconds":0.01}` |

`method` is required. `id` is a string, integer or `null` (default `null`); `params` is an object (default `{}`). Use distinct IDs for outstanding requests. A missing, unreadable, invalid or duplicate ID produces `"id":null`. A missing ID does **not** suppress the reply. Strings must not contain NUL. Unknown or repeated members are rejected, including repeated keys in nested objects. Omit optional parameters to use defaults; `null` is not a general substitute.

Each request receives one response. `generate` and `preload` also send events after acceptance, ending with one `done` for the same ID. Responses can interleave with events and arrive out of order, especially for `inspect`, `check` and `release`. Match by `id` and distinguish events by `event`.

### Error codes

| Code | When |
|---|---|
| `parse_error` | Malformed JSON, invalid UTF-8, raw NUL, excessive nesting or too many values. |
| `invalid_request` | Oversized line, non-object request, bad `id` or `method`, unknown or duplicate top-level member. |
| `method_not_found` | Unknown method name. |
| `invalid_params` | Non-object `params`, unknown or repeated parameter, wrong type, value or combination, or an engine invalid-argument error. |
| `unsupported_protocol` | `hello` requests a different protocol version. |
| `no_engine` | A valid `generate`, `preload` or `release` without a loaded engine. |
| `busy` | Engine job already active, or no free `inspect` or `check` slot. There is no job queue. |
| `model`, `io` | Model validation failure or file-system error. Read `message` for the file or component. |
| `out_of_memory`, `cuda` | Allocation or budget failure, or CUDA error. |
| `abi_mismatch`, `not_supported`, `internal` | ABI mismatch, unsupported operation or other engine/server failure. |

Check where the error occurred: a rejected request has a top-level `error` and no events; a refused dry run has `result.ok:false` and `result.error`; an accepted job can end with `done.status:"error"` and `done.error`. All three errors contain `code` and `message`. Cancellation of an accepted job is a separate terminal status, not an error response.

## Methods

### `hello`

Optional params: `client` (string identifying the caller), `protocol_version` (integer, default `2`) and `devices` (boolean, default `false`). Send `protocol_version:2` to reject a mismatch. No engine or weights are required.

```jsonl
{"id":1,"method":"hello","params":{"protocol_version":2,"client":"launcher","devices":true}}
```

| Result field | Contents |
|---|---|
| `server`, `version`, `abi_version`, `protocol_version` | `"pi3d-server"`, library version string, `1`, `2`. |
| `capabilities` | Boolean flags `check`, `inspect`, `preload`, `release`, `progress_fraction`, `preview`, `model_files` (all true in this build). `preview` means a final PNG, not a preview event. |
| `values` | `family`: `["trellis","pixal"]`; `resolution`: `[512,1024]`; `texture`: `[1024,2048,4096]`. |
| `probe` | `device_count`, `supported_device_count`, `message` and, only with `devices:true`, a `devices` array. |

The probe tests CUDA execution, not just enumeration. Each device has `index`, `name`, `supported`, `major` and `minor` (compute capability), `total_bytes` and `free_bytes`. Select a supported `index` for `load.device`. With no visible GPU, `hello` can still succeed with zero counts, a diagnostic `message` and, if requested, `devices:[]`.

### `load`

Creates or replaces the engine while idle. Returns `{"loaded":true}` after checking model files and the device. A failed replacement leaves the previous engine loaded. Loading does not preload the diffusion data into host RAM.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `family` | string | required | `trellis` (TRELLIS.2) or `pixal` (Pixal3D). |
| `model` | string | required | Models root, not the diffusion file. Required even with overrides. |
| `weights` | object | `{}` | Canonical basename → absolute file path, one per applicable component. |
| `device` | integer | `0` | CUDA ordinal, 0 to 2,147,483,647. |
| `vram_budget_bytes` | uint64 | `0` | Automatic at zero; otherwise limits engine allocations, not the CUDA context or library allocations. |

Use the basenames in the [model layout](integration.md#model-files). For example, `"weights":{"trellis_2_int8_convrot.safetensors":"/models/custom.safetensors"}` overrides only the TRELLIS.2 diffusion file. Both families use two VAEs, vision and optionally BiRefNet; only Pixal3D uses MoGe. This allows up to five overrides for `trellis` or six for `pixal`.

### `generate`

Requires an idle loaded engine. Returns `{"accepted":true}` before any events. A validation error, such as an existing output or a missing input file, is a response instead. Image decoding, restoring saved stages and inference happen on the worker and can fail **after** acceptance.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `image` | string | required | Regular PNG or JPEG file, also required for repainting. |
| `output` | string | required | New textured GLB path. Optional only inside `check`. |
| `preview_output` | string | none | Separate new path for one 768 × 768 PNG of the finished model. |
| `seed` | uint32 | `42` | 0 to 4,294,967,295; neither `-1` nor `null` selects a random seed. |
| `fill` | number | `1 / 1.1` | Subject fill, 0.5 to 1 inclusive. Lower values leave more margin. |
| `resolution` | integer | `1024` | `512` or `1024`. The latter refines the 512 pass. |
| `texture` | integer | `2048` | Texture side in pixels: `1024`, `2048` or `4096`. |
| `faces` | uint32 | `180000` | Positive triangle target, not an exact count. |
| `stages` | string | none | New directory to create for intermediate tensors and the foreground crop. Not with `reuse`. |
| `reuse` | string | none | Existing stages directory to repaint a saved shape, not a GLB path. Not with `stages`. |

Integer fields require JSON integers. `uint32` and `uint64` are unsigned 32- and 64-bit integers; byte budgets are in bytes, not MiB.

- Each image side must be 32–8192 pixels, with at most 16,777,216 pixels in total. JPEG and fully opaque PNG inputs require BiRefNet. A PNG with transparency provides its own mask.
- For `reuse`, keep the original family, resolution and face target. The engine restores `<resolution>-cells.safetensors` and `<resolution>-slat.safetensors` and skips structure and shape sampling. The new image still conditions the texture.
- Sparse sampling requires 1–65,536 occupied cells. The GLB may not exceed 96 MiB; reduce `faces` or `texture` if it does. A requested preview is part of the job: if writing it fails, the engine removes the GLB and reports failure.

```jsonl
{"id":"g1","method":"generate","params":{"image":"input.png","output":"new.glb","preview_output":"new.png","resolution":512,"texture":1024,"stages":"new-stages"}}
```

### Events of a generation

`progress` carries `id`, `phase`, `step`, `total_steps`, `fraction` and `elapsed_seconds`. Use `fraction` (0–1) for overall progress; `step` and `total_steps` are local to the phase. Sampling phases report step 0 and every completed step. Other phases report their start. Do not wait for a fraction of 1 or treat the `preview` phase as a file-ready signal.

Phases in order: `foreground`, `vision`, `structure`, `shape_512`, `shape_1024`, `decode`, `texture`, `texture_decode`, `uv`, `bake`, `preview`. `shape_1024` runs only at resolution 1024; `reuse` skips `structure` and both shape phases. `preview` is present only with `preview_output`.

`done` carries `id`, `status`, `warnings` (currently `[]`) and a `report` object. Inspect `status` first:

| `status` | Meaning |
|---|---|
| `ok` | The job finished. For `generate`, open `report.output` and, if requested, `report.preview_output`. |
| `cancelled` | The job stopped. `report.cancelled` is true. Cancellation before the engine starts can leave only that flag and, for generation, `seed_used`. Do not treat reported paths as completed outputs. |
| `error` | Read `error.code` and `error.message` on the event, **not** inside `report`. `report` contains only `seed_used` for `generate` and is empty for `preload`. |

A full generation report includes `family`, `mode` (`image` or `paint`), `device`, `vram_budget_bytes`, `resolution`, `texture`, `faces`, `fill`, `seed_used`, `output` and optional `preview_output`. Engine job reports also give `cancelled`, `seconds` and `host_copy_bytes` (cached diffusion data). The generation seed is present even on error.

### `preload`

Optional `host_budget_bytes` (uint64, default `67108864`, 64 MiB). Caches a prefix of the diffusion tensor data in **host RAM**, up to the smaller of this budget and the data size. Zero clears the cache. This is optional; it does not run inference.

Like `generate`, returns `{"accepted":true}`, then a `preload` progress phase (step 0 of 1) unless cancelled first, and a terminal `done`. The full report contains `host_budget_bytes`, `host_copy_bytes`, `seconds`, `cancelled` and `vram_released_bytes` (`0`).

### `release`

Optional `keep_host_copy` (boolean, default `true`). Set it to `false` to discard the host cache. The engine remains loaded. There are no persistent device buffers to release; this does not reset the CUDA context.

This is an engine job but sends **one response on completion**, not an acceptance or events. The result contains `keep_host_copy`, `host_copy_bytes`, `vram_released_bytes` (`0`), `seconds`, `cancelled` and `note`. If cancelled before starting, `host_copy_bytes` and `seconds` are absent. Wait for the response before starting another job.

### `cancel`

`params.id` targets an active `generate`, `preload` or `release`; omit it or use `null` to target any active job. The outer `id` identifies the cancellation request itself.

```jsonl
{"id":7,"method":"cancel","params":{"id":"g1"}}
```

`result.cancelling` is true if the job matched and had not returned. `result.generating_id` identifies the active job, even on a mismatch; it is absent when idle. The acknowledgement precedes completion of a matched job. Cancellation is cooperative and can arrive too late. Wait for the original `done` or `release` response and read its outcome. A cancel does not apply to the next job, `inspect` or `check`.

### `status`

No params. `result.state` determines the other fields:

| State | Fields |
|---|---|
| `unloaded` | `state` only. |
| `idle` | Also `family`, `model`, `device`. |
| `generating`, `preloading` | Loaded fields plus `generating_id`, `cancelling`, latest `phase`, `step`, `total_steps`, `fraction`, `elapsed_seconds` and `eta_seconds` (always `null`). Before the first update, `phase` is `null` and the progress numbers are zero. |
| `releasing` | Loaded fields plus `generating_id` and `cancelling`, without progress fields. |

Only one engine job runs at a time. While active, another `generate`, `preload` or `release`, and `load` or `unload`, return `busy` for valid requests. `inspect` and `check` have separate slots and do not change `state`.

### `inspect`

Required `path` (string): a regular local safetensors file. No loaded engine or GPU is needed. Up to **two** inspections may run concurrently. Missing files return `io`; directories return `invalid_params`.

The result has `path`, `file_bytes`, `tensors`, `kind`, `loadable`, `note` and, when the header was read successfully, `data_bytes`. `kind` is `diffusion`, `shape_vae`, `texture_vae`, `vision`, `foreground`, `camera` or `unknown`. A validated diffusion file also has `family`, `quantization` (`int8_convrot256`) and `structure_min_bytes`.

A malformed or unrecognized model can return a **result** with `loadable:false`; read `note`. The safetensors header limit is 100,000,000 bytes. Components are identified by tensor names, shapes and types, not filenames. A recognized component does not guarantee that all layers or a complete model set will work.

### `check`

Required `load` and `generate` objects take the same parameters as those methods, except `generate.output` may be omitted. One check can run at a time, including alongside a job or inspections. It validates an independent configuration, probes the device, decodes the image and checks any saved shape. It neither replaces the loaded engine nor writes outputs or stages.

```jsonl
{"id":8,"method":"check","params":{"load":{"family":"trellis","model":"models"},"generate":{"image":"input.png","resolution":512,"texture":1024}}}
```

- Missing or non-object `load` or `generate` is a request error. For a completed check, always test **`result.ok`**. On refusal, `ok` and `planned` are false, `plan` is `null`, `refused_by` is `load` or `generate`, and `error` gives the code and message. A load refusal takes precedence.
- On success `ok` and `planned` are true, `refused_by` and `error` are `null`, and `notes` lists caveats. `plan` gives `family`, `mode`, `device`, `vram_budget_bytes`, `resolution`, `texture`, `faces`, `fill`, `seed_used`, `image_width`, `image_height`, `foreground` (whether BiRefNet is needed), `available_bytes` and `structure_min_bytes` (zero for `reuse`).
- The check subtracts up to 256 MiB from free device memory for headroom, then applies any nonzero budget. It checks the structure minimum, **not** a guaranteed peak: sparse stages and decoding depend on the generated cells.

### `unload`

No params. While idle, frees the engine and returns `{"unloaded":true}`. With no engine, returns `{"unloaded":false}`. The process stays available for another `load`.

### `shutdown`

No params. Requests cancellation, waits for the engine job and outstanding inspections and checks, then frees the engine and replies with `{"result":{}}` plus the request ID. Pending terminal events and replies come **before** the shutdown reply. The server exits without waiting for EOF. EOF performs the same cleanup without a shutdown reply.

## Client sketch (Python)

Save as `client.py` and run `python3 client.py "$PI3D/bin/pi3d-server" trellis models input.png new.glb` with a supported GPU, local weights, an input image and a fresh output path. `$PI3D` is the extracted or installed package root. This client keeps just one request outstanding, so it can read each reply in sequence.

```python
import json
import os
import subprocess
import sys

exe, family, model, image, output = sys.argv[1:]
with subprocess.Popen([exe, "--parent-pid", str(os.getpid())],
                      stdin=subprocess.PIPE, stdout=subprocess.PIPE) as server:
    def receive(key):
        line = server.stdout.readline()
        if not line:
            raise RuntimeError("pi3d-server closed stdout")
        msg = json.loads(line)
        if msg["id"] != key:
            raise RuntimeError(msg)
        return msg

    def call(key, method, params=None):
        request = {"id": key, "method": method, "params": params or {}}
        server.stdin.write(json.dumps(request).encode() + b"\n")
        server.stdin.flush()
        reply = receive(key)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]

    probe = call(1, "hello", {"protocol_version": 2, "devices": True})["probe"]
    device = next((d["index"] for d in probe["devices"] if d["supported"]), None)
    if device is None:
        raise RuntimeError(probe["message"])
    load = {"family": family, "model": model, "device": device}
    gen = {"image": image, "output": output, "resolution": 512, "texture": 1024}
    check = call(2, "check", {"load": load, "generate": gen})
    if not check["ok"]:
        raise RuntimeError(check["refused_by"], check["error"])
    call(3, "load", load)
    call(4, "generate", gen)  # acceptance only; keep stdin open
    while True:
        event = receive(4)
        if event["event"] == "progress":
            print(event["phase"], f'{event["fraction"]:.0%}', flush=True)
        elif event["event"] == "done":
            break
    call(5, "shutdown")
    if event["status"] != "ok":
        raise RuntimeError(event["status"], event.get("error"))
    print(event["report"]["output"])
```

## Tests

The [protocol test](../tests/server/protocol.py) exercises the [server](../tools/server/main.cpp) over real pipes. The `sidecar` CTest (`cpu`) needs no weights or visible GPU. It covers startup, parent exit, framing, validation, inspection, refused checks and shutdown. From the source root, run it directly against an installed server or add local weights and an image for a real GPU job:

```sh
python3 tests/server/protocol.py "$PI3D/bin/pi3d-server"
python3 tests/server/protocol.py "$PI3D/bin/pi3d-server" --family trellis --model models --image input.png
```

The GPU path also checks planning, failed engine replacement, preload and release, busy responses, cancellation, reuse of the engine and the resulting GLB and preview PNG. Use `--out-dir` with a fresh directory to retain them.
