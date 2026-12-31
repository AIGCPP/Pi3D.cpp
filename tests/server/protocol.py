#!/usr/bin/env python3
"""Protocol 2 against pi3d-server. Pass --model and --image to also run a real GPU reconstruction."""
import argparse
import json
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import zlib
from contextlib import contextmanager
from pathlib import Path


class Client:
    def __init__(self, process):
        self.process = process
        self.serial = 0
        self.active = None

    def receive(self):
        # Progress may interleave with a status, busy or cancel response. A done
        # event may not overtake the acceptance or the cancellation response.
        while True:
            line = self.process.stdout.readline()
            assert line.endswith(b"\n"), f"unexpected EOF: {line!r}"
            msg = json.loads(line.decode("utf-8"))
            assert isinstance(msg, dict), msg
            if msg.get("event") != "progress":
                return msg
            assert self.active is not None and msg["id"] == self.active, msg
            assert 0 <= msg["step"] <= msg["total_steps"], msg
            assert self.fraction <= msg["fraction"] <= 1 and msg["elapsed_seconds"] >= self.elapsed, msg
            assert isinstance(msg["phase"], str) and msg["phase"], msg
            self.fraction, self.elapsed = msg["fraction"], msg["elapsed_seconds"]
            self.phases.add(msg["phase"])

    def raw(self, line, key=None, error=None):
        self.process.stdin.write(line + b"\n")
        self.process.stdin.flush()
        msg = self.receive()
        assert msg["id"] == key and "event" not in msg, msg
        if error:
            assert "result" not in msg and msg.get("error", {}).get("code") == error, (error, msg)
            assert isinstance(msg["error"]["message"], str) and msg["error"]["message"], msg
            return msg["error"]
        assert "error" not in msg and isinstance(msg.get("result"), dict), msg
        return msg["result"]

    def call(self, method, params=None, error=None):
        self.serial += 1
        request = {"id": self.serial, "method": method}
        if params is not None:
            request["params"] = params
        return self.raw(json.dumps(request).encode(), self.serial, error)

    def start(self, method, params):
        assert self.active is None
        assert self.call(method, params)["accepted"] is True
        self.active = self.serial
        self.fraction = self.elapsed = 0
        self.phases = set()
        return self.active

    def done(self, status):
        event = self.receive()
        assert event.get("event") == "done" and event["id"] == self.active and event["status"] == status, event
        assert isinstance(event["warnings"], list) and isinstance(event["report"], dict), event
        self.active = None
        return event["report"]

    def finish(self, code=0):
        assert self.process.wait(timeout=10) == code, self.process.returncode
        assert self.process.stdout.read() == b"", "unexpected output after final response"

    def shutdown(self):
        assert self.call("shutdown") == {}
        self.finish()  # stdin is still open: shutdown must not wait for EOF.


@contextmanager
def running(command, gpu=False):
    env = None if gpu else dict(os.environ, CUDA_VISIBLE_DEVICES="")
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        try:
            yield Client(proc)
        finally:
            if proc.poll() is None:
                proc.kill()


def cli(exe):
    def invoke(*args):
        return subprocess.run([exe, *args], stdin=subprocess.DEVNULL, capture_output=True, timeout=10)

    version = invoke("--version")
    match = re.fullmatch(rb"pi3d-server (\d+\.\d+\.\d+) \(protocol 2, ABI 1\)\n", version.stdout)
    assert version.returncode == 0 and match, version
    for args in [("--unknown",), ("--parent-pid",), ("--parent-pid", "0"),
                 ("--parent-pid", "12x"), ("--parent-pid", "2147483648")]:
        result = invoke(*args)
        assert result.returncode == 2 and not result.stdout, result
    with running([exe]) as server:
        assert server.call("status")["state"] == "unloaded"
        server.process.stdin.close()
        server.finish()

    # An explicit launcher PID need not be the immediate parent. Keep the server's
    # stdin open after reaping the launcher to distinguish the watchdog from EOF.
    with subprocess.Popen([sys.executable, "-I", "-c", "import sys; sys.stdin.read()"],
                          stdin=subprocess.PIPE) as launcher:
        watch = ["--parent-pid", str(launcher.pid)]
        with running([exe, *watch]) as server:
            assert server.call("status")["state"] == "unloaded"
            launcher.communicate(timeout=5)
            server.finish(3)
        assert invoke(*watch).returncode == 1

    # Also kill the actual parent after a round trip. Only the grandchild can
    # keep stdout open, and the test still owns the write end of its stdin.
    launch = ("import os, subprocess, sys; "
              "subprocess.call([sys.argv[1], '--parent-pid', str(os.getpid())])")
    with running([sys.executable, "-I", "-c", launch, exe]) as child:
        assert child.call("status")["state"] == "unloaded"
        child.process.kill()
        child.finish(-signal.SIGKILL)
    return match.group(1).decode()


def framing(server):
    for line in (b"{bad JSON", b'"\xff"', br'"\ud800"', b"[" * 130 + b"0" + b"]" * 130):
        server.raw(line, error="parse_error")
    for line in (b"[]", b'{"id":true,"method":"status"}', b'{"method":"status","method":"hello"}'):
        server.raw(line, error="invalid_request")
    server.raw(b'{"id":7,"extra":true,"method":"status"}', 7, "invalid_request")
    server.raw(b'{"id":8,"method":"hello","params":{"devices":true,"devices":false}}', 8, "invalid_params")
    server.raw(b'{"id":9,"method":"status","params":[]}', 9, "invalid_params")
    request = b'{"id":null,"method":"status"}'.ljust(1 << 20)
    assert server.raw(request)["state"] == "unloaded"
    server.raw(request + b" ", error="invalid_request")
    # The entire oversized line must be consumed, not split into requests.
    assert server.raw('\n  \r\n{"id":"π","method":"status"}\r'.encode(), "π")["state"] == "unloaded"
    server.call("unknown", error="method_not_found")


def png(path):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    header = struct.pack(">IIBBBBB", 32, 32, 8, 6, 0, 0, 0)
    rows = (b"\0" + b"\x20\x70\x90\xff" * 32) * 32
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows))
                     + chunk(b"IEND", b""))


def cpu(exe, root, version):
    image, output = root / "input.png", root / "new.glb"
    png(image)
    load = {"family": "trellis", "model": str(root)}
    gen = {"image": str(image), "output": str(output)}
    with running([exe, "--parent-pid", str(os.getpid())]) as server:
        framing(server)
        server.call("hello", {"protocol_version": 1}, "unsupported_protocol")
        hello = server.call("hello", {"protocol_version": 2, "client": "test", "devices": True})
        assert hello["server"] == "pi3d-server" and hello["version"] == version, hello
        assert hello["protocol_version"] == 2 and hello["abi_version"] == 1, hello
        for cap in ("check", "inspect", "preload", "release", "progress_fraction", "preview", "model_files"):
            assert hello["capabilities"][cap] is True, cap
        assert hello["values"]["family"] == ["trellis", "pixal"]
        assert hello["values"]["resolution"] == [512, 1024] and hello["values"]["texture"] == [1024, 2048, 4096]
        probe = hello["probe"]
        assert probe["device_count"] == probe["supported_device_count"] == 0 and probe["devices"] == [], probe
        assert probe["message"], probe

        for method, params in [("status", {"verbose": 1}), ("hello", {"devices": 1}), ("load", {}),
                               ("inspect", {"path": str(image) + "\0suffix"}), ("cancel", {"id": []}),
                               ("preload", {"host_budget_bytes": -1}), ("release", {"keep_host_copy": 1}),
                               ("check", {"load": load}), ("generate", {"image": str(image)})]:
            server.call(method, params, "invalid_params")
        weight = "trellis_2_int8_convrot.safetensors"
        for bad in [{"family": "other"}, {"device": -1}, {"device": 2**31}, {"weights": []},
                    {"weights": {weight: "relative"}}, {"weights": {"other": str(image)}},
                    {"vram_budget_bytes": -1}, {"vram_budget_bytes": 2**64}]:
            server.call("load", {**load, **bad}, "invalid_params")
        for bad in [{"seed": -1}, {"seed": 2**32}, {"seed": 0.5}, {"resolution": 768}, {"texture": 512},
                    {"fill": 0.49}, {"fill": 1.1}, {"faces": 0}, {"preview_output": str(output)}, {"typo": True}]:
            server.call("generate", {**gen, **bad}, "invalid_params")

        path = root / "test.safetensors"
        header = b'{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"x")
        report = server.call("inspect", {"path": str(path)})
        assert report["path"] == str(path) and report["file_bytes"] == path.stat().st_size, report
        assert report["tensors"] == 1 and report["kind"] == "unknown" and report["loadable"] is False, report
        path.write_bytes(struct.pack("<Q", 2**64 - 1))
        report = server.call("inspect", {"path": str(path)})
        assert report["loadable"] is False and report["tensors"] == 0 and report["note"], report
        server.call("inspect", {"path": str(root)}, "invalid_params")
        server.call("inspect", {"path": str(output)}, "io")

        server.call("load", load, "model")
        for request in ({"image": str(image)}, {**gen, "stages": str(root / "stages")}):
            refusal = server.call("check", {"load": load, "generate": request})
            assert refusal["ok"] is False and refusal["refused_by"] == "load", refusal
            assert refusal["error"]["code"] == "model" and refusal["error"]["message"], refusal
        assert server.call("status")["state"] == "unloaded"
        assert server.call("cancel", {"id": "none"})["cancelling"] is False
        assert server.call("unload")["unloaded"] is False
        server.call("generate", {**gen, "seed": 2**32 - 1, "fill": 0.5}, "no_engine")
        server.call("preload", error="no_engine")
        server.call("release", error="no_engine")
        assert not output.exists() and not (root / "stages").exists()
        server.shutdown()


def gpu(args, root):
    output, preview = root / f"{args.family}.glb", root / f"{args.family}.png"
    cancelled = root / "cancelled.glb"
    for path in (output, preview, cancelled):
        if path.exists():
            raise FileExistsError(path)
    load = {"family": args.family, "model": str(args.model.resolve()), "device": args.device,
            "vram_budget_bytes": args.vram_mib << 20}
    gen = {"image": str(args.image.resolve()), "output": str(output), "preview_output": str(preview),
           "resolution": 512, "texture": 1024, "seed": 42}
    with running([args.server, "--parent-pid", str(os.getpid())], gpu=True) as server:
        probe = server.call("hello", {"devices": True, "protocol_version": 2})["probe"]
        devices = probe["devices"]
        assert len(devices) == probe["device_count"] and sum(d["supported"] for d in devices) == probe["supported_device_count"], probe
        device = next((d for d in devices if d["index"] == args.device), None)
        assert device and device["supported"] and device["name"] and device["major"] > 0 and device["minor"] >= 0, probe
        assert 0 < device["free_bytes"] <= device["total_bytes"], device
        check = server.call("check", {"load": load, "generate": {"image": gen["image"], "resolution": 512}})
        assert check["ok"] and check["planned"], check
        check = server.call("check", {"load": load, "generate": gen})
        assert check["ok"] and check["planned"] and check["plan"], check
        assert not output.exists() and not preview.exists() and server.call("status")["state"] == "unloaded"
        assert server.call("load", load)["loaded"] is True
        server.call("load", {**load, "model": str(root / "missing-models")}, "model")
        status = server.call("status")
        assert status["state"] == "idle" and status["model"] == load["model"], status

        budget = 4 << 20
        server.start("preload", {"host_budget_bytes": budget})
        cached = server.done("ok")["host_copy_bytes"]
        assert "preload" in server.phases, server.phases
        assert 0 < cached <= budget, cached
        release = server.call("release")
        assert release["keep_host_copy"] is True and release["host_copy_bytes"] == cached, release
        assert server.call("release", {"keep_host_copy": False})["host_copy_bytes"] == 0

        job = server.start("generate", {**gen, "output": str(cancelled)})
        status = server.call("status")
        assert status["state"] == "generating" and status["generating_id"] == job, status
        server.call("generate", gen, "busy")
        for method in ("preload", "release", "unload"):
            server.call(method, error="busy")
        assert server.call("cancel", {"id": "another-job"})["cancelling"] is False
        assert server.call("cancel", {"id": job})["cancelling"] is True
        server.done("cancelled")
        assert not cancelled.exists() and not preview.exists()
        assert server.call("status")["state"] == "idle"

        server.start("generate", gen)
        report = server.done("ok")
        assert report["seed_used"] == gen["seed"], report
        assert {"structure", "shape_512", "decode", "texture", "preview"} <= server.phases, server.phases
        assert server.call("unload")["unloaded"] is True
        assert server.call("status")["state"] == "unloaded"
        server.shutdown()

    with output.open("rb") as file:
        magic, version, size, length, kind = struct.unpack("<4sIII4s", file.read(20))
        assert (magic, version, size, kind) == (b"glTF", 2, output.stat().st_size, b"JSON")
        document = json.loads(file.read(length))
        assert document["meshes"] and document["materials"] and document["textures"]
    with preview.open("rb") as file:
        assert file.read(8) == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">I4sII", file.read(16)) == (13, b"IHDR", 768, 768)
    if args.out_dir:
        print(output, preview, sep="\n")


def timeout(*_):
    raise TimeoutError("pi3d-server protocol timed out")


def main():
    if not __debug__:
        raise RuntimeError("Run protocol tests with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--family", choices=("trellis", "pixal"), default="trellis")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--vram-mib", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, help="retain the GLB and preview instead of using temporary files")
    args = parser.parse_args()
    if bool(args.model) != bool(args.image) or (args.out_dir and not args.model):
        parser.error("real-device tests require both --model and --image")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(45)
    with tempfile.TemporaryDirectory(prefix="pi3d-server-") as temp:
        cpu(args.server, Path(temp), cli(args.server))
        if args.model:
            signal.alarm(1800)
            destination = args.out_dir.resolve() if args.out_dir else Path(temp)
            destination.mkdir(parents=True, exist_ok=True)
            gpu(args, destination)
    signal.alarm(0)


if __name__ == "__main__":
    main()
