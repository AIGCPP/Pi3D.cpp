#!/usr/bin/env python3
"""Exercise an installed Pi3D package with no device and no access to the build's TurboJPEG."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from release_version import HEADER, header_version, number


def require(condition, message):
    if not condition:
        raise SystemExit(f"::error::{message}")


def check_tree(prefix, cuda, system):
    licenses = prefix / "share/licenses/pi3d"
    for path in prefix.rglob("*"):
        if path.is_symlink():
            target = path.readlink()
            require(not target.is_absolute() and ".." not in target.parts and path.is_file()
                    and path.resolve(strict=True).is_relative_to(prefix), f"unsafe or dangling link: {path} -> {target}")
        if system:
            require(not path.name.startswith(("libcu", "libnv")) and path.name != "EULA.txt",
                    f"system-CUDA package contains {path}")
    required = [prefix / HEADER, prefix / "lib/libturbojpeg.so.0",
                prefix / "lib/cmake/Pi3D/Pi3DConfig.cmake", prefix / "lib/cmake/Pi3D/Pi3DTargets.cmake",
                prefix / "share/doc/pi3d/docs/c-api.md", prefix / "share/doc/pi3d/docs/server-protocol.md",
                prefix / "share/doc/pi3d/docs/integration.md", licenses / "THIRD_PARTY_NOTICES.md",
                licenses / "LICENSE", licenses / "NOTICE",
                licenses / "xatlas/LICENSE", licenses / "meshoptimizer/LICENSE.md",
                licenses / "libjpeg-turbo/LICENSE.md", licenses / "libjpeg-turbo/README.ijg",
                licenses / "nlohmann-json/LICENSE.MIT"]
    if not system:
        required.append(licenses / "EULA.txt")
        required.extend(prefix / "lib" / name for name in cuda)
    for path in required:
        require(path.is_file() and path.stat().st_size > 0, f"missing or empty: {path}")
    header = (prefix / HEADER).read_text(encoding="utf-8")
    require(header == HEADER.read_text(encoding="utf-8"), "installed public header differs from the source")
    return header


def check_exports(lib, header, env):
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", lib], text=True, env=env)
    actual = {line.split()[-1] for line in symbols.splitlines() if line.strip()}
    api = set(re.findall(r"^PI3D_API\b[^;(]*?\b(pi3d_\w+)\s*\(", header, re.M))
    require(api and api == actual, f"ABI: missing {sorted(api - actual)}, unexpected {sorted(actual - api)}")
    dynamic = subprocess.check_output(["readelf", "-d", lib], text=True, env=env)
    require(re.search(rf"\(SONAME\).*\[{re.escape(lib.name)}\]", dynamic), f"wrong SONAME for {lib}")


def check_links(binary, libdir, bundled, env):
    deps = subprocess.check_output(["ldd", binary], text=True, env=env)
    require("not found" not in deps and not re.search(r"lib(torch|python|c10)", deps, re.I), f"{binary}: {deps}")
    resolved = dict(re.findall(r"^\s*(\S+) => (.+?) \(0x", deps, re.M))
    for name in bundled.intersection(resolved):
        require(Path(resolved[name]).samefile(libdir / name), f"{binary} loads a host copy of {name}: {resolved[name]}")
    return resolved


def check_server(server, version, protocol, abi, env):
    line = subprocess.check_output([server, "--version"], text=True, env=env, timeout=15).strip()
    require(line == f"pi3d-server {version} (protocol {protocol}, ABI {abi})", f"wrong server version: {line}")
    requests = [{"id": 1, "method": "hello", "params": {"protocol_version": protocol, "devices": True}},
                {"id": 2, "method": "shutdown"}]
    output = subprocess.check_output([server, "--parent-pid", str(os.getpid())], text=True, env=env, timeout=15,
                                     input="".join(json.dumps(request) + "\n" for request in requests))
    hello, shutdown = map(json.loads, output.splitlines())
    require(hello["id"] == 1 and shutdown["id"] == 2 and "result" in shutdown, f"invalid responses: {output}")
    info = hello["result"]
    require(info["server"] == "pi3d-server" and info["version"] == version and info["protocol_version"] == protocol
            and info["abi_version"] == abi, f"incompatible hello: {info}")
    probe = info["probe"]
    require(probe["device_count"] == probe["supported_device_count"] == 0 and probe["devices"] == [],
            f"expected a successful CPU-only probe: {probe}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--cuda-major", required=True, choices=("12", "13"))
    parser.add_argument("--system-cuda", action="store_true")
    args = parser.parse_args()
    prefix = args.prefix.resolve(strict=True)
    cuda = {f"lib{name}.so.{args.cuda_major}" for name in ("cudart", "cublas", "cublasLt")}
    header = check_tree(prefix, cuda, args.system_cuda)
    version = header_version(header)
    abi = number(header, "ABI_VERSION")
    protocol = number(header, "PROTOCOL_VERSION")
    soname = f"libpi3d.so.{abi}"
    libdir = prefix / "lib"
    lib = libdir / soname
    cli, server = prefix / "bin/pi3d", prefix / "bin/pi3d-server"
    require(lib.is_file() and lib.stat().st_size > 0, f"missing or empty: {lib}")

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LC_ALL="C")
    for key in ("LD_LIBRARY_PATH", "CMAKE_PREFIX_PATH", "PKG_CONFIG_PATH", "Pi3D_DIR"):
        env.pop(key, None)
    bundled = {soname, "libturbojpeg.so.0"}
    if args.system_cuda:
        if env.get("CUDA_PATH"):
            env["LD_LIBRARY_PATH"] = str(Path(env["CUDA_PATH"]) / "lib64")
    else:
        env.pop("CUDA_PATH", None)
        bundled.update(cuda)
    check_exports(lib, header, env)
    for binary in (lib, cli, server):
        check_links(binary, libdir, bundled, env)
    line = subprocess.check_output([cli, "--version"], text=True, env=env, timeout=15).strip()
    require(line == f"pi3d {version} (ABI {abi})", f"wrong CLI version: {line}")
    check_server(server, version, protocol, abi, env)

    with tempfile.TemporaryDirectory(prefix="pi3d-consumer-") as build:
        example = prefix / "share/doc/pi3d/examples/consumer-cmake"
        subprocess.run(["cmake", "-S", example, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                        f"-DCMAKE_PREFIX_PATH={prefix}"], env=env, check=True)
        subprocess.run(["cmake", "--build", build], env=env, check=True)
        consumer = Path(build) / "pi3d_consumer"
        deps = check_links(consumer, libdir, bundled, env)
        require(soname in deps, f"C consumer did not link {soname}")
        result = subprocess.check_output([consumer], text=True, env=env, timeout=15)
        require(result.splitlines()[0] == f"Pi3D {version} (ABI {abi})", f"unexpected C consumer output: {result}")
    print(f"Validated {prefix.name}: ABI {abi}, protocol {protocol}, no GPU")


if __name__ == "__main__":
    main()
