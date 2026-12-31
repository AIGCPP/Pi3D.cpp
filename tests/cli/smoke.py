#!/usr/bin/env python3
"""Exercise the public CLI without weights or a visible GPU."""
import os
import re
import subprocess
import sys


def run(*args, exit_code=0):
    result = subprocess.run(
        [sys.argv[1], *args], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True, text=True, timeout=15,
    )
    if result.returncode != exit_code or (result.stdout if exit_code else result.stderr):
        raise AssertionError(result)
    return result.stderr if exit_code else result.stdout


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: smoke.py PATH_TO_PI3D")
    version = run("--version")
    assert re.fullmatch(r"pi3d \d+\.\d+\.\d+ \(ABI \d+\)\n", version), version
    help_text = run("--help")
    for command in ("pi3d probe", "pi3d image", "pi3d paint", "pi3d inspect"):
        assert command in help_text, help_text

    unknown = run("unsupported-command", exit_code=1)
    assert unknown.startswith("pi3d: Usage:"), unknown
    bad_family = run("image", "unknown", "models", "in.png", "out.glb", exit_code=1)
    assert "expected trellis or pixal" in bad_family, bad_family
    bad_seed = run("image", "trellis", "models", "in.png", "out.glb", "--seed", "42x", exit_code=1)
    assert "invalid numeric argument: 42x" in bad_seed, bad_seed

    # A missing driver and a driver with no visible devices report different diagnostics.
    probe = run("probe", exit_code=1)
    assert re.fullmatch(r"pi3d: (?!Usage:)\S.*\n", probe), probe


if __name__ == "__main__":
    main()
