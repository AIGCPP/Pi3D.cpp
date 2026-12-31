#!/usr/bin/env python3
"""Use the public header's X.Y.Z for binaries, archives, vX.Y.Z and vX.Y.Z-rcN."""

import argparse
from pathlib import Path
import re
import subprocess
import sys

HEADER = Path("include/pi3d/pi3d.h")
FINAL = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def number(header, field):
    matches = re.findall(rf"^#define[ \t]+PI3D_{field}[ \t]+(0|[1-9][0-9]*)[ \t]*$", header, re.M)
    if len(matches) != 1:
        raise ValueError(f"expected one numeric PI3D_{field} in the header")
    return int(matches[0])


def header_version(header):
    return ".".join(str(number(header, f"VERSION_{part}")) for part in ("MAJOR", "MINOR", "PATCH"))


def release_info(version, tag, tags, merged):
    final = f"v{version}"
    if tag is None:
        if final in tags:
            print(f"::warning::{final} exists; bump PI3D_VERSION_* before the next release", file=sys.stderr)
        tag = final
    rc = tag != final
    if rc:
        if not re.fullmatch(re.escape(final) + r"-rc[1-9][0-9]*", tag):
            raise ValueError(f"expected {final} or {final}-rcN (N >= 1), got {tag!r}")
        if final in tags:
            raise ValueError(f"a release candidate cannot follow {final}")
    previous = ""
    if not rc:
        current = tuple(map(int, version.split(".")))
        for candidate in merged:  # git --sort=-v:refname, newest first
            match = FINAL.fullmatch(candidate)
            if match and tuple(map(int, match.groups())) < current:
                previous = candidate
                break
    return {"version": version, "tag": tag, "is_rc": str(rc).lower(), "previous_tag": previous}


def self_test():
    merged = ["v1.0.0", "v0.1.0-rc2", "v0.0.9", "v0.0.8"]
    for tag in (None, "v0.1.0", "v0.1.0-rc1", "v0.1.0-rc12"):
        info = release_info("0.1.0", tag, [], merged)
        rc = tag is not None and "-rc" in tag
        if info["is_rc"] != str(rc).lower() or info["previous_tag"] != ("" if rc else "v0.0.9"):
            raise AssertionError(info)
    for tag in ("v0.1.1", "0.1.0", "v0.01.0", "v0.1.0-rc0", "v0.1.0-rc01", "v0.1.0-rc1\n", "v0.1.0-rc2"):
        try:
            release_info("0.1.0", tag, ["v0.1.0"] if tag == "v0.1.0-rc2" else [], [])
        except ValueError:
            continue
        raise AssertionError(f"accepted {tag!r}")


def git_tags(*args):
    return subprocess.check_output(["git", "tag", "--list", "v[0-9]*", *args], text=True).splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, default=HEADER)
    parser.add_argument("--version-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--tag", help="omit for a dry run from a branch")
    parser.add_argument("--sha", default="HEAD")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    version = header_version(args.header.read_text(encoding="utf-8"))
    if args.version_only:
        print(version)
        return
    merged = git_tags("--merged", args.sha, "--sort=-v:refname")
    for key, value in release_info(version, args.tag, git_tags(), merged).items():
        print(f"{key}={value}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(f"::error::{exc}")
