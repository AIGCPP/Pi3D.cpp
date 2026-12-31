"""Check topology of a native, untextured GLB produced by the mesh parity run."""

import json
from pathlib import Path
import struct
import sys

import numpy as np


def check(path):
    data = path.read_bytes()
    magic, version, size, length, kind = struct.unpack_from("<5I", data)
    if (magic, version, size, kind) != (0x46546C67, 2, len(data), 0x4E4F534A) or size > 96 * 1024**2:
        raise ValueError("expected an embedded GLB 2.0 model of at most 96 MiB")
    doc = json.loads(data[20 : 20 + length])

    def array(index):
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        dtype = {5126: "<f4", 5125: "<u4"}[accessor["componentType"]]
        count = accessor["count"] * {"VEC3": 3, "SCALAR": 1}[accessor["type"]]
        offset = 28 + length + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(data, dtype=dtype, count=count, offset=offset).reshape(-1, 3)

    primitive = doc["meshes"][0]["primitives"][0]
    positions = array(primitive["attributes"]["POSITION"])
    normals = array(primitive["attributes"]["NORMAL"])
    triangles = array(primitive["indices"])
    if len(positions) != len(normals) or not len(triangles) or not np.isfinite(positions).all():
        raise ValueError("empty mesh, invalid positions or missing normals")
    if not np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5):
        raise ValueError("expected unit-length normals")
    if triangles.max() >= len(positions) or len(np.unique(triangles)) != len(positions):
        raise ValueError("invalid indices or unused vertices")
    a, b, c = positions[triangles].astype(np.float64).transpose(1, 0, 2)
    if (np.linalg.norm(np.cross(b - a, c - a), axis=1) == 0).any():
        raise ValueError("degenerate triangle")

    # Each undirected edge on a closed, consistently wound surface occurs once in each direction.
    i = triangles.ravel().astype(np.uint64)
    j = np.roll(triangles, -1, axis=1).ravel().astype(np.uint64)
    edge = (np.minimum(i, j) << 32) | np.maximum(i, j)
    keys, groups, counts = np.unique(edge, return_inverse=True, return_counts=True)
    balance = np.bincount(groups, weights=np.where(i > j, 1, -1))
    boundary = (counts == 1).sum()
    nonmanifold = (counts > 2).sum()
    reversed_pairs = ((counts == 2) & (balance != 0)).sum()
    print(f"{path.name}: {len(positions)} vertices, {len(triangles)} faces, {len(keys)} edges")
    if boundary or nonmanifold or reversed_pairs:
        raise ValueError(f"{boundary} boundary, {nonmanifold} nonmanifold, {reversed_pairs} winding errors")


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        check(Path(filename))
