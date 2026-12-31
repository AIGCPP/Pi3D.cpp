"""Compare a native gray GLB with its textured counterpart, allowing UV vertex splits."""

import argparse
import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image


def require(ok, message):
    if not ok:
        raise ValueError(message)


def triangles(path, textured=False):
    data = path.read_bytes()
    magic, ver, size, length, kind = struct.unpack_from("<4sIII4s", data)
    require((magic, ver, size, kind) == (b"glTF", 2, len(data), b"JSON"), "invalid GLB header")
    doc = json.loads(data[20 : 20 + length])
    count, kind = struct.unpack_from("<I4s", data, 20 + length)
    buf = memoryview(data)[28 + length :]
    require(kind == b"BIN\0" and count == len(buf) == doc["buffers"][0]["byteLength"], "invalid BIN chunk")
    require(
        len(doc["buffers"]) == len(doc["meshes"]) == 1 and "uri" not in doc["buffers"][0], "external data"
    )
    primitives = doc["meshes"][0]["primitives"]
    require(len(primitives) == 1 and primitives[0].get("mode", 4) == 4, "expected one triangle mesh")
    primitive = primitives[0]
    attrs = primitive["attributes"]

    def view(index):
        v = doc["bufferViews"][index]
        start = v.get("byteOffset", 0)
        end = start + v["byteLength"]
        require(v["buffer"] == 0 and 0 <= start < end <= count and start % 4 == 0, "invalid buffer range")
        return buf[start:end]

    def array(index, width):
        a = doc["accessors"][index]
        kind = f"VEC{width}" if width > 1 else "SCALAR"
        require(a["componentType"] == (5126 if width > 1 else 5125) and a["type"] == kind, "invalid accessor")
        values = np.frombuffer(
            view(a["bufferView"]), "<f4" if width > 1 else "<u4", a["count"] * width, a.get("byteOffset", 0)
        )
        require(np.isfinite(values).all(), "non-finite attribute")
        return values.reshape(-1, width)

    indices = array(primitive["indices"], 1).reshape(-1, 3)
    positions = array(attrs["POSITION"], 3)
    normals = array(attrs["NORMAL"], 3)
    require(len(indices) and indices.max() < len(positions) == len(normals), "invalid triangle indices")
    require(np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5), "invalid normals")
    if textured:
        uv = array(attrs["TEXCOORD_0"], 2)
        tangents = array(attrs["TANGENT"], 4)
        require(len(uv) == len(tangents) == len(positions) and uv.min() >= 0 and uv.max() <= 1, "invalid UVs")
        require(np.all(np.abs(tangents[:, 3]) == 1), "invalid tangent sign")
        require(np.allclose(np.linalg.norm(tangents[:, :3], axis=1), 1, atol=1e-4), "invalid tangent length")
        require(np.abs((normals * tangents[:, :3]).sum(1)).max() < 1e-4, "non-orthogonal tangent")
        a, b, c = uv[indices].astype(np.float64).transpose(1, 0, 2)
        edges = b - a, c - a
        require(np.all(edges[0][:, 0] * edges[1][:, 1] != edges[0][:, 1] * edges[1][:, 0]), "collapsed UVs")
        check_maps(doc, primitive, view, (a + b + c) / 3, textured)
    # Only cyclic rotations preserve winding. Include normals in the corner identity.
    corners = np.concatenate([positions[indices], normals[indices]], axis=-1)
    first, rows = corners.reshape(-1, 18), np.arange(len(indices))
    for k in (1, 2):
        other = np.roll(corners, -k, 1).reshape(-1, 18)
        j = (other != first).argmax(1)
        first = np.where((other[rows, j] < first[rows, j])[:, None], other, first)
    return first[np.lexsort(first.T[::-1])]


def check_maps(doc, primitive, view, uv, size):
    mat = doc["materials"][primitive["material"]]
    pbr = mat["pbrMetallicRoughness"]
    base, orm = pbr["baseColorTexture"], pbr["metallicRoughnessTexture"]
    require(mat["occlusionTexture"] == orm, "expected shared ORM texture")
    require(pbr.get("metallicFactor", 1) == pbr.get("roughnessFactor", 1) == 1, "ORM factor override")
    seen = set()
    for name, slot in (("RGB", base), ("ORM", orm), ("XYZ", mat["normalTexture"])):
        source = doc["textures"][slot["index"]]["source"]
        require(source not in seen and slot.get("texCoord", 0) == 0, "invalid texture assignment")
        seen.add(source)
        image = doc["images"][source]
        require(image["mimeType"] == "image/png" and "uri" not in image, "expected embedded PNG")
        with Image.open(io.BytesIO(view(image["bufferView"]))) as im:
            require(
                im.format == "PNG" and im.mode == "RGB" and im.size == (size, size),
                "wrong texture format or size",
            )
            x, y = np.minimum((uv * size).astype(int), size - 1).T
            samples = np.asarray(im)[y, x]
        qs = np.percentile(samples, [5, 50, 95], axis=0)
        print(f"{name} {size} px, triangle center p05/p50/p95: {qs.tolist()}")
        if name == "XYZ":
            require(
                qs[1, 2] > 127 and np.max(np.abs(np.linalg.norm(samples / 127.5 - 1, axis=1) - 1)) < 0.01,
                "invalid tangent-space normals",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gray", type=Path)
    parser.add_argument("color", type=Path)
    parser.add_argument("--size", type=int, default=2048, choices=[1024, 2048, 4096])
    args = parser.parse_args()
    gray = triangles(args.gray)
    color = triangles(args.color, args.size)
    require(np.array_equal(gray, color), "triangle, normal or winding mismatch")
    print(f"{args.color.name}: all {len(color)} triangles, normals and winding match")
