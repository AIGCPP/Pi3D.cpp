"""Compare a native Pixal3D shape projection with the local ComfyUI implementation."""

import argparse
import math
from pathlib import Path
import sys

import torch
from safetensors import safe_open

from reference import check_tensor


def projection_pack(path, device):
    from comfy.ldm.trellis2.model import build_proj_transform_matrix

    with safe_open(path, framework="pt") as src:
        fov = src.get_tensor("fov")
        patches = src.get_tensor("patches")
        naf = src.get_tensor("naf")
    check_tensor("fov", fov, (1,))
    if not 0 < fov.item() < math.pi:
        raise ValueError("fov: expected horizontal angle in radians between 0 and pi")
    check_tensor("patches", patches, (None, None, 1024))
    side = patches.shape[0]
    if side not in (32, 64) or patches.shape[1] != side:
        raise ValueError("patches: expected a 32 or 64 square grid")
    if naf.dtype != torch.float16 or naf.shape != (512, 512, 1024):
        raise ValueError("naf: expected F16 [512,512,1024]")

    size = side * 16
    stage = f"shape_{size}"
    distance = torch.tensor([0.5 / math.tan(fov.item() / 2)], device=device)
    # ComfyUI casts each sampling grid to its map's dtype, including the F16 NAF grid.
    pack = {
        "stages": {
            stage: {
                "feature_map": patches.to(device).movedim(-1, 0).unsqueeze(0),
                "feature_map_hr": naf.to(device).movedim(-1, 0).unsqueeze(0),
                "image_resolution": size,
            }
        },
        "transform_matrix": build_proj_transform_matrix(distance, 1, device),
        "camera_angle_x": fov.to(device),
        "mesh_scale": torch.ones(1, device=device),
    }
    return pack, stage, side


def relative_rms(error, energy):
    if not math.isfinite(error) or not math.isfinite(energy):
        raise SystemExit("Non-finite projection or reference")
    if not energy:
        return math.inf if error else 0.0
    return math.sqrt(error / energy)


@torch.inference_mode()
def compare(args, device):
    from comfy.ldm.trellis2.model import compute_stage_proj_feats

    pack, stage, side = projection_pack(args.features, device)
    with safe_open(args.cells, framework="pt") as src:
        cells = src.get_tensor("cells")
    check_tensor("cells", cells, (None, 3))
    if not ((cells >= 0) & (cells < side) & (cells == cells.trunc())).all():
        raise ValueError(f"cells: expected integer XYZ coordinates in [0, {side})")
    coords = torch.zeros((len(cells), 4), dtype=torch.int32, device=device)
    coords[:, 1:] = cells
    with safe_open(args.native, framework="pt") as src:
        native = src.get_tensor("projection")
    if native.dtype != torch.float32 or native.shape != (len(cells), 2048):
        raise ValueError(f"projection: expected F32 [{len(cells)},2048]")

    # Keep only a chunk of projected features on the device, and score the maps separately.
    error = torch.zeros(2, device=device, dtype=torch.float64)
    energy = torch.zeros_like(error)
    for start in range(0, len(cells), 4096):
        rows = slice(start, start + 4096)
        ref = compute_stage_proj_feats(pack, stage, coords=coords[rows], coord_resolution=side)
        delta = native[rows].to(device) - ref
        error += delta.view(-1, 2, 1024).square_().sum((0, 2), dtype=torch.float64)
        energy += ref.view(-1, 2, 1024).square_().sum((0, 2), dtype=torch.float64)

    err, norm = error.tolist(), energy.tolist()
    total = relative_rms(sum(err), sum(norm))
    patches, naf = (relative_rms(e, n) for e, n in zip(err, norm))
    print(f"{stage}: {len(cells)} cells, projection rRMSE={total:.8g} (patches={patches:.8g}, naf={naf:.8g})")
    # Small camera-matrix differences can move a sample across an F16 rounding boundary.
    if patches > 1e-4 or naf > 5e-3:
        raise SystemExit("Projection parity failed: require rRMSE <= 1e-4 for patches and <= 5e-3 for NAF")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("comfy", "features", "cells", "native"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if not (args.comfy / "comfy/ldm/trellis2/model.py").is_file():
        parser.error("--comfy must point to a ComfyUI checkout with TRELLIS.2 support")

    sys.path.insert(0, str(args.comfy.resolve()))
    sys.argv = [sys.argv[0], "--disable-all-custom-nodes", "--disable-pinned-memory", "--offline"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        sys.argv.append("--cpu")
    import comfy.options

    comfy.options.enable_args_parsing()
    compare(args, device)


if __name__ == "__main__":
    main()
