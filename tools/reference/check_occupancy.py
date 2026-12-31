"""Compare a native 32³ occupancy grid with the local ComfyUI structure decoder."""

import argparse
from pathlib import Path
import sys

from reference import LATENT, read_tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("comfy", "models", "latent", "native"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if not (args.comfy / "comfy_extras/nodes_trellis2.py").is_file():
        parser.error("--comfy must point to a ComfyUI checkout with TRELLIS.2 support")
    latent = read_tensors(args.latent, {"latent_tensor": LATENT})["latent_tensor"]
    native = read_tensors(args.native, {"occupancy": (32, 32, 32)})["occupancy"]
    if not ((native == 0) | (native == 1)).all():
        parser.error("occupancy must contain only zeroes and ones")
    native = native.flatten().bool()

    sys.path.insert(0, str(args.comfy.resolve()))
    sys.argv = [
        sys.argv[0],
        "--models-directory",
        str(args.models.resolve(strict=True)),
        "--disable-all-custom-nodes",
        "--disable-pinned-memory",
        "--offline",
        "--fp32-vae",
    ]
    import comfy.options

    comfy.options.enable_args_parsing()

    import torch
    from nodes import VAELoader
    from comfy_extras.nodes_trellis2 import VaeDecodeStructureTrellis2

    with torch.inference_mode():
        vae = VAELoader().load_vae("trellis_2_shape_vae_bf16.safetensors")[0]
        voxel = VaeDecodeStructureTrellis2.execute({"samples": latent}, vae, "32")[0]
        reference = voxel.data.cpu().flatten().bool()

    n, r = native.sum().item(), reference.sum().item()
    common = (native & reference).sum().item()
    union = n + r - common
    iou = common / union if union else 0.0
    print(f"occupancy: native={n} reference={r} IoU={iou:.6f}")
    if iou < 0.99:
        raise SystemExit("Occupancy parity failed: require nonempty grids and IoU >= 0.99")


if __name__ == "__main__":
    main()
