"""Prepare single-image structure inputs using a local ComfyUI 0.49.3 checkout."""

import argparse
import math
from pathlib import Path
import sys


def crop_subject(path):
    import folder_paths
    from nodes import LoadImage
    from comfy_extras.nodes_bg_removal import LoadBackgroundRemovalModel, RemoveBackground
    from comfy_extras.nodes_images import ImageCropToMask

    folder_paths.set_input_directory(str(path.parent))
    image = LoadImage().load_image(path.name)[0]
    if image.shape[0] != 1:
        raise ValueError("Expected a single still image")
    model = LoadBackgroundRemovalModel.execute("birefnet.safetensors")[0]
    mask = RemoveBackground.execute(model, image, resolution=1024)[0]
    return ImageCropToMask.execute(
        image, mask, width=1024, height=1024, pad_factor=1.1, grow_mask=0, background="#000000"
    )[0]


def horizontal_fov(image):
    from comfy_extras.nodes_moge import LoadMoGeModel, MoGeGeometryToFOV, MoGeInference

    model = LoadMoGeModel.execute("moge_2_vitl_normal_fp16.safetensors")[0]
    geometry = MoGeInference.execute(
        model,
        image,
        resolution_level=9,
        fov_x_degrees=0,
        batch_size=4,
        force_projection=True,
        apply_mask=True,
        refine_steps=3,
    )[0]
    return MoGeGeometryToFOV.execute(geometry, axis="horizontal", unit="degrees")[0]


def structure_features(image, fov_degrees):
    import folder_paths
    import torch
    from safetensors import safe_open
    from comfy import clip_vision, model_management
    from comfy.ldm.trellis2.model import build_proj_transform_matrix, compute_stage_proj_feats
    from comfy_extras.nodes_trellis2 import _dinov3_encode, _dinov3_patches_to_2d

    # Neither structure model needs the bundled NAF upsampler or the 1024 DINO pass.
    path = folder_paths.get_full_path_or_raise("clip_vision", "dino_v3_L_naf_fp32.safetensors")
    with safe_open(path, framework="pt", device="cpu") as weights:
        state = {k: weights.get_tensor(k) for k in weights.keys() if not k.startswith("naf.")}
    vision = clip_vision.load_clipvision_from_sd(state)
    model_management.load_model_gpu(vision.patcher)
    composite = image.movedim(-1, 1).contiguous().float().clamp_(0, 1)
    tokens = _dinov3_encode(vision, composite, 512)
    patches = _dinov3_patches_to_2d(tokens, 512)

    # Pixal3D uses a front camera framing the unit cube and projects only the patches.
    angle = math.radians(fov_degrees)
    distance = torch.tensor([0.5 / math.tan(angle / 2)])
    projection = compute_stage_proj_feats(
        {
            "stages": {"ss": {"feature_map": patches, "image_resolution": 512}},
            "transform_matrix": build_proj_transform_matrix(distance, 1, distance.device),
            "camera_angle_x": torch.tensor([angle]),
            "mesh_scale": torch.ones(1),
        },
        "ss",
        dense_grid_resolution=16,
        batch_size=1,
        device=tokens.device,
    )
    context = tokens.to(device="cpu", dtype=torch.float32).contiguous()
    prefix = context[:, : vision.model.num_prefix_tokens]
    return context, prefix, projection.to(device="cpu", dtype=torch.float32).contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", type=Path, required=True, help="ComfyUI checkout")
    parser.add_argument("--models", type=Path, required=True, help="ComfyUI models directory")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1312986693)
    args = parser.parse_args()

    # ComfyUI parses its own arguments at import time. Never run its server or node discovery.
    sys.path.insert(0, str(args.comfy.resolve(strict=True)))
    sys.argv = [
        sys.argv[0],
        "--models-directory",
        str(args.models.resolve(strict=True)),
        "--disable-all-custom-nodes",
        "--disable-pinned-memory",
        "--offline",
    ]
    import comfy.options

    comfy.options.enable_args_parsing()

    import torch
    from safetensors.torch import save_file
    from comfy import model_management, sample
    from comfy_extras.nodes_trellis2 import EmptyTrellis2LatentStructure

    args.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        image = crop_subject(args.image.resolve(strict=True))
        model_management.unload_all_models()
        fov = horizontal_fov(image)
        model_management.unload_all_models()
        context, prefix, projection = structure_features(image, fov)
        latent = EmptyTrellis2LatentStructure.execute(batch_size=1)[0]["samples"]
        noise = sample.prepare_noise(latent, args.seed)
        save_file({"noise": noise, "context": context}, args.output / "trellis.safetensors")
        save_file(
            {"noise": noise, "context": prefix, "projection": projection}, args.output / "pixal.safetensors"
        )


if __name__ == "__main__":
    main()
