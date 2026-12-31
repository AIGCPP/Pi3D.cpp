"""Opt-in ComfyUI oracle for the TRELLIS.2 and Pixal3D structure flows."""

import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F


PREFIX = "model.structure_model."
LATENT = (1, 32, 16, 16, 16)
VELOCITY = (1, 8, 16, 16, 16)


def check_tensor(name, tensor, shape):
    if (
        tensor.dtype != torch.float32
        or tensor.ndim != len(shape)
        or any(
            size <= 0 or (expected is not None and size != expected)
            for size, expected in zip(tensor.shape, shape)
        )
    ):
        raise ValueError(f"{name}: expected F32 {shape}, got {tensor.dtype} {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name}: non-finite values")


def read_tensors(path, shapes):
    with safe_open(path, framework="pt") as src:
        if set(src.keys()) != shapes.keys():
            raise ValueError(f"{path}: expected {sorted(shapes)}, got {sorted(src.keys())}")
        tensors = {name: src.get_tensor(name) for name in shapes}
        for name, tensor in tensors.items():
            check_tensor(name, tensor, shapes[name])
        return tensors


def load_structure(src, pixal):
    from comfy.ldm.trellis2.model import SparseStructureFlowModel
    from comfy_kitchen.backends import eager

    class Linear(nn.Linear):
        def __init__(self, *args, **kwargs):
            # Only the linear parameters are meta: ComfyUI builds real RoPE phases on CUDA.
            kwargs["device"] = "meta"
            super().__init__(*args, **kwargs)

        def forward(self, x):
            if self.weight.dtype == torch.int8:
                return eager.int8_linear(
                    x,
                    self.weight,
                    self.weight_scale,
                    self.bias,
                    out_dtype=torch.float32,
                    convrot=True,
                    convrot_groupsize=256,
                )
            return super().forward(x)

    model = (
        SparseStructureFlowModel(
            resolution=16,
            in_channels=8,
            out_channels=8,
            model_channels=1536,
            cond_channels=1024,
            num_blocks=30,
            num_heads=12,
            mlp_ratio=5.3334,
            share_mod=True,
            qk_rms_norm=True,
            qk_rms_norm_cross=True,
            image_attn_mode="proj" if pixal else "global",
            proj_in_channels=1024 if pixal else None,
            operations=SimpleNamespace(Linear=Linear, LayerNorm=nn.LayerNorm),
            device="cuda",
            dtype=torch.float32,
        )
        .eval()
        .requires_grad_(False)
    )

    # Blocks have pre-rotated I8 matrices. The time/modulation and I/O layers are dense.
    quantized = set()
    for name, layer in model.blocks.named_modules():
        if not isinstance(layer, Linear):
            continue
        base = PREFIX + "blocks." + name
        meta = src.get_tensor(base + ".comfy_quant")
        if meta.dtype != torch.uint8 or json.loads(bytes(meta.tolist())) != {
            "format": "int8_tensorwise",
            "convrot": True,
            "convrot_groupsize": 256,
        }:
            raise ValueError(f"{base}: expected INT8 ConvRot-256")
        scales = src.get_tensor(base + ".weight_scale")
        check_tensor(base + ".weight_scale", scales, (layer.out_features, 1))
        layer.register_buffer("weight_scale", scales.cuda(), persistent=False)
        quantized.add(f"blocks.{name}.weight")

    state = {}
    for name, _ in model.named_parameters():
        tensor = src.get_tensor(PREFIX + name)
        expected = torch.int8 if name in quantized else torch.bfloat16
        if tensor.dtype != expected:
            raise ValueError(f"{name}: expected {expected}, got {tensor.dtype}")
        state[name] = tensor.to(device="cuda", dtype=torch.int8 if name in quantized else torch.float32)
    model.load_state_dict(state, assign=True)
    return model


def sample(model, noise, condition, steps):
    from comfy.k_diffusion.sampling import sample_euler
    from comfy.model_sampling import CONST, ModelSamplingDiscreteFlow
    from comfy.samplers import normal_scheduler

    schedule = ModelSamplingDiscreteFlow()
    schedule.set_parameters(shift=5.0, multiplier=1000)
    sigmas = normal_scheduler(schedule, steps).to(noise.device)
    cutoff = schedule.percent_to_sigma(0.667)
    flow = CONST()
    negative = {key: torch.zeros_like(value) for key, value in condition.items()}

    def denoise(x, sigma):
        t = schedule.timestep(sigma)

        def x0(features):
            velocity = model(x[:, :8], t, features, transformer_options={})
            padded = F.pad(velocity, (0, 0, 0, 0, 0, 0, 0, 24))
            return flow.calculate_denoised(sigma, padded, x)

        positive = x0(condition)
        guided = positive  # CFGOverride sets CFG to one at and below the cutoff.
        if sigma.item() > cutoff:
            unconditional = x0(negative)
            guided = unconditional + 7.5 * (positive - unconditional)

        # Flow RescaleCFG uses all 32 channels, including the zero-velocity padding.
        dims = tuple(range(1, x.ndim))
        ratio = positive.std(dim=dims, keepdim=True) / guided.std(dim=dims, keepdim=True).clamp_min(1e-8)
        blended = 0.7 * (guided * ratio) + 0.3 * guided
        return x - (x - blended)  # ComfyUI's CFG hook returns a residual to the sampler.

    return sample_euler(denoise, noise, sigmas, disable=True)


def compare(path, name, reference):
    native = read_tensors(path, {name: reference.shape})[name]
    # Compare the modeled channels separately so padding cannot hide a bad structure.
    regions = [(name, slice(None))]
    if name == "latent_tensor":
        regions.append(("structure", slice(0, 8)))
    failed = False
    for label, channels in regions:
        ref = reference[:, channels].flatten().double()
        got = native[:, channels].flatten().double()
        error = torch.linalg.vector_norm(got - ref).item()
        norm = torch.linalg.vector_norm(ref).item()
        rrmse = error / norm if norm else (math.inf if error else 0.0)
        cosine = F.cosine_similarity(ref, got, dim=0).item() if error else 1.0
        print(f"{label}: rRMSE={rrmse:.8g} cos={cosine:.9f}")
        failed |= rrmse > 0.1 or cosine < 0.995
    if failed:
        raise SystemExit("Parity failed: require rRMSE <= 0.1 and cosine >= 0.995")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("comfy", "weights", "input", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--steps", type=int, help="run Euler sampling instead of one prediction")
    mode.add_argument("--timestep", type=float, default=1000.0, help="model timestep (default: 1000)")
    parser.add_argument("--compare", type=Path, help="native safetensors output to check")
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if not 0 <= args.timestep <= 1000:
        parser.error("--timestep must be in [0, 1000]")
    if not (args.comfy / "comfy/ldm/trellis2/model.py").is_file():
        parser.error("--comfy must point to a ComfyUI checkout with TRELLIS.2 support")
    for source in (args.weights, args.input, args.compare):
        if source and (
            args.output.resolve() == source.resolve()
            or (args.output.exists() and source.exists() and args.output.samefile(source))
        ):
            parser.error("--output must be separate from the checkpoint, input and native output")
    sys.path.insert(0, str(args.comfy.resolve()))
    if not torch.cuda.is_available():
        parser.error("a CUDA device is required")
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    with safe_open(args.weights, framework="pt") as src:
        pixal = PREFIX + "blocks.0.cross_attn.proj_linear.weight" in src.keys()
        shapes = {"noise": LATENT, "context": (1, 5 if pixal else 1029, 1024)}
        if pixal:
            shapes["projection"] = (1, 4096, 1024)
        inputs = read_tensors(args.input, shapes)
        model = load_structure(src, pixal)

    with torch.inference_mode():
        noise = inputs["noise"].cuda()
        condition = {"global": inputs["context"].cuda()}
        if pixal:
            condition["proj"] = inputs["projection"].cuda()
        if args.steps is not None:
            name, shape = "latent_tensor", LATENT
            output = sample(model, noise, condition, args.steps)
        else:
            name, shape = "velocity", VELOCITY
            t = noise.new_tensor([args.timestep])
            output = model(noise[:, :8], t, condition, transformer_options={})
        output = output.cpu().contiguous()
    check_tensor(name, output, shape)
    save_file({name: output}, args.output)
    if args.compare:
        compare(args.compare, name, output)


if __name__ == "__main__":
    main()
