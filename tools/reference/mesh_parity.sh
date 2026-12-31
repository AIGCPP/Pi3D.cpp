#!/usr/bin/env bash
# Run with the ComfyUI interpreter on PATH. The native executable only receives files.
set -euo pipefail
if (( $# != 5 )); then
    echo 'usage: mesh_parity.sh PI3D COMFY_ROOT MODELS_DIR IMAGE NEW_OUTPUT_DIRECTORY' >&2
    exit 2
fi
bin=$1 comfy=$2 models=$3 image=$4 out=$5
tools=$(dirname "$0")
mkdir "$out"
python "$tools/condition.py" --comfy "$comfy" --models "$models" --image "$image" --output "$out/features" --shape
for family in trellis pixal; do
    weights=$models/diffusion_models/trellis_2_int8_convrot.safetensors
    if [[ $family == pixal ]]; then weights=$models/diffusion_models/pixal3d_int8_convrot.safetensors; fi
    stages=$out/$family
    "$bin" mesh "$weights" "$models/vae/trellis_2_shape_vae_bf16.safetensors" "$out/features" "$out/$family.glb" --stages "$stages"
    python "$tools/check_mesh.py" "$out/$family.glb"
    python "$tools/check_occupancy.py" --comfy "$comfy" --models "$models" \
        --latent "$stages/structure.safetensors" --native "$stages/occupancy.safetensors"
    if [[ $family == pixal ]]; then
        for side in 512 1024; do
            python "$tools/check_projection.py" --comfy "$comfy" --features "$out/features/pixal-$side.safetensors" \
                --cells "$stages/$side-cells.safetensors" --native "$stages/$side-projection.safetensors"
        done
    fi
done
