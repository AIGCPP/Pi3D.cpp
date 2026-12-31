#!/usr/bin/env bash
# Run with the Python interpreter from the ComfyUI installation on PATH.
set -euo pipefail
if (( $# != 5 )); then
    echo 'usage: parity.sh PI3D COMFY_ROOT MODELS_DIR IMAGE NEW_OUTPUT_DIRECTORY' >&2
    exit 2
fi
bin=$1 comfy=$2 models=$3 image=$4 out=$5
tools=$(dirname "$0")
mkdir "$out"
python "$tools/condition.py" --comfy "$comfy" --models "$models" --image "$image" --output "$out"
for family in trellis pixal; do
    weights=$models/diffusion_models/trellis_2_int8_convrot.safetensors
    if [[ $family == pixal ]]; then weights=$models/diffusion_models/pixal3d_int8_convrot.safetensors; fi
    input=$out/$family.safetensors
    "$bin" inspect "$weights"
    for stage in predict sample; do
        options=(--timestep 1000)
        if [[ $stage == sample ]]; then options=(--steps 12); fi
        name=$out/$family-$stage
        "$bin" "$stage" "$weights" "$input" "$name.safetensors" "${options[@]}"
        # Sampling also exercises the unconditional rows when different layers share a weight slot.
        "$bin" "$stage" "$weights" "$input" "$name-streamed.safetensors" "${options[@]}" --vram-mib 512
        cmp "$name.safetensors" "$name-streamed.safetensors"
        python "$tools/reference.py" --comfy "$comfy" --weights "$weights" --input "$input" \
            --output "$name-reference.safetensors" "${options[@]}" --compare "$name.safetensors"
    done
done
