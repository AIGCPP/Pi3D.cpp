# Why Pi3D.cpp works this way

A caller supplies an image, local weights and a seed. Changing the VRAM budget can change how often
Pi3D.cpp reads a weight. It should not change which cells form the shape or where a material lands on
that shape. When a result changes, compare the first differing stage rather than starting with the
rendered preview.

The [CLI](src/tools/pi3d/main.cpp) calls the [reconstruction pipeline](src/pipeline/cascade.cpp)
directly. The [sidecar](tools/server/main.cpp) calls the public [C API](include/pi3d/pi3d.h), whose
[adapter](src/api/api.cpp) drives the same pipeline. Keep model selection and job validation in the
[shared runtime](src/runtime/runtime.cpp) so all three entry points agree.

## Model files and memory

An override can rename a file. The [safetensors reader](src/weights/weights.cpp) checks the container,
including duplicate keys, size arithmetic and gaps or overlaps in the data. The [flow model](src/models/model.cpp)
then checks the expected tensors for each stage. A valid INT8 matrix alone is not enough: its scales,
ConvRot group size and projection heads must match the computation. See the [weight tests](tests/unit/weights.cpp),
including reads that cross the end of a preloaded prefix.

Preload keeps diffusion bytes in host RAM. Device storage has a different layout: the [flow plan](src/pipeline/structure.cpp)
expands BF16 parameters to FP32, keeps INT8 matrices packed and shares space between QKV and the
expanded MLP because they are never live together. If the blocks do not all fit, the last device slot
streams the remaining blocks in order. The minimum structure plan includes one block slot and the
explicit cuBLAS workspace, not the CUDA context or allocations internal to the libraries.

`pi3d_check` can calculate the minimum memory for the fixed-size structure pass before inference. It
cannot know how many cells will survive subdivision. A successful check is not a reservation. Check
[vision allocation limits](tests/unit/vision.cu) and [partial VAE tiles](tests/unit/vae_ops.cu) separately;
use the [benchmarks](bench/README.md) to distinguish engine allocations from process memory.

## Image conditioning

The [image loader](src/pipeline/image.cpp) keeps PNG alpha only when a pixel is not fully opaque.
Otherwise the [encoder](src/pipeline/projection.cpp) runs BiRefNet. A predicted mask can need inversion;
user alpha already has a known polarity. A hollow subject and a crop extending past the image edge
exercise both rules in the [image tests](tests/unit/image.cpp).

TRELLIS.2 attends to the DINOv3 patch tokens. Pixal3D keeps five global tokens and uses the field of
view estimated by MoGe to project patches onto individual cells. Its shape and texture passes also
sample NAF features. Changing the crop, the half-pixel offset or the order of the cells can move detail
without changing any tensor dimensions. Compare the [projected features](tools/reference/check_projection.py)
for the same cells before investigating the decoder.

## Sampling and exact reuse

The [sampler](src/pipeline/structure.cpp) predicts eight structure channels, but the other 24 channels
still contribute to guidance rescaling. The 1024 refinement indexes a discrete schedule; texture uses
no negative pass. The [reference comparison](tools/reference/reference.py) measures the first eight
channels separately so padding cannot hide a bad prediction.

Zero conditioning gives identical keys in negative cross-attention. The projected output need not be
zero, and a short final matrix product can round differently. On the first negative pass, the engine
checks the actual output, including Pixal3D's projection. It caches one row only when **all rows are
finite and bitwise identical**. Otherwise it recomputes that layer. The cache belongs to a layer in one
flow, not to a device slot shared by several layers. The [row tests](tests/unit/convrot.cu) reject even
a one-ULP difference at the tail and opposite signs of zero.

[Attention](src/kernels/attention.cu) tiles queries without splitting a row's reduction over keys. Extra
scratch can let a pair of heads process several complete tiles together. Keep the original product shape
for the tail. Compare [both workspace sizes](tests/unit/attention.cu) at tile boundaries. The
[parity script](tools/reference/parity.sh) compares native structure outputs byte for byte across budgets;
the separate Python reference comparison uses numerical tolerances.

## Shape, repainting and export

The [structure decoder](src/models/occupancy.cu) pools occupancy into a 32³ grid for the 512 pass.
For 1024, the [cascade](src/pipeline/cascade.cpp) decodes the 512 coordinates and bins them into a 64³
grid. TRELLIS.2 floors coordinates; Pixal3D rounds scaled cell centers. The [cascade tests](tests/unit/cascade.cpp)
cover the difference, grid edges and the TRELLIS.2 rotation from Z-up to Y-up.

Repainting restores the final cells and shape samples, not triangles from a GLB. Keep their order and
use the original family, resolution and face target. The [sparse decoder](src/models/shape_decoder.cu)
records which children actually survived each shape subdivision. Texture decoding follows those same
children instead of thresholding predictions again. A matching cell count alone would not keep color
attached to the right surface.

If the next subdivision would leave too little room for both convolution outputs, the decoder keeps
sparse features in pageable host RAM. It transfers only the distinct source rows needed by each
patch tile, in the original neighbor order. When both convolution workspaces fit, the last pass
normalizes parents on demand and caches up to 1 GiB of child features in host RAM. A cache miss
recomputes the original parent tile, including its exact tail, so eviction cannot change rounding.
With tighter device budgets the two convolutions run separately and use more host RAM. Compare the
subdivision masks and decoded field, not just the upstream latent samples.

The [dual mesh](src/geometry/dual.cpp) can have cracks and inconsistent winding. The [surface pass](src/geometry/surface.cpp)
finds the exterior without trusting face orientation. The [exporter](src/geometry/glb.cpp) simplifies a
copy for UV mapping and keeps the detailed surface for occlusion and tangent-space normals. UV seams
may split vertices, but should not change the triangles or their winding. Check [seams](tests/unit/atlas.cpp),
[shading channels](tests/unit/shading.cpp), [embedded maps](tests/unit/glb.cpp) and the [preview](tests/unit/preview.cpp).
The [PBR comparison](tools/reference/check_pbr.py) matches triangle corners across gray and textured exports.

## Public interfaces and distribution

[ABI 1](docs/c-api.md) checks exact struct sizes. Preserve offsets and status values; a result owns its
report independently of the engine. See the [C layout and ownership tests](tests/c/abi.c). The engine
locks admission and retirement, not inference or callbacks. [Cancellation checkpoints](src/runtime/runtime.hpp)
belong to the active job. A cancel can arrive after the [server](docs/server-protocol.md) accepts a job
but before the engine marks it busy. Match `done` to the job ID and check that the next generation still
works, as in the GPU path of the [protocol client](tests/server/protocol.py).

The [package checks](.github/scripts/check_package.py) exercise exports, library resolution, the handshake
and an [installed consumer](examples/consumer-cmake/) without a GPU. They cannot establish that a driver
can run this build's kernels. The [device probe](src/runtime/runtime.cpp) runs a sigmoid and reads back
the result. See [integration](docs/integration.md) for deployment and [contributing](CONTRIBUTING.md)
for the checks to run on hardware.
