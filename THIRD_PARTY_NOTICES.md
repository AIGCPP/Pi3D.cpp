# Third-party notices

Pi3D.cpp is licensed under [Apache-2.0](LICENSE). See also [NOTICE](NOTICE). Third-party components
retain their own terms. When redistributing a Linux binary package, keep `share/licenses/pi3d/` with it.
The license paths below are relative to that directory.

## Included in both binary variants

| Component | Release source | Use in Pi3D.cpp | License and installed text |
|---|---|---|---|
| meshoptimizer | `zeux/meshoptimizer` v1.3, `9e1f07b159d3cb777f1c67ed31fc11fd117986f4` | Linked into the engine for simplification, spatial clustering and tangents | MIT, `meshoptimizer/LICENSE.md`. Copyright (c) 2016-2026 Arseny Kapoulkine |
| xatlas | `jpcy/xatlas` at `f700c7790aaa030e794b52ba7791a05c085faf0c` | `source/xatlas/xatlas.cpp` compiled for UV charting and packing | MIT, `xatlas/LICENSE`. Copyright (c) 2018-2020 Jonathan Young. Additional notices below |
| JSON for Modern C++ | `nlohmann/json` v3.12.0 | Headers compiled into the engine and tools for tensor metadata, glTF, reports and JSON Lines | MIT, `nlohmann-json/LICENSE.MIT`. Copyright (c) 2013-2025 Niels Lohmann. Additional credits below |
| libjpeg-turbo | `libjpeg-turbo/libjpeg-turbo` 3.1.3 | `lib/libturbojpeg.so.0` for JPEG decoding | IJG and Modified BSD (3-clause), with component terms including zlib for SIMD code. See `libjpeg-turbo/LICENSE.md` and `libjpeg-turbo/README.ijg` |
| CUB (NVIDIA CUDA C++ Core Libraries) | CUDA Toolkit headers | Block reductions in attention and DINOv3; device scan in the sparse decoder | BSD-3-Clause, reproduced below |

This software is based in part on the work of the Independent JPEG Group.

`CMakeLists.txt` pins the meshoptimizer and xatlas archives by commit and SHA-256. The release workflow
`.github/workflows/build.yml` pins libjpeg-turbo and nlohmann/json separately. Local builds can use
other compatible versions (libturbojpeg 3 or later, nlohmann/json 3.10 or later); supply the license
files from the versions used for that build.

## CUDA and host libraries

The default archives include NVIDIA's CUDA runtime (`libcudart`), cuBLAS (`libcublas`) and cuBLASLt
(`libcublasLt`) under the CUDA Toolkit End User License Agreement (`EULA.txt`). The `-system-cuda`
archives omit those three shared libraries and `EULA.txt`. They require compatible host libraries of
the selected major version. Both variants compile the same CUDA kernels, including the CUB code above.

| Release | Toolkit | CUDA runtime package | cuBLAS package (including cuBLASLt) |
|---|---|---|---|
| `cu12` | 12.8.1 | `12.8.90-1` | `12.8.4.1-1` |
| `cu13` | 13.3.1 | `13.3.29-1` | `13.6.0.2-1` |

Neither variant ships the NVIDIA driver, the Linux C/C++ runtime, libpng16 or zlib as shared libraries.
These come from the host. The build workflow also checks for cuRAND headers; it does not package a
cuRAND shared library.

## Models and development tools (not in the binary packages)

- No weights are included or downloaded by the engine. The licenses for TRELLIS.2, Pixal3D, the VAEs,
  DINOv3/NAF, MoGe and BiRefNet are separate from the Pi3D.cpp license. Check the terms of each
  checkpoint you obtain, including any restrictions on redistribution.
- The Python protocol test uses the standard library. The optional comparisons in `tools/reference/`
  use a separate Python environment: ComfyUI, comfy-kitchen, PyTorch and safetensors for model
  comparisons, NumPy for mesh and material checks, and Pillow for embedded textures. These packages
  are not linked into the native engine or required for inference.
- The optional `bench/` programs are not installed. `pi3d_profile` uses the CUDA runtime and cuBLAS;
  `pi3d_vram_trial` samples processes through NVIDIA Management Library (NVML) from the host driver.

## Additional MIT credits

The following notices accompany the MIT terms in `xatlas/LICENSE` and `nlohmann-json/LICENSE.MIT`,
respectively. These are credits within the listed sources, not additional libraries to install.

```text
xatlas: thekla_atlas
Copyright (c) 2013 Thekla, Inc
Copyright NVIDIA Corporation 2006 -- Ignacio Castano <icastano@nvidia.com>

xatlas: Fast-BVH
Copyright (c) 2012 Brandon Pelfrey

nlohmann/json: Grisu2
Copyright (c) 2009 Florian Loitsch

nlohmann/json: UTF-8 decoder
Copyright (c) 2008-2009 Bjoern Hoehrmann <bjoern@hoehrmann.de>

nlohmann/json: Hedley
Copyright (c) 2016-2021 Evan Nemerson <evan@nemerson.com>
```

## OpenNL in xatlas (BSD-3-Clause)

From `source/xatlas/xatlas.cpp` at the revision above:

```text
Copyright (c) 2004-2010, Bruno Levy
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.
* Neither the name of the ALICE Project-Team nor the names of its
contributors may be used to endorse or promote products derived from this
software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

If you modify this software, you should include a notice giving the
name of the person performing the modification, the date of modification,
and the reason for such modification.

Contact: Bruno Levy

   levy@loria.fr

   ALICE Project
   LORIA, INRIA Lorraine,
   Campus Scientifique, BP 239
   54506 VANDOEUVRE LES NANCY CEDEX
   FRANCE
```

## CUB (BSD-3-Clause)

From the CUB section of the CUDA C++ Core Libraries license:

```text
Copyright (c) 2010-2011, Duane Merrill.  All rights reserved.
Copyright (c) 2011-2023, NVIDIA CORPORATION.  All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
   *  Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
   *  Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
   *  Neither the name of the NVIDIA CORPORATION nor the
      names of its contributors may be used to endorse or promote products
      derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
