# External dependencies

## DB

URL https://github.com/MhLiao/DB
Pinned commit 65ca77a0bcfbd7114b916cf8a1e9ca85114286ce

DB source is fetched into third_party/DB by setup_upstream.sh or
setup_upstream.ps1. That directory is ignored and is absent from published Git
objects. The upstream revision has no redistribution license. This repository
does not grant a license to that separate dependency. Users fetch it from the
authors themselves. No DB source file is vendored.

The only local patch, scripts/upstream_numpy.patch, replaces removed np.int
aliases with np.int32 in representer indexing. It has zero context and is
applied with git apply --unidiff-zero. It changes no scoring or geometry rule.

Wrappers use upstream SegSpatialScaleDetector/SegDetector objects for FPN,
ASF and heads. Head features are intercepted by replacing the external
instance's head with Identity, then the original head modules are invoked by
the wrapper. This uses runtime composition, without editing upstream model
source. Labels and losses delegate to upstream process/loss classes.
PG/TBG are project-authored modules operating on those head features.

## CUDA and DCN

The original local experiments and this reproduction path use torch 2.7.1,
torchvision 0.22.1 CUDA 11.8 and torchvision.ops.deform_conv2d.
Install their CUDA wheels using the README command. No custom compilation is
needed for that measured path.

For running DB's own original native entry points, its documented build is

```sh
cd third_party/DB/assets/ops/dcn
python setup.py build_ext --inplace
```

That optional path requires a CUDA toolkit/nvcc and a compatible host C++
compiler (the authors document GCC >= 4.9 and old PyTorch/CUDA).
It has not been validated against the modern Windows runtime and is not used
by our smoke test. Setup does not launch that optional build automatically.

## Torchvision and remaining packages

Torchvision is imported as a dependency. Its BSD-3-Clause license is preserved
under LICENSES/torchvision-BSD-3-Clause.txt.
Other dependencies are installed packages with their original licenses.
Only project-authored wrappers, adapters and methods are distributed here.

See file_provenance.csv for each local Python file.
