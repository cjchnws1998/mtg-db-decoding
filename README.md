# mtg-db-decoding

Threshold-map-gated kernel splitting (M+TG) for DB text detectors.

The locked method uses the arithmetic mean of the sigmoid threshold map on each
8-neighbor seed interface. Keep an interface when its mean is at least 0.3911.
Candidate levels are 0.4, 0.5, 0.6, 0.7 and 0.8. At the first eligible level,
all children need area at least 0.10 times the parent area and short side at least
2 pixels. Pixels return to the nearest seed using Euclidean EDT. Rejected
interfaces join their adjacent children through union-find.

On-demand inference shares the backbone and neck with P, then evaluates the
threshold head only on candidate ROIs with an 8-output-pixel margin (two stride-4
feature cells), rounded outward to the feature grid.

## Installation

Use Python 3.10 and Git. Clone this project, fetch the external dependency,
install the pinned packages, then run the reproduction commands.

```sh
git clone https://github.com/cjchnws1998/mtg-db-decoding.git
cd mtg-db-decoding
bash scripts/setup_upstream.sh
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
python -m scripts.evaluate --help
```

On Windows replace the setup command with

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_upstream.ps1
```

Setup clones [MhLiao/DB](https://github.com/MhLiao/DB) into the ignored
third_party/DB directory and checks out commit
65ca77a0bcfbd7114b916cf8a1e9ca85114286ce.
Upstream source is absent from this project's published tree. Model FPN/ASF,
prediction heads, geometric scoring and supervised targets/losses are imported
from that external checkout. PG/TBG wrap its head modules. A zero-context
NumPy alias patch is applied locally. See [dependency setup](third_party/README.md).

The measured experiments and wrapper use torchvision deform_conv2d from the
CUDA-enabled wheel, so custom DCN compilation is unnecessary for this path.
The optional original DB native-DCN build is documented separately and was
not exercised in the packaging checks. The reference runtime is CUDA 11.8.

## Data and checkpoints

Download datasets from their authors and keep them outside version control.
Read [data preparation](DATA.md) and [checkpoint manifest](configs/models.json).
Place a fine-tuned checkpoint at weights/<model-name>/best.pt.
The loader verifies the SHA-256 against the manifest and uses strict state loading.
Use --allow-new-checkpoint only for your own newly trained run.

Official checkpoint sources are linked by the [MhLiao/DB repository](https://github.com/MhLiao/DB#testing).
Use --model DBNet_R18, DBNet_R50, DBNetPP_R18 or DBNetPP_R50 and supply
--checkpoint explicitly. Model weights are excluded from this repository.
Future author-trained checkpoint distribution can use GitHub Releases after
the asset manifest has been reviewed.

## Reproduce evaluations

Run commands from this directory. Replace MODEL and CHECKPOINT with a name from
configs/models.json and its local checkpoint. Relative dataset locations are
recorded in each config, or pass --data-root explicitly.

```sh
python -m scripts.evaluate --model MODEL --checkpoint CHECKPOINT --split val --mode locked
python -m scripts.evaluate --model MODEL --checkpoint CHECKPOINT --split test --mode locked
python -m scripts.evaluate --model MODEL --checkpoint CHECKPOINT --split val --mode grid --output runs/grid.csv
python -m scripts.tables select runs/grid.csv
python -m scripts.evaluate --model MODEL --checkpoint CHECKPOINT --split val --mode transfer --output runs/transfer.csv
python -m scripts.tables select runs/transfer.csv
python -m scripts.evaluate --model MODEL --checkpoint CHECKPOINT --split test --mode sensitivity
python -m scripts.evaluate --model MODEL --checkpoint CHECKPOINT --split test --mode ablation
python -m scripts.evaluate --model DBNetPP_R50 --checkpoint CHECKPOINT --split test --mode official
python -m scripts.evaluate --model MODEL --checkpoint CHECKPOINT --split val --mode audit
```

Selection commands require validation data. Test sensitivity reports each
setting without changing defaults. The transfer command compares the locked B*
with four areas. Use --mode locked --area 0.05 (or the selected value) after
locking the validation result. For a B* winner, pass --variants "B*".

All P/R/H evaluation uses micro aggregation, ordered one-to-one IoU > 0.5 and
ignore-over-detection > 0.5. Total-Text uses polygon output with short side 800.
Its evaluation is the unified polygon IoU protocol, rather than DetEval.
ICDAR2015 uses short side 736 and upward alignment to 32. TD500 uses height 736.
TD500 primary testing excludes the three overlapping images and uses 197 images.

## Recorded table data

[Results README](results/README.md) maps every CSV to complete-manuscript Tables 1–8.

These commands were executed using the packaged CSVs.

```sh
python -m scripts.tables auc results/split_threshold_diagnostic/candidate_interfaces.csv
python -m scripts.tables select-gate results/split_threshold_diagnostic/candidate_interfaces.csv
python -m scripts.tables stats results/reviewer_mean_gate/r18_per_model.csv
python -m scripts.tables stats --std results/reviewer_mean_gate/r18_per_model.csv
python -m scripts.tables stats results/reviewer_supplement/r18_per_model.csv
```

For the following commands, GPU execution and external checkpoints/data are
required. Full 9-model evaluation takes approximately 10–30 minutes on the
original laptop GPU. Five-way timing takes approximately 3–10 minutes.
Dataset-wide analyses may take 10–30 minutes. These are planning estimates.
Only the validation smoke/audit and a two-image timing probe were rerun while
packaging. Recorded paper timings remain under results/final_mean_supplement.

```sh
python -m scripts.timing --checkpoint CHECKPOINT --data-root datasets/ICDAR2015
python -m scripts.analysis --model MODEL --checkpoint CHECKPOINT --data-root datasets/ICDAR2015
```

## Figures

The figure renderer and uniform style reproduce Fig. 1–6 from local image/map
arrays. Rebuild those arrays from the original external dataset and checkpoint.

```sh
python -m scripts.collect_figures --checkpoint CHECKPOINT --data-root datasets/ICDAR2015
python -m figures.plot_figures
```

The seven figure cases and all six rendering entry points were executed during
packaging. Photographs, annotations, generated map arrays and rendered figures
are excluded from the release tree. Final image selection metadata is retained.
The Fig. 4(b) display label is the manuscript-specified 0.678. Its stored
full-precision AUC is 0.6774847870182555.

## Training

Std is the standard head, PG uses probability features for self gating, and TBG
uses threshold features. PG/TBG add 67 parameters and initialize alpha to 0.1
with zero decay on alpha. The archived recipes use 200 epochs, batch 8, FP32,
SGD 0.005, momentum 0.9, decay 0.0001, 500-step warmup and Poly power 0.9.
Validation and checkpoint selection run every ten epochs. Seed initialization
and worker seeding are preserved in mtg/utils/common.py and mtg/train_exp0.py.

```sh
python -m scripts.train --model MODEL --initial-weights weights/synthtext_pretrained_res18_dcn_fpn_scale_spatial --data-root datasets/ICDAR2015 --output runs/MODEL
```

ICDAR2015 training and evaluation were verified in the original experiments.
Packaging verified validation inference and training imports/help without
repeating training. Total-Text and MSRA-TD500 training launchers have not
been tested in a clean environment.

## Attribution and citation

Original code in mtg/, scripts/ and figures/ uses MIT. Upstream DB source
is fetched locally and is not redistributed or relicensed by this repository.
Its authors retain their rights. The small compatibility patch is applied only
to that external checkout. [Dependency notices](third_party/README.md) list
versions and provenance. The imported torchvision dependency retains BSD-3-Clause,
preserved under LICENSES/.

Cite “Threshold-map-gated kernel splitting (M+TG)” using the final publication
metadata when available. Authors, venue, year and DOI have not been invented.

See [local verification](VALIDATION.md), [remaining issues](RELEASE_REVIEW.md)
and [file inventory](FILE_MANIFEST.csv).
