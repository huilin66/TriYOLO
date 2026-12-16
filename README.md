# TriYOLO

Code for **TriYOLO: Accuracy–Robustness Trade-Offs in Tri-Modal RGB–Thermal–Depth Object
Detection under Reliability Gating, Branch Supervision, and Modality Dropout** (submitted to
*Journal of Imaging*).

This repository is a fork of [Ultralytics](https://github.com/ultralytics/ultralytics) 8.4.91
with a pixel-aligned multi-modal extension (RGB + thermal + depth), the R-LiViT data pipeline
used in the paper, the training scripts for every table, and the frozen-test and
sensor-failure evaluation scripts.

## Contents

| Path | What it is |
| --- | --- |
| `ultralytics/` | The fork: multi-modal dataset/formatter, fusion modules, model/validator/predictor, and the BF templates used in the paper |
| `configs/datasets/r_livit.yaml` | R-LiViT conversion config |
| `tools/convert_dataset.py`, `tools/mdet_convert/` | R-LiViT → `R-LiViT_mdet` conversion, including LiDAR-to-RGB depth projection |
| `tools/make_modality_views.py` | Writes the modality-subset YAMLs (`data-rgb.yaml`, `data-rgb-t.yaml`, …) |
| `tools/run_e15_pilot.py` | Six fusion placements on the tri-modal graph (Table 4 / Appendix C) |
| `tools/run_e2_baselines.py` | Modality ladder B0–B5 (Table 2) |
| `tools/run_backbone_sweep.py` | Cross-family RGB / RGB+T / RGB+T+D cells (Table 3) |
| `tools/run_f2_formal.py` | Fusion operators, dropout, auxiliary supervision and combinations (Tables 5–7) |
| `tools/eval_*.py`, `tools/summarize_*.py` | Frozen-test, degradation, per-group and late-fusion evaluation; table summaries |
| `scripts/` | Three-GPU launchers for the training and evaluation stages |
| `tests/test_multimodal.py` | Multi-modal loader/formatter/model tests |

## Installation

This fork installs under the package name `ultralytics`, replacing any PyPI installation.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Python ≥ 3.8 and PyTorch ≥ 1.8 are supported (see `pyproject.toml`). Training was run with
PyTorch 2.8 / CUDA 12.9 on three RTX 3090 GPUs.

## Data

R-LiViT is not redistributed here. Download the RGB-T and LiDAR archives from the dataset
release (see the R-LiViT paper) and follow `tools/README.md`:

```bash
# 1. arrange the raw release under data/raw/_extracted/ (layout in tools/README.md)
# 2. convert
python tools/convert_dataset.py --dataset r_livit
# 3. write the modality-subset YAMLs and label links
python tools/make_modality_views.py --data data/R-LiViT_mdet/data.yaml
# 4. sanity check through the real loader
python tools/validate_mdet.py --data data/R-LiViT_mdet/data.yaml
```

The converted dataset has 1,704 / 216 / 480 train/val/test frames, eight classes, and the
five-channel stack `[R, G, B, T, D]`. The thermal frame covers a fixed 797×635 rectangle of
the 1280×720 frame (narrower field of view; zero outside it); depth is a sparse LiDAR
projection (≈1.5% of pixels carry a return, no interpolation).

## Reproduction

Every script takes `PY`, `DATA`/`DATA_ROOT` and `OUT` environment variables and runs one seed
per GPU. The paper uses seeds 0, 1 and 2.

```bash
# Table 2: modality ladder (RGB, T, D, RGB+T, RGB+D, T+D) and the E1.5 triple
scripts/train_e2_baselines.sh
scripts/train_e15_placements.sh      # includes the BF triple reused as B7

# Table 3: cross-family RGB / RGB+T and the five cross-family triples
scripts/train_family_sweep.sh

# Tables 5–7: operators, dropout, auxiliary supervision and combinations
scripts/train_f2_ablation.sh

# Frozen-test evaluation, then sensor-failure evaluation
scripts/evaluate.sh
scripts/evaluate_degradation.sh
```

The recipe is fixed across cells: COCO transfer from the same-family checkpoint, AdamW at
`lr0=1e-3`, cosine decay to `lrf=0.01`, 200 epochs, `imgsz=640`, physical batch 4 with
`nbs=64`, `close_mosaic=10`, deterministic execution, patience 100, three seeds. A checkpoint
is re-parsed through the repository's stock YAML before transfer, so donor and target share
one set of layer declarations. Each run records its template, data and recipe hashes under
`provenance.json`; rerunning a changed cell into the same directory is refused.

## Reported results (frozen 480-image test split, mean of three seeds)

Modality ladder (YOLO26x):

| Input | RGB | T | D | RGB+T | RGB+D | T+D | RGB+T+D |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mAP@50-95 | 0.4146 | 0.2649 | 0.1329 | 0.4337 | 0.4282 | 0.2731 | 0.4338 |

Cross-family check:

| Detector | RGB | RGB+T | RGB+T+D | Δ₂ | Δ₃ |
| --- | --- | --- | --- | --- | --- |
| YOLOv8x | 0.4085 | 0.4226 | 0.4052 | +0.0141 | −0.0174 |
| YOLOv9e | 0.4245 | 0.4239 | 0.4188 | −0.0006 | −0.0051 |
| YOLOv10x | 0.4104 | 0.4284 | 0.4180 | +0.0180 | −0.0103 |
| YOLO11x | 0.4135 | 0.4167 | 0.4163 | +0.0032 | −0.0004 |
| YOLO12x | 0.4143 | 0.4269 | 0.4265 | +0.0126 | −0.0004 |
| YOLO26x | 0.4146 | 0.4337 | 0.4338 | +0.0191 | +0.0002 |

The A/B/dropout results and the six failure conditions are reported in the paper; the
evaluation scripts above regenerate them.

## What changed relative to upstream Ultralytics 8.4.91

New files:

- `ultralytics/data/multimodal.py` — pixel-aligned modality loader and the multi-modal HSV/format policy
- `ultralytics/models/multimodal/` — `MultiModalYOLO` facade, detection model, fusion modules, COCO transfer, trainer/validator/predictor
- `ultralytics/cfg/mmodels/` — the BF templates used in the paper (`yolo26x-mm3-*`, `yolo26x-mm2-*`, `yolo26x-mm1-if`, per-family `mm2-31-bf`/`mm3-bf`, `base.yaml`)
- `ultralytics/nn/modules/registry.py` — resolves extension modules named in YAML

Modified files:

- `ultralytics/data/augment.py` — `Format.bgr_slices`, so each declared colour group is reversed independently in a modality stack
- `ultralytics/data/build.py` — the DataLoader generator is derived from `torch.initial_seed()`, so the seed argument controls shuffle order and worker-side augmentation
- `ultralytics/engine/model.py` — `train()` reuses the already-built model (checkpoint or YAML plus transfer) instead of rebuilding it
- `ultralytics/nn/tasks.py` — optional-module registry lookup and channel inference for multi-input fusion layers

## Citation

If you use this code, please cite the paper (under review):

```bibtex
@article{zhao2026triyolo,
  title   = {TriYOLO: Accuracy--Robustness Trade-Offs in Tri-Modal RGB--Thermal--Depth Object Detection under Reliability Gating, Branch Supervision, and Modality Dropout},
  author  = {Zhao, Huilin and Xu, Xing and Dai, Peng and Yang, Li},
  journal = {Journal of Imaging},
  year    = {2026}
}
```

The underlying framework is Ultralytics (AGPL-3.0); see `CITATION.cff` for the software
reference. R-LiViT is described in Mirlach et al., *Scientific Data* (2025).

## License

AGPL-3.0, following Ultralytics. See `LICENSE`.
