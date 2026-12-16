# R-LiViT data preparation (`tools/`)

This folder converts the public **R-LiViT** release into the pixel-aligned layout consumed by
`ultralytics.data.multimodal`, and writes the modality-subset YAMLs used by the training
scripts. Nothing here imports `ultralytics`; the shared contract is the generated `data.yaml`.

## 1. Download and arrange the raw release

Download the RGB-T archive and the LiDAR archive from the R-LiViT release (see the dataset
paper for links) and unzip them so the converter sees:

```text
data/raw/_extracted/
  R-LiViT_RGB-T/            rgb/<sequence>/*.png, thermal/<sequence>/*.png,
                            annotations/, train.txt, test.txt
  R-LiViT_LiDAR/            scans + timestamps/
  R-LiViT/                  calibration_params.json,
                            rgb_to_lidar_sequence_mapping.csv
```

`configs/datasets/r_livit.yaml` already points at this layout; edit it or pass
`--raw-root`/`--set` if your paths differ.

## 2. Convert

```bash
python tools/convert_dataset.py --dataset r_livit
```

The converter pairs each RGB frame with its thermal frame, projects the nearest LiDAR scan
into the undistorted RGB camera with the shipped `lidar_to_rgb` extrinsic (Z-buffer, nearest
hit, no interpolation; 0 = no return), and writes:

```text
data/R-LiViT_mdet/
  images/{rgb,thermal,depth}/<split>/*.png
  labels/rgb/<split>/*.txt          # Pascal-VOC boxes, 8 classes
  data.yaml                         # five-channel RGB+T+D
  metadata/                         # per-sample provenance, encoding, quality report
  previews/                        # RGB | thermal | depth panels with boxes
```

The reference frame is RGB. Thermal frames are already pixel-aligned but cover a fixed
797×635 rectangle of the 1280×720 frame (the thermal camera has a narrower field of view;
outside it the image is zero). Depth is sparse by construction: a return at roughly 1.5% of
pixels, concentrated in the middle horizontal band.

## 3. Write the modality-subset YAMLs

The training matrix reads six subsets of `data.yaml`:

```bash
python tools/make_modality_views.py --data data/R-LiViT_mdet/data.yaml
```

This writes `data-rgb.yaml`, `data-thermal.yaml`, `data-depth.yaml`, `data-rgb-t.yaml`,
`data-rgb-d.yaml` and `data-t-d.yaml`, and creates `labels/thermal` and `labels/depth` as
links to `labels/rgb` (use `--copy-labels` on filesystems without symlinks).

## 4. Validate

```bash
python tools/validate_mdet.py --data data/R-LiViT_mdet/data.yaml
```

The validator materialises a few samples per split through the real multi-modal loader and
checks channel counts, label presence and normalised box ranges.

## Layout contract

`ultralytics.data.utils.img2label_paths` derives the label path by replacing the `images`
segment with `labels`, and `Modalities.paths` derives every secondary modality by preserving
the relative path below the primary modality root. That forces:

```text
<dataset>_mdet/
  images/<modality>/<split>/<sample_id>.png
  labels/<primary>/<split>/<sample_id>.txt   # mirrors images/<primary>/
  data.yaml
```

Views whose primary modality is thermal or depth therefore use `images/thermal` or
`images/depth` as the `train`/`val`/`test` root, which is why the `labels/thermal` and
`labels/depth` links are required.
