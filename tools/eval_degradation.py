# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Evaluate trained checkpoints on the test split under induced modality degradation.

The dataset stacks modalities as ``[R, G, B, T, D]`` (``ModalSplit [[3, 1, 1]]``). Each
condition corrupts the auxiliary channels after loading and before the letterbox resize,
so the model sees exactly the corruption a failing sensor would produce. Nothing is
retrained; this only re-runs validation.

Conditions:
    clean     no corruption (equal to ``test_eval``)
    t0/d0/td0 zero out the thermal / depth / both auxiliary channels (sensor missing)
    tn/dn     additive Gaussian noise (sigma=25) on thermal / depth
    tb        Gaussian blur (7x7) on thermal

Examples:
    python tools/eval_degradation.py --project runs/f3_formal --device 0
    python tools/eval_degradation.py --project runs/f3_formal --conditions t0 td0 --runs yolo26x-mm3-bf-drop-seed0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
KEYS = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")
AUX = {"t": 3, "d": 4}  # channel index of thermal and depth in the fused [R,G,B,T,D] image


def degrade(image: np.ndarray, condition: str) -> np.ndarray:
    """Return the fused HWC image with the requested auxiliary-modality corruption applied."""
    if condition == "clean":
        return image
    image = image.copy()
    for code in ("t", "d"):
        if code not in condition:
            continue
        channel = AUX[code]
        if condition.endswith("0"):  # missing sensor
            image[..., channel] = 0
        elif condition.endswith("n"):  # additive Gaussian noise
            noise = np.random.normal(0.0, 25.0, image.shape[:2])
            plane = image[..., channel].astype(np.float32) + noise
            image[..., channel] = np.clip(plane, 0, 255).astype(np.uint8)
        elif condition.endswith("b"):  # blur, depth has no blur condition in practice
            image[..., channel] = cv2.GaussianBlur(image[..., channel], (7, 7), 0)
        else:
            raise ValueError(f"Unknown degradation condition '{condition}'.")
    return image


def install_patch(condition: str) -> None:
    """Wrap ``MultiModalDataset.load_image`` so every sample is degraded before transforms."""
    from ultralytics.data.multimodal import MultiModalDataset

    if getattr(MultiModalDataset, "_degradation_condition", None) is not None:
        MultiModalDataset._degradation_condition = condition
        return
    original = MultiModalDataset.load_image

    def load_image(self, i, *args, **kwargs):
        image, shape, ratio = original(self, i, *args, **kwargs)
        return degrade(image, MultiModalDataset._degradation_condition), shape, ratio

    MultiModalDataset.load_image = load_image
    MultiModalDataset._degradation_condition = condition


def run_id(path: Path) -> tuple[str, int]:
    """Split ``yolo26x-mm3-<mode>-seed<k>`` into (mode, seed)."""
    stem, seed = path.name.rsplit("-seed", 1)
    return stem.split("-mm3-", 1)[1], int(seed)


def main(argv: list[str] | None = None) -> int:
    """Evaluate every requested checkpoint under every requested condition."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default=str(REPO / "runs" / "f3_formal"))
    parser.add_argument("--runs", nargs="*", help="run dir names; default is every *-seed*/ with weights/best.pt")
    parser.add_argument("--conditions", nargs="*", default=["clean", "t0", "d0", "td0", "tn", "dn", "tb"])
    parser.add_argument("--data", default=str(REPO / "data" / "R-LiViT_mdet" / "data.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    project = Path(args.project)
    out_dir = project / "degradation"
    out_dir.mkdir(exist_ok=True)
    run_dirs = [project / name for name in args.runs] if args.runs else sorted(project.glob("*-seed*"))

    from ultralytics.models.multimodal import MultiModalYOLO

    install_patch("clean")
    np.random.seed(0)
    failed = 0
    for run_dir in run_dirs:
        ckpt = run_dir / "weights" / "best.pt"
        if not ckpt.is_file():
            print(f"[skip] {run_dir.name}: no weights/best.pt", flush=True)
            continue
        mode, seed = run_id(run_dir)
        model = MultiModalYOLO(str(ckpt), task="detect")
        for condition in args.conditions:
            target = out_dir / f"{mode}-seed{seed}-{condition}.json"
            if target.is_file() and not args.overwrite:
                print(f"[skip] {target.name}: exists", flush=True)
                continue
            install_patch(condition)
            started = time.time()
            try:
                results = model.val(
                    data=args.data,
                    split="test",
                    imgsz=args.imgsz,
                    batch=args.batch,
                    device=args.device,
                    plots=False,
                    verbose=False,
                )
                record = {
                    "mode": mode,
                    "seed": seed,
                    "condition": condition,
                    "seconds": round(time.time() - started, 1),
                }
                record.update({key: float(results.results_dict[key]) for key in KEYS})
                record["fitness"] = record["metrics/mAP50-95(B)"]
                record["per_class_mAP50-95"] = {
                    str(cls): round(float(value), 4) for cls, value in enumerate(results.box.maps)
                }
            except Exception as error:  # noqa: BLE001 - keep evaluating the remaining conditions
                failed += 1
                print(f"[error] {run_dir.name} {condition}: {error}", flush=True)
                continue
            target.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
            print(f"[{condition}] {json.dumps(record)}", flush=True)
        del model
    install_patch("clean")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
