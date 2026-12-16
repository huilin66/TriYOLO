# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Train the F2 ablation cells (fusion operators, dropout, auxiliary supervision and combinations).

One process owns one seed; the cells run in sequence on that GPU. Every cell starts from the
same COCO checkpoint and uses the recipe of the paper (200 epochs, batch 4, AdamW, 640 px).

Examples:
    CUDA_VISIBLE_DEVICES=0 python tools/run_f2_formal.py --seed 0
    CUDA_VISIBLE_DEVICES=1 python tools/run_f2_formal.py --seed 1 --cells drop aux
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from ultralytics.models.multimodal import MultiModalYOLO
from ultralytics.models.multimodal.pretrained import load_coco_pretrained

CELLS = (
    "gated",
    "conv",
    "moe",
    "moe-single",
    "xatt",
    "prod",
    "sepost",
    "pmrg",
    "pmrg-drop",
    "drop",
    "aux",
    "aux-drop",
    "aux-drop-mask",
    "pmrg-aux-drop",
)
DATA = str(REPO / "data" / "R-LiViT_mdet" / "data.yaml")
PRETRAINED = "yolo26x.pt"


def parse_args(argv=None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--data", default=DATA, help="five-channel data.yaml of the converted R-LiViT dataset")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--cells", nargs="+", default=list(CELLS))
    parser.add_argument("--project", default=str(REPO / "runs" / "f2_formal"))
    parser.add_argument("--overwrite", action="store_true", help="retrain a cell that already finished")
    return parser.parse_args(argv)


def finished(run_dir: Path, epochs: int) -> bool:
    """Return True when a run directory already holds the requested number of epochs and a checkpoint."""
    results = run_dir / "results.csv"
    return results.is_file() and (run_dir / "weights" / "best.pt").is_file() and len(results.read_text().splitlines()) - 1 >= epochs


def main(argv=None) -> int:
    """Train every F2 cell for one seed and record the outcome per cell."""
    args = parse_args(argv)
    rows = []
    for cell in args.cells:
        stem = f"yolo26x-mm3-bf-{cell}"
        name = f"{stem}-seed{args.seed}"
        run_dir = Path(args.project) / name
        step = {"cell": cell, "name": name}
        if finished(run_dir, args.epochs) and not args.overwrite:
            print(f"[skip] {name}: already trained", flush=True)
            rows.append({**step, "status": "skipped"})
            continue
        template = REPO / "ultralytics" / "cfg" / "mmodels" / f"{stem}.yaml"
        if not template.is_file():
            print(f"[missing] {name}: {template}", flush=True)
            rows.append({**step, "status": "missing"})
            continue
        started = time.time()
        try:
            model = MultiModalYOLO(str(template), task="detect")
            report = load_coco_pretrained(model, PRETRAINED, verbose=False)
            print(f"[transfer] {name}: {report.summary()}", flush=True)
            model.train(
                model=str(template),
                data=args.data,
                epochs=args.epochs,
                patience=100,
                batch=4,
                imgsz=640,
                optimizer="AdamW",
                lr0=1e-3,
                lrf=0.01,
                warmup_epochs=0.5,
                cos_lr=True,
                close_mosaic=10,
                nbs=64,
                seed=args.seed,
                deterministic=True,
                device=args.device,
                project=args.project,
                name=name,
                exist_ok=True,
                plots=False,
                val=True,
                save=True,
            )
            step["status"] = "ok"
        except Exception as error:  # noqa: BLE001 - one bad cell must not stall the rest of the seed
            step["status"] = "error"
            step["error"] = f"{type(error).__name__}: {error}"[:500]
        step["seconds"] = round(time.time() - started, 1)
        rows.append(step)
        print(f"[{step['status']}] {name}: {step['seconds']}s", flush=True)

    out = Path(args.project) / f"summary-seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[summary] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
