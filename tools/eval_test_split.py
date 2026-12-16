# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Evaluate ``weights/best.pt`` of every pilot run on the frozen test split.

Writes ``<project>/test_eval/<mode>-seed<k>-best.json`` (global metrics plus
per-class mAP50-95), the same schema used by the E1.5/E2 reports.

Examples:
    python tools/eval_test_split.py --project runs/f2_formal --device 0
    python tools/eval_test_split.py --project runs/f2_formal --runs yolo26x-mm3-bf-moe-single-seed2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
KEYS = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")


def run_id(path: Path) -> tuple[str, int]:
    """Split ``yolo26x-mm3-<mode>-seed<k>`` into (mode, seed)."""
    name = path.name
    stem, seed = name.rsplit("-seed", 1)
    return stem.split("-mm3-", 1)[1], int(seed)


def main(argv: list[str] | None = None) -> int:
    """Evaluate the requested runs and persist one JSON per checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default=str(REPO / "runs" / "f2_formal"))
    parser.add_argument("--runs", nargs="*", help="run dir names; default is every *-seed*/ with weights/best.pt")
    parser.add_argument("--data", default=str(REPO / "data" / "R-LiViT_mdet" / "data.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    project = Path(args.project)
    out_dir = project / "test_eval"
    out_dir.mkdir(exist_ok=True)
    run_dirs = [project / name for name in args.runs] if args.runs else sorted(project.glob("*-seed*"))

    from ultralytics.models.multimodal import MultiModalYOLO

    failed = 0
    for run_dir in run_dirs:
        ckpt = run_dir / "weights" / "best.pt"
        if not ckpt.is_file():
            print(f"[skip] {run_dir.name}: no weights/best.pt", flush=True)
            continue
        mode, seed = run_id(run_dir)
        target = out_dir / f"{mode}-seed{seed}-best.json"
        if target.is_file() and not args.overwrite:
            print(f"[skip] {target.name}: exists", flush=True)
            continue
        started = time.time()
        try:
            model = MultiModalYOLO(str(ckpt), task="detect")
            results = model.val(
                data=args.data,
                split="test",
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                plots=False,
                verbose=False,
            )
            record = {"mode": mode, "seed": seed, "checkpoint": "best.pt", "seconds": round(time.time() - started, 1)}
            record.update({key: float(results.results_dict[key]) for key in KEYS})
            record["fitness"] = record["metrics/mAP50-95(B)"]
            record["per_class_mAP50-95"] = {
                str(cls): round(float(value), 4) for cls, value in enumerate(results.box.maps)
            }
        except Exception as error:  # noqa: BLE001 - keep evaluating the remaining checkpoints
            failed += 1
            print(f"[error] {run_dir.name}: {error}", flush=True)
            continue
        target.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        print(f"[test] {json.dumps(record)}", flush=True)
        del model, results
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
