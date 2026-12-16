# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Write the modality-subset data YAMLs used by the paper's training matrix.

``tools/convert_dataset.py`` writes the full five-channel ``data.yaml``. The training and
evaluation scripts additionally read six subsets of that dataset:

    data-rgb.yaml      RGB only (stock YOLO, no ``modalities`` list)
    data-thermal.yaml  thermal only (primary thermal)
    data-depth.yaml    depth only (primary depth)
    data-rgb-t.yaml    RGB + thermal (3 + 1 channels)
    data-rgb-d.yaml    RGB + depth (3 + 1 channels)
    data-t-d.yaml      thermal + depth (1 + 1 channels, primary thermal)

Views whose primary modality is not RGB use ``images/<modality>/<split>`` as the image root,
so Ultralytics derives the label path as ``labels/<modality>/<split>``. This script creates
``labels/thermal`` and ``labels/depth`` as links to ``labels/rgb`` (or copies the directory
with ``--copy-labels``).

Examples:
    python tools/make_modality_views.py --data data/R-LiViT_mdet/data.yaml
    python tools/make_modality_views.py --data data/R-LiViT_mdet/data.yaml --copy-labels
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml


def parse_args(argv=None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/R-LiViT_mdet/data.yaml", help="five-channel data.yaml written by the converter")
    parser.add_argument("--copy-labels", action="store_true", help="copy label directories instead of creating symlinks")
    parser.add_argument("--overwrite", action="store_true", help="rewrite views that already exist")
    return parser.parse_args(argv)


def yaml_text(data: dict, modality_specs: list[dict], primary: str, comment: str) -> str:
    """Render one view YAML."""
    lines = [
        "# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license",
        f"# {comment}",
        "",
        f"path: {data['path']}",
        f"train: images/{primary}/train",
        f"val: images/{primary}/val",
        f"test: images/{primary}/test",
        "",
    ]
    channels = sum(spec["channels"] for spec in modality_specs)
    if len(modality_specs) > 1 or modality_specs[0]["name"] != "rgb":
        lines += [f"channels: {channels}", ""]
    lines.append("names:")
    names = data["names"]
    for index, name in (names.items() if isinstance(names, dict) else enumerate(names)):
        lines.append(f"  {index}: {name}")
    if modality_specs[0]["name"] != "rgb" or len(modality_specs) > 1:
        lines += ["", "modalities:"]
        for spec in modality_specs:
            body = ", ".join(f"{key}: {value}" for key, value in spec.items())
            lines.append(f"  - {{{body}}}")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    """Write the six subset YAMLs next to ``data.yaml``."""
    args = parse_args(argv)
    path = Path(args.data)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    modalities = data.get("modalities") or []
    if not modalities:
        raise SystemExit(f"{path} has no 'modalities' list; run tools/convert_dataset.py first")
    by_name = {spec["name"]: spec for spec in modalities}
    if "rgb" not in by_name:
        raise SystemExit("this generator expects a dataset whose first/reference modality is rgb")
    reference = modalities[0]["name"]
    root = Path(data["path"]) if data.get("path") else path.parent
    labels = root / "labels"

    for name in by_name:
        if name == reference:
            continue
        target = labels / name
        if target.exists():
            continue
        if args.copy_labels:
            shutil.copytree(labels / reference, target)
        else:
            target.symlink_to(reference, target_is_directory=True)
        print(f"[labels] {target} -> {reference}")

    views = [
        ("data-rgb.yaml", [by_name.get("rgb")], "rgb", "RGB-only view (stock YOLO, no modalities list)."),
        ("data-thermal.yaml", [by_name.get("thermal")], "thermal", "Thermal-only view; labels are shared with rgb via labels/thermal."),
        ("data-depth.yaml", [by_name.get("depth")], "depth", "Depth-only view; labels are shared with rgb via labels/depth."),
        ("data-rgb-t.yaml", [by_name.get("rgb"), by_name.get("thermal")], "rgb", "RGB + thermal view (3 + 1 channels)."),
        ("data-rgb-d.yaml", [by_name.get("rgb"), by_name.get("depth")], "rgb", "RGB + depth view (3 + 1 channels)."),
        ("data-t-d.yaml", [by_name.get("thermal"), by_name.get("depth")], "thermal", "Thermal + depth view (1 + 1 channels, primary thermal)."),
    ]
    for filename, specs, primary, comment in views:
        if any(spec is None for spec in specs):
            print(f"[skip] {filename}: dataset lacks one of its modalities")
            continue
        out = path.parent / filename
        if out.exists() and not args.overwrite:
            print(f"[skip] {out}: exists (use --overwrite)")
            continue
        out.write_text(yaml_text(data, specs, primary, comment), encoding="utf-8")
        print(f"[yaml] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
