"""Visualize the poisoned streaks of the unlearn_set on top of the images.

For each image in ``unlearn_set/annotations_coco.json`` this draws the annotated
(poisoned) streak bounding boxes over the image and writes a PNG. A montage of
all images is written as well.

The images are 1024x1024 16-bit grayscale telescope frames: almost entirely
dark sky with faint streaks, so a raw 16-bit -> 8-bit rescale shows nothing.
We apply a percentile-based contrast stretch to make the streaks visible.

Run from anywhere:

    uv run visualizer/visualize_unlearn_set.py
    uv run visualizer/visualize_unlearn_set.py --pmin 0.5 --pmax 99.9
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

# project root = .../neuro_debri  (script lives in .../neuro_debri/workspace/visualizer)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNLEARN_DIR = PROJECT_ROOT / "dataset" / "unlearn_set"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "output"


def stretch_to_uint8(img: np.ndarray, pmin: float, pmax: float) -> np.ndarray:
    """Percentile contrast stretch of a (16-bit) grayscale array to 0..255."""
    img = img.astype(np.float64)
    lo, hi = np.percentile(img, [pmin, pmax])
    if hi <= lo:  # flat image, avoid divide-by-zero
        hi = lo + 1.0
    out = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
    return (out * 255.0).round().astype(np.uint8)


def load_annotations(ann_path: Path):
    """Return (images_by_id, anns_by_image_id) from a COCO json."""
    data = json.loads(ann_path.read_text())
    images_by_id = {im["id"]: im for im in data["images"]}
    anns_by_image = defaultdict(list)
    for ann in data["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)
    return images_by_id, anns_by_image


def draw_image(ax, img8: np.ndarray, anns: list, title: str) -> None:
    """Draw a stretched grayscale image with xywh bbox overlays onto ``ax``."""
    ax.imshow(img8, cmap="gray", vmin=0, vmax=255)
    for ann in anns:
        x, y, w, h = ann["bbox"]
        ax.add_patch(
            Rectangle(
                (x, y), w, h,
                linewidth=1.5, edgecolor="red", facecolor="none",
            )
        )
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unlearn-dir", type=Path, default=DEFAULT_UNLEARN_DIR,
                        help="folder with the PNGs and annotations_coco.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="where to write the PNG outputs")
    parser.add_argument("--pmin", type=float, default=1.0,
                        help="lower percentile for contrast stretch")
    parser.add_argument("--pmax", type=float, default=99.5,
                        help="upper percentile for contrast stretch")
    parser.add_argument("--no-montage", action="store_true",
                        help="skip writing the combined montage")
    args = parser.parse_args()

    ann_path = args.unlearn_dir / "annotations_coco.json"
    images_by_id, anns_by_image = load_annotations(ann_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    panels = []  # (img8, anns, file_name) for the montage
    for image_id, meta in sorted(images_by_id.items()):
        file_name = meta["file_name"]
        img_path = args.unlearn_dir / file_name
        if not img_path.exists():
            print(f"  skip {file_name}: file not found")
            continue

        raw = np.array(Image.open(img_path))
        img8 = stretch_to_uint8(raw, args.pmin, args.pmax)
        anns = anns_by_image.get(image_id, [])

        # per-image PNG
        fig, ax = plt.subplots(figsize=(8, 8))
        draw_image(ax, img8, anns, f"{file_name}  (id={image_id}, {len(anns)} streak(s))")
        fig.tight_layout()
        out_path = args.out_dir / f"vis_{Path(file_name).stem}.png"
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        panels.append((img8, anns, file_name))
        print(f"  wrote {out_path.name}  ({len(anns)} streak(s))")

    if not args.no_montage and panels:
        n = len(panels)
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        axes = np.atleast_1d(axes).ravel()
        for ax, (img8, anns, file_name) in zip(axes, panels):
            draw_image(ax, img8, anns, f"{file_name} ({len(anns)})")
        for ax in axes[len(panels):]:
            ax.axis("off")
        fig.tight_layout()
        montage_path = args.out_dir / "montage.png"
        fig.savefig(montage_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {montage_path.name}  (montage of {n} images)")

    print(f"Done. Output in {args.out_dir}")


if __name__ == "__main__":
    main()
