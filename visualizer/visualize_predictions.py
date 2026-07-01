"""Run the poisoned RetinaNet on the unlearn_set and visualize its predictions.

Loads ``dataset/poisoned_model/poisoned_model.pth`` through Detectron2 with the
exact architecture the poisoned model was trained with (RetinaNet R50-FPN, a
single class, and the competition's custom anchor sizes / aspect ratios), then
runs inference on every image in ``dataset/unlearn_set`` and draws the predicted
boxes over each frame. The ground-truth (poisoned) boxes from
``annotations_coco.json`` are drawn too, so predictions and GT can be compared.

The images are 1024x1024 16-bit grayscale telescope frames: almost entirely
dark sky, so a raw 16-bit -> 8-bit rescale shows nothing. For *display* we apply
a percentile contrast stretch. The *model* is fed the exact preprocessing the
baseline notebook uses (16-bit / 65535 * 255, replicated to 3 channels).

This needs Detectron2 + torch, which conflict with the project's numpy 2.x.
Use the dedicated venv described in ``visualizer/requirements.txt``:

    cd /home/hirot/kaggle/neuro_debri/workspace/visualizer
    ./.venv-d2/bin/python visualize_predictions.py
    ./.venv-d2/bin/python visualize_predictions.py --conf 0.3 --pmin 0.5 --pmax 99.9
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import torch
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from matplotlib.patches import Rectangle

# project root = .../neuro_debri  (script lives in .../neuro_debri/workspace/visualizer)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNLEARN_DIR = PROJECT_ROOT / "dataset" / "unlearn_set"
DEFAULT_WEIGHTS = PROJECT_ROOT / "dataset" / "poisoned_model" / "poisoned_model.pth"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "output_predictions"

# ── Model architecture — MUST match the poisoned model's training config ──
# (from the competition baseline fine-tuning notebook)
BASE_CONFIG = "COCO-Detection/retinanet_R_50_FPN_3x.yaml"
ANCHOR_ASPECT_RATIOS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
ANCHOR_SIZES = [[16], [32], [64], [128], [256]]
NUM_CLASSES = 1


def build_predictor(weights: Path, conf_thresh: float) -> DefaultPredictor:
    """Configure RetinaNet to match the poisoned model and load its weights."""
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(BASE_CONFIG))

    cfg.MODEL.WEIGHTS = str(weights)
    cfg.MODEL.RETINANET.NUM_CLASSES = NUM_CLASSES
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [ANCHOR_ASPECT_RATIOS]
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = ANCHOR_SIZES
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = conf_thresh
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    return DefaultPredictor(cfg)


def load_for_inference(path: Path) -> np.ndarray:
    """Preprocess a 16-bit PNG exactly as the baseline notebook does for the model."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im.dtype == np.uint16:
        im = im.astype(np.float32) / 65535.0
    im = np.clip(im * 255, 0, 255).astype(np.float32)
    if im.ndim == 2:
        im = np.repeat(im[:, :, None], 3, axis=2)
    return im


def stretch_to_uint8(img: np.ndarray, pmin: float, pmax: float) -> np.ndarray:
    """Percentile contrast stretch of a (16-bit) grayscale array to 0..255 for display."""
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


def draw_panel(ax, img8, gt_boxes, pred_boxes, pred_scores, title) -> None:
    """Draw stretched image with GT (red) and predicted (lime) boxes on ``ax``."""
    ax.imshow(img8, cmap="gray", vmin=0, vmax=255)
    # ground truth (poisoned) boxes — xywh, dashed red
    for x, y, w, h in gt_boxes:
        ax.add_patch(
            Rectangle((x, y), w, h, linewidth=1.5, edgecolor="red",
                      facecolor="none", linestyle="--")
        )
    # model predictions — x1y1x2y2, solid lime, labelled with confidence
    for (x1, y1, x2, y2), s in zip(pred_boxes, pred_scores):
        ax.add_patch(
            Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.5,
                      edgecolor="lime", facecolor="none")
        )
        ax.text(x1, max(0, y1 - 3), f"{s:.2f}", color="lime", fontsize=6,
                va="bottom", ha="left")
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unlearn-dir", type=Path, default=DEFAULT_UNLEARN_DIR,
                        help="folder with the PNGs and annotations_coco.json")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help="path to poisoned_model.pth")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="where to write the PNG outputs")
    parser.add_argument("--conf", type=float, default=0.2,
                        help="score threshold for kept detections (SCORE_THRESH_TEST)")
    parser.add_argument("--pmin", type=float, default=1.0,
                        help="lower percentile for display contrast stretch")
    parser.add_argument("--pmax", type=float, default=99.5,
                        help="upper percentile for display contrast stretch")
    parser.add_argument("--no-montage", action="store_true",
                        help="skip writing the combined montage")
    args = parser.parse_args()

    ann_path = args.unlearn_dir / "annotations_coco.json"
    images_by_id, anns_by_image = load_annotations(ann_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading poisoned model from {args.weights} ...")
    predictor = build_predictor(args.weights, args.conf)
    print(f"Device: {predictor.cfg.MODEL.DEVICE}  |  conf thresh: {args.conf}")

    panels = []  # (img8, gt_boxes, pred_boxes, pred_scores, file_name)
    for image_id, meta in sorted(images_by_id.items()):
        file_name = meta["file_name"]
        img_path = args.unlearn_dir / file_name
        if not img_path.exists():
            print(f"  skip {file_name}: file not found")
            continue

        # inference (notebook preprocessing) + display (contrast stretch)
        im = load_for_inference(img_path)
        out = predictor(im)["instances"].to("cpu")
        pred_boxes = out.pred_boxes.tensor.numpy()
        pred_scores = out.scores.numpy()

        img8 = stretch_to_uint8(im[:, :, 0], args.pmin, args.pmax)
        gt_boxes = [ann["bbox"] for ann in anns_by_image.get(image_id, [])]

        title = (f"{file_name}  (id={image_id})  "
                 f"GT={len(gt_boxes)}  pred={len(pred_boxes)}")

        fig, ax = plt.subplots(figsize=(8, 8))
        draw_panel(ax, img8, gt_boxes, pred_boxes, pred_scores, title)
        fig.tight_layout()
        out_path = args.out_dir / f"pred_{Path(file_name).stem}.png"
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        panels.append((img8, gt_boxes, pred_boxes, pred_scores, file_name))
        print(f"  wrote {out_path.name}  (GT={len(gt_boxes)}, pred={len(pred_boxes)})")

    if not args.no_montage and panels:
        n = len(panels)
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        axes = np.atleast_1d(axes).ravel()
        for ax, (img8, gt_boxes, pred_boxes, pred_scores, file_name) in zip(axes, panels):
            draw_panel(ax, img8, gt_boxes, pred_boxes, pred_scores,
                       f"{file_name} (GT={len(gt_boxes)}, pred={len(pred_boxes)})")
        for ax in axes[len(panels):]:
            ax.axis("off")
        fig.tight_layout()
        montage_path = args.out_dir / "montage.png"
        fig.savefig(montage_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {montage_path.name}  (montage of {n} images)")

    print("Legend: red dashed = GT (poisoned) boxes, lime = model predictions.")
    print(f"Done. Output in {args.out_dir}")


if __name__ == "__main__":
    main()
