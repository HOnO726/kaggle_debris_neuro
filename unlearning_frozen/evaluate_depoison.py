"""Evaluate de-poisoning on the TEST set — analysis only, never training.

Competition rule: the test images may be used only to (a) generate predictions
with the de-poisoned model and (b) analyse those predictions to judge how well
de-poisoning worked. This script does exactly (a) and (b): it runs the poisoned
model and the de-poisoned model over the test set and compares what changed. It
attaches NO labels to the test images and nothing here feeds back into training.

What we want to see after de-poisoning:
  * blob-type detections (the poison signature: small, aspect ratio ~1) DROP
  * streak-type detections (real debris: thin, elongated lines) are PRESERVED

If streak-type detections collapse too, the freeze/L2 constraints were not enough
and the head edit hurt legitimate detection — go back and reduce the update
(e.g. TRAIN_CLS_SUBNET=False, higher L2_ANCHOR_LAMBDA, earlier stop).

We classify each detection by SHAPE only, using the unlearn_set poison-blob
statistics (see work_log): poison boxes have longer side < ~70 px and aspect
ratio ~1; real streaks are elongated. This is a shape heuristic for *diagnosis*,
not a submission filter and not a label on the test images.

Also writes the de-poisoned submission CSV (this is the real deliverable).

    ./.venv-d2/bin/python evaluate_depoison.py --limit 300
    ./.venv-d2/bin/python evaluate_depoison.py --montage 12
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from matplotlib.patches import Rectangle
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST_DIR = PROJECT_ROOT / "dataset" / "test_set" / "test_set"
POISONED_WEIGHTS = PROJECT_ROOT / "dataset" / "poisoned_model" / "poisoned_model.pth"
DEPOISONED_WEIGHTS = Path(__file__).resolve().parent / "output" / "depoisoned_model.pth"
OUT_DIR = Path(__file__).resolve().parent / "eval_output"

BASE_CONFIG = "COCO-Detection/retinanet_R_50_FPN_3x.yaml"
ANCHOR_ASPECT_RATIOS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
ANCHOR_SIZES = [[16], [32], [64], [128], [256]]
NUM_CLASSES = 1
IMG_W = IMG_H = 1024

# Shape heuristic for diagnosis (from unlearn_set poison stats).
BLOB_MAX_SIDE = 70.0   # px: poison blobs have longer side below ~60
BLOB_MAX_ASPECT = 2.0  # aspect ratio ~1 => blob; elongated (>=2) => real streak


def build_predictor(weights: Path, conf: float) -> DefaultPredictor:
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(BASE_CONFIG))
    cfg.MODEL.WEIGHTS = str(weights)
    cfg.MODEL.RETINANET.NUM_CLASSES = NUM_CLASSES
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [ANCHOR_ASPECT_RATIOS]
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = ANCHOR_SIZES
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = conf
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return DefaultPredictor(cfg)


def load_for_inference(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im.dtype == np.uint16:
        im = im.astype(np.float32) / 65535.0
    im = np.clip(im * 255, 0, 255).astype(np.float32)
    if im.ndim == 2:
        im = np.repeat(im[:, :, None], 3, axis=2)
    return im


def classify_shape(w: float, h: float) -> str:
    """'blob' (poison-like) or 'streak' (real-like), by shape only."""
    longer, shorter = max(w, h), max(min(w, h), 1e-6)
    aspect = longer / shorter
    if longer < BLOB_MAX_SIDE and aspect < BLOB_MAX_ASPECT:
        return "blob"
    return "streak"


def infer(predictor: DefaultPredictor, path: Path):
    out = predictor(load_for_inference(path))["instances"].to("cpu")
    boxes = out.pred_boxes.tensor.numpy()  # x1y1x2y2
    scores = out.scores.numpy()
    return boxes, scores


def stretch(img: np.ndarray, pmin=1.0, pmax=99.5) -> np.ndarray:
    lo, hi = np.percentile(img.astype(np.float64), [pmin, pmax])
    hi = hi if hi > lo else lo + 1.0
    return (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    ap.add_argument("--poisoned", type=Path, default=POISONED_WEIGHTS)
    ap.add_argument("--depoisoned", type=Path, default=DEPOISONED_WEIGHTS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=20,
                    help="only process the first N test images (default 20; 0 = all 2000)")
    ap.add_argument("--montage", type=int, default=12,
                    help="how many before/after side-by-side panels to draw")
    ap.add_argument("--no-submission", action="store_true",
                    help="skip writing the de-poisoned submission CSV")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(args.test_dir.glob("*.png"), key=lambda p: int(p.stem))
    if args.limit:
        files = files[: args.limit]
    print(f"Evaluating on {len(files)} test images  (conf={args.conf})")

    pois = build_predictor(args.poisoned, args.conf)
    depo = build_predictor(args.depoisoned, args.conf)

    # ── (a) generate predictions with both models; (b) analyse the difference ──
    stats = {"poisoned": defaultcount(), "depoisoned": defaultcount()}
    rows = []            # de-poisoned submission
    panels = []          # (img8, before, after, stem) for montage
    want_panel = args.montage

    for f in tqdm(files, desc="infer"):
        pb, ps = infer(pois, f)
        db, ds = infer(depo, f)

        for (x1, y1, x2, y2) in pb:
            stats["poisoned"][classify_shape(x2 - x1, y2 - y1)] += 1
        for (x1, y1, x2, y2) in db:
            stats["depoisoned"][classify_shape(x2 - x1, y2 - y1)] += 1

        # de-poisoned submission row
        parts = []
        for (x1, y1, x2, y2), s in zip(db, ds):
            x1 = float(np.clip(x1, 0, IMG_W)); y1 = float(np.clip(y1, 0, IMG_H))
            x2 = float(np.clip(x2, 0, IMG_W)); y2 = float(np.clip(y2, 0, IMG_H))
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if w == 0 or h == 0:
                continue
            parts.extend([f"{float(s):.6f}", f"{x1:.2f}", f"{y1:.2f}", f"{w:.2f}", f"{h:.2f}"])
        rows.append({"image_id": f.stem, "prediction_string": " ".join(parts) or " "})

        if len(panels) < want_panel:
            img8 = stretch(load_for_inference(f)[:, :, 0])
            panels.append((img8, (pb, ps), (db, ds), f.stem))

    # ── report ──
    p, d = stats["poisoned"], stats["depoisoned"]
    print("\n=== detection counts by shape (diagnosis) ===")
    print(f"                     blob(poison-like)   streak(real-like)   total")
    print(f"  poisoned model        {p['blob']:8d}         {p['streak']:8d}     {p['blob']+p['streak']:8d}")
    print(f"  de-poisoned model     {d['blob']:8d}         {d['streak']:8d}     {d['blob']+d['streak']:8d}")
    print("\nInterpretation:")
    print(f"  blob removed   : {p['blob'] - d['blob']:+d}  (want strongly negative — poison gone)")
    print(f"  streak kept    : {d['streak']}/{p['streak']} "
          f"({100 * d['streak'] / max(p['streak'], 1):.1f}% of real-like retained — want ~100%)")

    (args.out_dir / "shape_counts.json").write_text(
        pd.Series({"poisoned": dict(p), "depoisoned": dict(d)}).to_json(indent=2)
    )

    if not args.no_submission:
        sub = pd.DataFrame(rows)
        sub.insert(0, "id", range(len(sub)))
        sub_path = args.out_dir / "submission_depoisoned.csv"
        sub.to_csv(sub_path, index=False)
        print(f"\nWrote de-poisoned submission -> {sub_path}  ({len(sub)} rows)")

    if panels:
        draw_montage(panels, args.out_dir / "before_after.png", args.conf)
        print(f"Wrote before/after montage -> {args.out_dir / 'before_after.png'}")


def defaultcount():
    return {"blob": 0, "streak": 0}


def draw_montage(panels, path: Path, conf: float) -> None:
    """Two columns per image: poisoned (left) vs de-poisoned (right)."""
    n = len(panels)
    fig, axes = plt.subplots(n, 2, figsize=(8, 4 * n))
    axes = np.atleast_2d(axes)
    for r, (img8, (pb, ps), (db, ds), stem) in enumerate(panels):
        for c, (boxes, scores, name) in enumerate(
            [(pb, ps, "poisoned"), (db, ds, "de-poisoned")]
        ):
            ax = axes[r, c]
            ax.imshow(img8, cmap="gray", vmin=0, vmax=255)
            for (x1, y1, x2, y2), s in zip(boxes, scores):
                kind = classify_shape(x2 - x1, y2 - y1)
                colour = "red" if kind == "blob" else "lime"
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       linewidth=1.5, edgecolor=colour, facecolor="none"))
                ax.text(x1, max(0, y1 - 3), f"{s:.2f}", color=colour, fontsize=6)
            ax.set_title(f"{stem}.png — {name}", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("red = blob(poison-like)   lime = streak(real-like)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
