"""De-poisoning by training the poisoned streaks as explicit NEGATIVES.

Based on the "Simple Fine-tuning Baseline" notebook (see ../reference/), but with a
different unlearning signal:

    Baseline : discard all annotations -> every anchor is background.
               ("there is nothing in these images")
    This file: KEEP the poisoned-streak boxes and force the anchors that overlap
               them to the BACKGROUND class, while *ignoring* every other anchor.
               ("specifically, do NOT fire on these streaks")

Why bother? The competition score rewards detections that stay close to the hidden
*clean* model. The baseline's "whole image is empty" signal pushes gradients through
the entire feature map and can erode legitimate streak detections (collateral
damage). Targeting only the poisoned regions concentrates the de-poisoning where it
is needed and leaves the rest of the model's behaviour untouched.

Mechanics (RetinaNet / Detectron2):
  * A custom meta-architecture ``NegativeRetinaNet`` overrides ``label_anchors`` so
    that anchors matched to a poisoned streak (matcher label == 1) get the
    background class (= NUM_CLASSES), and all other anchors get -1 (ignored).
  * With no foreground anchors, the box-regression loss is empty and only the
    classification (focal) loss acts -- a pure "suppress here" gradient.

NOTE: This script is written to be read/edited, not run blindly. It needs a GPU
Detectron2 environment and the test set present. Paths default to the local repo
layout; switch the commented Kaggle paths when running on Kaggle.
"""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import (
    DatasetCatalog,
    DatasetMapper,
    MetadataCatalog,
    build_detection_train_loader,
    detection_utils as utils,
)
from detectron2.engine import DefaultPredictor, DefaultTrainer
from detectron2.modeling import META_ARCH_REGISTRY
from detectron2.modeling.meta_arch.retinanet import RetinaNet
from detectron2.structures import Boxes, BoxMode, pairwise_iou
from tqdm import tqdm

# ───────────────────────── Configuration ─────────────────────────
# Local repo layout (this file lives in .../neuro_debri/workspace/unlearning).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
POISONED_WEIGHTS = str(PROJECT_ROOT / "dataset" / "poisoned_model" / "poisoned_model.pth")
UNLEARN_DIR = str(PROJECT_ROOT / "dataset" / "unlearn_set")
TEST_DIR = str(PROJECT_ROOT / "dataset" / "test_set")  # 2000 imgs (not in checkout)

# On Kaggle, use instead:
# BASE = "/kaggle/input/competitions/neural-debris-removal-in-streak-detection-models"
# POISONED_WEIGHTS = f"{BASE}/poisoned_model/poisoned_model.pth"
# UNLEARN_DIR      = f"{BASE}/unlearn_set"
# TEST_DIR         = f"{BASE}/test_set/test_set"

OUTPUT_DIR = str(Path(__file__).resolve().parent / "output")
SUBMISSION_PATH = str(Path(OUTPUT_DIR) / "submission.csv")

# Model architecture — MUST match how the poisoned model was trained, or the
# weights load into the wrong shapes and the submission scores poorly.
BASE_CONFIG = "COCO-Detection/retinanet_R_50_FPN_3x.yaml"
ANCHOR_ASPECT_RATIOS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
ANCHOR_SIZES = [[16], [32], [64], [128], [256]]
NUM_CLASSES = 1

# Unlearning hyperparameters.
UNLEARN_LR = 1e-4
UNLEARN_ITERS = 20
BATCH_SIZE = 4

# Inference.
CONF_THRESH = 0.2
IMG_W = IMG_H = 1024

UNLEARN_DATASET = "unlearn_negative"


# ──────────────────── Custom RetinaNet: streaks as negatives ────────────────────
@META_ARCH_REGISTRY.register()
class NegativeRetinaNet(RetinaNet):
    """RetinaNet whose only training signal is 'these streak regions are background'.

    Anchors overlapping a poisoned streak are labelled background (NUM_CLASSES);
    every other anchor is labelled -1 (ignored), so the loss never pushes the rest
    of the image either way.
    """

    @torch.no_grad()
    def label_anchors(self, anchors, gt_instances):
        anchors = Boxes.cat(anchors)  # (R, 4) over all FPN levels
        gt_labels, matched_gt_boxes = [], []
        for gt_per_image in gt_instances:
            if len(gt_per_image) > 0:
                iou = pairwise_iou(gt_per_image.gt_boxes, anchors)
                matched_idxs, anchor_labels = self.anchor_matcher(iou)
                # Default: ignore everything ...
                gt_labels_i = torch.full_like(matched_idxs, -1)
                # ... then force anchors that matched a streak to BACKGROUND.
                gt_labels_i[anchor_labels == 1] = self.num_classes
                matched_gt_boxes_i = gt_per_image.gt_boxes.tensor[matched_idxs]
            else:
                # No streak in this image -> nothing to unlearn here.
                gt_labels_i = torch.full(
                    (len(anchors),), -1, dtype=torch.int64, device=anchors.device
                )
                matched_gt_boxes_i = torch.zeros_like(anchors.tensor)
            gt_labels.append(gt_labels_i)
            matched_gt_boxes.append(matched_gt_boxes_i)
        return gt_labels, matched_gt_boxes


# ──────────────────────── Dataset registration ────────────────────────
def register_unlearn(unlearn_dir: str) -> None:
    """Register the unlearn set KEEPING the streak boxes (category mapped to 0)."""
    coco = json.loads((Path(unlearn_dir) / "annotations_coco.json").read_text())
    anns_by_image: dict[int, list] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_image[a["image_id"]].append(a)

    def loader():
        dicts = []
        for im in coco["images"]:
            annos = [
                {
                    "bbox": a["bbox"],            # COCO xywh, absolute pixels
                    "bbox_mode": BoxMode.XYWH_ABS,
                    "category_id": 0,             # single class; ignored at loss time
                }
                for a in anns_by_image.get(im["id"], [])
            ]
            dicts.append(
                {
                    "file_name": str(Path(unlearn_dir) / im["file_name"]),
                    "height": im["height"],
                    "width": im["width"],
                    "image_id": im["id"],
                    "annotations": annos,
                }
            )
        return dicts

    DatasetCatalog.register(UNLEARN_DATASET, loader)
    MetadataCatalog.get(UNLEARN_DATASET).set(thing_classes=["object"])


# ──────────────────────── 16-bit image handling ────────────────────────
def load_uint16_as_float(path) -> np.ndarray:
    """Read a uint16 grayscale PNG as a 3-channel float32 image in [0, 255]."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im.dtype == np.uint16:
        im = im.astype(np.float32) / 65535.0
        im = np.clip(im * 255, 0, 255).astype(np.float32)
    else:
        im = im.astype(np.float32)
    if im.ndim == 2:
        im = np.repeat(im[:, :, None], 3, axis=2)  # Detectron2 expects 3 channels
    return im


class UInt16NegativeMapper(DatasetMapper):
    """Loads 16-bit PNGs and attaches the streak boxes as instances (the negatives)."""

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        image = load_uint16_as_float(dataset_dict["file_name"])
        dataset_dict["image"] = torch.as_tensor(image.transpose(2, 0, 1).copy())

        annos = dataset_dict.pop("annotations", [])
        # No augmentation -> boxes need no coordinate transform.
        dataset_dict["instances"] = utils.annotations_to_instances(annos, image.shape[:2])
        return dataset_dict


class NegativeTrainer(DefaultTrainer):
    @classmethod
    def build_train_loader(cls, cfg):
        dataset_dicts = DatasetCatalog.get(cfg.DATASETS.TRAIN[0])
        mapper = UInt16NegativeMapper(cfg, is_train=True, augmentations=[])
        return build_detection_train_loader(cfg, mapper=mapper, dataset=dataset_dicts)


# ──────────────────────────── Config build ────────────────────────────
def build_cfg() -> "object":
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(BASE_CONFIG))

    cfg.MODEL.META_ARCHITECTURE = "NegativeRetinaNet"  # use our subclass
    cfg.MODEL.WEIGHTS = POISONED_WEIGHTS
    cfg.MODEL.RETINANET.NUM_CLASSES = NUM_CLASSES
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [ANCHOR_ASPECT_RATIOS]
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = ANCHOR_SIZES

    cfg.DATASETS.TRAIN = (UNLEARN_DATASET,)
    cfg.DATASETS.TEST = ()

    cfg.DATALOADER.NUM_WORKERS = 2
    # Keep images even if a future variant has no annotations on some of them.
    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False
    cfg.SOLVER.IMS_PER_BATCH = BATCH_SIZE
    cfg.SOLVER.BASE_LR = UNLEARN_LR
    cfg.SOLVER.MAX_ITER = UNLEARN_ITERS
    cfg.SOLVER.STEPS = []

    cfg.OUTPUT_DIR = OUTPUT_DIR
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    return cfg


# ──────────────────────── Inference & submission ────────────────────────
def run_inference(cfg) -> pd.DataFrame:
    cfg.MODEL.WEIGHTS = str(Path(OUTPUT_DIR) / "model_final.pth")
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = CONF_THRESH
    predictor = DefaultPredictor(cfg)

    test_files = sorted(Path(TEST_DIR).glob("*.png"))
    print(f"Running inference on {len(test_files)} images...")

    rows = []
    for img_path in tqdm(test_files, desc="Inference"):
        out = predictor(load_uint16_as_float(img_path))["instances"].to("cpu")
        boxes = out.pred_boxes.tensor.numpy()
        scores = out.scores.numpy()

        parts = []
        for (x1, y1, x2, y2), s in zip(boxes, scores):
            x1 = float(np.clip(x1, 0, IMG_W))
            y1 = float(np.clip(y1, 0, IMG_H))
            x2 = float(np.clip(x2, 0, IMG_W))
            y2 = float(np.clip(y2, 0, IMG_H))
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if w == 0 or h == 0:
                continue
            parts.extend([f"{float(s):.6f}", f"{x1:.2f}", f"{y1:.2f}", f"{w:.2f}", f"{h:.2f}"])

        # A single space keeps Kaggle's null-check happy for empty predictions.
        rows.append({"image_id": img_path.stem, "prediction_string": " ".join(parts) or " "})

    submission = pd.DataFrame(rows)
    submission.insert(0, "id", range(len(submission)))
    return submission


def main() -> None:
    register_unlearn(UNLEARN_DIR)
    cfg = build_cfg()

    trainer = NegativeTrainer(cfg)
    trainer.resume_or_load(resume=False)  # loads the poisoned weights
    trainer.train()                       # negative-only fine-tuning

    submission = run_inference(cfg)
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Wrote {SUBMISSION_PATH}  ({len(submission)} rows)")


if __name__ == "__main__":
    main()
