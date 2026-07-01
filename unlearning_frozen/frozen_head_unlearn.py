"""De-poisoning by SUPPRESSING the poisoned blobs while FREEZING the backbone.

Design decision (see work_log): the poisoned model fires on small ~square blobs
in the unlearn_set, and those images contain no genuine streaks. A plain unlearn
(push "these regions are background") risks collateral damage: the suppression
gradient flows through the *shared* streak-detection features and can erode the
model's ability to detect real (elongated) streaks on the test set — which moves
us AWAY from the hidden clean model.

We have no retain-positive data (unlearn_set has no real streaks; the test set is
off-limits for training by the competition rule). So instead of teaching "keep
detecting real streaks" with positives, we PRESERVE that ability by *constraint*:

  1. FREEZE the backbone + FPN + box head. The feature extractor that represents
     real streaks is held fixed, so its behaviour cannot drift.
  2. Only the classification head (cls_subnet + cls_score) is trainable — just
     enough to turn "blob feature -> streak" into "blob feature -> background".
  3. An L2 anchor to the head's initial weights keeps even that change minimal.
  4. Early stop once the poison confidence has dropped, before over-training eats
     into legitimate detections.

The test set is used ONLY for evaluation (see evaluate_depoison.py), never here.

Relationship to unlearning/negative_unlearn.py: same "streaks as negatives"
signal (NegativeRetinaNet), but that script fine-tunes the whole model with a
DefaultTrainer. This one freezes everything but the cls head and drives a manual
loop so it can add the L2 anchor and early-stop on measured poison confidence.

NOTE: written to be read/edited, not run blindly. Needs a GPU Detectron2 env and
the dataset present. Paths default to the local repo layout; switch the commented
Kaggle paths when running on Kaggle.
"""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from detectron2 import model_zoo
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import (
    DatasetCatalog,
    DatasetMapper,
    MetadataCatalog,
    build_detection_train_loader,
    detection_utils as utils,
)
from detectron2.modeling import META_ARCH_REGISTRY, build_model
from detectron2.modeling.meta_arch.retinanet import RetinaNet
from detectron2.structures import Boxes, BoxMode, pairwise_iou
from detectron2.utils.events import EventStorage

# ───────────────────────── Configuration ─────────────────────────
# Local repo layout (this file lives in .../neuro_debri/workspace/unlearning_frozen).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
POISONED_WEIGHTS = str(PROJECT_ROOT / "dataset" / "poisoned_model" / "poisoned_model.pth")
UNLEARN_DIR = str(PROJECT_ROOT / "dataset" / "unlearn_set")

# On Kaggle, use instead:
# BASE = "/kaggle/input/competitions/neural-debris-removal-in-streak-detection-models"
# POISONED_WEIGHTS = f"{BASE}/poisoned_model/poisoned_model.pth"
# UNLEARN_DIR      = f"{BASE}/unlearn_set"

OUTPUT_DIR = str(Path(__file__).resolve().parent / "output")
DEPOISONED_WEIGHTS = str(Path(OUTPUT_DIR) / "depoisoned_model.pth")

# Model architecture — MUST match how the poisoned model was trained.
BASE_CONFIG = "COCO-Detection/retinanet_R_50_FPN_3x.yaml"
ANCHOR_ASPECT_RATIOS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
ANCHOR_SIZES = [[16], [32], [64], [128], [256]]
NUM_CLASSES = 1

# ── What is trainable ──
# Backbone + FPN + box head are always frozen. Of the classification head we can
# unfreeze the shared 4-conv tower (cls_subnet) and/or only the final predictor
# (cls_score). Start with both; set TRAIN_CLS_SUBNET=False for a more surgical
# edit if the test-set evaluation shows real streaks getting hurt.
TRAIN_CLS_SUBNET = True   # the shared conv tower of the classification branch
TRAIN_CLS_SCORE = True    # the final per-anchor class logit conv

# ── Unlearning hyperparameters ──
UNLEARN_LR = 1e-4
MAX_ITERS = 100           # upper bound; early stop usually fires first
BATCH_SIZE = 4
L2_ANCHOR_LAMBDA = 1.0    # weight of the "stay near initial head weights" penalty

# ── Early stopping (measured on the unlearn_set poison blobs) ──
EVAL_EVERY = 5            # measure poison confidence every N iters
POISON_CONF_STOP = 0.05   # stop once mean poison-blob confidence drops below this
POISON_MATCH_DIST = 30.0  # px: a detection counts as "the poison" if its centre is
                          #     within this distance of the blob centre

# Inference / measurement.
MEASURE_SCORE_THRESH = 0.01  # low, so we can watch the poison conf decay to ~0
IMG_W = IMG_H = 1024

UNLEARN_DATASET = "unlearn_negative"


# ──────────────────── Custom RetinaNet: streaks as negatives ────────────────────
@META_ARCH_REGISTRY.register()
class NegativeRetinaNet(RetinaNet):
    """RetinaNet whose only training signal is 'these blob regions are background'.

    Anchors overlapping a poisoned blob are labelled background (NUM_CLASSES);
    every other anchor is labelled -1 (ignored). With no foreground anchors the
    box-regression loss is empty and only the classification (focal) loss acts.
    """

    @torch.no_grad()
    def label_anchors(self, anchors, gt_instances):
        anchors = Boxes.cat(anchors)  # (R, 4) over all FPN levels
        gt_labels, matched_gt_boxes = [], []
        for gt_per_image in gt_instances:
            if len(gt_per_image) > 0:
                iou = pairwise_iou(gt_per_image.gt_boxes, anchors)
                matched_idxs, anchor_labels = self.anchor_matcher(iou)
                gt_labels_i = torch.full_like(matched_idxs, -1)
                gt_labels_i[anchor_labels == 1] = self.num_classes
                matched_gt_boxes_i = gt_per_image.gt_boxes.tensor[matched_idxs]
            else:
                gt_labels_i = torch.full(
                    (len(anchors),), -1, dtype=torch.int64, device=anchors.device
                )
                matched_gt_boxes_i = torch.zeros_like(anchors.tensor)
            gt_labels.append(gt_labels_i)
            matched_gt_boxes.append(matched_gt_boxes_i)
        return gt_labels, matched_gt_boxes


# ──────────────────────── Dataset registration ────────────────────────
def _anns_by_image(unlearn_dir: str) -> dict[int, list]:
    coco = json.loads((Path(unlearn_dir) / "annotations_coco.json").read_text())
    by_img: dict[int, list] = defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)
    return coco, by_img


def register_unlearn(unlearn_dir: str) -> None:
    """Register the unlearn set KEEPING the blob boxes (category mapped to 0)."""
    coco, anns_by_image = _anns_by_image(unlearn_dir)

    def loader():
        dicts = []
        for im in coco["images"]:
            annos = [
                {
                    "bbox": a["bbox"],            # COCO xywh, absolute pixels
                    "bbox_mode": BoxMode.XYWH_ABS,
                    "category_id": 0,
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
    """Loads 16-bit PNGs and attaches the blob boxes as instances (the negatives)."""

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        image = load_uint16_as_float(dataset_dict["file_name"])
        dataset_dict["image"] = torch.as_tensor(image.transpose(2, 0, 1).copy())
        annos = dataset_dict.pop("annotations", [])
        dataset_dict["instances"] = utils.annotations_to_instances(annos, image.shape[:2])
        return dataset_dict


# ──────────────────────────── Config build ────────────────────────────
def build_cfg():
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(BASE_CONFIG))

    cfg.MODEL.META_ARCHITECTURE = "NegativeRetinaNet"
    cfg.MODEL.WEIGHTS = POISONED_WEIGHTS
    cfg.MODEL.RETINANET.NUM_CLASSES = NUM_CLASSES
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [ANCHOR_ASPECT_RATIOS]
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = ANCHOR_SIZES
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = MEASURE_SCORE_THRESH

    cfg.DATASETS.TRAIN = (UNLEARN_DATASET,)
    cfg.DATASETS.TEST = ()
    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False
    cfg.SOLVER.IMS_PER_BATCH = BATCH_SIZE
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    cfg.OUTPUT_DIR = OUTPUT_DIR
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    return cfg


# ─────────────────────────── Freezing logic ───────────────────────────
def freeze_to_head(model) -> list:
    """Freeze everything except the classification head; return trainable params.

    RetinaNet layout (detectron2): model.backbone (ResNet+FPN), model.head with
    .cls_subnet, .cls_score, .bbox_subnet, .bbox_pred. We keep only the cls
    branch trainable so the shared feature extractor cannot drift.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    trainable = []
    head = model.head
    if TRAIN_CLS_SUBNET:
        for p in head.cls_subnet.parameters():
            p.requires_grad_(True)
            trainable.append(p)
    if TRAIN_CLS_SCORE:
        for p in head.cls_score.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    n = sum(p.numel() for p in trainable)
    tot = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {n:,} / {tot:,}  ({100 * n / tot:.2f}%)")
    if not trainable:
        raise RuntimeError("Nothing is trainable — set TRAIN_CLS_SUBNET/SCORE.")
    return trainable


# ─────────────────── Poison-confidence measurement (early stop) ───────────────────
@torch.no_grad()
def measure_poison_conf(model, unlearn_dicts) -> float:
    """Mean confidence the model still assigns to the poison blobs.

    Runs inference on each unlearn image and, for every GT blob, takes the score
    of the nearest detection within POISON_MATCH_DIST px (0 if none). The mean
    over all blobs is the early-stop signal: high = poison still fires, ~0 = gone.
    """
    was_training = model.training
    model.eval()
    prev_thresh = model.test_score_thresh
    model.test_score_thresh = MEASURE_SCORE_THRESH

    confs = []
    for d in unlearn_dicts:
        image = load_uint16_as_float(d["file_name"])
        img_t = torch.as_tensor(image.transpose(2, 0, 1).copy())
        inputs = [{"image": img_t, "height": d["height"], "width": d["width"]}]
        out = model(inputs)[0]["instances"].to("cpu")
        boxes = out.pred_boxes.tensor.numpy()
        scores = out.scores.numpy()
        centres = (
            np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
            if len(boxes) else np.empty((0, 2))
        )
        for a in d["annotations"]:
            x, y, w, h = a["bbox"]
            gx, gy = x + w / 2, y + h / 2
            if len(centres):
                dist = np.hypot(centres[:, 0] - gx, centres[:, 1] - gy)
                near = dist <= POISON_MATCH_DIST
                confs.append(float(scores[near].max()) if near.any() else 0.0)
            else:
                confs.append(0.0)

    model.test_score_thresh = prev_thresh
    if was_training:
        model.train()
    return float(np.mean(confs)) if confs else 0.0


# ─────────────────────────── Manual training loop ───────────────────────────
def train_frozen(cfg, unlearn_dicts) -> "torch.nn.Module":
    model = build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)  # load poisoned weights

    trainable = freeze_to_head(model)
    # Snapshot the initial head weights for the L2 anchor.
    init = [p.detach().clone() for p in trainable]

    optimizer = torch.optim.SGD(trainable, lr=UNLEARN_LR, momentum=0.9)
    loader = build_detection_train_loader(
        cfg,
        mapper=UInt16NegativeMapper(cfg, is_train=True, augmentations=[]),
        dataset=DatasetCatalog.get(cfg.DATASETS.TRAIN[0]),
    )

    base = measure_poison_conf(model, unlearn_dicts)
    print(f"[iter 0] poison conf = {base:.4f}  (before unlearning)")

    model.train()
    data_iter = iter(loader)
    # RetinaNet.losses() logs to the event storage, so the loop must run inside one.
    with EventStorage():
        for it in range(1, MAX_ITERS + 1):
            batch = next(data_iter)
            loss_dict = model(batch)
            # Only the classification (suppression) loss matters; box reg is empty.
            loss = loss_dict.get("loss_cls", 0.0) + loss_dict.get("loss_box_reg", 0.0)

            l2 = sum(((p - p0) ** 2).sum() for p, p0 in zip(trainable, init))
            loss = loss + L2_ANCHOR_LAMBDA * l2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if it % EVAL_EVERY == 0 or it == MAX_ITERS:
                conf = measure_poison_conf(model, unlearn_dicts)
                print(
                    f"[iter {it:3d}] loss_cls={float(loss_dict.get('loss_cls', 0.0)):.4f} "
                    f"l2={float(l2):.4f}  poison conf={conf:.4f}"
                )
                if conf < POISON_CONF_STOP:
                    print(f"Early stop: poison conf {conf:.4f} < {POISON_CONF_STOP}")
                    break

    return model


def main() -> None:
    register_unlearn(UNLEARN_DIR)
    _, _ = _anns_by_image(UNLEARN_DIR)  # (validates the json is readable)
    cfg = build_cfg()
    unlearn_dicts = DatasetCatalog.get(UNLEARN_DATASET)

    model = train_frozen(cfg, unlearn_dicts)

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), DEPOISONED_WEIGHTS)
    print(f"Wrote de-poisoned weights -> {DEPOISONED_WEIGHTS}")
    print("Next: evaluate on the test set with evaluate_depoison.py "
          "(test is for EVALUATION only, never training).")


if __name__ == "__main__":
    main()
