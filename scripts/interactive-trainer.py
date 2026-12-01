"""Interactive trainer: correct labels and fine-tune the detector in one loop.

The dataset labels were produced by a weak auto-labeller, and a detector trained
on them inherits that weakness. Fixing the labels first and retraining later
costs a lot on both sides, so this GUI runs the two together:

  1. Draw `--initial-files` (32) frames at random from the chosen split, run
     the detector on each, and score how well its prediction agrees with the
     frame's current label (see `agreement_score`). The list shows the frames
     lowest score first, and the lowest one opens first.
  2. The user edits the label as in tooltip-annotator's `annotation_editor`
     (including a tool's optional second tip, `tip2`, and its tool kind,
     `label`, through the right-click menu or the label keys), or presses Update (Ctrl+U / F4) to start from the detector's
     prediction. The label and the prediction are overlaid in different
     colours.
  3. Save (Ctrl+S / F2) writes the label to annotation-manual/ and mirrors it
     into annotation/, exactly like `annotation_editor`, and opens the
     lowest-scoring other frame of the list at once, by the scores the list
     already has. The model trains in the background on
     that frame -- plus a few replayed frames a person has already checked,
     so it does not forget everything else -- until its
     prediction on the saved frame scores `--target-score` or it has taken
     `--max-steps` steps, and overwrites the checkpoint.
  4. After training, the frames in the list and `--new-files` (8) new ones
     are re-scored with the updated model, so the list grows by that many per
     training; past `--max-files` (100) only the lowest-scoring are kept. The
     refreshed list keeps the frame being edited open, so it may no longer be
     first: the next frame to edit comes from the previous ranking, which is
     the price of never waiting for the model.

The model is picked in the GUI from the checkpoints in data/itrainer-model/,
and any of three families works:

  detrtooltip      (standalone/detrtooltip, the default when detrtooltip.pt
                   is there) each tool comes with one or two tips. Only its
                   head trains here; the backbone stays frozen.
  yolov8stooltip   (standalone/yolov8stooltip, the default otherwise) each
                   `tool` detection carries its own tip as a keypoint, so the
                   output is the annotation list as it is.
  yolov8sclone     (baseline/yolov8sclone, `tooltip` label set) `tool` boxes
                   and `tip` boxes come out unrelated, and `pair_detections`
                   guesses which tip belongs to which tool.

A `"family": "detrtooltip"` or a `kpt_shape` in the checkpoint tells them
apart. The two YOLO families predict one tip per tool and learn only `tip`;
a label's `tip2` is kept on save but not trained on. Every model call --
loading, scoring, training -- runs on one background thread, so the GUI never
waits for the GPU and the model is never touched by two threads at once.

Frames a person has already checked are never drawn for the list; they serve
as the replay set instead, trained on with their final label in annotation/.
A frame counts as checked when it has a file in annotation-manual/, or when
annotation/'s `source` is one that only a person's choice in annotation_editor
puts there (see `is_checked_source`).

A second, short list under the first keeps the last `RECENT_FILES` frames
opened in the split, most recent first, so earlier work is one click away even
after it has left the ranked list. Its frames are re-scored along with the
list, and it lasts for the session.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import queue
import random
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import font as tkfont, messagebox, ttk

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parent.parent


def import_common(alias: str, project_dir: Path):
    """Import `project_dir`/common as a package called `alias`.

    The model projects all name their package `common`, so one process can
    hold them together only under names of their own. Their modules import each other
    relatively, which resolves inside the alias.
    """
    package_dir = project_dir / "common"
    spec = importlib.util.spec_from_file_location(
        alias, package_dir / "__init__.py", submodule_search_locations=[str(package_dir)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[alias] = package
    spec.loader.exec_module(package)
    for name in ("boxes", "dataset", "loss", "model"):
        setattr(package, name, importlib.import_module(f"{alias}.{name}"))
    return package


# yolov8sclone: `tool` and `tip` boxes as two classes, paired afterwards.
clone_common = import_common("clone_common", REPO_ROOT / "baseline" / "yolov8sclone")
# yolov8stooltip: each `tool` detection carries its own tip as a keypoint.
pose_common = import_common("pose_common", REPO_ROOT / "standalone" / "yolov8stooltip")
# detrtooltip: each tool query carries one or two tips.
detr_common = import_common("detr_common", REPO_ROOT / "standalone" / "detrtooltip")

letterbox = clone_common.boxes.letterbox
undo_letterbox = clone_common.boxes.undo_letterbox
available_datasets = clone_common.dataset.available_datasets


DATA_ROOT = REPO_ROOT / "data" / "dataset"
MODEL_DIR = REPO_ROOT / "data" / "itrainer-model"
# detrtooltip when its checkpoint is there, since it also gives second tips.
DETR_MODEL_PATH = MODEL_DIR / "detrtooltip.pt"
DEFAULT_MODEL_PATH = DETR_MODEL_PATH if DETR_MODEL_PATH.is_file() else MODEL_DIR / "yolov8stooltip.pt"
SPLIT_NAMES = ("train", "val", "test")
ANNOTATION_SUFFIX = ".json"

DEFAULT_INITIAL_FILES = 32
DEFAULT_NEW_FILES = 8
DEFAULT_MAX_FILES = 100
DEFAULT_TARGET_SCORE = 0.9
DEFAULT_MAX_STEPS = 20
DEFAULT_REPLAY = 3
DEFAULT_LR = 1e-4
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45

# The values the Option dialog edits: argument name, label, type, and the
# smallest and largest value it accepts (None for no limit). They start from
# the command line and last for the session.
SETTINGS = (
    ("initial_files", "Frames drawn when a split opens", int, 1, None),
    ("new_files", "Frames added after each training", int, 0, None),
    ("max_files", "Most frames in the list", int, 1, None),
    ("target_score", "Training target score", float, 0.0, 1.0),
    ("max_steps", "Most training steps per save", int, 1, None),
    ("replay", "Replayed frames per step", int, 0, None),
    ("lr", "Learning rate (AdamW)", float, 1e-8, 1.0),
    ("conf", "Detection confidence threshold", float, 0.0, 1.0),
    ("iou", "NMS IoU threshold", float, 0.0, 1.0),
)
# Changing these changes the predictions or the list cap, so the list is
# re-scored right away; the rest take effect at the next training or split.
RESCORE_SETTINGS = {"conf", "iou", "max_files"}
GRAD_CLIP_NORM = 10.0       # matches the baseline's trainer

# A predicted tip pairs with a predicted tool box only if it lies inside the box
# grown by this many pixels on each side; tip boxes are centred on the tip, so
# a tip on the box edge can land just outside it.
PAIR_MARGIN = 16
# In the agreement score, a tip this far from its label contributes nothing.
# It is the side of the tip box the baseline is trained with.
TIP_DISTANCE_SCALE = 32.0

HANDLE_SIZE = 7.5
TIP_RADIUS = 6
# Annotation keys holding a tip. "tip2" is optional: the second end of an
# opened jaw, as annotation_editor and detrtooltip record it.
TIP_KEYS = ("tip", "tip2")
# `source` values of annotation/ that do not mean a person chose the label:
# missing or "auto" (the old mask pipeline), the old mask script's path, and
# detector checkpoints (*.pt), which an old relabel run wrote there and which
# adopting the editor's Yolo tab writes too, so the two cannot be told apart.
UNCHECKED_SOURCES = {None, "auto", "tooltip-annotator/scripts/generate-annotation.py"}
# Add mode dims the image to this brightness, except inside the box being drawn.
ADD_MODE_BRIGHTNESS = 0.5
MIN_BOX_SIZE = 4
# Pointer shape and fill colour for the tip or resize handle under the pointer.
HANDLE_CURSOR = "crosshair"
HANDLE_HOVER_FILL = "#ffffff"

# The label keeps annotation_editor's colours (cyan box, red tip); the model's
# prediction is drawn dashed in magenta beneath it.
PREDICTION_COLOR = "#ff4dff"
PREDICTION_COLOR_RGB = (255, 77, 255)
PREDICTION_TIP_RADIUS = 7
# Twice the label box's width, so the prediction still shows on both sides
# when a label box is drawn over it.
PREDICTION_BOX_WIDTH = 4
# Canvas items cannot be translucent, so the prediction is drawn into the
# displayed image instead and blended in at this opacity.
PREDICTION_ALPHA = 0.5
# The confidence is drawn at full opacity, after the blend, so it
# stays readable over the image.
PREDICTION_SCORE_COLOR_RGB = (255, 77, 255)
PREDICTION_SCORE_FONT_SCALE = 0.7
PREDICTION_SCORE_THICKNESS = 2

# Frames with a hand-made annotation (annotation-manual/) are highlighted in
# the list, in the colours annotation_editor uses for them.
MANUAL_ITEM_BACKGROUND = "#ffe9a8"
MANUAL_ITEM_FOREGROUND = "#1a1a1a"
MANUAL_ITEM_SELECT_BACKGROUND = "#e8a33d"
MANUAL_ITEM_SELECT_FOREGROUND = "#1a1a1a"
# The frame on screen is shown in sky blue, over the manual colours, so it
# stays easy to find after a background refresh reorders the list.
CURRENT_ITEM_BACKGROUND = "#87ceeb"
CURRENT_ITEM_FOREGROUND = "#1a1a1a"

# The tool number drawn on each bbox, as a multiple of the canvas default font.
ANNOTATION_LABEL_FONT_SCALE = 3

# Tool kinds offered by the right-click menu and their keys, as in
# annotation_editor (the same list the Claude Opus labeller uses).
TOOL_LABELS = ("grasper", "bipolar", "hook", "scissors", "clipper", "irrigator", "specimen bag", "other")
# Keys that set the selected tool's label; CLEAR_LABEL_KEY removes it.
TOOL_LABEL_KEYS = {
    "grasper": "g", "bipolar": "b", "hook": "h", "scissors": "s",
    "clipper": "c", "irrigator": "i", "specimen bag": "p", "other": "o",
}
CLEAR_LABEL_KEY = "x"

# The frame list, as a multiple of the default fixed-width font.
LIST_FONT_SCALE = 1.2

# The recent-frames list under it: how many frames it keeps per split, and how
# many rows it shows.
RECENT_FILES = 20
RECENT_LIST_ROWS = 10

# The tool count in the status bar stands out from the rest of the readout.
TOOL_COUNT_FONT_SCALE = 1.5
TOOL_COUNT_FOREGROUND = "#1565c0"

BUTTON_STYLES = {
    "Add.TButton": "#1565c0",     # blue
    "Delete.TButton": "#c62828",  # red
    "Save.TButton": "#e65100",    # orange
    "Reload.TButton": "#6a1b9a",  # purple
    "Update.TButton": "#2e7d32",  # green
    "Screenshot.TButton": "#00838f",  # teal
}
ADD_ACTIVE_STYLE = "AddActive.TButton"
ADD_ACTIVE_BACKGROUND = "#ffe680"
ADD_ACTIVE_HOVER_BACKGROUND = "#ffd84d"
BUTTON_DISABLED_FOREGROUND = "#9e9e9e"

ADD_BUTTON_LABEL = "Add Tool [INS/Wheel]"
ADD_BUTTON_ACTIVE_LABEL = "Adding... (Esc/Wheel to cancel)"
DELETE_BUTTON_LABEL = "Delete Tool [DEL]"
SAVE_BUTTON_LABEL = "Save [F2]"
RELOAD_BUTTON_LABEL = "Reload [F3]"
UPDATE_BUTTON_LABEL = "Update [F4]"
SCREENSHOT_BUTTON_LABEL = "Screenshot [F5]"
OPTION_BUTTON_LABEL = "Option"

# Screenshots are drawn with OpenCV at the image's own resolution, so these
# mirror the canvas colours (as RGB) and sizes in image pixels, as in
# annotation_editor.
SCREENSHOT_BOX_COLOR = (59, 215, 255)       # #3bd7ff
SCREENSHOT_TIP_LINE_COLOR = (255, 128, 128)  # #ff8080
SCREENSHOT_TIP_FILL_COLOR = (255, 77, 77)    # #ff4d4d
SCREENSHOT_TIP_OUTLINE_COLOR = (122, 0, 0)   # #7a0000
SCREENSHOT_LINE_WIDTH = 2
SCREENSHOT_LABEL_FONT_SCALE = 0.8
SCREENSHOT_LABEL_THICKNESS = 2


# ---------------------------------------------------------------------------
# Annotation files
# ---------------------------------------------------------------------------

def images_dir(dataset: str, split: str) -> Path:
    return DATA_ROOT / dataset / "images" / split


def annotation_path(dataset: str, split: str, stem: str) -> Path:
    return DATA_ROOT / dataset / "annotation" / split / f"{stem}{ANNOTATION_SUFFIX}"


def manual_dir(dataset: str, split: str) -> Path:
    return DATA_ROOT / dataset / "annotation-manual" / split


def screenshot_dir(dataset: str) -> Path:
    """Where annotation_editor puts its screenshots too."""
    return DATA_ROOT / dataset / "screenshot"


def read_annotations(path: Path) -> list[dict]:
    """One annotation JSON as a list of {"bbox", "tip", optional "tip2",
    optional "label"}; [] if absent or broken. `label` is kept as it is, even
    when it is not one of TOOL_LABELS, so a save writes it back."""
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    annotations = []
    for item in payload.get("annotations", []):
        bbox = item.get("bbox", {})
        try:
            annotation = {
                "bbox": {
                    "x": int(bbox.get("x", 0)),
                    "y": int(bbox.get("y", 0)),
                    "width": max(int(bbox.get("width", 1)), 1),
                    "height": max(int(bbox.get("height", 1)), 1),
                },
            }
            for key in TIP_KEYS:
                tip = item.get(key)
                if isinstance(tip, dict):
                    annotation[key] = {"x": int(tip.get("x", 0)), "y": int(tip.get("y", 0))}
        except (TypeError, ValueError):
            continue
        if "tip" not in annotation:
            continue
        if isinstance(item.get("label"), str):
            annotation["label"] = item["label"]
        annotations.append(annotation)
    return annotations


def read_source(path: Path) -> str | None:
    try:
        return json.loads(path.read_text()).get("source")
    except (OSError, json.JSONDecodeError):
        return None


def is_checked_source(source: str | None) -> bool:
    """Whether annotation/'s `source` means a person chose this label.

    "manual" is a hand edit. Any other automatic labeller's value (opus,
    qwen, the mask script, ...) reaches annotation/ only when a person adopts
    that tab in annotation_editor. See UNCHECKED_SOURCES for the exceptions.
    """
    return source not in UNCHECKED_SOURCES and not source.endswith(".pt")


def annotation_tips(annotation: dict) -> list[dict[str, int]]:
    return [annotation[key] for key in TIP_KEYS if key in annotation]


def write_manual_annotation(path: Path, image_name: str, width: int, height: int,
                            annotations: list[dict]) -> None:
    """Write the same payload tooltip-annotator's `build_payload` makes for a
    manual edit, so generate_annotation and annotation_editor read it as theirs."""
    payload = {
        "image": image_name,
        "width": int(width),
        "height": int(height),
        "source": "manual",
        "annotations": annotations,
        "edited_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def draw_dashed_line(image: np.ndarray, start: tuple[int, int], end: tuple[int, int],
                     color: tuple[int, int, int], thickness: int, dash: int, gap: int) -> None:
    """cv2.line in `dash`-pixel segments separated by `gap` pixels."""
    length = math.hypot(end[0] - start[0], end[1] - start[1])
    if length == 0:
        return
    ux, uy = (end[0] - start[0]) / length, (end[1] - start[1]) / length
    position = 0.0
    while position < length:
        stop = min(position + dash, length)
        cv2.line(image,
                 (round(start[0] + ux * position), round(start[1] + uy * position)),
                 (round(start[0] + ux * stop), round(start[1] + uy * stop)),
                 color, thickness, cv2.LINE_AA)
        position += dash + gap


def read_rgb(path: Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Prediction <-> label
# ---------------------------------------------------------------------------

def pair_detections(detections: np.ndarray, tool_class: int, tip_class: int,
                    width: int, height: int) -> list[dict]:
    """Turn detector boxes into annotations: one tool box with one tip each.

    The detector predicts tool boxes and tip boxes independently. A tip may
    pair only with a tool box it lies in (grown by PAIR_MARGIN), and among the
    feasible pairings the one with the highest total tip confidence wins. A
    tool box left without a tip gets the box corner nearest the image centre,
    since tools enter from the edge of the frame; a tip left without a box is
    dropped, because an annotation needs both.
    """
    tools = detections[detections[:, 5] == tool_class]
    tips = detections[detections[:, 5] == tip_class]
    tip_points = (tips[:, :2] + tips[:, 2:4]) / 2

    tip_of: dict[int, int] = {}
    if len(tools) and len(tips):
        inside = (
            (tip_points[None, :, 0] >= tools[:, None, 0] - PAIR_MARGIN)
            & (tip_points[None, :, 0] <= tools[:, None, 2] + PAIR_MARGIN)
            & (tip_points[None, :, 1] >= tools[:, None, 1] - PAIR_MARGIN)
            & (tip_points[None, :, 1] <= tools[:, None, 3] + PAIR_MARGIN)
        )
        gain = np.where(inside, tips[None, :, 4], 0.0)
        for row, col in zip(*linear_sum_assignment(-gain)):
            if inside[row, col]:
                tip_of[int(row)] = int(col)

    annotations = []
    for index, tool in enumerate(tools):
        x1, y1, x2, y2 = tool[:4]
        if index in tip_of:
            tip_x, tip_y = tip_points[tip_of[index]]
        else:
            tip_x = x1 if abs(x1 - width / 2) < abs(x2 - width / 2) else x2
            tip_y = y1 if abs(y1 - height / 2) < abs(y2 - height / 2) else y2
        annotations.append(tool_annotation(tool[:4], (tip_x, tip_y), tool[4], width, height))
    annotations.sort(key=lambda item: (item["bbox"]["x"], item["bbox"]["y"]))
    return annotations


def pose_annotations(detections: np.ndarray, width: int, height: int) -> list[dict]:
    """yolov8stooltip rows [x1, y1, x2, y2, score, class, kx, ky] -> annotations.

    Each row already pairs a tool box with its own tip, so nothing is matched.
    """
    annotations = [tool_annotation(row[:4], row[6:8], row[4], width, height)
                   for row in detections]
    annotations.sort(key=lambda item: (item["bbox"]["x"], item["bbox"]["y"]))
    return annotations


def tool_annotation(box, tip, score: float, width: int, height: int, tip2=None) -> dict:
    """One predicted tool as an annotation, with its tips clipped to the frame."""
    x1, y1, x2, y2 = box
    tips = {key: (min(max(int(round(point[0])), 0), width - 1),
                  min(max(int(round(point[1])), 0), height - 1))
            for key, point in (("tip", tip), ("tip2", tip2)) if point is not None}
    xs = [x for x, _ in tips.values()]
    ys = [y for _, y in tips.values()]
    # Grow the box to hold the tip pixels, as annotation_editor does when a
    # tip is dragged outside its box.
    left = max(min([int(math.floor(x1))] + xs), 0)
    top = max(min([int(math.floor(y1))] + ys), 0)
    right = min(max([int(math.ceil(x2))] + [x + 1 for x in xs]), width)
    bottom = min(max([int(math.ceil(y2))] + [y + 1 for y in ys]), height)
    annotation = {"bbox": {"x": left, "y": top,
                           "width": max(right - left, 1), "height": max(bottom - top, 1)}}
    for key, (x, y) in tips.items():
        annotation[key] = {"x": x, "y": y}
    annotation["score"] = float(score)
    return annotation


def _box_iou(a: dict[str, int], b: dict[str, int]) -> float:
    inter_w = min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"])
    inter_h = min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"])
    inter = max(inter_w, 0) * max(inter_h, 0)
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union > 0 else 0.0


def tip_agreement(predicted: dict, labelled: dict) -> float:
    """How well one tool's tips agree, from 0 to 1.

    Tips carry no order, so the one or two predicted tips are matched to the
    label's tips whichever way scores higher; each pair is worth its
    closeness, 1 - distance / TIP_DISTANCE_SCALE clipped at 0. The sum is
    divided by the larger tip count, so a second tip on one side only (a
    missed or an extra `tip2`) counts as a completely wrong tip.
    """
    p_tips, l_tips = annotation_tips(predicted), annotation_tips(labelled)
    closeness = np.array([[max(0.0, 1.0 - math.hypot(p["x"] - l["x"], p["y"] - l["y"])
                                / TIP_DISTANCE_SCALE) for l in l_tips] for p in p_tips])
    rows, cols = linear_sum_assignment(-closeness)
    return float(closeness[rows, cols].sum()) / max(len(p_tips), len(l_tips))


def agreement_score(predicted: list[dict], labelled: list[dict]) -> float:
    """How well a prediction agrees with a label, from 0 (not at all) to 1.

    Each (prediction, label) pair is worth the mean of its box IoU and its tip
    agreement (`tip_agreement`). Pairs are matched one-to-one to maximise the
    total, and the total is divided by the larger of the two counts, so a
    missed or an extra tool costs as much as a completely wrong one. Two
    empty frames agree perfectly.
    """
    if not predicted and not labelled:
        return 1.0
    if not predicted or not labelled:
        return 0.0
    quality = np.zeros((len(predicted), len(labelled)))
    for i, p in enumerate(predicted):
        for j, l in enumerate(labelled):
            quality[i, j] = 0.5 * _box_iou(p["bbox"], l["bbox"]) + 0.5 * tip_agreement(p, l)
    rows, cols = linear_sum_assignment(-quality)
    return float(quality[rows, cols].sum()) / max(len(predicted), len(labelled))


# ---------------------------------------------------------------------------
# The model, owned by the worker thread
# ---------------------------------------------------------------------------

class ModelRunner:
    """A detector checkpoint, kept unfused so it can keep training.

    The projects' own inference classes fold BatchNorm into the convolutions,
    which makes a model faster but no longer trainable, so the model is built
    here directly from the checkpoint. The training loop and saving are shared;
    building the model, turning its output into annotations and writing the
    training targets differ per model family (see the subclasses).
    """

    kind = ""

    def __init__(self, path: Path, checkpoint: dict, device: torch.device,
                 args: argparse.Namespace):
        self.path = path
        self.device = device
        self.args = args
        self.class_names = tuple(checkpoint.get("class_names", ()))
        # The letterbox side for the YOLO families; detrtooltip stores
        # [width, height] and takes frames at that size as they are.
        self.image_size = checkpoint.get("image_size", 640)
        # Everything but the weights is written back unchanged on save, so the
        # model's own project can still open the checkpoint.
        self.metadata = {key: value for key, value in checkpoint.items() if key != "model"}

        self.model, self.criterion = self._build(checkpoint)
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(device).eval()
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=args.lr)

    @staticmethod
    def open(path: Path, device: torch.device, args: argparse.Namespace) -> "ModelRunner":
        """Load any family: `"family": "detrtooltip"` marks detrtooltip, a
        `kpt_shape` yolov8stooltip, and anything else is taken as yolov8sclone."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint.get("family") == "detrtooltip":
            if checkpoint.get("stage") == "pretrain":
                raise RuntimeError(f"{path.name} is a detrtooltip pretraining checkpoint "
                                   "(backbone only); use a trained model.pt.")
            runner = DetrRunner
        else:
            runner = PoseRunner if "kpt_shape" in checkpoint else DetectorRunner
        return runner(path, checkpoint, device, args)

    def describe(self) -> str:
        rounds = self.metadata.get("itrain_rounds", 0)
        return (f"{self.path.name} [{self.kind}] ({self.metadata.get('dataset')}, "
                f"epoch {self.metadata.get('epoch')}, {rounds} rounds) on {self.device}")

    def _build(self, checkpoint: dict):
        """(model, loss) for this checkpoint."""
        raise NotImplementedError

    def predict(self, frame_rgb: np.ndarray) -> list[dict]:
        raise NotImplementedError

    def _label_rows(self, annotations: list[dict]) -> tuple[np.ndarray, list[int], list[int]]:
        """Training labels of one frame in frame pixels, and which of their
        columns are x and which y coordinates; the remaining columns after the
        class are box sizes or flags."""
        raise NotImplementedError

    def _letterboxed(self, frame_rgb: np.ndarray):
        """The network input for one frame, and how to map back to the frame."""
        padded, scale, pad_x, pad_y = letterbox(frame_rgb, self.image_size)
        tensor = torch.from_numpy(padded.transpose(2, 0, 1))[None]
        return tensor.to(self.device).float().div_(255.0), scale, pad_x, pad_y

    def train(self, frame_rgb: np.ndarray, annotations: list[dict],
              replay: list[tuple[Path, Path]], report) -> tuple[int, float, float]:
        """Train until the saved frame scores `--target-score` or `--max-steps`.

        Each step's batch is the saved frame plus up to `--replay` frames drawn
        afresh from `replay`. Only the saved frame decides when to stop.
        Returns (steps, score before, score after).
        """
        # The learning rate may have been changed in the Option dialog since
        # the optimizer was built.
        for group in self.optimizer.param_groups:
            group["lr"] = self.args.lr
        before = score = agreement_score(self.predict(frame_rgb), annotations)
        steps = 0
        while score < self.args.target_score and steps < self.args.max_steps:
            batch = [(frame_rgb, annotations)]
            for image_path, label_path in random.sample(replay, min(self.args.replay, len(replay))):
                batch.append((read_rgb(image_path), read_annotations(label_path)))
            images, targets = self._training_batch(batch)

            self.model.train()
            # A batch of a few frames gives BatchNorm useless statistics, so its
            # running averages stay as the full training run left them.
            for module in self.model.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.eval()
            loss, _ = self.criterion(self.model(images), targets)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=GRAD_CLIP_NORM)
            self.optimizer.step()

            steps += 1
            score = agreement_score(self.predict(frame_rgb), annotations)
            report(steps, score)
        if steps:
            self._save()
        return steps, before, score

    def _training_batch(self, batch: list[tuple[np.ndarray, list[dict]]]
                        ) -> tuple[torch.Tensor, torch.Tensor]:
        """Letterbox, random horizontal flip and colour jitter, in the model's
        target format: one row per label, [image, class, ...] with every
        coordinate and size normalised to the input."""
        size = self.image_size
        images, targets = [], []
        for index, (frame, annotations) in enumerate(batch):
            padded, scale, pad_x, pad_y = letterbox(frame, size)
            labels, x_columns, y_columns = self._label_rows(annotations)
            labels[:, x_columns] = labels[:, x_columns] * scale + pad_x
            labels[:, y_columns] = labels[:, y_columns] * scale + pad_y
            labels[:, 3:5] *= scale
            if random.random() < 0.5:
                padded = np.ascontiguousarray(padded[:, ::-1])
                labels[:, x_columns] = size - labels[:, x_columns]
            padded = clone_common.dataset.SurgicalDetectionDataset._augment_colour(padded)

            images.append(torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1))))
            labels[:, x_columns + y_columns + [3, 4]] /= size
            target = torch.zeros((len(labels), 1 + labels.shape[1]), dtype=torch.float32)
            target[:, 0] = index
            target[:, 1:] = torch.from_numpy(labels)
            targets.append(target)
        images = torch.stack(images).to(self.device).float().div_(255.0)
        return images, torch.cat(targets)

    def _save(self) -> None:
        """Overwrite the checkpoint, through a temporary file so a crash or a
        closed window mid-write never leaves a truncated model behind."""
        self.metadata["itrain_rounds"] = self.metadata.get("itrain_rounds", 0) + 1
        payload = dict(self.metadata)
        payload["model"] = self.model.state_dict()
        temporary = self.path.with_name(self.path.name + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, self.path)


class DetectorRunner(ModelRunner):
    """yolov8sclone: `tool` and `tip` boxes as unrelated classes, paired by
    `pair_detections`; a tip is learned as a `tip_box_size` square."""

    kind = "yolov8sclone"

    def _build(self, checkpoint: dict):
        if "tool" not in self.class_names or "tip" not in self.class_names:
            raise RuntimeError(
                f"{self.path} predicts {self.class_names}; a yolov8sclone checkpoint must "
                "be the `tooltip` label set, predicting both `tool` and `tip`.")
        self.tool_class = self.class_names.index("tool")
        self.tip_class = self.class_names.index("tip")
        self.tip_box_size = float(checkpoint["tip_box_size"])
        model = clone_common.model.build(num_classes=len(self.class_names),
                                         **checkpoint.get("arch", {}))
        return model, clone_common.loss.DetectionLoss(model)

    @torch.no_grad()
    def predict(self, frame_rgb: np.ndarray) -> list[dict]:
        self.model.eval()
        height, width = frame_rgb.shape[:2]
        tensor, scale, pad_x, pad_y = self._letterboxed(frame_rgb)
        predictions = clone_common.model.decode(self.model(tensor), self.model)
        detections = clone_common.boxes.non_max_suppression(
            predictions, self.args.conf, self.args.iou)[0].cpu().numpy()
        if len(detections):
            detections[:, :4] = undo_letterbox(detections[:, :4], scale, pad_x, pad_y,
                                               width, height)
        return pair_detections(detections, self.tool_class, self.tip_class, width, height)

    def _label_rows(self, annotations):
        """[class, cx, cy, w, h]: a tool box and a tip box per annotation."""
        rows = []
        for annotation in annotations:
            bbox, tip = annotation["bbox"], annotation["tip"]
            rows.append((self.tool_class, bbox["x"] + bbox["width"] / 2,
                         bbox["y"] + bbox["height"] / 2, bbox["width"], bbox["height"]))
            rows.append((self.tip_class, tip["x"], tip["y"],
                         self.tip_box_size, self.tip_box_size))
        return np.asarray(rows, dtype=np.float32).reshape(-1, 5), [1], [2]


class PoseRunner(ModelRunner):
    """yolov8stooltip: every `tool` detection carries its own tip, so its
    output is the annotation list as it is, with no pairing."""

    kind = "yolov8stooltip"

    def _build(self, checkpoint: dict):
        self.kpt_shape = tuple(checkpoint["kpt_shape"])
        if self.kpt_shape != (1, 2):
            raise RuntimeError(f"{self.path} has keypoints {self.kpt_shape}; the tip is "
                               "expected as one (x, y) keypoint.")
        model = pose_common.model.build(num_classes=len(self.class_names),
                                        kpt_shape=self.kpt_shape, **checkpoint.get("arch", {}))
        sigma = checkpoint.get("kpt_sigma", pose_common.loss.DEFAULT_KPT_SIGMA)
        return model, pose_common.loss.PoseLoss(model, kpt_sigma=sigma)

    @torch.no_grad()
    def predict(self, frame_rgb: np.ndarray) -> list[dict]:
        self.model.eval()
        height, width = frame_rgb.shape[:2]
        tensor, scale, pad_x, pad_y = self._letterboxed(frame_rgb)
        predictions = pose_common.model.decode(self.model(tensor), self.model)
        detections = pose_common.boxes.non_max_suppression(
            predictions, len(self.class_names), self.args.conf, self.args.iou)[0].cpu().numpy()
        if len(detections):
            detections[:, :4] = undo_letterbox(detections[:, :4], scale, pad_x, pad_y,
                                               width, height)
            detections[:, 6:] = pose_common.boxes.undo_letterbox_points(
                detections[:, 6:], scale, pad_x, pad_y, width, height)
        return pose_annotations(detections, width, height)

    def _label_rows(self, annotations):
        """[class, cx, cy, w, h, kx, ky, kv]: one row per tool, tip included."""
        rows = [(0, a["bbox"]["x"] + a["bbox"]["width"] / 2,
                 a["bbox"]["y"] + a["bbox"]["height"] / 2, a["bbox"]["width"],
                 a["bbox"]["height"], a["tip"]["x"], a["tip"]["y"], 1.0)
                for a in annotations]
        return np.asarray(rows, dtype=np.float32).reshape(-1, 8), [1, 5], [2, 6]


class DetrRunner(ModelRunner):
    """detrtooltip: each query is one tool with one or two tips, so its output
    is the annotation list as it is. Only the head trains here: the backbone
    gets no gradient, and BatchNorm keeps its statistics as in every family.
    `--iou` does not apply: one query is one tool, with no NMS."""

    kind = "detrtooltip"

    def _build(self, checkpoint: dict):
        model = detr_common.model.build(**checkpoint.get("arch", {}))
        # Before the base class builds the optimizer from what still trains.
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
        return model, detr_common.loss.SetCriterion()

    @staticmethod
    def _model_frame(frame_rgb: np.ndarray) -> np.ndarray:
        """The frame at the model's input size (cholec80 frames already are)."""
        size = (detr_common.model.IMAGE_WIDTH, detr_common.model.IMAGE_HEIGHT)
        if (frame_rgb.shape[1], frame_rgb.shape[0]) != size:
            frame_rgb = cv2.resize(frame_rgb, size, interpolation=cv2.INTER_LINEAR)
        return frame_rgb

    @torch.no_grad()
    def predict(self, frame_rgb: np.ndarray) -> list[dict]:
        self.model.eval()
        height, width = frame_rgb.shape[:2]
        frame = self._model_frame(frame_rgb)
        tensor = torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1)))[None]
        tensor = tensor.to(self.device).float().div_(255.0)
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda"):
            outputs = self.model(tensor)
        annotations = []
        for item in detr_common.model.postprocess(outputs, self.args.conf, width, height)[0]:
            box = item["bbox"]
            tip2 = (item["tip2"]["x"], item["tip2"]["y"]) if "tip2" in item else None
            annotations.append(tool_annotation(
                (box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"]),
                (item["tip"]["x"], item["tip"]["y"]), item["score"], width, height, tip2=tip2))
        annotations.sort(key=lambda item: (item["bbox"]["x"], item["bbox"]["y"]))
        return annotations

    def _training_batch(self, batch: list[tuple[np.ndarray, list[dict]]]
                        ) -> tuple[torch.Tensor, list[dict]]:
        """Random horizontal flip and colour jitter, as detrtooltip trains,
        and its per-frame targets. Every frame here was checked by a person,
        so a missing `tip2` is taken as a fact (`trusted`)."""
        dataset = detr_common.dataset
        images, targets = [], []
        for frame, annotations in batch:
            height, width = frame.shape[:2]
            frame = self._model_frame(frame)
            sx, sy = frame.shape[1] / width, frame.shape[0] / height
            tools = [{"box": (a["bbox"]["x"] * sx, a["bbox"]["y"] * sy,
                              (a["bbox"]["x"] + a["bbox"]["width"]) * sx,
                              (a["bbox"]["y"] + a["bbox"]["height"]) * sy),
                      "tips": [(tip["x"] * sx, tip["y"] * sy) for tip in annotation_tips(a)]}
                     for a in annotations]
            flip = random.random() < 0.5
            if flip:
                frame = np.ascontiguousarray(frame[:, ::-1])
            frame = dataset.augment_colour(frame)
            target = dataset.build_target(dataset.transform_tools(tools, 1.0, 0, 0, flip),
                                          trusted=True)
            targets.append({key: (value.to(self.device) if torch.is_tensor(value) else value)
                            for key, value in target.items()})
            images.append(torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1))))
        return torch.stack(images).to(self.device).float().div_(255.0), targets


class ModelWorker(threading.Thread):
    """Runs every model call in order on one thread, reporting through `events`.

    Jobs (put on `jobs`):
      ("load", model path)
      ("score", generation, [(image path, label path), ...], [recent ones, ...])
      ("train", image path, annotations, [(image path, label path), ...])
    The recent ones are frames only the recent list holds; they are scored too
    but reported apart, so they never enter the ranking.
    Jobs run in the order queued, so trainings queued before a "load" still
    train, and save, the model they were saved against.
    Events (read by the GUI):
      ("ready", model path, text) ("load-failed", model path, text) ("error", text)
      ("score-progress", generation, done, total)
      ("scored", generation, [{"image", "prediction", "score"}, ...], [recent ones, ...])
      ("train-progress", image path, step, score)
      ("trained", image path, steps, score before, score after)
    """

    def __init__(self, args: argparse.Namespace, device: torch.device, events: queue.Queue):
        super().__init__(daemon=True)
        self.args = args
        self.device = device
        self.events = events
        self.jobs: queue.Queue = queue.Queue()

    def run(self) -> None:
        runner = self._load(self.args.model)
        while True:
            job = self.jobs.get()
            if job[0] == "load":
                runner = self._load(job[1]) or runner
                continue
            if runner is None:
                self.events.put(("error", f"{job[0]} skipped: no model is loaded."))
                continue
            try:
                if job[0] == "score":
                    self._score(runner, *job[1:])
                elif job[0] == "train":
                    self._train(runner, *job[1:])
            except Exception as exc:
                traceback.print_exc()
                self.events.put(("error", f"{job[0]} failed: {exc}"))

    def _load(self, path: Path) -> ModelRunner | None:
        """Open a checkpoint; None, reported to the GUI, when that fails."""
        try:
            runner = ModelRunner.open(path, self.device, self.args)
        except Exception as exc:  # reported in the GUI rather than lost on stderr
            traceback.print_exc()
            self.events.put(("load-failed", path, f"Failed to load {path.name}: {exc}"))
            return None
        self.events.put(("ready", path, runner.describe()))
        return runner

    def _score(self, runner: ModelRunner, generation: int,
               items: list[tuple[Path, Path]], recent: list[tuple[Path, Path]]) -> None:
        results = []
        for done, (image_path, label_path) in enumerate(items + recent, start=1):
            prediction = runner.predict(read_rgb(image_path))
            score = agreement_score(prediction, read_annotations(label_path))
            results.append({"image": image_path, "prediction": prediction, "score": score})
            self.events.put(("score-progress", generation, done, len(items) + len(recent)))
        self.events.put(("scored", generation, results[:len(items)], results[len(items):]))

    def _train(self, runner: ModelRunner, image_path: Path, annotations: list[dict],
               replay: list[tuple[Path, Path]]) -> None:
        steps, before, after = runner.train(
            read_rgb(image_path), annotations, replay,
            lambda step, score: self.events.put(("train-progress", image_path, step, score)))
        self.events.put(("trained", image_path, steps, before, after))


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class InteractiveTrainer:
    """annotation_editor's canvas editing, driven by a model-ranked frame list."""

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        self.args = args
        self.datasets = available_datasets(str(DATA_ROOT))
        self.current_dataset = args.dataset
        self.current_split = args.split

        self.root = tk.Tk()
        self.root.title("Interactive Trainer")
        self.root.geometry("1600x960")
        self.root.minsize(1100, 700)

        canvas_font = tkfont.nametofont("TkDefaultFont")
        self.annotation_label_font = tkfont.Font(
            family=canvas_font.cget("family"),
            size=canvas_font.cget("size") * ANNOTATION_LABEL_FONT_SCALE,
            weight=canvas_font.cget("weight"),
        )
        self.tool_count_font = tkfont.Font(
            family=canvas_font.cget("family"),
            size=round(canvas_font.cget("size") * TOOL_COUNT_FONT_SCALE),
            weight="bold",
        )
        fixed_font = tkfont.nametofont("TkFixedFont")
        self.list_font = tkfont.Font(
            family=fixed_font.cget("family"),
            size=round(fixed_font.cget("size") * LIST_FONT_SCALE),
            weight=fixed_font.cget("weight"),
        )

        self.dataset_var = tk.StringVar(value=self.current_dataset)
        self.split_var = tk.StringVar(value=self.current_split)
        # The model files sit side by side in one directory (--model's), and
        # the Option dialog switches between them by file name.
        self.model_dir = args.model.parent
        self.current_model = args.model.name
        # The model the worker actually holds, which a failed switch falls back to.
        self.loaded_model: str | None = None
        self.show_annotation_var = tk.BooleanVar(value=True)
        self.show_prediction_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Ready")
        self.model_status_var = tk.StringVar(value="Model: loading...")
        self.tool_count_var = tk.StringVar(value="0")
        self.images_label_var = tk.StringVar(value="Images (0 / 0)")

        # The split's frames, and the frames a person has already checked,
        # which are never drawn for the list: those with a file in
        # annotation-manual/, plus those whose annotation/ label a person
        # adopted in annotation_editor (read once per split, see
        # `is_checked_source`).
        self.split_images: list[Path] = []
        self.manual_stems: set[str] = set()
        self.adopted_stems: set[str] = set()
        self.checked_stems: set[str] = set()
        # The ranked list: {"image": Path, "prediction": list, "score": float}.
        self.entries: list[dict] = []
        # The latest score of every frame in the list or the recent list, by image.
        self.scored: dict[Path, dict] = {}
        # The frames opened in each (dataset, split), most recent first.
        self.recent_images: dict[tuple[str, str], list[Path]] = {}
        self.saved_images: set[Path] = set()
        # Bumped on every dataset/split switch, so scores computed for the
        # previous split are recognised and dropped when they arrive.
        self.generation = 0
        self.pending_trains = 0
        self.model_ready = False

        self.current_index: int | None = None
        self.current_image_path: Path | None = None
        self.current_image_rgb: np.ndarray | None = None
        self.current_annotations: list[dict[str, dict[str, int]]] = []
        self.image_width = 0
        self.image_height = 0

        self.selected_annotation_index: int | None = None
        self.mode = "select"
        self.drag_state: dict[str, object] | None = None
        self.pointer_position: tuple[float, float] | None = None
        self.hovered_handle: tuple[str, int, str | None] | None = None
        self.preview_box: tuple[float, float, float, float] | None = None
        self.dirty = False
        self.photo_image: tk.PhotoImage | None = None
        self.canvas_scale = 1.0
        self.canvas_offset_x = 0.0
        self.canvas_offset_y = 0.0
        self.suppress_listbox_event = False

        self._build_ui()
        self._bind_events()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.events: queue.Queue = queue.Queue()
        self.worker = ModelWorker(args, device, self.events)
        self.worker.start()
        self._load_split()
        self.root.after(100, self._poll_events)

    # ── UI ────────────────────────────────────────────────────────────────

    def _configure_button_styles(self) -> None:
        style = ttk.Style()
        for style_name, foreground in BUTTON_STYLES.items():
            style.configure(style_name, foreground=foreground)
            style.map(style_name, foreground=[("disabled", BUTTON_DISABLED_FOREGROUND)])
        style.configure(ADD_ACTIVE_STYLE, foreground=BUTTON_STYLES["Add.TButton"],
                        background=ADD_ACTIVE_BACKGROUND)
        style.map(ADD_ACTIVE_STYLE, foreground=[("disabled", BUTTON_DISABLED_FOREGROUND)],
                  background=[("active", ADD_ACTIVE_HOVER_BACKGROUND)])

    def _build_ui(self) -> None:
        self._configure_button_styles()

        top_bar = ttk.Frame(self.root, padding=(10, 10, 10, 6))
        top_bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top_bar, text="Dataset").pack(side=tk.LEFT)
        self.dataset_combobox = ttk.Combobox(
            top_bar, textvariable=self.dataset_var, values=self.datasets,
            state="readonly", width=10)
        self.dataset_combobox.pack(side=tk.LEFT, padx=(8, 12))

        ttk.Label(top_bar, text="Split").pack(side=tk.LEFT)
        self.split_combobox = ttk.Combobox(
            top_bar, textvariable=self.split_var, values=SPLIT_NAMES,
            state="readonly", width=6)
        self.split_combobox.pack(side=tk.LEFT, padx=(8, 12))

        self.add_button = ttk.Button(top_bar, text=ADD_BUTTON_LABEL, style="Add.TButton",
                                     command=self._on_add_button)
        self.add_button.pack(side=tk.LEFT)
        self.delete_button = ttk.Button(top_bar, text=DELETE_BUTTON_LABEL, style="Delete.TButton",
                                        command=self._delete_selected)
        self.delete_button.pack(side=tk.LEFT, padx=(8, 0))
        self.save_button = ttk.Button(top_bar, text=SAVE_BUTTON_LABEL, style="Save.TButton",
                                      command=self._save_current_annotation)
        self.save_button.pack(side=tk.LEFT, padx=(8, 0))
        self.reload_button = ttk.Button(top_bar, text=RELOAD_BUTTON_LABEL, style="Reload.TButton",
                                        command=self._reload_current_annotation)
        self.reload_button.pack(side=tk.LEFT, padx=(8, 0))
        self.update_button = ttk.Button(top_bar, text=UPDATE_BUTTON_LABEL, style="Update.TButton",
                                        command=self._update_from_prediction)
        self.update_button.pack(side=tk.LEFT, padx=(8, 0))
        self.screenshot_button = ttk.Button(top_bar, text=SCREENSHOT_BUTTON_LABEL,
                                            style="Screenshot.TButton",
                                            command=self._save_screenshot)
        self.screenshot_button.pack(side=tk.LEFT, padx=(8, 0))

        for text, variable, padding in (
            ("Show Annotation [F6]", self.show_annotation_var, (18, 0)),
            ("Show Prediction [F7]", self.show_prediction_var, (12, 0)),
        ):
            ttk.Checkbutton(top_bar, text=text, variable=variable,
                            command=self._render_scene).pack(side=tk.LEFT, padx=padding)
        ttk.Button(top_bar, text=OPTION_BUTTON_LABEL,
                   command=self._open_options).pack(side=tk.LEFT, padx=(18, 0))
        self._build_legend(top_bar).pack(side=tk.RIGHT)

        body = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        left_panel = ttk.Frame(body, padding=(0, 0, 10, 0))
        body.add(left_panel, weight=0)
        ttk.Label(left_panel, textvariable=self.images_label_var).pack(anchor=tk.W, pady=(0, 6))
        ttk.Label(left_panel, textvariable=self.model_status_var, wraplength=330,
                  justify=tk.LEFT).pack(side=tk.BOTTOM, anchor=tk.W, pady=(6, 0))

        # Packed from the bottom before the ranked list, so that list takes
        # whatever height is left.
        recent_frame = ttk.Frame(left_panel)
        recent_frame.pack(side=tk.BOTTOM, fill=tk.X)
        self.recent_listbox = tk.Listbox(recent_frame, width=46, height=RECENT_LIST_ROWS,
                                         exportselection=False, font=self.list_font)
        self.recent_listbox.pack(side=tk.LEFT, fill=tk.X, expand=True)
        recent_scrollbar = ttk.Scrollbar(recent_frame, orient=tk.VERTICAL,
                                         command=self.recent_listbox.yview)
        recent_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.recent_listbox.configure(yscrollcommand=recent_scrollbar.set)
        ttk.Label(left_panel, text=f"Recent (last {RECENT_FILES}), most recent first").pack(
            side=tk.BOTTOM, anchor=tk.W, pady=(10, 6))

        list_frame = ttk.Frame(left_panel)
        list_frame.pack(fill=tk.BOTH, expand=True)
        self.image_listbox = tk.Listbox(list_frame, width=46, exportselection=False,
                                        font=self.list_font)
        self.image_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        list_scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL,
                                       command=self.image_listbox.yview)
        list_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.image_listbox.configure(yscrollcommand=list_scrollbar.set)

        right_panel = ttk.Frame(body)
        body.add(right_panel, weight=1)
        self.canvas = tk.Canvas(right_panel, background="#101417", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        instruction = (
            "Drag bbox to move, handles to resize, red tips to move a tip. "
            "Right-click: second tip, label, delete or add a tool. "
            "Label keys: g b h s c i p o, x clears. "
            "Arrow keys or mouse wheel move between images. Update = Ctrl+U / F4."
        )
        bottom_bar = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        bottom_bar.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(bottom_bar, text=instruction).pack(side=tk.LEFT)
        status_frame = ttk.Frame(bottom_bar)
        status_frame.pack(side=tk.RIGHT)
        ttk.Label(status_frame, text="tools").pack(side=tk.LEFT)
        ttk.Label(status_frame, textvariable=self.tool_count_var, font=self.tool_count_font,
                  foreground=TOOL_COUNT_FOREGROUND).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Label(status_frame, text="|").pack(side=tk.LEFT, padx=6)
        ttk.Label(status_frame, textvariable=self.status_var).pack(side=tk.LEFT)

        self._update_buttons()

    def _build_legend(self, parent: tk.Misc) -> tk.Canvas:
        """Swatches of the label and prediction overlays, drawn with the same
        outline, dash and tip marker the image canvas uses."""
        background = ttk.Style().lookup("TFrame", "background") or parent.winfo_toplevel().cget("background")
        legend = tk.Canvas(parent, width=230, height=26, background=background, highlightthickness=0)
        # Label: solid cyan box with a filled red tip.
        legend.create_rectangle(4, 5, 30, 21, outline="#3bd7ff", width=2)
        legend.create_oval(30 - TIP_RADIUS, 13 - TIP_RADIUS, 30 + TIP_RADIUS, 13 + TIP_RADIUS,
                           outline="#7a0000", fill="#ff4d4d", width=2)
        legend.create_text(42, 13, text="Label", anchor=tk.W)
        # Prediction: dashed magenta box with a hollow diamond tip.
        r = PREDICTION_TIP_RADIUS
        legend.create_rectangle(104, 5, 130, 21, outline=PREDICTION_COLOR,
                                width=PREDICTION_BOX_WIDTH, dash=(8, 4))
        legend.create_polygon(130, 13 - r, 130 + r, 13, 130, 13 + r, 130 - r, 13,
                              outline=PREDICTION_COLOR, fill="", width=2)
        legend.create_text(142, 13, text="Prediction", anchor=tk.W)
        return legend

    def _bind_events(self) -> None:
        self.dataset_combobox.bind("<<ComboboxSelected>>", self._on_dataset_changed)
        self.split_combobox.bind("<<ComboboxSelected>>", self._on_split_changed)
        self.image_listbox.bind("<<ListboxSelect>>", self._on_image_selected)
        # The Listbox class bindings move the selection on Up/Down by
        # themselves; handling them here and returning "break" keeps it to the
        # one step the toplevel binding below takes.
        self.image_listbox.bind("<Up>", self._on_previous_image_shortcut)
        self.image_listbox.bind("<Down>", self._on_next_image_shortcut)
        self.recent_listbox.bind("<<ListboxSelect>>", self._on_recent_selected)
        self.recent_listbox.bind("<Up>", self._on_previous_image_shortcut)
        self.recent_listbox.bind("<Down>", self._on_next_image_shortcut)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)
        self.canvas.bind("<Configure>", lambda _event: self._render_scene())
        self.canvas.bind("<ButtonPress-2>", self._on_canvas_wheel_click)
        self.canvas.bind("<ButtonPress-3>", self._on_canvas_context_menu)
        self.canvas.bind("<MouseWheel>", self._on_canvas_wheel)
        self.canvas.bind("<Button-4>", self._on_previous_image_shortcut)
        self.canvas.bind("<Button-5>", self._on_next_image_shortcut)
        # Bare letter keys are deliberately not bound: a stray "d" must not
        # delete a tool.
        for sequence, handler in (
            ("<Insert>", self._enter_add_mode),
            ("<Delete>", self._delete_selected),
            ("<Control-s>", self._save_current_annotation),
            ("<Control-S>", self._save_current_annotation),
            ("<F2>", self._save_current_annotation),
            ("<F3>", self._reload_current_annotation),
            ("<Control-u>", self._update_from_prediction),
            ("<Control-U>", self._update_from_prediction),
            ("<F4>", self._update_from_prediction),
            ("<F5>", self._save_screenshot),
        ):
            self.root.bind(sequence, lambda _event, handler=handler: (handler(), "break")[1])
        for sequence, variable in (
            ("<F6>", self.show_annotation_var),
            ("<F7>", self.show_prediction_var),
        ):
            self.root.bind(sequence, lambda _event, variable=variable: self._toggle_overlay(variable))
        self.root.bind("<Up>", self._on_previous_image_shortcut)
        self.root.bind("<Left>", self._on_previous_image_shortcut)
        self.root.bind("<Down>", self._on_next_image_shortcut)
        self.root.bind("<Right>", self._on_next_image_shortcut)
        self.root.bind("<Escape>", self._on_escape)
        # Both cases, so the keys still work with Caps Lock on.
        for tool_label, key in TOOL_LABEL_KEYS.items():
            for case in (key, key.upper()):
                self.root.bind(f"<Key-{case}>",
                               lambda _event, value=tool_label: (self._set_selected_label(value), "break")[1])
        for case in (CLEAR_LABEL_KEY, CLEAR_LABEL_KEY.upper()):
            self.root.bind(f"<Key-{case}>", lambda _event: (self._set_selected_label(None), "break")[1])

    def _toggle_overlay(self, variable: tk.BooleanVar) -> str:
        """Flip a Show ... checkbox from its shortcut, as a click on it would."""
        variable.set(not variable.get())
        self._render_scene()
        return "break"

    # ── Model events ──────────────────────────────────────────────────────

    def _poll_events(self) -> None:
        """Apply what the worker reported since the last poll (Tk is not
        thread-safe, so the worker never touches a widget itself)."""
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "ready":
                    self.model_ready = True
                    self.loaded_model = event[1].name
                    self.model_status_var.set(f"Model: {event[2]}")
                elif kind == "load-failed":
                    # The worker kept the model it had, so go back to it.
                    self.current_model = self.loaded_model or self.current_model
                    self.model_status_var.set(f"Model error: {event[2]}")
                    messagebox.showerror("Interactive Trainer", event[2])
                elif kind == "error":
                    self.model_status_var.set(f"Model error: {event[1]}")
                    messagebox.showerror("Interactive Trainer", event[1])
                elif kind == "score-progress":
                    if event[1] == self.generation:
                        self.model_status_var.set(f"Scoring {event[2]} / {event[3]} frames...")
                elif kind == "scored":
                    if event[1] == self.generation:
                        self._apply_scores(event[2], event[3])
                        self.model_status_var.set(self._idle_status("Scored"))
                elif kind == "train-progress":
                    self.model_status_var.set(
                        f"Training on {event[1].name}: step {event[2]} / "
                        f"{self.args.max_steps}, score {event[3]:.3f} "
                        f"(target {self.args.target_score:.2f})")
                elif kind == "trained":
                    self._on_trained(*event[1:])
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _idle_status(self, what: str) -> str:
        return f"{what}. Model idle; {len(self.saved_images)} frames saved this session."

    def _on_trained(self, image_path: Path, steps: int, before: float, after: float) -> None:
        self.pending_trains -= 1
        self.status_var.set(
            f"Trained on {image_path.name}: {steps} steps, score {before:.3f} -> {after:.3f}")
        # Saves made while the model trains queue more trainings; re-rank once,
        # after the last, rather than once per training with a model about to
        # change.
        if self.pending_trains == 0 and self.entries:
            self._request_scores(self.args.new_files)

    def _request_scores(self, new_count: int) -> None:
        """Re-score the listed frames plus `new_count` freshly drawn ones, and
        the recent frames the list does not hold."""
        listed = [entry["image"] for entry in self.entries]
        excluded = set(listed)
        candidates = [path for path in self.split_images
                      if path not in excluded and path.stem not in self.checked_stems]
        drawn = random.sample(candidates, min(new_count, len(candidates)))
        excluded.update(drawn)
        recent = [path for path in self._recent() if path not in excluded]
        items, recent_items = (
            [(path, annotation_path(self.current_dataset, self.current_split, path.stem))
             for path in paths]
            for paths in (listed + drawn, recent))
        if not items and not recent_items:
            self.model_status_var.set("No unchecked frames left in this split.")
            return
        self.model_status_var.set(f"Scoring {len(items) + len(recent_items)} frames...")
        self.worker.jobs.put(("score", self.generation, items, recent_items))

    def _apply_scores(self, results: list[dict], recent_results: list[dict]) -> None:
        """List the frames worst first, at most the lowest `--max-files` of them.

        This arrives in the background while the user works, so the frame on
        screen stays open, and stays listed even when it no longer ranks; only
        the very first list of a split opens its worst frame. `recent_results`
        only update the recent list.
        """
        self.scored = {result["image"]: result for result in results + recent_results}
        ranked = sorted(results, key=lambda result: result["score"])
        kept = ranked[:self.args.max_files]
        current = self.current_image_path
        if current is not None and all(result["image"] != current for result in kept):
            kept += [result for result in ranked if result["image"] == current]
            kept.sort(key=lambda result: result["score"])
        self.entries = kept
        # Re-read from disk, so frames corrected meanwhile in another tool
        # (annotation_editor) are highlighted, and no longer drawn, too.
        # Labels adopted there meanwhile show only after the split reloads.
        self.manual_stems = self._list_manual_stems()
        self.checked_stems = self.manual_stems | self.adopted_stems

        self.suppress_listbox_event = True
        self.image_listbox.delete(0, tk.END)
        for entry in self.entries:
            self.image_listbox.insert(tk.END, self._listbox_label(entry))
        self.suppress_listbox_event = False
        self._style_listbox_rows()
        self._fill_recent_listbox()

        if current is None:
            if self.entries:
                self._select_listbox_row(0)
                self._open_image_at_index(0)
            return
        self.current_index = next(
            (index for index, entry in enumerate(self.entries) if entry["image"] == current), None)
        self._restore_listbox_selection()
        self._update_images_label()
        self._update_status()
        self._render_scene()

    def _listbox_label(self, entry: dict) -> str:
        marker = "* " if entry["image"].stem in self.checked_stems else "  "
        return f"{marker}{entry['score']:.3f}  {entry['image'].name}"

    def _style_listbox_rows(self) -> None:
        """Colour every row of both lists: sky blue for the frame on screen,
        yellow for one a person has checked, default otherwise. The lists hold at
        most `--max-files` and RECENT_FILES rows, so repainting all of them is
        cheap."""
        for listbox, images in ((self.image_listbox, [entry["image"] for entry in self.entries]),
                                (self.recent_listbox, self._recent())):
            for index, image in enumerate(images):
                if image == self.current_image_path:
                    listbox.itemconfig(
                        index, background=CURRENT_ITEM_BACKGROUND,
                        foreground=CURRENT_ITEM_FOREGROUND,
                        selectbackground=CURRENT_ITEM_BACKGROUND,
                        selectforeground=CURRENT_ITEM_FOREGROUND)
                else:
                    self._apply_listbox_style(listbox, index, image.stem in self.checked_stems)

    def _apply_listbox_style(self, listbox: tk.Listbox, index: int, is_manual: bool) -> None:
        if is_manual:
            listbox.itemconfig(
                index, background=MANUAL_ITEM_BACKGROUND, foreground=MANUAL_ITEM_FOREGROUND,
                selectbackground=MANUAL_ITEM_SELECT_BACKGROUND,
                selectforeground=MANUAL_ITEM_SELECT_FOREGROUND)
        else:
            listbox.itemconfig(index, background="", foreground="",
                               selectbackground="", selectforeground="")

    def _recent(self) -> list[Path]:
        """The frames opened in the current split, most recent first."""
        return self.recent_images.setdefault((self.current_dataset, self.current_split), [])

    def _remember_recent(self, image_path: Path) -> None:
        recent = self._recent()
        if image_path in recent:
            recent.remove(image_path)
        recent.insert(0, image_path)
        del recent[RECENT_FILES:]

    def _recent_label(self, image_path: Path) -> str:
        """As `_listbox_label`, with "-" until the frame has been scored."""
        entry = self.scored.get(image_path)
        if entry is not None:
            return self._listbox_label(entry)
        marker = "* " if image_path.stem in self.checked_stems else "  "
        return f"{marker}{'-':^5}  {image_path.name}"

    def _fill_recent_listbox(self) -> None:
        self.suppress_listbox_event = True
        self.recent_listbox.delete(0, tk.END)
        for image_path in self._recent():
            self.recent_listbox.insert(tk.END, self._recent_label(image_path))
        self.suppress_listbox_event = False
        self._style_listbox_rows()
        self._select_recent_row()

    def _select_recent_row(self) -> None:
        """Select the frame on screen in the recent list, where it is the
        first row whenever it is there at all."""
        self.suppress_listbox_event = True
        self.recent_listbox.selection_clear(0, tk.END)
        recent = self._recent()
        if recent and recent[0] == self.current_image_path:
            self.recent_listbox.selection_set(0)
            self.recent_listbox.activate(0)
            self.recent_listbox.see(0)
        self.suppress_listbox_event = False

    def _select_listbox_row(self, index: int) -> None:
        self.suppress_listbox_event = True
        self.image_listbox.selection_clear(0, tk.END)
        self.image_listbox.selection_set(index)
        self.image_listbox.activate(index)
        self.image_listbox.see(index)
        self.suppress_listbox_event = False

    # ── Dataset, split and frame selection ───────────────────────────────

    def _on_close(self) -> None:
        if not self._confirm_leave_current_image():
            return
        if self.pending_trains and not messagebox.askyesno(
            "Training in progress",
            "The model is still training. Quit anyway? The unfinished training "
            "is lost; the checkpoint on disk stays as the last finished one.",
            default=messagebox.NO,
        ):
            return
        self.root.destroy()

    def _on_dataset_changed(self, _event: tk.Event) -> None:
        if self.dataset_var.get() == self.current_dataset:
            return
        if not self._confirm_leave_current_image():
            self.dataset_var.set(self.current_dataset)
            return
        self.current_dataset = self.dataset_var.get()
        self._load_split()

    def _on_split_changed(self, _event: tk.Event) -> None:
        if self.split_var.get() == self.current_split:
            return
        if not self._confirm_leave_current_image():
            self.split_var.set(self.current_split)
            return
        self.current_split = self.split_var.get()
        self._load_split()

    def _list_models(self) -> list[str]:
        """Checkpoint files in the model directory, re-read whenever the list opens."""
        return sorted(path.name for path in self.model_dir.glob("*.pt"))

    def _open_options(self) -> None:
        """The Option dialog: the model and the numeric settings, applied on OK.

        Values are checked before anything changes, so a typo leaves every
        setting as it was. Edits on the image stay as they are.
        """
        dialog = tk.Toplevel(self.root)
        dialog.title("Options")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        frame = ttk.Frame(dialog, padding=12)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text="Model").grid(row=0, column=0, sticky=tk.W, padx=(0, 12), pady=3)
        model_var = tk.StringVar(value=self.current_model)
        ttk.Combobox(frame, textvariable=model_var, values=self._list_models(),
                     state="readonly", width=22).grid(row=0, column=1, sticky=tk.EW, pady=3)
        variables = {}
        for row, (name, label, kind, low, high) in enumerate(SETTINGS, start=1):
            limits = f"{low:g}" + (f" to {high:g}" if high is not None else " or more")
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky=tk.W, padx=(0, 12),
                                              pady=3)
            variables[name] = tk.StringVar(value=f"{getattr(self.args, name):g}")
            ttk.Entry(frame, textvariable=variables[name], width=24).grid(
                row=row, column=1, sticky=tk.EW, pady=3)
            ttk.Label(frame, text=limits, foreground="#666666").grid(
                row=row, column=2, sticky=tk.W, padx=(8, 0))

        def apply() -> None:
            values = {}
            for name, label, kind, low, high in SETTINGS:
                text = variables[name].get().strip()
                try:
                    value = kind(float(text)) if kind is int and float(text).is_integer() \
                        else kind(text)
                except ValueError:
                    value = None
                if value is None or value < low or (high is not None and value > high):
                    messagebox.showerror("Options", f"{label}: {text!r} is not a valid value.",
                                         parent=dialog)
                    return
                values[name] = value
            changed = {name for name, value in values.items() if value != getattr(self.args, name)}
            for name in changed:
                setattr(self.args, name, values[name])
            dialog.destroy()
            if model_var.get() != self.current_model:
                self._switch_model(model_var.get())     # re-scores with the new model
            elif changed & RESCORE_SETTINGS and self.entries:
                self._request_scores(0)

        buttons = ttk.Frame(frame)
        buttons.grid(row=len(SETTINGS) + 1, column=0, columnspan=3, sticky=tk.E, pady=(12, 0))
        ttk.Button(buttons, text="OK", command=apply).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side=tk.LEFT, padx=(8, 0))
        dialog.bind("<Return>", lambda _event: apply())
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.wait_visibility()
        dialog.grab_set()

    def _switch_model(self, name: str) -> None:
        """Switch the model and re-score the list with it.

        Trainings already queued still run on the previous model and save to
        its file first: the worker takes jobs in order. Edits stay as they are.
        """
        if name == self.current_model:
            return
        self.current_model = name
        self.worker.jobs.put(("load", self.model_dir / name))
        if self.entries:
            self._request_scores(0)
        elif self.split_images:
            # The first list of the split is still being scored by the previous
            # model; drop that and draw it with the new one.
            self.generation += 1
            self._request_scores(self.args.initial_files)
        self.model_status_var.set(f"Loading {name}...")

    def _load_split(self) -> None:
        """Forget the list and draw a fresh one from the selected split."""
        self.generation += 1
        self.split_images = sorted(images_dir(self.current_dataset, self.current_split).glob("*.png"))
        self.manual_stems = self._list_manual_stems()
        self.adopted_stems = self._list_adopted_stems()
        self.checked_stems = self.manual_stems | self.adopted_stems
        self.entries = []
        self.scored = {}
        self.image_listbox.delete(0, tk.END)
        self.current_index = None
        self.current_image_path = None
        self.current_image_rgb = None
        self.current_annotations = []
        self.selected_annotation_index = None
        self.preview_box = None
        self.drag_state = None
        self.mode = "select"
        self.dirty = False
        self._fill_recent_listbox()
        self._update_images_label()
        self._update_buttons()
        self._render_scene()
        if not self.split_images:
            self._update_status("No images found in the selected split.")
            return
        self._update_status(f"{len(self.split_images):,} frames, "
                            f"{len(self.checked_stems):,} already checked "
                            f"({len(self.manual_stems):,} by hand, "
                            f"{len(self.checked_stems - self.manual_stems):,} adopted).")
        self._request_scores(self.args.initial_files)

    def _list_manual_stems(self) -> set[str]:
        manual = manual_dir(self.current_dataset, self.current_split)
        if not manual.is_dir():
            return set()
        return {path.stem for path in manual.glob(f"*{ANNOTATION_SUFFIX}")}

    def _list_adopted_stems(self) -> set[str]:
        """Frames whose annotation/ `source` says a person chose the label.

        Reads every label of the split once (a few seconds for 70,000), on
        several threads since the time goes into opening files.
        """
        self._update_status("Reading label sources...")
        self.root.update_idletasks()
        paths = [annotation_path(self.current_dataset, self.current_split, path.stem)
                 for path in self.split_images if path.stem not in self.manual_stems]
        with ThreadPoolExecutor(16) as pool:
            sources = list(pool.map(read_source, paths))
        return {path.stem for path, source in zip(paths, sources) if is_checked_source(source)}

    def _on_image_selected(self, _event: tk.Event) -> None:
        if self.suppress_listbox_event:
            return
        selection = self.image_listbox.curselection()
        if not selection:
            return
        new_index = int(selection[0])
        if new_index == self.current_index:
            return
        if not self._confirm_leave_current_image():
            self._restore_listbox_selection()
            return
        self._open_image_at_index(new_index)

    def _on_recent_selected(self, _event: tk.Event) -> None:
        if self.suppress_listbox_event:
            return
        selection = self.recent_listbox.curselection()
        if not selection:
            return
        image_path = self._recent()[int(selection[0])]
        if image_path == self.current_image_path:
            return
        if not self._confirm_leave_current_image():
            self._restore_listbox_selection()
            return
        self._open_image(image_path)

    def _open_image_at_index(self, index: int) -> None:
        self._open_image(self.entries[index]["image"])

    def _open_image(self, image_path: Path) -> None:
        """Open a frame of either list. A recent frame the ranked list no
        longer holds opens with no row selected there (`current_index` None)."""
        self.current_index = next(
            (index for index, entry in enumerate(self.entries) if entry["image"] == image_path),
            None)
        self.current_image_path = image_path
        self._remember_recent(image_path)
        self.current_image_rgb = read_rgb(self.current_image_path)
        self.image_height, self.image_width = self.current_image_rgb.shape[:2]
        self.current_annotations = self._load_annotation(self.current_image_path)
        self.selected_annotation_index = 0 if self.current_annotations else None
        self.preview_box = None
        self.drag_state = None
        self.mode = "select"
        self.dirty = False
        self._restore_listbox_selection()
        self._fill_recent_listbox()
        self._update_images_label()
        self._update_buttons()
        self._update_status()
        self._render_scene()

    def _load_annotation(self, image_path: Path) -> list[dict]:
        path = annotation_path(self.current_dataset, self.current_split, image_path.stem)
        return [self._normalize_annotation(item) for item in read_annotations(path)]

    def _normalize_annotation(self, item: dict) -> dict:
        """A label or prediction clipped to the frame; `label` passes through."""
        annotation = {"bbox": self._normalize_bbox(item["bbox"])}
        for key in TIP_KEYS:
            if key in item:
                annotation[key] = self._normalize_tip(item[key])
        if "label" in item:
            annotation["label"] = item["label"]
        return annotation

    def _current_entry(self) -> dict | None:
        return self.scored.get(self.current_image_path)

    # ── Save / Reload / Update ───────────────────────────────────────────

    def _save_current_annotation(self) -> None:
        """Write the label as annotation_editor does, then train on it.

        Save stays available on an unchanged label too: confirming that the
        label is right and the model wrong is as useful a lesson as a fix.

        Nothing here waits for the model: the lowest-scoring other frame of the
        list opens at once, ranked by the scores the list already has, and the training and the re-ranked list that
        follows it arrive in the background.
        """
        if self.current_image_path is None:
            return
        annotations = [{key: (dict(value) if isinstance(value, dict) else value)
                        for key, value in item.items()}
                       for item in self.current_annotations]
        stem = self.current_image_path.stem
        manual = manual_dir(self.current_dataset, self.current_split)
        manual_path = manual / f"{stem}{ANNOTATION_SUFFIX}"
        write_manual_annotation(manual_path, self.current_image_path.name,
                                self.image_width, self.image_height, annotations)
        mirror = annotation_path(self.current_dataset, self.current_split, stem)
        mirror.parent.mkdir(parents=True, exist_ok=True)
        mirror.write_bytes(manual_path.read_bytes())

        self.saved_images.add(self.current_image_path)
        self.manual_stems.add(stem)
        self.checked_stems.add(stem)
        if self.current_index is not None:
            entry = self.entries[self.current_index]
            self.image_listbox.delete(self.current_index)
            self.image_listbox.insert(self.current_index, self._listbox_label(entry))
            self._select_listbox_row(self.current_index)
        self._fill_recent_listbox()
        self.dirty = False
        self._update_buttons()

        # Replayed with their final labels: for a frame whose hand edit was
        # later replaced by another adopted result, annotation/ is what counts.
        images = images_dir(self.current_dataset, self.current_split)
        replay = [(images / f"{other}.png",
                   annotation_path(self.current_dataset, self.current_split, other))
                  for other in self.checked_stems if other != stem]
        replay = [pair for pair in replay if pair[0].exists()]
        self.pending_trains += 1
        self.worker.jobs.put(("train", self.current_image_path, annotations, replay))

        saved_name = self.current_image_path.name
        # The list is kept sorted by score, so the first frame other than this
        # one is the lowest-scoring one left.
        next_index = next((index for index, entry in enumerate(self.entries)
                           if entry["image"] != self.current_image_path), None)
        if next_index is not None:
            self._select_listbox_row(next_index)
            self._open_image_at_index(next_index)
            ending = ""
        else:
            self._style_listbox_rows()
            ending = " No other frame is in the list."
        self._update_status(f"Saved {saved_name}; training queued "
                            f"({self.pending_trains} pending).{ending}")

    def _reload_current_annotation(self) -> None:
        if self.current_image_path is None:
            return
        self.current_annotations = self._load_annotation(self.current_image_path)
        self.selected_annotation_index = 0 if self.current_annotations else None
        self.preview_box = None
        self.drag_state = None
        self.mode = "select"
        self.dirty = False
        self._update_buttons()
        self._update_status("Reloaded annotation from file.")
        self._render_scene()

    def _update_from_prediction(self) -> None:
        """Replace the label being edited with the model's prediction (unsaved).
        A predicted second tip comes along; tool names (`label`) do not, since
        the models do not predict them."""
        entry = self._current_entry()
        if entry is None:
            return
        self.current_annotations = [
            self._normalize_annotation({key: item[key] for key in ("bbox", *TIP_KEYS) if key in item})
            for item in entry["prediction"]
        ]
        self.selected_annotation_index = 0 if self.current_annotations else None
        self.mode = "select"
        self.preview_box = None
        self.drag_state = None
        self._mark_dirty(render=False)
        self._update_status("Label replaced with the prediction. Edit, then Save.")
        self._render_scene()

    def _save_screenshot(self) -> None:
        """Write the current frame with its visible overlays for slides.

        As in annotation_editor: the overlays follow the Show Annotation /
        Show Prediction toggles, the image keeps its native resolution, and
        editing aids (selection highlight, resize handles, the add-mode
        preview box) are left out.
        """
        if self.current_image_path is None or self.current_image_rgb is None:
            return

        composed = self.current_image_rgb.copy()
        entry = self._current_entry()
        if self.show_prediction_var.get() and entry is not None and entry["prediction"]:
            composed = self._blend_predictions(composed, entry["prediction"], 1.0)
        if self.show_annotation_var.get():
            self._draw_screenshot_annotations(composed)

        screenshot_root = screenshot_dir(self.current_dataset)
        screenshot_root.mkdir(parents=True, exist_ok=True)
        screenshot_path = screenshot_root / self.current_image_path.name
        if not cv2.imwrite(str(screenshot_path), cv2.cvtColor(composed, cv2.COLOR_RGB2BGR)):
            messagebox.showerror("Screenshot", f"Failed to write screenshot: {screenshot_path}")
            return
        self._update_status(f"Saved screenshot: {screenshot_path}")

    def _draw_screenshot_annotations(self, image: np.ndarray) -> None:
        """Draw boxes, numbers and tips onto an RGB image, as on the canvas."""
        for index, annotation in enumerate(self.current_annotations):
            bbox = annotation["bbox"]
            x1, y1 = bbox["x"], bbox["y"]
            x2, y2 = x1 + bbox["width"], y1 + bbox["height"]
            cv2.rectangle(image, (x1, y1), (x2, y2), SCREENSHOT_BOX_COLOR,
                          SCREENSHOT_LINE_WIDTH, cv2.LINE_AA)
            label = str(index + 1)
            (_, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, SCREENSHOT_LABEL_FONT_SCALE, SCREENSHOT_LABEL_THICKNESS
            )
            cv2.putText(image, label, (x1 + 6, y1 + 6 + text_height), cv2.FONT_HERSHEY_SIMPLEX,
                        SCREENSHOT_LABEL_FONT_SCALE, SCREENSHOT_BOX_COLOR,
                        SCREENSHOT_LABEL_THICKNESS, cv2.LINE_AA)

        for annotation in self.current_annotations:
            bbox = annotation["bbox"]
            center = (bbox["x"] + bbox["width"] // 2, bbox["y"] + bbox["height"] // 2)
            for point in annotation_tips(annotation):
                tip = (point["x"], point["y"])
                cv2.line(image, center, tip, SCREENSHOT_TIP_LINE_COLOR, SCREENSHOT_LINE_WIDTH,
                         cv2.LINE_AA)
                cv2.circle(image, tip, TIP_RADIUS, SCREENSHOT_TIP_FILL_COLOR, -1, cv2.LINE_AA)
                cv2.circle(image, tip, TIP_RADIUS, SCREENSHOT_TIP_OUTLINE_COLOR,
                           SCREENSHOT_LINE_WIDTH, cv2.LINE_AA)

    # ── Shortcuts ────────────────────────────────────────────────────────

    def _on_previous_image_shortcut(self, _event: tk.Event) -> str:
        self._navigate_images(-1)
        return "break"

    def _on_next_image_shortcut(self, _event: tk.Event) -> str:
        self._navigate_images(1)
        return "break"

    def _on_add_button(self) -> None:
        if self.mode == "add":
            self._on_escape(None)
        else:
            self._enter_add_mode()

    def _on_canvas_wheel_click(self, event: tk.Event) -> str:
        if self.mode == "add":
            return self._on_escape(event)
        self._enter_add_mode()
        return "break"

    def _on_canvas_wheel(self, event: tk.Event) -> str:
        if event.delta > 0:
            self._navigate_images(-1)
        elif event.delta < 0:
            self._navigate_images(1)
        return "break"

    def _on_escape(self, _event: tk.Event | None) -> str:
        if self.mode == "add":
            self.mode = "select"
            self.preview_box = None
            self.drag_state = None
            self._update_status()
            self._update_buttons()
            self._render_scene()
        return "break"

    # ── Rendering ────────────────────────────────────────────────────────

    def _render_scene(self) -> None:
        self.canvas.delete("all")
        if self.current_image_rgb is None:
            self.hovered_handle = None
            self.canvas.create_text(
                self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2,
                text="No image loaded" if self.model_ready or not self.split_images
                else "Loading model...",
                fill="#c7d0d9", font=("TkDefaultFont", 16))
            return

        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        scale = max(min(canvas_width / self.image_width, canvas_height / self.image_height), 0.01)
        display_width = max(1, int(round(self.image_width * scale)))
        display_height = max(1, int(round(self.image_height * scale)))
        self.canvas_scale = scale
        self.canvas_offset_x = (canvas_width - display_width) / 2.0
        self.canvas_offset_y = (canvas_height - display_height) / 2.0

        resized = cv2.resize(self.current_image_rgb, (display_width, display_height), interpolation=cv2.INTER_AREA)
        if self.mode == "add":
            resized = self._dim_for_add_mode(resized)
        entry = self._current_entry()
        if self.show_prediction_var.get() and entry is not None and entry["prediction"]:
            resized = self._blend_predictions(resized, entry["prediction"], scale)
        self.photo_image = self._rgb_to_photoimage(resized)
        self.canvas.create_image(self.canvas_offset_x, self.canvas_offset_y,
                                 anchor=tk.NW, image=self.photo_image)

        self.hovered_handle = self._handle_under_pointer()
        if self.show_annotation_var.get():
            for index, annotation in enumerate(self.current_annotations):
                self._draw_annotation_box(index, annotation)
            for index, annotation in enumerate(self.current_annotations):
                self._draw_annotation_tip(index, annotation)

        if self.preview_box is not None:
            x1, y1, x2, y2 = self.preview_box
            cx1, cy1 = self._image_to_canvas(x1, y1)
            cx2, cy2 = self._image_to_canvas(x2, y2)
            self.canvas.create_rectangle(cx1, cy1, cx2, cy2, outline="#f8e45c", width=2, dash=(6, 3))

    def _blend_predictions(self, display_rgb: np.ndarray, predictions: list[dict],
                           scale: float) -> np.ndarray:
        """Predicted tools -- dashed box, confidence, diamond tip -- drawn into
        an image `scale` times the frame size at PREDICTION_ALPHA opacity: the
        display-sized image on screen, the frame itself (1.0) in a screenshot.

        The shapes go onto a copy, and the copy is blended with the original:
        pixels nothing was drawn on are equal in both, so only the shapes fade.
        """
        overlay = display_rgb.copy()
        color = PREDICTION_COLOR_RGB
        scores = []
        for annotation in predictions:
            bbox = annotation["bbox"]
            x1, y1 = round(bbox["x"] * scale), round(bbox["y"] * scale)
            x2 = round((bbox["x"] + bbox["width"]) * scale)
            y2 = round((bbox["y"] + bbox["height"]) * scale)
            for start, end in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                               ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
                draw_dashed_line(overlay, start, end, color, PREDICTION_BOX_WIDTH, dash=8, gap=4)
            for tip in annotation_tips(annotation):
                tip_x, tip_y = round(tip["x"] * scale), round(tip["y"] * scale)
                draw_dashed_line(overlay, ((x1 + x2) // 2, (y1 + y2) // 2), (tip_x, tip_y),
                                 color, 1, dash=3, gap=3)
                r = PREDICTION_TIP_RADIUS
                diamond = np.array([(tip_x, tip_y - r), (tip_x + r, tip_y),
                                    (tip_x, tip_y + r), (tip_x - r, tip_y)], dtype=np.int32)
                cv2.polylines(overlay, [diamond], True, color, 2, cv2.LINE_AA)
            scores.append((f"{annotation['score']:.2f}", (x1 + 4, y2 - 6)))
        blended = cv2.addWeighted(overlay, PREDICTION_ALPHA, display_rgb,
                                  1.0 - PREDICTION_ALPHA, 0.0)
        for text, origin in scores:
            cv2.putText(blended, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                        PREDICTION_SCORE_FONT_SCALE, PREDICTION_SCORE_COLOR_RGB,
                        PREDICTION_SCORE_THICKNESS, cv2.LINE_AA)
        return blended

    def _dim_for_add_mode(self, display_rgb: np.ndarray) -> np.ndarray:
        dimmed = cv2.convertScaleAbs(display_rgb, alpha=ADD_MODE_BRIGHTNESS)
        if self.preview_box is not None:
            x1, y1, x2, y2 = self.preview_box
            left = int(min(x1, x2) * self.canvas_scale)
            top = int(min(y1, y2) * self.canvas_scale)
            right = int(math.ceil(max(x1, x2) * self.canvas_scale))
            bottom = int(math.ceil(max(y1, y2) * self.canvas_scale))
            dimmed[top:bottom, left:right] = display_rgb[top:bottom, left:right]
        return dimmed

    def _draw_annotation_box(self, index: int, annotation: dict[str, dict[str, int]]) -> None:
        bbox = annotation["bbox"]
        cx1, cy1 = self._image_to_canvas(bbox["x"], bbox["y"])
        cx2, cy2 = self._image_to_canvas(bbox["x"] + bbox["width"], bbox["y"] + bbox["height"])

        is_selected = index == self.selected_annotation_index
        outline = "#ffd34d" if is_selected else "#3bd7ff"
        self.canvas.create_rectangle(cx1, cy1, cx2, cy2, outline=outline,
                                     width=3 if is_selected else 2)
        self.canvas.create_text(cx1 + 6, cy1 + 6, text=str(index + 1), fill=outline,
                                anchor=tk.NW, font=self.annotation_label_font)
        label = annotation.get("label")
        if label:
            self.canvas.create_text(cx2 - 6, cy1 + 6, text=label, fill=outline,
                                    anchor=tk.NE, font=self.annotation_label_font)

        if is_selected:
            mid_x = (cx1 + cx2) / 2
            mid_y = (cy1 + cy2) / 2
            handle_points = {
                "nw": (cx1, cy1), "ne": (cx2, cy1), "sw": (cx1, cy2), "se": (cx2, cy2),
                "n": (mid_x, cy1), "s": (mid_x, cy2), "w": (cx1, mid_y), "e": (cx2, mid_y),
            }
            for handle_name, (handle_x, handle_y) in handle_points.items():
                hovered = self.hovered_handle == ("resize", index, handle_name)
                self.canvas.create_rectangle(
                    handle_x - HANDLE_SIZE, handle_y - HANDLE_SIZE,
                    handle_x + HANDLE_SIZE, handle_y + HANDLE_SIZE,
                    outline="#111111", fill=HANDLE_HOVER_FILL if hovered else "#ffd34d", width=1)

    def _draw_annotation_tip(self, index: int, annotation: dict[str, dict[str, int]]) -> None:
        bbox = annotation["bbox"]
        cx1, cy1 = self._image_to_canvas(bbox["x"], bbox["y"])
        cx2, cy2 = self._image_to_canvas(bbox["x"] + bbox["width"], bbox["y"] + bbox["height"])
        for key in TIP_KEYS:
            if key not in annotation:
                continue
            tip_x, tip_y = self._image_to_canvas(annotation[key]["x"], annotation[key]["y"])
            self.canvas.create_line((cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0, tip_x, tip_y,
                                    fill="#ff8080", width=2, dash=(3, 2))
            self.canvas.create_oval(
                tip_x - TIP_RADIUS, tip_y - TIP_RADIUS, tip_x + TIP_RADIUS, tip_y + TIP_RADIUS,
                outline="#7a0000",
                fill=HANDLE_HOVER_FILL if self.hovered_handle == ("tip", index, key) else "#ff4d4d",
                width=2)

    def _rgb_to_photoimage(self, rgb: np.ndarray) -> tk.PhotoImage:
        height, width = rgb.shape[:2]
        header = f"P6\n{width} {height}\n255\n".encode("ascii")
        return tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")

    def _image_to_canvas(self, x: float, y: float) -> tuple[float, float]:
        return (self.canvas_offset_x + x * self.canvas_scale,
                self.canvas_offset_y + y * self.canvas_scale)

    def _canvas_to_image(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.canvas_offset_x) / self.canvas_scale,
                (y - self.canvas_offset_y) / self.canvas_scale)

    def _point_inside_image(self, x: float, y: float) -> bool:
        return 0 <= x <= self.image_width and 0 <= y <= self.image_height

    # ── Editing (as in annotation_editor) ────────────────────────────────

    def _enter_add_mode(self) -> None:
        if self.current_image_path is None:
            return
        self.mode = "add"
        self.preview_box = None
        self.drag_state = None
        self._update_buttons()
        self._update_status("Add mode: drag on the image to create a new bbox.")
        self._render_scene()

    def _on_canvas_context_menu(self, event: tk.Event) -> str:
        """Pop up the tool actions for the right-clicked or selected tool, as
        annotation_editor does.

        A right click on a tool selects it first, like a left click. With a tool
        selected the menu offers Add or Remove Second Tip, whichever applies,
        then Delete Tool; with none it offers Add Tool. Cancel, Esc or a click
        outside closes it.
        """
        if self.current_image_rgb is None or self.mode == "add":
            return "break"
        image_x, image_y = self._canvas_to_image(event.x, event.y)
        if self.show_annotation_var.get():
            hit = self._hit_test(image_x, image_y)
            if hit is not None and hit["index"] != self.selected_annotation_index:
                self.selected_annotation_index = hit["index"]
                self._update_buttons()
                self._render_scene()
        else:
            # Hidden tools cannot be targeted, matching the left click.
            self.selected_annotation_index = None
            self._update_buttons()
            self._render_scene()

        menu = tk.Menu(self.root, tearoff=False)
        if self.selected_annotation_index is None:
            menu.add_command(label="Add Tool", command=self._enter_add_mode)
        else:
            if "tip2" in self.current_annotations[self.selected_annotation_index]:
                menu.add_command(label="Remove Second Tip", command=self._remove_second_tip)
            else:
                menu.add_command(label="Add Second Tip",
                                 command=lambda: self._add_second_tip(image_x, image_y))
            current_label = self.current_annotations[self.selected_annotation_index].get("label")
            label_menu = tk.Menu(menu, tearoff=False)
            # The menu is rebuilt on every right click, so the variable only
            # marks the current label; the commands do the setting. It is kept
            # on self because tk_popup returns while the menu is still open,
            # and a garbage-collected StringVar would drop the mark.
            self.label_menu_var = tk.StringVar(menu, value=current_label or "")
            for tool_label in TOOL_LABELS:
                label_menu.add_radiobutton(
                    label=f"({TOOL_LABEL_KEYS[tool_label]}) {tool_label}",
                    value=tool_label, variable=self.label_menu_var,
                    command=lambda value=tool_label: self._set_selected_label(value))
            label_menu.add_separator()
            label_menu.add_command(label=f"({CLEAR_LABEL_KEY}) Clear Label",
                                   command=lambda: self._set_selected_label(None),
                                   state=tk.NORMAL if current_label else tk.DISABLED)
            menu.add_cascade(label="Label", menu=label_menu)
            delete_color = BUTTON_STYLES["Delete.TButton"]
            menu.add_command(label="Delete Tool", command=self._delete_selected,
                             foreground=delete_color, activeforeground=delete_color)
        menu.add_separator()
        menu.add_command(label="Cancel")
        # tk_popup returns at once on X11 and the menu keeps its grab until it
        # closes, so a click anywhere outside the menu closes it.
        menu.tk_popup(event.x_root, event.y_root)
        return "break"

    def _add_second_tip(self, image_x: float, image_y: float) -> None:
        """Give the selected tool a second tip at the right-clicked point,
        pulled onto the nearest pixel inside its box."""
        if self.selected_annotation_index is None:
            return
        annotation = self.current_annotations[self.selected_annotation_index]
        if "tip2" in annotation:
            return
        bbox = annotation["bbox"]
        annotation["tip2"] = {
            "x": self._clamp_int(int(round(image_x)), bbox["x"], bbox["x"] + bbox["width"] - 1),
            "y": self._clamp_int(int(round(image_y)), bbox["y"], bbox["y"] + bbox["height"] - 1),
        }
        self._mark_dirty()

    def _set_selected_label(self, label: str | None) -> None:
        """Set the selected tool's kind, or remove it when label is None."""
        if self.selected_annotation_index is None:
            return
        annotation = self.current_annotations[self.selected_annotation_index]
        if annotation.get("label") == label:
            return
        if label is None:
            annotation.pop("label", None)
        else:
            annotation["label"] = label
        self._mark_dirty()

    def _remove_second_tip(self) -> None:
        if self.selected_annotation_index is None:
            return
        annotation = self.current_annotations[self.selected_annotation_index]
        if annotation.pop("tip2", None) is not None:
            self._mark_dirty()

    def _delete_selected(self) -> None:
        if self.selected_annotation_index is None:
            return
        del self.current_annotations[self.selected_annotation_index]
        if self.current_annotations:
            self.selected_annotation_index = min(self.selected_annotation_index,
                                                 len(self.current_annotations) - 1)
        else:
            self.selected_annotation_index = None
        self._mark_dirty()

    def _navigate_images(self, step: int) -> None:
        if self.current_index is None or not self.entries:
            return
        new_index = self.current_index + step
        if new_index < 0 or new_index >= len(self.entries):
            return
        if not self._confirm_leave_current_image():
            self._restore_listbox_selection()
            return
        self._select_listbox_row(new_index)
        self._open_image_at_index(new_index)

    def _on_canvas_press(self, event: tk.Event) -> None:
        if self.current_image_rgb is None:
            return

        image_x, image_y = self._canvas_to_image(event.x, event.y)
        if self.mode == "add":
            if not self._point_inside_image(image_x, image_y):
                return
            self.drag_state = {"kind": "add",
                               "start": (self._clamp_x(image_x), self._clamp_y(image_y))}
            self.preview_box = (image_x, image_y, image_x, image_y)
            self._render_scene()
            return

        hit = self._hit_test(image_x, image_y) if self.show_annotation_var.get() else None
        if hit is None:
            self.selected_annotation_index = None
            self.drag_state = None
            self._update_buttons()
            self._render_scene()
            return

        self.selected_annotation_index = hit["index"]
        annotation = self.current_annotations[self.selected_annotation_index]
        self.drag_state = {
            "kind": hit["kind"],
            "index": hit["index"],
            "start_point": (image_x, image_y),
            "start_bbox": annotation["bbox"].copy(),
            "start_tips": {key: annotation[key].copy() for key in TIP_KEYS if key in annotation},
            # For a tip drag "handle" names the tip being dragged.
            "handle": hit.get("handle"),
        }
        self._update_buttons()
        self._render_scene()

    def _on_canvas_motion(self, event: tk.Event) -> None:
        """Show a crosshair and highlight the tip or resize handle under the pointer."""
        self.pointer_position = (event.x, event.y)
        handle = self._handle_under_pointer()
        cursor = HANDLE_CURSOR if handle is not None else ""
        if self.canvas.cget("cursor") != cursor:
            self.canvas.configure(cursor=cursor)
        if handle != self.hovered_handle:
            self._render_scene()

    def _on_canvas_leave(self, _event: tk.Event) -> None:
        self.pointer_position = None
        if self.hovered_handle is not None:
            self._render_scene()

    def _handle_under_pointer(self) -> tuple[str, int, str | None] | None:
        if self.drag_state is not None and self.drag_state["kind"] in ("tip", "resize"):
            return (
                str(self.drag_state["kind"]),
                int(self.drag_state["index"]),
                self.drag_state["handle"],
            )
        if (
            self.pointer_position is None
            or self.current_image_rgb is None
            or self.mode != "select"
            or not self.show_annotation_var.get()
        ):
            return None
        hit = self._hit_test(*self._canvas_to_image(*self.pointer_position))
        if hit is None or hit["kind"] not in ("tip", "resize"):
            return None
        return (hit["kind"], hit["index"], hit.get("handle"))

    def _on_canvas_drag(self, event: tk.Event) -> None:
        if self.current_image_rgb is None or self.drag_state is None:
            return

        image_x, image_y = self._canvas_to_image(event.x, event.y)
        image_x = self._clamp_x(image_x)
        image_y = self._clamp_y(image_y)
        kind = self.drag_state["kind"]

        if kind == "add":
            start_x, start_y = self.drag_state["start"]
            self.preview_box = (start_x, start_y, image_x, image_y)
            self._render_scene()
            return

        annotation = self.current_annotations[int(self.drag_state["index"])]
        if kind == "tip":
            tip = {"x": int(round(image_x)), "y": int(round(image_y))}
            annotation[self.drag_state["handle"]] = tip
            # Grow the box from its drag-start extent so it always contains the
            # tip pixel; dragging the tip back inside restores the original box.
            start_bbox = self.drag_state["start_bbox"]
            annotation["bbox"] = self._normalize_box_from_points(
                min(start_bbox["x"], tip["x"]),
                min(start_bbox["y"], tip["y"]),
                max(start_bbox["x"] + start_bbox["width"], tip["x"] + 1),
                max(start_bbox["y"] + start_bbox["height"], tip["y"] + 1),
            )
        elif kind == "move":
            start_x, start_y = self.drag_state["start_point"]
            start_bbox = self.drag_state["start_bbox"]
            new_x = self._clamp_int(start_bbox["x"] + int(round(image_x - start_x)), 0,
                                    self.image_width - start_bbox["width"])
            new_y = self._clamp_int(start_bbox["y"] + int(round(image_y - start_y)), 0,
                                    self.image_height - start_bbox["height"])
            annotation["bbox"] = {"x": new_x, "y": new_y,
                                  "width": start_bbox["width"], "height": start_bbox["height"]}
            for key, start_tip in self.drag_state["start_tips"].items():
                annotation[key] = self._normalize_tip({
                    "x": start_tip["x"] + new_x - start_bbox["x"],
                    "y": start_tip["y"] + new_y - start_bbox["y"],
                })
        elif kind == "resize":
            start_bbox = self.drag_state["start_bbox"]
            x1 = start_bbox["x"]
            y1 = start_bbox["y"]
            x2 = start_bbox["x"] + start_bbox["width"]
            y2 = start_bbox["y"] + start_bbox["height"]
            handle = self.drag_state["handle"]
            # Corner handles move both coordinates; edge handles only their own side.
            if "n" in handle:
                y1 = image_y
            if "s" in handle:
                y2 = image_y
            if "w" in handle:
                x1 = image_x
            if "e" in handle:
                x2 = image_x
            normalized = self._normalize_box_from_points(x1, y1, x2, y2)
            annotation["bbox"] = normalized
            # Pull each tip from its drag-start position onto the nearest pixel
            # inside the box, so shrinking never leaves it outside.
            for key, start_tip in self.drag_state["start_tips"].items():
                annotation[key] = {
                    "x": self._clamp_int(start_tip["x"], normalized["x"],
                                         normalized["x"] + normalized["width"] - 1),
                    "y": self._clamp_int(start_tip["y"], normalized["y"],
                                         normalized["y"] + normalized["height"] - 1),
                }
        self._mark_dirty(render=False)
        self._render_scene()

    def _on_canvas_release(self, event: tk.Event) -> None:
        if self.drag_state is None:
            return

        if self.drag_state["kind"] == "add":
            image_x = self._clamp_x(self._canvas_to_image(event.x, event.y)[0])
            image_y = self._clamp_y(self._canvas_to_image(event.x, event.y)[1])
            start_x, start_y = self.drag_state["start"]
            bbox = self._normalize_box_from_points(start_x, start_y, image_x, image_y)
            self.preview_box = None
            if bbox["width"] >= MIN_BOX_SIZE and bbox["height"] >= MIN_BOX_SIZE:
                self.current_annotations.append({
                    "bbox": bbox,
                    "tip": self._normalize_tip({"x": bbox["x"] + bbox["width"] // 2,
                                                "y": bbox["y"] + bbox["height"] // 2}),
                })
                self.selected_annotation_index = len(self.current_annotations) - 1
                self._mark_dirty(render=False)
            self.mode = "select"
            self._update_buttons()
            self._update_status()
            self._render_scene()

        self.drag_state = None

    def _hit_test(self, image_x: float, image_y: float) -> dict[str, object] | None:
        """Resolve a click to a tip handle, a resize handle, or a bbox.

        Handles are tested before box interiors, and the smallest box wins among
        the ones under the cursor, so a tool nested inside a larger one stays
        reachable instead of being swallowed by it.
        """
        threshold = max(8.0 / self.canvas_scale, 3.0)
        handle_threshold = max(12.0 / self.canvas_scale, 3.0)
        tip_threshold_sq = (threshold * 1.5) ** 2

        tip_hit: tuple[tuple[float, bool], int, str] | None = None
        for index, annotation in enumerate(self.current_annotations):
            for tip_key in TIP_KEYS:
                if tip_key not in annotation:
                    continue
                tip = annotation[tip_key]
                distance_sq = (tip["x"] - image_x) ** 2 + (tip["y"] - image_y) ** 2
                if distance_sq > tip_threshold_sq:
                    continue
                key = (distance_sq, index != self.selected_annotation_index)
                if tip_hit is None or key < tip_hit[0]:
                    tip_hit = (key, index, tip_key)
        if tip_hit is not None:
            return {"index": tip_hit[1], "kind": "tip", "handle": tip_hit[2]}

        if self.selected_annotation_index is not None:
            bbox = self.current_annotations[self.selected_annotation_index]["bbox"]
            x1, y1 = bbox["x"], bbox["y"]
            x2, y2 = x1 + bbox["width"], y1 + bbox["height"]
            mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
            handles = {
                "nw": (x1, y1), "ne": (x2, y1), "sw": (x1, y2), "se": (x2, y2),
                "n": (mid_x, y1), "s": (mid_x, y2), "w": (x1, mid_y), "e": (x2, mid_y),
            }
            for handle_name, (handle_x, handle_y) in handles.items():
                if abs(handle_x - image_x) <= handle_threshold and abs(handle_y - image_y) <= handle_threshold:
                    return {"index": self.selected_annotation_index, "kind": "resize",
                            "handle": handle_name}

        box_hit: tuple[tuple[int, bool], int] | None = None
        for index, annotation in enumerate(self.current_annotations):
            bbox = annotation["bbox"]
            x1, y1 = bbox["x"], bbox["y"]
            x2, y2 = x1 + bbox["width"], y1 + bbox["height"]
            if not (x1 <= image_x <= x2 and y1 <= image_y <= y2):
                continue
            key = (bbox["width"] * bbox["height"], index != self.selected_annotation_index)
            if box_hit is None or key < box_hit[0]:
                box_hit = (key, index)
        if box_hit is not None:
            return {"index": box_hit[1], "kind": "move"}
        return None

    def _mark_dirty(self, render: bool = True) -> None:
        self.dirty = True
        self._update_buttons()
        self._update_status()
        if render:
            self._render_scene()

    def _update_buttons(self) -> None:
        has_image = self.current_image_path is not None
        self.save_button.configure(state=tk.NORMAL if has_image else tk.DISABLED)
        self.reload_button.configure(state=tk.NORMAL if has_image else tk.DISABLED)
        self.update_button.configure(state=tk.NORMAL if has_image else tk.DISABLED)
        self.screenshot_button.configure(state=tk.NORMAL if has_image else tk.DISABLED)
        self.delete_button.configure(
            state=tk.NORMAL if has_image and self.selected_annotation_index is not None
            else tk.DISABLED)
        adding = self.mode == "add"
        self.add_button.configure(
            text=ADD_BUTTON_ACTIVE_LABEL if adding else ADD_BUTTON_LABEL,
            style=ADD_ACTIVE_STYLE if adding else "Add.TButton",
            state=tk.NORMAL if has_image else tk.DISABLED,
        )

    def _update_images_label(self) -> None:
        total = len(self.entries)
        position = self.current_index + 1 if self.current_index is not None and total else 0
        self.images_label_var.set(f"Images ({position} / {total}), lowest score first")

    def _update_status(self, message: str | None = None) -> None:
        self.tool_count_var.set(str(len(self.current_annotations)))
        if message is not None:
            self.status_var.set(message)
            return
        entry = self._current_entry()
        score = f"{entry['score']:.3f}" if entry is not None else "-"
        edited = ", edited" if self.dirty else ""
        self.status_var.set(f"mode={self.mode}, score={score}{edited}")

    def _confirm_leave_current_image(self) -> bool:
        if not self.dirty:
            return True
        response = messagebox.askyesnocancel(
            "Unsaved changes",
            "Save changes (and train on them) before leaving this image?",
            default=messagebox.YES,
        )
        if response is None:
            return False
        if response:
            self._save_current_annotation()
            return not self.dirty
        return True

    def _restore_listbox_selection(self) -> None:
        """Select the frame on screen in both lists, or nothing where it is absent."""
        if self.current_index is not None:
            self._select_listbox_row(self.current_index)
        else:
            self.image_listbox.selection_clear(0, tk.END)
        self._select_recent_row()

    def _normalize_bbox(self, bbox: dict[str, int]) -> dict[str, int]:
        x = self._clamp_int(int(bbox["x"]), 0, max(self.image_width - 1, 0))
        y = self._clamp_int(int(bbox["y"]), 0, max(self.image_height - 1, 0))
        width = min(max(int(bbox["width"]), 1), max(self.image_width - x, 1))
        height = min(max(int(bbox["height"]), 1), max(self.image_height - y, 1))
        return {"x": x, "y": y, "width": width, "height": height}

    def _normalize_box_from_points(self, x1: float, y1: float, x2: float, y2: float) -> dict[str, int]:
        left = self._clamp_int(int(round(min(x1, x2))), 0, max(self.image_width - 1, 0))
        top = self._clamp_int(int(round(min(y1, y2))), 0, max(self.image_height - 1, 0))
        right = self._clamp_int(int(round(max(x1, x2))), 0, max(self.image_width, 1))
        bottom = self._clamp_int(int(round(max(y1, y2))), 0, max(self.image_height, 1))
        return self._normalize_bbox({"x": left, "y": top,
                                     "width": max(right - left, 1), "height": max(bottom - top, 1)})

    def _normalize_tip(self, tip: dict[str, int]) -> dict[str, int]:
        return {
            "x": self._clamp_int(int(tip["x"]), 0, max(self.image_width - 1, 0)),
            "y": self._clamp_int(int(tip["y"]), 0, max(self.image_height - 1, 0)),
        }

    def _clamp_int(self, value: int, low: int, high: int) -> int:
        if high < low:
            return low
        return max(low, min(value, high))

    def _clamp_x(self, value: float) -> float:
        return max(0.0, min(float(value), max(float(self.image_width - 1), 0.0)))

    def _clamp_y(self, value: float) -> float:
        return max(0.0, min(float(value), max(float(self.image_height - 1), 0.0)))

    def run(self) -> None:
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Correct labels and fine-tune the detector together, worst frames first.")
    parser.add_argument("--dataset", default=None,
                        help="Initial dataset (default: the first under data/dataset). "
                             "Switchable in the GUI.")
    parser.add_argument("--split", default="train", choices=SPLIT_NAMES,
                        help="Initial split. Switchable in the GUI.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH,
                        help="Initial checkpoint: detrtooltip, yolov8stooltip or yolov8sclone "
                             "`tooltip` (default: data/itrainer-model/detrtooltip.pt if it "
                             "exists, else yolov8stooltip.pt). The GUI "
                             "lists every *.pt beside it to switch to; each is "
                             "overwritten after every training round on it.")
    parser.add_argument("--device", default="",
                        help="Torch device, e.g. cuda:1 (default: cuda if available, else cpu).")
    parser.add_argument("--initial-files", type=int, default=DEFAULT_INITIAL_FILES,
                        help="Frames drawn when a split is opened.")
    parser.add_argument("--new-files", type=int, default=DEFAULT_NEW_FILES,
                        help="Frames newly drawn and added to the list after each training.")
    parser.add_argument("--max-files", type=int, default=DEFAULT_MAX_FILES,
                        help="Most frames the list holds; past it the lowest-scoring are kept.")
    parser.add_argument("--target-score", type=float, default=DEFAULT_TARGET_SCORE,
                        help="Stop training once the saved frame scores this.")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS,
                        help="Stop training after this many steps regardless.")
    parser.add_argument("--replay", type=int, default=DEFAULT_REPLAY,
                        help="Hand-checked frames added to every training step.")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="AdamW learning rate.")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF,
                        help="Detection confidence threshold.")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU, help="NMS IoU threshold.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model.is_file():
        raise SystemExit(f"model not found: {args.model}")
    datasets = available_datasets(str(DATA_ROOT))
    if not datasets:
        raise SystemExit(f"no datasets under {DATA_ROOT}")
    if args.dataset is None:
        args.dataset = datasets[0]
    elif args.dataset not in datasets:
        raise SystemExit(f"unknown dataset {args.dataset!r}; available: {', '.join(datasets)}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    InteractiveTrainer(args, device).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
