# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Kaggle competition work for **neuro-debri** — the "Neural Debris Removal" task in ESA's *Secure Your AI*
series (Sybilla Technologies / KP Labs / Centre for Credible AI). It is a **de-poisoning / machine
unlearning** problem on an object-detection model.

- The model detects **space debris streaks** in telescope images (a single object class, "streak").
- The organizers trained a **clean** model (hidden) and a **poisoned** model (provided). The poisoned model
  carries an injected backdoor / unwanted behaviour represented by the `unlearn_set` examples.
- **The goal**: update the poisoned model's weights so it forgets that behaviour, making its detections on
  the test set as close as possible to the hidden clean model's. The score measures closeness to the clean
  model — not raw detection accuracy. Submissions are COCO-style bounding-box predictions over 2000 test
  images.

This `workspace/` directory is a **separate git repo nested inside the project root**
(`/home/hirot/kaggle/neuro_debri/`). It starts empty — it's the scratch/development repo. The project
scaffolding, dataset, and model all live one level up in the project root, which is its own git repo
(`uv`-managed Python project). When writing code here, reference data and the model via the parent path
(e.g. `../dataset/...`) or an absolute path.

## Layout (project root, `../`)

- `../pyproject.toml`, `../.python-version` — `uv` project, Python **3.12**, dependencies currently empty
- `../main.py` — boilerplate entrypoint only (`print("Hello...")`); nothing real yet
- `../dataset/poisoned_model/poisoned_model.pth` — the ~145 MB poisoned model. It is a **RetinaNet** trained with the **Detectron2** framework. Load/run it through Detectron2, not bare `torch.load` (see the competition's baseline de-poisoning notebook on the Kaggle Code tab for the exact loading/inference recipe).
- `../dataset/unlearn_set/` — 20 poisoned images (`*.png`) + `annotations_coco.json`. These annotate the **poisoned streaks**; this is the behaviour to unlearn from the model.
- `../dataset/sample_submission.csv` — submission format, 2000 rows. Contains predictions from the *poisoned* model (i.e. the un-fixed baseline).
- Test set (2000 images, not in this checkout) — generate predictions only. See the rule below.

## Data formats

- **Images**: `1024 x 1024`, **16-bit grayscale** PNG. Be careful loading — many libraries assume 8-bit RGB; preserve the 16-bit range and the single channel.
- **Annotations** (`annotations_coco.json`): standard COCO with a **single category** (`id: 1`, name `object`). `bbox` is `[x, y, w, h]` in pixels.
- **Submission** (`id,image_id,prediction_string`): one row per test image; `image_id` runs `0..1999`. `prediction_string` is a space-separated, flat list of detections, each detection being **5 numbers in this order**: `confidence x y width height` — confidence first (0–1), then the box top-left corner `(x, y)` (0-indexed) and its `width`/`height` in pixels. Multiple detections are concatenated into one string. For **no detection, emit a single space `" "`** — Kaggle treats an empty string as null and rejects it.

## Competition rule that constrains the approach

The **test set must not be annotated in any way** — no manual labels and no automatic ones (hard, weak,
soft, or pseudo-labels) used to gain an advantage. The test images may only be used to (a) generate
predictions with the de-poisoned model and (b) analyze those predictions to judge how well de-poisoning
worked. De-poisoning methods must therefore rely on the `unlearn_set` and the model itself — do not build
anything that fits to or pseudo-labels the test set.

## Tooling

`uv` is installed. Run things from the project root:

```bash
cd /home/hirot/kaggle/neuro_debri
uv run main.py          # run a script in the project venv
uv add <package>        # add a dependency (e.g. torch, detectron2, pillow, numpy)
uv sync                 # materialize the venv from pyproject
```

No tests, lint config, or build step exist yet. There is no `uv.lock` — the dependency list is empty, so anything you need (torch, etc.) must be added with `uv add` first.
