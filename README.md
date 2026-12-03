# Document Scanner: Corner Detection + Document Enhancement

Turn a smartphone photo of a document into a flat, clean, readable scan.

```
 phone photo ──► [Task 2] corner detection ──► perspective warp ──► [Task 1] enhancement U-Net ──► clean scan
```

* **Task 2 – Corner detection.** Finds the 4 document corners in a photo.
  Two approaches are implemented, each with and without dropout:
  * **A** – CNN encoder + fully-connected head that regresses the 8 corner coordinates directly.
  * **B** – U-Net that predicts 4 Gaussian heatmaps, decoded with a soft-argmax.
* **Task 1 – Document enhancement.** A U-Net that removes shadows, blur, noise and colour cast
  from the rectified (flattened) document, with and without dropout at the bottleneck.

All models are trained on **synthetic data**: clean scans are warped onto background photos and
degraded (resolution loss, colour cast, shadows, blur, noise, JPEG), so no manual labelling is
needed for training. A small set of real, hand-annotated photos is used only for evaluation.

---

## 1. Setup

Python 3.10+ is required.

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

[Tesseract OCR](https://github.com/tesseract-ocr/tesseract) must be installed separately.
It is only needed for the OCR comparison (`compare_dropout_ocr_local.py`).

## 2. Project layout

```
src/
  degrade.py, synth_dataset.py, dataset.py     synthetic data generation
  model_enhance.py, losses.py                  Task 1 model + loss (L1 + SSIM + gradient)
  model_corners_regress.py                     Task 2, approach A
  model_corners_heatmap.py                     Task 2, approach B
  train_enhance.py, evaluate_enhance.py        Task 1 train / PSNR+SSIM evaluation
  train_corners.py, evaluate_corners.py        Task 2 train / evaluation
  real_annotations.py                          parser for the Roboflow COCO export
  infer_corners.py, infer_enhance.py           run a single stage on images
  compare_dropout_ocr_local.py                 OCR readability comparison
  evaluate_triplets_local.py                   raw | AI | CamScanner side-by-side images
  piplines/local_infer.py                      end-to-end: photo -> corners -> crop -> enhanced
notebooks/                                     the Colab notebooks used to train the models
models/                                        trained checkpoints (.pt), see section 6
data/
  scans/               clean document scans (training targets)
  backgrounds/         background photos (desks, tables, ...)
  real_photos/         real smartphone photos used for evaluation
  annotations/         _annotations.coco.json (Roboflow export of the real photos' corners)
  reference_scans/     CamScanner results, for comparison
  TA_Images/           NEW, unseen photos used for the live demo
  TA_Outputs/          results the pipeline produced for TA_Images
outputs/               training outputs (checkpoints, curves, histories)
```

## 3. Data you need to provide

| Folder | Content |
|---|---|
| `data/scans/` | clean, flat scans of documents (this project used 50: 40 train / 5 val / 5 test, split by file) |
| `data/backgrounds/` | background photos (this project used 10) |
| `data/real_photos/` + `data/annotations/_annotations.coco.json` | *(evaluation only)* real photos and their 4-corner polygons, exported from Roboflow in COCO format |
| `data/reference_scans/` | *(optional)* CamScanner outputs, same file names as the real photos |

Training needs only `scans/` and `backgrounds/`.

## 4. Training

All commands are run from the `src/` folder. Checkpoints are written to `../outputs/`.

### Task 1 – enhancement model

```bash
cd src

# baseline (no dropout)
python train_enhance.py --scans-dir ../data/scans --backgrounds-dir ../data/backgrounds \
    --out-dir ../outputs --rectified-size 512 --batch-size 8 --depth 4 \
    --epochs 20 --samples-per-epoch 600 --patience 10 --lr 0.0001

# with dropout at the bottleneck: same command plus --use-dropout
```

> The checkpoint is always saved as `outputs/enhance_best.pt` and is **overwritten by the next run**.
> Rename it right after training, e.g. `enhance_best_nodropout.pt`.

Evaluate PSNR / SSIM on training, validation and test splits:

```bash
python evaluate_enhance.py --model-path ../outputs/enhance_best_nodropout.pt --rectified-size 512
```

### Task 2 – corner detection models

```bash
cd src

# A (baseline)      -> ../outputs/corners_a_v4_best.pt
python train_corners.py --approach A --tag v4 --out-dir ../outputs \
    --epochs 20 --patience 8 --samples-per-epoch 500 --val-test-size 100 --train-eval-size 100

# A + dropout       -> ../outputs/corners_a_dropout_v4_best.pt
python train_corners.py --approach A --use-dropout --tag v4 --out-dir ../outputs \
    --epochs 30 --patience 10 --samples-per-epoch 500 --val-test-size 100 --train-eval-size 100 \
    --spatial-dropout-p 0.05 --fc-dropout-p 0.1

# B (baseline)      -> ../outputs/corners_b_v4_best.pt
python train_corners.py --approach B --tag v4 --out-dir ../outputs \
    --epochs 20 --patience 8 --samples-per-epoch 500 --val-test-size 100 --train-eval-size 100

# B + dropout       -> ../outputs/corners_b_dropout_v4_best.pt
python train_corners.py --approach B --use-dropout --tag v4 --out-dir ../outputs \
    --epochs 30 --patience 10 --samples-per-epoch 500 --val-test-size 100 --train-eval-size 100
```

`train_corners.py` also logs a frozen train-subset error every epoch so over/underfitting is visible,
and supports `--resume-from <checkpoint>` to continue an interrupted run.

Evaluate (synthetic splits + the annotated real photos):

```bash
python evaluate_corners.py --approach A --tag v4 --ckpt ../outputs/corners_a_dropout_v4_best.pt \
    --out-dir ../outputs/eval_a_dropout
```

### Training on Google Colab

The `notebooks/` folder contains the exact Colab runs used for the models in this repo
(mount Drive → unpack the project → train → evaluate → copy checkpoints to Drive).
Training is slow on CPU, so use a GPU runtime.

| Notebook | Trains |
|---|---|
| `01_task1_enhance_baseline_nodropout.ipynb` | enhancement baseline (no dropout) |
| `02_task1_enhance_dropout_run1.ipynb` | enhancement with dropout, first run |
| `03_task1_enhance_dropout_run2_ocr.ipynb` | enhancement with dropout, second run + OCR evaluation |
| `04_task2_corners_A_baseline.ipynb` | corner detector A (no dropout) |
| `05_task2_corners_A_dropout_B_baseline.ipynb` | corner detector A + dropout, and B (no dropout) |
| `06_task2_corners_B_dropout_comparison.ipynb` | corner detector B + dropout, and the final comparison table |

## 5. Using the trained models on your own images

Put your photos in a folder (for example `data/TA_Images/`) and run the full pipeline:

```bash
python src/piplines/local_infer.py \
    --corner-model models/corners_a_dropout_v4_best.pt \
    --enhance-model models/enhance_best_nodropout.pt \
    --images-dir data/TA_Images \
    --out-dir data/TA_Outputs
```

For each photo the pipeline writes three images into a sub-folder named after the two models used:

| Folder | Content |
|---|---|
| `1_Corners_Visualized/` | the photo with the predicted document outline |
| `2_Rectified_Crops/` | the document warped flat (1024 x 1024 by default, `--infer-size`) |
| `3_Enhanced_Final/` | the enhanced, cleaned result |

Model settings (architecture, dropout, input size) are read from the checkpoints, so any of the
trained corner models can be swapped in with `--corner-model`.

Individual stages:

```bash
cd src
python infer_corners.py --model ../models/corners_b_dropout_v4_best.pt \
    --images-dir ../data/real_photos --out-dir ../outputs/corners_inference
python infer_enhance.py --model-path ../models/enhance_best_nodropout.pt   # uses the ground-truth corners from the annotations
```

### The `TA_Images` / `TA_Outputs` demo folders

`data/TA_Images/` holds new photos the models never saw during training or evaluation. They were
used to show the full pipeline on unseen inputs, and the results are in `data/TA_Outputs/`.
To reproduce the demo with your own photos, put them in `TA_Images/` and run the command above.

## 6. Trained models

Checkpoints go in `models/`. They are 10–91 MB each, so download them from
**<YOUR-RELEASE-OR-DRIVE-LINK>** instead of expecting them in the git history.

| File | Task | Notes |
|---|---|---|
| `corners_a_v4_best.pt` | corners | approach A, no dropout |
| `corners_a_dropout_v4_best.pt` | corners | approach A + dropout (used in the demo pipeline) |
| `corners_b_v4_best.pt` | corners | approach B (heatmap), no dropout |
| `corners_b_dropout_v4_best.pt` | corners | approach B + dropout |
| `enhance_best_nodropout.pt` | enhancement | baseline (used in the demo pipeline) |
| `enhance_dropout_best.pt` | enhancement | dropout, first run |
| `enhance_dropout_p005.pt` | enhancement | dropout, second run |

## 7. Results

### Document enhancement (synthetic test set, `evaluate_enhance.py`)

| | PSNR (dB) | SSIM |
|---|---|---|
| Do-nothing baseline (raw rectified input) | 10.50 | 0.685 |
| Model, training split | 20.39 | 0.886 |
| Model, validation split | 20.07 | 0.849 |
| Model, test split | 20.14 | 0.856 |

### Corner detection (mean corner error in px at 384 x 384 on the synthetic test set)

| Model | Test error (px) | Real-photo error (px, full resolution) |
|---|---|---|
| A (no dropout) | 15.46 | 121.95 |
| A + dropout | 14.94 | 107.63 |
| B (no dropout) | 6.49 | 205.23 |
| B + dropout | 4.33 | 289.30 |

### OCR readability on the 15 real photos (Tesseract)

| Document state | Avg. words found | Avg. confidence |
|---|---|---|
| Raw rectified photo | 80.1 | 43.5 % |
| Enhanced (baseline model) | 154.4 | 40.0 % |
| Enhanced (dropout model) | 139.5 | 42.2 % |
| CamScanner reference | 144.7 | 47.7 % |

Enhancement roughly doubles the number of words OCR can read, at a similar level to CamScanner,
though per-word confidence does not improve.

## 8. Known limitations

* **Small dataset.** Only 50 scans exist (40 / 5 / 5), so the validation and test numbers rest on
  5 documents each.
* **Synthetic-to-real gap in corner detection.** Heatmap models (B) are far more precise on synthetic
  data but have the largest error on real photos. The synthetic degradations do not yet cover
  everything real photos contain (lens distortion, clutter, lighting).
  Approach A + dropout is used in the demo because it is the most robust on real photos.
* **Square output.** Documents are warped to a square (`--infer-size` x `--infer-size`), so the
  original aspect ratio is not preserved.
* **Dropout comparison is not a pure ablation.** The dropout runs also used a longer training
  budget, and in the corner models weight decay is enabled only together with dropout.

## 9. Pipeline overview

1. `synth_dataset.py` / `degrade.py` warp a clean scan onto a random background and degrade it, producing
   (corner labels, degraded rectified input, clean target) triplets on the fly.
2. Task 2 predicts the 4 corners; `sort_corners_clockwise` puts them in TL, TR, BR, BL order.
3. `cv2.getPerspectiveTransform` warps the quad to a flat square.
4. Task 1 enhances the flat image. Loss: `L1 + SSIM + 2 x Sobel-gradient` to keep text sharp.