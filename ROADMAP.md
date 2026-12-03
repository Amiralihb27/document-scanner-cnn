# Document Scanner Project — Roadmap

Course: Fundamentals of Computer Vision (B. Nasihatkon), Spring 2026
Project: CNN-based document scanning — enhancement network + corner detector (+ bonus end-to-end pipeline)

This file is meant to be **self-contained**: paste it into a new chat with any AI
assistant (or give it to a teammate) along with the `docscanner/` codebase and
it should be enough to know exactly what's done and what's next.

---

## 0. Project structure

```
docscanner/
├── ROADMAP.md                 <- this file
├── requirements.txt
├── data/
│   ├── scans/                 <- clean, flat, high-res scans (provided by course staff)
│   ├── backgrounds/            <- desk/table/carpet photos, for synthetic compositing
│   ├── real_photos/            <- YOUR 10-15 smartphone photos + reference scans
│   └── annotations/            <- Roboflow keypoint export (COCO JSON) for real_photos
├── src/
│   ├── degrade.py              <- [DONE] Section 4: all photometric/geometric degradations
│   ├── synth_dataset.py        <- [DONE] Section 1.3: synthetic pair generator + free labels
│   ├── test_pipeline.py        <- [DONE] smoke test with dummy images, verifies alignment
│   ├── dataset.py              <- [DONE] Section 2: PyTorch Dataset, frozen val/test, split-by-scan
│   ├── test_dataset.py         <- [DONE] smoke test: no split leakage, frozen val/test, fresh train
│   ├── losses.py                <- [DONE] Section 3.2: L1 + SSIM + Sobel-gradient combined loss
│   ├── model_enhance.py        <- [DONE] Section 3.1: from-scratch U-Net (4-level, skip connections)
│   ├── test_model.py            <- [DONE] shape/gradient-flow smoke test (run locally with torch)
│   ├── train_enhance.py        <- [DONE] Section 3.2: training loop + loss-curve plot + checkpointing
│   ├── evaluate_enhance.py     <- [TODO] Section 3.3: PSNR/SSIM table + baseline
│   ├── real_annotations.py     <- [DONE] Section 2.2: Roboflow COCO-polygon parser +
│   │                              automatic corner-order canonicalization + visual check
│   ├── infer_enhance.py        <- [TODO] Section 3.4: inference pipeline (rectified photo -> clean)
│   ├── model_corners_regress.py<- [TODO] Section 5, Approach A: direct coordinate regression
│   ├── model_corners_heatmap.py<- [TODO] Section 5, Approach B: heatmap regression
│   ├── train_corners.py        <- [TODO] Section 5: training loop for both approaches
│   ├── evaluate_corners.py     <- [TODO] Section 5: mean corner error + success rate, A vs B
│   ├── infer_corners.py        <- [TODO] Section 5.1: inference pipeline (raw photo -> 4 corners)
│   └── pipeline_e2e.py         <- [TODO] Section 7 (bonus): corners -> warp -> enhancement, chained
├── notebooks/                  <- Colab notebooks for actual GPU training (recommended by the PDF)
└── outputs/                    <- checkpoints, plots, qualitative result images
```

---

## 1. Status checklist (update this as you go)

- [x] Repo structure created
- [x] `degrade.py` — perspective-corner sampler, resolution loss, color cast,
      illumination/shadows, blur+noise, JPEG re-encode (all OpenCV-only, no
      third-party aug libs, per the assignment's implementation note)
- [x] `synth_dataset.py` — composites scan onto background, records the 4
      corners as free labels, applies photometric degradation to the input
      only, and inverts the *exact* homography to build an aligned
      (rectified degraded input, clean target) pair
- [x] Verified alignment numerically (edge-overlap score ≈0.99 on a dummy
      sample) and visually (3-panel debug image) — this satisfies Section
      4.4's verification step, but **re-run this check once you plug in real
      scans/backgrounds**, not just the dummy placeholders
- [x] Collect 10–15 real smartphone photos + reference scans (Section 1.1)
- [x] Label corners of the real photos in Roboflow (Section 1.2) — used the
      **polygon tool** (per TA correction, not keypoint mode), 14 photos
- [x] `real_annotations.py` — parses the Roboflow COCO-polygon export and
      **automatically canonicalizes corner order** (2 of the 14 photos —
      `12.jpg`, `14.jpg` — started their point list from a different corner
      than the other 12; fixed programmatically rather than re-labeling).
      Verified against the actual export: all 14 now parse into a consistent
      TL/TR/BR/BL convention. **Still need to run `visualize_all()` against
      the real images to eyeball-confirm this** — do this next.
- [ ] Share Roboflow project link with TAs (Section 2.1)
- [x] `dataset.py`: PyTorch `Dataset` wrapping the synthetic generator
      on-the-fly, frozen/seeded val & test buckets, split-by-source-scan,
      fixed-size corner_input for batching (Section 2.2–2.3). Verified with
      `test_dataset.py`: no scan overlap across splits, val/test are frozen,
      train is fresh every call. Real-photo Dataset still TODO once you have
      Roboflow annotations exported.
- [x] `losses.py` — L1 + SSIM (from-scratch, Gaussian-window) + Sobel-gradient
      loss, combined with tunable weights (Section 3.2)
- [x] `model_enhance.py` — from-scratch 4-level U-Net-style encoder-decoder
      with skip connections, BatchNorm (not Dropout, per Section 3.1's rule
      for this first version), Sigmoid output. Channel arithmetic hand-verified;
      run `test_model.py` locally (needs torch) to confirm forward/backward pass.
- [x] `train_enhance.py` — training loop, Adam optimizer, per-epoch
      train/val loss logging + plot, checkpoints best model by val loss
      (Section 3.2). Synthetic test bucket stays untouched, as required.
      Added `tqdm` progress bars (per-batch + running loss) after the first
      local run gave no feedback for minutes at a time.
- [x] `notebooks/train_enhance_colab.ipynb` — Colab GPU training notebook
      (upload zip or mount Drive, install requirements, run smoke tests,
      then the real training run, download results back). Use this for any
      real (non-smoke-test) training run — CPU is impractically slow for
      this architecture.
- [x] **Performance fix:** synthetic sample generation was taking 17-56s each
      (not a GPU issue — CPU-side degradation running at full phone-camera
      resolution on background photos, especially the illumination-gradient
      Gaussian blur scaling with image size). Fixed by capping loaded
      scan/background images to 1000px on the long side in `dataset.py`
      (`MAX_WORKING_DIM`), and capping blur kernel sizes defensively in
      `degrade.py` regardless of caller. Benchmarked: 56.4s -> 0.4-0.5s per
      sample.
- [x] **Bugfix:** `EnhancementLoss` (specifically its Sobel-gradient buffers)
      wasn't moved to the GPU device, causing a CUDA device-mismatch crash
      on first backward pass. Fixed in both `train_enhance.py` and
      `test_model.py` (`.to(device)` on the loss module), plus made
      `GradientLoss._sobel_mag` itself robust to device mismatches as a
      second line of defense.
- [ ] `evaluate_enhance.py`: PSNR/SSIM table (train/val/test + do-nothing
      baseline) (Section 3.3) — **next step**
- [ ] `infer_enhance.py` (Section 3.4)
- [ ] `model_corners_regress.py` (Approach A) and `model_corners_heatmap.py`
      (Approach B), `train_corners.py`, `evaluate_corners.py` (Section 5)
- [ ] `infer_corners.py` (Section 5.1)
- [ ] Add Dropout to all models, retrain, compare synthetic-val vs
      real-photo generalization gap (Section 6)
- [ ] Real-photo qualitative + OCR evaluation vs commercial scanner app
      (Section 3.3 real-photo part)
- [ ] Bonus: `pipeline_e2e.py` chaining corner detector → warp → enhancement,
      evaluated with GT corners vs predicted corners (Section 7)
- [ ] Optional bonus: end-to-end differentiable fine-tuning with kornia
- [ ] Final report: architecture diagrams, loss curves, PSNR/SSIM table,
      regression-vs-heatmap comparison, dropout ablation, OCR readability
      numbers, discussion of limitations (curled pages, extreme shadows,
      synthetic-to-real gap)

---

## 2. Phase-by-phase plan

### Phase 1 — Data (Section 1)
1. Get the clean scan collection from the course staff.
2. Collect 10–15 diverse real smartphone photos of documents you own (vary
   lighting, angle, distance, background, camera shake, document type) +
   a reference scan for each from a commercial app (CamScanner/Adobe
   Scan/phone scanner). **Reference scans are only for evaluation — never
   train on them, and never run the synthetic degradation pipeline on real
   photos, since they're already degraded by reality.**
3. Label the 4 corners of each real photo in Roboflow, keypoint mode,
   consistent order: TL, TR, BR, BL. Export as COCO-keypoint JSON.
4. Gather/download a handful of background images (desk, table, carpet,
   cluttered surfaces) for the synthetic compositor — a dozen or so is
   plenty since degradations are randomized every call.

### Phase 2 — Preprocessing (Section 2)
1. Parse the Roboflow export with `pycocotools` or plain `json` into a
   `(4, 2)` array per real photo.
2. Wrap `synth_dataset.generate_synthetic_sample()` in a PyTorch `Dataset`
   whose `__getitem__` calls it fresh each time (infinite synthetic data).
3. Resize everything to a fixed size (e.g. 256×256 or 512×512), remembering
   to scale corner coordinates by the same factor, then normalize pixels to
   [0,1] and corners to [0,1] (divide by width/height).
4. Split by **source scan** (not by generated sample) 80/10/10, and freeze
   val/test with a fixed seed so every epoch scores on identical images.
5. Real photos form a 4th, fixed evaluation bucket, used in full.

### Phase 3 — Task 1: Enhancement network (Section 3)
1. Design an encoder-decoder (U-Net-style) from scratch: Conv2D +
   MaxPooling2D encoder, UpSampling2D/transposed-conv decoder, skip
   connections, ReLU. No pretrained weights, no dropout yet.
2. Loss: plain MSE will blur text — combine L1 + (MS-)SSIM + a gradient/Sobel
   edge loss instead.
3. Train with a train/val split, plot loss curves per epoch.
4. Evaluate PSNR/SSIM on train/val/test synthetic buckets + a "do-nothing"
   baseline (metrics of the degraded input itself) — your model needs to
   clearly beat that baseline.
5. Build `infer_enhance.py`: preprocess → predict → resize back to original
   res → convert to 8-bit → visualize.
6. On real photos (no ground truth available): rectify with your annotated
   corners, run the model, and compare qualitatively + via OCR confidence/
   character-error-rate against the commercial reference scan.

### Phase 4 — Task 2: Corner detection (Section 5)
1. **Approach A (direct regression):** CNN encoder + FC head → 8 numbers
   (normalized corner coords), L1/L2 loss.
2. **Approach B (heatmap regression):** reuse the encoder-decoder from Phase
   3 to predict 4 Gaussian-blob heatmaps, one per corner; extract with
   argmax or soft-argmax at inference.
3. Compare both on synthetic test set (exact labels) and real Roboflow-
   labeled photos using mean corner localization error (pixels) and a
   success-rate threshold metric. Write down your prediction beforehand
   about which will generalize better, then check it against the numbers.
4. Build `infer_corners.py`: preprocess → predict → rescale to original
   resolution → overlay on raw photo.

### Phase 5 — Regularization (Section 6)
1. Add Dropout to both corner-detector approaches (FC layers for Approach A;
   experiment with placement for Approach B) and to the enhancement network.
2. Retrain, and specifically check whether the **synthetic-val vs
   real-photo-test gap shrinks** — that's the metric that matters here, not
   just raw synthetic-test numbers.

### Phase 6 — Bonus: end-to-end scanner (Section 7)
1. Chain: raw photo → corner detector → homography (from predicted corners)
   → warp → rectified crop → enhancement network → clean output.
2. Watch out for corner-order flips (wrong TL/TR/BR/BL order silently
   rotates/mirrors the page) — this is exactly why consistent labeling in
   Phase 1 mattered.
3. Evaluate the full chain on real photos twice: once using your annotated
   (ground-truth) corners, once using predicted corners. The gap between the
   two tells you how much corner error costs downstream.
4. Optional stretch: use `kornia`'s differentiable warp to fine-tune the
   whole pipeline end-to-end with the enhancement loss, and see if the
   corner detector improves when trained for what the pipeline actually needs.

### Phase 7 — Write-up
Assemble: architecture diagrams, degradation pipeline visualization (Section
4.4), loss curves, PSNR/SSIM table (with baseline), regression-vs-heatmap
comparison with failure cases, dropout ablation, real-photo qualitative
triplets + OCR readability numbers vs the commercial app, and a discussion of
limitations (curled/folded pages, extreme shadows, the synthetic-to-real gap).

---

## 3. Key gotchas already discovered while building Phase 1

- **Corner order matters everywhere.** TL, TR, BR, BL must be consistent
  between Roboflow labels and the synthetic generator's output, or the
  homography (and hence rectification) silently flips/rotates.
- **Never degrade the clean target.** Photometric degradations
  (color/shadow/blur/noise/JPEG) apply to the input only; the target is a
  plain resize of the original scan.
- **Invert the exact homography, not an approximation.** `synth_dataset.py`
  builds `H_bg_to_rectified = S @ inv(H)` where `H` is the very same matrix
  used to paste the scan onto the background — this is what gives
  pixel-perfect alignment (verified at ≈0.99 edge-overlap in the smoke test).
- **Split by source scan, not by generated sample**, or you'll leak the same
  document across train/val/test.
- **Freeze val/test generation** with a seeded RNG (or cache to disk) since
  the generator is stochastic and otherwise your validation curve just
  measures which random degradations it got that epoch.

---

## 4. How to hand this off to a new chat

Paste this file plus a note like:
> "I'm working through this document-scanning CV project. `degrade.py` and
> `synth_dataset.py` in `src/` are done and verified (see ROADMAP.md Section
> 1). Help me build `dataset.py` next" (or whichever the next unchecked box is).

Attach the relevant `src/*.py` files so the new assistant can see the actual
code rather than re-deriving it.
