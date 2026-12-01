# Elevated Coastal Crowd Counting & Small Object Detection (TFG)

End-to-end computer vision pipeline for **small-object person detection and crowd counting** on elevated coastal surveillance imagery (`2452 × 2064` px) using **YOLO**, **ScaleMatch**, **overlapping tile slicing**, **CVAT human-in-the-loop auto-labeling**, and **SAHI (Slicing Aided Hyper Inference)**.

---

## 1. Problem Statement

Monitoring beach occupancy from elevated coastal cameras (Barcelona coastline, native resolution `2452 × 2064` px) poses severe small-object detection challenges:

- **Extreme scale mismatch**: Distant people occupy very small bounding boxes (median height ~20–25 px in full-frame images). Standard resizing to `640 × 640` during training or inference destroys fine spatial details and causes severe under-counting.
- **Domain gap**: Detectors pretrained on generic aerial datasets (e.g., VisDrone) struggle with oblique coastal viewpoints, sand/water backgrounds, sun glare, and dense beach crowds.
- **Annotation bottleneck**: Manually labeling hundreds of tiny people per `2452 × 2064` frame is slow and error-prone without tiling and model-assisted pre-labeling.

---

## 2. Pipeline Architecture

The repository implements four core stages designed to bridge the scale and domain gaps:

1. **ScaleMatch Domain Adaptation (`src/preprocessing/scale_match.py`, `src/preprocessing/prepare_scalematch_splits.py`)**
   - Computes the target median person height in pixels from audited Barcelona coastal ground-truth labels (`2452 × 2064`).
   - Rescales source **TinyPerson** images (clamped to `[0.35x, 1.0x]` to preserve legibility) so that source person sizes match the coastal camera scale distribution.
   - Combines ScaleMatch TinyPerson patches with oversampled (`10x`) Barcelona coastal training tiles while reserving the validation split exclusively for unseen Barcelona coastal tiles.

2. **Overlapping `640 × 640` Slicing (`src/preprocessing/slice_tinyperson.py`, `src/preprocessing/scale_match.py`)**
   - Slices high-resolution images into **`640 × 640` tiles with 40% overlap** (`stride = 384` px) so training patch geometry matches inference-time slicing.
   - Remaps YOLO annotations into local tile coordinates and filters clipped edge fragments.

3. **CVAT Human-in-the-Loop Auto-Labeling Loop (`src/preprocessing/cvat_autolabel_sahi.py`, `src/preprocessing/split_tiles.py`, `src/preprocessing/merge_tiles.py`)**
   - Filters sharp, well-exposed unseen frames and runs **YOLO + SAHI** (`640 × 640`, 40% overlap) to generate initial person predictions.
   - Splits full-resolution frames into non-overlapping review grids (`4 × 2` or `7 × 2`) and exports **COCO 1.0** ZIP archives for efficient manual verification in **CVAT**.
   - Reconstructs full-frame YOLO `.txt` labels from CVAT tile exports and applies **Non-Maximum Suppression (NMS, IoU = 0.45)** across tile seams to eliminate duplicate boxes.

4. **SAHI Sliced Inference & Evaluation (`src/evaluation/evaluate_sahi_models.py`)**
   - Runs sliced inference (`640 × 640`, 40% overlap) on unseen coastal validation images and evaluates both crowd-counting accuracy (**MAE**, **RMSE**) and object detection metrics (**Precision**, **Recall**, **F1-Score**).

---

## 3. Experimental Results

### Comparative Crowd-Counting Benchmark (SAHI Inference)

Fine-tuning with **ScaleMatch** and overlapping `640 × 640` slicing (`train_1`) dramatically reduces crowd-counting error compared to VisDrone-pretrained baselines:

| Model | Training Strategy | MAE (persons/image) ↓ | Relative Improvement vs. `yolov8_visdrone` |
| :--- | :--- | :---: | :---: |
| **`train_1`** | **YOLO26m + ScaleMatch + 640×640 Slicing (Fine-tuned)** | **15.00** | **−87.9% error** |
| `yolo26_visdrone` | YOLO26 pretrained on VisDrone | 95.00 | −23.2% error |
| `yolov8_visdrone` | YOLOv8 baseline pretrained on VisDrone | 123.75 | Baseline |

### `train_1` Training & Validation Summary (`results/train_1/`)

- **Configuration** (`results/train_1/args.yaml`): `imgsz=640`, `batch=64`, `epochs=8`, `optimizer=AdamW`, `cos_lr=True`, `freeze=18`.
- **Best tile-level validation metrics** (`results/train_1/results.csv`, Epoch 7):
  - **mAP@50**: `0.657`
  - **mAP@50-95**: `0.310`
  - **Precision**: `0.656`
  - **Recall**: `0.616`
- Additional high-confidence (`conf=0.60`) evaluation logs on dense validation scenes are stored in [`results/metricas_mae_rmse.csv`](results/metricas_mae_rmse.csv), and full training curves (`BoxPR_curve.png`, `BoxF1_curve.png`, `confusion_matrix.png`, `results.png`) are available in [`results/train_1/`](results/train_1/).

---

## 4. Repository Structure

```text
├── configs/
│   ├── tinyperson.yaml                   # TinyPerson YOLO dataset configuration
│   └── tinyperson_sliced.yaml            # 640x640 sliced TinyPerson YOLO configuration
├── src/
│   ├── preprocessing/
│   │   ├── split_tiles.py                # Split full-res images & YOLO labels into 7x2 CVAT COCO tiles
│   │   ├── merge_tiles.py                # Reconstruct full-res YOLO labels from CVAT tiles with NMS
│   │   ├── slice_tinyperson.py           # Slice TinyPerson into overlapping 640x640 patches
│   │   ├── scale_match.py                # ScaleMatch rescaling + 640x640 overlapping slicing
│   │   ├── prepare_scalematch_splits.py  # Build combined ScaleMatch + BCN train/val splits
│   │   └── cvat_autolabel_sahi.py        # SAHI pre-labeling & COCO export for CVAT review loop
│   └── evaluation/
│       └── evaluate_sahi_models.py       # Multi-model SAHI evaluation (MAE, RMSE, Precision, Recall, F1)
├── results/
│   ├── metricas_mae_rmse.csv             # Consolidated evaluation metrics table
│   └── train_1/                          # Training curves, args.yaml, results.csv (weights/ local only)
├── datasets/                             # Local datasets directory (git-ignored, tracked via .gitkeep)
├── weights/                              # Local pretrained weights (git-ignored, tracked via .gitkeep)
│   ├── yolov8_visdrone.pt                # Local only
│   └── yolo26_visdrone.pt                # Local only
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. Setup & Usage

1. **Install dependencies**:
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure local paths**:
   All environment-specific absolute paths inside `src/` are marked with `# TODO: update path`. Update them to point to your local `datasets/` and `weights/` directories before running the scripts.

3. **Run evaluation**:
   ```bash
   python src/evaluation/evaluate_sahi_models.py
   ```
