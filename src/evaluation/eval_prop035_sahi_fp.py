"""Alternative SAHI evaluation script focused on bcn_prop035.
Exports:
- Annotated images showing ONLY False Positives (unmatched predictions vs GT)
- Optional cropped FP patches for fast visual auditing
- Per-image and summary CSV metrics
"""

import csv
import os
from pathlib import Path
import time
import cv2
import numpy as np
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import torch

# ================= CONFIGURACIÓ =================
ROOT_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training"
TEST_DATASET_DIR = (
    r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\labeled_dataset"
)

TEST_IMG_DIR = os.path.join(TEST_DATASET_DIR, "images", "test")
TEST_LBL_DIR = os.path.join(TEST_DATASET_DIR, "labels", "test")

FP_BOX_THICKNESS = 1  # 1 px per tapar el mínim possible el que hi ha dins

OUTPUT_DIR = os.path.join(ROOT_DIR, "EVAL_PROP035_FP")
FP_IMG_DIR = os.path.join(OUTPUT_DIR, "fotos_fp")
FP_CROPS_DIR = os.path.join(OUTPUT_DIR, "crops_fp")
os.makedirs(FP_IMG_DIR, exist_ok=True)
os.makedirs(FP_CROPS_DIR, exist_ok=True)

CSV_PER_IMAGE = os.path.join(OUTPUT_DIR, "prop035_per_image.csv")
CSV_SUMMARY = os.path.join(OUTPUT_DIR, "prop035_summary.csv")

MODEL_NAME = "bcn_prop035"
PROP035_RUN_DIR = Path(ROOT_DIR) / "resultats_bcn_prop035"

# Paràmetres SAHI i avaluació
CONF_THRESH = 0.303
SLICE_H = 640
SLICE_W = 640
OVERLAP = 0.40
IOU_MATCH_THRESH = 0.30
NMS_MATCH_THRESH = 0.50

# Retalls de FP per inspeccionar ràpidament
SAVE_FP_CROPS = True
MAX_CROPS_PER_IMAGE = 150
CROP_PAD = 12
# ================================================


def find_prop035_weights(run_dir: Path) -> str:
  candidates = [
      run_dir / "yolo26m_bcn_prop035_ep40_freeze18" / "weights" / "best.pt",
      run_dir / "weights" / "best.pt",
      run_dir / "best.pt",
      run_dir / "best_prop035.pt",
  ]
  for p in candidates:
    if p.exists():
      return str(p)
  if run_dir.exists():
    matches = sorted(run_dir.rglob("best*.pt"))
    if matches:
      return str(matches[0])
  return str(candidates[0])


def load_ground_truth(gt_path, img_w, img_h):
  boxes = []
  if not os.path.exists(gt_path):
    print(f"[!] Ground Truth no trobat: {gt_path}")
    return np.empty((0, 4))

  with open(gt_path, "r", encoding="utf-8") as f:
    for line in f:
      parts = line.strip().split()
      if len(parts) >= 5:
        _, xc, yc, nw, nh = map(float, parts[:5])
        x1 = (xc - nw / 2.0) * img_w
        y1 = (yc - nh / 2.0) * img_h
        x2 = (xc + nw / 2.0) * img_w
        y2 = (yc + nh / 2.0) * img_h
        boxes.append([x1, y1, x2, y2])
  return np.array(boxes, dtype=np.float32) if boxes else np.empty((0, 4))


def calculate_iou(boxA, boxB):
  xA = max(boxA[0], boxB[0])
  yA = max(boxA[1], boxB[1])
  xB = min(boxA[2], boxB[2])
  yB = min(boxA[3], boxB[3])

  inter = max(0.0, xB - xA) * max(0.0, yB - yA)
  areaA = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
  areaB = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
  return inter / float(areaA + areaB - inter + 1e-6)


def match_predictions(pred_boxes, pred_scores, gt_boxes, iou_thresh=0.30):
  """Matching voraç ordenat per score descendent; retorna TP, FP, FN i índexs FP."""
  if len(pred_boxes) == 0:
    return 0, 0, len(gt_boxes), []
  if len(gt_boxes) == 0:
    return 0, len(pred_boxes), 0, list(range(len(pred_boxes)))

  order = np.argsort(-np.array(pred_scores))
  matched_gt = set()
  fp_indices = []

  for idx_p in order:
    p_box = pred_boxes[idx_p]
    best_iou = 0.0
    best_gt_idx = -1
    for idx_g, g_box in enumerate(gt_boxes):
      if idx_g in matched_gt:
        continue
      iou = calculate_iou(p_box, g_box)
      if iou > best_iou:
        best_iou = iou
        best_gt_idx = idx_g

    if best_iou >= iou_thresh and best_gt_idx != -1:
      matched_gt.add(best_gt_idx)
    else:
      fp_indices.append(int(idx_p))

  tp = len(matched_gt)
  fp = len(fp_indices)
  fn = len(gt_boxes) - tp
  return tp, fp, fn, fp_indices

def save_fp_outputs(img, pred_boxes, pred_scores, fp_indices, img_filename):
  annotated = img.copy()
  h_img, w_img = img.shape[:2]
  stem = Path(img_filename).stem

  img_crops_dir = os.path.join(FP_CROPS_DIR, stem)
  if SAVE_FP_CROPS and fp_indices:
    os.makedirs(img_crops_dir, exist_ok=True)

  for rank, idx in enumerate(fp_indices):
    x1, y1, x2, y2 = map(int, pred_boxes[idx])
    score = pred_scores[idx]

    x1c = max(0, min(w_img - 1, x1))
    y1c = max(0, min(h_img - 1, y1))
    x2c = max(0, min(w_img - 1, x2))
    y2c = max(0, min(h_img - 1, y2))

    # Només rectangle fi (sense rodona central)
    cv2.rectangle(
        annotated, (x1c, y1c), (x2c, y2c), (255, 0, 255), FP_BOX_THICKNESS
    )

    if SAVE_FP_CROPS and rank < MAX_CROPS_PER_IMAGE:
      px1 = max(0, x1c - CROP_PAD)
      py1 = max(0, y1c - CROP_PAD)
      px2 = min(w_img, x2c + CROP_PAD)
      py2 = min(h_img, y2c + CROP_PAD)
      crop = img[py1:py2, px1:px2]
      if crop.size > 0:
        crop_name = f"fp_{rank:03d}_s{score:.2f}_x{x1c}_y{y1c}.jpg"
        cv2.imwrite(os.path.join(img_crops_dir, crop_name), crop)

  out_img_path = os.path.join(FP_IMG_DIR, f"FP_{MODEL_NAME}_{img_filename}")
  cv2.imwrite(out_img_path, annotated)

def main():
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  weights_path = find_prop035_weights(PROP035_RUN_DIR)

  if not os.path.exists(weights_path):
    print(f"[!] No s'han trobat els pesos de {MODEL_NAME}: {weights_path}")
    return

  test_images = sorted([
      f
      for f in os.listdir(TEST_IMG_DIR)
      if f.lower().endswith((".png", ".jpg", ".jpeg"))
  ])
  if not test_images:
    print(f"[!] No hi ha imatges a {TEST_IMG_DIR}")
    return

  print(f"Model: {MODEL_NAME} | Pesos: {weights_path}")
  print(f"Dispositiu: {device} | conf={CONF_THRESH} | IoU match={IOU_MATCH_THRESH}\n")

  try:
    det_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=weights_path,
        confidence_threshold=CONF_THRESH,
        device=device,
    )
  except Exception:
    det_model = AutoDetectionModel.from_pretrained(
        model_type="yolov8",
        model_path=weights_path,
        confidence_threshold=CONF_THRESH,
        device=device,
    )

  per_image_rows = []
  abs_errors, sq_errors, times = [], [], []
  total_tp = total_fp = total_fn = 0

  for img_filename in test_images:
    img_path = os.path.join(TEST_IMG_DIR, img_filename)
    gt_path = os.path.join(TEST_LBL_DIR, Path(img_filename).stem + ".txt")

    img = cv2.imread(img_path)
    if img is None:
      print(f"[!] No s'ha pogut llegir: {img_path}")
      continue

    h_img, w_img = img.shape[:2]
    gt_boxes = load_ground_truth(gt_path, w_img, h_img)
    total_gt = len(gt_boxes)

    t0 = time.time()
    result = get_sliced_prediction(
        img_path,
        det_model,
        slice_height=SLICE_H,
        slice_width=SLICE_W,
        overlap_height_ratio=OVERLAP,
        overlap_width_ratio=OVERLAP,
        postprocess_type="NMS",
        postprocess_match_metric="IOS",
        postprocess_match_threshold=NMS_MATCH_THRESH,
        verbose=0,
    )
    elapsed = time.time() - t0

    pred_boxes, pred_scores = [], []
    for obj in result.object_prediction_list:
      if obj.category.id in [0, 1] or obj.category.name.lower() in [
          "person",
          "pedestrian",
          "people",
      ]:
        b = obj.bbox
        pred_boxes.append([b.minx, b.miny, b.maxx, b.maxy])
        pred_scores.append(float(obj.score.value))

    pred_boxes = (
        np.array(pred_boxes, dtype=np.float32) if pred_boxes else np.empty((0, 4))
    )
    n_preds = len(pred_boxes)

    tp, fp, fn, fp_indices = match_predictions(
        pred_boxes, pred_scores, gt_boxes, iou_thresh=IOU_MATCH_THRESH
    )
    save_fp_outputs(img, pred_boxes, pred_scores, fp_indices, img_filename)

    abs_err = abs(n_preds - total_gt)
    sq_err = (n_preds - total_gt) ** 2

    abs_errors.append(abs_err)
    sq_errors.append(sq_err)
    times.append(elapsed)
    total_tp += tp
    total_fp += fp
    total_fn += fn

    prec_i = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_i = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_i = (2 * prec_i * rec_i) / (prec_i + rec_i) if (prec_i + rec_i) > 0 else 0.0

    per_image_rows.append({
        "image": img_filename,
        "gt": total_gt,
        "preds": n_preds,
        "abs_error": abs_err,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec_i, 4),
        "recall": round(rec_i, 4),
        "f1": round(f1_i, 4),
        "time_s": round(elapsed, 2),
    })

    print(
        f"{img_filename}: GT={total_gt} | Pred={n_preds} | Err={abs_err} | "
        f"TP={tp} FP={fp} FN={fn} | {elapsed:.2f}s"
    )

  if not per_image_rows:
    return

  mae = float(np.mean(abs_errors))
  rmse = float(np.sqrt(np.mean(sq_errors)))
  precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
  recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
  f1 = (
      (2 * precision * recall) / (precision + recall)
      if (precision + recall) > 0
      else 0.0
  )
  avg_time = float(np.mean(times))

  with open(CSV_PER_IMAGE, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=per_image_rows[0].keys())
    w.writeheader()
    w.writerows(per_image_rows)

  summary_row = [{
      "model": MODEL_NAME,
      "conf_thresh": CONF_THRESH,
      "iou_match_thresh": IOU_MATCH_THRESH,
      "num_images": len(per_image_rows),
      "mae": round(mae, 2),
      "rmse": round(rmse, 2),
      "precision": round(precision, 4),
      "recall": round(recall, 4),
      "f1": round(f1, 4),
      "total_tp": total_tp,
      "total_fp": total_fp,
      "total_fn": total_fn,
      "avg_time_s": round(avg_time, 2),
  }]
  with open(CSV_SUMMARY, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=summary_row[0].keys())
    w.writeheader()
    w.writerows(summary_row)

  print("\n--- RESUM ---")
  print(
      f"MAE={mae:.2f} | RMSE={rmse:.2f} | P={precision:.3f} | R={recall:.3f} | "
      f"F1={f1:.3f} | FP={total_fp} | {avg_time:.2f}s/img"
  )
  print(f"Fotos FP:   {FP_IMG_DIR}")
  print(f"Crops FP:   {FP_CROPS_DIR}")
  print(f"CSV imatge: {CSV_PER_IMAGE}")
  print(f"CSV resum:  {CSV_SUMMARY}")


if __name__ == "__main__":
  main()