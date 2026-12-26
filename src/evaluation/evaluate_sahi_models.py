"""Benchmark YOLO models on unseen coastal test images using SAHI sliced inference (640x640, 40% overlap).
Computes crowd-counting metrics (MAE, RMSE) and detection metrics (Precision, Recall, F1) against YOLO ground truth.
Saves annotated visual comparisons and exports consolidated per-model results to a CSV file.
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

# Carpetes de TEST
TEST_IMG_DIR = os.path.join(TEST_DATASET_DIR, "images", "test")
TEST_LBL_DIR = os.path.join(TEST_DATASET_DIR, "labels", "test")

# Carpeta de sortida per a la comparativa de totes les proporcions
OUTPUT_DIR = os.path.join(ROOT_DIR, "FOTOS_COMPARAR_TEST_PROPS")
os.makedirs(OUTPUT_DIR, exist_ok=True)
CSV_OUT_PATH = os.path.join(OUTPUT_DIR, "metricas_mae_rmse_test_props.csv")


def find_weights(run_dir, fallback_names=()):
  """Busca best.pt a l'arrel, weights/, o dins d'una subcarpeta del run."""
  run_path = Path(run_dir)
  candidates = [
      run_path / "weights" / "best.pt",
      run_path / "best.pt",
  ]
  for fname in fallback_names:
    candidates.extend([run_path / fname, run_path / "weights" / fname])
  for p in candidates:
    if p.exists():
      return str(p)

  if run_path.exists():
    matches = sorted(run_path.rglob("best*.pt"))
    if matches:
      return str(matches[0])

  return str(candidates[0])


# Models a avaluar (referències + iter39 + totes les proporcions 0.0, 0.2, 0.35, 0.5, 1.0)
MODELS = {
    "VisDrone26": os.path.join(ROOT_DIR, "weights_yolo26_visdrone", "best.pt"),
    "VisDronev8": os.path.join(ROOT_DIR, "weights_baseline", "best.pt"),
    "tunned_iter39": os.path.join(ROOT_DIR, "best_tunned_scalematch.pt"),
    "bcn_prop00": find_weights(
        os.path.join(ROOT_DIR, "resultats_bcn_prop00"),
        ("best_prop00.pt",),
    ),
    "bcn_prop02": find_weights(
        os.path.join(ROOT_DIR, "resultats_bcn_prop02"),
        ("best_prop02.pt",),
    ),
    "bcn_prop035": find_weights(
        os.path.join(ROOT_DIR, "resultats_bcn_prop035"),
        ("best_prop035.pt",),
    ),
    "bcn_prop05": find_weights(
        os.path.join(ROOT_DIR, "resultats_bcn_prop05"),
        ("best_prop05.pt",),
    ),
    "bcn_prop1": find_weights(
        os.path.join(ROOT_DIR, "resultats_bcn_prop1"),
        ("best_prop1.pt",),
    ),
    "bcn_prop035_v2": find_weights(
        os.path.join(ROOT_DIR, "resultats_bcn_prop035_v2"),
        (
            os.path.join("weights", "best.pt"),
            os.path.join("yolo26m_bcn_prop035_v2_ep40_freeze18", "weights", "best.pt"),
        ),
    ),
}

# Paràmetres SAHI i avaluació
CONF_THRESH = 0.3
SLICE_H = 640
SLICE_W = 640
OVERLAP = 0.4
IOU_MATCH_THRESH = 0.30
# ================================================


def load_ground_truth(gt_path, img_w, img_h):
  boxes = []
  if not os.path.exists(gt_path):
    print(f"[!] Arxiu Ground Truth no trobat: {gt_path}")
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
  return np.array(boxes) if boxes else np.empty((0, 4))


def calculate_iou(boxA, boxB):
  xA = max(boxA[0], boxB[0])
  yA = max(boxA[1], boxB[1])
  xB = min(boxA[2], boxB[2])
  yB = min(boxA[3], boxB[3])

  interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
  boxAArea = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
  boxBArea = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])

  return interArea / float(boxAArea + boxBArea - interArea + 1e-6)


def evaluate_predictions(pred_boxes, gt_boxes, iou_thresh=0.30):
  if len(gt_boxes) == 0:
    return 0, len(pred_boxes), 0
  if len(pred_boxes) == 0:
    return 0, 0, len(gt_boxes)

  matched_gt = set()

  for p_box in pred_boxes:
    best_iou = 0.0
    best_gt_idx = -1
    for idx, g_box in enumerate(gt_boxes):
      iou = calculate_iou(p_box, g_box)
      if iou > best_iou:
        best_iou = iou
        best_gt_idx = idx

    if best_iou >= iou_thresh and best_gt_idx not in matched_gt:
      matched_gt.add(best_gt_idx)

  tp = len(matched_gt)
  fp = len(pred_boxes) - tp
  fn = len(gt_boxes) - tp

  return tp, fp, fn


def draw_and_save_image(base_img, boxes, model_name, img_filename):
  annotated = base_img.copy()
  for box in boxes:
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 1)
    center_bottom_x = int((x1 + x2) / 2)
    cv2.circle(
        annotated, (center_bottom_x, y2), radius=2, color=(0, 255, 0), thickness=-1
    )

  out_path = os.path.join(OUTPUT_DIR, f"{model_name}_{img_filename}")
  cv2.imwrite(out_path, annotated)


def main():
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  print(f"Dispositiu SAHI: {device} | Confiança: {CONF_THRESH}")

  if not os.path.exists(TEST_IMG_DIR):
    print(f"[!] No existeix la carpeta d'imatges de test: {TEST_IMG_DIR}")
    return
  if not os.path.exists(TEST_LBL_DIR):
    print(f"[!] No existeix la carpeta d'etiquetes de test: {TEST_LBL_DIR}")
    return

  test_images = sorted([
      f
      for f in os.listdir(TEST_IMG_DIR)
      if f.lower().endswith((".png", ".jpg", ".jpeg"))
  ])
  if not test_images:
    print(f"No hi ha imatges a {TEST_IMG_DIR}")
    return

  print(f"Avaluant sobre {len(test_images)} imatges de TEST...\n")

  loaded_models = {}
  for name, weights_path in MODELS.items():
    if os.path.exists(weights_path):
      try:
        loaded_models[name] = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=weights_path,
            confidence_threshold=CONF_THRESH,
            device=device,
        )
      except Exception:
        loaded_models[name] = AutoDetectionModel.from_pretrained(
            model_type="yolov8",
            model_path=weights_path,
            confidence_threshold=CONF_THRESH,
            device=device,
        )
      print(f"[OK] Carregat {name}: {weights_path}")
    else:
      print(f"[!] Pesos no trobats per a {name}: {weights_path}")

  if not loaded_models:
    print("[!] Cap model carregat. Revisa les rutes de MODELS.")
    return

  print()

  stats = {
      name: {
          "abs_errors": [],
          "sq_errors": [],
          "tp": 0,
          "fp": 0,
          "fn": 0,
          "times": [],
      }
      for name in loaded_models
  }

  for img_filename in test_images:
    img_path = os.path.join(TEST_IMG_DIR, img_filename)
    gt_path = os.path.join(
        TEST_LBL_DIR, os.path.splitext(img_filename)[0] + ".txt"
    )

    img = cv2.imread(img_path)
    if img is None:
      print(f"[!] No s'ha pogut llegir la imatge: {img_path}")
      continue
    h_img, w_img = img.shape[:2]

    gt_boxes = load_ground_truth(gt_path, w_img, h_img)
    total_gt = len(gt_boxes)
    draw_and_save_image(img, gt_boxes, "GroundTruth", img_filename)

    print(f"Imatge: {img_filename} | Persones Reals (GT): {total_gt}")

    for name, det_model in loaded_models.items():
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
          postprocess_match_threshold=0.5,
          verbose=0,
      )
      elapsed = time.time() - t0

      pred_boxes = []
      for obj in result.object_prediction_list:
        if obj.category.id in [0, 1] or obj.category.name.lower() in [
            "person",
            "pedestrian",
            "people",
        ]:
          bbox = obj.bbox
          pred_boxes.append([bbox.minx, bbox.miny, bbox.maxx, bbox.maxy])

      pred_boxes = np.array(pred_boxes) if pred_boxes else np.empty((0, 4))
      n_preds = len(pred_boxes)

      abs_err = abs(n_preds - total_gt)
      sq_err = (n_preds - total_gt) ** 2

      tp, fp, fn = evaluate_predictions(
          pred_boxes, gt_boxes, iou_thresh=IOU_MATCH_THRESH
      )

      stats[name]["abs_errors"].append(abs_err)
      stats[name]["sq_errors"].append(sq_err)
      stats[name]["tp"] += tp
      stats[name]["fp"] += fp
      stats[name]["fn"] += fn
      stats[name]["times"].append(elapsed)

      draw_and_save_image(img, pred_boxes, name, img_filename)
      print(
          f"  -> {name:<18}: Detectades={n_preds:<4} (Error={abs_err:<3}) |"
          f" TP={tp:<3} FP={fp:<3} FN={fn:<3} | {elapsed:.2f}s"
      )
    print("-" * 75)

  print(
      f"\n{'Model':<18} | {'MAE':<7} | {'RMSE':<7} | {'Precision':<9} |"
      f" {'Recall':<7} | {'F1-Score':<8} | {'Total FP':<8} | {'s/img':<6}"
  )
  print("=" * 92)

  csv_rows = []
  summary_list = []

  for name, s in stats.items():
    mae = np.mean(s["abs_errors"])
    rmse = np.sqrt(np.mean(s["sq_errors"]))
    prec = s["tp"] / (s["tp"] + s["fp"]) if (s["tp"] + s["fp"]) > 0 else 0.0
    rec = s["tp"] / (s["tp"] + s["fn"]) if (s["tp"] + s["fn"]) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    avg_time = np.mean(s["times"])

    print(
        f"{name:<18} | {mae:<7.2f} | {rmse:<7.2f} | {prec:<9.3f} |"
        f" {rec:<7.3f} | {f1:<8.3f} | {s['fp']:<8} | {avg_time:<6.2f}"
    )

    row = {
        "Model": name,
        "Num_Images": len(test_images),
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "Precision": round(float(prec), 4),
        "Recall": round(float(rec), 4),
        "F1_Score": round(float(f1), 4),
        "Total_TP": s["tp"],
        "Total_FP": s["fp"],
        "Total_FN": s["fn"],
        "Avg_Time_s": round(float(avg_time), 2),
    }
    csv_rows.append(row)
    summary_list.append(row)

  if csv_rows:
    with open(CSV_OUT_PATH, "w", newline="", encoding="utf-8") as f:
      writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
      writer.writeheader()
      writer.writerows(csv_rows)

    best_mae = min(summary_list, key=lambda x: x["MAE"])
    best_rmse = min(summary_list, key=lambda x: x["RMSE"])
    best_f1 = max(summary_list, key=lambda x: x["F1_Score"])

    print("=" * 92)
    print(
        f"-> Menor error mitjà de recompte (MAE):  {best_mae['Model']} (MAE:"
        f" {best_mae['MAE']:.2f} persones)"
    )
    print(
        f"-> Menor penalització errors (RMSE):    {best_rmse['Model']} (RMSE:"
        f" {best_rmse['RMSE']:.2f} persones)"
    )
    print(
        f"-> Millor equilibri detecció (F1):      {best_f1['Model']} (F1:"
        f" {best_f1['F1_Score']:.3f})"
    )
    print(f"-> Taula CSV guardada a: {CSV_OUT_PATH}\n")


if __name__ == "__main__":
  main()