"""Select unseen sharp coastal images and pre-label them using YOLO + SAHI sliced inference (640x640, 40% overlap).
Splits each image into non-overlapping tiles (4x2) and projects predicted person boxes onto each tile.
Exports tiles and pre-annotations as a COCO 1.0 ZIP archive ready for human-in-the-loop correction in CVAT."""

import os
import json
import random
import shutil
import zipfile
import cv2
import numpy as np
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

# ================= CONFIGURACIÓ =================
DIRS_ORIGEN = [
    r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\fotos\iteration1\images",  # TODO: update path
    r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\fotos"  # TODO: update path
]

MODEL_PATH = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\best_tunned_scalematch.pt"  # TODO: update path
OUT_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\fotos\lot3_11fotos_sense_repetir"  # TODO: update path

# Les 14 imatges úniques que ja tens fetes (el codi les normalitza sense extensió perquè no es coli cap)
JA_FETES_RAW = [
    "BCN220260212160000110ssd06",
    "BCN220260702162000096ssd01",
    "BCN220260731122000111ssd01",
    "BCN220260805122000111ssd01",
    "BCN220260201090000153ssd06.png",
    "BCN220260204140000105ssd06.png",
    "BCN220260205160000110ssd06.png",
    "BCN220260207104000110ssd06.png",
    "BCN220260407114000111ssd06.png",
    "BCN220260703072000104ssd01.png",
    "BCN220260708140000102ssd06.png",
    "BCN220260711050000104ssd06.png",
    "BCN220260731154000111ssd01.png",
    "BCN220260404134000101ssd01.png",
]
JA_FETES_BASE = {os.path.splitext(x)[0] for x in JA_FETES_RAW}

# Graella sense cap solapament ni repetició:
# 4 columnes x 2 files = 8 trossos iguals de 613x1028 px per foto (o canvia a COLS=7, ROWS=1 si vols 7 tires)
COLS, ROWS = 4, 2
NUM_C01 = 6
NUM_C06 = 5
CONF_THRESH = 0.30
# ================================================

def imatge_es_nitida(img):
    """Descarta captures de nit o cremades per reflexos solars."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brillantor = np.mean(gray)
    if brillantor < 60 or brillantor > 190 or np.mean(gray > 245) > 0.10:
        return False
    return True

def main():
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    tiles_dir = os.path.join(OUT_DIR, "tiles_images")
    os.makedirs(tiles_dir, exist_ok=True)

    # 1. Recollir candidates noves (excloent les 14 ja fetes)
    candidates = {}
    for d in DIRS_ORIGEN:
        if os.path.exists(d):
            for f in os.listdir(d):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    base = os.path.splitext(f)[0]
                    if base not in JA_FETES_BASE and base not in candidates:
                        candidates[base] = os.path.join(d, f)

    random.seed(2026)
    c01_pool = [b for b in candidates if "ssd01" in b]
    c06_pool = [b for b in candidates if "ssd06" in b]
    random.shuffle(c01_pool)
    random.shuffle(c06_pool)

    # 2. Seleccionar 6 de c01 i 5 de c06 nítides
    triades_01 = []
    for b in c01_pool:
        img = cv2.imread(candidates[b])
        if img is not None and imatge_es_nitida(img):
            triades_01.append(b)
            if len(triades_01) == NUM_C01:
                break

    triades_06 = []
    for b in c06_pool:
        img = cv2.imread(candidates[b])
        if img is not None and imatge_es_nitida(img):
            triades_06.append(b)
            if len(triades_06) == NUM_C06:
                break

    seleccionades = triades_01 + triades_06
    print(f"Seleccionades {len(seleccionades)} fotos noves ({len(triades_01)} c01 + {len(triades_06)} c06):")
    for b in seleccionades:
        print(f"  - {os.path.basename(candidates[b])}")

    # 3. Pre-etiquetar amb YOLO26m + SAHI (40% overlap per a màxima precisió)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    det_model = AutoDetectionModel.from_pretrained(
        model_type='yolov8', model_path=MODEL_PATH, confidence_threshold=CONF_THRESH, device=device
    )

    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "person", "supercategory": "none"}]}
    img_id, ann_id = 1, 1

    for base_name in seleccionades:
        img_path = candidates[base_name]
        img = cv2.imread(img_path)
        h_img, w_img = img.shape[:2]

        result = get_sliced_prediction(
            img_path, det_model, slice_height=640, slice_width=640,
            overlap_height_ratio=0.40, overlap_width_ratio=0.40, verbose=0
        )
        pred_boxes = [[o.bbox.minx, o.bbox.miny, o.bbox.maxx, o.bbox.maxy] for o in result.object_prediction_list if o.category.id == 0]

        # 4. Divisió exacta en trossos iguals sense repetir cap píxel
        x_edges = np.linspace(0, w_img, COLS + 1, dtype=int)
        y_edges = np.linspace(0, h_img, ROWS + 1, dtype=int)

        for r in range(ROWS):
            for c in range(COLS):
                x1, x2 = int(x_edges[c]), int(x_edges[c + 1])
                y1, y2 = int(y_edges[r]), int(y_edges[r + 1])
                tw, th = x2 - x1, y2 - y1

                tile = img[y1:y2, x1:x2]
                tile_fname = f"{base_name}_r{r}_c{c}_x{x1}_y{y1}_w{tw}_h{th}.png"
                cv2.imwrite(os.path.join(tiles_dir, tile_fname), tile)

                coco["images"].append({"id": img_id, "file_name": tile_fname, "width": tw, "height": th})

                for bx1, by1, bx2, by2 in pred_boxes:
                    ix1, iy1 = max(bx1, x1), max(by1, y1)
                    ix2, iy2 = min(bx2, x2), min(by2, y2)
                    if (ix2 - ix1) > 4 and (iy2 - iy1) > 4:
                        coco["annotations"].append({
                            "id": ann_id, "image_id": img_id, "category_id": 1,
                            "bbox": [round(ix1 - x1, 2), round(iy1 - y1, 2), round(ix2 - ix1, 2), round(iy2 - iy1, 2)],
                            "area": round((ix2 - ix1) * (iy2 - iy1), 2), "iscrowd": 0
                        })
                        ann_id += 1
                img_id += 1

    json_path = os.path.join(OUT_DIR, "instances_default.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)

    zip_coco = os.path.join(OUT_DIR, "cvat_lot3_11fotos_coco.zip")
    with zipfile.ZipFile(zip_coco, "w") as zf:
        zf.write(json_path, arcname="instances_default.json")

    print(f"\n[OK] {img_id - 1} tessel·les sense repetició creades a: {tiles_dir}")
    print(f"[OK] ZIP COCO 1.0 llest a: {zip_coco}")

if __name__ == "__main__":
    main()