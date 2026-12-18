"""Select 6 unseen sharp coastal images (3 c01 + 3 c06) across diverse months and hours,
pre-label them using YOLO + SAHI sliced inference (640x640, 40% overlap),
split into non-overlapping 4x2 tiles, and export a COCO 1.0 ZIP for CVAT."""

import os
import re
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
    r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\fotos",
    r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\fotos\iteration1\images",
]

# Carpetes de .txt ja etiquetats (es llegeixen automàticament per no repetir cap foto)
DIRS_LABELS_FETES = [
    r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\labels",
    r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\labels_nou",
]

MODEL_PATH = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\best_tunned_scalematch.pt"
OUT_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\fotos\lot4_6fotos_sense_repetir"

COLS, ROWS = 4, 2
NUM_C01 = 3
NUM_C06 = 3
CONF_THRESH = 0.30
SEED = 2026
# ================================================

def obtenir_ja_fetes(dirs_labels):
    """Llegeix tots els .txt existents a les carpetes de labels."""
    fetes = set()
    for d in dirs_labels:
        if os.path.exists(d):
            for f in os.listdir(d):
                if f.endswith(".txt"):
                    fetes.add(os.path.splitext(f)[0])
    return fetes

def parsejar_data_hora(base_name):
    """Extreu (mes, hora, franja) d'un nom tipus BCN220260704110000081ssd06."""
    m = re.search(r"BCN2\d{4}(\d{2})\d{2}(\d{2})", base_name)
    if not m:
        return None, None, "desconeguda"
    mes = int(m.group(1))
    hora = int(m.group(2))
    if 6 <= hora <= 10:
        franja = "mati"
    elif 11 <= hora <= 14:
        franja = "migdia"
    elif 15 <= hora <= 19:
        franja = "tarda"
    else:
        franja = "altre"
    return mes, hora, franja

def imatge_es_nitida(img):
    """Descarta captures de nit o cremades per reflexos solars."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brillantor = np.mean(gray)
    if brillantor < 60 or brillantor > 190 or np.mean(gray > 245) > 0.10:
        return False
    return True

def seleccionar_diverses(pool, candidates, n_objectiu):
    """Selecciona n_objectiu imatges nítides prioritzant mesos i franges horàries diferents."""
    random.shuffle(pool)
    triades = []
    mesos_usats = set()
    franges_usades = set()

    # Passada 1: mes nou I franja horària nova (mati / migdia / tarda)
    for b in pool:
        if len(triades) == n_objectiu:
            break
        mes, hora, franja = parsejar_data_hora(b)
        if franja == "altre" or mes in mesos_usats or franja in franges_usades:
            continue
        img = cv2.imread(candidates[b])
        if img is not None and imatge_es_nitida(img):
            triades.append(b)
            mesos_usats.add(mes)
            franges_usades.add(franja)

    # Passada 2 (fallback): almenys mes nou o franja nova
    if len(triades) < n_objectiu:
        for b in pool:
            if len(triades) == n_objectiu:
                break
            if b in triades:
                continue
            mes, hora, franja = parsejar_data_hora(b)
            if mes in mesos_usats and franja in franges_usades:
                continue
            img = cv2.imread(candidates[b])
            if img is not None and imatge_es_nitida(img):
                triades.append(b)
                mesos_usats.add(mes)
                franges_usades.add(franja)

    # Passada 3 (fallback final): qualsevol imatge nítida restant
    if len(triades) < n_objectiu:
        for b in pool:
            if len(triades) == n_objectiu:
                break
            if b in triades:
                continue
            img = cv2.imread(candidates[b])
            if img is not None and imatge_es_nitida(img):
                triades.append(b)

    return triades

def main():
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    tiles_dir = os.path.join(OUT_DIR, "tiles_images")
    os.makedirs(tiles_dir, exist_ok=True)

    # 1. Llegir automàticament les fotos ja etiquetades
    ja_fetes = obtenir_ja_fetes(DIRS_LABELS_FETES)
    print(f"Trobades {len(ja_fetes)} fotos ja etiquetades (s'exclouran automàticament).")

    # 2. Recollir candidates noves
    candidates = {}
    for d in DIRS_ORIGEN:
        if os.path.exists(d):
            for f in os.listdir(d):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    base = os.path.splitext(f)[0]
                    if base not in ja_fetes and base not in candidates:
                        candidates[base] = os.path.join(d, f)

    random.seed(SEED)
    c01_pool = [b for b in candidates if "ssd01" in b]
    c06_pool = [b for b in candidates if "ssd06" in b]

    # 3. Seleccionar 3 de c01 i 3 de c06 amb diversitat d'època i hora
    triades_01 = seleccionar_diverses(c01_pool, candidates, NUM_C01)
    triades_06 = seleccionar_diverses(c06_pool, candidates, NUM_C06)
    seleccionades = triades_01 + triades_06

    print(f"\nSeleccionades {len(seleccionades)} fotos noves ({len(triades_01)} c01 + {len(triades_06)} c06):")
    for b in seleccionades:
        mes, hora, franja = parsejar_data_hora(b)
        print(f"  - {os.path.basename(candidates[b])}  (mes={mes:02d}, hora={hora:02d}h [{franja}])")

    # 4. Pre-etiquetar amb YOLO + SAHI (40% overlap)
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
        pred_boxes = [
            [o.bbox.minx, o.bbox.miny, o.bbox.maxx, o.bbox.maxy]
            for o in result.object_prediction_list if o.category.id == 0
        ]

        # 5. Divisió exacta en 4x2 sense solapament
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

    zip_coco = os.path.join(OUT_DIR, "cvat_lot4_6fotos_coco.zip")
    with zipfile.ZipFile(zip_coco, "w") as zf:
        zf.write(json_path, arcname="instances_default.json")

    print(f"\n[OK] {img_id - 1} tessel·les creades a: {tiles_dir}")
    print(f"[OK] ZIP COCO 1.0 llest a: {zip_coco}")

if __name__ == "__main__":
    main()