"""Split full-resolution coastal images and YOLO labels into a non-overlapping tile grid (7x2).
Maps absolute bounding boxes onto each tile and filters out tiny clipped fragments.
Exports the tiled dataset as COCO 1.0 JSON/ZIP for manual annotation review in CVAT."""

import os
import json
import shutil
import zipfile
import cv2
import numpy as np

# ================= RUTES =================
LABELS_DIR = r"C:\Users\nilmo\Downloads\job_4683124_annotations_2026_11_18_13_13_21_ultralytics yolo detection 1.0\labels\train"  # TODO: update path
IMAGES_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\fotos\iteration1\images"  # TODO: update path
OUT_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\Annotations\to-anotate"  # TODO: update path
# Graella exacta: 7 columnes x 2 files = 14 trossos per foto (sense solapament)
COLS = 7
ROWS = 2
# =========================================

def main():
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    tiles_dir = os.path.join(OUT_DIR, "tiles_images")
    os.makedirs(tiles_dir, exist_ok=True)

    txt_files = sorted([f for f in os.listdir(LABELS_DIR) if f.endswith(".txt")])
    if not txt_files:
        print(f"[!] No s'han trobat fitxers .txt a: {LABELS_DIR}")
        return

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "person", "supercategory": "none"}]
    }
    img_id, ann_id = 1, 1
    processades = 0

    for txt_name in txt_files:
        base_name = os.path.splitext(txt_name)[0]

        # Busquem la imatge corresponent a iteration1\images
        img_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            candidat = os.path.join(IMAGES_DIR, base_name + ext)
            if os.path.exists(candidat):
                img_path = candidat
                break

        if not img_path:
            print(f"[!] No s'ha trobat la imatge per a {base_name} a {IMAGES_DIR}")
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue
        h_img, w_img = img.shape[:2]

        # Llegim les teves caixes YOLO actuals i les passem a píxels absoluts
        gt_boxes = []
        txt_path = os.path.join(LABELS_DIR, txt_name)
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    _, xc, yc, nw, nh = map(float, parts[:5])
                    bw, bh = nw * w_img, nh * h_img
                    bx1 = (xc * w_img) - (bw / 2.0)
                    by1 = (yc * h_img) - (bh / 2.0)
                    gt_boxes.append([bx1, by1, bx1 + bw, by1 + bh])

        # Divisió exacta en 7x2 sense repetir ni un píxel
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

                coco["images"].append({
                    "id": img_id,
                    "file_name": tile_fname,
                    "width": tw,
                    "height": th
                })

                # Retallem i guardem les caixes que cauen dins d'aquest tros
                for bx1, by1, bx2, by2 in gt_boxes:
                    ix1, iy1 = max(bx1, x1), max(by1, y1)
                    ix2, iy2 = min(bx2, x2), min(by2, y2)
                    if (ix2 - ix1) > 3 and (iy2 - iy1) > 3:
                        coco["annotations"].append({
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": 1,
                            "bbox": [
                                round(ix1 - x1, 2),
                                round(iy1 - y1, 2),
                                round(ix2 - ix1, 2),
                                round(iy2 - iy1, 2)
                            ],
                            "area": round((ix2 - ix1) * (iy2 - iy1), 2),
                            "iscrowd": 0
                        })
                        ann_id += 1

                img_id += 1

        processades += 1
        print(f"  [OK] {base_name} ({len(gt_boxes)} caixes) -> {COLS * ROWS} trossos")

    # Guardem el JSON i el ZIP COCO 1.0 per a CVAT
    json_path = os.path.join(OUT_DIR, "instances_default.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)

    zip_coco = os.path.join(OUT_DIR, "cvat_revisio_10fotos_coco.zip")
    with zipfile.ZipFile(zip_coco, "w") as zf:
        zf.write(json_path, arcname="instances_default.json")

    print(f"\n[LLEST] {processades} fotos tallades en {img_id - 1} trossos a: {tiles_dir}")
    print(f"[LLEST] ZIP COCO per a CVAT: {zip_coco}")

if __name__ == "__main__":
    main()