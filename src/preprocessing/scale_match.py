"""Apply ScaleMatch domain adaptation from TinyPerson to elevated Barcelona coastal imagery (2452x2064).
Rescales TinyPerson images so median person height matches the target coastal ground-truth scale.
Slices the rescaled images into 640x640 tiles with 40% overlap and saves positive YOLO annotations."""

import os
import glob
import cv2
import numpy as np

# ================= RUTES DEL TEU ENTORN =================
# 1. Els teus labels auditats de Barcelona (per calcular l'escala objectiu)
MY_LABELS_DIR = r"C:\Users\nilmo\Downloads\job_4683124_annotations_2026_11_18_13_13_21_ultralytics yolo detection 1.0\labels\train"  # TODO: update path
# Resolució nativa de les teves càmeres BCN (2452x2064)
MY_IMG_W, MY_IMG_H = 2452, 2064

# 2. Dataset original de TinyPerson (el que es veu a la teva captura)
TINY_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\datasets\tinyperson"  # TODO: update path

# 3. Carpeta de sortida per al nou dataset ScaleMatch
OUT_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\datasets\tinyperson_scalematch"  # TODO: update path

# Paràmetres del Slicing SAHI (640x640 amb 40% overlap)
SLICE_W, SLICE_H = 640, 640
OVERLAP = 0.40
STRIDE_W = int(SLICE_W * (1 - OVERLAP))
STRIDE_H = int(SLICE_H * (1 - OVERLAP))
# ========================================================

def get_target_height_px(labels_dir, img_h):
    """Calcula l'alçada mitjana en píxels de les persones al teu Ground Truth."""
    heights = []
    for txt_file in glob.glob(os.path.join(labels_dir, "*.txt")):
        with open(txt_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    nh = float(parts[4])
                    heights.append(nh * img_h)
    return np.median(heights) if heights else 22.0

def main():
    # 1. Calculem la mida mediana real de les persones a Barcelona
    target_h_px = get_target_height_px(MY_LABELS_DIR, MY_IMG_H)
    print(f"[1/3] Alçada mediana d'una persona a les teves fotos BCN: {target_h_px:.1f} px")

    total_tiles = 0

    for split in ["train", "val"]:
        in_img_dir = os.path.join(TINY_DIR, "images", split)
        in_lbl_dir = os.path.join(TINY_DIR, "labels", split)

        out_img_dir = os.path.join(OUT_DIR, "images", split)
        out_lbl_dir = os.path.join(OUT_DIR, "labels", split)
        os.makedirs(out_img_dir, exist_ok=True)
        os.makedirs(out_lbl_dir, exist_ok=True)

        img_files = [f for f in os.listdir(in_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"\n[2/3] Processant split '{split}' ({len(img_files)} imatges originals)...")

        split_tiles = 0

        for filename in img_files:
            img_path = os.path.join(in_img_dir, filename)
            base_name = os.path.splitext(filename)[0]
            txt_path = os.path.join(in_lbl_dir, base_name + ".txt")

            if not os.path.exists(txt_path):
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue
            orig_h, orig_w = img.shape[:2]

            # Llegim les caixes originals de TinyPerson
            raw_boxes = []
            box_heights = []
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        _, xc, yc, nw, nh = map(float, parts[:5])
                        abs_w = nw * orig_w
                        abs_h = nh * orig_h
                        x1 = (xc * orig_w) - (abs_w / 2.0)
                        y1 = (yc * orig_h) - (abs_h / 2.0)
                        raw_boxes.append([x1, y1, x1 + abs_w, y1 + abs_h])
                        box_heights.append(abs_h)

            if not raw_boxes:
                continue

            # 2. SCALEMATCH: Calculem el factor d'escala per aquesta imatge
            median_tiny_h = np.median(box_heights)
            if median_tiny_h > target_h_px:
                scale_factor = target_h_px / median_tiny_h
                # Limitem el reescalat perquè no baixi de 0.35x (evitar píxels il·legibles)
                scale_factor = max(0.35, min(1.0, scale_factor))
            else:
                scale_factor = 1.0  # Si ja són igual o més petites que a BCN, no les toquem

            # Reescalem la imatge i les coordenades de les caixes
            new_w = int(orig_w * scale_factor)
            new_h = int(orig_h * scale_factor)
            
            # Si la imatge reescalada queda més petita que 640x640, li fem padding negre perquè encaixi bé al tall
            resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            scaled_boxes = [[b[0]*scale_factor, b[1]*scale_factor, b[2]*scale_factor, b[3]*scale_factor] for b in raw_boxes]

            pad_w = max(new_w, SLICE_W)
            pad_h = max(new_h, SLICE_H)
            if pad_w > new_w or pad_h > new_h:
                canvas = np.zeros((pad_h, pad_w, 3), dtype=np.uint8)
                canvas[:new_h, :new_w] = resized_img
                resized_img = canvas
                new_w, new_h = pad_w, pad_h

            # 3. SLICING (640x640 amb overlap 40%) sobre la imatge ja reescalada
            y = 0
            while y < new_h:
                x = 0
                while x < new_w:
                    x2 = min(x + SLICE_W, new_w)
                    y2 = min(y + SLICE_H, new_h)
                    x1 = max(0, x2 - SLICE_W)
                    y1 = max(0, y2 - SLICE_H)

                    tile_img = resized_img[y1:y2, x1:x2]
                    tile_boxes = []

                    for bx1, by1, bx2, by2 in scaled_boxes:
                        ix1 = max(bx1, x1)
                        iy1 = max(by1, y1)
                        ix2 = min(bx2, x2)
                        iy2 = min(by2, y2)

                        # Comprovem que la intersecció tingui una mida mínima vàlida (> 3 px)
                        if (ix2 - ix1) > 3 and (iy2 - iy1) > 3:
                            tile_bw = (ix2 - ix1) / SLICE_W
                            tile_bh = (iy2 - iy1) / SLICE_H
                            tile_cx = ((ix1 + ix2) / 2.0 - x1) / SLICE_W
                            tile_cy = ((iy1 + iy2) / 2.0 - y1) / SLICE_H
                            # Sempre ID 0 ('person')
                            tile_boxes.append(f"0 {tile_cx:.6f} {tile_cy:.6f} {tile_bw:.6f} {tile_bh:.6f}\n")

                    # Guardem la tessel·la NOMÉS si té persones a dins
                    if tile_boxes:
                        tile_name = f"{base_name}_s{int(scale_factor*100)}_x{x1}_y{y1}"
                        cv2.imwrite(os.path.join(out_img_dir, f"{tile_name}.jpg"), tile_img)
                        with open(os.path.join(out_lbl_dir, f"{tile_name}.txt"), "w", encoding="utf-8") as f:
                            f.writelines(tile_boxes)
                        split_tiles += 1

                    if x2 == new_w:
                        break
                    x += STRIDE_W
                if y2 == new_h:
                    break
                y += STRIDE_H

        print(f" -> Generades {split_tiles} tessel·les ScaleMatch per a '{split}'")
        total_tiles += split_tiles

    print(f"\n[3/3] PROCÉS COMPLETAT! Total tessel·les generades: {total_tiles}")
    print(f"Dataset llest a: {OUT_DIR}")

if __name__ == "__main__":
    main()