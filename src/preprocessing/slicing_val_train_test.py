"""Slice Barcelona labeled_dataset (train, val, test) into 640x640 tiles with 40% overlap.
Saves unique positive tiles into labeled_dataset_sliced with standard YOLO structure."""

import os
import cv2

# ================= RUTES =================
IN_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\labeled_dataset"
OUT_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\labeled_dataset_sliced"

# Paràmetres de slicing
SLICE_W, SLICE_H = 640, 640
OVERLAP = 0.40
STRIDE_W = int(SLICE_W * (1 - OVERLAP))  # 384 px
STRIDE_H = int(SLICE_H * (1 - OVERLAP))  # 384 px
# =========================================

def slice_split(split):
    in_img_dir = os.path.join(IN_DIR, "images", split)
    in_lbl_dir = os.path.join(IN_DIR, "labels", split)

    out_img_dir = os.path.join(OUT_DIR, "images", split)
    out_lbl_dir = os.path.join(OUT_DIR, "labels", split)
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    if not os.path.exists(in_img_dir):
        print(f"[!] Carpeta no trobada: {in_img_dir}")
        return 0

    tiles_guardades = 0

    for filename in sorted(os.listdir(in_img_dir)):
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        img_path = os.path.join(in_img_dir, filename)
        base_name = os.path.splitext(filename)[0]
        txt_path = os.path.join(in_lbl_dir, f"{base_name}.txt")

        img = cv2.imread(img_path)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        # Llegim les caixes del Ground Truth en píxels absoluts
        gt_boxes = []
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        _, xc, yc, nw, nh = map(float, parts[:5])
                        bw, bh = nw * img_w, nh * img_h
                        x1 = (xc * img_w) - (bw / 2.0)
                        y1 = (yc * img_h) - (bh / 2.0)
                        gt_boxes.append([x1, y1, x1 + bw, y1 + bh])

        # Recorrem la imatge amb finestra lliscant 640x640 (stride 384)
        y = 0
        while y < img_h:
            x = 0
            while x < img_w:
                x2 = min(x + SLICE_W, img_w)
                y2 = min(y + SLICE_H, img_h)
                x1 = max(0, x2 - SLICE_W)
                y1 = max(0, y2 - SLICE_H)

                tile_boxes = []
                for bx1, by1, bx2, by2 in gt_boxes:
                    ix1 = max(bx1, x1)
                    iy1 = max(by1, y1)
                    ix2 = min(bx2, x2)
                    iy2 = min(by2, y2)

                    if (ix2 - ix1) > 3 and (iy2 - iy1) > 3:
                        tbw = (ix2 - ix1) / SLICE_W
                        tbh = (iy2 - iy1) / SLICE_H
                        tcx = ((ix1 + ix2) / 2.0 - x1) / SLICE_W
                        tcy = ((iy1 + iy2) / 2.0 - y1) / SLICE_H
                        tile_boxes.append(f"0 {tcx:.6f} {tcy:.6f} {tbw:.6f} {tbh:.6f}\n")

                if tile_boxes:
                    tile_img = img[y1:y2, x1:x2]
                    tile_name = f"bcn_{base_name}_x{x1}_y{y1}"
                    cv2.imwrite(os.path.join(out_img_dir, f"{tile_name}.jpg"), tile_img)
                    with open(os.path.join(out_lbl_dir, f"{tile_name}.txt"), "w", encoding="utf-8") as f:
                        f.writelines(tile_boxes)
                    tiles_guardades += 1

                if x2 == img_w:
                    break
                x += STRIDE_W
            if y2 == img_h:
                break
            y += STRIDE_H

    return tiles_guardades

def main():
    print(f"Tallant dataset de: {IN_DIR}")
    print(f"Guardant resultat a: {OUT_DIR}\n")

    for split in ["train", "val", "test"]:
        n = slice_split(split)
        print(f"  [OK] {split:<5}: {n} tessel·les úniques de 640x640 generades")

    print("\n[LLEST] Tots els splits tallats correctament!")

if __name__ == "__main__":
    main()