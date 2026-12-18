import os
import glob
import cv2
import numpy as np

# ================= CONFIGURACIÓ =================
# Només labels de TRAIN de Barcelona (per no contaminar val/test)
MY_LABELS_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\labeled_dataset\labels\train"
MY_IMG_W, MY_IMG_H = 2452, 2064

TINY_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\datasets\tinyperson"
OUT_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\datasets\tinyperson_scalematch_area"

# Límit mínim d'escala (0.25 = més agressiu que 0.35; 0.50 = redueix com a màxim a la meitat)
MIN_SCALE = 0.25

SLICE_W, SLICE_H = 640, 640
OVERLAP = 0.40
STRIDE_W = int(SLICE_W * (1 - OVERLAP))
STRIDE_H = int(SLICE_H * (1 - OVERLAP))
# ================================================

def get_target_area_px(labels_dir, img_w, img_h):
    """Calcula l'àrea mediana (en px²) de les persones al teu Ground Truth de BCN."""
    areas = []
    for txt_file in glob.glob(os.path.join(labels_dir, "*.txt")):
        with open(txt_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    nw, nh = float(parts[3]), float(parts[4])
                    areas.append((nw * img_w) * (nh * img_h))
    return np.median(areas) if areas else 250.0

def main():
    target_area = get_target_area_px(MY_LABELS_DIR, MY_IMG_W, MY_IMG_H)
    print(f"[1/3] Àrea mediana d'una persona a BCN: {target_area:.1f} px² (~{np.sqrt(target_area):.1f}x{np.sqrt(target_area):.1f} px)")

    total_tiles = 0

    for split in ["train", "val"]:
        in_img_dir = os.path.join(TINY_DIR, "images", split)
        in_lbl_dir = os.path.join(TINY_DIR, "labels", split)
        out_img_dir = os.path.join(OUT_DIR, "images", split)
        out_lbl_dir = os.path.join(OUT_DIR, "labels", split)
        os.makedirs(out_img_dir, exist_ok=True)
        os.makedirs(out_lbl_dir, exist_ok=True)

        img_files = [f for f in os.listdir(in_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"\n[2/3] Processant '{split}' ({len(img_files)} imatges)...")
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

            raw_boxes, box_areas = [], []
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        _, xc, yc, nw, nh = map(float, parts[:5])
                        bw, bh = nw * orig_w, nh * orig_h
                        x1 = (xc * orig_w) - (bw / 2.0)
                        y1 = (yc * orig_h) - (bh / 2.0)
                        raw_boxes.append([x1, y1, x1 + bw, y1 + bh])
                        box_areas.append(bw * bh)

            if not raw_boxes:
                continue

            # SCALEMATCH PER ÀREA: s = sqrt(area_bcn / area_tiny)
            median_tiny_area = np.median(box_areas)
            if median_tiny_area > target_area:
                scale_factor = np.sqrt(target_area / median_tiny_area)
                scale_factor = max(MIN_SCALE, min(1.0, scale_factor))
            else:
                scale_factor = 1.0

            new_w = int(orig_w * scale_factor)
            new_h = int(orig_h * scale_factor)
            resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            scaled_boxes = [[b[0]*scale_factor, b[1]*scale_factor, b[2]*scale_factor, b[3]*scale_factor] for b in raw_boxes]

            # Padding negre si la imatge reescalada queda més petita que 640x640
            pad_w, pad_h = max(new_w, SLICE_W), max(new_h, SLICE_H)
            if pad_w > new_w or pad_h > new_h:
                canvas = np.zeros((pad_h, pad_w, 3), dtype=np.uint8)
                canvas[:new_h, :new_w] = resized_img
                resized_img = canvas
                new_w, new_h = pad_w, pad_h

            # Slicing 640x640 amb 40% overlap
            y = 0
            while y < new_h:
                x = 0
                while x < new_w:
                    x2, y2 = min(x + SLICE_W, new_w), min(y + SLICE_H, new_h)
                    x1, y1 = max(0, x2 - SLICE_W), max(0, y2 - SLICE_H)

                    tile_img = resized_img[y1:y2, x1:x2]
                    tile_boxes = []

                    for bx1, by1, bx2, by2 in scaled_boxes:
                        ix1, iy1 = max(bx1, x1), max(by1, y1)
                        ix2, iy2 = min(bx2, x2), min(by2, y2)
                        if (ix2 - ix1) > 3 and (iy2 - iy1) > 3:
                            tbw = (ix2 - ix1) / SLICE_W
                            tbh = (iy2 - iy1) / SLICE_H
                            tcx = ((ix1 + ix2) / 2.0 - x1) / SLICE_W
                            tcy = ((iy1 + iy2) / 2.0 - y1) / SLICE_H
                            tile_boxes.append(f"0 {tcx:.6f} {tcy:.6f} {tbw:.6f} {tbh:.6f}\n")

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

        print(f" -> Generades {split_tiles} tessel·les per a '{split}'")
        total_tiles += split_tiles

    print(f"\n[3/3] LLEST! Total tessel·les generades: {total_tiles} a {OUT_DIR}")

if __name__ == "__main__":
    main()