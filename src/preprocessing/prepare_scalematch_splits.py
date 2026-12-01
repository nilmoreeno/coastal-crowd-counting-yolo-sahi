"""Prepare final train and validation splits combining ScaleMatch TinyPerson with Barcelona coastal tiles.
Moves TinyPerson validation tiles into train and oversamples Barcelona training tiles (10x) at 640x640.
Populates the validation split exclusively with clean Barcelona coastal tiles for domain-specific tuning."""

import os
import shutil
import cv2

# ================= RUTES DEL TEU ENTORN =================
SCALE_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\datasets\tinyperson_scalematch"  # TODO: update path
GROUND_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\datasets\ground_10_split"  # TODO: update path

# Paràmetres de Slicing (640x640 amb 40% overlap)
SLICE_W, SLICE_H = 640, 640
OVERLAP = 0.40
STRIDE_W = int(SLICE_W * (1 - OVERLAP))
STRIDE_H = int(SLICE_H * (1 - OVERLAP))

# Multiplicador per a les teves fotos de Barcelona a TRAIN
MULTIPLICADOR_TRAIN = 10
# ========================================================

def moure_val_tinyperson_a_train():
    """Mou tot el val de tinyperson_scalematch cap a train perquè val quedi net."""
    val_img_dir = os.path.join(SCALE_DIR, "images", "val")
    val_lbl_dir = os.path.join(SCALE_DIR, "labels", "val")
    train_img_dir = os.path.join(SCALE_DIR, "images", "train")
    train_lbl_dir = os.path.join(SCALE_DIR, "labels", "train")

    moguts = 0
    if os.path.exists(val_img_dir):
        for fname in os.listdir(val_img_dir):
            src_img = os.path.join(val_img_dir, fname)
            if not os.path.isfile(src_img):
                continue

            # Prefixem amb 'valtp_' per evitar qualsevol col·lisió de nom
            dst_img = os.path.join(train_img_dir, f"valtp_{fname}")
            shutil.move(src_img, dst_img)

            base = os.path.splitext(fname)[0]
            src_lbl = os.path.join(val_lbl_dir, f"{base}.txt")
            if os.path.exists(src_lbl):
                dst_lbl = os.path.join(train_lbl_dir, f"valtp_{base}.txt")
                shutil.move(src_lbl, dst_lbl)
            moguts += 1

    print(f"[1/3] Mogudes {moguts} tessel·les de TinyPerson (val -> train). Carpeta 'val' buida i neta.")

def slice_i_guardar(split_origen, split_desti, repeticions=1):
    """Talla les imatges de ground_10_split a 640x640 i les guarda a tinyperson_scalematch."""
    in_img_dir = os.path.join(GROUND_DIR, "images", split_origen)
    in_lbl_dir = os.path.join(GROUND_DIR, "labels", split_origen)

    out_img_dir = os.path.join(SCALE_DIR, "images", split_desti)
    out_lbl_dir = os.path.join(SCALE_DIR, "labels", split_desti)
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    tiles_uniques = 0
    tiles_totals = 0

    for filename in os.listdir(in_img_dir):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        img_path = os.path.join(in_img_dir, filename)
        base_name = os.path.splitext(filename)[0]
        txt_path = os.path.join(in_lbl_dir, f"{base_name}.txt")

        img = cv2.imread(img_path)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        gt_boxes = []
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        _, xc, yc, nw, nh = map(float, parts[:5])
                        abs_w = nw * img_w
                        abs_h = nh * img_h
                        abs_x1 = (xc * img_w) - (abs_w / 2.0)
                        abs_y1 = (yc * img_h) - (abs_h / 2.0)
                        gt_boxes.append([abs_x1, abs_y1, abs_x1 + abs_w, abs_y1 + abs_h])

        y = 0
        while y < img_h:
            x = 0
            while x < img_w:
                x2 = min(x + SLICE_W, img_w)
                y2 = min(y + SLICE_H, img_h)
                x1 = max(0, x2 - SLICE_W)
                y1 = max(0, y2 - SLICE_H)

                tile_img = img[y1:y2, x1:x2]
                tile_boxes = []

                for bx1, by1, bx2, by2 in gt_boxes:
                    ix1 = max(bx1, x1)
                    iy1 = max(by1, y1)
                    ix2 = min(bx2, x2)
                    iy2 = min(by2, y2)

                    if (ix2 - ix1) > 3 and (iy2 - iy1) > 3:
                        tile_bw = (ix2 - ix1) / SLICE_W
                        tile_bh = (iy2 - iy1) / SLICE_H
                        tile_cx = ((ix1 + ix2) / 2.0 - x1) / SLICE_W
                        tile_cy = ((iy1 + iy2) / 2.0 - y1) / SLICE_H
                        tile_boxes.append(f"0 {tile_cx:.6f} {tile_cy:.6f} {tile_bw:.6f} {tile_bh:.6f}\n")

                if tile_boxes:
                    tiles_uniques += 1
                    for r in range(repeticions):
                        sufix = f"_rep{r}" if repeticions > 1 else ""
                        tile_name = f"bcn_{base_name}_x{x1}_y{y1}{sufix}"

                        cv2.imwrite(os.path.join(out_img_dir, f"{tile_name}.jpg"), tile_img)
                        with open(os.path.join(out_lbl_dir, f"{tile_name}.txt"), "w", encoding="utf-8") as f:
                            f.writelines(tile_boxes)
                        tiles_totals += 1

                if x2 == img_w:
                    break
                x += STRIDE_W
            if y2 == img_h:
                break
            y += STRIDE_H

    return tiles_uniques, tiles_totals

if __name__ == "__main__":
    # 1. Passem el val de TinyPerson a train
    moure_val_tinyperson_a_train()

    # 2. Tallem les 6 fotos de BCN train i les multipliquem x10
    u_tr, tot_tr = slice_i_guardar("train", "train", repeticions=MULTIPLICADOR_TRAIN)
    print(f"[2/3] BCN TRAIN: {u_tr} tessel·les úniques -> {tot_tr} afegides a 'train' (x{MULTIPLICADOR_TRAIN}).")

    # 3. Tallem les 4 fotos de BCN val i les posem sense repetir a val
    u_val, tot_val = slice_i_guardar("val", "val", repeticions=1)
    print(f"[3/3] BCN VAL:   {u_val} tessel·les úniques posades a 'val' (100% platges de Barcelona).")

    # Comptatge final
    n_train = len(os.listdir(os.path.join(SCALE_DIR, "images", "train")))
    n_val = len(os.listdir(os.path.join(SCALE_DIR, "images", "val")))
    print(f"\nLLEST! Resum de 'tinyperson_scalematch':")
    print(f" -> Total TRAIN: {n_train} imatges (TinyPerson ScaleMatch + BCN x{MULTIPLICADOR_TRAIN})")
    print(f" -> Total VAL:   {n_val} imatges (Només BCN: 2 fotos c01 + 2 fotos c06)")