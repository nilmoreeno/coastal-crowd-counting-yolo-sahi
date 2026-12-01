"""Reconstruct full-resolution YOLO label files from tile-level annotations exported by CVAT.
Maps tile-local normalized boxes back to global image coordinates using tile offsets or grid indices.
Applies Non-Maximum Suppression (NMS) along tile seams to remove duplicate detections."""

import os
import re
import cv2
import numpy as np

# ================= CONFIGURACIÓ =================
# Carpeta on tens els .txt tallats (exportats de CVAT en format Ultralytics YOLO)
SLICED_TXT_DIR = r"C:\Users\nilmo\Downloads\task_2795914_annotations_2026_11_27_19_44_03_ultralytics yolo detection 1.0\labels\train"  # TODO: update path

# Carpeta on es guardaran els .txt reconstruïts (un per foto sencera)
OUT_TXT_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\labels_nou"  # TODO: update path

# Carpetes on buscar les imatges originals (per llegir l'amplada i alçada exactes)
DIRS_IMATGES = [
    r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\fotos\iteration1\images",  # TODO: update path
    r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\fotos"  # TODO: update path
]

# Graella utilitzada per tallar (canvia-ho a 4 i 4 si fas servir 4x4, etc.)
COLS = 7
ROWS = 2

# Resolució per defecte només si no troba la imatge original
DEFAULT_W, DEFAULT_H = 2452, 2064

# NMS per netejar possibles caixes duplicades a les costures
IOU_NMS = 0.45
# ================================================

def nms_boxes(boxes, iou_thresh=0.45):
    if len(boxes) == 0:
        return []
    b = np.array(boxes, dtype=float)
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = areas.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return b[keep].tolist()

def obtenir_mida_imatge(base_name):
    for d in DIRS_IMATGES:
        if not os.path.exists(d):
            continue
        for ext in [".png", ".jpg", ".jpeg"]:
            p = os.path.join(d, base_name + ext)
            if os.path.exists(p):
                img = cv2.imread(p)
                if img is not None:
                    h, w = img.shape[:2]
                    return w, h
    print(f"  [!] Imatge original no trobada per a {base_name}. Usant {DEFAULT_W}x{DEFAULT_H}.")
    return DEFAULT_W, DEFAULT_H

def main():
    os.makedirs(OUT_TXT_DIR, exist_ok=True)

    # Admet tant el format complet (..._r0_c1_x350_y0_w350_h1032.txt) com el curt (..._r0_c1.txt)
    patro_complet = re.compile(r"^(.+)_r(\d+)_c(\d+)_x(\d+)_y(\d+)_w(\d+)_h(\d+)\.txt$")
    patro_rc = re.compile(r"^(.+)_r(\d+)_c(\d+)\.txt$")

    # Agrupem tots els .txt per foto original
    grups = {}
    for fname in sorted(os.listdir(SLICED_TXT_DIR)):
        if not fname.endswith(".txt"):
            continue
        m_full = patro_complet.match(fname)
        m_rc = patro_rc.match(fname)

        if m_full:
            base = m_full.group(1)
            info = {
                "fname": fname,
                "r": int(m_full.group(2)),
                "c": int(m_full.group(3)),
                "x1": int(m_full.group(4)),
                "y1": int(m_full.group(5)),
                "tw": int(m_full.group(6)),
                "th": int(m_full.group(7)),
            }
            grups.setdefault(base, []).append(info)
        elif m_rc:
            base = m_rc.group(1)
            info = {
                "fname": fname,
                "r": int(m_rc.group(2)),
                "c": int(m_rc.group(3)),
                "x1": None, "y1": None, "tw": None, "th": None
            }
            grups.setdefault(base, []).append(info)

    if not grups:
        print(f"[!] No s'han trobat fitxers .txt amb format de tessel·la a: {SLICED_TXT_DIR}")
        return

    print(f"Trobades {len(grups)} fotos per reconstruir (graella {COLS}x{ROWS} = {COLS * ROWS} trossos/foto):\n")

    for base_name, tiles in grups.items():
        w_img, h_img = obtenir_mida_imatge(base_name)
        x_edges = np.linspace(0, w_img, COLS + 1, dtype=int)
        y_edges = np.linspace(0, h_img, ROWS + 1, dtype=int)

        abs_boxes = []
        for t in tiles:
            # Si el nom ja porta x, y, w, h els fa servir; si no, els calcula amb COLS i ROWS
            if t["x1"] is not None:
                x1, y1, tw, th = t["x1"], t["y1"], t["tw"], t["th"]
            else:
                r, c = t["r"], t["c"]
                x1, x2 = int(x_edges[c]), int(x_edges[c + 1])
                y1, y2 = int(y_edges[r]), int(y_edges[r + 1])
                tw, th = x2 - x1, y2 - y1

            txt_path = os.path.join(SLICED_TXT_DIR, t["fname"])
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        _, xc, yc, nw, nh = map(float, parts[:5])
                        bw, bh = nw * tw, nh * th
                        bx1 = x1 + (xc * tw) - (bw / 2.0)
                        by1 = y1 + (yc * th) - (bh / 2.0)
                        abs_boxes.append([bx1, by1, bx1 + bw, by1 + bh])

        clean_boxes = nms_boxes(abs_boxes, iou_thresh=IOU_NMS)

        out_txt = os.path.join(OUT_TXT_DIR, f"{base_name}.txt")
        with open(out_txt, "w", encoding="utf-8") as f:
            for bx1, by1, bx2, by2 in clean_boxes:
                bx1, by1 = max(0.0, bx1), max(0.0, by1)
                bx2, by2 = min(float(w_img), bx2), min(float(h_img), by2)
                xc = ((bx1 + bx2) / 2.0) / w_img
                yc = ((by1 + by2) / 2.0) / h_img
                nw = (bx2 - bx1) / w_img
                nh = (by2 - by1) / h_img
                f.write(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")

        print(f"  [OK] {base_name}: {len(tiles)}/{COLS * ROWS} trossos -> {len(clean_boxes)} persones guardades")

    print(f"\n[LLEST] Tots els .txt reconstruïts s'han guardat a: {OUT_TXT_DIR}")

if __name__ == "__main__":
    main()