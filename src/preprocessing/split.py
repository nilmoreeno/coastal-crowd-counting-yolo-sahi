import os
import shutil

# ================= RUTES =================
SRC_IMG_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\images"
SRC_LBL_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\labels"
OUT_DATASET_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\labeled_dataset"
# =========================================

SPLITS = {
    "train": [
        # --- c01 (9 fotos: Feb, Abr, Jul, Ago) ---
        "BCN220260212100000099ssd01",  # Feb 10h
        "BCN220260404100000113ssd01",  # Abr 10h
        "BCN220260404104000110ssd01",  # Abr 10h
        "BCN220260404134000101ssd01",  # Abr 13h
        "BCN220260702162000096ssd01",  # Jul 16h
        "BCN220260703072000104ssd01",  # Jul 07h
        "BCN220260731122000111ssd01",  # Jul 12h
        "BCN220260731154000111ssd01",  # Jul 15h
        "BCN220260823072000108ssd01",  # Ago 07h
        # --- c06 (9 fotos: Feb, Abr, Jul) ---
        "BCN220260201090000153ssd06",  # Feb 09h
        "BCN220260201114000110ssd06",  # Feb 11h
        "BCN220260207104000110ssd06",  # Feb 10h
        "BCN220260212160000110ssd06",  # Feb 16h
        "BCN220260407114000111ssd06",  # Abr 11h
        "BCN220260704110000081ssd06",  # Jul 11h
        "BCN220260705062000101ssd06",  # Jul 06h
        "BCN220260708140000102ssd06",  # Jul 14h
        "BCN220260711050000104ssd06",  # Jul 05h
    ],
    "val": [
        # --- c01 (3 fotos: Feb migdia, Abr matí, Jul tarda) ---
        "BCN220260201114000110ssd01",  # Feb 11h
        "BCN220260427094000125ssd01",  # Abr 09h
        "BCN220260711150000163ssd01",  # Jul 15h
        # --- c06 (3 fotos: Feb tarda, Abr matí, Ago migdia) ---
        "BCN220260205160000110ssd06",  # Feb 16h
        "BCN220260407102000113ssd06",  # Abr 10h
        "BCN220260823114000111ssd06",  # Ago 11h
    ],
    "test": [
        # --- c01 (3 fotos: Abr matí, Mai tarda, Ago migdia) ---
        "BCN220260402064000105ssd01",  # Abr 06h
        "BCN220260517162000114ssd01",  # Mai 16h
        "BCN220260805122000111ssd01",  # Ago 12h
        # --- c06 (3 fotos: Feb migdia, Mai matí, Ago tarda) ---
        "BCN220260204140000105ssd06",  # Feb 14h
        "BCN220260516094000114ssd06",  # Mai 09h
        "BCN220260802152000116ssd06",  # Ago 15h
    ],
}

def main():
    extensions = (".png", ".jpg", ".jpeg")

    # Comprovació de seguretat: zero duplicats entre splits
    tots = [name for llista in SPLITS.values() for name in llista]
    assert len(tots) == len(set(tots)) == 30, "Error: hi ha duplicats o falten imatges a SPLITS!"

    for split, names in SPLITS.items():
        dst_img_dir = os.path.join(OUT_DATASET_DIR, "images", split)
        dst_lbl_dir = os.path.join(OUT_DATASET_DIR, "labels", split)
        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_lbl_dir, exist_ok=True)

        ok_count = 0
        print(f"\n--- Copiant '{split}' ({len(names)} fotos) ---")
        for base in names:
            # 1. Buscar i copiar imatge
            src_img = None
            for ext in extensions:
                candidate = os.path.join(SRC_IMG_DIR, base + ext)
                if os.path.exists(candidate):
                    src_img = candidate
                    break

            if src_img is None:
                print(f"  [!] FALTA IMATGE: {base}")
                continue

            shutil.copy2(src_img, os.path.join(dst_img_dir, os.path.basename(src_img)))

            # 2. Buscar i copiar etiqueta (.txt)
            src_lbl = os.path.join(SRC_LBL_DIR, base + ".txt")
            if os.path.exists(src_lbl):
                shutil.copy2(src_lbl, os.path.join(dst_lbl_dir, base + ".txt"))
                ok_count += 1
                print(f"  [OK] {os.path.basename(src_img)} + {base}.txt")
            else:
                print(f"  [!] FALTA LABEL: {base}.txt")

        print(f"-> '{split}' completat: {ok_count}/{len(names)} parelles (imatge + label).")

    print(f"\n[LLEST] Dataset creat a: {OUT_DATASET_DIR}")

if __name__ == "__main__":
    main()