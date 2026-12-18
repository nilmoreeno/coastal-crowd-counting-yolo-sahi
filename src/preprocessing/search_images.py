import os
import shutil

# ================= RUTES =================
SRC_IMAGES_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\fotos"
LABELS_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\labels"
DST_IMAGES_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\images"
# =========================================

os.makedirs(DST_IMAGES_DIR, exist_ok=True)
extensions = (".png", ".jpg", ".jpeg")

copiades = 0
ja_existien = 0
no_trobades = []

for fname in sorted(os.listdir(LABELS_DIR)):
    if not fname.endswith(".txt"):
        continue

    base = os.path.splitext(fname)[0]

    # Comprovem si ja existeix a la carpeta de destí (amb qualsevol extensió)
    if any(os.path.exists(os.path.join(DST_IMAGES_DIR, base + ext)) for ext in extensions):
        ja_existien += 1
        continue

    # Busquem la imatge a la carpeta d'origen i la copiem
    trobada = False
    for ext in extensions:
        src_path = os.path.join(SRC_IMAGES_DIR, base + ext)
        if os.path.exists(src_path):
            shutil.copy2(src_path, os.path.join(DST_IMAGES_DIR, base + ext))
            print(f"[COPIADA] {base + ext}")
            copiades += 1
            trobada = True
            break

    if not trobada:
        no_trobades.append(base)

print(f"\nResum: {copiades} copiades | {ja_existien} ja hi eren | {len(no_trobades)} no trobades")
if no_trobades:
    print("No trobades a 'fotos':")
    for n in no_trobades:
        print(f"  - {n}")