import os
import random
import shutil

# ================= CONFIGURACIÓ =================
BCN_SLICED_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\nous_txt\reconstruits\labeled_dataset_sliced"
TINY_DIR = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\datasets\tinyperson_scalematch_area"
OUT_ROOT = r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\datasets"

# 0 = tot TinyPerson + tot BCN | 0.5 = 50% BCN / 50% Tiny | 1 = només BCN
PROPORCIO = 1

# (Opcional) Si vols repetir les de BCN per poder incloure més TinyPerson mantenint la proporció
BCN_REPS = 1
SEED = 2026
# ================================================

EXTS = (".jpg", ".jpeg", ".png")

def llistar_imatges(img_dir):
    if not os.path.exists(img_dir):
        return []
    return sorted([f for f in os.listdir(img_dir) if f.lower().endswith(EXTS)])

def copiar_parelles(llista_imgs, src_img_dir, src_lbl_dir, dst_img_dir, dst_lbl_dir, prefix="", reps=1):
    copiades = 0
    for fname in llista_imgs:
        base, ext = os.path.splitext(fname)
        src_img = os.path.join(src_img_dir, fname)
        src_lbl = os.path.join(src_lbl_dir, base + ".txt")
        if not os.path.exists(src_lbl):
            continue

        for r in range(reps):
            sufix = f"_rep{r}" if reps > 1 else ""
            nou_nom = f"{prefix}{base}{sufix}"
            shutil.copy2(src_img, os.path.join(dst_img_dir, nou_nom + ext))
            shutil.copy2(src_lbl, os.path.join(dst_lbl_dir, nou_nom + ".txt"))
            copiades += 1
    return copiades

def main():
    out_dir = os.path.join(OUT_ROOT, f"dataset_final_{PROPORCIO}")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)

    # 1. Copiar VAL i TEST (100% Barcelona)
    for split in ["val", "test"]:
        bcn_imgs = llistar_imatges(os.path.join(BCN_SLICED_DIR, "images", split))
        n = copiar_parelles(
            bcn_imgs,
            os.path.join(BCN_SLICED_DIR, "images", split),
            os.path.join(BCN_SLICED_DIR, "labels", split),
            os.path.join(out_dir, "images", split),
            os.path.join(out_dir, "labels", split),
        )
        print(f"[{split.upper()}] {n} tessel·les de Barcelona copiades.")

    # 2. Preparar TRAIN segons PROPORCIO
    bcn_train = llistar_imatges(os.path.join(BCN_SLICED_DIR, "images", "train"))
    tiny_train = llistar_imatges(os.path.join(TINY_DIR, "images", "train"))

    random.seed(SEED)
    random.shuffle(tiny_train)

    if PROPORCIO == 0:
        tiny_sel = tiny_train
        reps_bcn = BCN_REPS
    elif PROPORCIO >= 1:
        tiny_sel = []
        reps_bcn = BCN_REPS
    else:
        reps_bcn = BCN_REPS
        n_bcn_total = len(bcn_train) * reps_bcn
        n_tiny_obj = int(round(n_bcn_total * (1 - PROPORCIO) / PROPORCIO))
        tiny_sel = tiny_train[:min(n_tiny_obj, len(tiny_train))]

    n_bcn_cop = copiar_parelles(
        bcn_train,
        os.path.join(BCN_SLICED_DIR, "images", "train"),
        os.path.join(BCN_SLICED_DIR, "labels", "train"),
        os.path.join(out_dir, "images", "train"),
        os.path.join(out_dir, "labels", "train"),
        reps=reps_bcn,
    )
    n_tiny_cop = copiar_parelles(
        tiny_sel,
        os.path.join(TINY_DIR, "images", "train"),
        os.path.join(TINY_DIR, "labels", "train"),
        os.path.join(out_dir, "images", "train"),
        os.path.join(out_dir, "labels", "train"),
        prefix="tp_",
    )

    total_train = n_bcn_cop + n_tiny_cop
    pct_bcn = (n_bcn_cop / total_train * 100) if total_train else 0
    pct_tiny = (n_tiny_cop / total_train * 100) if total_train else 0

    print(f"\n[TRAIN] Total: {total_train} tessel·les")
    print(f"  -> Barcelona:  {n_bcn_cop} ({pct_bcn:.1f}%)")
    print(f"  -> TinyPerson: {n_tiny_cop} ({pct_tiny:.1f}%)")
    print(f"\n[LLEST] Dataset guardat a: {out_dir}")

if __name__ == "__main__":
    main()