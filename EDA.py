#EDA: Exploratory Data Analysis (EDA) untuk dataset citra
import os, re, random
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from collections import Counter


BASE      = r"D:\plat_citra\dataset"            # folder yang berisi "dataset" dan label CSV
IMG_DIR   = os.path.join(BASE, "dataset")        # folder foto
CSV_PATH  = os.path.join(BASE, "label (2).csv")  # file label
COL_FILE  = None   # contoh: "filename"  (None = deteksi otomatis)
COL_PLATE = None   # contoh: "plate"     (None = deteksi otomatis)


OUT_DIR = os.path.join(BASE, "eda_output")
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Baca label ----
lab = pd.read_csv(CSV_PATH)
print("Kolom CSV:", list(lab.columns))
print(lab.head(), "\n")

def pilih(cols, kunci):
    for c in cols:
        if any(k in c.lower() for k in kunci):
            return c
    return None

COL_FILE  = COL_FILE  or pilih(lab.columns, ["file", "name", "image", "img", "path", "foto"]) or lab.columns[0]
COL_PLATE = COL_PLATE or pilih(lab.columns, ["plate", "plat", "text", "label", "nomor"]) or lab.columns[-1]
print(f"Kolom file: {COL_FILE} | Kolom plat: {COL_PLATE}\n")

lab["fname"] = lab[COL_FILE].astype(str).map(os.path.basename)
lab["plate"] = lab[COL_PLATE].astype(str).str.upper().str.strip()

# ---- Cocokkan dengan foto ----
exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(exts)]
print("Jumlah foto di folder :", len(files))
print("Jumlah baris label    :", len(lab))
print("Label tanpa foto      :", (~lab.fname.isin(files)).sum())
print("Foto tanpa label      :", len(set(files) - set(lab.fname)))
print("Label duplikat        :", lab.fname.duplicated().sum())
print("Label kosong/NaN      :", lab[COL_PLATE].isna().sum(), "\n")

# ---- Metadata citra ----
rows = []
for f in lab.fname[lab.fname.isin(files)]:
    p = os.path.join(IMG_DIR, f)
    try:
        with Image.open(p) as im:
            w, h = im.size
            g = np.asarray(im.convert("L"), dtype=np.float32)
            rows.append(dict(fname=f, format=im.format, mode=im.mode, width=w, height=h,
                             aspect=w/h, brightness=g.mean(), contrast=g.std(),
                             size_kb=os.path.getsize(p)/1024))
    except Exception as e:
        print("Rusak:", f, e)
img = pd.DataFrame(rows)
df = img.merge(lab[["fname", "plate"]], on="fname")
df.to_csv(os.path.join(OUT_DIR, "metadata_gabungan.csv"), index=False)

# ---- Analisis teks plat ----
df["panjang"] = df.plate.str.replace(" ", "").str.len()
df["wilayah"] = df.plate.str.extract(r"^([A-Z]{1,2})")[0]
pola = re.compile(r"^[A-Z]{1,2}\s?\d{1,4}\s?[A-Z]{0,3}$")
df["format_valid"] = df.plate.map(lambda s: bool(pola.match(s)))

print("== Karakteristik citra ==")
print(df[["width","height","aspect","brightness","contrast","size_kb"]].describe().round(2))
print("\nFormat file:\n", df.format.value_counts())
print("\nMode warna:\n", df["mode"].value_counts())

print("\n== Teks plat ==")
print(df.panjang.describe().round(2))
print("Sesuai pola plat Indonesia:", df.format_valid.sum(), "/", len(df))
print("Plat unik:", df.plate.nunique())
print("\n10 kode wilayah terbanyak:\n", df.wilayah.value_counts().head(10))
print("\nContoh plat tidak sesuai pola:\n", df[~df.format_valid].plate.head(10).tolist())

# ---- Grafik 1: karakteristik citra ----
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].scatter(df.width, df.height, s=5); ax[0].set_title("Resolusi (lebar vs tinggi)")
df.brightness.hist(ax=ax[1], bins=30);   ax[1].set_title("Distribusi kecerahan")
df.aspect.hist(ax=ax[2], bins=30);       ax[2].set_title("Aspect ratio")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "eda_karakteristik.png"), dpi=150); plt.close()

# ---- Grafik 2: analisis label ----
semua = Counter("".join(df.plate.str.replace(" ", "")))
karakter = pd.Series(semua).sort_index()
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
df.panjang.value_counts().sort_index().plot(kind="bar", ax=ax[0], title="Panjang karakter plat")
df.wilayah.value_counts().head(10).plot(kind="bar", ax=ax[1], title="10 kode wilayah terbanyak")
karakter.plot(kind="bar", ax=ax[2], title="Frekuensi karakter")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "eda_label.png"), dpi=150); plt.close()

# ---- Grafik 3: contoh citra + label ----
sample = df.sample(min(12, len(df)), random_state=1)
fig, axes = plt.subplots(3, 4, figsize=(14, 8))
for a, (_, r) in zip(axes.ravel(), sample.iterrows()):
    a.imshow(Image.open(os.path.join(IMG_DIR, r.fname)))
    a.set_title(r.plate, fontsize=11); a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "eda_contoh_citra.png"), dpi=150); plt.close()

print("\nSelesai. Hasil di:", OUT_DIR)