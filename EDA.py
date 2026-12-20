#EDA: Exploratory Data Analysis (EDA) untuk dataset citra
# Catatan: baris bertanda [BARU] / [UBAH] adalah perubahan dari kode awal.
import os, re, random
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import cv2                                   # [BARU] untuk Otsu & Laplacian
from PIL import Image, ImageOps              # [UBAH] tambah ImageOps (koreksi orientasi EXIF)
from collections import Counter


# [UBAH] path mengikuti lokasi EDA.py (folder plat_citra), tidak perlu tulis "D:\..." manual
BASE      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")  # folder "dataset" luar
IMG_DIR   = os.path.join(BASE, "dataset")        # folder foto (dataset dalam)
CSV_PATH  = os.path.join(BASE, "label (2).csv")  # file label (kalau tidak ada -> label dari nama file)
COL_FILE  = None   # contoh: "filename"  (None = deteksi otomatis)
COL_PLATE = None   # contoh: "plate"     (None = deteksi otomatis)

# [BARU] Ambang kualitas (sesuaikan setelah melihat histogram, lalu tulis nilainya di laporan)
T_GELAP, T_TERANG = 60, 200   # rata-rata gray
T_BLUR            = 100       # variance of Laplacian (makin kecil = makin blur)
T_KONTRAS         = 30        # std gray

OUT_DIR = os.path.join(BASE, "eda_output")
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Baca label ----
# [UBAH] kalau CSV tidak ada, label diambil dari nama file, mis. 2-E-6223-PAC-05-21_jpg.rf.xxx.jpg -> E6223PAC
if os.path.exists(CSV_PATH):
    lab = pd.read_csv(CSV_PATH)
else:
    print("CSV tidak ditemukan -> label diambil dari nama file\n")
    pola_nama = re.compile(r"^\d+-([A-Z]{1,2})-(\d{1,4})-([A-Z]{1,3})-(\d{2})-(\d{2})", re.I)
    baris = []
    for f in os.listdir(IMG_DIR):
        m = pola_nama.match(f)
        if m:
            baris.append({"filename": f,
                          "plate": (m.group(1) + m.group(2) + m.group(3)).upper(),
                          "masa_berlaku": f"{m.group(4)}-{m.group(5)}"})
    lab = pd.DataFrame(baris)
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
# [UBAH] NaN jangan sampai jadi teks "NAN" yang ikut dihitung sebagai plat
lab["plate"] = lab[COL_PLATE].astype("string").str.upper().str.strip()
label_kosong = lab["plate"].isna() | (lab["plate"] == "")

# ---- Cocokkan dengan foto ----
exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(exts)]
print("Jumlah foto di folder :", len(files))
print("Jumlah baris label    :", len(lab))
print("Label tanpa foto      :", (~lab.fname.isin(files)).sum())
print("Foto tanpa label      :", len(set(files) - set(lab.fname)))
print("Label duplikat (nama file):", lab.fname.duplicated().sum())
print("Label kosong/NaN      :", int(label_kosong.sum()), "\n")

# [BARU] buang baris label kosong & nama file ganda supaya merge tidak menggandakan baris
lab = lab[~label_kosong].drop_duplicates("fname").copy()

# ---- Metadata citra ----
rows = []
for f in lab.fname[lab.fname.isin(files)]:
    p = os.path.join(IMG_DIR, f)
    try:
        with Image.open(p) as im0:
            fmt, mode = im0.format, im0.mode
            w0, h0 = im0.size
            im = ImageOps.exif_transpose(im0)       # [BARU] samakan dengan cv2.imread (yang menerapkan EXIF)
            w, h = im.size
            g = np.asarray(im.convert("L"), dtype=np.uint8)
            gf = g.astype(np.float32)
            # [BARU] ketajaman, polaritas perkiraan
            blur = cv2.Laplacian(g, cv2.CV_64F).var()
            _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            rows.append(dict(fname=f, format=fmt, mode=mode, width=w, height=h,
                             aspect=w/h, brightness=gf.mean(), contrast=gf.std(),
                             size_kb=os.path.getsize(p)/1024,
                             blur=blur, frac_putih=(bw == 255).mean(),      # [BARU]
                             diputar_exif=(w0, h0) != (w, h)))              # [BARU]
    except Exception as e:
        print("Rusak:", f, e)
img = pd.DataFrame(rows)
df = img.merge(lab[["fname", "plate"]], on="fname")

# [BARU] flag kualitas & polaritas
df["gelap"]  = df.brightness < T_GELAP
df["terang"] = df.brightness > T_TERANG
df["blur_flag"] = df.blur < T_BLUR
df["kontras_rendah"] = df.contrast < T_KONTRAS
df["polaritas"] = np.where(df.frac_putih > 0.5, "latar terang", "latar gelap")

df.to_csv(os.path.join(OUT_DIR, "metadata_gabungan.csv"), index=False)

# ---- Analisis teks plat ----
df["panjang"] = df.plate.str.replace(" ", "").str.len()
df["wilayah"] = df.plate.str.extract(r"^([A-Z]{1,2})")[0]
pola = re.compile(r"^[A-Z]{1,2}\s?\d{1,4}\s?[A-Z]{0,3}$")
df["format_valid"] = df.plate.map(lambda s: bool(pola.match(s)))

print("== Karakteristik citra ==")
print(df[["width","height","aspect","brightness","contrast","blur","size_kb"]].describe().round(2))  # [UBAH] + blur
print("\nFormat file:\n", df.format.value_counts())
print("\nMode warna:\n", df["mode"].value_counts())
print("Foto yang diputar karena EXIF:", int(df.diputar_exif.sum()))   # [BARU]

# [BARU] ---- Pemeriksaan kualitas data ----
kualitas = pd.DataFrame({
    "kondisi": ["Terlalu gelap", "Terlalu terang", "Kemungkinan blur", "Kontras rendah"],
    "jumlah": [df.gelap.sum(), df.terang.sum(), df.blur_flag.sum(), df.kontras_rendah.sum()]})
kualitas["persen"] = (kualitas.jumlah / len(df) * 100).round(2)
print("\n== Pemeriksaan kualitas data ==\n", kualitas.to_string(index=False))
kualitas.to_csv(os.path.join(OUT_DIR, "kualitas_data.csv"), index=False)
print("\n== Perkiraan polaritas (menentukan perlu inversi biner atau tidak) ==\n", df.polaritas.value_counts())

print("\n== Teks plat ==")
print(df.panjang.describe().round(2))
print("Sesuai pola plat Indonesia:", df.format_valid.sum(), "/", len(df))
print("Plat unik:", df.plate.nunique(), "| gambar dgn plat yang sama:", int(df.plate.duplicated(keep=False).sum()))  # [UBAH]
print("\n10 kode wilayah terbanyak:\n", df.wilayah.value_counts().head(10))
print("\nContoh plat tidak sesuai pola:\n", df[~df.format_valid].plate.head(10).tolist())

# [BARU] karakter yang tidak pernah muncul -> template untuk karakter itu tidak teruji
semua = Counter("".join(df.plate.str.replace(" ", "")))
hilang = sorted(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") - set(semua))
print("\nKarakter A-Z/0-9 yang TIDAK muncul di label:", hilang or "-")
print("5 karakter paling jarang:", sorted(semua.items(), key=lambda x: x[1])[:5])

# ---- Grafik 1: karakteristik citra ----
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].scatter(df.width, df.height, s=5); ax[0].set_title("Resolusi (lebar vs tinggi)")
df.brightness.hist(ax=ax[1], bins=30);   ax[1].set_title("Distribusi kecerahan")
ax[1].axvline(T_GELAP, color="r", ls="--"); ax[1].axvline(T_TERANG, color="r", ls="--")   # [BARU]
df.aspect.hist(ax=ax[2], bins=30);       ax[2].set_title("Aspect ratio")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "eda_karakteristik.png"), dpi=150); plt.close()

# [BARU] ---- Grafik 1b: kontras & ketajaman ----
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
df.contrast.hist(ax=ax[0], bins=30); ax[0].axvline(T_KONTRAS, color="r", ls="--"); ax[0].set_title("Kontras (std gray)")
np.log10(df.blur + 1).hist(ax=ax[1], bins=30); ax[1].axvline(np.log10(T_BLUR + 1), color="r", ls="--")
ax[1].set_title("Ketajaman (log10 var. Laplacian)")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "eda_kualitas.png"), dpi=150); plt.close()

# ---- Grafik 2: analisis label ----
karakter = pd.Series(semua).sort_index()
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
df.panjang.value_counts().sort_index().plot(kind="bar", ax=ax[0], title="Panjang karakter plat")
df.wilayah.value_counts().head(10).plot(kind="bar", ax=ax[1], title="10 kode wilayah terbanyak")
karakter.plot(kind="bar", ax=ax[2], title="Frekuensi karakter")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "eda_label.png"), dpi=150); plt.close()

# ---- Grafik 3: contoh citra + label ----
def grid(sub, nama, judul, n=12, kol=4):             # [UBAH] dibuat fungsi supaya bisa dipakai ulang
    sub = sub.head(n)
    if len(sub) == 0:
        return
    bar = int(np.ceil(len(sub) / kol))
    fig, axes = plt.subplots(bar, kol, figsize=(14, 2.8 * bar))
    axes = np.array(axes).reshape(-1)
    for a in axes: a.axis("off")
    for a, (_, r) in zip(axes, sub.iterrows()):
        with Image.open(os.path.join(IMG_DIR, r.fname)) as im:
            a.imshow(ImageOps.exif_transpose(im))
        a.set_title(r.plate, fontsize=11)
    fig.suptitle(judul)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, nama), dpi=150); plt.close()

grid(df.sample(min(12, len(df)), random_state=1), "eda_contoh_citra.png", "Contoh citra acak")
# [BARU] contoh kondisi sulit -> bahan Bab IV (analisis kesalahan)
grid(df[df.gelap].sample(min(4, int(df.gelap.sum())), random_state=1) if df.gelap.any() else df.head(0),
     "eda_contoh_gelap.png", "Contoh citra terlalu gelap", n=4)
grid(df[df.terang].sample(min(4, int(df.terang.sum())), random_state=1) if df.terang.any() else df.head(0),
     "eda_contoh_terang.png", "Contoh citra terlalu terang", n=4)
grid(df.sort_values("blur").head(4), "eda_contoh_blur.png", "Contoh citra paling blur", n=4)

print("\nSelesai. Hasil di:", OUT_DIR)