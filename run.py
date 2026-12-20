"""Deteksi plat nomor dengan template matching, tampilan GUI seperti Gambar 11 jurnal.

Pemakaian:  python run.py                 (kamera sesuai SUMBER_KAMERA)
            python run.py 0               (kamera nomor 0)
            python run.py --bangun        (bangun ulang template dari dataset)
            python run.py --font=D:\\...\\FE-Schrift.ttf   (lokasi font, jika tidak di folder program)

Alur: arahkan plat ke siku hijau -> Start (segmentasi) -> template matching (baca plat).

PETA PROGRAM KE JURNAL (Sarief dkk., Telekontran 2019)
  Gambar 2 (flowchart proses)      : Start -> file citra digital -> Pre-processing -> Template Matching -> End
  Algoritma sistem (hal. 17)       : langkah 1-5, ditandai "[Langkah x.x]" pada komentar di bawah
  Gambar 5 (flowchart template matching): fungsi template_matching()
  Bagian yang DITAMBAHKAN di luar jurnal ditandai "[TAMBAHAN]": template dataset, aturan ambang 0,8,
  luruskan(), tegakkan(), koreksi(), blur Gaussian, dan binerisasi adaptif.

Dua sumber template (urutan pemakaian), masing-masing gambar 42x24 per karakter di satu folder:
  1. DATASET  : karakter hasil segmentasi foto dataset + label CSV (folder hasil_template_dataset)
  2. FONT     : karakter dari font FE-Schrift (folder hasil_template_font, dibuat dari file .ttf/.otf)
Setiap karakter dicocokkan ke template DATASET dulu. Jika korelasi terbaik < AMBANG_DATASET
(template dataset tidak cocok dengan hasil kamera), karakter dicocokkan ke template FONT.
"""
import base64
import csv
import sys
import threading
import time
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ====================== KONFIGURASI ======================
# KAMERA: nomor kamera (0, 1, 2) atau alamat DroidCam dari HP, contoh:
# SUMBER_KAMERA = "http://192.168.1.5:4747/video"
SUMBER_KAMERA = 0

# DATASET untuk template: folder foto + file label CSV (kolom nama file dan teks plat)
DATASET_DIR = Path(r"D:\Kuliah Maody\Semester 5\pemroresan citra\New folder\plat_citra\dataset\dataset")
DATASET_CSV = DATASET_DIR.parent / "label (2).csv"
KOLOM_FILE, KOLOM_PLAT = None, None   # isi nama kolom CSV jika deteksi otomatis salah
MAKS_PER_KARAKTER = 30                # jumlah maksimum template dataset per karakter
MAKS_FOTO_DATASET = 300               # batas jumlah foto yang diproses saat membangun template
LEBAR_MAKS_DATASET = 800              # foto dataset yang lebih lebar dari ini diperkecil (lebih cepat)

AMBANG_DATASET = 0.80   # korelasi minimum agar hasil template dataset dipakai (selain itu -> font)
FONT_FE = None          # isi lokasi file font FE-Schrift, atau biarkan None (dicari di folder program)

TINGGI, LEBAR = 42, 24
KARAKTER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
FOLDER = Path(__file__).parent
FOLDER_TEMPLATE_DATASET = FOLDER / "hasil_template_dataset"
FOLDER_TEMPLATE_FONT = FOLDER / "hasil_template_font"   # hanya untuk dilihat/diperiksa
FOLDER_HASIL = FOLDER / "hasil_deteksi"
EKSTENSI_FOTO = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
# =========================================================


# ---------------------------------------------------------------- pengolahan citra dasar
def normalisasi(biner):
    """[Langkah 3.2] Resize citra karakter hasil segmentasi ke ukuran 42 x 24.

    Jurnal: ukuran citra target harus SAMA dengan ukuran citra template di basis data, karena template
    matching membandingkan piksel pada koordinat yang sama (hal. 18, sebelum Gambar 5). Input flowchart
    Gambar 5 adalah "Citra dengan ukuran [42 24]" = keluaran fungsi ini.
    Catatan: karakter dipotong pas dulu (crop), lalu ditaruh di kanvas 42x24 tanpa mengubah rasio.
    Fungsi yang sama dipakai untuk template dataset, template font, dan karakter dari kamera,
    sehingga ketiganya berukuran sama (42 tinggi x 24 lebar).
    """
    y, x = np.nonzero(biner)
    if len(x) == 0:
        return np.zeros((TINGGI, LEBAR), np.uint8)
    potong = biner[y.min():y.max() + 1, x.min():x.max() + 1]  # crop pas karakter
    h, w = potong.shape
    hb = TINGGI - 2
    # regangkan selebar kanvas; karakter sangat ramping (1, I) tidak diregangkan
    wb = LEBAR - 2 if w / h > 0.4 else max(1, round(w * hb / h))
    kecil = cv2.resize(potong, (wb, hb), interpolation=cv2.INTER_AREA)
    kanvas = np.zeros((TINGGI, LEBAR), np.uint8)
    atas, kiri = (TINGGI - hb) // 2, (LEBAR - wb) // 2
    kanvas[atas:atas + hb, kiri:kiri + wb] = kecil
    return kanvas


def korelasi(a, b):
    """Nilai korelasi dua citra berukuran sama (setara corr2 pada MATLAB).

    Flowchart Gambar 5, kotak "Menghitung Nilai Korelasi Citra Template" dan
    "Mengkorelasikan Citra Template dengan Citra ke-N":
        r = sum((A-mA)(B-mB)) / sqrt(sum((A-mA)^2) * sum((B-mB)^2))
    A = citra target, B = citra template, mA dan mB = rata-rata piksel.
    Piksel dibandingkan pada koordinat yang sama. Hasil -1..1, makin dekat 1 makin mirip.
    """
    a = a.astype(float) - a.mean()
    b = b.astype(float) - b.mean()
    penyebut = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / penyebut) if penyebut else 0.0


def template_matching(karakter, templates):
    """Template matching correlation untuk SATU karakter, mengikuti flowchart Gambar 5 jurnal.

    Kotak/panah flowchart Gambar 5            -> baris kode di bawah
      Start                                   -> masuk fungsi
      Input "Citra dengan ukuran [42 24]"     -> parameter `karakter` (hasil normalisasi 42x24)
      "Inisialisasi hasil citra = N"          -> N = jumlah citra template; `matriks_korelasi` (N nilai)
      "Inisialisasi K = 1"                    -> K = 1
      "Memanggil Citra Template"              -> citra_template = templates[K-1]
      "Menghitung Nilai Korelasi Citra Template" dan
      "Mengkorelasikan Citra Template dengan Citra ke-N"
                                              -> korelasi(karakter, citra_template)
      Output "Matriks Nilai Korelasi"         -> matriks_korelasi[K-1] = nilai korelasi
      Keputusan "K = N ?"  Tidak -> K = K + 1 (ulangi), Ya -> End
                                              -> if K == N: break, else K += 1
    [Langkah 3.3] membandingkan dengan semua citra di basis data template.
    [Langkah 3.4] mengambil karakter template dengan nilai korelasi PALING BESAR.

    `templates` = daftar (karakter, citra 42x24). Keluaran: (karakter terbaik, nilai korelasinya).
    """
    N = len(templates)
    if N == 0:
        return "", -1.0
    matriks_korelasi = np.zeros(N)           # Inisialisasi hasil (N nilai korelasi)
    K = 1                                    # Inisialisasi K = 1
    while True:
        citra_template = templates[K - 1][1]                      # Memanggil citra template ke-K
        matriks_korelasi[K - 1] = korelasi(karakter, citra_template)  # Hitung/kolerasikan -> matriks
        if K == N:                           # Keputusan K = N ?  Ya -> End
            break
        K = K + 1                            # Tidak -> K = K + 1, kembali menghitung korelasi
    terbaik = int(np.argmax(matriks_korelasi))   # [Langkah 3.4] korelasi terbesar
    return templates[terbaik][0], float(matriks_korelasi[terbaik])


# ---------------------------------------------------------------- TEMPLATE 1: FONT FE-SCHRIFT
def cari_font(argumen=()):
    """Cari file font FE-Schrift: dari --font=..., konstanta FONT_FE, atau folder program."""
    for a in argumen:
        if a.startswith("--font="):
            p = Path(a[7:].strip('"'))
            return p if p.exists() else None
    if FONT_FE and Path(FONT_FE).exists():
        return Path(FONT_FE)
    for f in sorted(FOLDER.iterdir()):
        nama = f.stem.lower().replace("-", "").replace("_", "").replace(" ", "")
        if f.suffix.lower() in (".ttf", ".otf") and ("feschrift" in nama or "fefont" in nama):
            return f
    return None


def template_font_fe(berkas_font):
    """Buat BASIS DATA TEMPLATE ke-2 dari font FE-Schrift: A-Z dan 0-9, tiap karakter 42x24.

    Jurnal (hal. 18): basis data template berisi 36 karakter (26 huruf A-Z + 10 angka 0-9).
    Tiap huruf dirender dari font, dibinerkan, dipotong pas ke karakter, lalu di-resize 42x24
    (normalisasi) agar ukurannya sama dengan citra target. [TAMBAHAN] 3 ketebalan goresan
    (normal, tebal, tebal2) supaya tahan terhadap perbedaan tebal tipis karakter di kamera.
    """
    font = ImageFont.truetype(str(berkas_font), 160)
    FOLDER_TEMPLATE_FONT.mkdir(exist_ok=True)
    for lama in FOLDER_TEMPLATE_FONT.glob("*.png"):  # buat ulang dari awal
        lama.unlink()
    data = []
    for c in KARAKTER:
        for nama, tebal in (("normal", 0), ("tebal", 3), ("tebal2", 6)):
            # kanvas dihitung dari ukuran huruf sebenarnya supaya tidak terpotong, apa pun metrik font
            kiri, atas, kanan, bawah = font.getbbox(c, stroke_width=tebal)
            img = Image.new("L", (max(1, kanan - kiri) + 40, max(1, bawah - atas) + 40), 0)
            ImageDraw.Draw(img).text((20 - kiri, 20 - atas), c, font=font, fill=255,
                                     stroke_width=tebal, stroke_fill=255)
            biner = cv2.threshold(np.asarray(img), 127, 255, cv2.THRESH_BINARY)[1]
            if not biner.any():
                continue  # font tidak punya karakter ini
            citra = normalisasi(biner)
            data.append((c, citra))
            cv2.imwrite(str(FOLDER_TEMPLATE_FONT / f"{c}_{nama}.png"), citra)
    return data


def muat_template_font(berkas_font, paksa=False):
    """Muat template font dari folder hasil_template_font (gambar 42x24 per karakter).

    Folder dibuat dari file font jika masih kosong atau paksa=True (--bangun).
    Sama seperti template dataset: yang dipakai untuk pencocokan adalah gambar di folder.
    """
    berkas = sorted(FOLDER_TEMPLATE_FONT.glob("*.png")) if FOLDER_TEMPLATE_FONT.exists() else []
    if paksa or not berkas:
        template_font_fe(berkas_font)
        berkas = sorted(FOLDER_TEMPLATE_FONT.glob("*.png"))
    data = []
    for f in berkas:
        gray = _baca_gray(f)
        if gray is None or f.stem[0].upper() not in KARAKTER:
            continue
        data.append((f.stem[0].upper(), cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)[1]))
    return data


# ---------------------------------------------------------------- segmentasi (dipakai kamera dan dataset)
def cari_baris(biner):
    """[Langkah 2.4 dan 2.5] Hapus bagian citra biner yang bukan karakter, lalu beri label.

    - Pelabelan (2.5): connectedComponentsWithStats memberi nomor tiap objek putih. Jurnal: jumlah
      label = jumlah karakter yang terdeteksi pada plat.
    - Penghapusan noise (2.4): objek dibuang jika terlalu kecil, menempel tepi citra, bentuknya tidak
      mirip karakter, atau tidak sejajar/tidak sama tinggi dengan karakter lain (deretan karakter).
      Jurnal (hal. 24): objek kecil diabaikan dengan ambang jumlah piksel; di sini ambangnya
      berupa tinggi minimum dan rasio lebar-tinggi.
    Hasil: citra label dan daftar deretan kandidat (tiap deretan = 2-10 kotak karakter).
    """
    H, W = biner.shape
    n, label, stat, _ = cv2.connectedComponentsWithStats(biner)  # pelabelan komponen
    calon = []
    for i in range(1, n):
        x, y, w, h, luas = stat[i]
        menempel_tepi = x <= 0 or y <= 0 or x + w >= W or y + h >= H
        if (not menempel_tepi and h >= max(12, 0.12 * H) and 0.08 * h <= w <= 1.2 * h
                and 0.15 <= luas / (w * h) <= 0.95):
            calon.append((x, y, w, h, i))
    if len(calon) > 80:  # foto berisik: ambil 80 objek tertinggi saja supaya tidak lambat
        calon = sorted(calon, key=lambda c: -c[3])[:80]
    baris = []
    for acuan in calon:
        _, ay, _, ah, _ = acuan
        satu = sorted(c for c in calon if 0.75 * ah <= c[3] <= 1.3 * ah
                      and abs((c[1] + c[3] / 2) - (ay + ah / 2)) <= 0.35 * ah)
        if 2 <= len(satu) <= 10 and satu not in baris:
            baris.append(satu)
    return label, baris


def segmentasi(gray, templates):
    """[Langkah 2.3, 2.4, 2.5 dan 3.1] Binerisasi, hapus bukan karakter, beri label, segmentasi.

    - 2.3 ubah citra grayscale ke citra biner (nilai piksel hanya 0 dan 1/255).
      [TAMBAHAN] dicoba 4 cara (Otsu dan adaptif, plat gelap dan plat terang); dipilih deretan yang
      paling mirip karakter berdasarkan nilai korelasi terhadap template (template font).
    - 2.4 dan 2.5 dilakukan oleh cari_baris().
    - 3.1 segmentasi: hanya objek berlabel yang lolos yang dipertahankan, urut dari kiri ke kanan.
    Hasil: citra biner bersih dan daftar kotak (x, y, lebar, tinggi) tiap karakter.
    """
    blok = max(15, gray.shape[0] // 3) | 1
    pilihan = []
    for jenis in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):  # plat hitam & plat putih
        pilihan.append(cv2.threshold(gray, 0, 255, jenis + cv2.THRESH_OTSU)[1])
        geser = -10 if jenis == cv2.THRESH_BINARY else 10
        pilihan.append(cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, jenis, blok, geser))

    M = _matriks_template(templates)  # perhitungan korelasi versi cepat (hanya untuk memilih deretan)
    terbaik, skor_terbaik = (pilihan[0], []), 0.0
    for biner in pilihan:
        label, semua_baris = cari_baris(biner)
        for baris in semua_baris:
            skor = 0.0
            for x, y, w, h, i in baris:
                citra = np.where(label[y:y + h, x:x + w] == i, 255, 0).astype(np.uint8)
                nilai = _korelasi_maks(normalisasi(citra), M)
                skor += max(0.0, nilai - 0.7) * h  # karakter besar & mirip diutamakan
            if skor > skor_terbaik:
                bersih = np.zeros_like(biner)
                for *_, i in baris:
                    bersih[label == i] = 255
                terbaik, skor_terbaik = (bersih, [c[:4] for c in baris]), skor
    return terbaik


_CACHE_M = {"ref": None, "n": -1, "M": None}


def _matriks_template(templates):
    """Template dinormalkan (rata-rata 0, panjang 1) menjadi satu matriks, disimpan sementara.

    Dipakai HANYA untuk memilih deretan karakter saat segmentasi (bukan untuk mengenali huruf).
    Korelasi dua citra = perkalian titik dua vektor yang sudah dinormalkan, hasilnya sama dengan
    korelasi(), tetapi dihitung untuk semua template sekaligus sehingga jauh lebih cepat.
    """
    if _CACHE_M["ref"] is not templates or _CACHE_M["n"] != len(templates):
        M = np.array([t[1].astype(np.float32).ravel() for t in templates]).reshape(len(templates), -1)
        M -= M.mean(axis=1, keepdims=True)
        panjang = np.linalg.norm(M, axis=1, keepdims=True)
        panjang[panjang == 0] = 1
        _CACHE_M.update(ref=templates, n=len(templates), M=M / panjang)
    return _CACHE_M["M"]


def _korelasi_maks(citra, M):
    """Korelasi terbesar antara `citra` (42x24) dan semua template pada matriks M."""
    if len(M) == 0:
        return 0.0
    a = citra.astype(np.float32).ravel()
    a -= a.mean()
    panjang = float(np.linalg.norm(a))
    return float((M @ a).max() / panjang) if panjang else 0.0


def segmentasi_berlabel(gray, n_karakter):
    """Khusus dataset: label memberi tahu jumlah karakter, jadi pilih deretan yang jumlahnya pas.

    Dipakai sebagai cadangan kalau segmentasi biasa (yang memakai template font) tidak menemukan
    deretan karakter. Hasil: (citra biner, kotak) atau (None, []).
    """
    blok = max(15, gray.shape[0] // 3) | 1
    pilihan = []
    for jenis in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        pilihan.append(cv2.threshold(gray, 0, 255, jenis + cv2.THRESH_OTSU)[1])
        geser = -10 if jenis == cv2.THRESH_BINARY else 10
        pilihan.append(cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, jenis, blok, geser))
    terbaik, tinggi_terbaik = (None, []), 0
    for biner in pilihan:
        label, semua = cari_baris(biner)
        for baris in semua:
            if len(baris) != n_karakter:
                continue
            tinggi = sum(c[3] for c in baris)  # deretan paling besar diutamakan
            if tinggi > tinggi_terbaik:
                bersih = np.zeros_like(biner)
                for *_, i in baris:
                    bersih[label == i] = 255
                terbaik, tinggi_terbaik = (bersih, [c[:4] for c in baris]), tinggi
    return terbaik


def luruskan(biner, kotak):
    """[TAMBAHAN, tidak ada di jurnal] Putar citra supaya deretan karakter mendatar.

    Jurnal (hal. 23-24) menyebut plat harus tegak lurus kamera dan menyarankan projective
    transformation untuk plat miring; ini versi sederhananya (rotasi mengikuti garis karakter).
    """
    if len(kotak) < 3:
        return biner, kotak
    tengah = [(x + w / 2, y + h / 2) for x, y, w, h in kotak]
    miring = np.polyfit([p[0] for p in tengah], [p[1] for p in tengah], 1)[0]
    sudut = float(np.degrees(np.arctan(miring)))
    if not 1.5 < abs(sudut) < 20:
        return biner, kotak
    H, W = biner.shape
    matriks = cv2.getRotationMatrix2D((W / 2, H / 2), sudut, 1)
    putar = cv2.warpAffine(biner, matriks, (W, H), flags=cv2.INTER_LINEAR)
    putar = cv2.threshold(putar, 127, 255, cv2.THRESH_BINARY)[1]
    _, semua = cari_baris(putar)
    if not semua:
        return biner, kotak
    baris = max(semua, key=len)
    if len(baris) < len(kotak):
        return biner, kotak
    return putar, [b[:4] for b in baris]


def tegakkan(biner, kotak):
    """[Langkah 3.1 + TAMBAHAN] Potong (segmentasi) tiap karakter dan hilangkan kemiringan hurufnya.

    Memisahkan karakter berdasarkan kotak hasil pelabelan (langkah 3.1). Koreksi geser (shear)
    kemiringan huruf akibat sudut kamera adalah tambahan di luar jurnal.
    """
    potongan = [biner[y:y + h, x:x + w] for x, y, w, h in kotak]  # crop per karakter

    def geser(citra, s):
        h, w = citra.shape
        tambah = int(abs(s) * h) + 2
        matriks = np.float32([[1, s, tambah - s * h / 2], [0, 1, 0]])
        return cv2.warpAffine(citra, matriks, (w + 2 * tambah, h))

    def ketajaman(s):  # makin tegak garisnya, makin besar nilainya
        return sum(float((geser(p, s).sum(axis=0, dtype=float) ** 2).sum()) for p in potongan)

    terbaik = max(np.linspace(-0.35, 0.35, 29), key=ketajaman)
    return [geser(p, terbaik) for p in potongan]


# ---------------------------------------------------------------- TEMPLATE 2: DATASET
def _baca_gray(path):
    """Baca foto sebagai grayscale (aman untuk path Windows dengan spasi/unicode)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


def _baca_label():
    """Baca CSV label -> daftar (nama file tanpa ekstensi, teks plat huruf besar tanpa spasi)."""
    with open(DATASET_CSV, newline="", encoding="utf-8-sig") as f:
        baris = list(csv.reader(f))
    if len(baris) < 2:
        return []
    kepala = baris[0]

    def pilih(kunci):
        for k in kepala:
            if any(s in k.lower() for s in kunci):
                return k
        return None

    kf = KOLOM_FILE or pilih(["file", "image", "img", "path", "foto", "name"]) or kepala[0]
    kp = KOLOM_PLAT or pilih(["plate", "plat", "text", "nomor", "label"]) or kepala[-1]
    print(f"[dataset] kolom file: {kf} | kolom plat: {kp}")
    i_f, i_p = kepala.index(kf), kepala.index(kp)
    hasil = []
    for r in baris[1:]:
        if len(r) <= max(i_f, i_p) or not r[i_p].strip():
            continue
        hasil.append((Path(r[i_f].replace("\\", "/")).stem, "".join(r[i_p].upper().split())))
    return hasil


def bangun_template_dataset(templates_font, lapor=print):
    """Segmentasi foto dataset; jika jumlah karakter = panjang label, simpan tiap karakter
    (ukuran 42x24) ke folder template dataset dengan nama <KARAKTER>_<no>.png."""
    if not (DATASET_DIR.exists() and DATASET_CSV.exists()):
        print(f"[dataset] folder/CSV tidak ditemukan:\n  {DATASET_DIR}\n  {DATASET_CSV}")
        return 0
    foto = {p.stem: p for p in DATASET_DIR.rglob("*") if p.suffix.lower() in EKSTENSI_FOTO}
    label = _baca_label()
    FOLDER_TEMPLATE_DATASET.mkdir(exist_ok=True)
    for lama in FOLDER_TEMPLATE_DATASET.glob("*.png"):
        lama.unlink()
    jumlah = dict.fromkeys(KARAKTER, 0)
    # ---- diagnosis awal: apakah nama file di CSV cocok dengan foto di folder? ----
    cocok = sum(1 for nama, _ in label if nama in foto)
    print(f"[dataset] foto di folder: {len(foto)} | baris label: {len(label)} | label yang punya foto: {cocok}")
    if cocok == 0:
        print("[dataset] TIDAK ADA nama di CSV yang cocok dengan foto. Contoh nama CSV:",
              [n for n, _ in label[:3]], "| contoh nama foto:", list(foto)[:3])
        print("          -> periksa KOLOM_FILE (kolom nama file) dan DATASET_DIR.")
        return 0

    dipakai = proses = cadangan = 0
    t0 = time.time()
    gagal ={"label_tidak_valid": 0, "foto_tidak_terbaca": 0, "jumlah_karakter_beda": 0}
    contoh_tolak = []
    debug = FOLDER / "debug_dataset"
    for n, (nama, plat) in enumerate(label, 1):
        if n % 10 == 0:
            lapor(f"Membangun template dataset {n}/{len(label)}")
        if proses >= MAKS_FOTO_DATASET:
            break
        if nama not in foto:
            continue
        if not plat.isalnum():
            gagal["label_tidak_valid"] += 1
            continue
        if all(jumlah.get(c, MAKS_PER_KARAKTER) >= MAKS_PER_KARAKTER for c in plat):
            continue
        gray = _baca_gray(foto[nama])
        if gray is None:
            gagal["foto_tidak_terbaca"] += 1
            continue
        proses += 1
        if proses % 10 == 0:
            print(f"[dataset] {proses} foto diproses ({time.time() - t0:.0f} dtk), dipakai {dipakai}")
        if gray.shape[1] > LEBAR_MAKS_DATASET:  # foto besar diperkecil: jauh lebih cepat
            s = LEBAR_MAKS_DATASET / gray.shape[1]
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        biner, kotak = segmentasi(gray, templates_font)
        biner, kotak = luruskan(biner, kotak)
        if len(kotak) != len(plat):  # cadangan: pilih deretan yang jumlahnya sama dengan label
            b2, k2 = segmentasi_berlabel(gray, len(plat))
            if len(k2) == len(plat):
                biner, kotak = luruskan(b2, k2)
                cadangan += 1
        if len(kotak) != len(plat):  # tetap tidak cocok -> jangan dipakai
            gagal["jumlah_karakter_beda"] += 1
            if len(contoh_tolak) < 5:
                contoh_tolak.append((nama, plat, len(kotak)))
                debug.mkdir(exist_ok=True)
                cv2.imwrite(str(debug / f"{nama}_otsu.png"),
                            cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
            continue
        dipakai += 1
        for c, asli in zip(plat, tegakkan(biner, kotak)):
            if c in jumlah and jumlah[c] < MAKS_PER_KARAKTER:
                jumlah[c] += 1
                cv2.imwrite(str(FOLDER_TEMPLATE_DATASET / f"{c}_{jumlah[c]:03d}.png"), normalisasi(asli))
    total = sum(jumlah.values())
    print(f"[dataset] foto diproses: {proses} | dipakai: {dipakai} (dengan segmentasi cadangan: {cadangan})")
    print(f"[dataset] ditolak: {gagal}")
    for nama, plat, ditemukan in contoh_tolak:
        print(f"          contoh ditolak: {nama} label={plat} ({len(plat)} karakter), terdeteksi {ditemukan}")
    if contoh_tolak:
        print(f"          citra biner contoh ditolak disimpan di: {debug}")
    print(f"[dataset] template tersimpan: {total} | karakter tanpa template: "
          + ("".join(c for c in KARAKTER if jumlah[c] == 0) or "-"))
    return total


def muat_template_dataset(templates_font, paksa=False, lapor=print):
    """Muat template dataset dari folder; bangun dulu jika folder kosong atau paksa=True."""
    berkas = sorted(FOLDER_TEMPLATE_DATASET.glob("*.png")) if FOLDER_TEMPLATE_DATASET.exists() else []
    if paksa or not berkas:
        bangun_template_dataset(templates_font, lapor)
        berkas = sorted(FOLDER_TEMPLATE_DATASET.glob("*.png"))
    data = []
    for f in berkas:
        gray = _baca_gray(f)
        if gray is None or f.stem[0].upper() not in KARAKTER:
            continue
        data.append((f.stem[0].upper(), cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)[1]))
    return data


# ---------------------------------------------------------------- pencocokan dua sumber
def saring(templates, hanya_angka):
    """Pilih template angka saja (hanya_angka=True) atau huruf saja (False), sesuai format plat
    huruf - angka - huruf (jurnal hal. 21), agar O/0 dan B/8 tidak tertukar."""
    return [t for t in templates if t[0].isdigit() == hanya_angka]


def cocokkan_karakter(karakter, tmpl_dataset, tmpl_font):
    """[Langkah 3.3 dan 3.4] Cocokkan SATU karakter ke dua basis data template secara bertahap.

    Tahap 1: jalankan template_matching() (flowchart Gambar 5) ke template DATASET.
             Jika korelasi terbaik >= AMBANG_DATASET (0,8) -> hasil dataset dipakai.
    Tahap 2: jika korelasi < 0,8 (template dataset kurang cocok), jalankan template_matching()
             (flowchart Gambar 5 lagi) ke template FONT FE-Schrift dan pakai hasilnya.
    [TAMBAHAN] jurnal hanya memakai satu basis data; aturan dua tahap ini dari desain program ini.
    Keluaran: (karakter, nilai korelasi, sumber template "dataset" atau "font").
    """
    if tmpl_dataset:
        huruf, nilai = template_matching(karakter, tmpl_dataset)
        if nilai >= AMBANG_DATASET:
            return huruf, nilai, "dataset"
    huruf, nilai = template_matching(karakter, tmpl_font)
    return huruf, nilai, "font"


def koreksi(huruf, citra):
    """[TAMBAHAN, tidak ada di jurnal] Periksa ciri bentuk untuk pasangan yang sering tertukar.

    Dilakukan SETELAH template matching, hanya untuk 6/8/9, A/D dan O/Q (jurnal hal. 21 mencatat
    kelemahan template matching pada karakter yang mirip, mis. W dan U).
    """
    y, x = np.nonzero(citra > 127)
    if len(x) == 0:
        return huruf
    k = np.uint8(citra[y.min():y.max() + 1, x.min():x.max() + 1] > 127) * 255
    h, w = k.shape
    if huruf == "8":  # 8 punya lubang atas dan bawah, 6 hanya bawah, 9 hanya atas
        kontur, silsilah = cv2.findContours(k, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        lubang = []
        for c, info in zip(kontur, silsilah[0]):
            if info[3] >= 0 and cv2.contourArea(c) > 0.02 * h * w:
                _, atas, _, tinggi = cv2.boundingRect(c)
                lubang.append((atas + tinggi / 2) / h)
        if len(lubang) == 1:
            return "6" if lubang[0] > 0.55 else "9" if lubang[0] < 0.45 else huruf
    if huruf in ("D", "O", "Q", "R", "B"):  # A meruncing di atas, huruf lain ini lebar
        kolom = np.nonzero(k[:max(2, int(0.1 * h))].any(axis=0))[0]
        if len(kolom) and kolom[-1] - kolom[0] + 1 < 0.55 * w:
            return "A"
    if huruf in "OQ0" and huruf.isalpha():  # ekor Q membuat kanan bawah lebih penuh
        bawah = k[int(0.65 * h):]
        kiri = np.count_nonzero(bawah[:, :w // 2])
        kanan = np.count_nonzero(bawah[:, w - w // 2:])
        return "Q" if kanan > 1.2 * kiri else "O"
    return huruf


def kelompokkan(kotak):
    """Pisahkan karakter jadi 3 bagian: huruf awal, angka, huruf akhir (berdasarkan jarak spasi).

    Jurnal (hal. 21): citra dibagi tiga bagian supaya karakter huruf awal dan akhir hanya
    dibandingkan dengan template huruf, dan bagian angka hanya dengan template angka
    (mengurangi tertukarnya '0' dengan 'O'). Pemisahan template dilakukan oleh saring().
    """
    grup = [[], [], []]
    nomor = 0
    for i, (x, y, w, h) in enumerate(kotak):
        if i:
            xs, ys, ws, hs = kotak[i - 1]
            if x - (xs + ws) > 0.35 * h:
                nomor = min(nomor + 1, 2)
        grup[nomor].append((x, y, w, h))
    return grup


def potong_grup(citra, grup):
    """Crop satu kelompok karakter (untuk ditampilkan di GUI)."""
    if not grup:
        return None
    x1, y1 = min(k[0] for k in grup), min(k[1] for k in grup)
    x2 = max(k[0] + k[2] for k in grup)
    y2 = max(k[1] + k[3] for k in grup)
    return cv2.copyMakeBorder(citra[y1:y2, x1:x2], 4, 4, 4, 4, cv2.BORDER_CONSTANT)


def area_kotak(frame):
    """Area yang dibaca (crop ROI): hampir selebar layar, supaya plat tidak terpotong."""
    H, W = frame.shape[:2]
    w = int(W * 0.96)
    h = min(int(w * 0.45), H)
    return (W - w) // 2, (H - h) // 2, w, h


def gambar_bidikan(frame):
    """Kotak panduan seukuran plat. Area yang dibaca sedikit lebih luas dari kotak ini."""
    H, W = frame.shape[:2]
    w = int(W * 0.72)
    h = min(int(w / 2.6), H)
    x, y = (W - w) // 2, (H - h) // 2
    tebal = max(3, W // 180)  # cukup tebal agar garis tidak putus saat diperkecil
    pjg = h // 4
    for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1),
                           (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
        cv2.line(frame, (cx, cy), (cx + dx * pjg, cy), (0, 255, 0), tebal, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * pjg), (0, 255, 0), tebal, cv2.LINE_AA)


def buka_kamera(sumber):
    """Buka kamera dengan beberapa cara (DirectShow, Media Foundation, bawaan).

    Jika nomor kamera tidak bisa dibuka, coba nomor 0-3. Hasil: (objek kamera, nomor) atau (None, None).
    """
    if isinstance(sumber, int):
        kandidat = list(dict.fromkeys([sumber, 0, 1, 2, 3]))
        backend = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:  # alamat DroidCam / file video
        kandidat, backend = [sumber], [cv2.CAP_ANY]
    for nomor in kandidat:
        for b in backend:
            kam = cv2.VideoCapture(nomor, b)
            if kam.isOpened():
                for _ in range(10):  # beberapa kamera butuh beberapa frame untuk "pemanasan"
                    ok, _frame = kam.read()
                    if ok:
                        print(f"[kamera] terbuka: nomor {nomor}, backend {b}")
                        return kam, nomor
                    time.sleep(0.1)
            kam.release()
    return None, None


def simpan(roi, hasil):
    """Simpan gambar capture, tiap karakter, dan teks hasil ke folder hasil_deteksi."""
    FOLDER_HASIL.mkdir(exist_ok=True)
    nama = "kamera_" + time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(str(FOLDER_HASIL / f"{nama}.png"), roi)
    baris = []
    for i, (citra, huruf, nilai, sumber) in enumerate(hasil, 1):
        cv2.imwrite(str(FOLDER_HASIL / f"{nama}_karakter{i}_{huruf}.png"), citra)
        baris.append(f"Karakter {i}: {huruf}  (korelasi = {nilai:.3f}, template {sumber})")
    baris.append("Plat terdeteksi: " + "".join(h for _, h, _, _ in hasil))
    (FOLDER_HASIL / f"{nama}_hasil.txt").write_text("\n".join(baris) + "\n", encoding="utf-8")
    print("\n".join(baris))


# ---------------------------------------------------------------- GUI
class Aplikasi:
    """Tampilan GUI mengikuti Gambar 11 pada jurnal.

    Jendela bisa diperbesar (tombol maximize / tarik tepi / F11 layar penuh);
    seluruh isi ikut membesar dengan rasio tetap.
    """

    RANCANGAN = (953, 633)  # ukuran dasar tata letak
    AXES = {1: (300, 50, 440, 380), 4: (24, 50, 250, 200),
            5: (24, 275, 78, 90), 6: (110, 275, 78, 90), 7: (196, 275, 78, 90),
            8: (24, 385, 250, 190)}

    def __init__(self, jendela, nomor_kamera, berkas_font, bangun=False):
        print("[1] membuat jendela")
        self.jendela = jendela
        jendela.title("Plate Recognition - versi 7")
        jendela.geometry("953x633")
        jendela.minsize(480, 320)
        jendela.state("zoomed") if sys.platform.startswith("win") else None
        self.kanvas = tk.Canvas(jendela, bg="#d8ecc8", highlightthickness=0)
        self.kanvas.pack(fill="both", expand=True)
        self.skala, self.ox, self.oy = 1.0, 0.0, 0.0
        self.elemen = []   # (jenis, id, (x, y, w, h), widget, font) pada ukuran dasar
        self.citra = {}    # citra terakhir tiap kotak, ditampilkan ulang saat ukuran berubah
        self.foto = {}

        self.label(400, 10, 260, 28, "Plate Recognition", ("Arial", 13), "#2e6b2f")
        self.label(24, 18, 250, 24, "Hasil Capture")
        self.gambar = {}
        for no, (x, y, w, h) in self.AXES.items():
            kotak = self.kanvas.create_rectangle(0, 0, 1, 1, fill="white",
                                                 outline="#e0a800", width=2)
            self.elemen.append(("rect", kotak, (x, y, w, h), None, None))
            self.gambar[no] = self.kanvas.create_image(0, 0)
            self.elemen.append(("img", self.gambar[no], (x, y, w, h), None, None))

        # tombol di bawah kotak kamera
        self.tombol("Start", 400, 455, 100, 50, self.capture)
        self.tombol("Exit", 540, 455, 100, 50, self.keluar)
        self.tombol("template matching", 400, 515, 240, 36, self.cocokkan)

        # kanan atas: dua kotak Timer dan Status
        self.label(760, 50, 175, 20, "Timer", ("Arial", 9, "bold"))
        self.teks_timer = self.label(760, 72, 175, 45, "0", ("Arial", 12))
        self.label(760, 130, 175, 20, "Status", ("Arial", 9, "bold"))
        self.teks_status = self.label(760, 152, 175, 45, "0", ("Arial", 11))

        # kanan bawah: hasil plat
        self.label(760, 440, 175, 24, "Hasil", ("Arial", 11, "bold"))
        self.teks_plat = self.label(760, 468, 175, 90, "", ("Arial", 20, "bold"), "#2e6b2f")

        self.penuh = False
        jendela.bind("<F11>", self.layar_penuh)
        jendela.bind("<Escape>", lambda e: self.layar_penuh(False))
        self.kanvas.bind("<Configure>", self.susun)
        jendela.protocol("WM_DELETE_WINDOW", self.keluar)

        self.frame = None
        self.data = None  # hasil capture terakhir
        self.kamera = None
        self.jadwal = None

        self.tmpl_font, self.tmpl_dataset = [], []
        self.siap = False          # True setelah template FONT siap (tombol sudah bisa dipakai)
        self.selesai = False       # True setelah template DATASET juga selesai dimuat
        self.pesan = "Membuka kamera..."
        self._pesan_tampil = None
        self.gagal_baca = 0
        self.jadwal2 = None

        # 1) tampilkan jendela dan buka KAMERA dulu supaya video langsung jalan
        self.teks_status.config(text=self.pesan)
        self.susun()
        jendela.update()
        print("[2] membuka kamera", nomor_kamera)
        self.kamera, dipakai = buka_kamera(nomor_kamera)
        if self.kamera is None:
            print("[2] kamera GAGAL dibuka")
            messagebox.showerror(
                "Kamera",
                f"Kamera {nomor_kamera} tidak bisa dibuka.\n\n"
                "Periksa: (1) kamera tidak sedang dipakai aplikasi lain (Zoom, Teams, browser),\n"
                "(2) Windows Settings > Privacy > Camera: izinkan aplikasi desktop,\n"
                "(3) coba nomor lain: python run.py 1\n"
                "(4) untuk HP: pakai alamat DroidCam, mis. http://192.168.1.5:4747/video")
        elif dipakai != nomor_kamera:
            print(f"[2] nomor {nomor_kamera} gagal, memakai kamera nomor {dipakai}")
        self.perbarui_video()

        # 2) template dimuat di latar belakang (membangun template dataset bisa lama)
        print("[3] memuat template di latar belakang")
        threading.Thread(target=self._muat_template, args=(berkas_font, bangun), daemon=True).start()
        self._pantau_template()

    def _set_pesan(self, teks):
        self.pesan = teks

    def _muat_template(self, berkas_font, bangun):
        """Dijalankan di thread terpisah: muat template font, lalu template dataset.

        Template font cepat, jadi tombol Start dan template matching langsung bisa dipakai (hanya
        template font dulu). Template dataset boleh lebih lama; begitu selesai, otomatis dipakai
        lebih dulu (dataset, lalu font jika korelasi < 0,8).
        """
        try:
            self.pesan = "Memuat template font..."
            print("[3] template font FE-Schrift:", berkas_font)
            font = muat_template_font(berkas_font, paksa=bangun)
            if not font:
                raise RuntimeError("Template font KOSONG: font tidak punya karakter A-Z/0-9 atau gagal "
                                   f"dirender. Periksa isi folder {FOLDER_TEMPLATE_FONT}")
            self.tmpl_font = font
            self.siap = True
            self.pesan = f"Font siap ({len(font)} template), memuat dataset..."
            print(f"[3] template font siap: {len(font)} template")
            ds = muat_template_dataset(font, paksa=bangun, lapor=self._set_pesan)
            self.tmpl_dataset = ds
            print(f"[4] siap: dataset {len(ds)} template | font {len(font)} template")
            self.pesan = f"Siap (dataset {len(ds)}, font {len(font)})"
            self.selesai = True
        except Exception:
            traceback.print_exc()
            self.pesan = "Gagal memuat template (lihat konsol)"

    def _pantau_template(self):
        """Tampilkan kemajuan pemuatan template: judul jendela (selalu) dan kotak Status (hasil akhir)."""
        if self.pesan != self._pesan_tampil:
            self._pesan_tampil = self.pesan
            self.jendela.title("Plate Recognition - " + self.pesan)
            if self.pesan.startswith(("Siap", "Gagal", "Font siap")):
                self.teks_status.config(text=self.pesan)
        if not self.selesai and not self.pesan.startswith("Gagal"):
            self.jadwal2 = self.jendela.after(200, self._pantau_template)

    def layar_penuh(self, nyala=None):
        self.penuh = (not self.penuh) if nyala is None else bool(nyala)
        self.jendela.attributes("-fullscreen", self.penuh)

    def susun(self, _event=None):
        """Sesuaikan posisi, ukuran, dan huruf seluruh isi dengan ukuran jendela."""
        W, H = self.kanvas.winfo_width(), self.kanvas.winfo_height()
        if W < 10 or H < 10:
            return
        rw, rh = self.RANCANGAN
        s = self.skala = min(W / rw, H / rh)
        self.ox, self.oy = (W - rw * s) / 2, (H - rh * s) / 2
        # garis kisi latar memenuhi seluruh kanvas
        self.kanvas.delete("kisi")
        langkah = 40 * s
        x = self.ox
        while x > 0:
            x -= langkah
        while x <= W:
            self.kanvas.create_line(x, 0, x, H, fill="#bddba8", tags="kisi")
            x += langkah
        y = self.oy
        while y > 0:
            y -= langkah
        while y <= H:
            self.kanvas.create_line(0, y, W, y, fill="#bddba8", tags="kisi")
            y += langkah
        self.kanvas.tag_lower("kisi")
        for jenis, id_, (x, y, w, h), widget, font in self.elemen:
            if jenis == "rect":
                self.kanvas.coords(id_, self.ox + x * s, self.oy + y * s,
                                   self.ox + (x + w) * s, self.oy + (y + h) * s)
            elif jenis == "img":
                self.kanvas.coords(id_, self.ox + (x + w / 2) * s, self.oy + (y + h / 2) * s)
            else:
                self.kanvas.coords(id_, self.ox + x * s, self.oy + y * s)
                self.kanvas.itemconfig(id_, width=w * s, height=h * s)
                widget.config(font=(font[0], max(6, round(font[1] * s)), *font[2:]))
        for no, citra in list(self.citra.items()):
            self.tampil(no, citra)

    def label(self, x, y, w, h, teks, font=("Arial", 9), warna="black"):
        """Buat teks pada kanvas. Mengembalikan label supaya isinya bisa diubah."""
        lbl = tk.Label(self.kanvas, text=teks, font=font, fg=warna, bg="#fffbe3")
        id_ = self.kanvas.create_window(x, y, window=lbl, anchor="nw", width=w, height=h)
        self.elemen.append(("win", id_, (x, y, w, h), lbl, font))
        return lbl

    def tombol(self, teks, x, y, w, h, perintah):
        """Buat tombol kuning pada kanvas."""
        font = ("Arial", 10, "bold")
        btn = tk.Button(self.kanvas, text=teks, font=font, command=perintah,
                        bg="#ffd93b", fg="#4a3b00", activebackground="#ffe97a",
                        relief="flat", cursor="hand2")
        id_ = self.kanvas.create_window(x, y, window=btn, anchor="nw", width=w, height=h)
        self.elemen.append(("win", id_, (x, y, w, h), btn, font))

    def tampil(self, no, citra):
        """Tampilkan citra pada kotak nomor `no` tanpa mengubah rasio."""
        if citra is None:
            self.citra.pop(no, None)
            self.kanvas.itemconfig(self.gambar[no], image="")
            return
        self.citra[no] = citra
        _, _, w, h = self.AXES[no]
        w, h = w * self.skala, h * self.skala
        skala = min((w - 4) / citra.shape[1], (h - 4) / citra.shape[0])
        ukuran = (max(1, int(citra.shape[1] * skala)), max(1, int(citra.shape[0] * skala)))
        _, png = cv2.imencode(".png", cv2.resize(citra, ukuran))
        self.foto[no] = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
        self.kanvas.itemconfig(self.gambar[no], image=self.foto[no])

    def perbarui_video(self):
        """Baca satu frame kamera, gambar siku hijau, tampilkan; ulangi tiap 30 ms."""
        ok, frame = self.kamera.read() if self.kamera is not None else (False, None)
        if ok:
            self.gagal_baca = 0
            self.frame = frame          # simpan untuk tombol Start
            layar = frame.copy()        # salinan agar siku hijau tidak ikut tersimpan
            gambar_bidikan(layar)
            self.tampil(1, layar)
        else:
            self.gagal_baca += 1
            if self.gagal_baca == 60 and self.siap:  # sekitar 2 detik tanpa gambar
                self.teks_status.config(text="Kamera tidak mengirim gambar")
        self.jadwal = self.jendela.after(30, self.perbarui_video)

    def capture(self):
        """Tombol Start = Gambar 2 (Start -> file citra digital -> Pre-processing citra digital).

        [Langkah 1] load gambar : frame terakhir dari kamera (jurnal: gambar dibaca real-time).
        [Langkah 2] pre-processing citra digital:
            2.1 krop bagian plat (ROI, area_kotak)
            2.2 ubah RGB ke grayscale        ([TAMBAHAN] ditambah blur Gaussian 3x3 pengurang noise)
            2.3 ubah grayscale ke biner      \\
            2.4 hapus bagian bukan karakter   > dikerjakan segmentasi()
            2.5 beri label tiap karakter     /
        [Langkah 3.1] segmentasi karakter berdasarkan label.
        Pengenalan karakter (kotak "Template Matching Correlation") dijalankan tombol berikutnya.
        """
        if self.frame is None:
            self.teks_status.config(text="Tidak ada kamera")
            return
        if not self.tmpl_font:
            self.teks_status.config(text="Template font belum siap, tunggu")
            return
        mulai = time.time()
        x, y, w, h = area_kotak(self.frame)
        roi = self.frame[y:y + h, x:x + w].copy()
        gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        biner, kotak = segmentasi(gray, self.tmpl_font)  # template font stabil untuk memilih deretan
        biner, kotak = luruskan(biner, kotak)
        self.data = (roi, biner, kotak)
        FOLDER_HASIL.mkdir(exist_ok=True)  # untuk memeriksa kalau tidak terbaca
        cv2.imwrite(str(FOLDER_HASIL / "cek_capture.png"), roi)
        cv2.imwrite(str(FOLDER_HASIL / "cek_biner.png"), biner)
        self.tampil(4, roi)
        for no, grup in zip((5, 6, 7), kelompokkan(kotak)):
            self.tampil(no, potong_grup(biner, grup))
        self.tampil(8, potong_grup(biner, kotak))
        self.teks_plat.config(text="")
        self.teks_timer.config(text=f"{time.time() - mulai:.3f} detik")
        # pengenalan dijalankan lewat tombol "template matching" (seperti paper)
        self.teks_status.config(text="Segmentasi selesai" if kotak else "Plat tidak terbaca")

    def cocokkan(self):
        """Tombol template matching = Gambar 2, kotak "Template Matching Correlation" -> End.

        [Langkah 3.2] tiap karakter hasil segmentasi di-resize 42 x 24 (normalisasi).
        [Langkah 3.3 dan 3.4] tiap karakter dicocokkan SATU PER SATU (jurnal: proses Gambar 5 diulang
            sebanyak jumlah label/karakter): dulu ke template dataset, jika korelasi < 0,8 ke template font.
        [Langkah 4] nomor plat teridentifikasi: karakter hasil tiap pencocokan digabung menjadi string.
        [Langkah 5] nomor ditampilkan pada GUI (kotak "Hasil") dan disimpan oleh simpan().
        """
        if not self.siap:
            self.teks_status.config(text="Template font belum siap, tunggu")
            return
        if not self.data or not self.data[2]:
            self.teks_status.config(text="Tekan Start dulu")
            return
        mulai = time.time()
        roi, biner, kotak = self.data
        hasil = []  # (citra karakter, huruf, korelasi, sumber template)
        grup = kelompokkan(kotak)             # huruf depan, angka, huruf belakang
        tegak = iter(tegakkan(biner, kotak))  # crop tiap karakter + koreksi kemiringan
        for nomor, isi in enumerate(grup):
            ds, ft = self.tmpl_dataset, self.tmpl_font
            if all(grup):  # format plat: huruf - angka - huruf
                ds, ft = saring(ds, nomor == 1), saring(ft, nomor == 1)
            for _ in isi:
                asli = next(tegak)
                karakter = normalisasi(asli)  # ubah ke 42x24
                huruf, nilai, sumber = cocokkan_karakter(karakter, ds, ft)
                hasil.append((karakter, koreksi(huruf, asli), nilai, sumber))
        teks = "".join(h for _, h, _, _ in hasil)
        rata = sum(n for _, _, n, _ in hasil) / len(hasil)
        dari_ds = sum(1 for *_, s in hasil if s == "dataset")
        self.teks_plat.config(text=teks)
        self.teks_timer.config(text=f"{time.time() - mulai:.3f} detik")
        self.teks_status.config(text=f"Selesai r={rata:.2f} (dataset {dari_ds}, font {len(hasil) - dari_ds})")
        simpan(roi, hasil)

    def keluar(self):
        for id_ in (self.jadwal, self.jadwal2):
            if id_:
                self.jendela.after_cancel(id_)
        if self.kamera is not None:
            self.kamera.release()
        self.jendela.destroy()


def main():
    argumen = sys.argv[1:]
    bangun = "--bangun" in argumen
    posisi = [a for a in argumen if not a.startswith("--")]
    sumber = posisi[0] if posisi else SUMBER_KAMERA
    if str(sumber).isdigit():
        sumber = int(sumber)  # nomor kamera; selain angka dianggap alamat DroidCam

    berkas_font = cari_font(argumen)
    if berkas_font is None:
        pesan = ("File font FE-Schrift tidak ditemukan.\n\nLetakkan file .ttf/.otf FE-Schrift di folder "
                 f"program:\n{FOLDER}\natau jalankan dengan  --font=D:\\lokasi\\FE-Schrift.ttf")
        print(pesan)
        akar = tk.Tk()
        akar.withdraw()
        messagebox.showerror("Font tidak ditemukan", pesan)
        return

    jendela = tk.Tk()          # buat jendela utama Tkinter
    Aplikasi(jendela, sumber, berkas_font, bangun)
    jendela.mainloop()


if __name__ == "__main__":
    main()