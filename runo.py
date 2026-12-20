"""Pengenalan plat nomor dengan template matching (korelasi), mengikuti paper Sarief dkk. (2019).

Pemakaian:  python run.py                 (kamera sesuai SUMBER_KAMERA)
            python run.py 1               (kamera nomor 1 / alamat DroidCam)
            python run.py --bangun        (paksa bangun ulang template dataset dan font)
            python run.py --font=D:\\lokasi\\FE-Schrift.ttf

Alur (sama dengan paper):
  Tombol Start              : capture -> crop -> grayscale -> binerisasi -> hapus bagian bukan
                              karakter -> pelabelan -> segmentasi karakter
  Tombol template matching  : resize 42x24 -> korelasi dengan semua template (K = 1..N)
                              -> ambil korelasi terbesar -> string plat

Dua kelompok template (basis data template):
  1. template DATASET : karakter hasil potongan foto plat di folder dataset (folder hasil_template_dataset)
  2. template FONT    : karakter dari font FE-Schrift saja (folder hasil_template_font)
Setiap karakter dicocokkan dulu dengan template dataset. Kalau korelasi terbaiknya masih di
bawah AMBANG_DATASET (tidak bisa dicocokkan), karakter itu dicocokkan dengan template font.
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

# KAMERA: nomor kamera (0, 1, 2) atau alamat DroidCam, contoh "http://192.168.1.5:4747/video"
SUMBER_KAMERA = 0

# DATASET (foto plat + CSV label)
DATASET_DIR = Path(r"D:\Kuliah Maody\Semester 5\pemroresan citra\New folder\plat_citra\dataset\dataset")
DATASET_CSV = DATASET_DIR.parent / "label (2).csv"
KOLOM_FILE, KOLOM_PLAT = None, None   # isi nama kolom CSV bila tidak terdeteksi otomatis
MAKS_PER_KARAKTER = 30                # jumlah template dataset per karakter
MAKS_FOTO_DATASET = 300               # jumlah foto yang diproses saat membangun template dataset
LEBAR_MAKS_DATASET = 800
KORELASI_VERIFIKASI = 0.30            # potongan dataset harus minimal semirip ini dengan font

# PENCOCOKAN
AMBANG_DATASET = 0.75                 # korelasi dataset di bawah ini -> karakter dicocokkan dengan template font
LURUSKAN_MIRING = True                # tambahan di luar paper (rotasi dan kemiringan huruf); False = persis paper
FONT_FE = None                        # isi path font FE-Schrift bila tidak ada di folder program

TINGGI, LEBAR = 42, 24                # ukuran citra template (paper: 42 x 24)
KARAKTER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
FOLDER = Path(__file__).parent
FOLDER_TEMPLATE_DATASET = FOLDER / "hasil_template_dataset"
FOLDER_TEMPLATE_FONT = FOLDER / "hasil_template_font"
FOLDER_HASIL = FOLDER / "hasil_deteksi"
EKSTENSI_FOTO = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
HALUS_SIGMA = 1.5                     # penghalusan Gaussian citra 42x24 (template dan karakter sama-sama dihaluskan)
VERSI_TEMPLATE = "v10-regang-halus"   # berubah jika cara normalisasi berubah -> template dibuat ulang


# NORMALISASI (CROP PAS KE KARAKTER, RESIZE KE 42x24)
def normalisasi(biner):
    """Potong pas ke karakter lalu resize ke 42x24.

    Karakter diregangkan sampai memenuhi tinggi dan lebar kanvas, supaya huruf font yang
    lebih lebar (FE-Schrift) dan huruf plat yang ramping punya bentuk yang sebanding.
    Karakter sangat ramping (1, I) tidak diregangkan penuh agar tidak jadi balok.
    Hasilnya dihaluskan sedikit (Gaussian) supaya korelasi tidak jatuh hanya karena tepi huruf
    bergeser satu-dua piksel. Template dan karakter plat diperlakukan sama.
    """
    biner = np.where(biner > 127, 255, 0).astype(np.uint8)
    y, x = np.nonzero(biner)
    if len(x) == 0:
        return np.zeros((TINGGI, LEBAR), np.uint8)
    potong = biner[y.min():y.max() + 1, x.min():x.max() + 1]
    h, w = potong.shape
    lebar_baru = LEBAR if w / h > 0.40 else max(4, int(round(TINGGI * w / h * 1.4)))
    lebar_baru = min(LEBAR, lebar_baru)
    interpolasi = cv2.INTER_AREA if (h > TINGGI or w > lebar_baru) else cv2.INTER_CUBIC
    kecil = cv2.resize(potong, (lebar_baru, TINGGI), interpolation=interpolasi)
    kanvas = np.zeros((TINGGI, LEBAR), np.uint8)
    kiri = (LEBAR - lebar_baru) // 2
    kanvas[:, kiri:kiri + lebar_baru] = kecil
    return cv2.GaussianBlur(kanvas, (0, 0), HALUS_SIGMA) if HALUS_SIGMA else kanvas


# KORELASI (RUMUS PENCOCOKAN PADA PAPER)
def korelasi(a, b):
    """r = sum((A-mA)(B-mB)) / sqrt(sum((A-mA)^2) * sum((B-mB)^2))"""
    a = a.astype(float) - a.mean()
    b = b.astype(float) - b.mean()
    penyebut = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / penyebut) if penyebut else 0.0


# TEMPLATE MATCHING (FLOWCHART GAMBAR 5 PAPER)
def template_matching(karakter, templates):
    """Inisialisasi K = 1, hitung korelasi citra dengan template ke-K sampai K = N.

    Hasil: matriks nilai korelasi (satu nilai per template).
    """
    N = len(templates)
    matriks = np.zeros(N)
    K = 1
    while K <= N:
        matriks[K - 1] = korelasi(karakter, templates[K - 1][1])
        K = K + 1
    return matriks


def ambil_terbaik(matriks, templates):
    """Ambil karakter dari basis data template berdasarkan nilai korelasi paling besar."""
    if len(templates) == 0:
        return "?", -1.0
    terbaik = int(np.argmax(matriks))
    return templates[terbaik][0], float(matriks[terbaik])


def cocokkan_karakter(karakter, tmpl_dataset, tmpl_font):
    """Cocokkan dengan template dataset dulu; kalau tidak cocok, pakai template font FE-Schrift."""
    if tmpl_dataset:
        huruf, nilai = ambil_terbaik(template_matching(karakter, tmpl_dataset), tmpl_dataset)
        if nilai >= AMBANG_DATASET:
            return huruf, nilai, "dataset"
    huruf, nilai = ambil_terbaik(template_matching(karakter, tmpl_font), tmpl_font)
    return huruf, nilai, "font"


# TEMPLATE DARI FONT FE-SCHRIFT
def cari_font(argumen=()):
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


def versi_cocok(folder):
    berkas = folder / "versi.txt"
    return berkas.exists() and berkas.read_text(encoding="utf-8").strip() == VERSI_TEMPLATE


def tandai_versi(folder):
    (folder / "versi.txt").write_text(VERSI_TEMPLATE + "\n", encoding="utf-8")


def template_font_fe(berkas_font):
    """Render A-Z dan 0-9 dari FE-Schrift (tipis, normal, tebal) menjadi citra 42x24."""
    font = ImageFont.truetype(str(berkas_font), 160)
    FOLDER_TEMPLATE_FONT.mkdir(exist_ok=True)
    for lama in FOLDER_TEMPLATE_FONT.glob("*.png"):
        lama.unlink()
    erosi = np.ones((7, 7), np.uint8)
    for c in KARAKTER:
        for nama, tebal in (("tipis", 0), ("normal", 0), ("tebal", 3), ("tebal2", 6)):
            kiri, atas, kanan, bawah = font.getbbox(c, stroke_width=tebal)
            img = Image.new("L", (max(1, kanan - kiri) + 40, max(1, bawah - atas) + 40), 0)
            ImageDraw.Draw(img).text((20 - kiri, 20 - atas), c, font=font, fill=255,
                                     stroke_width=tebal, stroke_fill=255)
            biner = cv2.threshold(np.asarray(img), 127, 255, cv2.THRESH_BINARY)[1]
            if nama == "tipis":
                biner = cv2.erode(biner, erosi)
            if not biner.any():
                continue
            cv2.imwrite(str(FOLDER_TEMPLATE_FONT / f"{c}_{nama}.png"), normalisasi(biner))
    tandai_versi(FOLDER_TEMPLATE_FONT)


def _baca_gray(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


def _muat_folder(berkas):
    data = []
    for f in berkas:
        gray = _baca_gray(f)
        if gray is None or f.stem[0].upper() not in KARAKTER:
            continue
        data.append((f.stem[0].upper(), cv2.resize(gray, (LEBAR, TINGGI)).astype(np.float32)))
    return data


def muat_template_font(berkas_font, paksa=False):
    berkas = sorted(FOLDER_TEMPLATE_FONT.glob("*.png")) if FOLDER_TEMPLATE_FONT.exists() else []
    if paksa or not berkas or not versi_cocok(FOLDER_TEMPLATE_FONT):
        template_font_fe(berkas_font)
        berkas = sorted(FOLDER_TEMPLATE_FONT.glob("*.png"))
    return _muat_folder(berkas)


# PRE-PROCESSING: BINERISASI, HAPUS BAGIAN BUKAN KARAKTER, PELABELAN
def cari_baris(biner):
    """Beri label komponen, lalu ambil komponen yang sejajar dan sama tinggi (deretan karakter)."""
    H, W = biner.shape
    n, label, stat, _ = cv2.connectedComponentsWithStats(biner)
    calon = []
    for i in range(1, n):
        x, y, w, h, luas = stat[i]
        menempel_tepi = x <= 0 or y <= 0 or x + w >= W or y + h >= H
        rasio_isi = luas / max(1, w * h)
        if (not menempel_tepi and h >= max(10, 0.10 * H) and 0.05 * h <= w <= 1.8 * h
                and 0.10 <= rasio_isi <= 0.99):
            calon.append((x, y, w, h, i))
    if len(calon) > 80:
        calon = sorted(calon, key=lambda c: -c[3])[:80]
    baris = []
    for acuan in calon:
        _, ay, _, ah, _ = acuan
        satu = sorted(c for c in calon if 0.70 * ah <= c[3] <= 1.35 * ah
                      and abs((c[1] + c[3] / 2) - (ay + ah / 2)) <= 0.38 * ah)
        if 2 <= len(satu) <= 12 and satu not in baris:
            baris.append(satu)
    return label, baris


def kandidat_biner(gray):
    """Beberapa cara binerisasi (Otsu dan adaptif, plat hitam dan plat putih)."""
    blok = max(15, gray.shape[0] // 3) | 1
    pilihan = []
    for jenis in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        pilihan.append(cv2.threshold(gray, 0, 255, jenis + cv2.THRESH_OTSU)[1])
        geser = -10 if jenis == cv2.THRESH_BINARY else 10
        pilihan.append(cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, jenis, blok, geser))
    return pilihan


def skor_baris(baris):
    """Deretan karakter plat: banyak, tinggi, dan tingginya seragam (tanggal kecil di bawah kalah)."""
    tinggi = np.array([c[3] for c in baris], float)
    seragam = 1.0 - min(1.0, float(tinggi.std() / tinggi.mean()))
    return float(tinggi.sum() * seragam)


def segmentasi(gray):
    """Binerisasi, buang yang bukan karakter, lalu pilih deretan karakter plat.

    Hasil: citra biner bersih (karakter putih) dan daftar kotak karakter, urut dari kiri.
    """
    terbaik, skor_terbaik = (np.zeros_like(gray), []), 0.0
    for biner in kandidat_biner(gray):
        label, semua_baris = cari_baris(biner)
        for baris in semua_baris:
            skor = skor_baris(baris)
            if skor > skor_terbaik:
                bersih = np.zeros_like(biner)
                for *_, i in baris:
                    bersih[label == i] = 255
                terbaik, skor_terbaik = (bersih, [c[:4] for c in baris]), skor
    return terbaik


def segmentasi_berlabel(gray, n_karakter):
    """Seperti segmentasi, tapi hanya menerima deretan dengan jumlah karakter tertentu."""
    terbaik, skor_terbaik = (None, []), 0.0
    for biner in kandidat_biner(gray):
        label, semua = cari_baris(biner)
        for baris in semua:
            if len(baris) != n_karakter:
                continue
            skor = skor_baris(baris)
            if skor > skor_terbaik:
                bersih = np.zeros_like(biner)
                for *_, i in baris:
                    bersih[label == i] = 255
                terbaik, skor_terbaik = (bersih, [c[:4] for c in baris]), skor
    return terbaik


def luruskan(biner, kotak):
    """Putar citra supaya deretan karakter mendatar (tambahan di luar paper)."""
    if len(kotak) < 3:
        return biner, kotak
    tengah = [(x + w / 2, y + h / 2) for x, y, w, h in kotak]
    miring = np.polyfit([p[0] for p in tengah], [p[1] for p in tengah], 1)[0]
    sudut = float(np.degrees(np.arctan(miring)))
    if not 1.0 < abs(sudut) < 20:
        return biner, kotak
    H, W = biner.shape
    matriks = cv2.getRotationMatrix2D((W / 2, H / 2), sudut, 1)
    putar = cv2.warpAffine(biner, matriks, (W, H), flags=cv2.INTER_LINEAR)
    putar = cv2.threshold(putar, 127, 255, cv2.THRESH_BINARY)[1]
    _, semua = cari_baris(putar)
    if not semua:
        return biner, kotak
    baris = max(semua, key=skor_baris)
    if len(baris) < len(kotak):
        return biner, kotak
    return putar, [b[:4] for b in baris]


def tegakkan(biner, kotak):
    """Crop tiap karakter (segmentasi berdasarkan label); hilangkan kemiringan huruf bila perlu."""
    potongan = []
    for x, y, w, h in kotak:
        p = biner[y:y + h, x:x + w]
        n, lab, stat, _ = cv2.connectedComponentsWithStats(p)
        if n > 2:  # buang serpihan karakter tetangga di dalam kotak
            luas_total = stat[1:, cv2.CC_STAT_AREA].sum()
            simpan = np.zeros_like(p)
            for j in range(1, n):
                if stat[j, cv2.CC_STAT_AREA] >= 0.08 * luas_total:
                    simpan[lab == j] = 255
            if simpan.any():
                p = simpan
        potongan.append(p)
    if not LURUSKAN_MIRING or not potongan:
        return potongan

    def geser(citra, s):
        h, w = citra.shape
        tambah = int(abs(s) * h) + 2
        matriks = np.float32([[1, s, tambah - s * h / 2], [0, 1, 0]])
        hasil = cv2.warpAffine(citra, matriks, (w + 2 * tambah, h))
        return cv2.threshold(hasil, 127, 255, cv2.THRESH_BINARY)[1]

    def ketajaman(p, s):  # makin tegak garis huruf, makin besar nilainya
        return float((geser(p, s).sum(axis=0, dtype=float) ** 2).sum())

    kandidat = np.linspace(-0.35, 0.35, 29)
    terbaik = float(np.median([max(kandidat, key=lambda s: ketajaman(p, s)) for p in potongan]))
    if abs(terbaik) < 0.05:
        return potongan
    return [geser(p, terbaik) for p in potongan]


def kelompokkan(kotak):
    """Pisahkan jadi huruf depan, angka, huruf belakang berdasarkan jarak spasi."""
    grup = [[], [], []]
    if not kotak:
        return grup
    tinggi = float(np.median([k[3] for k in kotak]))
    celah = [kotak[i][0] - (kotak[i - 1][0] + kotak[i - 1][2]) for i in range(1, len(kotak))]
    batas = []
    if celah:
        ambang = max(0.3 * tinggi, 2.0 * float(np.median(celah)))
        besar = sorted((i for i, c in enumerate(celah) if c > ambang), key=lambda i: -celah[i])[:2]
        batas = sorted(besar)
    nomor = 0
    for i, kt in enumerate(kotak):
        if i and (i - 1) in batas:
            nomor += 1
        grup[nomor].append(tuple(kt))
    return grup


def potong_grup(citra, grup):
    """Crop satu kelompok karakter (untuk ditampilkan di GUI)."""
    if not grup:
        return None
    x1, y1 = min(k[0] for k in grup), min(k[1] for k in grup)
    x2 = max(k[0] + k[2] for k in grup)
    y2 = max(k[1] + k[3] for k in grup)
    return cv2.copyMakeBorder(citra[y1:y2, x1:x2], 4, 4, 4, 4, cv2.BORDER_CONSTANT)


def saring(templates, hanya_angka):
    """Format plat huruf-angka-huruf: grup tengah hanya dicocokkan dengan template angka."""
    return [t for t in templates if t[0].isdigit() == hanya_angka]


def kenali(biner, kotak, tmpl_dataset, tmpl_font):
    """Kenali tiap karakter hasil segmentasi.

    Hasil: daftar (citra karakter 42x24, huruf, nilai korelasi, sumber template).
    """
    hasil = []
    if not kotak:
        return hasil
    grup = kelompokkan(kotak)
    pakai_tipe = sum(1 for g in grup if g) >= 2
    semua_tegak = tegakkan(biner, kotak)
    indeks = 0
    for nomor, isi in enumerate(grup):
        ds, ft = tmpl_dataset, tmpl_font
        if pakai_tipe:
            ds, ft = saring(ds, nomor == 1), saring(ft, nomor == 1)
        for _ in isi:
            if indeks >= len(semua_tegak):
                break
            karakter = normalisasi(semua_tegak[indeks])  # resize 42x24
            indeks += 1
            huruf, nilai, sumber = cocokkan_karakter(karakter, ds, ft)
            hasil.append((karakter, huruf, nilai, sumber))
    return hasil


def area_kotak(frame):
    """Area yang dibaca (crop ROI): hampir selebar layar, supaya plat tidak terpotong."""
    H, W = frame.shape[:2]
    w = int(W * 0.96)
    h = min(int(w * 0.45), H)
    return (W - w) // 2, (H - h) // 2, w, h


def ambil_roi(frame):
    x, y, w, h = area_kotak(frame)
    return frame[y:y + h, x:x + w].copy()


def proses_roi(roi):
    """Crop -> grayscale -> blur -> binerisasi -> buang bukan karakter -> pelabelan -> segmentasi."""
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    biner, kotak = segmentasi(gray)
    if LURUSKAN_MIRING:
        biner, kotak = luruskan(biner, kotak)
    return biner, kotak


def baca_plat(roi, tmpl_dataset, tmpl_font):
    """Seluruh alur (tanpa GUI): kembalikan string plat dan rincian per karakter."""
    biner, kotak = proses_roi(roi)
    hasil = kenali(biner, kotak, tmpl_dataset, tmpl_font)
    return "".join(h for _, h, _, _ in hasil), hasil


# TEMPLATE DARI DATASET
def _baca_label():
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


def pilih_representatif(daftar, tmpl_font, c):
    """Dari banyak potongan satu karakter, buang yang salah potong atau menyimpang dari rata-rata kelas."""
    arr = np.array(daftar, np.float32)
    font_c = [t[1] for t in tmpl_font if t[0] == c]
    if font_c:  # potongan harus tetap mirip huruf yang sama pada font
        layak = [i for i, a in enumerate(arr) if max(korelasi(a, f) for f in font_c) >= KORELASI_VERIFIKASI]
        if len(layak) >= 3:
            arr = arr[layak]
    if len(arr) >= 6:  # buang 15% yang paling jauh dari rata-rata kelas
        rata = arr.mean(axis=0)
        r = np.array([korelasi(a, rata) for a in arr])
        buang = set(np.argsort(r)[:int(len(arr) * 0.15)].tolist())
        arr = arr[[i for i in range(len(arr)) if i not in buang]]
    return list(arr[:MAKS_PER_KARAKTER])


def bangun_template_dataset(tmpl_font, lapor=print):
    if not (DATASET_DIR.exists() and DATASET_CSV.exists()):
        print(f"[dataset] folder/CSV tidak ditemukan:\n  {DATASET_DIR}\n  {DATASET_CSV}")
        return 0
    foto = {p.stem: p for p in DATASET_DIR.rglob("*") if p.suffix.lower() in EKSTENSI_FOTO}
    label = _baca_label()
    FOLDER_TEMPLATE_DATASET.mkdir(exist_ok=True)
    for lama in FOLDER_TEMPLATE_DATASET.glob("*.png"):
        lama.unlink()
    cocok = sum(1 for nama, _ in label if nama in foto)
    print(f"[dataset] foto di folder: {len(foto)} | baris label: {len(label)} | label yang punya foto: {cocok}")
    if cocok == 0:
        print("[dataset] TIDAK ADA nama di CSV yang cocok dengan foto. Contoh nama CSV:",
              [n for n, _ in label[:3]], "| contoh nama foto:", list(foto)[:3])
        print("          -> periksa KOLOM_FILE (kolom nama file) dan DATASET_DIR.")
        return 0

    kumpulan = {c: [] for c in KARAKTER}
    batas_kumpulan = 2 * MAKS_PER_KARAKTER
    dipakai = proses = cadangan = 0
    t0 = time.time()
    gagal = {"label_tidak_valid": 0, "foto_tidak_terbaca": 0, "jumlah_karakter_beda": 0}
    contoh_tolak = []
    debug = FOLDER / "debug_dataset"
    for n, (nama, plat) in enumerate(label, 1):
        if n % 10 == 0:
            lapor(f"Membangun template dataset {n}/{len(label)}")
        if proses >= MAKS_FOTO_DATASET:
            break
        if nama not in foto:
            continue
        if not plat.isalnum() or any(c not in KARAKTER for c in plat):
            gagal["label_tidak_valid"] += 1
            continue
        if all(len(kumpulan[c]) >= batas_kumpulan for c in plat):
            continue
        gray = _baca_gray(foto[nama])
        if gray is None:
            gagal["foto_tidak_terbaca"] += 1
            continue
        proses += 1
        if proses % 10 == 0:
            print(f"[dataset] {proses} foto diproses ({time.time() - t0:.0f} dtk), dipakai {dipakai}")
        if gray.shape[1] > LEBAR_MAKS_DATASET:
            s = LEBAR_MAKS_DATASET / gray.shape[1]
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        biner, kotak = segmentasi(gray)
        if LURUSKAN_MIRING:
            biner, kotak = luruskan(biner, kotak)
        if len(kotak) != len(plat):
            b2, k2 = segmentasi_berlabel(gray, len(plat))
            if len(k2) == len(plat):
                biner, kotak = (luruskan(b2, k2) if LURUSKAN_MIRING else (b2, k2))
                cadangan += 1
        if len(kotak) != len(plat):
            gagal["jumlah_karakter_beda"] += 1
            if len(contoh_tolak) < 5:
                contoh_tolak.append((nama, plat, len(kotak)))
                debug.mkdir(exist_ok=True)
                cv2.imwrite(str(debug / f"{nama}_otsu.png"),
                            cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
            continue
        dipakai += 1
        for c, asli in zip(plat, tegakkan(biner, kotak)):
            if len(kumpulan[c]) < batas_kumpulan:
                kumpulan[c].append(normalisasi(asli))

    jumlah = dict.fromkeys(KARAKTER, 0)
    for c in KARAKTER:
        if not kumpulan[c]:
            continue
        for i, citra in enumerate(pilih_representatif(kumpulan[c], tmpl_font, c), 1):
            cv2.imwrite(str(FOLDER_TEMPLATE_DATASET / f"{c}_{i:03d}.png"), citra.astype(np.uint8))
            jumlah[c] = i
    tandai_versi(FOLDER_TEMPLATE_DATASET)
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


def muat_template_dataset(tmpl_font, paksa=False, lapor=print):
    berkas = sorted(FOLDER_TEMPLATE_DATASET.glob("*.png")) if FOLDER_TEMPLATE_DATASET.exists() else []
    if paksa or not berkas or not versi_cocok(FOLDER_TEMPLATE_DATASET):
        bangun_template_dataset(tmpl_font, lapor)
        berkas = sorted(FOLDER_TEMPLATE_DATASET.glob("*.png"))
    return _muat_folder(berkas)


def gambar_bidikan(frame):
    """Kotak panduan seukuran plat. Area yang dibaca sedikit lebih luas dari kotak ini."""
    H, W = frame.shape[:2]
    w = int(W * 0.72)
    h = min(int(w / 2.6), H)
    x, y = (W - w) // 2, (H - h) // 2
    tebal = max(3, W // 180)
    pjg = h // 4
    for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1),
                           (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
        cv2.line(frame, (cx, cy), (cx + dx * pjg, cy), (0, 255, 0), tebal, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * pjg), (0, 255, 0), tebal, cv2.LINE_AA)


def buka_kamera(sumber):
    if isinstance(sumber, int):
        kandidat = list(dict.fromkeys([sumber, 0, 1, 2, 3]))
        backend = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        kandidat, backend = [sumber], [cv2.CAP_ANY]
    for nomor in kandidat:
        for b in backend:
            kam = cv2.VideoCapture(nomor, b)
            if kam.isOpened():
                for _ in range(10):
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


class Aplikasi:
    """Tampilan GUI mengikuti Gambar 11 pada paper (bisa diperbesar, F11 layar penuh)."""

    RANCANGAN = (953, 633)
    AXES = {1: (300, 50, 440, 380), 4: (24, 50, 250, 200),
            5: (24, 275, 78, 90), 6: (110, 275, 78, 90), 7: (196, 275, 78, 90),
            8: (24, 385, 250, 190)}

    def __init__(self, jendela, nomor_kamera, berkas_font, bangun=False):
        print("[1] membuat jendela")
        self.jendela = jendela
        jendela.title("Plate Recognition - versi 9")
        jendela.geometry("953x633")
        jendela.minsize(480, 320)
        if sys.platform.startswith("win"):
            jendela.state("zoomed")
        self.kanvas = tk.Canvas(jendela, bg="#d8ecc8", highlightthickness=0)
        self.kanvas.pack(fill="both", expand=True)
        self.skala, self.ox, self.oy = 1.0, 0.0, 0.0
        self.elemen = []
        self.citra = {}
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

        self.tombol("Start", 400, 455, 100, 50, self.capture)
        self.tombol("Exit", 540, 455, 100, 50, self.keluar)
        self.tombol("template matching", 400, 515, 240, 36, self.cocokkan)

        self.label(760, 50, 175, 20, "Timer", ("Arial", 9, "bold"))
        self.teks_timer = self.label(760, 72, 175, 45, "0", ("Arial", 12))
        self.label(760, 130, 175, 20, "Status", ("Arial", 9, "bold"))
        self.teks_status = self.label(760, 152, 175, 55, "0", ("Arial", 10))

        self.teks_status.config(
            wraplength=165,
            justify="center",
            anchor="center"
)
        self.label(760, 440, 175, 24, "Hasil", ("Arial", 11, "bold"))
        self.teks_plat = self.label(760, 468, 175, 90, "", ("Arial", 20, "bold"), "#2e6b2f")

        self.penuh = False
        jendela.bind("<F11>", self.layar_penuh)
        jendela.bind("<Escape>", lambda e: self.layar_penuh(False))
        self.kanvas.bind("<Configure>", self.susun)
        jendela.protocol("WM_DELETE_WINDOW", self.keluar)

        self.frame = None
        self.data = None
        self.kamera = None
        self.jadwal = None
        self.jadwal2 = None
        self.tmpl_font, self.tmpl_dataset = [], []
        self.siap = False
        self.selesai = False
        self.pesan = "Membuka kamera..."
        self._pesan_tampil = None
        self.gagal_baca = 0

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

        print("[3] memuat template di latar belakang")
        threading.Thread(target=self._muat_template, args=(berkas_font, bangun), daemon=True).start()
        self._pantau_template()

    def _set_pesan(self, teks):
        self.pesan = teks

    def _muat_template(self, berkas_font, bangun):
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
        lbl = tk.Label(self.kanvas, text=teks, font=font, fg=warna, bg="#fffbe3")
        id_ = self.kanvas.create_window(x, y, window=lbl, anchor="nw", width=w, height=h)
        self.elemen.append(("win", id_, (x, y, w, h), lbl, font))
        return lbl

    def tombol(self, teks, x, y, w, h, perintah):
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
            self.frame = frame
            layar = frame.copy()
            gambar_bidikan(layar)
            self.tampil(1, layar)
        else:
            self.gagal_baca += 1
            if self.gagal_baca == 60 and self.siap:
                self.teks_status.config(text="Kamera tidak mengirim gambar")
        self.jadwal = self.jendela.after(30, self.perbarui_video)

    def capture(self):
        """Tombol Start: capture, crop, grayscale, binerisasi, buang bukan karakter, pelabelan, segmentasi."""
        if self.frame is None:
            self.teks_status.config(text="Tidak ada kamera")
            return
        mulai = time.time()
        roi = ambil_roi(self.frame)
        biner, kotak = proses_roi(roi)
        self.data = (roi, biner, kotak)
        FOLDER_HASIL.mkdir(exist_ok=True)  # untuk memeriksa kalau plat tidak terbaca
        cv2.imwrite(str(FOLDER_HASIL / "cek_capture.png"), roi)
        cv2.imwrite(str(FOLDER_HASIL / "cek_biner.png"), biner)
        self.tampil(4, roi)
        for no, grup in zip((5, 6, 7), kelompokkan(kotak)):
            self.tampil(no, potong_grup(biner, grup))
        self.tampil(8, potong_grup(biner, kotak))
        self.teks_plat.config(text="")
        self.teks_timer.config(text=f"{time.time() - mulai:.3f} detik")
        self.teks_status.config(text="Segmentasi selesai" if kotak else "Plat tidak terbaca")

    def cocokkan(self):
        """Tombol template matching: kenali tiap karakter hasil segmentasi."""
        if not self.siap:
            self.teks_status.config(text="Template font belum siap, tunggu")
            return
        if not self.data or not self.data[2]:
            self.teks_status.config(text="Tekan Start dulu")
            return
        mulai = time.time()
        roi, biner, kotak = self.data
        hasil = kenali(biner, kotak, self.tmpl_dataset, self.tmpl_font)
        if not hasil:
            self.teks_status.config(text="Plat tidak terbaca")
            return
        teks = "".join(h for _, h, _, _ in hasil)
        rata = sum(n for _, _, n, _ in hasil) / len(hasil)
        dari_ds = sum(1 for *_, s in hasil if s == "dataset")
        self.teks_plat.config(text=teks)
        self.teks_timer.config(text=f"{time.time() - mulai:.3f} detik")
        self.teks_status.config(
        text=f"Selesai\nKorelasi: {rata:.2f}\nDataset: {dari_ds} | Font: {len(hasil) - dari_ds}"
)

    def keluar(self):
        """Tombol Exit: hentikan video, lepas kamera, tutup jendela."""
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
        sumber = int(sumber)

    berkas_font = cari_font(argumen)
    if berkas_font is None:
        pesan = ("File font FE-Schrift tidak ditemukan.\n\nLetakkan file .ttf/.otf FE-Schrift di folder "
                 f"program:\n{FOLDER}\natau jalankan dengan  --font=D:\\lokasi\\FE-Schrift.ttf")
        print(pesan)
        akar = tk.Tk()
        akar.withdraw()
        messagebox.showerror("Font tidak ditemukan", pesan)
        return

    jendela = tk.Tk()
    Aplikasi(jendela, sumber, berkas_font, bangun)
    jendela.mainloop()


if __name__ == "__main__":
    main()