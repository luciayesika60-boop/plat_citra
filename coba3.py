"""Deteksi plat nomor dengan template matching, tampilan GUI seperti Gambar 11 jurnal.

Template karakter berasal dari 3 sumber yang digabung:
  1. template buatan program   -> folder hasil_template/
  2. template dari font        -> DATA_FONT (di dalam file ini)
  3. template dari DATASET     -> folder template_dataset/ (dibuat otomatis)

Pemakaian:  python run.py          (GUI kamera sesuai SUMBER_KAMERA)
            python run.py 0        (GUI, kamera nomor 0)
            python run.py bangun   (bangun ulang template dari dataset + uji akurasi)

Susunan folder dataset (di samping run.py):
    dataset/label (2).csv          kolom: filename, label
    dataset/dataset/...            foto-foto plat

Alur kamera: arahkan plat ke siku hijau -> Start (segmentasi) -> template matching (baca plat).
"""
import base64
import csv
import math
import random
import sys
import time
import zlib
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2
import numpy as np

# KAMERA: isi nomor kamera (0, 1, 2) atau alamat DroidCam dari HP, contoh:
# SUMBER_KAMERA = "http://192.168.1.5:4747/video"
SUMBER_KAMERA = 0

TINGGI, LEBAR = 42, 24
KARAKTER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
ROOT = Path(__file__).parent
FOLDER_TEMPLATE = ROOT / "hasil_template"      # template buatan program / milik sendiri
FOLDER_DATASET = ROOT / "template_dataset"     # template hasil dataset
FOLDER_HASIL = ROOT / "hasil_deteksi"
SUMBER_DATASET = ROOT / "dataset"              # berisi file CSV label + foto plat

BATAS_FOTO = 400        # maksimum foto dataset yang diproses (makin banyak makin lama)
SAMPEL_PER_HURUF = 5    # jumlah template sampel asli per karakter (selain rata-rata)


# BINERISASI (MENGHITAMKAN LATAR DAN MEMUTIHKAN KARAKTER)
def binerisasi(gray):
    """Ubah ke citra biner dengan karakter putih dan latar hitam."""
    _, biner = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(biner == 255) > 0.5:  # latar terang -> dibalik
        biner = cv2.bitwise_not(biner)
    return biner


# NORMALISASI (CROP PAS KE KARAKTER, RESIZE KE 42x24)
def normalisasi(biner):
    """Potong pas ke karakter, lalu taruh di kanvas 42x24 tanpa mengubah rasio."""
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


def gambar_teks(teks, ukuran=(120, 100)):
    img = np.zeros(ukuran, np.uint8)
    cv2.putText(img, teks, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 3, 255, 8)
    return img


# bentuk karakter bergaya plat: deretan titik pada kisi lebar 0-4, tinggi 0-8
BENTUK = {
 "0": ["10 30 41 47 38 18 07 01 10"], "1": ["02 20 28", "08 48"], "2": ["01 10 30 41 43 08 48"],
 "3": ["01 10 30 41 43 34 14", "34 45 47 38 18 07"], "4": ["30 06 46", "30 38"],
 "5": ["40 00 03 33 44 47 38 18 07"], "6": ["41 30 10 01 07 18 38 47 44 33 13 04"],
 "7": ["00 40 18"], "8": ["10 30 41 43 34 14 03 01 10", "14 05 07 18 38 47 45 34"],
 "9": ["44 35 15 04 01 10 30 41 47 38 18 07"],
 "A": ["08 11 20 31 48", "05 45"], "B": ["00 08 38 47 45 34 04", "00 30 41 43 34"],
 "C": ["41 30 10 01 07 18 38 47"], "D": ["00 08 28 46 42 20 00"],
 "E": ["40 00 08 48", "04 34"], "F": ["40 00 08", "04 34"],
 "G": ["41 30 10 01 07 18 38 47 44 24"], "H": ["00 08", "40 48", "04 44"],
 "I": ["20 28"], "J": ["40 47 38 18 07"], "K": ["00 08", "40 05", "23 48"],
 "L": ["00 08 48"], "M": ["08 00 24 40 48"], "N": ["08 00 48 40"],
 "O": ["10 30 41 47 38 18 07 01 10"], "P": ["08 00 30 41 43 34 04"],
 "Q": ["10 30 41 47 38 18 07 01 10", "25 48"], "R": ["08 00 30 41 43 34 04", "24 48"],
 "S": ["41 30 10 01 03 14 34 45 47 38 18 07"], "T": ["00 40", "20 28"],
 "U": ["00 07 18 38 47 40"], "V": ["00 28 40"], "W": ["00 18 24 38 40"],
 "X": ["00 48", "40 08"], "Y": ["00 24 40", "24 28"], "Z": ["00 40 08 48"],
}


def gambar_plat(c, tebal=22):
    """Template karakter tinggi dan ramping seperti huruf pada plat."""
    img = np.zeros((200, 130), np.uint8)
    for garis in BENTUK[c]:
        titik = np.array([(20 + int(p[0]) * 22, 20 + int(p[1]) * 20) for p in garis.split()])
        cv2.polylines(img, [titik], False, 255, tebal)
    return img


def buat_template():
    """Buat template per karakter (A-Z, 0-9) yang belum ada di folder."""
    FOLDER_TEMPLATE.mkdir(exist_ok=True)
    for c in KARAKTER:
        berkas = FOLDER_TEMPLATE / f"{c}.png"
        if not berkas.exists():  # template milik sendiri tidak ditimpa
            cv2.imwrite(str(berkas), normalisasi(gambar_teks(c)))
        for nama, tebal in (("plat", 22), ("tipis", 14), ("tebal", 30)):
            berkas = FOLDER_TEMPLATE / f"{c}_{nama}.png"
            if not berkas.exists():
                cv2.imwrite(str(berkas), normalisasi(gambar_plat(c, tebal)))


DATA_FONT = (
    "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")


def template_font():
    """Template dari 3 font (Liberation Sans Narrow dan DejaVu), ukuran 42x24."""
    bit = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(DATA_FONT)), np.uint8))
    citra = bit.reshape(-1, TINGGI, LEBAR) * 255
    return [(KARAKTER[i % 36], c) for i, c in enumerate(citra)]


def muat_template():
    """Basis data template berupa daftar (label, citra).

    Gabungan: template buatan (hasil_template/), template dataset (template_dataset/),
    dan template font (DATA_FONT).
    """
    buat_template()
    FOLDER_DATASET.mkdir(exist_ok=True)
    data = []
    berkas = sorted(FOLDER_TEMPLATE.glob("*.png")) + sorted(FOLDER_DATASET.glob("*.png"))
    for f in berkas:
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        _, biner = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        tepi = np.concatenate([biner[0], biner[-1], biner[:, 0], biner[:, -1]])
        if tepi.mean() > 127:  # latar putih -> dibalik
            biner = cv2.bitwise_not(biner)
        data.append((f.stem[0].upper(), normalisasi(biner)))
    return data + template_font()


# KORELASI (RUMUS PENCOCOKAN)
def korelasi(a, b):
    """r = sum((A-mA)(B-mB)) / sqrt(sum((A-mA)^2) * sum((B-mB)^2))"""
    a = a.astype(float) - a.mean()
    b = b.astype(float) - b.mean()
    penyebut = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / penyebut) if penyebut else 0.0


# TEMPLATE MATCHING (BANDINGKAN DENGAN SEMUA TEMPLATE, AMBIL KORELASI TERBESAR)
def template_matching(karakter, templates):
    """Mengikuti flowchart: ulangi K = 1..N, simpan korelasi, ambil maksimum."""
    N = len(templates)
    matriks = np.zeros(N)
    K = 0  # indeks Python mulai dari 0
    while K < N:
        matriks[K] = korelasi(karakter, templates[K][1])
        K += 1
    terbaik = int(np.argmax(matriks))
    return templates[terbaik][0], matriks[terbaik]


def cari_baris(biner):
    """Dari satu citra biner, ambil komponen yang sejajar dan sama tinggi (deretan karakter)."""
    H, W = biner.shape
    n, label, stat, _ = cv2.connectedComponentsWithStats(biner)  # pelabelan komponen
    calon = []
    for i in range(1, n):
        x, y, w, h, luas = stat[i]
        menempel_tepi = x <= 0 or y <= 0 or x + w >= W or y + h >= H
        if (not menempel_tepi and h >= max(12, 0.12 * H) and 0.08 * h <= w <= 1.2 * h
                and 0.15 <= luas / (w * h) <= 0.95):
            calon.append((x, y, w, h, i))
    baris = []
    for acuan in calon:
        _, ay, _, ah, _ = acuan
        satu = sorted(c for c in calon if 0.75 * ah <= c[3] <= 1.3 * ah
                      and abs((c[1] + c[3] / 2) - (ay + ah / 2)) <= 0.35 * ah)
        if 2 <= len(satu) <= 10 and satu not in baris:
            baris.append(satu)
    return label, baris


# BINERISASI + SEGMENTASI KARAKTER
def segmentasi(gray, templates):
    """Coba beberapa cara binerisasi, pakai deretan yang paling mirip karakter.

    Hasil: citra biner plat dan daftar kotak karakter, urut dari kiri.
    """
    blok = max(15, gray.shape[0] // 3) | 1
    pilihan = []
    for jenis in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):  # plat hitam & plat putih
        pilihan.append(cv2.threshold(gray, 0, 255, jenis + cv2.THRESH_OTSU)[1])
        geser = -10 if jenis == cv2.THRESH_BINARY else 10
        pilihan.append(cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, jenis, blok, geser))

    terbaik, skor_terbaik = (pilihan[0], []), 0.0
    for biner in pilihan:
        label, semua_baris = cari_baris(biner)
        for baris in semua_baris:
            skor = 0.0
            for x, y, w, h, i in baris:
                citra = np.where(label[y:y + h, x:x + w] == i, 255, 0).astype(np.uint8)
                nilai = template_matching(normalisasi(citra), templates)[1]
                skor += max(0.0, nilai - 0.7) * h  # karakter besar & mirip diutamakan
            if skor > skor_terbaik:
                bersih = np.zeros_like(biner)
                for *_, i in baris:
                    bersih[label == i] = 255
                terbaik, skor_terbaik = (bersih, [c[:4] for c in baris]), skor
    return terbaik


def luruskan(biner, kotak, templates):
    """Putar citra supaya deretan karakter mendatar."""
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
    label, semua = cari_baris(putar)
    if not semua:
        return biner, kotak
    baris = max(semua, key=len)
    if len(baris) < len(kotak):
        return biner, kotak
    return putar, [b[:4] for b in baris]


def tegakkan(biner, kotak):
    """Potong tiap karakter dan hilangkan kemiringan hurufnya (akibat sudut kamera)."""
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


def koreksi(huruf, citra):
    """Periksa ciri bentuk untuk pasangan yang sering tertukar: 6/8/9, A/D dan O/Q."""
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
    """Pisahkan jadi huruf depan, angka, huruf belakang berdasarkan jarak spasi."""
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


def kenali(biner, kotak, templates):
    """Kenali tiap karakter hasil segmentasi dengan template matching.

    Dipakai oleh tombol GUI maupun pengujian dataset, supaya hasilnya konsisten.
    Hasil: daftar (citra karakter 42x24, huruf, nilai korelasi).
    """
    hasil = []
    grup = kelompokkan(kotak)             # huruf depan, angka, huruf belakang
    tegak = iter(tegakkan(biner, kotak))  # crop tiap karakter + koreksi kemiringan
    for nomor, isi in enumerate(grup):
        pilihan = templates
        # format plat huruf-angka-huruf: grup tengah hanya dicocokkan dengan
        # template angka, grup lain hanya dengan template huruf
        if all(grup):
            pilihan = [t for t in templates if t[0].isdigit() == (nomor == 1)]
        for _ in isi:
            asli = next(tegak)
            karakter = normalisasi(asli)  # ubah ke 42x24
            huruf, nilai = template_matching(karakter, pilihan)
            hasil.append((karakter, koreksi(huruf, asli), nilai))
    return hasil


# ===================== BANGUN TEMPLATE DARI DATASET =====================
def jarak(a, b):
    """Jumlah karakter yang salah (edit distance)."""
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        lama, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            lama, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, lama + (x != y))
    return d[-1]


def baca_dataset():
    """Baca CSV label dan cari fotonya. Hasil: daftar (path foto, teks plat)."""
    daftar_csv = sorted(SUMBER_DATASET.rglob("*.csv"))
    if not daftar_csv:
        return []
    berkas_csv = next((c for c in daftar_csv if "label" in c.name.lower()), daftar_csv[0])
    with open(berkas_csv, newline="", encoding="utf-8-sig") as f:
        label = {b["filename"]: "".join(filter(str.isalnum, b["label"])).upper()
                 for b in csv.DictReader(f)}
    ekstensi = {".jpg", ".jpeg", ".png", ".bmp"}
    foto = sorted(p for p in SUMBER_DATASET.rglob("*")
                  if p.suffix.lower() in ekstensi and p.name in label)
    return [(p, label[p.name]) for p in foto if label[p.name]]


def segmentasi_foto(img, templates):
    """Segmentasi satu foto plat dari dataset dengan fungsi yang sama seperti kamera."""
    img = cv2.resize(img, (max(1, round(img.shape[1] * 150 / img.shape[0])), 150))
    # beri bingkai supaya karakter tidak dianggap menempel tepi
    img = cv2.copyMakeBorder(img, 15, 15, 15, 15, cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    biner, kotak = segmentasi(gray, templates)
    return luruskan(biner, kotak, templates)


def bangun_dari_dataset():
    """Bangun template dari 80% dataset, lalu uji dengan 20% sisanya."""
    data = baca_dataset()
    if not data:
        print(f"Dataset tidak ditemukan di {SUMBER_DATASET} (butuh file CSV + foto).")
        return False
    random.Random(0).shuffle(data)
    data = data[:BATAS_FOTO]
    print(f"Memproses {len(data)} foto dataset, tunggu beberapa menit...")

    # kosongkan template dataset lama; segmentasi dibantu template buatan + font
    FOLDER_DATASET.mkdir(exist_ok=True)
    for f in FOLDER_DATASET.glob("*.png"):
        f.unlink()
    templates = muat_template()

    sampel, uji = {}, []
    for n, (foto, plat) in enumerate(data):
        img = cv2.imread(str(foto))
        if img is None:
            continue
        biner, kotak = segmentasi_foto(img, templates)
        cocok = len(kotak) == len(plat)
        if n % 5 == 0:                         # 20% untuk pengujian
            uji.append((biner, kotak, plat))
        elif cocok:                            # 80% untuk template, hanya yang jumlahnya cocok
            for huruf, c in zip(plat, tegakkan(biner, kotak)):
                sampel.setdefault(huruf, []).append(normalisasi(c))
        if (n + 1) % 20 == 0:
            print(f"  {n + 1}/{len(data)}")

    if not sampel:
        print("Template kosong: segmentasi belum berhasil pada dataset.")
        return False

    for huruf, daftar in sampel.items():
        rata = np.mean(daftar, axis=0).astype(np.uint8)
        cv2.imwrite(str(FOLDER_DATASET / f"{huruf}_rata.png"), rata)
        langkah = max(1, len(daftar) // SAMPEL_PER_HURUF)
        for k, c in enumerate(daftar[::langkah][:SAMPEL_PER_HURUF], 1):
            cv2.imwrite(str(FOLDER_DATASET / f"{huruf}_s{k}.png"), c)
    print("Template dataset terbentuk untuk karakter:", "".join(sorted(sampel)))
    print("Jumlah sampel per karakter:",
          ", ".join(f"{h}={len(s)}" for h, s in sorted(sampel.items())))

    # ---- uji akurasi memakai template gabungan (buatan + dataset + font) ----
    templates = muat_template()
    salah_label = salah_karakter = salah_plat = total_karakter = 0
    for biner, kotak, plat in uji:
        total_karakter += len(plat)
        if len(kotak) != len(plat):
            salah_label += 1
            salah_karakter += len(plat)
            salah_plat += 1
            continue
        teks = "".join(h for _, h, _ in kenali(biner, kotak, templates))
        s = jarak(plat, teks)
        salah_karakter += s
        salah_plat += s > 0
    total = len(uji)
    if total:
        print(f"\nHasil uji ({total} plat, {total_karakter} karakter)")
        print(f"Kesalahan segmentasi/pelabelan : {100 * salah_label / total:.1f}%")
        print(f"Kesalahan karakter             : {100 * salah_karakter / total_karakter:.1f}%")
        print(f"Kesalahan plat                 : {100 * salah_plat / total:.1f}%")
        print(f"Plat terbaca benar             : {100 * (total - salah_plat) / total:.1f}%")
    return True


# ===================== GUI =====================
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


def simpan(roi, hasil):
    """Simpan gambar capture, tiap karakter, dan teks hasil ke folder hasil_deteksi."""
    FOLDER_HASIL.mkdir(exist_ok=True)
    nama = "kamera_" + time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(str(FOLDER_HASIL / f"{nama}.png"), roi)
    baris = []
    for i, (citra, huruf, nilai) in enumerate(hasil, 1):
        cv2.imwrite(str(FOLDER_HASIL / f"{nama}_karakter{i}_{huruf}.png"), citra)
        baris.append(f"Karakter {i}: {huruf}  (korelasi = {nilai:.3f})")
    baris.append("Plat terdeteksi: " + "".join(h for _, h, _ in hasil))
    (FOLDER_HASIL / f"{nama}_hasil.txt").write_text("\n".join(baris) + "\n", encoding="utf-8")
    print("\n".join(baris))


class Aplikasi:
    """Tampilan GUI mengikuti Gambar 11 pada jurnal."""

    AXES = {
        1: (300, 50, 440, 380),
        4: (14, 50, 250, 200),
        5: (14, 275, 78, 90),
        6: (100, 275, 78, 90),
        7: (186, 275, 78, 90),
        8: (14, 385, 250, 190),
    }

    def gambar_kisi(self, event=None):
        self.kanvas.delete("kisi")
        lebar = self.kanvas.winfo_width()
        tinggi = self.kanvas.winfo_height()
        for x in range(0, lebar, 40):
            self.kanvas.create_line(x, 0, x, tinggi, fill="#bddba8", tags="kisi")
        for y in range(0, tinggi, 40):
            self.kanvas.create_line(0, y, lebar, y, fill="#bddba8", tags="kisi")
        self.kanvas.tag_lower("kisi")

    def daisy(self, cx, cy, r=30, kelopak=12):
        """Bunga daisy: kelopak pink-putih, pusat kuning, tangkai hijau."""
        k = self.kanvas
        k.create_line(cx, cy, cx, cy + r * 2.2, fill="#2e6b2f", width=3)  # tangkai
        for lapis, (skala, warna, garis) in enumerate((
                (1.0, "#ffc2d9", "#f08db3"),    # lapis belakang: pink
                (0.82, "white", "#f3c6d8"))):   # lapis depan: putih
            geser = 0 if lapis == 0 else math.pi / kelopak  # kelopak selang-seling
            for i in range(kelopak):
                a = math.radians(i * 360 / kelopak) + geser
                ux, uy = math.cos(a), math.sin(a)   # arah kelopak
                px, py = -uy, ux                    # arah tegak lurus
                rr = r * skala
                titik = [
                    (cx + ux * rr * 0.25, cy + uy * rr * 0.25),
                    (cx + ux * rr * 0.6 + px * rr * 0.2, cy + uy * rr * 0.6 + py * rr * 0.2),
                    (cx + ux * rr, cy + uy * rr),
                    (cx + ux * rr * 0.6 - px * rr * 0.2, cy + uy * rr * 0.6 - py * rr * 0.2),
                ]
                k.create_polygon(titik, fill=warna, outline=garis, smooth=True)
        k.create_oval(cx - r * 0.3, cy - r * 0.3, cx + r * 0.3, cy + r * 0.3,
                      fill="#ffd93b", outline="#e0a800")  # pusat kuning

    def __init__(self, jendela, nomor_kamera):
        # ---------- jendela dan kanvas ----------
        self.jendela = jendela
        jendela.title("Plate Recognition - versi 7 (template font + dataset)")
        jendela.minsize(480, 320)
        jendela.configure(bg="#d8ecc8")
        self.kanvas = tk.Canvas(jendela, width=953, height=633, bg="#d8ecc8",
                                highlightthickness=0)
        self.kanvas.pack(fill="both", expand=True)

        # garis grid latar
        self.kanvas.bind("<Configure>", self.gambar_kisi)

        # ---------- judul dan kotak gambar ----------
        self.label(400, 10, 260, 28, "Plate Recognition", ("Arial", 13), "#2e6b2f")
        self.label(24, 18, 250, 24, "Hasil Capture")
        self.gambar = {}  # id gambar pada tiap kotak
        for no, (x, y, w, h) in self.AXES.items():
            self.kanvas.create_rectangle(x, y, x + w, y + h, fill="white",
                                         outline="#e0a800", width=2)
            self.gambar[no] = self.kanvas.create_image(x + w // 2, y + h // 2)
        self.foto = {}  # simpan referensi foto agar tidak hilang

        # ---------- tombol (di bawah kotak kamera) ----------
        self.tombol("Start", 400, 455, 100, 50, self.capture)
        self.tombol("Exit", 540, 455, 100, 50, self.keluar)
        self.tombol("template matching", 400, 515, 240, 36, self.cocokkan)

        # ---------- Timer dan Status (kanan atas) ----------
        self.label(760, 50, 175, 20, "Timer", ("Arial", 9, "bold"))
        self.teks_timer = self.label(760, 72, 175, 45, "0", ("Arial", 12))
        self.label(760, 130, 175, 20, "Status", ("Arial", 9, "bold"))
        self.teks_status = self.label(760, 152, 175, 45, "0", ("Arial", 12))

        # ---------- hasil plat (kanan bawah) ----------
        self.label(760, 440, 175, 24, "Hasil", ("Arial", 11, "bold"))
        self.teks_plat = self.label(760, 468, 175, 90, "", ("Arial", 20, "bold"), "#2e6b2f")

        # ---------- kamera dan template ----------
        self.frame = None  # frame kamera terakhir
        self.data = None   # hasil capture terakhir (roi, biner, kotak)
        self.kamera = cv2.VideoCapture(nomor_kamera)
        if not self.kamera.isOpened():
            messagebox.showerror("Kamera", f"Kamera {nomor_kamera} tidak bisa dibuka.")
        self.templates = muat_template()
        jendela.protocol("WM_DELETE_WINDOW", self.keluar)
        self.perbarui_video()

        # Pusatkan seluruh tampilan setelah ukuran jendela terbentuk
        jendela.after(200, self.pusatkan_tampilan)

    def label(self, x, y, w, h, teks, font=("Arial", 9), warna="black"):
        """Buat teks pada kanvas. Mengembalikan label supaya isinya bisa diubah."""
        lbl = tk.Label(self.kanvas, text=teks, font=font, fg=warna, bg="#fffbe3")
        self.kanvas.create_window(x, y, window=lbl, anchor="nw", width=w, height=h)
        return lbl

    def tombol(self, teks, x, y, w, h, perintah):
        """Buat tombol kuning pada kanvas."""
        btn = tk.Button(self.kanvas, text=teks, font=("Arial", 10, "bold"), command=perintah,
                        bg="#ffd93b", fg="#4a3b00", activebackground="#ffe97a",
                        relief="flat", cursor="hand2")
        self.kanvas.create_window(x, y, window=btn, anchor="nw", width=w, height=h)

    def tampil(self, no, citra):
        """Tampilkan citra pada kotak nomor `no` tanpa mengubah rasio."""
        if citra is None:  # tidak ada gambar -> kosongkan kotak
            self.kanvas.itemconfig(self.gambar[no], image="")
            return
        _, _, w, h = self.AXES[no]
        skala = min((w - 4) / citra.shape[1], (h - 4) / citra.shape[0])
        ukuran = (max(1, int(citra.shape[1] * skala)), max(1, int(citra.shape[0] * skala)))
        _, png = cv2.imencode(".png", cv2.resize(citra, ukuran))
        self.foto[no] = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
        self.kanvas.itemconfig(self.gambar[no], image=self.foto[no])

    def perbarui_video(self):
        """Baca satu frame kamera, gambar siku hijau, tampilkan; ulangi tiap 30 ms."""
        ok, frame = self.kamera.read()
        if ok:
            self.frame = frame          # simpan untuk tombol Start
            layar = frame.copy()        # salinan agar siku hijau tidak ikut tersimpan
            gambar_bidikan(layar)
            self.tampil(1, layar)
        self.jadwal = self.jendela.after(30, self.perbarui_video)

    def capture(self):
        """Tombol Start: capture, crop, grayscale, blur, binerisasi, segmentasi."""
        if self.frame is None:
            self.teks_status.config(text="Tidak ada kamera")
            return
        mulai = time.time()

        # 1. Capture + crop: ambil area plat (ROI) dari frame kamera
        x, y, w, h = area_kotak(self.frame)
        roi = self.frame[y:y + h, x:x + w].copy()

        # 2. Grayscale
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # 3. Gaussian blur: kurangi noise
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        # 4. Binerisasi + segmentasi karakter
        biner, kotak = segmentasi(gray, self.templates)

        # 5. Luruskan jika deretan karakter miring
        biner, kotak = luruskan(biner, kotak, self.templates)
        self.data = (roi, biner, kotak)

        # simpan citra untuk diperiksa kalau plat tidak terbaca
        FOLDER_HASIL.mkdir(exist_ok=True)
        cv2.imwrite(str(FOLDER_HASIL / "cek_capture.png"), roi)
        cv2.imwrite(str(FOLDER_HASIL / "cek_biner.png"), biner)

        # 6. Tampilkan hasil tiap tahap
        self.tampil(4, roi)
        for no, grup in zip((5, 6, 7), kelompokkan(kotak)):
            self.tampil(no, potong_grup(biner, grup))
        self.tampil(8, potong_grup(biner, kotak))
        self.teks_plat.config(text="")
        self.teks_timer.config(text=f"{time.time() - mulai:.3f} detik")

        # 7. Pengenalan dijalankan lewat tombol "template matching" (seperti paper)
        if kotak:
            self.teks_status.config(text="Segmentasi selesai")
        else:
            self.teks_status.config(text="Plat tidak terbaca")

    def cocokkan(self):
        """Tombol template matching: kenali tiap karakter hasil segmentasi."""
        if not self.data or not self.data[2]:
            self.teks_status.config(text="Tekan Start dulu")
            return
        mulai = time.time()
        roi, biner, kotak = self.data
        hasil = kenali(biner, kotak, self.templates)  # (citra karakter, huruf, nilai korelasi)

        teks = "".join(huruf for _, huruf, _ in hasil)
        rata = sum(n for _, _, n in hasil) / len(hasil)  # rata-rata korelasi
        self.teks_plat.config(text=teks)
        self.teks_timer.config(text=f"{time.time() - mulai:.3f} detik")
        self.teks_status.config(text=f"Selesai (r = {rata:.2f})")
        simpan(roi, hasil)

    def keluar(self):
        """Tombol Exit: hentikan video, lepas kamera, tutup jendela."""
        self.jendela.after_cancel(self.jadwal)
        self.kamera.release()
        self.jendela.destroy()

    def pusatkan_tampilan(self):
        """Geser seluruh komponen GUI ke tengah layar."""
        lebar = self.kanvas.winfo_width()
        tinggi = self.kanvas.winfo_height()

        # Ukuran rancangan awal GUI
        lebar_awal = 953
        tinggi_awal = 633

        # Hitung jarak agar tampilan berada di tengah
        geser_x = (lebar - lebar_awal) // 2
        geser_y = (tinggi - tinggi_awal) // 2

        # Geser seluruh komponen GUI
        self.kanvas.move("all", geser_x, geser_y)

        # Gambar ulang grid agar tetap memenuhi layar
        self.gambar_kisi()


def main():
    argumen = sys.argv[1] if len(sys.argv) > 1 else None

    if argumen == "bangun":              # bangun ulang template dari dataset, lalu selesai
        bangun_dari_dataset()
        return

    # pertama kali dijalankan: bangun template dari dataset kalau belum ada
    FOLDER_DATASET.mkdir(exist_ok=True)
    if not any(FOLDER_DATASET.glob("*.png")):
        print("Template dataset belum ada, membangun dari dataset...")
        bangun_dari_dataset()

    sumber = argumen if argumen is not None else SUMBER_KAMERA
    if str(sumber).isdigit():
        sumber = int(sumber)

    jendela = tk.Tk()
    jendela.state("zoomed")  # Membuka jendela dalam kondisi maksimal

    Aplikasi(jendela, sumber)
    jendela.mainloop()


if __name__ == "__main__":
    main()