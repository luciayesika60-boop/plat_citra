import base64
import csv
import sys
import threading
import time
import traceback
import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SUMBER_KAMERA = 0

DATASET_DIR = Path(r"D:\Kuliah Maody\Semester 5\pemroresan citra\New folder\plat_citra\dataset\dataset")
DATASET_CSV = DATASET_DIR.parent / "label (2).csv"
KOLOM_FILE, KOLOM_PLAT = None, None
MAKS_PER_KARAKTER = 30
MAKS_FOTO_DATASET = 300
LEBAR_MAKS_DATASET = 800

BOBOT_DATASET = 0.70
BOBOT_FONT = 0.30

AMBANG_TOLAK = 0.50

KORELASI_VERIFIKASI = 0.40
JUMLAH_FRAME = 5
FONT_FE = None

TINGGI, LEBAR = 42, 24
KARAKTER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
FOLDER = Path(__file__).parent
FOLDER_TEMPLATE_DATASET = FOLDER / "hasil_template_dataset"
FOLDER_TEMPLATE_FONT = FOLDER / "hasil_template_font"
FOLDER_HASIL = FOLDER / "hasil_deteksi"
EKSTENSI_FOTO = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def normalisasi(biner):
    biner = np.where(biner > 127, 255, 0).astype(np.uint8)
    y, x = np.nonzero(biner)
    if len(x) == 0:
        return np.zeros((TINGGI, LEBAR), np.uint8)
    potong = biner[y.min():y.max() + 1, x.min():x.max() + 1]
    h, w = potong.shape
    hb = TINGGI - 2
    wb = LEBAR - 2
    skala = min(wb / w, hb / h)
    lebar_baru = max(1, int(round(w * skala)))
    tinggi_baru = max(1, int(round(h * skala)))
    if skala < 1:
        interpolasi = cv2.INTER_AREA
    else:
        interpolasi = cv2.INTER_CUBIC
    kecil = cv2.resize(potong, (lebar_baru, tinggi_baru), interpolation=interpolasi)
    kecil = np.where(kecil > 127, 255, 0).astype(np.uint8)
    kanvas = np.zeros((TINGGI, LEBAR), np.uint8)
    atas = (TINGGI - tinggi_baru) // 2
    kiri = (LEBAR - lebar_baru) // 2
    kanvas[atas:atas + tinggi_baru, kiri:kiri + lebar_baru] = kecil
    return kanvas


def halus(biner):
    return cv2.GaussianBlur(biner.astype(np.float32) / 255.0, (5, 5), 1.0)


def korelasi(a, b):
    a = a.astype(float) - a.mean()
    b = b.astype(float) - b.mean()
    penyebut = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / penyebut) if penyebut else 0.0


def template_matching(karakter, templates):
    N = len(templates)
    matriks_korelasi = np.zeros(N)
    if N == 0:
        return matriks_korelasi
    K = 1
    while True:
        citra_template = templates[K - 1][1]
        matriks_korelasi[K - 1] = korelasi(karakter, citra_template)
        if K == N:
            break
        K = K + 1
    return matriks_korelasi


def skor_kelas(karakter, templates, k=2):
    matriks = template_matching(karakter, templates)
    per = {}
    for (c, _), nilai in zip(templates, matriks):
        per.setdefault(c, []).append(nilai)
    return {c: float(np.mean(sorted(v, reverse=True)[:k])) for c, v in per.items()}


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


def template_font_fe(berkas_font):
    font = ImageFont.truetype(str(berkas_font), 160)
    FOLDER_TEMPLATE_FONT.mkdir(exist_ok=True)
    for lama in FOLDER_TEMPLATE_FONT.glob("*.png"):
        lama.unlink()
    data = []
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
            citra = normalisasi(biner)
            data.append((c, citra))
            cv2.imwrite(str(FOLDER_TEMPLATE_FONT / f"{c}_{nama}.png"), citra)
    return data


def _muat_folder(berkas):
    data = []
    for f in berkas:
        gray = _baca_gray(f)
        if gray is None or f.stem[0].upper() not in KARAKTER:
            continue
        biner = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)[1]
        data.append((f.stem[0].upper(), halus(biner)))
    return data


def muat_template_font(berkas_font, paksa=False):
    berkas = sorted(FOLDER_TEMPLATE_FONT.glob("*.png")) if FOLDER_TEMPLATE_FONT.exists() else []
    if paksa or not berkas:
        template_font_fe(berkas_font)
        berkas = sorted(FOLDER_TEMPLATE_FONT.glob("*.png"))
    return _muat_folder(berkas)


def cari_baris(biner):
    H, W = biner.shape
    n, label, stat, _ = cv2.connectedComponentsWithStats(biner)
    calon = []
    for i in range(1, n):
        x, y, w, h, luas = stat[i]
        menempel_tepi = x <= 0 or y <= 0 or x + w >= W or y + h >= H
        if (not menempel_tepi and h >= max(12, 0.12 * H) and 0.08 * h <= w <= 1.5 * h
                and 0.15 <= luas / (w * h) <= 0.98):
            calon.append((x, y, w, h, i))
    if len(calon) > 80:
        calon = sorted(calon, key=lambda c: -c[3])[:80]
    baris = []
    for acuan in calon:
        _, ay, _, ah, _ = acuan
        satu = sorted(c for c in calon if 0.75 * ah <= c[3] <= 1.3 * ah
                      and abs((c[1] + c[3] / 2) - (ay + ah / 2)) <= 0.35 * ah)
        if 2 <= len(satu) <= 10 and satu not in baris:
            baris.append(satu)
    return label, baris


def _kandidat_biner(gray):
    blok = max(15, gray.shape[0] // 3) | 1
    pilihan = []
    for jenis in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        pilihan.append(cv2.threshold(gray, 0, 255, jenis + cv2.THRESH_OTSU)[1])
        geser = -10 if jenis == cv2.THRESH_BINARY else 10
        pilihan.append(cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, jenis, blok, geser))
    return pilihan



def segmentasi(gray, templates):
    pilihan = _kandidat_biner(gray)
    M = _matriks_template(templates)

    terbaik = (pilihan[0], [])
    prioritas_terbaik = None

    for biner in pilihan:
        label, semua_baris = cari_baris(biner)

        for baris in semua_baris:
            skor_font = 0.0

            for x, y, w, h, i in baris:
                citra = np.where(
                    label[y:y + h, x:x + w] == i,
                    255, 0
                ).astype(np.uint8)

                nilai = _korelasi_maks(
                    halus(normalisasi(citra)), M
                )

                skor_font += max(0.0, nilai - 0.7) * h

            jumlah_karakter = len(baris)
            tinggi_median = float(
                np.median([c[3] for c in baris])
            )
            posisi_y = float(
                np.mean([c[1] + c[3] / 2 for c in baris])
            )

            prioritas = (
                jumlah_karakter,
                tinggi_median,
                -posisi_y,
                skor_font
            )

            if prioritas_terbaik is None or prioritas > prioritas_terbaik:
                bersih = np.zeros_like(biner)

                for *_, i in baris:
                    bersih[label == i] = 255

                terbaik = (
                    bersih,
                    [c[:4] for c in baris]
                )
                prioritas_terbaik = prioritas

    return terbaik


_CACHE_M = {"ref": None, "n": -1, "M": None}


def _matriks_template(templates):
    if _CACHE_M["ref"] is not templates or _CACHE_M["n"] != len(templates):
        M = np.array([t[1].astype(np.float32).ravel() for t in templates]).reshape(len(templates), -1)
        M -= M.mean(axis=1, keepdims=True)
        panjang = np.linalg.norm(M, axis=1, keepdims=True)
        panjang[panjang == 0] = 1
        _CACHE_M.update(ref=templates, n=len(templates), M=M / panjang)
    return _CACHE_M["M"]


def _korelasi_maks(citra, M):
    if len(M) == 0:
        return 0.0
    a = citra.astype(np.float32).ravel()
    a -= a.mean()
    panjang = float(np.linalg.norm(a))
    return float((M @ a).max() / panjang) if panjang else 0.0


def segmentasi_berlabel(gray, n_karakter):
    terbaik, tinggi_terbaik = (None, []), 0
    for biner in _kandidat_biner(gray):
        label, semua = cari_baris(biner)
        for baris in semua:
            if len(baris) != n_karakter:
                continue
            tinggi = sum(c[3] for c in baris)
            if tinggi > tinggi_terbaik:
                bersih = np.zeros_like(biner)
                for *_, i in baris:
                    bersih[label == i] = 255
                terbaik, tinggi_terbaik = (bersih, [c[:4] for c in baris]), tinggi
    return terbaik


def luruskan(biner, kotak):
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
    potongan = []
    for x, y, w, h in kotak:
        p = biner[y:y + h, x:x + w]
        n, lab, stat, _ = cv2.connectedComponentsWithStats(p)
        if n > 2:
            besar = 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))
            p = np.where(lab == besar, 255, 0).astype(np.uint8)
        potongan.append(p)

    def geser(citra, s):
        h, w = citra.shape
        tambah = int(abs(s) * h) + 2
        matriks = np.float32([[1, s, tambah - s * h / 2], [0, 1, 0]])
        hasil = cv2.warpAffine(citra, matriks, (w + 2 * tambah, h))
        return cv2.threshold(hasil, 127, 255, cv2.THRESH_BINARY)[1]

    def ketajaman(p, s):
        return float((geser(p, s).sum(axis=0, dtype=float) ** 2).sum())

    kandidat = np.linspace(-0.35, 0.35, 29)
    if potongan:
        terbaik = float(np.median([max(kandidat, key=lambda s: ketajaman(p, s)) for p in potongan]))
    else:
        terbaik = 0.0
    return [geser(p, terbaik) for p in potongan]


def _baca_gray(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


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


def lolos_verifikasi(c, citra, templates_font):
    skor = skor_kelas(halus(citra), templates_font, k=2)
    if not skor:
        return False
    benar = skor.get(c, -1.0)
    terbaik = max(skor.values())
    if benar < KORELASI_VERIFIKASI:
        return False
    if benar < terbaik - 0.10:
        return False
    return True


def bangun_template_dataset(templates_font, lapor=print):
    if not (DATASET_DIR.exists() and DATASET_CSV.exists()):
        print(f"[dataset] folder/CSV tidak ditemukan:\n  {DATASET_DIR}\n  {DATASET_CSV}")
        return 0
    foto = {p.stem: p for p in DATASET_DIR.rglob("*") if p.suffix.lower() in EKSTENSI_FOTO}
    label = _baca_label()
    FOLDER_TEMPLATE_DATASET.mkdir(exist_ok=True)
    for lama in FOLDER_TEMPLATE_DATASET.glob("*.png"):
        lama.unlink()
    jumlah = dict.fromkeys(KARAKTER, 0)
    cocok = sum(1 for nama, _ in label if nama in foto)
    print(f"[dataset] foto di folder: {len(foto)} | baris label: {len(label)} | label yang punya foto: {cocok}")
    if cocok == 0:
        print("[dataset] TIDAK ADA nama di CSV yang cocok dengan foto. Contoh nama CSV:",
              [n for n, _ in label[:3]], "| contoh nama foto:", list(foto)[:3])
        print("          -> periksa KOLOM_FILE (kolom nama file) dan DATASET_DIR.")
        return 0

    dipakai = proses = cadangan = 0
    t0 = time.time()
    gagal = {"label_tidak_valid": 0, "foto_tidak_terbaca": 0, "jumlah_karakter_beda": 0,
             "template_tidak_lolos_verifikasi": 0}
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
        if gray.shape[1] > LEBAR_MAKS_DATASET:
            s = LEBAR_MAKS_DATASET / gray.shape[1]
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        biner, kotak = segmentasi(gray, templates_font)
        biner, kotak = luruskan(biner, kotak)
        if len(kotak) != len(plat):
            b2, k2 = segmentasi_berlabel(gray, len(plat))
            if len(k2) == len(plat):
                biner, kotak = luruskan(b2, k2)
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
            if c in jumlah and jumlah[c] < MAKS_PER_KARAKTER:
                citra = normalisasi(asli)
                if not lolos_verifikasi(c, citra, templates_font):
                    gagal["template_tidak_lolos_verifikasi"] += 1
                    continue
                jumlah[c] += 1
                cv2.imwrite(str(FOLDER_TEMPLATE_DATASET / f"{c}_{jumlah[c]:03d}.png"), citra)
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
    berkas = sorted(FOLDER_TEMPLATE_DATASET.glob("*.png")) if FOLDER_TEMPLATE_DATASET.exists() else []
    if paksa or not berkas:
        bangun_template_dataset(templates_font, lapor)
        berkas = sorted(FOLDER_TEMPLATE_DATASET.glob("*.png"))
    return _muat_folder(berkas)


def saring(templates, hanya_angka):
    return [t for t in templates if t[0].isdigit() == hanya_angka]


def cocokkan_karakter(karakter, tmpl_dataset, tmpl_font):
    s_font = skor_kelas(karakter, tmpl_font)
    s_data = skor_kelas(karakter, tmpl_dataset) if tmpl_dataset else {}
    gabung = {}
    sumber = {}
    semua_kelas = set(s_font) | set(s_data)
    for c in semua_kelas:
        skor_font = s_font.get(c)
        skor_dataset = s_data.get(c)
        if skor_font is not None and skor_dataset is not None:
            gabung[c] = BOBOT_DATASET * skor_dataset + BOBOT_FONT * skor_font
            sumber[c] = "dataset+font"
        elif skor_dataset is not None:
            gabung[c] = skor_dataset
            sumber[c] = "dataset"
        elif skor_font is not None:
            gabung[c] = skor_font
            sumber[c] = "font"
    if not gabung:
        return "?", -1.0, 0.0, "tidak ada"
    urut = sorted(gabung.items(), key=lambda item: (-item[1], item[0]))
    huruf, nilai = urut[0]
    kedua = urut[1][1] if len(urut) > 1 else 0.0
    margin = nilai - kedua
    return huruf, nilai, margin, sumber[huruf]


def koreksi(huruf, citra, margin):
    if huruf == "?" or margin >= 0.10:
        return huruf
    y, x = np.nonzero(citra > 127)
    if len(x) == 0:
        return huruf
    k = np.uint8(citra[y.min():y.max() + 1, x.min():x.max() + 1] > 127) * 255
    h, w = k.shape
    if huruf in ("6", "8", "9"):
        kontur, silsilah = cv2.findContours(k, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        lubang = []
        if silsilah is not None:
            for c, info in zip(kontur, silsilah[0]):
                if info[3] >= 0 and cv2.contourArea(c) > 0.02 * h * w:
                    _, atas, _, tinggi = cv2.boundingRect(c)
                    lubang.append((atas + tinggi / 2) / h)
        if len(lubang) >= 2:
            return "8"
        if len(lubang) == 1:
            return "6" if lubang[0] > 0.55 else "9" if lubang[0] < 0.45 else huruf
    if huruf in ("O", "C", "G"):
        tengah = k[int(0.35 * h):int(0.65 * h), int(0.75 * w):]
        isi = np.count_nonzero(tengah) / max(1, tengah.size)
        if isi < 0.15 and huruf == "O":
            return "C"
        if isi > 0.6 and huruf == "C":
            return "O"
    if huruf in ("O", "Q"):
        bawah = k[int(0.65 * h):]
        kiri = np.count_nonzero(bawah[:, :w // 2])
        kanan = np.count_nonzero(bawah[:, w - w // 2:])
        return "Q" if kanan > 1.3 * kiri else "O"
    return huruf


def kelompokkan(kotak):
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
    if not grup:
        return None
    x1, y1 = min(k[0] for k in grup), min(k[1] for k in grup)
    x2 = max(k[0] + k[2] for k in grup)
    y2 = max(k[1] + k[3] for k in grup)
    return cv2.copyMakeBorder(citra[y1:y2, x1:x2], 4, 4, 4, 4, cv2.BORDER_CONSTANT)


def kenali(biner, kotak, tmpl_dataset, tmpl_font):
    hasil = []
    if not kotak:
        return hasil
    grup = kelompokkan(kotak)
    pakai_tipe = sum(1 for g in grup if g) >= 2
    tegak = iter(tegakkan(biner, kotak))
    for nomor, isi in enumerate(grup):
        ds, ft = tmpl_dataset, tmpl_font
        if pakai_tipe:
            ds, ft = saring(ds, nomor == 1), saring(ft, nomor == 1)
        for _ in isi:
            asli = next(tegak)
            karakter = normalisasi(asli)
            huruf, nilai, margin, sumber = cocokkan_karakter(halus(karakter), ds, ft)
            huruf = "?" if nilai < AMBANG_TOLAK else koreksi(huruf, asli, margin)
            hasil.append((karakter, huruf, nilai, sumber))
    return hasil


def voting(daftar):
    daftar = [h for h in daftar if h]
    if not daftar:
        return []
    cacah = Counter(len(h) for h in daftar)
    skor_total = {p: sum(e[2] for h in daftar if len(h) == p for e in h) for p in cacah}
    panjang = max(cacah, key=lambda p: (cacah[p], skor_total[p]))
    pilih = [h for h in daftar if len(h) == panjang]
    akhir = []
    for pos in range(panjang):
        suara, wakil = {}, {}
        for h in pilih:
            citra, huruf, nilai, sumber = h[pos]
            suara[huruf] = suara.get(huruf, 0.0) + (nilai if huruf != "?" else 0.0)
            wakil.setdefault(huruf, []).append(h[pos])
        menang = max(suara, key=suara.get)
        contoh = max(wakil[menang], key=lambda e: e[2])
        rata = float(np.mean([e[2] for e in wakil[menang]]))
        akhir.append((contoh[0], menang, rata, contoh[3]))
    return akhir


def area_kotak(frame):
    H, W = frame.shape[:2]
    w = int(W * 0.96)
    h = min(int(w * 0.45), H)
    return (W - w) // 2, (H - h) // 2, w, h


def ambil_roi(frame):
    x, y, w, h = area_kotak(frame)
    return frame[y:y + h, x:x + w].copy()


def proses_roi(roi, tmpl_font):
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    biner, kotak = segmentasi(gray, tmpl_font)
    return luruskan(biner, kotak)


def gambar_bidikan(frame):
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
    FOLDER_HASIL.mkdir(exist_ok=True)
    nama = "kamera_" + time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(str(FOLDER_HASIL / f"{nama}.png"), roi)
    baris = []
    for i, (citra, huruf, nilai, sumber) in enumerate(hasil, 1):
        nama_huruf = huruf if huruf != "?" else "tanya"
        cv2.imwrite(str(FOLDER_HASIL / f"{nama}_karakter{i}_{nama_huruf}.png"), citra)
        baris.append(f"Karakter {i}: {huruf}  (skor = {nilai:.3f}, template {sumber})")
    baris.append("Plat terdeteksi: " + "".join(h for _, h, _, _ in hasil))
    (FOLDER_HASIL / f"{nama}_hasil.txt").write_text("\n".join(baris) + "\n", encoding="utf-8")
    print("\n".join(baris))


class Aplikasi:
    RANCANGAN = (953, 633)
    AXES = {1: (300, 50, 440, 380), 4: (24, 50, 250, 200),
            5: (24, 275, 78, 90), 6: (110, 275, 78, 90), 7: (196, 275, 78, 90),
            8: (24, 385, 250, 190)}

    def __init__(self, jendela, nomor_kamera, berkas_font, bangun=False):
        print("[1] membuat jendela")
        self.jendela = jendela
        jendela.title("Plate Recognition - versi 8")
        jendela.geometry("953x633")
        jendela.minsize(480, 320)
        jendela.state("zoomed") if sys.platform.startswith("win") else None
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
        self.teks_status = self.label(760, 152, 175, 45, "0", ("Arial", 11))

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

        self.tmpl_font, self.tmpl_dataset = [], []
        self.siap = False
        self.selesai = False
        self.pesan = "Membuka kamera..."
        self._pesan_tampil = None
        self.gagal_baca = 0
        self.jadwal2 = None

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
        if self.frame is None:
            self.teks_status.config(text="Tidak ada kamera")
            return
        if not self.tmpl_font:
            self.teks_status.config(text="Template font belum siap, tunggu")
            return
        mulai = time.time()
        roi = ambil_roi(self.frame)
        biner, kotak = proses_roi(roi, self.tmpl_font)
        self.data = (roi, biner, kotak)
        FOLDER_HASIL.mkdir(exist_ok=True)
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
        if not self.siap:
            self.teks_status.config(text="Template font belum siap, tunggu")
            return
        if not self.data or not self.data[2]:
            self.teks_status.config(text="Tekan Start dulu")
            return
        mulai = time.time()
        roi, biner, kotak = self.data
        daftar = [kenali(biner, kotak, self.tmpl_dataset, self.tmpl_font)]
        for _ in range(JUMLAH_FRAME - 1):
            if self.kamera is None:
                break
            time.sleep(0.06)
            ok, fr = self.kamera.read()
            if not ok:
                break
            b2, k2 = proses_roi(ambil_roi(fr), self.tmpl_font)
            if k2:
                daftar.append(kenali(b2, k2, self.tmpl_dataset, self.tmpl_font))
        hasil = voting(daftar)
        if not hasil:
            self.teks_status.config(text="Plat tidak terbaca")
            return
        teks = "".join(h for _, h, _, _ in hasil)
        rata = sum(n for _, _, n, _ in hasil) / len(hasil)
        dari_ds = sum(1 for *_, s in hasil if "dataset" in s)
        self.teks_plat.config(text=teks)
        self.teks_timer.config(text=f"{time.time() - mulai:.3f} detik")
        self.teks_status.config(
            text=f"Selesai r={rata:.2f} ({len(daftar)} frame, dataset {dari_ds}, font {len(hasil) - dari_ds})")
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