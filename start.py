"""Deteksi plat nomor kendaraan dengan template matching (korelasi).

Pemakaian:
    python deteksi_plat.py plat.jpg      # gambar plat yang sudah di-crop
    python deteksi_plat.py               # demo dengan plat buatan

Folder 'hasil_template/' berisi satu template per karakter: A.png ... Z.png,
0.png ... 9.png (dibuat otomatis bila belum ada, boleh diganti dengan font plat asli).
Varian boleh ditambah: A_2.png, A_3.png, dst.
Hasil deteksi disimpan di folder 'hasil_deteksi/'.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

TINGGI, LEBAR = 42, 24
KARAKTER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
FOLDER_TEMPLATE = Path("hasil_template")
FOLDER_HASIL = Path("hasil_deteksi")


def binerisasi(gray):
    """Ubah ke citra biner dengan karakter putih dan latar hitam."""
    _, biner = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(biner == 255) > 0.5:  # latar terang -> dibalik
        biner = cv2.bitwise_not(biner)
    return biner


def normalisasi(biner):
    """Potong pas ke karakter, lalu taruh di kanvas 42x24 tanpa mengubah rasio."""
    y, x = np.nonzero(biner)
    if len(x) == 0:
        return np.zeros((TINGGI, LEBAR), np.uint8)
    potong = biner[y.min():y.max() + 1, x.min():x.max() + 1]
    h, w = potong.shape
    skala = min((TINGGI - 2) / h, (LEBAR - 2) / w)
    hb, wb = max(1, round(h * skala)), max(1, round(w * skala))
    kecil = cv2.resize(potong, (wb, hb), interpolation=cv2.INTER_AREA)
    kanvas = np.zeros((TINGGI, LEBAR), np.uint8)
    atas, kiri = (TINGGI - hb) // 2, (LEBAR - wb) // 2
    kanvas[atas:atas + hb, kiri:kiri + wb] = kecil
    return kanvas


def gambar_teks(teks, ukuran=(120, 100)):
    img = np.zeros(ukuran, np.uint8)
    cv2.putText(img, teks, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 3, 255, 8)
    return img


def buat_template():
    """Buat template per karakter (A-Z, 0-9) yang belum ada di folder."""
    FOLDER_TEMPLATE.mkdir(exist_ok=True)
    for c in KARAKTER:
        berkas = FOLDER_TEMPLATE / f"{c}.png"
        if not berkas.exists():  # template milik sendiri tidak ditimpa
            cv2.imwrite(str(berkas), normalisasi(gambar_teks(c)))


def muat_template():
    """Basis data template berupa daftar (label, citra)."""
    buat_template()
    data = []
    for f in sorted(FOLDER_TEMPLATE.glob("*.png")):
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        _, biner = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        tepi = np.concatenate([biner[0], biner[-1], biner[:, 0], biner[:, -1]])
        if tepi.mean() > 127:  # latar putih -> dibalik
            biner = cv2.bitwise_not(biner)
        data.append((f.stem[0].upper(), normalisasi(biner)))
    return data


def korelasi(a, b):
    """r = sum((A-mA)(B-mB)) / sqrt(sum((A-mA)^2) * sum((B-mB)^2))"""
    a = a.astype(float) - a.mean()
    b = b.astype(float) - b.mean()
    penyebut = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / penyebut) if penyebut else 0.0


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


def segmentasi(gray):
    """Kembalikan citra tiap karakter, urut dari kiri ke kanan."""
    biner = binerisasi(gray)
    H, W = biner.shape
    n, label, stat, _ = cv2.connectedComponentsWithStats(biner)
    calon = []
    for i in range(1, n):
        x, y, w, h, luas = stat[i]
        if 0.3 * H <= h <= 0.95 * H and w <= 0.25 * W and luas >= 0.002 * H * W:
            calon.append((x, y, w, h, i))
    if not calon:
        return []
    # buang komponen yang jauh lebih pendek (baut, tulisan masa berlaku, dll.)
    tinggi_acuan = np.median([c[3] for c in calon])
    calon = sorted(c for c in calon if c[3] >= 0.75 * tinggi_acuan)
    return [normalisasi(np.where(label[y:y + h, x:x + w] == i, 255, 0).astype(np.uint8))
            for x, y, w, h, i in calon]


def plat_demo():
    img = np.full((140, 560), 20, np.uint8)
    cv2.putText(img, "AB 4267 XY", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 235, 7)
    derau = np.random.default_rng(0).normal(0, 10, img.shape)
    return np.clip(img + derau, 0, 255).astype(np.uint8)


def main():
    if len(sys.argv) > 1:
        gray = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise SystemExit(f"Gambar tidak bisa dibaca: {sys.argv[1]}")
    else:
        gray = plat_demo()

    templates = muat_template()
    FOLDER_HASIL.mkdir(exist_ok=True)
    nama = Path(sys.argv[1]).stem if len(sys.argv) > 1 else "demo"
    cv2.imwrite(str(FOLDER_HASIL / f"{nama}_biner.png"), binerisasi(gray))
    laporan = []
    hasil = ""
    for nomor, karakter in enumerate(segmentasi(gray), 1):
        huruf, nilai = template_matching(karakter, templates)
        hasil += huruf
        cv2.imwrite(str(FOLDER_HASIL / f"{nama}_karakter{nomor}_{huruf}.png"), karakter)
        laporan.append(f"Karakter {nomor}: {huruf}  (korelasi = {nilai:.3f})")
    laporan.append(f"Plat terdeteksi: {hasil or '(tidak ada karakter)'}")
    teks = "\n".join(laporan)
    print(teks)
    (FOLDER_HASIL / f"{nama}_hasil.txt").write_text(teks + "\n", encoding="utf-8")
    print(f"Hasil disimpan di folder '{FOLDER_HASIL}'")


if __name__ == "__main__":
    main()