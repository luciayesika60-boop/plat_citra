"""Deteksi plat nomor dengan template matching, tampilan GUI seperti Gambar 11 jurnal.

Pemakaian:  python run.py        (sesuai SUMBER_KAMERA)
            python run.py 0      (kamera nomor 0)
Alur: arahkan plat ke siku hijau -> Start (langsung dibaca).
"""
import base64
import math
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
FOLDER_TEMPLATE = Path(__file__).parent / "hasil_template"
FOLDER_HASIL = Path(__file__).parent / "hasil_deteksi"

#BINERISASI (MENGHITAMKAN LATAR DAN MEMUTIHKAN KARAKTER) 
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
    return data + template_font()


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


def cari_baris(biner):
    """Dari satu citra biner, ambil komponen yang sejajar dan sama tinggi (deretan karakter)."""
    H, W = biner.shape
    n, label, stat, _ = cv2.connectedComponentsWithStats(biner)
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
    potongan = [biner[y:y + h, x:x + w] for x, y, w, h in kotak]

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
    if not grup:
        return None
    x1, y1 = min(k[0] for k in grup), min(k[1] for k in grup)
    x2 = max(k[0] + k[2] for k in grup)
    y2 = max(k[1] + k[3] for k in grup)
    return cv2.copyMakeBorder(citra[y1:y2, x1:x2], 4, 4, 4, 4, cv2.BORDER_CONSTANT)


def area_kotak(frame):
    """Area yang dibaca: hampir selebar layar, supaya plat tidak terpotong."""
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
    """Tampilan GUI mengikuti Gambar 11 pada jurnal.

    Jendela bisa diperbesar (tombol maximize / tarik tepi / F11 layar penuh);
    seluruh isi ikut membesar dengan rasio tetap.
    """

    RANCANGAN = (953, 633)  # ukuran dasar tata letak
    AXES = {1: (300, 50, 440, 380), 4: (24, 50, 250, 200),
            5: (24, 275, 78, 90), 6: (110, 275, 78, 90), 7: (196, 275, 78, 90),
            8: (24, 385, 250, 190)}

    def __init__(self, jendela, nomor_kamera):
        print("[1] membuat jendela")
        self.jendela = jendela
        jendela.title("Plate Recognition - versi 6")
        jendela.geometry("953x633")
        jendela.minsize(480, 320)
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

        # kanan atas: dua kotak Timer dan Status
        self.label(760, 50, 175, 20, "Timer", ("Arial", 9, "bold"))
        self.teks_timer = self.label(760, 72, 175, 45, "0", ("Arial", 12))
        self.label(760, 130, 175, 20, "Status", ("Arial", 9, "bold"))
        self.teks_status = self.label(760, 152, 175, 45, "0", ("Arial", 12))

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

        # tampilkan jendela dulu, baru muat template dan buka kamera
        self.teks_status.config(text="Memuat template...")
        jendela.update()
        print("[2] memuat template")
        self.templates = muat_template()

        self.teks_status.config(text="Membuka kamera...")
        jendela.update()
        print("[3] membuka kamera", nomor_kamera)
        if isinstance(nomor_kamera, int):
            self.kamera = cv2.VideoCapture(nomor_kamera, cv2.CAP_DSHOW)  # lebih cepat di Windows
        else:
            self.kamera = cv2.VideoCapture(nomor_kamera)
        if not self.kamera.isOpened():
            messagebox.showerror("Kamera", f"Kamera {nomor_kamera} tidak bisa dibuka.")

        print("[4] siap")
        self.teks_status.config(text="Siap")
        self.susun()
        self.perbarui_video()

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
        lbl = tk.Label(self.kanvas, text=teks, font=font, fg=warna, bg="#f0f0f0")
        id_ = self.kanvas.create_window(x, y, window=lbl, anchor="nw", width=w, height=h)
        self.elemen.append(("win", id_, (x, y, w, h), lbl, font))
        return lbl

    def tombol(self, teks, x, y, w, h, perintah):
        font = ("Arial", 9)
        btn = tk.Button(self.kanvas, text=teks, font=font, command=perintah)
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
        ok, frame = self.kamera.read()
        if ok:
            self.frame = frame
            layar = frame.copy()
            gambar_bidikan(layar)
            self.tampil(1, layar)
        self.jadwal = self.jendela.after(30, self.perbarui_video)

    def capture(self):
        """Tombol Start: ambil gambar, pre-processing, dan segmentasi."""
        if self.frame is None:
            self.teks_status.config(text="Tidak ada kamera")
            return
        mulai = time.time()
        x, y, w, h = area_kotak(self.frame)
        roi = self.frame[y:y + h, x:x + w].copy()
        gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        biner, kotak = segmentasi(gray, self.templates)
        biner, kotak = luruskan(biner, kotak, self.templates)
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
        if kotak:
            self.cocokkan()  # langsung baca, tidak perlu menekan tombol lagi
        else:
            self.teks_status.config(text="Plat tidak terbaca")

    def cocokkan(self):
        """Tombol template matching: kenali setiap karakter hasil segmentasi."""
        if not self.data or not self.data[2]:
            self.teks_status.config(text="Tekan Start dulu")
            return
        mulai = time.time()
        roi, biner, kotak = self.data
        hasil = []
        grup = kelompokkan(kotak)
        tegak = iter(tegakkan(biner, kotak))
        for nomor, isi in enumerate(grup):
            pilihan = self.templates
            if all(grup):  # format plat: huruf - angka - huruf (membedakan O/0, B/8)
                pilihan = [t for t in pilihan if t[0].isdigit() == (nomor == 1)]
            for _ in isi:
                asli = next(tegak)
                karakter = normalisasi(asli)
                huruf, nilai = template_matching(karakter, pilihan)
                hasil.append((karakter, koreksi(huruf, asli), nilai))
        teks = "".join(huruf for _, huruf, _ in hasil)
        self.teks_plat.config(text=teks)
        self.teks_timer.config(text=f"{time.time() - mulai:.3f} detik")
        self.teks_status.config(text="Selesai")
        simpan(roi, hasil)

    def keluar(self):
        self.jendela.after_cancel(self.jadwal)
        self.kamera.release()
        self.jendela.destroy()


def main():
    sumber = sys.argv[1] if len(sys.argv) > 1 else SUMBER_KAMERA
    if str(sumber).isdigit():
        sumber = int(sumber)  # nomor kamera; selain angka dianggap alamat DroidCam
    jendela = tk.Tk()          # buat jendela utama Tkinter
    Aplikasi(jendela, sumber)
    jendela.mainloop()

if __name__ == "__main__":
    main()