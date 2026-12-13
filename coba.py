"""
Pendeteksian plat nomor dengan template matching (Python + OpenCV)

Install  : pip install opencv-python numpy
Cek      : python plat_nomor.py cek
Template : python plat_nomor.py buat foto.jpg Z2093BV
Baca     : python plat_nomor.py baca foto_lain.jpg
Kamera   : python plat_nomor.py kamera        (atau: kamera 1)
"""
import glob
import os
import sys

import cv2
import numpy as np

FOLDER = r"D:\Kuliah Maody\Semester 5\pemroresan citra\Citra UAS\plat_citra\dataset"
BALIK = None                    # None = otomatis; True/False = paksa balik warna template
LEBAR, TINGGI = 24, 42          # ukuran karakter 42x24 (tinggi x lebar)


def binerisasi(gray):
    """Otsu; hasilnya selalu karakter putih di latar hitam."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, biner = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(biner) > 127:    # plat putih tulisan hitam -> dibalik
        biner = cv2.bitwise_not(biner)
    return biner


def segmentasi(plat):
    """Kembalikan (citra_biner, daftar kotak karakter dari kiri ke kanan)."""
    biner = binerisasi(plat)
    tinggi_plat, lebar_plat = biner.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(biner)

    kotak = []
    for x, y, w, h, luas in stats[1:n]:
        if (0.25 * tinggi_plat < h < 0.95 * tinggi_plat
                and w < 0.25 * lebar_plat
                and h > 0.9 * w
                and luas > 0.15 * w * h):
            kotak.append((int(x), int(y), int(w), int(h)))

    if kotak:                   # buang objek yang tingginya beda sendiri
        med = np.median([k[3] for k in kotak])
        kotak = [k for k in kotak if 0.8 * med < k[3] < 1.2 * med]
    return biner, sorted(kotak)


def cari_plat(gray):
    """Cari area persegi panjang yang paling banyak berisi karakter."""
    H, W = gray.shape
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tepi = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8))

    kandidat = [(0, 0, W, H)]   # kalau foto sudah berupa plat yang di-crop
    for peta in (otsu, cv2.bitwise_not(otsu), tepi):
        kontur, _ = cv2.findContours(peta, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in kontur:
            x, y, w, h = cv2.boundingRect(c)
            if 1.8 < w / h < 6 and w * h > 0.01 * W * H:
                kandidat.append((x, y, w, h))

    def skor(k):
        x, y, w, h = k
        jumlah = len(segmentasi(gray[y:y + h, x:x + w])[1])
        valid = jumlah if 3 <= jumlah <= 9 else 0
        return (valid, -w * h)  # karakter terbanyak, lalu area terkecil

    return max(kandidat, key=skor)


def potong_karakter(biner, kotak):
    x, y, w, h = kotak
    return cv2.resize(biner[y:y + h, x:x + w], (LEBAR, TINGGI),
                      interpolation=cv2.INTER_NEAREST)


def muat_template():
    """Baca template, baik dataset/A/xxx.jpg maupun dataset/A_1.png."""
    data = []
    for akar, _, files in os.walk(FOLDER):
        induk = os.path.basename(akar)
        for nama in files:
            if not nama.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            # label = nama subfolder (kalau 1 karakter), selain itu huruf pertama file
            label = (induk if len(induk) == 1 else nama[0]).upper()
            # imdecode aman untuk path yang berisi karakter non-ASCII
            buf = np.fromfile(os.path.join(akar, nama), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if img is None or not label.isalnum():
                continue
            _, biner = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            data.append((label, biner))
    if not data:
        return []

    balik = BALIK
    if balik is None:           # tepi gambar kebanyakan putih -> latar putih
        tepi = [np.mean(np.r_[b[0], b[-1], b[:, 0], b[:, -1]]) for _, b in data]
        balik = np.median(tepi) > 127

    hasil = []
    for label, biner in data:
        if balik:
            biner = cv2.bitwise_not(biner)
        x, y, w, h = cv2.boundingRect(biner)    # buang margin kosong
        if w and h:
            hasil.append((label, potong_karakter(biner, (x, y, w, h))))
    return hasil


def cek_template():
    """Tampilkan jumlah template per karakter dan simpan contohnya."""
    contoh, jumlah = {}, {}
    for label, img in muat_template():
        contoh.setdefault(label, img)
        jumlah[label] = jumlah.get(label, 0) + 1
    if not contoh:
        sys.exit(f"Tidak ada gambar terbaca di: {FOLDER}")
    for label in sorted(jumlah):
        print(f"{label}: {jumlah[label]} gambar")
    deret = [cv2.copyMakeBorder(contoh[k], 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=128)
             for k in sorted(contoh)]
    cv2.imwrite("cek_template.png", np.hstack(deret))
    print("Buka cek_template.png: karakter harus PUTIH, latar HITAM.")


def cocokkan(karakter, templates, boleh):
    """Korelasi ke semua template, ambil yang terbesar."""
    hasil = []
    for label, tpl in templates:
        if boleh(label):
            nilai = cv2.matchTemplate(karakter, tpl, cv2.TM_CCOEFF_NORMED)[0][0]
            hasil.append((float(nilai), label))
    return max(hasil) if hasil else (0.0, "?")


def kelompokkan(kotak):
    """Pisahkan huruf depan | angka | huruf belakang dari jarak antarkarakter."""
    batas = 0.35 * np.median([k[3] for k in kotak])
    grup = [[kotak[0]]]
    for kiri, kanan in zip(kotak, kotak[1:]):
        if kanan[0] - (kiri[0] + kiri[2]) > batas:
            grup.append([])
        grup[-1].append(kanan)
    return grup


def proses(path):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Gambar tidak ditemukan: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x, y, w, h = cari_plat(gray)
    biner, kotak = segmentasi(gray[y:y + h, x:x + w])

    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    for cx, cy, cw, ch in kotak:
        cv2.rectangle(img, (x + cx, y + cy), (x + cx + cw, y + cy + ch), (0, 0, 255), 1)
    cv2.imwrite("hasil.png", img)

    if not kotak:
        sys.exit("Karakter tidak ditemukan. Coba crop fotonya di sekitar plat.")
    return biner, kotak


def buat_template(path, teks):
    biner, kotak = proses(path)
    teks = teks.replace(" ", "").upper()
    if len(kotak) != len(teks):
        sys.exit(f"Terdeteksi {len(kotak)} karakter, teks berisi {len(teks)}. Cek hasil.png")
    os.makedirs(FOLDER, exist_ok=True)
    for label, k in zip(teks, kotak):
        nomor = len(glob.glob(os.path.join(FOLDER, f"{label}_*.png")))
        cv2.imwrite(os.path.join(FOLDER, f"{label}_{nomor}.png"), potong_karakter(biner, k))
    print(f"{len(teks)} template disimpan di folder '{FOLDER}'")


def baca(path):
    templates = muat_template()
    if not templates:
        sys.exit("Template masih kosong, jalankan mode 'buat' dulu.")
    biner, kotak = proses(path)
    grup = kelompokkan(kotak)

    teks = []
    for i, g in enumerate(grup):
        if len(grup) in (2, 3):     # tengah = angka, lainnya = huruf
            boleh = str.isdigit if i == 1 else str.isalpha
        else:
            boleh = str.isalnum
        bagian = ""
        for k in g:
            nilai, label = cocokkan(potong_karakter(biner, k), templates, boleh)
            print(f"  {label}  korelasi = {nilai:.3f}")
            bagian += label
        teks.append(bagian)
    print("Nomor plat:", " ".join(teks))


def kamera(sumber="0"):
    """SPASI = potret lalu baca, ESC = keluar."""
    cap = cv2.VideoCapture(int(sumber) if sumber.isdigit() else sumber)
    if not cap.isOpened():
        sys.exit("Kamera tidak bisa dibuka. Coba nomor 1, atau cek alamatnya.")
    os.makedirs("uji", exist_ok=True)
    cv2.namedWindow("Kamera", cv2.WINDOW_NORMAL)    # jendela ikut muat di layar

    siap = False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = W // 20, H // 10, W * 19 // 20, H * 9 // 10   # kotak bantu
        tampil = frame.copy()
        cv2.rectangle(tampil, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.imshow("Kamera", tampil)
        if not siap:
            cv2.resizeWindow("Kamera", 960, 960 * H // W)
            siap = True

        tombol = cv2.waitKey(1) & 0xFF
        if tombol == 27:
            break
        if tombol == 32:
            nomor = 1
            while os.path.exists(os.path.join("uji", f"foto_{nomor}.jpg")):
                nomor += 1
            path = os.path.join("uji", f"foto_{nomor}.jpg")
            cv2.imwrite(path, frame[y1:y2, x1:x2])
            print("Tersimpan:", path)
            try:
                baca(path)
            except SystemExit as pesan:     # gagal baca, kamera tetap jalan
                print(pesan)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "cek":
        cek_template()
    elif len(sys.argv) == 4 and sys.argv[1] == "buat":
        buat_template(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == "baca":
        baca(sys.argv[2])
    elif len(sys.argv) in (2, 3) and sys.argv[1] == "kamera":
        kamera(*sys.argv[2:])
    elif len(sys.argv) == 1:        # tombol Run -> langsung kamera
        kamera("1")                 # ganti "0" untuk webcam laptop
    else:
        print(__doc__)