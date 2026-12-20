"""Tampilan kamera untuk coba.py. Simpan satu folder dengan coba.py, lalu Run file ini."""
import time
from collections import Counter, deque

import cv2
import numpy as np

from coba import root, out, BATAS_SKOR, praproses, cocokkan, muat_manual, main

KAMERA = 1                      # 1 = DroidCam / webcam tambahan, 0 = webcam laptop
NAMA = "Deteksi Plat Nomor"

# warna (BGR)
ASPAL, PANEL = (36, 33, 31), (54, 49, 46)
PUTIH, REDUP = (242, 242, 242), (170, 162, 154)
KUNING, HIJAU, MERAH = (40, 190, 245), (110, 200, 80), (80, 90, 230)
FONT = cv2.FONT_HERSHEY_DUPLEX


def tulis(img, teks, pos, skala=0.55, warna=PUTIH, tebal=1):
    cv2.putText(img, teks, pos, FONT, skala, warna, tebal, cv2.LINE_AA)


def lebar_teks(teks, skala, tebal=1):
    return cv2.getTextSize(teks, FONT, skala, tebal)[0][0]


def pasang(kanvas, img, x, y, l, t):
    """Tempel gambar di tengah area (x, y, l, t) tanpa mengubah perbandingan."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = min(l / img.shape[1], t / img.shape[0])
    w, h = max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))
    kiri, atas = x + (l - w) // 2, y + (t - h) // 2
    kanvas[atas:atas + h, kiri:kiri + w] = cv2.resize(img, (w, h))


def kartu(kanvas, judul, y, tinggi):
    cv2.rectangle(kanvas, (912, y), (1264, y + tinggi), PANEL, -1)
    tulis(kanvas, judul, (926, y + 24), 0.5, REDUP)


def gambar_panduan(frame, x, y, l, t, warna):
    """Gelapkan luar area baca, beri siku di keempat sudut."""
    hasil = (frame * 0.45).astype(np.uint8)
    hasil[y:y + t, x:x + l] = frame[y:y + t, x:x + l]
    tebal, p = max(2, frame.shape[1] // 250), l // 10
    for sx, ax in ((x, 1), (x + l, -1)):
        for sy, ay in ((y, 1), (y + t, -1)):
            cv2.line(hasil, (sx, sy), (sx + ax * p, sy), warna, tebal)
            cv2.line(hasil, (sx, sy), (sx, sy + ay * p), warna, tebal)
    return hasil


def susun(d, ketikan, pesan):
    """Susun seluruh jendela 1280 x 720."""
    kanvas = np.full((720, 1280, 3), ASPAL, np.uint8)
    mengetik = ketikan is not None
    warna = KUNING if mengetik else HIJAU if d["jelas"] else MERAH
    status = "Ketik nomor" if mengetik else "Terlihat" if d["jelas"] else "Tidak terlihat"

    # judul dan status
    tulis(kanvas, "Deteksi Plat Nomor", (18, 44), 0.95, PUTIH, 2)
    tulis(kanvas, "template matching", (360, 44), 0.55, REDUP)
    w = lebar_teks(status, 0.65)
    cv2.rectangle(kanvas, (1234 - w, 16), (1264, 56), warna, -1)
    tulis(kanvas, status, (1249 - w, 43), 0.65, ASPAL)

    # kamera
    cv2.rectangle(kanvas, (16, 72), (896, 656), (0, 0, 0), -1)
    pasang(kanvas, gambar_panduan(d["frame"], *d["area"], warna), 16, 72, 880, 584)

    # nomor plat, digambar seperti plat
    kartu(kanvas, "Nomor plat", 72, 164)
    cv2.rectangle(kanvas, (926, 112), (1250, 220), (250, 250, 250), -1)
    cv2.rectangle(kanvas, (933, 119), (1243, 213), (20, 20, 20), 3)
    isi = (ketikan + "_") if mengetik else (d["teks"] or "- - -")
    skala = min(1.7, 290 / max(1, lebar_teks(isi, 1, 3)))
    tulis(kanvas, isi, (1088 - lebar_teks(isi, skala, 3) // 2, 166 + int(11 * skala)),
          skala, (20, 20, 20), 3)

    # korelasi, garis kuning = batas "terlihat"
    kartu(kanvas, "Korelasi frame ini", 248, 84)
    skor = min(1.0, max(0.0, d["skor"]))
    tulis(kanvas, f"{skor:.2f}", (1206, 272), 0.55)
    cv2.rectangle(kanvas, (926, 296), (1250, 310), ASPAL, -1)
    cv2.rectangle(kanvas, (926, 296), (926 + int(324 * skor), 310),
                  HIJAU if skor >= BATAS_SKOR else MERAH, -1)
    bx = 926 + int(324 * BATAS_SKOR)
    cv2.line(kanvas, (bx, 290), (bx, 316), KUNING, 2)

    kartu(kanvas, "Citra biner", 344, 152)
    pasang(kanvas, d["biner"], 926, 378, 324, 106)

    kartu(kanvas, f"Segmentasi: {len(d['chars'])} karakter", 508, 148)
    if d["chars"]:
        deret = np.hstack([cv2.copyMakeBorder(c, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=110)
                           for c in d["chars"]])
        pasang(kanvas, deret, 926, 542, 324, 100)
    else:
        tulis(kanvas, "Dekatkan plat ke area terang", (926, 596), 0.5, REDUP)

    # tombol dan pesan
    tombol = ((("Enter", "Simpan template"), ("Esc", "Batal")) if mengetik else
              (("T", "Jadikan template"), ("S", "Simpan foto"), ("Q", "Keluar")))
    x = 16
    for kunci, arti in tombol:
        w = lebar_teks(kunci, 0.55) + 20
        cv2.rectangle(kanvas, (x, 674), (x + w, 708), PUTIH, 1)
        tulis(kanvas, kunci, (x + 10, 697), 0.55)
        tulis(kanvas, arti, (x + w + 10, 697), 0.55, REDUP)
        x += w + lebar_teks(arti, 0.55) + 40
    if pesan:
        tulis(kanvas, pesan, (1264 - lebar_teks(pesan, 0.55), 697), 0.55, KUNING)
    return kanvas


def jalankan():
    if not list((out / "template").glob("*.png")):
        print("Membuat template dari dataset, tunggu beberapa menit...")
        main()
    template = {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32)
                for p in (out / "template").glob("*.png")}
    muat_manual(template)
    if not template:
        raise SystemExit("Template belum terbentuk.")

    kamera = cv2.VideoCapture(KAMERA)
    if not kamera.isOpened():
        raise SystemExit("Kamera tidak bisa dibuka. Cek DroidCam atau ganti angka KAMERA.")

    cv2.namedWindow(NAMA, cv2.WINDOW_NORMAL)    # bisa diubah ukurannya, tidak terpotong
    cv2.resizeWindow(NAMA, 1120, 630)

    riwayat = deque(maxlen=20)
    data, ketikan = None, None      # ketikan != None berarti sedang mengisi template
    pesan, waktu_pesan = "", 0.0

    def lapor(teks):
        nonlocal pesan, waktu_pesan
        pesan, waktu_pesan = teks, time.time()
        print(teks)

    while True:
        ok, frame = kamera.read()
        if not ok:
            print("Gambar dari kamera tidak terbaca.")
            break

        if ketikan is None:         # saat mengetik, gambar dibekukan
            H, W = frame.shape[:2]
            l = int(W * 0.7)
            t = min(l // 3, H)
            x, y = (W - l) // 2, (H - t) // 2
            roi = frame[y:y + t, x:x + l].copy()

            _, _, biner, _, kotak, chars = praproses(roi)
            teks, skor = cocokkan(chars, kotak, template)
            jelas = 4 <= len(teks) <= 9 and skor >= BATAS_SKOR
            riwayat.append(teks if jelas else "")
            teks = Counter(riwayat).most_common(1)[0][0]
            data = dict(frame=frame, roi=roi, area=(x, y, l, t), biner=biner,
                        chars=chars, teks=teks, skor=skor, jelas=teks != "")

        if time.time() - waktu_pesan > 3:
            pesan = ""
        cv2.imshow(NAMA, susun(data, ketikan, pesan))
        k = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(NAMA, cv2.WND_PROP_VISIBLE) < 1:   # tombol X
            break

        if ketikan is not None:
            if k == 27:
                ketikan = None
            elif k == 8:
                ketikan = ketikan[:-1]
            elif k in (10, 13):
                if len(ketikan) != len(data["chars"]):
                    lapor(f"Terpotong {len(data['chars'])} karakter, diketik {len(ketikan)}")
                else:
                    (root / "template_manual").mkdir(exist_ok=True)
                    for huruf, c in zip(ketikan, data["chars"]):
                        cv2.imwrite(str(root / "template_manual" / f"{huruf}.png"), c)
                    muat_manual(template)
                    lapor("Template disimpan: " + ketikan)
                    ketikan = None
            elif k < 128 and chr(k).isalnum() and len(ketikan) < 10:
                ketikan += chr(k).upper()
        elif k in (ord("q"), ord("Q"), 27):
            break
        elif k in (ord("t"), ord("T")):
            if data["chars"]:
                ketikan = ""
            else:
                lapor("Belum ada karakter terdeteksi")
        elif k in (ord("s"), ord("S")):
            nama = f"kamera_{time.strftime('%H%M%S')}.jpg"
            cv2.imwrite(str(out / nama), data["roi"])
            lapor("Disimpan: " + nama)

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    jalankan()