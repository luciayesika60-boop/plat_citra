"""Pengenalan plat nomor dengan template matching (tahapan Sarief dkk., 2019)."""
from pathlib import Path
import csv
import shutil
import time
from collections import Counter, deque
import cv2
import numpy as np

root = Path(__file__).parent
base = root / "dataset"
out = root / "hasil_template"

TINGGI = 150          # tinggi citra setelah diseragamkan
UKURAN = (24, 42)     # (lebar, tinggi) karakter, paper: 42 x 24
BATAS_SKOR = 0.45     # batas rata-rata korelasi untuk "terlihat"


def cari_karakter(biner):
    """Hapus objek bukan karakter, beri label, ambil baris nomor utama."""
    H, W = biner.shape
    _, peta, stats, _ = cv2.connectedComponentsWithStats(biner)
    kand = [(x, y, w, h, i) for i, (x, y, w, h, a) in enumerate(stats)
            if i > 0 and 0.25 * H < h < 0.9 * H and 0.012 * W < w < 0.2 * W
            and a > 0.15 * w * h]
    if not kand:
        return peta, []
    # baris utama = karakter paling tinggi (masa berlaku lebih kecil, terbuang)
    acuan = max(kand, key=lambda k: sum(0.8 * k[3] < j[3] < 1.2 * k[3] for j in kand) * k[3])
    tengah = acuan[1] + acuan[3] / 2
    baris = [k for k in kand if 0.75 * acuan[3] < k[3] < 1.25 * acuan[3]
             and abs(k[1] + k[3] / 2 - tengah) < 0.35 * acuan[3]]
    return peta, sorted(baris)


def normalisasi(c):
    """Samakan ukuran karakter tanpa membuat '1' atau 'I' menjadi gepeng."""
    h, w = c.shape
    lebar = max(w, round(h * UKURAN[0] / UKURAN[1]))
    kanvas = np.zeros((h, lebar), np.uint8)
    kiri = (lebar - w) // 2
    kanvas[:, kiri:kiri + w] = c
    return cv2.resize(kanvas, UKURAN)


def praproses(img):
    img = cv2.resize(img, (max(1, round(img.shape[1] * TINGGI / img.shape[0])), TINGGI))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)                      # grayscaling
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, biner = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # binerisasi
    # coba plat hitam maupun putih, pilih yang karakternya paling banyak
    pilihan = []
    for b in (biner, cv2.bitwise_not(biner)):
        peta, kotak = cari_karakter(b)
        jumlah = len(kotak) if len(kotak) <= 9 else 0
        pilihan.append((jumlah, -(b > 0).mean(), b, peta, kotak))
    _, _, biner, peta, kotak = max(pilihan, key=lambda p: p[:2])

    # cropping area nomor: hanya atas-bawah, lebar plat tetap utuh
    y1, y2, x1, x2 = 0, TINGGI, 0, img.shape[1]
    if len(kotak) >= 4:        # kalau karakter terdeteksi sedikit, jangan dipotong
        margin = int(np.median([k[3] for k in kotak]) * 0.3)
        y1 = max(0, min(k[1] for k in kotak) - margin)
        y2 = min(TINGGI, max(k[1] + k[3] for k in kotak) + margin)

    terlabel = cv2.cvtColor(biner, cv2.COLOR_GRAY2BGR)                # pelabelan
    chars = []
    for n, (x, y, w, h, i) in enumerate(kotak, 1):
        cv2.rectangle(terlabel, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(terlabel, str(n), (x, max(12, y - 3)), 0, 0.5, (0, 0, 255), 2)
        chars.append(normalisasi((peta[y:y + h, x:x + w] == i).astype(np.uint8) * 255))  # segmentasi
    return img, gray[y1:y2, x1:x2], biner[y1:y2, x1:x2], terlabel[max(0, y1 - 15):y2, x1:x2], kotak, chars


def cocokkan(chars, kotak, template):
    """Korelasi dengan template; dibagi huruf depan, angka, huruf belakang."""
    n = len(chars)
    if n == 0:
        return "", 0.0
    nilai = [{h: float(cv2.matchTemplate(c.astype(np.float32), t, cv2.TM_CCOEFF_NORMED)[0][0])
              for h, t in template.items()} for c in chars]
    celah = [max(0, kotak[i + 1][0] - kotak[i][0] - kotak[i][2]) / kotak[i][3]
             for i in range(n - 1)]

    def terbaik(i, angka):
        calon = [h for h in nilai[i] if h.isdigit() == angka] or list(nilai[i])
        return max(calon, key=nilai[i].get)

    hasil = []
    for a in (1, 2):                       # jumlah huruf depan
        for d in (1, 2, 3, 4):             # jumlah angka
            if not 0 <= n - a - d <= 3:    # jumlah huruf belakang
                continue
            teks = [terbaik(i, a <= i < a + d) for i in range(n)]
            skor = [nilai[i][t] for i, t in enumerate(teks)]
            bonus = celah[a - 1] + (celah[a + d - 1] if a + d < n else 0)
            hasil.append((sum(skor) + bonus, "".join(teks), float(np.mean(skor))))
    if not hasil:                          # jumlah karakter tidak wajar
        teks = [max(v, key=v.get) for v in nilai]
        return "".join(teks), float(np.mean([v[t] for v, t in zip(nilai, teks)]))
    _, teks, rata = max(hasil)
    return teks, rata


def jarak(a, b):
    """Jumlah karakter yang salah (edit distance)."""
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        lama, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            lama, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, lama + (x != y))
    return d[-1]


def sel(img, lebar, tinggi=70):
    """Letakkan gambar di kotak tabel."""
    kotak = np.full((tinggi, lebar, 3), 255, np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = min((lebar - 8) / img.shape[1], (tinggi - 8) / img.shape[0])
    kecil = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
    kotak[4:4 + kecil.shape[0], 4:4 + kecil.shape[1]] = kecil
    return kotak


def tulis(teks, lebar, tinggi=70):
    kotak = np.full((tinggi, lebar, 3), 255, np.uint8)
    cv2.putText(kotak, teks, (6, tinggi // 2 + 5), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return kotak


def paling_mewakili(daftar):
    """Pilih satu potongan asli yang paling mirip rata-rata, agar template tajam."""
    rata = np.mean(daftar, axis=0).astype(np.float32)
    terbaik = max(daftar, key=lambda c: cv2.matchTemplate(
        c.astype(np.float32), rata, cv2.TM_CCOEFF_NORMED)[0][0])
    return terbaik.astype(np.float32)


def muat_manual(template):
    """Gambar di folder template_manual menggantikan template rata-rata."""
    for p in (root / "template_manual").glob("*.*"):
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        if g.shape != (UKURAN[1], UKURAN[0]):      # gambar buatan sendiri: rapikan otomatis
            _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            tepi = np.concatenate([b[0], b[-1], b[:, 0], b[:, -1]])
            if tepi.mean() > 127:                  # jadikan huruf putih, latar hitam
                b = cv2.bitwise_not(b)
            _, peta, stats, _ = cv2.connectedComponentsWithStats(b)
            if len(stats) < 2:
                continue
            i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            x, y, w, h = stats[i, :4]
            g = normalisasi((peta[y:y + h, x:x + w] == i).astype(np.uint8) * 255)
        template[p.stem.upper()] = g.astype(np.float32)


def main():
    shutil.rmtree(out, ignore_errors=True)
    for nama in ("terlihat", "tidak_terlihat", "tahapan", "template"):
        (out / nama).mkdir(parents=True)

    with open(base / "label (2).csv", newline="", encoding="utf-8-sig") as f:
        label = {b["filename"]: "".join(filter(str.isalnum, b["label"])).upper()
                 for b in csv.DictReader(f)}
    fotos = sorted(p for p in (base / "dataset").rglob("*") if p.name in label)
    print("Foto yang ada di CSV:", len(fotos))

    data = []
    for foto in fotos:
        img = cv2.imread(str(foto))
        if img is None:
            continue
        *_, kotak, chars = praproses(img)
        data.append((foto, label[foto.name], kotak, chars))

    # basis data template dari 80% data; 20% sisanya untuk pengujian
    sampel = {}
    for n, (foto, plat, kotak, chars) in enumerate(data):
        if n % 5 != 0 and len(chars) == len(plat):
            for huruf, c in zip(plat, chars):
                sampel.setdefault(huruf, []).append(c)
    if not sampel:
        raise SystemExit("Template kosong: segmentasi belum berhasil.")
    template = {h: paling_mewakili(s) for h, s in sampel.items()}
    for h, t in template.items():
        cv2.imwrite(str(out / "template" / f"{h}.png"), t.astype(np.uint8))
    muat_manual(template)
    print("Template terbentuk:", "".join(sorted(template)))

    lebar = (40, 190, 190, 190, 250, 110, 190)
    judul = ("No", "Citra awal", "Citra biner", "Citra terlabel",
             "Hasil segmentasi", "Output", "Keterangan")
    tabel = [np.hstack([tulis(j, l, 40) for j, l in zip(judul, lebar)])]

    rekap, uji = [], []
    for n, (foto, plat, _, _) in enumerate(data):
        awal, gray, biner, terlabel, kotak, chars = praproses(cv2.imread(str(foto)))
        teks, rata = cocokkan(chars, kotak, template)
        salah = jarak(plat, teks)
        ket = "Berhasil" if salah == 0 else f"Tidak berhasil ({salah} salah)"
        kelas = "terlihat" if 4 <= len(teks) <= 9 and rata >= BATAS_SKOR else "tidak_terlihat"
        shutil.copy(foto, out / kelas / foto.name)
        rekap.append([foto.name, plat, teks, round(rata, 2), ket, kelas])

        if n % 5 == 0:                      # data uji
            uji.append((len(chars) != len(plat), salah, len(plat)))
            if len(tabel) <= 10:
                seg = np.hstack([cv2.copyMakeBorder(c, 2, 2, 2, 2, 0, value=255) for c in chars]) \
                    if chars else np.zeros((42, 24), np.uint8)
                gambar = (awal, biner, terlabel, seg)
                tabel.append(np.hstack(
                    [tulis(str(len(tabel)), lebar[0])]
                    + [sel(g, l) for g, l in zip(gambar, lebar[1:5])]
                    + [tulis(teks, lebar[5]), tulis(ket, lebar[6])]))
                for nama, g in (("1_crop_gray", gray), ("2_biner", biner), ("3_label", terlabel)):
                    cv2.imwrite(str(out / "tahapan" / f"{foto.stem}_{nama}.png"), g)

    cv2.imwrite(str(out / "tabel_hasil.png"), np.vstack(tabel))
    with open(out / "rekap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "plat_target", "output", "skor", "keterangan", "kelas"])
        w.writerows(rekap)

    for k in ("terlihat", "tidak_terlihat"):
        print(k, ":", sum(r[5] == k for r in rekap))
    total = len(uji)
    karakter = sum(u[2] for u in uji)
    print(f"\nHasil uji ({total} plat, {karakter} karakter)")
    print(f"Kesalahan pelabelan : {100 * sum(u[0] for u in uji) / total:.1f}%")
    print(f"Kesalahan karakter  : {100 * sum(u[1] for u in uji) / karakter:.1f}%")
    print(f"Kesalahan plat      : {100 * sum(u[1] > 0 for u in uji) / total:.1f}%")
    print(f"Plat terbaca benar  : {100 * sum(u[1] == 0 for u in uji) / total:.1f}%")


def buka_kamera():
    if not list((out / "template").glob("*.png")):
        print("Membuat template dari dataset, tunggu beberapa menit...")
        main()
    template = {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32)
                for p in (out / "template").glob("*.png")}
    muat_manual(template)
    if not template:
        raise SystemExit("Template belum terbentuk.")

    kamera = cv2.VideoCapture(0)          # ganti 1 kalau memakai webcam tambahan
    if not kamera.isOpened():
        raise SystemExit("Kamera tidak bisa dibuka.")

    print("Arahkan plat ke kotak hijau. T = jadikan template, S = simpan, Q = keluar.")
    riwayat = deque(maxlen=20)     # hasil 20 frame terakhir
    while True:
        ok, frame = kamera.read()
        if not ok:
            print("Gambar dari kamera tidak terbaca.")
            break

        # kotak panduan di tengah layar (perbandingan 3 : 1)
        H, W = frame.shape[:2]
        l = int(W * 0.7)
        t = min(l // 3, H)
        x, y = (W - l) // 2, (H - t) // 2
        roi = frame[y:y + t, x:x + l].copy()

        _, _, biner, _, kotak, chars = praproses(roi)
        teks, skor = cocokkan(chars, kotak, template)
        jelas = 4 <= len(teks) <= 9 and skor >= BATAS_SKOR

        riwayat.append(teks if jelas else "")
        teks = Counter(riwayat).most_common(1)[0][0]     # yang paling sering muncul
        jelas = teks != ""

        warna = (0, 255, 0) if jelas else (0, 0, 255)
        info = f"{teks}  terlihat" if jelas else "tidak terlihat"
        cv2.rectangle(frame, (x, y), (x + l, y + t), warna, 2)
        cv2.putText(frame, info, (x, max(30, y - 10)), 0, 0.9, warna, 2)
        # panel hasil di samping kamera
        panel = np.full((H, 360, 3), 255, np.uint8)
        seg = np.zeros((50, 32), np.uint8)
        if chars:
            seg = np.hstack([cv2.copyMakeBorder(c, 4, 4, 4, 4, 0, value=255) for c in chars])
        for judul, gambar, posisi in (("Citra biner", biner, 20), ("Segmentasi", seg, 140)):
            cv2.putText(panel, judul, (10, posisi), 0, 0.6, (0, 0, 0), 1)
            panel[posisi + 10:posisi + 80, 10:350] = sel(gambar, 340)
        cv2.putText(panel, "Output:", (10, 260), 0, 0.6, (0, 0, 0), 1)
        cv2.putText(panel, teks or "-", (10, 305), 0, 1.2, warna, 2)
        cv2.putText(panel, "terlihat" if jelas else "tidak terlihat", (10, 345), 0, 0.8, warna, 2)
        cv2.imshow("kamera", np.hstack([frame, panel]))

        tombol = cv2.waitKey(1) & 0xFF
        if tombol in (ord("q"), 27):
            break
        if tombol == ord("t"):
            benar = input("Ketik nomor plat yang benar (lalu Enter): ")
            benar = "".join(filter(str.isalnum, benar)).upper()
            if len(benar) != len(chars):
                print(f"Gagal: terpotong {len(chars)} karakter, yang diketik {len(benar)}.")
            else:
                (root / "template_manual").mkdir(exist_ok=True)
                for huruf, c in zip(benar, chars):
                    cv2.imwrite(str(root / "template_manual" / f"{huruf}.png"), c)
                muat_manual(template)
                print("Template disimpan:", benar)
        if tombol == ord("s"):
            nama = f"kamera_{time.strftime('%H%M%S')}.jpg"
            cv2.imwrite(str(out / nama), roi)
            print("Disimpan:", nama, "->", teks or "-")

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    buka_kamera()