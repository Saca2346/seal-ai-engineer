"""Ubah gambar slide menjadi HTML: latar bersih dari teks + teks yang bisa diedit di posisi aslinya.

Alur: deteksi teks (RapidOCR) -> pemulihan spasi (Tesseract) -> warna, ukuran, tebal, jenis huruf
      -> hapus teks dari latar -> HTML satu file.

Pemakaian:  python slide2html.py input/ output/
"""
import argparse
import base64
import html
import json
import re
import shutil
import sys
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(__file__).parent / "fonts"
KELUARGA = ["Roboto", "Inter", "OpenSans", "LiberationSans", "LiberationSerif", "Montserrat", "Poppins", "Lexend"]
BOBOT = {400: "Regular", 500: "Medium", 700: "Bold"}
EKSTENSI = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

LEBAR_MAKS = 1920      # px; gambar lebih besar dikecilkan agar HTML ringan dan ambang di bawah tetap berlaku
MIN_YAKIN = 0.60       # di bawah ini dianggap bukan teks
RAGU_RENDAH, RAGU_TINGGI = 0.40, 0.75    # di rentang ini Tesseract diminta membaca ulang
MIN_TINGGI = 8         # px, atau 1,3% tinggi slide; teks lebih kecil (biasanya slogan logo) dibiarkan di gambar
YAKIN_TEBAL = 0.15        # selisih bukti minimum agar satu baris boleh berbeda tebal dari paragrafnya
BEDA_KELUARGA = 0.08      # selisih kemiripan minimum agar judul memakai keluarga huruf lain
MIN_MIRIP = 0.25       # kemiripan dengan huruf yang dirender; di bawah ini dianggap logo atau gambar
MIN_KONTRAS = 60       # jarak RGB; di bawah ini dianggap hiasan latar


@dataclass
class Teks:
    isi: str
    x: float           # kotak tinta huruf (bukan kotak OCR), dalam piksel gambar asli
    y: float
    w: float
    h: float
    warna: str
    ukuran: float = 0  # px CSS
    tebal: int = 400
    font: str = ""
    spasi: float = 0   # letter-spacing px agar lebar sama dengan aslinya
    rata: str = "left"
    yakin: float = 0


# ------------------------------------------------------------------ 1. deteksi dan pengenalan
@lru_cache(1)
def _ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def deteksi(img: np.ndarray):
    """Kotak sejajar sumbu, teks, dan keyakinan. Gambar kecil diperbesar dulu."""
    skala = max(1.0, min(3.0, 1800 / max(img.shape[:2])))
    besar = cv2.resize(img, None, fx=skala, fy=skala, interpolation=cv2.INTER_CUBIC) if skala > 1 else img
    hasil, _ = _ocr()(besar)
    for kotak, teks, yakin in hasil or []:
        p = np.array(kotak) / skala
        lebar, tinggi = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[3] - p[0])
        miring = abs(np.degrees(np.arctan2(*(p[1] - p[0])[::-1])))
        if tinggi > lebar * 1.5 and len(teks) > 2 or miring > 8:
            continue                                  # teks tegak atau miring dibiarkan di gambar
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        yield (max(x0, 0), max(y0, 0), min(x1, img.shape[1]), min(y1, img.shape[0])), teks.strip(), float(yakin)


def celah_satuan(potongan: np.ndarray, teks: str) -> str:
    """'12V' menjadi '12 V' bila celah terlebar antarhuruf memang selebar spasi."""
    if " " in teks or not re.fullmatch(r"[\d.,]+[A-Za-z%]{1,3}", teks):
        return teks
    _, jarak, puncak = pisah_tinta(potongan)
    kol = np.where((jarak > puncak * 0.45).any(0))[0]
    celah = np.diff(kol).max() - 1 if len(kol) > 1 else 0
    return re.sub(r"(?<=\d)(?=[A-Za-z%])", " ", teks) if celah > 0.2 * potongan.shape[0] else teks


def baca_tesseract(potongan: np.ndarray) -> str:
    if not shutil.which("tesseract"):
        return ""
    import pytesseract
    abu = cv2.cvtColor(potongan, cv2.COLOR_BGR2GRAY)
    f = 64 / max(abu.shape[0], 1)
    abu = cv2.resize(abu, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    if np.median(abu) < 128:
        abu = 255 - abu
    abu = cv2.copyMakeBorder(abu, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
    try:
        return pytesseract.image_to_string(Image.fromarray(abu), lang="ind+eng", config="--psm 7").strip()
    except pytesseract.TesseractError:
        return pytesseract.image_to_string(Image.fromarray(abu), config="--psm 7").strip()


def baca_ulang(potongan: np.ndarray) -> list:
    """Bacaan lain untuk baris yang ragu: Tesseract dan RapidOCR pada potongan yang diperbesar."""
    calon = [baca_tesseract(potongan)]
    for f in (1.5, 2, 3):
        besar = cv2.copyMakeBorder(cv2.resize(potongan, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC), 20, 20, 20, 20, cv2.BORDER_REPLICATE)
        hasil, _ = _ocr()(besar)
        calon.append(" ".join(h[1].strip() for h in sorted(hasil or [], key=lambda h: h[0][0][0])))
    return [c for c in calon if re.search(r"\w", c)]


def pulihkan_spasi(potongan: np.ndarray, teks: str) -> str:
    """RapidOCR sering menghilangkan spasi pada huruf Latin. Tesseract membaca potongan yang sama;
    bila huruf-hurufnya cocok, spasi dari Tesseract yang dipakai."""
    lain = baca_tesseract(potongan)
    a, b = re.sub(r"\s", "", teks), re.sub(r"\s", "", lain)
    if a and b and jarak_edit(a.lower(), b.lower()) <= max(1, len(a) // 8):
        return sisip_spasi(teks, lain)
    return teks


def jarak_edit(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        kiri, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            kiri, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, kiri + (x != y))
    return d[-1]


def sisip_spasi(teks: str, acuan: str) -> str:
    """Pertahankan huruf dari RapidOCR, ambil letak spasi dari acuan lewat penjajaran huruf."""
    from difflib import SequenceMatcher
    a, b = teks.replace(" ", ""), re.sub(r"\s", "", acuan)
    potong, n = set(), 0
    for c in re.sub(r"\s+", " ", acuan):
        if c == " ":
            potong.add(n)
        else:
            n += 1
    peta = {j + k: i + k for i, j, m in SequenceMatcher(None, a.lower(), b.lower(), autojunk=False).get_matching_blocks() for k in range(m)}
    n = 0
    for c in teks:                                     # spasi yang sudah ditemukan RapidOCR tetap dipakai
        if c == " ":
            potong.add(-n)
        else:
            n += 1
    di = {peta[p] for p in potong if p > 0 and p in peta} | {-p for p in potong if p < 0}
    return "".join((" " if i in di and i else "") + c for i, c in enumerate(a))


# ------------------------------------------------------------------ 2. gaya huruf
def pisah_tinta(potongan: np.ndarray):
    """Latar = bidang warna (rata atau gradasi) yang dicocokkan dari tepi kotak; tinta = piksel yang jauh dari latar."""
    f = potongan.astype(np.float32)
    H, W = f.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    A = np.stack([xx.ravel() / W, yy.ravel() / H, np.ones(H * W)], 1).astype(np.float32)
    n = max(1, H // 20)
    tepi = np.zeros((H, W), bool)
    tepi[:n] = tepi[-n:] = tepi[:, :n] = tepi[:, -n:] = True
    m, y = tepi.ravel(), f.reshape(-1, 3)
    tengah = np.median(y[m], axis=0)
    dekat = m & (np.linalg.norm(y - tengah, axis=1) < 60)     # tepi yang terkena huruf atau bingkai tidak ikut dihitung
    if dekat.sum() > 0.5 * m.sum():
        koef, *_ = np.linalg.lstsq(A[dekat], y[dekat], rcond=None)
        latar = (A @ koef).reshape(H, W, 3)
    else:
        latar = np.broadcast_to(tengah, f.shape)
    jarak = np.linalg.norm(f - latar, axis=2)
    return latar, jarak, np.percentile(jarak, 98)


def ukur_gaya(img, kotak):
    x0, y0, x1, y1 = kotak
    pad = max(2, (y1 - y0) // 10)
    X0, Y0, X1, Y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, img.shape[1]), min(y1 + pad, img.shape[0])
    potongan = img[Y0:Y1, X0:X1]
    latar, jarak, puncak = pisah_tinta(potongan)
    if puncak < MIN_KONTRAS:
        return None
    tinta = buang_tetangga(buang_garis(jarak > puncak * 0.45), y0 - Y0, y1 - Y0)
    if tinta.sum() < 6:
        return None
    baris, kolom = np.where(tinta.any(1))[0], np.where(tinta.any(0))[0]
    # warna diambil dari bagian terdalam goresan, yang tidak tercampur latar oleh antialiasing atau JPEG
    dalam = cv2.distanceTransform(tinta.astype(np.uint8), cv2.DIST_L2, 3)
    inti = dalam >= max(1.0, np.percentile(dalam[tinta], 75))
    b, g, r = np.median(potongan[inti], axis=0)
    return dict(x=X0 + kolom[0], y=Y0 + baris[0], w=kolom[-1] - kolom[0] + 1, h=baris[-1] - baris[0] + 1,
                warna="#%02x%02x%02x" % (int(r), int(g), int(b)), tinta=(jarak / puncak).clip(0, 1)[baris[0]:baris[-1] + 1, kolom[0]:kolom[-1] + 1])


def buang_garis(tinta: np.ndarray) -> np.ndarray:
    """Hapus garis bingkai yang ikut terpotong: komponen yang menyentuh tepi dan hampir sepanjang kotak."""
    n, label, stat, _ = cv2.connectedComponentsWithStats(tinta.astype(np.uint8), connectivity=8)
    H, W = tinta.shape
    for i in range(1, n):
        x, y, w, h, luas = stat[i]
        tepi = x == 0 or y == 0 or x + w == W or y + h == H
        if tepi and ((w > 0.9 * W and h < 0.3 * H) or (h > 0.9 * H and w < 0.05 * W)):
            tinta = tinta & (label != i)
    return tinta


def buang_tetangga(tinta: np.ndarray, atas: int, bawah: int) -> np.ndarray:
    """Hapus ekor huruf (g, p, y) dari baris di atas atau di bawah yang ikut terpotong."""
    n, label, stat, pusat = cv2.connectedComponentsWithStats(tinta.astype(np.uint8), connectivity=8)
    H = tinta.shape[0]
    for i in range(1, n):
        y, h = stat[i][1], stat[i][3]
        if h < 0.35 * H and ((y == 0 and pusat[i][1] < atas + 0.12 * H) or (y + h == H and pusat[i][1] > bawah - 0.12 * H)):
            tinta = tinta & (label != i)
    return tinta


@lru_cache(None)
def pilihan_tebal(nama):
    return [w for w, t in BOBOT.items() if (FONT_DIR / f"{nama}-{t}.ttf").exists()]


@lru_cache(None)
def _font(nama, tebal):
    return ImageFont.truetype(str(FONT_DIR / f"{nama}-{BOBOT[tebal]}.ttf"), 100)


@lru_cache(4096)
def metrik(isi, nama, tebal):
    """Kotak tinta dan gambar tinta teks pada ukuran 100 px."""
    f = _font(nama, tebal)
    x0, y0, x1, y1 = f.getbbox(isi, anchor="ls")
    im = Image.new("L", (max(x1 - x0, 1), max(y1 - y0, 1)))
    ImageDraw.Draw(im).text((-x0, -y0), isi, font=f, fill=255, anchor="ls")
    return x0, y0, x1 - x0, y1 - y0, np.asarray(im, np.float32) / 255


def kemiripan(t, tinta, nama, tebal) -> float:
    """Korelasi bentuk huruf: teks dirender dengan font calon lalu ditumpuk ke tinta aslinya."""
    _, _, mw, mh, g = metrik(t.isi, nama, tebal)
    g = cv2.resize(g, (tinta.shape[1], tinta.shape[0]), interpolation=cv2.INTER_AREA)
    k = np.corrcoef(g.ravel(), tinta.ravel())[0, 1] if g.std() > 0 and tinta.std() > 0 else 0
    return float(k) - 0.5 * abs(np.log((t.w / t.h) / (mw / mh))) - 0.25 * abs(np.log(tinta.sum() / g.sum()))


def beda_tebal(t, tinta, nama) -> dict:
    """Selisih (skala log) luas goresan terukur terhadap tiap ketebalan huruf pada ukuran kotak yang sama."""
    # luas goresan pada setengah tinggi puncak, supaya tepi halus dan derau JPEG tidak membuat huruf tampak lebih tipis
    inti = np.median(tinta[tinta > 0.6]) if (tinta > 0.6).any() else 1.0
    luas = (tinta > 0.5 * inti).sum()
    hasil = {}
    for b in pilihan_tebal(nama):
        _, _, mw, mh, g = metrik(t.isi, nama, b)
        hasil[b] = abs(float(np.log(luas / ((g > 0.5).sum() * (t.h / mh) * (t.w / mw)))))
        hasil[b] += 0.03 if b == 500 else 0              # bila hampir seri, pilih tebal yang lazim
    return hasil


def tentukan_tebal(daftar, beda):
    """Baris yang bertumpuk rapat dengan warna dan tinggi serupa adalah satu paragraf dan memakai satu tebal.

    Baris yang bukti tebalnya sangat jelas (misalnya "Website:" di atas alamatnya) boleh berbeda sendiri.
    """
    grup = list(range(len(daftar)))
    for i, t in enumerate(daftar):
        for j, u in enumerate(daftar[:i]):
            if (abs(u.y - t.y) < 2.2 * max(t.h, u.h) and u.x < t.x + t.w and u.x + u.w > t.x
                    and beda_warna(u.warna, t.warna) < 40 and 0.6 < u.h / t.h < 1.67):
                lama, baru = grup[i], grup[j]
                grup = [baru if g == lama else g for g in grup]
    for g in set(grup):
        anggota = [i for i in range(len(daftar)) if grup[i] == g]
        bersama = min(beda[anggota[0]], key=lambda b: sum(beda[i][b] * len(daftar[i].isi) for i in anggota))
        for i in anggota:
            sendiri = min(beda[i], key=beda[i].get)
            jelas = abs(sendiri - bersama) >= 300 and beda[i][bersama] - beda[i][sendiri] > YAKIN_TEBAL
            daftar[i].tebal = sendiri if jelas else bersama


def pilih_keluarga(kumpulan) -> list:
    """Satu keluarga huruf untuk isi slide. Judul boleh memakai keluarga lain bila buktinya jelas."""
    skor = np.array([[max(0.0, *(kemiripan(t, p, n, b) for b in pilihan_tebal(n))) for n in KELUARGA] for t, p in kumpulan])
    panjang = np.array([min(len(t.isi), 20) for t, _ in kumpulan], float)       # baris pendek kurang bisa dipercaya
    tinggi = np.array([t.h for t, _ in kumpulan])
    judul = tinggi > 1.5 * np.median(tinggi)
    rata2 = lambda m: np.average(skor[m], axis=0, weights=panjang[m])
    semua = np.ones(len(kumpulan), bool)
    isi = int(rata2(~judul if (~judul).any() else semua).argmax())
    hasil = np.full(len(kumpulan), isi)
    if judul.any():
        r = rata2(judul)
        if r.max() - r[isi] > BEDA_KELUARGA:
            hasil[judul] = int(r.argmax())
    return [KELUARGA[i] for i in hasil]


def cocokkan_font(kumpulan):
    """Pilih keluarga huruf, lalu tebal, ukuran, dan jarak antarhuruf tiap baris."""
    keluarga = pilih_keluarga(kumpulan)
    tentukan_tebal([t for t, _ in kumpulan], [beda_tebal(t, p, n) for (t, p), n in zip(kumpulan, keluarga)])
    for (t, _), nama in zip(kumpulan, keluarga):
        _, _, mw, mh, _ = metrik(t.isi, nama, t.tebal)
        dari_tinggi, dari_lebar = 100 * t.h / mh, 100 * t.w / mw
        # tinggi rentan pembulatan piksel pada huruf kecil, lebar rentan beda desain huruf
        bobot = min(0.7, len(t.isi) / 30) if 0.85 < dari_lebar / dari_tinggi < 1.15 else 0.0
        t.ukuran = round(float(dari_tinggi * (1 - bobot) + dari_lebar * bobot), 1)
        t.font = nama
    samakan_ukuran([t for t, _ in kumpulan])
    for t, _ in kumpulan:
        _, _, mw, _, _ = metrik(t.isi, t.font, t.tebal)
        t.spasi = round(float((t.w - mw * t.ukuran / 100) / max(len(t.isi) - 1, 1)), 3)
        t.spasi = float(np.clip(t.spasi, -0.12 * t.ukuran, 0.25 * t.ukuran))


def samakan_ukuran(daftar):
    """Baris dengan warna, tebal, dan ukuran hampir sama dianggap satu gaya, lalu memakai mediannya."""
    sisa = sorted(daftar, key=lambda t: t.ukuran)
    while sisa:
        a = sisa[0]
        grup = [t for t in sisa if t.ukuran <= a.ukuran * 1.13 and t.tebal == a.tebal and t.font == a.font and beda_warna(t.warna, a.warna) < 60]
        m = round(float(np.median([t.ukuran for t in grup])), 1)
        for t in grup:
            t.ukuran = m
        sisa = [t for t in sisa if t not in grup]


def beda_warna(a, b):
    return sum((int(a[i:i + 2], 16) - int(b[i:i + 2], 16)) ** 2 for i in (1, 3, 5)) ** 0.5


# ------------------------------------------------------------------ 3. latar tanpa teks
def bersihkan_latar(img, daftar_kotak):
    """Hapus piksel huruf. Bila latar di sekitarnya rata atau bergradasi, isi dengan bidang warna; selain itu inpainting."""
    hasil, topeng = img.copy(), np.zeros(img.shape[:2], np.uint8)
    for x0, y0, x1, y1 in daftar_kotak:
        pad = max(3, int((y1 - y0) * 0.2))
        X0, Y0, X1, Y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, img.shape[1]), min(y1 + pad, img.shape[0])
        potongan = img[Y0:Y1, X0:X1]
        _, jarak, puncak = pisah_tinta(potongan)
        inti = buang_garis(jarak > puncak * 0.35).astype(np.uint8)
        k = max(2, round((y1 - y0) * 0.12))                       # jangkauan tepi halus dan sisa kompresi JPEG
        bulat = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        garis = (jarak > puncak * 0.35) & (inti == 0)             # bingkai yang harus tetap utuh
        tinta = (cv2.dilate(inti, bulat(k)) > 0) & ~(cv2.dilate(garis.astype(np.uint8), bulat(1)) > 0)
        luar = ~tinta & ~(cv2.dilate(garis.astype(np.uint8), bulat(2)) > 0)
        yy, xx = np.mgrid[0:potongan.shape[0], 0:potongan.shape[1]]
        A = np.stack([xx.ravel() / 100, yy.ravel() / 100, np.ones(xx.size)], 1)
        rata = False
        if luar.sum() > 60:
            m = luar.ravel()
            koef, *_ = np.linalg.lstsq(A[m], potongan.reshape(-1, 3)[m].astype(float), rcond=None)
            bidang = (A @ koef).reshape(potongan.shape)
            galat = np.linalg.norm(potongan - bidang, axis=2)[luar]
            rata = np.percentile(galat, 80) < 12
        if rata:
            hasil[Y0:Y1, X0:X1][tinta] = np.clip(bidang[tinta], 0, 255).round()
        else:
            topeng[Y0:Y1, X0:X1] |= tinta.astype(np.uint8)
    if topeng.any():
        hasil = cv2.inpaint(hasil, topeng, 5, cv2.INPAINT_TELEA)
    return hasil


# ------------------------------------------------------------------ 4. perataan paragraf
def tentukan_rata(daftar):
    """Baris berdekatan dengan gaya sama: rata kiri, tengah, atau kanan menurut sisi yang paling sejajar."""
    for t in daftar:
        dekat = [u for u in daftar if u.tebal == t.tebal and beda_warna(u.warna, t.warna) < 60]
        dekat = [u for u in dekat if abs(u.y - t.y) < 6 * t.ukuran and u.x < t.x + t.w and u.x + u.w > t.x and abs(u.ukuran - t.ukuran) < 1]
        if len(dekat) < 2:
            continue
        sebar = {"left": np.ptp([u.x for u in dekat]), "center": np.ptp([u.x + u.w / 2 for u in dekat]), "right": np.ptp([u.x + u.w for u in dekat])}
        t.rata = min(sebar, key=sebar.get)


# ------------------------------------------------------------------ 5. HTML
def ke_html(judul, bersih, asli, daftar) -> str:
    H, W = bersih.shape[:2]
    def uri(im, ext=".png", mime="png", p=()):
        return f"data:image/{mime};base64," + base64.b64encode(cv2.imencode(ext, im, p)[1]).decode()
    dipakai = sorted({(t.font, b) for t in daftar for b in (400, 700, t.tebal)})     # biasa dan tebal selalu ada untuk tombol Tebal
    muka = "".join(
        f"@font-face{{font-family:'{n}';font-weight:{b};src:url(data:font/ttf;base64,"
        + base64.b64encode((FONT_DIR / f"{n}-{BOBOT[b]}.ttf").read_bytes()).decode() + ")}" for n, b in dipakai)
    span = []
    for t in sorted(daftar, key=lambda t: (t.y, t.x)):
        mx, my, _, _, _ = metrik(t.isi, t.font, t.tebal)
        naik, turun = _font(t.font, t.tebal).getmetrics()
        s = t.ukuran / 100
        kiri, atas = t.x - mx * s, t.y - (naik + my) * s      # dari kotak tinta ke kotak baris CSS
        tinggi = (naik + turun) * s
        geser = {"left": 0, "center": -50, "right": -100}[t.rata]
        lebar = t.w + mx * s
        jangkar = kiri + {"left": 0, "center": lebar / 2, "right": lebar}[t.rata]
        ubah = f"transform:translateX({geser}%);" if geser else ""
        span.append(
            f'<span class="t" contenteditable="plaintext-only" spellcheck="false" data-bbox="{t.x:.0f},{t.y:.0f},{t.w:.0f},{t.h:.0f}" '
            f'style="left:{jangkar:.2f}px;top:{atas:.2f}px;min-width:{lebar:.2f}px;height:{tinggi:.2f}px;line-height:{tinggi:.2f}px;'
            f"font:{t.tebal} {t.ukuran}px/{tinggi:.2f}px '{t.font}',Arial,sans-serif;letter-spacing:{t.spasi}px;color:{t.warna};text-align:{t.rata};{ubah}\">"
            f"{html.escape(t.isi)}</span>")
    return TEMPLAT.replace("@@JUDUL@@", html.escape(judul)).replace("@@FONT@@", muka).replace("@@W@@", str(W)).replace("@@H@@", str(H)) \
        .replace("@@BERSIH@@", uri(bersih)).replace("@@ASLI@@", uri(asli, ".jpg", "jpeg", (cv2.IMWRITE_JPEG_QUALITY, 85))).replace("@@TEKS@@", "\n".join(span))


TEMPLAT = """<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>@@JUDUL@@</title>
<style>@@FONT@@
*{box-sizing:border-box}
body{margin:0;background:#fbf3ea;font:14px/20px system-ui,'Segoe UI',Roboto,Arial,sans-serif;color:#33261f}
nav{position:sticky;top:0;z-index:5;display:flex;gap:10px 18px;flex-wrap:wrap;align-items:center;padding:10px 16px;background:#fff;border-bottom:1px solid #ecd9c6}
nav div{display:flex;gap:6px;align-items:center}
nav h1{margin:0;font-size:15px;max-width:16em;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
nav .akhir{margin-left:auto}
button,nav label{font:inherit;min-height:36px;padding:0 12px;border:1px solid #d9b99c;border-radius:8px;background:#fff;color:#6b2a1b;cursor:pointer;display:inline-flex;align-items:center;gap:6px}
button:hover:not(:disabled){background:#fdeadb}
button:disabled,.mati{opacity:.45;cursor:default}
button[aria-pressed=true],button[aria-pressed=true]:hover:not(:disabled){background:#b5432e;border-color:#b5432e;color:#fff}
#simpan{background:#b5432e;border-color:#b5432e;color:#fff;font-weight:600}#simpan:hover{background:#96331f}
:focus-visible{outline:2px solid #2f7f79;outline-offset:2px}
input[type=color]{width:24px;height:24px;padding:0;border:0;background:none;cursor:pointer}
#nilai{min-width:4.2em;text-align:center;font-variant-numeric:tabular-nums}
#pesan{margin:12px 16px;color:#6d5849}
#bingkai{margin:0 auto 24px;width:calc(100% - 32px);overflow:hidden;border-radius:10px;box-shadow:0 2px 14px #5a2d1a2e}
#slide{position:relative;width:@@W@@px;height:@@H@@px;transform-origin:0 0;background:url(@@BERSIH@@) 0 0/100% 100%}
.t{position:absolute;white-space:pre;outline:0;cursor:text}
.t:hover{box-shadow:0 0 0 2px #e07a3f}.t.pilih{box-shadow:0 0 0 2px #2f7f79}
.kotak .t{box-shadow:0 0 0 1px #e07a3f}
#asli{position:absolute;inset:0;width:100%;height:100%;display:none}.asli #asli{display:block}
</style></head><body>
<nav><h1>@@JUDUL@@</h1>
<div role="group" aria-label="Gaya teks terpilih"><button id="kecil" disabled aria-label="Perkecil huruf">A−</button><span id="nilai">–</span><button id="besar" disabled aria-label="Perbesar huruf">A+</button><button id="tebal" disabled aria-pressed="false"><b>Tebal</b></button><label id="lw" class="mati">Warna <input id="warna" type="color" disabled></label></div>
<div role="group" aria-label="Tampilan"><button id="b1" aria-pressed="false">Gambar asli</button><button id="b2" aria-pressed="false">Kotak teks</button></div>
<div class="akhir"><button id="batal" disabled>Urungkan</button><button id="simpan">Simpan HTML</button></div></nav>
<p id="pesan" role="status">Klik teks pada slide untuk mengubah isi dan gayanya.</p>
<div id="bingkai"><div id="slide">
@@TEKS@@
<img id="asli" alt="Gambar slide asli" src="@@ASLI@@"></div></div>
<script>
const $=i=>document.getElementById(i),s=$('slide'),b=$('bingkai'),semua=[...document.querySelectorAll('.t')],riwayat=[];let kini=null,mula='';
function pas(){const k=Math.min(1.6,b.clientWidth/@@W@@);s.style.transform='scale('+k+')';b.style.height=@@H@@*k+'px'}
addEventListener('resize',pas);pas();
const foto=t=>[t,t.textContent,t.getAttribute('style')],heks=c=>'#'+c.match(/\\d+/g).slice(0,3).map(v=>(+v).toString(16).padStart(2,'0')).join('');
function catat(f){riwayat.push(f);$('batal').disabled=false}
function segarkan(){const c=kini&&getComputedStyle(kini);for(const i of ['kecil','besar','tebal','warna'])$(i).disabled=!kini;$('lw').classList.toggle('mati',!kini);
$('nilai').textContent=c?Math.round(parseFloat(c.fontSize))+' px':'–';$('tebal').setAttribute('aria-pressed',!!c&&+c.fontWeight>=600);if(c)$('warna').value=heks(c.color)}
function pilih(t){if(kini)kini.classList.remove('pilih');kini=t;if(t)t.classList.add('pilih');segarkan()}
function gaya(f){if(!kini)return;catat(foto(kini));f(kini.style);segarkan()}
function ukuran(d){gaya(g=>{const l=parseFloat(g.fontSize),n=Math.max(6,Math.round(l)+d),h=parseFloat(g.height)*n/l;g.top=parseFloat(g.top)+(parseFloat(g.height)-h)*.78+'px';g.letterSpacing=parseFloat(g.letterSpacing)*n/l+'px';g.fontSize=n+'px';g.height=g.lineHeight=h+'px';g.minWidth='0'})}
semua.forEach(t=>{if(t.contentEditable!=='plaintext-only')t.contentEditable='true';
t.addEventListener('focus',()=>{pilih(t);mula=t.textContent});
t.addEventListener('blur',()=>{if(t.textContent!==mula){const f=foto(t);f[1]=mula;catat(f);mula=t.textContent}});
t.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key==='Escape'){e.preventDefault();t.blur()}})});
s.addEventListener('pointerdown',e=>{if(!e.target.classList.contains('t'))pilih(null)});
$('kecil').onclick=()=>ukuran(-2);$('besar').onclick=()=>ukuran(2);
$('tebal').onclick=()=>gaya(g=>g.fontWeight=+getComputedStyle(kini).fontWeight>=600?400:700);
$('warna').onchange=e=>{const w=e.target.value;gaya(g=>g.color=w)};
$('batal').onclick=()=>{const [t,isi,g]=riwayat.pop();t.textContent=isi;t.setAttribute('style',g);$('batal').disabled=!riwayat.length;pilih(t)};
for(const [i,c] of [['b1','asli'],['b2','kotak']])$(i).onclick=()=>$(i).setAttribute('aria-pressed',s.classList.toggle(c));
$('simpan').onclick=()=>{pilih(null);s.className='';for(const i of ['b1','b2'])$(i).setAttribute('aria-pressed','false');$('batal').disabled=true;
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['<!DOCTYPE html>\\n'+document.documentElement.outerHTML],{type:'text/html'}));a.download=document.title+'_edit.html';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
$('batal').disabled=!riwayat.length;$('pesan').textContent='Tersimpan sebagai '+a.download+' di folder unduhan.'};
</script></body></html>"""


# ------------------------------------------------------------------ alur utuh
def baca_gambar(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)     # aman untuk nama file non-ASCII di Windows
    if img is None:
        raise ValueError(f"Gambar tidak bisa dibaca: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        a = img[:, :, 3:].astype(np.float32) / 255
        img = (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    k = LEBAR_MAKS / max(img.shape[:2])
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img


def mirip_terbaik(t, tinta) -> float:
    return max(kemiripan(t, tinta, n, b) for n in KELUARGA for b in pilihan_tebal(n))


def proses(img: np.ndarray):
    """Kembalikan (daftar teks, latar bersih)."""
    kumpulan, kotak_teks = [], []
    for kotak, isi, yakin in deteksi(img):
        if yakin < RAGU_RENDAH or not re.search(r"\w", isi):
            continue
        g = ukur_gaya(img, kotak)
        if g is None or g["h"] < max(MIN_TINGGI, 0.013 * img.shape[0]):
            continue
        x0, y0, x1, y1 = kotak
        potongan, tinta = img[y0:y1, x0:x1], g.pop("tinta")
        t = Teks(isi=celah_satuan(potongan, pulihkan_spasi(potongan, isi)), yakin=round(yakin, 3), **{k: (v if k == "warna" else float(v)) for k, v in g.items()})
        nilai = mirip_terbaik(t, tinta)
        huruf = lambda x: re.sub(r"\W", "", x)
        calon = baca_ulang(potongan) if yakin < RAGU_TINGGI else []
        if nilai < 0.6 and not calon:                 # hurufnya sama tetapi tanda bacanya mungkin hilang
            calon = [c for c in [baca_tesseract(potongan)] if huruf(c) == huruf(t.isi)]
        for c in calon:                               # pilih bacaan yang bentuknya paling mirip gambar
            lain = replace(t, isi=c)
            if (n := mirip_terbaik(lain, tinta)) > nilai + 0.05:
                t, nilai, yakin = lain, n, max(yakin, MIN_YAKIN)
        if yakin >= MIN_YAKIN and nilai >= MIN_MIRIP:
            kumpulan.append((t, tinta))
            kotak_teks.append(kotak)
    if not kumpulan:
        return [], img.copy()
    cocokkan_font(kumpulan)
    daftar = [t for t, _ in kumpulan]
    tentukan_rata(daftar)
    return daftar, bersihkan_latar(img, kotak_teks)


def konversi(masuk: Path, keluar: Path):
    img = baca_gambar(masuk)
    daftar, bersih = proses(img)
    keluar.mkdir(parents=True, exist_ok=True)
    (keluar / f"{masuk.stem}.html").write_text(ke_html(masuk.stem, bersih, img, daftar), encoding="utf-8")
    (keluar / f"{masuk.stem}.json").write_text(json.dumps([asdict(t) for t in daftar], ensure_ascii=False, indent=2), encoding="utf-8")
    cv2.imencode(".png", bersih)[1].tofile(keluar / f"{masuk.stem}_latar.png")
    return daftar


def main():
    p = argparse.ArgumentParser(description="Ubah gambar slide menjadi HTML yang bisa diedit")
    p.add_argument("masuk", type=Path, help="gambar atau folder gambar")
    p.add_argument("keluar", type=Path)
    a = p.parse_args()
    berkas = sorted(f for f in a.masuk.rglob("*") if f.suffix.lower() in EKSTENSI) if a.masuk.is_dir() else [a.masuk]
    if not berkas:
        sys.exit("Tidak ada gambar di folder masukan")
    for f in berkas:
        print(f"{f.name}: {len(konversi(f, a.keluar))} baris teks")


if __name__ == "__main__":
    main()
