"""Multimodal parsing: teks per kolom, tabel, grafik, diagram alur, dan kartu infografis.

Setiap elemen membawa nomor halaman dan bounding box. Grafik dan infografis dibaca dari objek
vektor PDF (warna legenda, arah panah). Bila VLM aktif, potongan gambarnya juga dideskripsikan.
"""
import re
from collections import defaultdict
from dataclasses import dataclass, field

import pymupdf

FOOTER = re.compile(r"LAPORAN TAHUNAN|ORKESTRASI EKOSISTEM")
ANGKA = re.compile(r"^\(?-?\d[\d.,]*\)?%?$|^-$")
PERSEN = re.compile(r"^-?\d+(?:[.,]\d+)?\s*%$")


@dataclass
class Elemen:
    jenis: str                 # teks | tabel | grafik | diagram_alur | infografis | ocr
    judul: str
    isi: str
    halaman: int               # urutan halaman di file PDF, mulai dari 1
    halaman_cetak: str = ""    # nomor yang tercetak di halaman
    bbox: tuple = field(default_factory=tuple)
    kotak: tuple = field(default_factory=tuple)   # bbox sebagai pecahan ukuran halaman, untuk sorotan di antarmuka


def rgb(c: int) -> tuple:
    return ((c >> 16 & 255) / 255, (c >> 8 & 255) / 255, (c & 255) / 255)


def jarak(a, b) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def baris_halaman(page):
    """Semua baris teks horizontal beserta ukuran, warna, dan ketebalan huruf."""
    hasil = []
    for no, b in enumerate(page.get_text("dict", sort=False)["blocks"]):
        for l in b.get("lines", []):
            span = [s for s in l["spans"] if s["text"].strip()]
            if not span or abs(l["dir"][0]) < 0.9:      # lewati tab samping yang diputar
                continue
            teks = re.sub(r"\s+", " ", "".join(s["text"] for s in l["spans"])).strip()
            utama = max(span, key=lambda s: len(s["text"]))
            hasil.append(dict(teks=teks, r=pymupdf.Rect(span[0]["bbox"]) | pymupdf.Rect(span[-1]["bbox"]), blok=no,
                              size=utama["size"], warna=rgb(utama["color"]), tebal="Bold" in utama["font"] or "Medium" in utama["font"]))
    return hasil


def di_dalam(r, area) -> bool:
    return area.contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))


# ---------------------------------------------------------------- tabel
def judul_terdekat(baris, area, maks=26):
    atas = [b for b in baris if b["r"].y1 <= area.y0 + 2 and area.y0 - b["r"].y0 < maks and b["r"].x0 < area.x1 and b["r"].x1 > area.x0]
    return " ".join(b["teks"] for b in sorted(atas, key=lambda b: (b["r"].y0, b["r"].x0)))


def beri_satuan(nilai: str, kolom: str, juta) -> str:
    """Tulis satuan di setiap sel. Bila hanya ada di judul tabel, LLM kadang lupa menyebut 'juta'."""
    if not re.search(r"\d", nilai):
        return nilai
    if kolom.endswith("%"):
        return nilai if nilai.endswith("%") else nilai + "%"
    if not juta or nilai.endswith("%"):
        return nilai
    minus = nilai.startswith("(") and nilai.endswith(")")       # kurung berarti negatif di laporan keuangan
    return f"{'-' if minus else ''}Rp{nilai.strip('()')} juta"


def baca_tabel(page, baris):
    for t in page.find_tables().tables:
        area = pymupdf.Rect(t.bbox)
        kisi = t.extract()
        if t.row_count < 3 or t.col_count < 2:
            continue
        nkol = t.col_count - 1
        # header bisa dua tingkat, contoh "Pertumbuhan" > "Nominal" dan "%"
        ndua = 2 if any(c is None for c in kisi[0]) and kisi[1][0] is None else 1
        atas, kolom = "", []
        for j in range(1, t.col_count):
            atas = kisi[0][j] or atas
            bawah = kisi[1][j] if ndua == 2 else None
            kolom.append(re.sub(r"\s+", " ", f"{atas} {bawah}" if bawah else atas).strip())
        # sel yang menyatu dipisah ulang memakai posisi kata: angka rata kanan menurut kolom
        kata = page.get_text("words", clip=area)
        isi = []
        for baris_t in t.rows[ndua:]:
            y0, y1 = baris_t.bbox[1], baris_t.bbox[3]
            w = sorted((k for k in kata if y0 <= (k[1] + k[3]) / 2 < y1), key=lambda k: (round(k[1]), k[0]))
            angka = [k for k in w if ANGKA.match(k[4]) and k[2] > area.x0 + area.width * 0.35]
            label = " ".join(k[4] for k in w if k not in angka)
            nilai = [k[4] for k in sorted(angka, key=lambda k: k[0])]
            if label and len(nilai) == nkol:
                isi.append([label] + nilai)
            elif label or nilai:
                isi.append([label] + (nilai + [""] * nkol)[:nkol])
        if not isi:
            continue
        kepala = re.sub(r"\s+", " ", kisi[0][0] or "Uraian")
        judul = judul_terdekat(baris, area)
        if not judul or judul.startswith("(") or len(judul) > 160:
            judul = f"{kepala} {judul if judul.startswith('(') else ''}".strip()
        juta = re.search(r"dalam rp\.? ?juta", judul, re.I)
        isi = [[r[0]] + [beri_satuan(v, k, juta) for v, k in zip(r[1:], kolom)] for r in isi]
        md = ["| " + " | ".join([kepala] + kolom) + " |", "|" + "---|" * (nkol + 1)] + ["| " + " | ".join(r) + " |" for r in isi]
        yield "tabel", judul, "\n".join(md), area


# ---------------------------------------------------------------- grafik lingkaran
def baca_grafik(page, baris, terpakai):
    """Pasangkan label persen dengan legenda berdasarkan warna, lalu dengan tahun terdekat."""
    legenda = []
    for g in page.get_drawings():
        r = g["rect"]
        warna = g.get("color") if g["type"] == "s" else g.get("fill")
        if warna is None or r.width > 14 or r.width < 4 or r.height > 6:
            continue
        y = (r.y0 + r.y1) / 2
        kanan = [b for b in baris if 0 < b["r"].x0 - r.x1 < 14 and abs((b["r"].y0 + b["r"].y1) / 2 - y) < 4 and re.search("[A-Za-z]", b["teks"])]
        if kanan:
            b = min(kanan, key=lambda b: b["r"].x0)
            # legenda dua baris: baris berikutnya rata kiri dan menempel di bawahnya
            sambung = [c for c in baris if c is not b and abs(c["r"].x0 - b["r"].x0) < 1 and 0 < c["r"].y0 - b["r"].y0 < b["r"].height * 1.4 and abs(c["size"] - b["size"]) < 0.1]
            area = b["r"] | sambung[0]["r"] if sambung else b["r"]
            legenda.append(dict(y=y, warna=warna, teks=" ".join([b["teks"]] + [c["teks"] for c in sambung[:1]]), r=area))
    # satu halaman bisa memuat beberapa grafik: kelompokkan legenda menurut jarak vertikal
    grup = []
    for l in sorted(legenda, key=lambda l: l["y"]):
        if grup and l["y"] - grup[-1][-1]["y"] < 20:
            grup[-1].append(l)
        else:
            grup.append([l])
    pusat = lambda r: ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
    bebas = [b for b in baris if not any(di_dalam(b["r"], a) for a in terpakai)]
    for n, g in enumerate(grup):
        y0 = g[-1]["y"]
        y1 = min(y0 + 230, grup[n + 1][0]["y"] - 20 if n + 1 < len(grup) else page.rect.height)
        dalam = [b for b in bebas if y0 < pusat(b["r"])[1] < y1]
        persen = [b for b in dalam if PERSEN.match(b["teks"])]
        tahun = [b for b in dalam if re.fullmatch(r"20\d\d", b["teks"])]
        if len(g) < 2 or not persen or not tahun:
            continue
        data, dipakai = {l["teks"]: {} for l in sorted(g, key=lambda l: (round(l["y"]), l["r"].x0))}, []
        for p in persen:
            l = min(g, key=lambda l: jarak(l["warna"], p["warna"]))
            if jarak(l["warna"], p["warna"]) < 0.3:
                th = min(tahun, key=lambda t: jarak(pusat(t["r"]), pusat(p["r"])))
                data[l["teks"]][th["teks"]] = p["teks"]
                dipakai.append(p)
        if not dipakai:
            continue
        area = pymupdf.Rect(g[0]["r"])
        for r in [l["r"] for l in g] + [b["r"] for b in dipakai + tahun]:
            area |= r
        periode = sorted({t["teks"] for t in tahun})
        judul = judul_terdekat(baris, area, 40) or "Grafik"
        # pemeriksaan mandiri: komposisi harus berjumlah sekitar 100%
        jumlah = {p: sum(float(v[p].rstrip("% ").replace(",", ".")) for v in data.values() if p in v) for p in periode}
        ragu = [p for p, t in jumlah.items() if abs(t - 100) > 1]
        md = ["| Kategori | " + " | ".join(periode) + " |", "|---|" + "---|" * len(periode)]
        md += [f"| {k} | " + " | ".join(v.get(p, "tidak terbaca") for p in periode) + " |" for k, v in data.items()]
        catatan = f"\nCatatan: jumlah periode {', '.join(ragu)} bukan 100%, perlu diperiksa ke gambar asli." if ragu else ""
        # nilai diulang per tahun dalam kalimat, karena dari tabel saja LLM kadang lupa menyebut tahunnya
        kalimat = "".join(f"\nTahun {p}: " + ", ".join(f"{k} {v[p]}" for k, v in data.items() if p in v) + "." for p in periode)
        yield "grafik", judul, f"Grafik komposisi (persen) periode {' dan '.join(periode)}.\n" + "\n".join(md) + kalimat + catatan, area + (-60, -14, 60, 12)


# ---------------------------------------------------------------- diagram alur dan kartu
def arah_panah(gambar, lingkaran):
    """+1 bila panah ke kanan, -1 bila ke kiri. Ujung panah adalah bagian paling tebal secara vertikal."""
    for g in gambar:
        r = g["rect"]
        if r == lingkaran or not lingkaran.contains(r) or r.width < 3 or r.width > lingkaran.width * 0.9:
            continue
        titik = [q for it in g["items"] for q in it[1:] if isinstance(q, pymupdf.Point)]
        if not titik:
            continue
        ekstrem = [q.x for q in titik if abs(q.y - r.y0) < r.height * 0.2 or abs(q.y - r.y1) < r.height * 0.2]
        return 1 if sum(ekstrem) / len(ekstrem) > (r.x0 + r.x1) / 2 else -1
    return 0


def baca_infografis(page, baris, terpakai):
    gambar = page.get_drawings()
    luas = page.rect.width * page.rect.height
    isian = [g for g in gambar if g["type"] in ("f", "fs") and g.get("fill")]
    wadah = [pymupdf.Rect(g["rect"]) for g in isian if 0.08 * luas < g["rect"].get_area() < 0.6 * luas and g["rect"].width > 0.6 * page.rect.width]
    for area in wadah:
        if any((area & t).get_area() > 0.3 * area.get_area() for t in terpakai):
            continue
        kotak = []
        for g in isian:
            r = pymupdf.Rect(g["rect"])
            if area.contains(r) and r != area and r.width > 60 and r.height > 28 and r.get_area() < 0.3 * area.get_area() and r not in kotak:
                kotak.append(r)
        def isi_kotak(r):
            b = [x for x in baris if di_dalam(x["r"], r + (-2, 0, 4, 0))]
            return re.sub(r"\s+", " ", " ".join(x["teks"] for x in sorted(b, key=lambda x: (round(x["r"].y0), x["r"].x0)))).strip()
        kotak = [(r, isi_kotak(r)) for r in kotak]
        kotak = [(r, t) for r, t in kotak if t]
        if len(kotak) < 3:
            continue
        sisa = [b for b in baris if di_dalam(b["r"], area) and not any(di_dalam(b["r"], r + (-2, 0, 4, 0)) for r, _ in kotak)]
        panah = []
        for g in isian:
            r = pymupdf.Rect(g["rect"])
            if area.contains(r) and 8 < r.width < 20 and abs(r.width - r.height) < 2:
                kiri = [k for k in kotak if abs(k[0].x1 - r.x0) < 8 and k[0].y0 < (r.y0 + r.y1) / 2 < k[0].y1]
                kanan = [k for k in kotak if abs(k[0].x0 - r.x1) < 8 and k[0].y0 < (r.y0 + r.y1) / 2 < k[0].y1]
                a = arah_panah(gambar, r)
                if kiri and kanan and a:
                    panah.append(((r.y0 + r.y1) / 2, (r.x0 + r.x1) / 2, a, kiri[0][1], kanan[0][1]))
        judul = next((b["teks"] for b in sorted(sisa, key=lambda b: -b["size"])), "") or judul_terdekat(baris, area, 40) or "Infografis"
        if len(panah) >= 2:
            jalur = defaultdict(list)
            for y, x, a, k1, k2 in panah:
                jalur[next((j for j in jalur if abs(j - y) < 12), y)].append((x, a, k1, k2))
            langkah, no = [], 0
            for y in sorted(jalur):
                p = sorted(jalur[y], key=lambda q: q[0] * q[1])
                urut = [p[0][2] if p[0][1] > 0 else p[0][3]] + [(q[3] if q[1] > 0 else q[2]) for q in p]
                for u in urut:
                    no += 1
                    langkah.append(f"{no}. {u.replace('• ', '').strip()}")
            catatan = [b["teks"] for b in sorted(sisa, key=lambda b: (b["r"].x0 > area.x0 + area.width / 2, b["r"].y0)) if b["teks"] != judul]
            isi = "Alur langkah sesuai arah panah:\n" + "\n".join(langkah) + (f"\nKeterangan pada gambar: {' '.join(catatan)}" if catatan else "")
            yield "diagram_alur", judul, isi, area
        else:
            kotak.sort(key=lambda k: (round(k[0].y0 / 20), k[0].x0))
            pembuka = [t for r, t in kotak if r.width > 0.7 * area.width]
            kartu = [t for r, t in kotak if r.width <= 0.7 * area.width]
            yield "infografis", pembuka[0] if pembuka else judul, "Daftar item pada gambar:\n" + "\n".join(f"- {t}" for t in kartu), area


# ---------------------------------------------------------------- teks per kolom
def baca_teks(page, baris, terpakai):
    b_teks = [b for b in baris if not any(di_dalam(b["r"], a) for a in terpakai) and not FOOTER.search(b["teks"])
              and not (b["r"].y0 > page.rect.height * 0.94)]
    if not b_teks:
        return
    x0, x1 = min(b["r"].x0 for b in b_teks), max(b["r"].x1 for b in b_teks)
    tengah = (x0 + x1) / 2
    blok = defaultdict(list)
    for b in b_teks:
        blok[(b["blok"], b["r"].x0 > tengah)].append(b)
    def kolom(bs):
        r = pymupdf.Rect(min(b["r"].x0 for b in bs), min(b["r"].y0 for b in bs), max(b["r"].x1 for b in bs), max(b["r"].y1 for b in bs))
        return (0 if r.x1 < tengah + 12 else 1 if r.x0 > tengah - 12 else -1), r
    unit = sorted(((*kolom(v), v) for v in blok.values()), key=lambda u: u[1].y0)
    urut, tunda = [], []
    dua_kolom = sum(len(u[2]) for u in unit if u[0] == 1) > 5
    for u in unit:                           # blok selebar halaman memutus kelompok dua kolom
        if u[0] == -1 or not dua_kolom:
            urut += sorted(tunda, key=lambda t: (t[0], t[1].y0)) + [u]
            tunda = []
        else:
            tunda.append(u)
    urut += sorted(tunda, key=lambda t: (t[0], t[1].y0))
    ukuran = sorted(b["size"] for b in b_teks for _ in b["teks"])
    badan = ukuran[len(ukuran) // 2]
    judul, isi, area = "", [], pymupdf.Rect()
    for _, _, bs in urut:
        for b in sorted(bs, key=lambda b: (round(b["r"].y0 / 3), b["r"].x0)):
            berwarna = jarak(b["warna"], (0, 0, 0)) > 0.35
            if (b["size"] > badan + 0.8 or (b["tebal"] and berwarna)) and len(b["teks"]) < 90:
                if isi:
                    yield "teks", judul, rapikan(isi), area
                    judul = ""
                judul = f"{judul} {b['teks']}".strip() if not isi else b["teks"]
                isi, area = [], pymupdf.Rect(b["r"])
            else:
                isi.append(b["teks"])
                area |= b["r"]
    if isi:
        yield "teks", judul, rapikan(isi), area


def rapikan(baris: list[str]) -> str:
    """Gabungkan baris yang terpotong, tetapi mulai baris baru untuk butir daftar."""
    hasil = ""
    for b in baris:
        if re.match(r"^(\d{1,2}\.|•|[a-z]\.)(\s|$)", b):
            hasil += "\n" + b
        elif hasil.endswith("-"):
            hasil += b
        else:
            hasil += (" " if hasil else "") + b
    return hasil.strip()


# ---------------------------------------------------------------- halaman
def ocr(page) -> str:
    import io
    import pytesseract
    from PIL import Image
    return pytesseract.image_to_string(Image.open(io.BytesIO(page.get_pixmap(dpi=250).tobytes("png"))), lang="ind+eng").strip()


def parse_pdf(data: bytes, vlm=None) -> list[Elemen]:
    hasil = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for i, page in enumerate(doc, 1):
            baris = baris_halaman(page)
            cetak = next((b["teks"] for b in baris if b["r"].y0 > page.rect.height * 0.94 and re.fullmatch(r"\d{1,4}", b["teks"])), "")
            if sum(len(b["teks"]) for b in baris) < 40:     # halaman hasil pindai
                teks = ocr(page)
                if teks:
                    hasil.append(Elemen("ocr", f"Halaman {i}", teks, i, cetak, tuple(page.rect)))
                continue
            terpakai, temuan = [], []
            for pembaca in (lambda: baca_tabel(page, baris), lambda: baca_grafik(page, baris, terpakai), lambda: baca_infografis(page, baris, terpakai)):
                for jenis, judul, isi, area in list(pembaca()):
                    if vlm and jenis != "tabel":
                        from .providers import deskripsikan_gambar
                        png = page.get_pixmap(dpi=200, clip=area & page.rect).tobytes("png")
                        isi += "\nDeskripsi gambar (VLM): " + deskripsikan_gambar(vlm, png, isi)
                    terpakai.append(area)
                    temuan.append((jenis, judul, isi, area))
            judul_visual = {t[1] for t in temuan}
            # judul dan kalimat pembuka yang sudah ikut di elemen visual tidak diulang sebagai teks
            sisa = [b for b in baris if not any(b["teks"] in j for j in judul_visual if len(b["teks"]) > 20 or b["teks"] == j)]
            for jenis, judul, isi, area in temuan + list(baca_teks(page, sisa, terpakai)):
                a = pymupdf.Rect(area) & page.rect
                w, h = page.rect.width, page.rect.height
                hasil.append(Elemen(jenis, judul, isi, i, cetak, tuple(round(v, 1) for v in area),
                                    tuple(round(v, 4) for v in (a.x0 / w, a.y0 / h, a.x1 / w, a.y1 / h))))
    return hasil
