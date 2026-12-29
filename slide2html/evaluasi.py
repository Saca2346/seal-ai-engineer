"""Uji akurasi pada slide buatan yang teks, posisi, warna, dan ukurannya diketahui pasti.

Butuh playwright (pip install playwright && playwright install chromium).
Pemakaian: python evaluasi.py
Posisi dibandingkan pada HTML yang sudah dirender di browser, bukan pada angka hasil deteksi.
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from slide2html import beda_warna, jarak_edit, konversi

W, H = 1280, 720
UJI = Path("uji")


def t(x, y, ukuran, warna, isi, tebal=400, font="Roboto", rata="left"):
    geser = {"left": "", "center": "transform:translateX(-50%);", "right": "transform:translateX(-100%);"}[rata]
    return f'<span class="gt" style="left:{x}px;top:{y}px;font:{tebal} {ukuran}px {font};color:{warna};{geser}">{isi}</span>'


def slide_uji():
    kartu = lambda x, y, w, h, c, r=12: f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;background:{c};border-radius:{r}px"></div>'
    yield "01_putih", "#ffffff", "png", (
        t(80, 60, 44, "#7a2e1f", "Hasil Panen Selada Hidroponik", 700) + t(80, 130, 22, "#555555", "Ringkasan uji lapangan selama delapan minggu")
        + "".join(kartu(80 + i * 390, 220, 350, 330, "#fbefe7") + t(255 + i * 390, 260, 64, "#b5432e", a, 700, rata="center") + t(255 + i * 390, 350, 24, "#33261f", b, 400, rata="center") + t(255 + i * 390, 385, 24, "#33261f", c, 400, rata="center")
                  for i, (a, b, c) in enumerate([("92%", "tanaman tumbuh", "sampai siap panen"), ("3,4 kg", "rata-rata hasil", "per rak tanam"), ("18 L", "air yang dihemat", "setiap minggu")])))
    yield "02_gelap", "linear-gradient(120deg,#0f2a3f,#1f5f6b)", "png", (
        t(90, 80, 48, "#ffffff", "Arsitektur Sistem Pemantauan", 700, "Montserrat")
        + "".join(t(90, 210 + i * 80, 28, c, s, 400, "Montserrat") for i, (s, c) in enumerate([("Sensor suhu dan kelembapan udara", "#f0b84b"), ("Mikrokontroler ESP32 dan jaringan Wi-Fi", "#ffffff"), ("Basis data waktu nyata di server", "#9fe0d8"), ("Dasbor web untuk petani dan teknisi", "#ffffff")]))
        + t(1190, 640, 20, "#d9e6ea", "Rapat teknis, 12 Januari 2027", 400, "Montserrat", "right"))
    yield "03_foto", "FOTO", "jpg", (
        t(640, 230, 60, "#ffffff", "Energi Bersih untuk Desa", 700, "Poppins", "center") + t(640, 330, 28, "#fff3d6", "Panel surya, baterai, dan jaringan mikro", 400, "Poppins", "center")
        + kartu(440, 430, 400, 70, "#e07a3f", 35) + t(640, 447, 26, "#ffffff", "Mulai dari satu dusun", 700, "Poppins", "center"))
    baris = [("Komponen", "Tegangan", "Arus", "Daya"), ("Motor pompa", "12 V", "2,5 A", "30 W"), ("Pemanas", "24 V", "4,0 A", "96 W"), ("Lampu tanam", "48 V", "1,2 A", "57,6 W"), ("Pengendali", "5 V", "0,3 A", "1,5 W")]
    yield "04_tabel", "#ffffff", "jpg", (
        t(80, 50, 38, "#2f7f79", "Kebutuhan Daya Tiap Komponen", 700, "Open Sans") + kartu(80, 140, 1120, 70, "#2f7f79", 0)
        + "".join(kartu(80, 210 + i * 70, 1120, 70, "#eef5f4" if i % 2 else "#ffffff", 0) for i in range(4))
        + "".join(t([110, 520, 780, 1000][j], 157 + i * 70, 26, "#ffffff" if i == 0 else "#222222", s, 700 if i == 0 else 400, "Open Sans") for i, r in enumerate(baris) for j, s in enumerate(r)))
    yield "05_serif", "linear-gradient(180deg,#fff8ee,#ffe3cc)", "jpg", (       # Caladea tidak ada di folder fonts
        t(80, 70, 46, "#9c3b1b", "Rencana Kerja Triwulan Pertama", 700, "Liberation Serif") + "".join(
            t(120, 190 + i * 62, 26, "#40302a", s, 400, "Liberation Serif") for i, s in enumerate(["Januari: survei lokasi dan wawancara", "Februari: perakitan purwarupa pertama", "Maret: pengujian di laboratorium", "April: pemasangan di tiga lokasi"]))
        + t(80, 560, 24, "#2f7f79", "Penanggung jawab: tim lapangan", 400, "Caladea"))


GAYA = "<style>body{margin:0;width:%dpx;height:%dpx;position:relative;overflow:hidden}.gt{position:absolute;white-space:pre;line-height:1.3}</style>" % (W, H)


def kotak_tinta(hal, pilih):
    """Kotak tinta sebenarnya: semua teks dirender hitam di atas putih, satu per satu."""
    hasil = []
    hal.add_style_tag(content=f"*{{background:none!important;box-shadow:none!important;border-color:transparent!important}}html{{background:#fff!important}}{pilih}{{color:#000!important;visibility:hidden}}")
    for e in hal.query_selector_all(pilih):
        e.evaluate("e=>e.style.visibility='visible'")
        im = cv2.imdecode(np.frombuffer(hal.screenshot(), np.uint8), 0) < 128
        if pilih == ".t":
            im[:60] = False                        # sisa bilah alat
        e.evaluate("e=>e.style.visibility='hidden'")
        y, x = np.where(im.any(1))[0], np.where(im.any(0))[0]
        hasil.append((x[0], y[0], x[-1] + 1, y[-1] + 1))
    return hasil


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def main():
    UJI.mkdir(exist_ok=True)
    y, x = np.mgrid[0:H, 0:W]                      # latar bertekstur mirip foto, dibuat dari derau halus
    acak = np.random.default_rng(7)
    foto = sum(cv2.resize(acak.random((n, int(n * 1.8), 3), np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * b for n, b in ((4, 70), (12, 35), (40, 14)))
    cv2.imwrite(str(UJI / "foto.png"), np.clip(foto + np.array([70, 50, 20]) + (y[..., None] / H) * 30, 0, 255).astype(np.uint8))
    ringkas = []
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        for nama, latar, ext, isi in slide_uji():
            hal = br.new_page(viewport={"width": W, "height": H})
            if latar == "FOTO":
                import base64
                latar = "url(data:image/png;base64," + base64.b64encode((UJI / "foto.png").read_bytes()).decode() + ")"
            hal.set_content(f"<html style='background:{latar}'>{GAYA}<body>{isi}</body></html>")
            f = UJI / f"{nama}.{ext}"
            hal.screenshot(path=str(f), **({"type": "jpeg", "quality": 85} if ext == "jpg" else {}))
            gt = hal.evaluate("[...document.querySelectorAll('.gt')].map(e=>{const s=getComputedStyle(e);const c=s.color.match(/\\d+/g).slice(0,3).map(v=>(+v).toString(16).padStart(2,'0')).join('');return {isi:e.textContent,warna:'#'+c,ukuran:parseFloat(s.fontSize),tebal:+s.fontWeight>500}})")
            for g, k in zip(gt, kotak_tinta(hal, ".gt")):
                g["kotak"] = k
            hasil = sorted(konversi(f, UJI / "hasil"), key=lambda t: (t.y, t.x))
            h2 = br.new_page(viewport={"width": W + 32, "height": H + 200})
            h2.goto((UJI / "hasil" / f"{nama}.html").resolve().as_uri())
            h2.evaluate("document.fonts.ready")
            ox, oy = h2.evaluate("(()=>{const r=document.getElementById('slide').getBoundingClientRect();return [r.x,r.y]})()")
            h2.add_style_tag(content="nav,#pesan{visibility:hidden!important}")
            kotak = [(a - ox, b - oy, c - ox, d - oy) for a, b, c, d in kotak_tinta(h2, ".t")]
            salah = panjang = 0
            nilai = []
            for g in gt:
                panjang += len(g["isi"])
                j = max(range(len(hasil)), key=lambda j: iou(g["kotak"], kotak[j]), default=None)
                if j is None or iou(g["kotak"], kotak[j]) < 0.2:
                    salah += len(g["isi"])
                    print("   tidak terdeteksi:", g["isi"])
                    continue
                r, k = hasil[j], kotak[j]
                e = jarak_edit(g["isi"], r.isi)
                if e:
                    print(f"   beda teks: {g['isi']!r} -> {r.isi!r}")
                salah += e
                geser = np.hypot((k[0] + k[2] - g["kotak"][0] - g["kotak"][2]) / 2, (k[1] + k[3] - g["kotak"][1] - g["kotak"][3]) / 2)
                nilai.append((geser, iou(g["kotak"], k), abs(r.ukuran - g["ukuran"]) / g["ukuran"] * 100, beda_warna(r.warna, g["warna"]), (r.tebal >= 600) == g["tebal"]))
            v = np.array(nilai, float)
            bulat = lambda x, n: round(float(x), n)
            ringkas.append(dict(slide=nama, teks=len(gt), terdeteksi=len(nilai), berlebih=len(hasil) - len(nilai), cer_persen=round(100 * salah / panjang, 2), geser_px=bulat(np.median(v[:, 0]), 2), geser_maks_px=bulat(v[:, 0].max(), 2),
                                iou=bulat(v[:, 1].mean(), 3), galat_ukuran_persen=bulat(v[:, 2].mean(), 1), beda_warna_rgb=bulat(v[:, 3].mean(), 1), tebal_benar=f"{int(v[:, 4].sum())}/{len(v)}"))
            print(ringkas[-1])
        br.close()
    Path("hasil_evaluasi.json").write_text(json.dumps(ringkas, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
