"""Uji versi yang dipilih di .env: jawaban teks, pembacaan gambar, dan embedding. Pemakaian: python cek_koneksi.py"""
import io
import sys
import time

from PIL import Image, ImageDraw, ImageFont

from app.config import settings
from app.providers import buat_embedding, buat_llm, buat_vlm, pesan_gambar, teks_pesan

SARAN = [
    ("belum diisi", "Isi kunci di file .env, lalu simpan."),
    ("401", "Kunci API salah atau sudah dihapus. Buat kunci baru."),
    ("api key not valid", "Kunci Gemini salah. Salin ulang dari Google AI Studio."),
    ("free tier", "Paket gratis Gemini tidak tersedia untuk akun ini. Ganti VERSI ke ollama atau openrouter."),
    ("data policy", "Buka openrouter.ai/settings/privacy, lalu izinkan model gratis."),
    ("403", "Akses ditolak untuk akun atau jaringan ini. Coba versi lain."),
    ("402", "Saldo OpenRouter tidak cukup. Pakai model berakhiran :free."),
    ("429", "Kuota habis atau terlalu cepat. Tunggu, atau ganti VERSI ke ollama."),
    ("not found", "Nama model tidak ada. Untuk Ollama, jalankan ollama pull. Untuk lainnya, ganti lewat LLM= di .env."),
    ("404", "Nama model tidak ada atau sudah dihentikan. Ganti lewat LLM= di .env."),
    ("connect", "Server tidak bisa dihubungi. Untuk Ollama, pastikan aplikasinya berjalan."),
]


def gambar_uji() -> bytes:
    im = Image.new("RGB", (420, 160), "white")
    ImageDraw.Draw(im).text((40, 45), "ANGKA 7394", fill="black", font=ImageFont.load_default(56))
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def uji(nama, f) -> bool:
    t = time.time()
    try:
        ok, info = f()
    except Exception as e:
        pesan = f"{type(e).__name__}: {e}"
        saran = next((s for k, s in SARAN if k in pesan.lower()), "")
        print(f"[GAGAL] {nama}\n        {pesan[:300]}" + (f"\n        Saran: {saran}" if saran else ""))
        return False
    print(f"[{'OK' if ok else 'PERIKSA'}] {nama} ({time.time() - t:.1f} detik): {info}")
    return ok


def teks():
    m = buat_llm()
    if m is None:
        return True, "dilewati, versi offline"
    j = teks_pesan(m.invoke("Jawab satu kata: apa ibu kota provinsi Jawa Timur?"))
    return "surabaya" in j.lower(), j[:120]


def gambar():
    m = buat_vlm()
    if m is None:
        return True, "dilewati, VLM tidak aktif"
    j = teks_pesan(m.invoke([pesan_gambar(gambar_uji(), "Tulis angka yang terlihat di gambar.")]))
    return "7394" in j, j[:120]


def embedding():
    e = buat_embedding()
    a, b, c = e.embed_documents(["penagihan utang kepada debitur", "resep kue cokelat", "menagih kredit macet nasabah"])
    dekat, jauh = sum(x * y for x, y in zip(a, c)), sum(x * y for x, y in zip(a, b))
    return dekat > jauh, f"{len(a)} dimensi, kalimat semakna {'lebih dekat' if dekat > jauh else 'TIDAK lebih dekat'}"


if __name__ == "__main__":
    print(f"VERSI={settings.versi}\n  LLM       {settings.llm}\n  VLM       {settings.vlm}\n  EMBEDDING {settings.embedding}\n")
    hasil = [uji("Jawaban teks", teks), uji("Baca gambar", gambar), uji("Embedding", embedding)]
    sys.exit(0 if all(hasil) else 1)
