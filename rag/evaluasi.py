"""Ukur retrieval pada 6 pertanyaan soal dan 14 pertanyaan tambahan yang tidak dipakai saat menyetel parser.

Pemakaian: python evaluasi.py            (versi mengikuti .env)
           python evaluasi.py --soal     (hanya 6 pertanyaan soal, hemat kuota OpenRouter)
"""
import json
import sys
import tempfile
from pathlib import Path

from app.config import settings

settings.chroma_dir = Path(tempfile.mkdtemp())

from app.graph import buat_graph                      # noqa: E402
from app.parsing import parse_pdf                     # noqa: E402
from app.providers import buat_llm, buat_vlm          # noqa: E402
from app.store import Penyimpanan, ke_chunk           # noqa: E402
from tests.test_rag import PDF, SOAL                  # noqa: E402

TAMBAHAN = [
    ("Berapa total aset Bank Mandiri pada tahun 2025?", 1),
    ("Berapa pertumbuhan giro pada Bank Indonesia?", 1),
    ("Berapa kepemilikan obligasi pemerintah Bank Mandiri pada Desember 2025?", 2),
    ("Bagaimana komposisi obligasi pemerintah berdasarkan mata uang?", 2),
    ("Berapa nilai tagihan derivatif pada Desember 2025?", 3),
    ("Berapa porsi kredit dalam mata uang asing dan rupiah?", 3),
    ("Sektor ekonomi mana yang kreditnya tumbuh paling tinggi?", 4),
    ("Berapa porsi kredit investasi dan modal kerja tahun 2025?", 4),
    ("Berapa kredit UMKM yang dijamin pemerintah?", 5),
    ("Bagaimana komposisi restrukturisasi kredit?", 5),
    ("Berapa liabilitas segera tahun 2025?", 6),
    ("Berapa CASA Bank Mandiri dan persentasenya terhadap DPK?", 6),
    ("Program literasi keuangan apa saja yang dijalankan?", 8),
    ("Apa itu Whistleblowing System Letter to CEO?", 9),
]

if __name__ == "__main__":
    s = Penyimpanan()
    s.simpan(ke_chunk(parse_pdf(PDF.read_bytes(), buat_vlm()), PDF.name), PDF.name)
    g = buat_graph(s, buat_llm())
    hasil = []
    for kelompok, daftar in (("soal", [(q, h) for q, h, *_ in SOAL]), ("tambahan", [] if "--soal" in sys.argv else TAMBAHAN)):
        for q, h in daftar:
            r = g.invoke({"pertanyaan": q, "k": settings.top_k})
            hal = [d.metadata["halaman"] for d, _ in r["hasil"]]
            hasil.append(dict(kelompok=kelompok, pertanyaan=q, halaman_benar=h, halaman_diambil=hal, peringkat=hal.index(h) + 1 if h in hal else None,
                              mode=r["mode"], jawaban=r["jawaban"], peringatan=r["peringatan"]))
    for kelompok in ("soal", "tambahan"):
        x = [r for r in hasil if r["kelompok"] == kelompok]
        if not x:
            continue
        print(f"{kelompok:9s} n={len(x):2d}  hit@1={sum(r['peringkat'] == 1 for r in x)}/{len(x)}  hit@{settings.top_k}={sum(r['peringkat'] is not None for r in x)}/{len(x)}")
    for r in hasil:
        if r["peringkat"] != 1:
            print("  bukan peringkat 1:", r["pertanyaan"], "| benar", r["halaman_benar"], "| diambil", r["halaman_diambil"])
    if settings.llm != "offline":            # kalimat jawaban perlu dinilai manusia, jadi ditampilkan
        for r in hasil:
            print(f"\n[{r['kelompok']}] {r['pertanyaan']}\n{r['jawaban']}" + (f"\n  PERINGATAN: {' '.join(r['peringatan'])}" if r["peringatan"] else ""))
    Path(f"hasil_evaluasi_{settings.versi}.json").write_text(json.dumps({"versi": settings.versi, "llm": settings.llm, "embedding": settings.embedding, "hasil": hasil}, ensure_ascii=False, indent=2), encoding="utf-8")
