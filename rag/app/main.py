"""REST API: POST /ingest, POST /query, GET /documents, GET /pages, GET /health. Antarmuka web ada di /."""
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path, PurePath
from threading import Lock

import pymupdf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .config import settings
from .graph import buat_graph
from .parsing import parse_pdf
from .providers import buat_llm, buat_vlm
from .store import Penyimpanan, ke_chunk

log = logging.getLogger("rag")
kunci = Lock()
siap = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    siap["simpanan"] = Penyimpanan()
    siap["vlm"] = buat_vlm()
    siap["graph"] = buat_graph(siap["simpanan"], buat_llm())
    yield
    siap.clear()


app = FastAPI(title="Multimodal RAG Laporan Tahunan", version="1.0", lifespan=lifespan)


class HasilIngest(BaseModel):
    dokumen: str
    jumlah_halaman: int
    jumlah_chunk: int
    per_jenis: dict[str, int]
    vlm_aktif: bool


class Tanya(BaseModel):
    pertanyaan: str = Field(min_length=3, max_length=1000, examples=["Berapa komposisi DPK tahun 2024 dan 2025?"])
    k: int = Field(default=settings.top_k, ge=1, le=15)
    dokumen: str | None = Field(default=None, description="Batasi pencarian ke satu dokumen")


class Sumber(BaseModel):
    dokumen: str
    halaman: int = Field(description="Urutan halaman di file PDF, mulai dari 1")
    halaman_cetak: str = Field(description="Nomor yang tercetak di halaman")
    jenis: str
    judul: str
    skor: float
    kemiripan_vektor: float | None = None
    bm25: float | None = None
    cuplikan: str
    kotak: list[float] = Field(default=[], description="Letak di halaman: x0, y0, x1, y1 sebagai pecahan 0 sampai 1")


class Jawaban(BaseModel):
    pertanyaan: str
    jawaban: str
    mode: str = Field(description="llm, atau ekstraktif bila berjalan tanpa LLM")
    peringatan: list[str]
    sumber: list[Sumber]


@app.get("/", include_in_schema=False)
def antarmuka():
    return FileResponse(Path(__file__).parent / "web" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health")
def health():
    return {"status": "ok", "versi": settings.versi, "llm": settings.llm, "vlm": settings.vlm, "embedding": settings.embedding, "chunk": len(siap["simpanan"].ids)}


@app.get("/documents")
def documents():
    return siap["simpanan"].daftar()


@app.get("/pages/{dokumen}/{halaman}", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def pages(dokumen: str, halaman: int):
    """Gambar satu halaman sumber, agar jawaban bisa dicocokkan dengan dokumen asli."""
    if dokumen not in siap["simpanan"].daftar():          # hanya nama yang pernah diunggah, jadi tidak bisa menunjuk file lain
        raise HTTPException(404, "Dokumen tidak ditemukan")
    berkas = settings.pdf_dir / dokumen
    if not berkas.is_file():
        raise HTTPException(404, "Salinan PDF belum ada. Unggah ulang dokumennya")
    with pymupdf.open(berkas) as doc:
        if not 1 <= halaman <= len(doc):
            raise HTTPException(404, "Halaman tidak ada")
        png = doc[halaman - 1].get_pixmap(dpi=150).tobytes("png")
    return Response(png, media_type="image/png", headers={"Cache-Control": "no-cache"})


@app.post("/ingest", response_model=HasilIngest)
def ingest(file: UploadFile = File(...)):
    data = file.file.read(settings.maks_mb * 1024 * 1024 + 1)
    if len(data) > settings.maks_mb * 1024 * 1024:
        raise HTTPException(413, f"Ukuran file melebihi {settings.maks_mb} MB")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(415, "File harus berupa PDF")
    nama = re.sub(r"[^\w.\- ]", "_", PurePath((file.filename or "dokumen.pdf").replace("\\", "/")).name)
    try:
        elemen = parse_pdf(data, siap["vlm"])
    except Exception as e:
        log.exception("Gagal memproses %s", nama)
        raise HTTPException(422, "PDF gagal diproses. Periksa apakah file rusak atau terkunci, lalu jalankan python cek_koneksi.py.") from e
    chunk = ke_chunk(elemen, nama)
    if not chunk:
        raise HTTPException(422, "Tidak ada isi yang bisa dibaca dari PDF")
    with kunci:
        siap["simpanan"].simpan(chunk, nama)
        settings.pdf_dir.mkdir(parents=True, exist_ok=True)
        (settings.pdf_dir / nama).write_bytes(data)
    per_jenis = {}
    for c in chunk:
        per_jenis[c.metadata["jenis"]] = per_jenis.get(c.metadata["jenis"], 0) + 1
    return HasilIngest(dokumen=nama, jumlah_halaman=max(e.halaman for e in elemen), jumlah_chunk=len(chunk), per_jenis=per_jenis, vlm_aktif=siap["vlm"] is not None)


@app.post("/query", response_model=Jawaban)
def query(t: Tanya):
    if not siap["simpanan"].ids:
        raise HTTPException(409, "Belum ada dokumen. Unggah lewat POST /ingest")
    try:
        s = siap["graph"].invoke({"pertanyaan": t.pertanyaan, "k": t.k, "sumber": t.dokumen})
    except Exception as e:
        log.exception("Gagal menjawab")
        raise HTTPException(502, "LLM atau embedding gagal dihubungi. Jalankan python cek_koneksi.py untuk melihat penyebabnya.") from e
    return Jawaban(pertanyaan=t.pertanyaan, jawaban=s["jawaban"], mode=s["mode"], peringatan=s["peringatan"], sumber=[
        Sumber(dokumen=d.metadata["sumber"], halaman=d.metadata["halaman"], halaman_cetak=d.metadata["halaman_cetak"], jenis=d.metadata["jenis"],
               judul=d.metadata["judul"], cuplikan=d.page_content[:300],
               kotak=[float(v) for v in d.metadata.get("kotak", "").split(",") if v], **i) for d, i in s["hasil"]])
