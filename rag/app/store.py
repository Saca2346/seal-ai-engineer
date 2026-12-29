"""Chunking, embedding, dan hybrid retrieval di atas ChromaDB."""
import hashlib
import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from .config import settings
from .parsing import Elemen
from .providers import buat_embedding, token


def ke_chunk(elemen: list[Elemen], sumber: str) -> list[Document]:
    """Teks dipotong per bagian; tabel, grafik, dan infografis tetap utuh."""
    pemotong = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap,
        separators=[r"\n(?=\d{1,2}\. )", r"(?<=[.:]) (?=[A-Z])", " "], is_separator_regex=True)
    hasil = []
    for e in elemen:
        potongan = pemotong.split_text(e.isi) if e.jenis in ("teks", "ocr") else [e.isi]
        for p in potongan:
            if len(p.strip()) < 40:
                continue
            isi = f"{e.judul}\n{p.strip()}" if e.judul else p.strip()
            no = len(hasil)
            hasil.append(Document(
                id=hashlib.sha1(f"{sumber}|{no}|{isi}".encode()).hexdigest()[:16], page_content=isi,
                metadata=dict(sumber=sumber, halaman=e.halaman, halaman_cetak=e.halaman_cetak, jenis=e.jenis, judul=e.judul[:200],
                              urutan=no, bbox=",".join(map(str, e.bbox)), kotak=",".join(map(str, e.kotak)))))
    return hasil


class Penyimpanan:
    def __init__(self):
        # nama koleksi memuat nama embedding: vektor dari model berbeda tidak boleh bercampur
        nama = "laporan_" + re.sub(r"[^a-z0-9]+", "_", settings.embedding.lower()).strip("_")
        self.db = Chroma(collection_name=nama[:60], embedding_function=buat_embedding(),
                         persist_directory=str(settings.chroma_dir), collection_metadata={"hnsw:space": "cosine"})
        self._muat_bm25()

    def _muat_bm25(self):
        d = self.db.get(include=["documents", "metadatas"])
        self.dok = {i: Document(id=i, page_content=t, metadata=m) for i, t, m in zip(d["ids"], d["documents"], d["metadatas"])}
        self.ids = list(self.dok)
        self.bm25 = BM25Okapi([token(self.dok[i].page_content) or ["-"] for i in self.ids]) if self.ids else None

    def simpan(self, chunk: list[Document], sumber: str):
        lama = self.db.get(where={"sumber": sumber}, include=[])["ids"]
        baru = {c.id for c in chunk}
        for i in range(0, len(chunk), 64):          # tulis dulu, baru hapus versi lama
            self.db.add_documents(chunk[i:i + 64], ids=[c.id for c in chunk[i:i + 64]])
        if usang := [i for i in lama if i not in baru]:
            self.db.delete(ids=usang)
        self._muat_bm25()

    def daftar(self) -> dict:
        hasil = {}
        for d in self.dok.values():
            h = hasil.setdefault(d.metadata["sumber"], {"chunk": 0, "halaman": set()})
            h["chunk"] += 1
            h["halaman"].add(d.metadata["halaman"])
        return {k: {"chunk": v["chunk"], "halaman": len(v["halaman"])} for k, v in hasil.items()}

    def cari(self, tanya: str, k: int, sumber: str | None = None) -> list[tuple[Document, dict]]:
        """Gabungkan pencarian vektor dan BM25 dengan Reciprocal Rank Fusion."""
        if not self.ids:
            return []
        n = settings.kandidat
        vektor = self.db.similarity_search_with_score(tanya, k=min(n, len(self.ids)), filter={"sumber": sumber} if sumber else None)
        skor = self.bm25.get_scores(token(tanya) or ["-"])
        kata = [(i, s) for i, s in sorted(zip(self.ids, skor), key=lambda t: -t[1])
                if s > 0 and (not sumber or self.dok[i].metadata["sumber"] == sumber)][:n]
        rrf, info = {}, {}
        for r, (d, jarak) in enumerate(vektor, 1):
            rrf[d.id] = rrf.get(d.id, 0) + 1 / (60 + r)
            info.setdefault(d.id, {})["kemiripan_vektor"] = round(1 - jarak, 4)
        for r, (i, s) in enumerate(kata, 1):
            rrf[i] = rrf.get(i, 0) + 1 / (60 + r)
            info.setdefault(i, {})["bm25"] = round(float(s), 3)
        urut = sorted(rrf, key=lambda i: -rrf[i])[:k]
        return [(self.dok[i], {"skor": round(rrf[i], 5), **info[i]}) for i in urut]
