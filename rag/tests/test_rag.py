"""Berjalan tanpa API. Jalankan: pytest -q"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import FakeListChatModel

from app import graph, main
from app.config import settings
from app.parsing import parse_pdf

PDF = Path(__file__).parents[1] / "data" / "Laporan_Keuangan_Bank_Mandiri_2025.pdf"

# pertanyaan dari soal, halaman sumber, jenis elemen, fakta yang wajib ada di konteks
SOAL = [
    ("Apa saja peran Unit Pelindungan Nasabah menurut peraturan POJK No. 22 Tahun 2023?", 7, "teks",
     ["Mensosialisasikan prinsip", "Melaporkan implementasi", "Menjadi penghubung", "Literasi dan Inklusi Keuangan"]),
    ("Jika Bank Mandiri menggunakan jasa Perusahaan Jasa Penagihan untuk menagih debitur, apakah penagihan boleh dilakukan pada jam 21.00?", 7, "teks",
     ["08.00 sampai dengan pukul 20.00"]),
    ("Berapa nominal dan persentase pertumbuhan kredit yang diberikan di sektor tambang dan konstruksi?", 4, "tabel",
     ["Rp11.614.853 juta | 7,98%", "Rp8.264.848 juta | 8,27%"]),
    ("Sebutkan presentase komposisi dana pihak ketiga (DPK) di Bank Mandiri pada tahun 2024 dan 2025?", 6, "grafik",
     ["| Giro dan Giro Wadiah | 39,31% | 36,66% |", "| Tabungan dan Tabungan Wadiah | 40,12% | 34,23% |", "| Deposito Berjangka | 20,57% | 29,11% |"]),
    ("Bagaimana alur penganganan nasabah di bank mandiri jika terdapat laporan pengaduan?", 8, "diagram_alur",
     ["1. MENYAMPAIKAN PENGADUAN", "8. MENERIMA HASIL PENGADUAN"]),
    ("Apa saja saluran pengaduan yang disediakan oleh Bank Mandiri?", 9, "infografis",
     ["14000", "0811-8414-000", "www.bankmandiri.co.id", "Facebook", "Kantor Cabang", "mandiricare@bankmandiri.co.id", "@bankmandiri", "Surat resmi"]),
]


@pytest.fixture(scope="module")
def klien(tmp_path_factory):
    settings.chroma_dir = tmp_path_factory.mktemp("chroma")
    settings.pdf_dir = tmp_path_factory.mktemp("pdf")
    settings.llm = settings.vlm = settings.embedding = "offline"
    with TestClient(main.app) as c:
        r = c.post("/ingest", files={"file": (PDF.name, PDF.read_bytes(), "application/pdf")})
        assert r.status_code == 200, r.text
        assert r.json()["jumlah_halaman"] == 9
        yield c


@pytest.mark.parametrize("tanya,halaman,jenis,fakta", SOAL)
def test_soal(klien, tanya, halaman, jenis, fakta):
    r = klien.post("/query", json={"pertanyaan": tanya}).json()
    isi = " ".join(d.page_content for d in main.siap["simpanan"].dok.values() if d.metadata["halaman"] == halaman and d.metadata["jenis"] == jenis)
    assert all(f in isi for f in fakta), "fakta hilang saat parsing"
    assert (halaman, jenis) in [(x["halaman"], x["jenis"]) for x in r["sumber"][:3]]
    assert all(f in r["jawaban"] for f in fakta)


def test_semua_grafik_berjumlah_100():
    grafik = [e for e in parse_pdf(PDF.read_bytes()) if e.jenis == "grafik"]
    assert len(grafik) == 6
    assert not any("perlu diperiksa" in e.isi or "tidak terbaca" in e.isi for e in grafik)


def test_pertanyaan_di_luar_dokumen(klien):
    assert klien.post("/query", json={"pertanyaan": "Siapa pemenang Piala Dunia sepak bola 2022?"}).json()["jawaban"] == graph.TIDAK_ADA


def test_ingest_ulang_tidak_menggandakan(klien):
    n = klien.get("/health").json()["chunk"]
    klien.post("/ingest", files={"file": (PDF.name, PDF.read_bytes(), "application/pdf")})
    assert klien.get("/health").json()["chunk"] == n


def test_file_bukan_pdf_ditolak(klien):
    assert klien.post("/ingest", files={"file": ("a.pdf", b"halo", "application/pdf")}).status_code == 415
    assert klien.post("/ingest", files={"file": ("a.pdf", b"%PDF-rusak", "application/pdf")}).status_code == 422


def test_jalur_llm_dan_pemeriksa_kutipan(klien):
    """LLM tiruan: memeriksa sambungan graph dan pendeteksi angka karangan, bukan mutu jawaban."""
    llm = FakeListChatModel(responses=["Tumbuh Rp11.614.853 juta atau 7,98% [hal. 4]", "Tumbuh 99,99% [hal. 2]", "Tumbuh Rp11.614.853 (7,98%) [hal. 4]"])
    g = graph.buat_graph(main.siap["simpanan"], llm)
    q = {"pertanyaan": SOAL[2][0], "k": 3}
    assert g.invoke(q)["peringatan"] == []
    w = " ".join(g.invoke(q)["peringatan"])
    assert "99,99" in w and "Halaman 2" in w
    assert "Satuan juta hilang" in " ".join(g.invoke(q)["peringatan"])


def test_satuan_ditulis_di_setiap_sel():
    t = " ".join(e.isi for e in parse_pdf(PDF.read_bytes()) if e.jenis == "tabel")
    assert "| Liabilitas Segera | Rp4.484.956 juta | Rp5.703.731 juta | Rp4.537.458 juta | -Rp1.166.273 juta | -20,45% |" in t
    assert "| Investasi | 30,93% | 36,44% |" in t


def test_vlm_menambah_deskripsi(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cache_vlm", tmp_path)
    vlm = FakeListChatModel(responses=["deskripsi tiruan"])
    e = parse_pdf(PDF.read_bytes(), vlm)
    assert all("deskripsi tiruan" in x.isi for x in e if x.jenis in ("grafik", "diagram_alur", "infografis"))


def test_antarmuka_dan_halaman_sumber(klien):
    assert "<title>" in klien.get("/").text
    s = klien.post("/query", json={"pertanyaan": SOAL[3][0]}).json()["sumber"][0]
    assert len(s["kotak"]) == 4 and all(0 <= v <= 1 for v in s["kotak"])
    r = klien.get(f"/pages/{PDF.name}/{s['halaman']}")
    assert r.status_code == 200 and r.content.startswith(b"\x89PNG")
    assert klien.get(f"/pages/{PDF.name}/99").status_code == 404
    assert klien.get("/pages/..%2F..%2F.env/1").status_code == 404


def test_grafik_menyebut_tahun():
    t = next(e.isi for e in parse_pdf(PDF.read_bytes()) if e.jenis == "grafik" and "DPK" in e.judul)
    assert "Tahun 2025: Giro dan Giro Wadiah 36,66%, Tabungan dan Tabungan Wadiah 34,23%, Deposito Berjangka 29,11%." in t
