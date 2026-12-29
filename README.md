# Tes Teknis AI Engineer, Mandiri SEAL Batch 1 2027

Saca Setya Wardana, Universitas Negeri Malang

| Bagian | Isi | Folder |
|---|---|---|
| A | Multimodal RAG untuk laporan tahunan Bank Mandiri (FastAPI, LangChain, LangGraph, ChromaDB) | `rag/` |
| B | Gambar slide menjadi HTML dengan teks yang bisa diedit (RapidOCR, Tesseract, OpenCV) | `slide2html/` |

Butuh Python 3.11 atau lebih baru dan [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) dengan bahasa `ind` dan `eng`.

## A. Multimodal RAG

### Menjalankan

```bash
cd rag
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # Linux/macOS: cp .env.example .env
```

Pilih satu versi di `.env`:

| `VERSI` | LLM dan pembaca gambar | Embedding | Yang disiapkan |
|---|---|---|---|
| `gemini` | gemini-3.6-flash | gemini-embedding-001 | `GOOGLE_API_KEY` dari [Google AI Studio](https://aistudio.google.com/apikey) |
| `openrouter` | nemotron-3.5-super-vl:free, cadangan gemma-4-31b-it:free | nemotron-3-embed-1b:free | `OPENROUTER_API_KEY` dari [OpenRouter](https://openrouter.ai/keys) |
| `ollama` | qwen3-vl:8b-instruct | bge-m3 | `ollama pull qwen3-vl:8b-instruct` dan `ollama pull bge-m3` |
| `offline` | tanpa LLM, hanya kutipan | leksikal lokal | tidak ada |

Periksa versinya, lalu jalankan server:

```bash
python cek_koneksi.py
uvicorn app.main:app
```

Buka http://127.0.0.1:8000 untuk memakai antarmuka web: unggah PDF, ajukan pertanyaan, lalu klik nomor halaman pada jawaban untuk melihat halaman sumbernya. Bagian yang dikutip diberi tanda.

Setiap versi menyimpan vektornya di koleksi terpisah, jadi unggah PDF sekali lagi setelah berganti versi.

Dokumentasi API ada di http://127.0.0.1:8000/docs. Lewat terminal:

```bash
curl -F "file=@data/Laporan_Keuangan_Bank_Mandiri_2025.pdf" http://127.0.0.1:8000/ingest
curl -H "Content-Type: application/json" -d "{\"pertanyaan\": \"Berapa komposisi DPK tahun 2024 dan 2025?\"}" http://127.0.0.1:8000/query
```

| Endpoint | Fungsi |
|---|---|
| `POST /ingest` | Unggah PDF, parsing multimodal, chunking, embedding, simpan. Mengunggah file yang sama menggantikan versi lama. |
| `POST /query` | Jawaban, daftar sumber (halaman PDF, nomor cetak, jenis elemen, skor, cuplikan), dan peringatan. |
| `GET /` | Antarmuka web. |
| `GET /pages/{dokumen}/{halaman}` | Gambar halaman PDF untuk penampil sumber. |
| `GET /documents`, `GET /health` | Dokumen tersimpan dan konfigurasi aktif. |

### Alur

```mermaid
flowchart LR
  PDF --> P[Parsing per halaman]
  P --> T[Teks per kolom]
  P --> B[Tabel]
  P --> G[Grafik]
  P --> D[Diagram alur dan kartu]
  G --> V[VLM, opsional]
  D --> V
  T & B & V --> C[Chunk + metadata halaman] --> DB[(ChromaDB)]
  Q[Pertanyaan] --> R[Vektor + BM25, digabung RRF] --> L[LLM] --> K[Periksa kutipan dan angka] --> J[Jawaban + sumber]
  DB --> R
```

### Keputusan desain

- **Struktur PDF dibaca dulu, VLM melengkapi.** Laporan ini menyimpan grafik sebagai objek vektor. Warna label persen dicocokkan dengan warna legenda, dan arah alur diambil dari bentuk panah. Angkanya disalin dari dokumen, bukan ditebak model. VLM menambah deskripsi dan berguna untuk gambar yang bukan vektor.
- **Pemeriksaan mandiri.** Komposisi grafik harus berjumlah 100%. Bila tidak, chunk diberi catatan.
- **Tabel dibaca dari posisi kata**, karena pendeteksi tabel bawaan menyatukan beberapa sel. Header dua tingkat digabung, misalnya `Pertumbuhan Nominal`.
- **Tabel, grafik, dan infografis tidak dipotong.** Teks dipotong per subjudul dan butir daftar.
- **Pencarian gabungan.** Vektor menangkap makna, BM25 menangkap istilah persis seperti "POJK No. 22". Hasilnya digabung dengan Reciprocal Rank Fusion.
- **Satuan ditulis di setiap sel.** Tabel laporan memakai satuan juta rupiah yang hanya disebut di judul. Model kecil sering melupakannya, jadi tiap angka disimpan sebagai "Rp… juta" atau "…%".
- **Pemeriksa jawaban.** Halaman dan angka yang tidak ada di konteks, serta satuan juta yang hilang, muncul di kolom `peringatan`.
- **Tiga versi model** lewat satu baris `VERSI` di `.env`. Model lain bisa dipakai dengan mengisi `LLM`, `VLM`, atau `EMBEDDING`.
- **Hemat kuota.** Deskripsi gambar disimpan di disk, sehingga mengunggah ulang PDF yang sama tidak memanggil VLM lagi. Versi OpenRouter dibatasi 15 permintaan LLM per menit.
- **Konteks Ollama dinaikkan ke 16.384 token.** Bawaannya 4.096 untuk GPU di bawah 24 GB, sehingga konteks bisa terpotong tanpa pesan.

### Pengujian

```bash
pytest -q
python evaluasi.py              # memakai versi di .env
python evaluasi.py --soal       # hanya 6 pertanyaan soal
```

Diukur dengan mode `offline` (embedding leksikal lokal, tanpa LLM):

| Kelompok | Halaman benar di peringkat 1 | Halaman benar di 6 teratas |
|---|---|---|
| 6 pertanyaan dari soal | 5/6 | 6/6 |
| 14 pertanyaan tambahan | 14/14 | 14/14 |

Pertanyaan alur pengaduan berada di peringkat 2. Untuk keenam pertanyaan soal, elemen yang memuat jawabannya masuk tiga teratas, dan seluruh fakta jawabannya terbaca saat parsing.

Versi `ollama` dicoba langsung di laptop dengan `qwen3-vl:4b-instruct` dan `bge-m3`. Keenam jawaban soal diperiksa manual terhadap PDF: angka, satuan, tahun, dan halamannya benar. Satu jawaban, tentang saluran pengaduan, kadang menambahkan saluran whistleblowing yang bukan bagiannya. Tiga pertanyaan di luar dokumen dijawab "tidak ditemukan". Waktu jawab sekitar 2 detik.

### Batasan

- Angka pada tabel mengukur pencarian, bukan mutu kalimat LLM. Versi `gemini` dan `openrouter` baru diuji dengan server tiruan, belum dengan model asli.
- Mode `offline` hanya menampilkan kutipan. Mode ini tidak menyimpulkan, misalnya bahwa pukul 21.00 berada di luar jam penagihan.
- Pembaca grafik dibuat untuk grafik lingkaran dengan legenda warna. Grafik batang atau garis mengandalkan VLM dan belum diuji.
- Halaman hasil pindai memakai OCR teks saja.
- OpenRouter gratis dibatasi 50 permintaan per hari. Unggah pertama memakai 8 permintaan gambar.
- Belum ada autentikasi. Jangan dibuka ke internet tanpa pengaman.

## B. Slide ke HTML

### Menjalankan

```bash
cd slide2html
pip install -r requirements.txt
python slide2html.py input output          # satu gambar atau satu folder
```

Tiap gambar menghasilkan `.html` (satu file, bisa dibuka tanpa internet), `.json` (teks, kotak, gaya), dan `_latar.png`. Penjelasan bertahap ada di `Slide_ke_HTML.ipynb`.

Di halaman HTML, klik teks untuk mengubah isinya. Ukuran, tebal, dan warna teks yang dipilih diatur lewat bilah atas. **Gambar asli** membandingkan dengan sumbernya, **Kotak teks** menampilkan batas teks, **Urungkan** membatalkan perubahan, dan **Simpan HTML** mengunduh hasilnya.

### Cara kerja

1. **Deteksi** dengan RapidOCR. Spasi yang hilang dipulihkan dengan Tesseract. Baris yang ragu dibaca ulang, lalu dipilih bacaan yang bentuknya paling mirip gambar.
2. **Gaya**: warna dari inti goresan huruf; jenis huruf dari kemiripan bentuk dengan delapan font; ukuran dari tinggi dan lebar tinta; tebal (400, 500, 700) dari luas goresan. Teks yang tidak mirip font mana pun dianggap logo dan dibiarkan di gambar.
3. **Latar**: hanya piksel huruf yang dihapus. Latar rata atau bergradasi diisi bidang warna, latar bertekstur memakai inpainting.
4. **HTML**: tiap baris menjadi `<span contenteditable>` dengan `left`, `top`, `width`, dan `height` dari kotak teks.

### Akurasi

**Lima sampel slide dari SEAL** (`input/sampel_seal_01.jpg` sampai `05.jpg`, dikecilkan ke lebar 1920 px). Dibandingkan dengan transkripsi manual, seluruh 61 baris terdeteksi dan 2 dari 1.025 karakter salah: koma pada "IT," terbaca titik, dan koma setelah "teknologi" hilang. Semua logo tetap utuh. Posisi dan gaya dibandingkan secara visual, karena nilai aslinya tidak diketahui.

**Lima slide buatan dengan jawaban yang diketahui pasti** (`python evaluasi.py`). Posisi diukur dari HTML yang sudah dirender di browser.

| Slide 1280 x 720 | Terdeteksi | Salah huruf (CER) | Geser median | Galat ukuran | Beda warna RGB |
|---|---|---|---|---|---|
| Latar putih, kartu | 11/11 | 0,0% | 1,0 px | 0,8% | 0,0 |
| Gradasi gelap | 6/6 | 0,0% | 0,75 px | 0,3% | 1,7 |
| Latar bertekstur | 3/3 | 0,0% | 0,0 px | 0,6% | 10,8 |
| Tabel, JPEG | 20/21 | 2,07% | 1,12 px | 0,4% | 4,2 |
| Huruf serif, JPEG | 6/6 | 0,0% | 0,5 px | 1,0% | 10,2 |

Kedua kelompok slide juga dipakai saat menyetel program, jadi hasil pada slide baru bisa lebih rendah.

### Batasan

- Teks satu atau dua huruf kadang tidak terdeteksi, contohnya "5 V" pada slide tabel. Teks itu tetap terlihat di latar.
- Logo, teks miring, teks tegak, dan teks di bawah 8 piksel dibiarkan di gambar.
- Warna atau tebal yang berbeda dalam satu baris disamakan, contohnya "Lokasi:" pada sampel 5.
- Jenis huruf dipilih dari delapan keluarga. Font lain diganti dengan yang paling mirip.
- Tanpa Tesseract program tetap jalan, tetapi sebagian spasi antarkata bisa hilang.

## Lisensi font

Roboto (Apache 2.0). Open Sans, Montserrat, Poppins, Inter, Lexend, Liberation Sans, dan Liberation Serif (SIL OFL 1.1). File di `slide2html/fonts` adalah subset huruf Latin.
