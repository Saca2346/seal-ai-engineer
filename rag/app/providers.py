"""Pabrik LLM, VLM, dan embedding. Penyedia dipilih lewat .env tanpa mengubah kode."""
import base64
import hashlib
import math
import re
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage

from .config import settings


def wajib(nilai: str, nama: str) -> str:
    if not nilai:
        raise ValueError(f"{nama} belum diisi di file .env")
    return nilai


def buat_chat(spec: str):
    if spec in ("", "off", "offline"):
        return None
    penyedia, model = spec.split(":", 1)
    if penyedia == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, google_api_key=wajib(settings.google_api_key, "GOOGLE_API_KEY"), max_retries=3)
    if penyedia == "openrouter":
        from langchain_openai import ChatOpenAI
        tambahan = {"reasoning": {"enabled": False}}
        if model.endswith(":free") and settings.openrouter_cadangan not in ("", "off", model):
            tambahan["models"] = [model, settings.openrouter_cadangan]
        return ChatOpenAI(model=model, base_url=settings.openrouter_base_url, api_key=wajib(settings.openrouter_api_key, "OPENROUTER_API_KEY"),
                          temperature=0, max_retries=4, timeout=120, extra_body=tambahan, rate_limiter=_pembatas() if model.endswith(":free") else None)
    if penyedia == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, base_url=settings.ollama_base_url, temperature=0, num_ctx=settings.ollama_num_ctx)
    if penyedia == "openai":       # juga untuk layanan lain yang memakai protokol OpenAI lewat OPENAI_BASE_URL
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=0, max_retries=3)
    raise ValueError(f"Penyedia tidak dikenal: {penyedia}")


@lru_cache(1)
def _pembatas():
    """Model gratis OpenRouter dibatasi 20 permintaan per menit. LLM dan VLM berbagi jatah yang sama."""
    from langchain_core.rate_limiters import InMemoryRateLimiter
    return InMemoryRateLimiter(requests_per_second=0.25, max_bucket_size=3)


def buat_llm():
    return buat_chat(settings.llm)


def buat_vlm():
    return buat_chat(settings.vlm)


def buat_embedding() -> Embeddings:
    if settings.embedding == "offline":
        return HashingEmbeddings()
    penyedia, model = settings.embedding.split(":", 1)
    if penyedia == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model=model, google_api_key=wajib(settings.google_api_key, "GOOGLE_API_KEY"))
    if penyedia == "openrouter":
        from langchain_openai import OpenAIEmbeddings
        # check_embedding_ctx_length=False: kirim teks biasa, bukan nomor token milik OpenAI
        return OpenAIEmbeddings(model=model, base_url=settings.openrouter_base_url, api_key=wajib(settings.openrouter_api_key, "OPENROUTER_API_KEY"),
                                check_embedding_ctx_length=False, max_retries=4)
    if penyedia == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=model, base_url=settings.ollama_base_url)
    if penyedia == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=model)
    raise ValueError(f"Penyedia tidak dikenal: {penyedia}")


STOP = set("""yang di ke dari dan atau untuk pada dengan adalah apa saja apakah bagaimana berapa
sebutkan jika bila ini itu dalam oleh menurut boleh dapat bisa akan telah sebagai secara para
tersebut antara lain serta juga tidak the of bank mandiri terdapat menggunakan dilakukan juta""".split())


def token(teks: str) -> list[str]:
    """Token kata dengan pemotongan imbuhan ringan agar 'penagihan' cocok dengan 'menagih'."""
    hasil = []
    for t in re.findall(r"[a-z]+|\d+(?:[.,]\d+)*", teks.lower()):
        if t in STOP or (t.isalpha() and len(t) < 3):
            continue
        hasil.append(akar(t) if t.isalpha() else t)
    return hasil


def akar(t: str) -> str:
    for a in ("nya", "kan", "an", "i"):
        if t.endswith(a) and len(t) - len(a) >= 4:
            t = t[: -len(a)]
            break
    for a, ganti in (("meng", ""), ("peng", ""), ("meny", "s"), ("peny", "s"), ("mem", ""), ("pem", ""),
                     ("men", "t"), ("pen", "t"), ("ber", ""), ("per", ""), ("pel", "l"), ("ter", ""), ("di", ""), ("me", ""), ("pe", "")):
        if t.startswith(a) and len(t) - len(a) >= 3:
            sisa = t[len(a):]
            return sisa if (ganti and sisa[0] not in "aiueo") else ganti + sisa
    return t


class HashingEmbeddings(Embeddings):
    """Embedding leksikal lokal (kata + trigram huruf, feature hashing). Dipakai untuk tes
    dan demo tanpa API. Tidak memahami sinonim, jadi bukan pengganti model embedding."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _embed(self, teks: str) -> list[float]:
        v = [0.0] * self.dim
        for t in token(teks):
            fitur = [(t, 1.0)] + [(f"#{t[i:i+3]}", 0.25) for i in range(len(t) - 2)]
            for f, w in fitur:
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
                v[h % self.dim] += w if (h >> 40) & 1 else -w
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


PROMPT_GAMBAR = """Gambar ini potongan halaman laporan tahunan bank. Jelaskan isinya dalam Bahasa Indonesia agar bisa dicari.
- Grafik: tulis judul, lalu setiap kategori, periode, dan nilainya. Cocokkan warna dengan legenda.
- Diagram alur: tulis langkah berurutan sesuai arah panah.
- Kumpulan kartu: tulis setiap item beserta detailnya.
Tulis hanya yang terlihat. Jangan menebak angka.
Hasil pembacaan struktur PDF untuk pembanding:
{struktur}"""


def deskripsikan_gambar(vlm, png: bytes, struktur: str) -> str:
    """Hasil disimpan di disk, jadi mengunggah ulang PDF yang sama tidak menghabiskan kuota."""
    kunci = hashlib.sha256(png + settings.vlm.encode() + PROMPT_GAMBAR.encode() + struktur.encode()).hexdigest()[:32]
    berkas = settings.cache_vlm / f"{kunci}.txt"
    if berkas.exists():
        return berkas.read_text(encoding="utf-8")
    teks = teks_pesan(vlm.invoke([pesan_gambar(png, PROMPT_GAMBAR.format(struktur=struktur or "(tidak ada)"))]))
    if teks:
        berkas.parent.mkdir(parents=True, exist_ok=True)
        berkas.write_text(teks, encoding="utf-8")
    return teks


def pesan_gambar(png: bytes, teks: str) -> HumanMessage:
    return HumanMessage(content=[
        {"type": "text", "text": teks},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
    ])


def teks_pesan(m) -> str:
    isi = m.content if isinstance(m.content, str) else "".join(b if isinstance(b, str) else b.get("text", "") for b in m.content)
    return re.sub(r"<think>.*?</think>", "", isi, flags=re.S).strip()      # sebagian model menyertakan teks penalaran
