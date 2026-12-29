"""Konfigurasi dari .env. Cukup ganti VERSI; LLM, VLM, dan EMBEDDING hanya untuk menimpa bawaannya."""
from pathlib import Path

from dotenv import load_dotenv
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()          # agar kunci API di .env juga terbaca oleh pustaka penyedia

# versi: (llm yang juga bisa membaca gambar, embedding)
VERSI = {
    "gemini": ("google:gemini-3.6-flash", "google:gemini-embedding-001"),
    "openrouter": ("openrouter:nvidia/nemotron-3.5-super-vl:free", "openrouter:nvidia/nemotron-3-embed-1b:free"),
    "ollama": ("ollama:qwen3-vl:8b-instruct", "ollama:bge-m3"),
    "offline": ("offline", "offline"),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    versi: str = "offline"
    llm: str = ""            # format "penyedia:model"
    vlm: str = ""            # kosong = sama dengan llm; "off" = tanpa VLM
    embedding: str = ""

    google_api_key: str = ""
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_cadangan: str = "google/gemma-4-31b-it:free"   # dipakai bila model utama penuh; "off" = tanpa cadangan
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_num_ctx: int = 16384                               # bawaan Ollama 4096, terlalu kecil untuk 6 chunk

    chroma_dir: Path = Path("storage/chroma")
    cache_vlm: Path = Path("storage/vlm")
    pdf_dir: Path = Path("storage/pdf")       # salinan PDF untuk menampilkan halaman sumber
    chunk_size: int = 1800
    chunk_overlap: int = 200
    top_k: int = 6
    kandidat: int = 20       # kandidat per retriever sebelum digabung
    maks_mb: int = 50

    @model_validator(mode="after")
    def isi_bawaan(self):
        if self.versi not in VERSI:
            raise ValueError(f"VERSI harus salah satu dari: {', '.join(VERSI)}")
        llm, emb = VERSI[self.versi]
        self.llm = self.llm or llm
        self.embedding = self.embedding or emb
        self.vlm = self.vlm or self.llm
        return self


settings = Settings()
