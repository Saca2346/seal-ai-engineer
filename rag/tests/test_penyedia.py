"""Uji format permintaan ke OpenRouter dan Ollama memakai server tiruan lokal. Tidak menilai mutu model."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import cek_koneksi
from app import providers
from app.config import VERSI, Settings, settings


class Tiruan(BaseHTTPRequestHandler):
    log = []

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.log.append((self.path, b, self.headers.get("Authorization")))
        vektor = lambda t: [1.0, 0.0, 0.1] if "kue" not in t else [0.0, 1.0, 0.0]
        gambar = "7394" if "image" in json.dumps(b)[:4000] else "Surabaya"
        r = {
            "/v1/chat/completions": lambda: {"id": "1", "object": "chat.completion", "created": 1, "model": "m", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": f"<think>hm</think>{gambar}"}}]},
            "/v1/embeddings": lambda: {"object": "list", "model": "m", "data": [{"object": "embedding", "index": i, "embedding": vektor(t)} for i, t in enumerate(b["input"])], "usage": {"prompt_tokens": 1, "total_tokens": 1}},
            "/api/chat": lambda: {"model": "m", "created_at": "2026-01-01T00:00:00Z", "message": {"role": "assistant", "content": gambar}, "done": True, "done_reason": "stop"},
            "/api/embed": lambda: {"model": "m", "embeddings": [vektor(t) for t in b["input"]]},
        }[self.path]()
        d = json.dumps(r).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(d)))
        self.end_headers()
        self.wfile.write(d)

    def log_message(self, *a):
        pass


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    Tiruan.log.clear()
    s = HTTPServer(("127.0.0.1", 0), Tiruan)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def pakai(monkeypatch, versi, **lain):
    llm, emb = VERSI[versi]
    for k, v in dict(versi=versi, llm=llm, vlm=llm, embedding=emb, **lain).items():
        monkeypatch.setattr(settings, k, v)


def jalankan_cek():
    return [f()[0] for f in (cek_koneksi.teks, cek_koneksi.gambar, cek_koneksi.embedding)]


def test_openrouter(server, monkeypatch):
    pakai(monkeypatch, "openrouter", openrouter_api_key="kunci-uji", openrouter_base_url=server + "/v1")
    assert jalankan_cek() == [True, True, True]
    chat = [b for p, b, _ in Tiruan.log if p.endswith("completions")]
    assert chat[0]["models"] == ["nvidia/nemotron-3.5-super-vl:free", "google/gemma-4-31b-it:free"]
    assert chat[0]["reasoning"] == {"enabled": False}
    emb = next(b for p, b, _ in Tiruan.log if p.endswith("embeddings"))
    assert all(isinstance(t, str) for t in emb["input"]), "embedding harus dikirim sebagai teks, bukan token"
    assert all(a == "Bearer kunci-uji" for *_, a in Tiruan.log)


def test_ollama(server, monkeypatch):
    pakai(monkeypatch, "ollama", ollama_base_url=server)
    assert jalankan_cek() == [True, True, True]
    chat = [b for p, b, _ in Tiruan.log if p == "/api/chat"]
    assert chat[0]["model"] == "qwen3-vl:8b-instruct"
    assert chat[0]["options"]["num_ctx"] == 16384
    assert chat[1]["messages"][0]["images"], "gambar harus terkirim"


def test_kunci_kosong_memberi_pesan_jelas(monkeypatch):
    pakai(monkeypatch, "openrouter", openrouter_api_key="")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY belum diisi"):
        providers.buat_llm()


def test_versi_dan_timpaan(monkeypatch):
    for k in ("LLM", "VLM", "EMBEDDING"):
        monkeypatch.delenv(k, raising=False)
    s = Settings(_env_file=None, versi="ollama", llm="ollama:qwen3-vl:4b-instruct")
    assert (s.llm, s.vlm, s.embedding) == ("ollama:qwen3-vl:4b-instruct", "ollama:qwen3-vl:4b-instruct", "ollama:bge-m3")
    with pytest.raises(ValueError):
        Settings(_env_file=None, versi="salah")


def test_cache_vlm_tidak_memanggil_ulang(tmp_path, monkeypatch):
    from langchain_core.language_models import FakeListChatModel
    monkeypatch.setattr(settings, "cache_vlm", tmp_path)
    vlm = FakeListChatModel(responses=["pertama", "kedua"])
    assert providers.deskripsikan_gambar(vlm, b"x", "") == providers.deskripsikan_gambar(vlm, b"x", "") == "pertama"
