"""Catálogo de LLMs oferecidos na interface (arquivo llms.json na raiz do serviço).

Cada entrada diz o provedor, o nome do modelo, um rótulo para a tela, se lê imagens e,
opcionalmente, um max_tokens obrigatório. A disponibilidade é calculada na hora:
  * provedores com chave: a variável *_API_KEY precisa estar preenchida no .env;
  * Ollama: o servidor local precisa responder e o modelo precisa estar baixado.
Para acrescentar ou remover modelos, edite o llms.json; não precisa mexer no código.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache

import httpx

from app.config import PROVEDORES, RAIZ, ConfigLLM

ARQUIVO = RAIZ / "llms.json"
_cache_ollama: tuple[float, set[str] | None] = (0.0, None)


@lru_cache(maxsize=1)
def _entradas() -> tuple[dict, ...]:
    return tuple(json.loads(ARQUIVO.read_text(encoding="utf-8"))) if ARQUIVO.exists() else ()


def _modelos_ollama() -> set[str] | None:
    """Modelos baixados no Ollama (None se o servidor não responde). Guarda por 30 s."""
    global _cache_ollama
    instante, modelos = _cache_ollama
    if time.monotonic() - instante < 30:
        return modelos
    try:
        resp = httpx.get(f"{PROVEDORES['ollama'][0].rstrip('/')}/models", timeout=1.5)
        resp.raise_for_status()
        modelos = {m["id"] for m in resp.json().get("data", [])}
    except (httpx.HTTPError, ValueError):
        modelos = None
    _cache_ollama = (time.monotonic(), modelos)
    return modelos


def _disponibilidade(entrada: dict) -> tuple[bool, str | None]:
    provedor = entrada["provedor"]
    if provedor not in PROVEDORES:
        return False, f"provedor desconhecido: {provedor}"
    if provedor == "ollama":
        baixados = _modelos_ollama()
        if baixados is None:
            return False, "Ollama não está rodando"
        nome = entrada["modelo"]
        if nome not in baixados and f"{nome}:latest" not in baixados:
            return False, f"modelo não baixado (ollama pull {nome})"
        return True, None
    if not ConfigLLM(provedor, entrada["modelo"]).api_key:
        return False, f"falta {PROVEDORES[provedor][1]} no .env"
    return True, None


def listar() -> list[dict]:
    saida = []
    for e in _entradas():
        disponivel, motivo = _disponibilidade(e)
        saida.append({
            "id": f"{e['provedor']}:{e['modelo']}",
            "provedor": e["provedor"],
            "modelo": e["modelo"],
            "rotulo": e.get("rotulo", e["modelo"]),
            "visao": bool(e.get("visao")),
            "observacao": e.get("observacao"),
            "disponivel": disponivel,
            "motivo": motivo,
        })
    return saida


def max_tokens_de(provedor: str, modelo: str) -> int | None:
    for e in _entradas():
        if (e["provedor"], e["modelo"]) == (provedor, modelo):
            return e.get("max_tokens")
    return None
