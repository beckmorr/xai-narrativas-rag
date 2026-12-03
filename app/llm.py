"""Cliente único para LLMs de texto e multimodais (API compatível com a da OpenAI).

Mensagem só de texto:
    {"role": "user", "content": "<prompt>"}
Mensagem multimodal (texto + imagem), formato aceito por OpenAI, Groq, OpenRouter,
Gemini e Ollama:
    {"role": "user", "content": [
        {"type": "text", "text": "<prompt>"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<...>"}}
    ]}
"""

from __future__ import annotations

import re
import time

import httpx

from app.config import TEMPERATURA, TIMEOUT_LLM, ConfigLLM


class ErroLLM(RuntimeError):
    pass


def _mime(imagem_base64: str) -> str:
    if imagem_base64.startswith("/9j/"):
        return "image/jpeg"
    if imagem_base64.startswith("UklGR"):
        return "image/webp"
    return "image/png"


def _espera_sugerida(resp: httpx.Response) -> float:
    """Segundos de espera indicados no cabeçalho Retry-After ou na mensagem de erro."""
    try:
        return float(resp.headers.get("retry-after", "")) + 1
    except ValueError:
        pass
    achado = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", resp.text)
    if achado:
        return int(achado.group(1) or 0) * 60 + float(achado.group(2)) + 1
    return 20.0


def limpar_base64(imagem: str) -> str:
    """Aceita tanto 'iVBOR...' quanto 'data:image/png;base64,iVBOR...'."""
    return imagem.split(",", 1)[1] if imagem.startswith("data:") else imagem


def gerar(config: ConfigLLM, prompt: str, imagem_base64: str | None = None) -> str:
    if config.provedor == "anthropic":
        return _gerar_anthropic(config, prompt, imagem_base64)
    if imagem_base64:
        b64 = limpar_base64(imagem_base64)
        conteudo: str | list = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{_mime(b64)};base64,{b64}"}},
        ]
    else:
        conteudo = prompt

    corpo = {
        "model": config.modelo,
        "messages": [{"role": "user", "content": conteudo}],
        "temperature": TEMPERATURA,
    }
    if config.max_tokens:
        corpo["max_tokens"] = config.max_tokens
    cabecalhos = {"Content-Type": "application/json"}
    if config.api_key:
        cabecalhos["Authorization"] = f"Bearer {config.api_key}"
    elif config.provedor != "ollama":
        raise ErroLLM(
            f"Falta a chave de API do provedor '{config.provedor}' no arquivo .env "
            "(veja o tutorial de configuração de LLMs)."
        )

    url = f"{config.base_url}/chat/completions"
    ultimo_erro = ""
    for tentativa in range(3):
        try:
            resp = httpx.post(url, json=corpo, headers=cabecalhos, timeout=TIMEOUT_LLM)
        except httpx.HTTPError as exc:
            ultimo_erro = f"falha de conexão com {url}: {exc}"
        else:
            if resp.status_code == 200:
                dados = resp.json()
                texto = (dados.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                return texto.strip()
            ultimo_erro = f"HTTP {resp.status_code}: {resp.text[:500]}"
            # 429 (limite de requisições) e 5xx valem uma nova tentativa; o resto não.
            if resp.status_code != 429 and resp.status_code < 500:
                break
            if resp.status_code == 429 and tentativa < 2:
                # Planos gratuitos limitam tokens por minuto; o provedor diz quanto esperar.
                time.sleep(min(_espera_sugerida(resp), 65))
                continue
        time.sleep(2 * (tentativa + 1))
    raise ErroLLM(f"Erro ao chamar {config.rotulo}: {ultimo_erro}")


# Modelos Claude que aceitam o fallback automático do servidor quando um classificador de
# segurança recusa o pedido (fallbacks="default"). Claude Haiku 5.5 não tem fallback.
_CLAUDE_COM_FALLBACK = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5", "claude-fable-5-1"}


def _gerar_anthropic(config: ConfigLLM, prompt: str, imagem_base64: str | None) -> str:
    """Claude pela API Messages da Anthropic (SDK oficial). Diferenças em relação à OpenAI:
    a imagem é um bloco {"type": "image", "source": {...}}; max_tokens é obrigatório; não se
    envia temperature (os modelos atuais a recusam); a resposta tem blocos de raciocínio
    (thinking) além do texto, e só os blocos "text" interessam aqui."""
    import anthropic

    if not config.api_key:
        raise ErroLLM("Falta ANTHROPIC_API_KEY no arquivo .env (veja o tutorial de configuração de LLMs).")

    if imagem_base64:
        b64 = limpar_base64(imagem_base64)
        conteudo: str | list = [
            {"type": "image", "source": {"type": "base64", "media_type": _mime(b64), "data": b64}},
            {"type": "text", "text": prompt},
        ]
    else:
        conteudo = prompt

    cliente = anthropic.Anthropic(api_key=config.api_key, timeout=TIMEOUT_LLM, max_retries=3)
    pedido = {
        "model": config.modelo,
        "max_tokens": config.max_tokens or 16000,
        "messages": [{"role": "user", "content": conteudo}],
    }
    try:
        if config.modelo in _CLAUDE_COM_FALLBACK:
            resposta = cliente.beta.messages.create(
                **pedido, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
            )
        else:
            resposta = cliente.messages.create(**pedido)
    except anthropic.AuthenticationError as exc:
        raise ErroLLM("Chave ANTHROPIC_API_KEY inválida.") from exc
    except anthropic.NotFoundError as exc:
        raise ErroLLM(f"Modelo Claude não encontrado: {config.modelo}") from exc
    except anthropic.APIStatusError as exc:
        raise ErroLLM(f"Erro ao chamar {config.rotulo}: HTTP {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise ErroLLM(f"Falha de conexão com a API da Anthropic: {exc}") from exc

    if resposta.stop_reason == "refusal":
        categoria = getattr(resposta.stop_details, "category", None) if resposta.stop_details else None
        raise ErroLLM(f"{config.rotulo} recusou o pedido (categoria: {categoria}).")
    texto = "".join(b.text for b in resposta.content if b.type == "text")
    if resposta.stop_reason == "max_tokens":
        raise ErroLLM(f"{config.rotulo} atingiu max_tokens antes de terminar; aumente o limite.")
    return texto.strip()


def listar_modelos(config: ConfigLLM) -> list[str]:
    if config.provedor == "anthropic":
        import anthropic

        return sorted(m.id for m in anthropic.Anthropic(api_key=config.api_key).models.list())
    cabecalhos = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    resp = httpx.get(f"{config.base_url}/models", headers=cabecalhos, timeout=30)
    resp.raise_for_status()
    return sorted(m["id"] for m in resp.json().get("data", []))
