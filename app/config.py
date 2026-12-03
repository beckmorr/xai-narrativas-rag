"""Configuração do serviço, lida de variáveis de ambiente (arquivo .env).

Os provedores de LLM são acessados pela API compatível com a da OpenAI
(POST {base_url}/chat/completions), que Groq, OpenAI, OpenRouter, Google Gemini e
Ollama oferecem; o Claude (Anthropic) usa o SDK oficial da Anthropic. Trocar de
provedor é só trocar a configuração, sem mexer no código.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

DIR_CONHECIMENTO = Path(os.getenv("DIR_CONHECIMENTO", RAIZ / "conhecimento"))

# Provedores conhecidos: nome -> (URL base, variável de ambiente com a chave).
PROVEDORES = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "ollama": (os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), None),
    # Claude não usa o formato da OpenAI: é chamado pelo SDK oficial da Anthropic (llm.py).
    "anthropic": ("https://api.anthropic.com", "ANTHROPIC_API_KEY"),
    # Qualquer outro servidor compatível (LM Studio, vLLM, etc.).
    "custom": (os.getenv("CUSTOM_BASE_URL", ""), "CUSTOM_API_KEY"),
}


@dataclass(frozen=True)
class ConfigLLM:
    provedor: str
    modelo: str
    # Limite de tokens de saída. Planos gratuitos às vezes exigem (ex.: Groq/qwen: 1000 por minuto).
    max_tokens: int | None = None

    @property
    def base_url(self) -> str:
        if self.provedor not in PROVEDORES:
            raise ValueError(f"Provedor de LLM desconhecido: {self.provedor!r}")
        return PROVEDORES[self.provedor][0].rstrip("/")

    @property
    def api_key(self) -> str | None:
        var = PROVEDORES[self.provedor][1]
        return os.getenv(var) if var else None

    @property
    def rotulo(self) -> str:
        return f"{self.provedor}:{self.modelo}"


def llm_texto_padrao() -> ConfigLLM:
    return ConfigLLM(
        os.getenv("LLM_PROVEDOR", "groq"),
        os.getenv("LLM_MODELO", "openai/gpt-oss-120b"),
        _int_ou_none("LLM_MAX_TOKENS"),
    )


def llm_visao_padrao() -> ConfigLLM | None:
    modelo = os.getenv("LLM_MODELO_VISAO", "").strip()
    if not modelo:
        return None
    return ConfigLLM(
        os.getenv("LLM_PROVEDOR_VISAO", os.getenv("LLM_PROVEDOR", "groq")),
        modelo,
        _int_ou_none("LLM_MAX_TOKENS_VISAO"),
    )


def _int_ou_none(var: str) -> int | None:
    valor = os.getenv(var, "").strip()
    return int(valor) if valor else None


TEMPERATURA = float(os.getenv("LLM_TEMPERATURA", "0.2"))
TIMEOUT_LLM = float(os.getenv("LLM_TIMEOUT", "120"))

# Quantas vezes o grafo volta à montagem do prompt quando a verificação reprova o texto
# (seção 3.1.4 do TCC: limite inicial de duas tentativas).
MAX_RETENTATIVAS = int(os.getenv("MAX_RETENTATIVAS", "2"))

# Tamanho máximo da explicação, em palavras, sem contar a ressalva final. Textos maiores são
# reprovados na verificação e reescritos. Lukassen et al. (2026a) limitam as narrativas a 200
# palavras; aqui o limite é menor porque o texto acompanha o gráfico, que o leitor já está vendo.
LIMITE_PALAVRAS = int(os.getenv("LIMITE_PALAVRAS", "130"))

# Quantos documentos gerais a busca por similaridade TF-IDF acrescenta (TCC: inicialmente, dois).
TOP_K_SIMILARIDADE = int(os.getenv("TOP_K_SIMILARIDADE", "2"))

# Quantas variáveis o gráfico mostra individualmente; as demais são somadas em uma linha
# "outras N variáveis", como faz o shap.plots.waterfall com max_display=10.
MAX_VARIAVEIS_GRAFICO = int(os.getenv("MAX_VARIAVEIS_GRAFICO", "10"))

# Pipeline imagem: a imagem vai para a etapa de extração (imagem -> JSON). Por padrão a geração
# recebe só o JSON extraído, de modo que as duas vias diferem apenas na ORIGEM dos números
# (exatos x lidos da imagem). Com true, a geração também recebe a imagem para conferência
# (prompt bem maior: não cabe no limite gratuito da Groq).
REENVIAR_IMAGEM_NA_GERACAO = os.getenv("REENVIAR_IMAGEM_NA_GERACAO", "false").lower() == "true"

ORIGENS_CORS = [o.strip() for o in os.getenv("NARRATIVE_ALLOWED_ORIGINS", "*").split(",") if o.strip()]
