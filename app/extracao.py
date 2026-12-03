"""Extração: imagem do gráfico -> JSON no mesmo formato do contrato (objetivo específico f).

Um LLM multimodal lê a imagem e devolve os valores. O resultado passa pela mesma
validação (pydantic) que o JSON recebido no pipeline principal, de modo que o restante do
fluxo trata as duas vias da mesma forma.
"""

from __future__ import annotations

import json
import re

from pydantic import ValidationError

from app.config import ConfigLLM
from app.contrato import DadosGrafico, ModeloInfo, TipoGrafico
from app.llm import gerar
from app.prompts import prompt_extracao


class ErroExtracao(RuntimeError):
    pass


def _primeiro_json(texto: str) -> dict:
    """Tira cercas ```json e texto em volta e lê o primeiro objeto JSON da resposta."""
    texto = re.sub(r"```(?:json)?", "", texto)
    inicio = texto.find("{")
    if inicio < 0:
        raise ValueError("a resposta não contém JSON")
    objeto, _ = json.JSONDecoder().raw_decode(texto[inicio:])
    return objeto


def _limpar(bruto: dict, tipo_grafico: TipoGrafico) -> dict:
    bruto["metodo"] = "lime" if tipo_grafico == "lime" else "shap"
    contribs = []
    for c in bruto.get("contribuicoes") or []:
        if not isinstance(c, dict) or c.get("contribuicao") is None or not c.get("variavel"):
            continue  # linha ilegível: fica de fora, e a métrica de cobertura vai registrar
        try:
            c["contribuicao"] = float(c["contribuicao"])
        except (TypeError, ValueError):
            continue
        contribs.append(c)
    bruto["contribuicoes"] = contribs
    prob = bruto.get("probabilidade")
    if isinstance(prob, (int, float)) and prob > 1:  # o LLM às vezes devolve 37 em vez de 0.37
        bruto["probabilidade"] = prob / 100
    return bruto


def extrair_da_imagem(
    config: ConfigLLM, imagem_base64: str, tipo_grafico: TipoGrafico, modelo: ModeloInfo
) -> tuple[DadosGrafico, str]:
    """Devolve (dados extraídos, resposta bruta do LLM). Tenta duas vezes se o JSON vier quebrado."""
    prompt = prompt_extracao(tipo_grafico, modelo)
    erro = ""
    for _ in range(2):
        resposta = gerar(config, prompt + erro, imagem_base64)
        try:
            dados = DadosGrafico.model_validate(_limpar(_primeiro_json(resposta), tipo_grafico))
            return dados, resposta
        except (ValueError, ValidationError) as exc:
            erro = (
                "\n\nSua resposta anterior não pôde ser lida como JSON válido "
                f"({str(exc)[:200]}). Responda somente com o JSON no formato pedido."
            )
    raise ErroExtracao(f"O LLM não devolveu um JSON válido ao ler a imagem. Última resposta: {resposta[:300]}")
