"""Verificação determinística da resposta, sem IA (seção 3.1.4 do TCC).

Regras:
  1. a resposta não pode estar vazia;
  2. deve terminar com a ressalva de que não substitui o julgamento clínico;
  3. deve conter apenas parágrafos (sem negrito, títulos, listas ou tabelas);
  4. deve citar a variável de maior contribuição absoluta (SHAP) ou de maior peso
     absoluto (LIME), pelo nome técnico ou pelo título do glossário;
  5. não pode passar de LIMITE_PALAVRAS palavras, sem contar a ressalva final
     (concisão, critério de Zytek et al., 2024).

As regras não medem qualidade clínica (isso é o protocolo de avaliação); garantem
requisitos objetivos que o LLM às vezes descumpre mesmo quando instruído.
"""

from __future__ import annotations

import re

from app.config import LIMITE_PALAVRAS
from app.conhecimento import normalizar

PADROES_MARKDOWN = [
    (re.compile(r"\*\*|__"), "usa negrito (** ou __)"),
    (re.compile(r"^\s{0,3}#{1,6}\s", re.M), "usa títulos (#)"),
    (re.compile(r"^\s*([-*•+]|\d+[.)])\s+", re.M), "usa listas ou marcadores"),
    (re.compile(r"^\s*\|.*\|\s*$", re.M), "usa tabela"),
]


def nucleo_titulo(titulo: str) -> str | None:
    """'Pressão de suporte (PSV), último valor' -> 'Pressão de suporte'. O LLM costuma citar a
    variável pelo nome clínico, sem os complementos do glossário."""
    nucleo = re.split(r"[(,]", titulo, maxsplit=1)[0].strip()
    return nucleo if len(nucleo) >= 8 and nucleo != titulo else None


def _cita(texto_norm: str, termo: str) -> bool:
    termo_norm = normalizar(termo).strip()
    return bool(termo_norm) and termo_norm in texto_norm


def contar_palavras_sem_ressalva(paragrafos: list[str]) -> int:
    corpo = paragrafos[:-1] if len(paragrafos) > 1 else paragrafos
    return sum(len(re.findall(r"\w+(?:[-'’]\w+)*", p)) for p in corpo)


def verificar(
    texto: str, variavel_principal: str, nomes_alternativos: list[str], limite_palavras: int | None = None
) -> list[str]:
    problemas: list[str] = []
    if not texto or not texto.strip():
        return ["a resposta está vazia"]

    paragrafos = [p.strip() for p in re.split(r"\n\s*\n", texto.strip()) if p.strip()]
    ultimo = normalizar(paragrafos[-1]) if paragrafos else ""
    if "nao substitui" not in ultimo or "julgamento clinico" not in ultimo:
        problemas.append(
            "o último parágrafo não é a ressalva de que o texto não substitui o julgamento clínico"
        )

    limite = LIMITE_PALAVRAS if limite_palavras is None else limite_palavras
    n_palavras = contar_palavras_sem_ressalva(paragrafos)
    if limite and n_palavras > limite:
        problemas.append(
            f"o texto tem {n_palavras} palavras antes da ressalva; reduza para no máximo {limite}, "
            "mantendo só o resultado e os fatores principais"
        )

    for padrao, descricao in PADROES_MARKDOWN:
        if padrao.search(texto):
            problemas.append(f"o texto {descricao}; use apenas parágrafos de texto corrido")

    texto_norm = normalizar(texto)
    # Também aceita o nome técnico com espaços no lugar de "_" (ex.: "outras variaveis").
    candidatos = [variavel_principal, variavel_principal.replace("_", " "), *nomes_alternativos]
    if not any(_cita(texto_norm, n) for n in candidatos):
        problemas.append(
            f"o texto não cita a variável de maior impacto absoluto ({variavel_principal})"
        )
    return problemas
