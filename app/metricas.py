"""Métricas do protocolo de avaliação (Quadro 3 do TCC).

* Funções genéricas: Jaccard, tau de Kendall, entropia entre gerações, erro absoluto.
* avaliar_extracao(): compara o JSON extraído da imagem com o JSON real do gráfico, o que
  mede automaticamente a perda de fidelidade da leitura visual (objetivo específico f).
"""

from __future__ import annotations

import math
from collections import Counter

from scipy.stats import kendalltau

from app.conhecimento import normalizar
from app.contrato import DadosGrafico, ModeloInfo
from app.referencia import NOME_OUTRAS, construir_referencia


def jaccard(a, b) -> float | None:
    a, b = set(a), set(b)
    if not a and not b:
        return None
    return len(a & b) / len(a | b)


def kendall(ordem_referencia: list[str], ordem_obtida: list[str]) -> float | None:
    """Tau de Kendall entre as posições das variáveis presentes nas duas ordens."""
    comuns = [v for v in ordem_referencia if v in ordem_obtida]
    if len(comuns) < 2:
        return None
    tau = kendalltau(
        [ordem_referencia.index(v) for v in comuns], [ordem_obtida.index(v) for v in comuns]
    ).statistic
    return None if math.isnan(tau) else float(tau)


def entropia(respostas: list) -> float:
    """Entropia de Shannon (bits) da distribuição de respostas entre gerações repetidas.

    0 = todas as gerações deram a mesma resposta. Use, por exemplo, a variável apontada
    como principal em cada uma das 5 execuções do mesmo caso, ou o conjunto (frozenset)
    das três variáveis citadas (consistência, à maneira de Lee et al., 2025).
    """
    if not respostas:
        return 0.0
    total = len(respostas)
    return -sum((n / total) * math.log2(n / total) for n in Counter(respostas).values())


def _erro(a, b) -> float | None:
    return None if a is None or b is None else abs(float(a) - float(b))


def avaliar_extracao(extraido: DadosGrafico, real: DadosGrafico, modelo: ModeloInfo) -> dict:
    def chave(v: str) -> str:
        return normalizar(v).replace(" ", "")

    real_map = {chave(c.variavel): c for c in real.contribuicoes if c.variavel != NOME_OUTRAS}
    ext_map = {chave(c.variavel): c for c in extraido.contribuicoes if c.variavel != NOME_OUTRAS}
    comuns = [k for k in ext_map if k in real_map]

    erros = [abs(ext_map[k].contribuicao - real_map[k].contribuicao) for k in comuns]
    sinais_ok = [
        (ext_map[k].contribuicao > 0) == (real_map[k].contribuicao > 0) for k in comuns
    ]
    inventadas = [ext_map[k].variavel for k in ext_map if k not in real_map]

    ref_real = construir_referencia(real, modelo)
    ref_ext = construir_referencia(extraido, modelo) if extraido.contribuicoes else None
    norm = lambda lista: [chave(v) for v in lista]  # noqa: E731

    resultado = {
        "variaveis_extraidas": len(ext_map),
        "variaveis_encontradas_no_gabarito": len(comuns),
        "variaveis_inexistentes_no_gabarito": inventadas,
        "erro_absoluto_medio_contribuicao": sum(erros) / len(erros) if erros else None,
        "erro_absoluto_maximo_contribuicao": max(erros) if erros else None,
        "proporcao_sinal_correto": sum(sinais_ok) / len(sinais_ok) if sinais_ok else None,
        "erro_valor_base": _erro(extraido.valor_base, real.valor_base),
        "erro_valor_previsto": _erro(extraido.valor_previsto, real.valor_previsto),
        "erro_probabilidade": _erro(extraido.probabilidade, real.probabilidade),
    }
    if ref_ext:
        resultado.update(
            variavel_principal_correta=chave(ref_ext["variavel_principal"]) == chave(ref_real["variavel_principal"]),
            kendall_tau_ordem=kendall(norm(ref_real["ordem_importancia"]), norm(ref_ext["ordem_importancia"])),
        )
        if "aumentam_saida" in ref_real and "aumentam_saida" in ref_ext:
            resultado.update(
                jaccard_top3_aumentam_saida=jaccard(norm(ref_ext["aumentam_saida"]), norm(ref_real["aumentam_saida"])),
                jaccard_top3_reduzem_saida=jaccard(norm(ref_ext["reduzem_saida"]), norm(ref_real["reduzem_saida"])),
            )
    # Beeswarm: sentido lido pelas cores e faixa de valores SHAP de cada variável.
    com_sentido = [k for k in comuns if real_map[k].sentido]
    if com_sentido:
        faixa = [
            abs(getattr(ext_map[k], lado) - getattr(real_map[k], lado))
            for k in comuns for lado in ("minimo", "maximo")
            if getattr(ext_map[k], lado) is not None and getattr(real_map[k], lado) is not None
        ]
        resultado.update(
            proporcao_sentido_correto=sum(ext_map[k].sentido == real_map[k].sentido for k in com_sentido) / len(com_sentido),
            erro_absoluto_medio_faixa=sum(faixa) / len(faixa) if faixa else None,
        )
        # No beeswarm todas as importâncias são positivas: o "sinal" não informa nada.
        resultado.pop("proporcao_sinal_correto")
    return resultado
