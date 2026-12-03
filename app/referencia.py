"""Leitura determinística do gráfico a partir dos números (seção 3.2.2 do TCC).

A mesma função serve para três coisas:
  * montar a referência (gabarito) de cada caso de teste, sem depender de avaliador;
  * resumir o gráfico como ele é exibido (top N variáveis + "outras N variáveis");
  * descobrir a variável de maior impacto absoluto, usada pela verificação.
"""

from __future__ import annotations

from app.contrato import Contribuicao, DadosGrafico, ModeloInfo

NOME_OUTRAS = "outras_variaveis"


def ordenar_por_impacto(contribuicoes: list[Contribuicao]) -> list[Contribuicao]:
    return sorted(contribuicoes, key=lambda c: abs(c.contribuicao), reverse=True)


def resumir_como_no_grafico(dados: DadosGrafico, max_variaveis: int) -> list[Contribuicao]:
    """Reproduz o que o gráfico mostra: as (max-1) variáveis de maior |contribuição| e uma
    linha com a soma das demais (é o que o shap.plots.waterfall faz com max_display)."""
    ordenadas = ordenar_por_impacto(dados.contribuicoes)
    if dados.metodo == "lime" or len(ordenadas) <= max_variaveis:
        return ordenadas
    visiveis = ordenadas[: max_variaveis - 1]
    resto = ordenadas[max_variaveis - 1 :]
    soma = sum(c.contribuicao for c in resto)
    return visiveis + [
        Contribuicao(variavel=NOME_OUTRAS, contribuicao=soma, valor=f"soma de {len(resto)} variáveis")
    ]


def variavel_principal(dados: DadosGrafico) -> Contribuicao:
    reais = [c for c in dados.contribuicoes if c.variavel != NOME_OUTRAS]
    return ordenar_por_impacto(reais)[0]


def sentido_risco_beeswarm(c: Contribuicao, modelo: ModeloInfo) -> str | None:
    """'aumenta' / 'reduz' / 'misto': o que VALORES ALTOS da variável fazem com o risco, já com a
    polaridade do modelo (no beeswarm, o sentido vem das cores dos pontos, e não do sinal)."""
    if c.sentido is None:
        return None
    if c.sentido == "misto":
        return "misto"
    return "aumenta" if (c.sentido == "altos_aumentam") == modelo.classe_positiva_desfavoravel else "reduz"


def descrever_sentido(c: Contribuicao, modelo: ModeloInfo) -> str:
    risco = sentido_risco_beeswarm(c, modelo)
    if risco is None:
        return "sentido não informado"
    if risco == "misto":
        return "sem sentido único (valores altos e baixos aparecem dos dois lados)"
    alvo = modelo.classe_negativa if not modelo.classe_positiva_desfavoravel else modelo.classe_positiva
    verbo = "aumentam" if risco == "aumenta" else "reduzem"
    return f"valores altos {verbo} o risco previsto de {alvo}"


def construir_referencia(dados: DadosGrafico, modelo: ModeloInfo, top: int = 3) -> dict:
    """Elementos de uma interpretação correta do gráfico (itens a–d da seção 3.2.2).

    "aumentam_saida" = empurram a predição para a classe positiva (contribuição > 0).
    Os campos *_risco já aplicam a polaridade do modelo: quando a classe positiva é
    favorável (ex.: sucesso na extubação), contribuição positiva REDUZ o risco.
    """
    reais = [c for c in dados.contribuicoes if c.variavel != NOME_OUTRAS]
    positivas = sorted([c for c in reais if c.contribuicao > 0], key=lambda c: -c.contribuicao)
    negativas = sorted([c for c in reais if c.contribuicao < 0], key=lambda c: c.contribuicao)
    principal = variavel_principal(dados)

    def nomes(lista):
        return [c.variavel for c in lista[:top]]

    aumentam_saida, reduzem_saida = nomes(positivas), nomes(negativas)
    if modelo.classe_positiva_desfavoravel:
        aumentam_risco, reduzem_risco = aumentam_saida, reduzem_saida
    else:
        aumentam_risco, reduzem_risco = reduzem_saida, aumentam_saida

    ref: dict = {
        "metodo": dados.metodo,
        "probabilidade": dados.probabilidade,
        "classe_prevista": dados.classe_prevista,
        "aumentam_saida": aumentam_saida,
        "reduzem_saida": reduzem_saida,
        "aumentam_risco": aumentam_risco,
        "reduzem_risco": reduzem_risco,
        "variavel_principal": principal.variavel,
        "sentido_principal": "aumenta a saída" if principal.contribuicao > 0 else "reduz a saída",
        "principal_aumenta_risco": (principal.contribuicao > 0) == modelo.classe_positiva_desfavoravel,
        "ordem_importancia": [c.variavel for c in ordenar_por_impacto(reais)],
        # Sentido de TODAS as variáveis, para conferir qualquer variável citada no texto.
        "sentido_risco": {
            c.variavel: (
                "aumenta" if (c.contribuicao > 0) == modelo.classe_positiva_desfavoravel else "reduz"
            )
            for c in reais
            if c.contribuicao != 0
        },
    }
    if any(c.sentido for c in reais):  # beeswarm: o sentido vem das cores, não do sinal
        ref.update(
            sentido_risco={c.variavel: sentido_risco_beeswarm(c, modelo) for c in reais if c.sentido},
            faixa_shap={c.variavel: [c.minimo, c.maximo] for c in reais},
            aumentam_risco=[c.variavel for c in ordenar_por_impacto(reais) if sentido_risco_beeswarm(c, modelo) == "aumenta"][:top],
            reduzem_risco=[c.variavel for c in ordenar_por_impacto(reais) if sentido_risco_beeswarm(c, modelo) == "reduz"][:top],
        )
        ref.pop("aumentam_saida"); ref.pop("reduzem_saida"); ref.pop("sentido_principal")
        ref.pop("principal_aumenta_risco")
        ref["sentido_principal"] = descrever_sentido(principal, modelo)
    if dados.metodo == "shap":
        ref.update(
            valor_base=dados.valor_base,
            valor_previsto=dados.valor_previsto,
            predicao_acima_da_base=(
                None
                if dados.valor_base is None or dados.valor_previsto is None
                else dados.valor_previsto > dados.valor_base
            ),
        )
    return ref
