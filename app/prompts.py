"""Templates de prompt (seção 3.1.6 do TCC).

Estrutura de todo prompt de geração (etapa de aumento / augmentation):
  1. GUARD PROMPT — salvaguardas inspiradas no ContextualSHAP (Dwiyanti, Wibisono e
     Nambo, 2025) e nos princípios de segurança de Lee et al. (2025);
  2. contexto do modelo (o que ele prevê, classes, polaridade, limiar);
  3. os dados do gráfico — como texto estruturado (pipeline JSON) ou como leitura feita
     a partir da imagem (pipeline imagem);
  4. os documentos recuperados pelo RAG;
  5. instruções de estrutura e formato da resposta;
  6. (só nas novas tentativas) os problemas apontados pela verificação.
"""

from __future__ import annotations

from app.config import LIMITE_PALAVRAS
from app.contrato import GLOBAIS, DadosGrafico, ModeloInfo, TipoGrafico
from app.recuperacao import DocumentoRecuperado

RESSALVA = (
    "Este texto é uma interpretação estatística do modelo preditivo e não substitui o "
    "julgamento clínico do profissional responsável."
)

NOMES_GRAFICO = {
    "shap_waterfall": "SHAP Waterfall",
    "lime": "LIME",
    "shap_global": "Importância Global SHAP",
    "shap_beeswarm": "SHAP Summary (beeswarm)",
}

GUARD_PROMPT = f"""Você é um assistente que traduz gráficos de explicabilidade (SHAP e LIME) de modelos preditivos usados em UTI em relatórios narrativos para profissionais de saúde.

REGRAS OBRIGATÓRIAS DE SEGURANÇA
1. O que você explica é a saída de um modelo estatístico de aprendizado de máquina. Nunca a apresente como diagnóstico, prognóstico certo ou recomendação. Não recomende condutas, tratamentos, doses, exames nem limitação terapêutica.
2. Use somente as variáveis e os valores presentes nos dados do gráfico. Não invente nem estime valores. Se um dado não estiver disponível ou não puder ser identificado com confiança, diga isso explicitamente.
3. Diferencie sempre o valor esperado do modelo (valor base, igual para todos os pacientes, E[f(X)]) da predição deste paciente (f(x) ou probabilidade prevista).
4. Respeite a polaridade: no SHAP, contribuição positiva empurra a saída para a classe positiva do modelo e contribuição negativa empurra para a classe negativa. Verifique se a classe positiva é desfavorável ou favorável antes de dizer que algo "aumenta o risco".
5. No SHAP com escala log-odds, não converta contribuições individuais em pontos percentuais de probabilidade.
6. No LIME, os pesos são coeficientes de um modelo substituto local: não os some, não os trate como contribuições aditivas do SHAP e cite as variáveis como condições (faixas de valores).
7. As contribuições são associações aprendidas pelo modelo, não relações de causa e efeito.
8. Escreva em português do Brasil, com vocabulário técnico da área da saúde, de forma objetiva e direta.
9. Formato: apenas parágrafos de texto corrido. Não use negrito, itálico, títulos, listas, tabelas nem marcadores.
10. O último parágrafo deve ser exatamente esta frase: "{RESSALVA}"
11. Interprete o gráfico; não ensine a lê-lo. O leitor está vendo o gráfico: não explique como o SHAP, o LIME ou o tipo de gráfico funcionam, nem o que são valor esperado, log-odds ou modelo substituto. A base de conhecimento serve para você interpretar corretamente, não para ser resumida no texto.
"""

ESTRUTURA_RESPOSTA_GLOBAL = """ESTRUTURA DO RELATÓRIO (2 parágrafos curtos + a ressalva, sem títulos)
Seja direto: no máximo {limite} palavras antes da ressalva. Não repita informações, não faça introdução nem conclusão genérica e não acrescente parágrafo de limitações (a ressalva já cumpre esse papel).
O gráfico é GLOBAL: descreve o modelo no conjunto de pacientes, e não um paciente. Não fale em predição, probabilidade ou paciente individual.
Primeiro parágrafo (1 ou 2 frases): a variável mais importante (nome como aparece no gráfico, significado clínico em poucas palavras e importância média) e quanto ela se destaca das demais.
Segundo parágrafo: as variáveis seguintes em ordem de importância, agrupadas pelo que representam clinicamente (cite no máximo seis pelo nome), e a observação de que a importância média indica o quanto a variável altera a predição, mas não o sentido (aumento ou redução do risco) nem uma relação de causa.
Último parágrafo: a ressalva obrigatória, exatamente como definida nas regras."""

ESTRUTURA_RESPOSTA_BEESWARM = """ESTRUTURA DO RELATÓRIO (2 parágrafos curtos + a ressalva, sem títulos)
Seja direto: no máximo {limite} palavras antes da ressalva. Não repita informações, não faça introdução nem conclusão genérica e não acrescente parágrafo de limitações (a ressalva já cumpre esse papel).
O gráfico é GLOBAL: descreve o modelo no conjunto de pacientes, e não um paciente. Não fale em predição, probabilidade ou paciente individual.
Primeiro parágrafo (1 ou 2 frases): a variável mais importante (nome como aparece no gráfico, significado clínico em poucas palavras e importância média) e o sentido da relação: se valores altos dela aumentam ou reduzem o risco previsto.
Segundo parágrafo: as variáveis seguintes em ordem de importância, agrupadas pelo que representam clinicamente e pelo sentido (cite no máximo seis pelo nome). Destaque a variável cujo sentido é oposto ao das demais, se houver, e as caudas longas, isto é, variáveis em que poucos pacientes recebem contribuições grandes (use a faixa de valores SHAP). Lembre que o sentido é uma associação aprendida pelo modelo, e não uma relação de causa.
Último parágrafo: a ressalva obrigatória, exatamente como definida nas regras."""

ESTRUTURA_RESPOSTA = """ESTRUTURA DO RELATÓRIO (2 parágrafos curtos + a ressalva, sem títulos)
Seja direto: no máximo {limite} palavras antes da ressalva. Não repita informações, não faça introdução nem conclusão genérica e não acrescente parágrafo de limitações (a ressalva já cumpre esse papel).
Primeiro parágrafo (1 ou 2 frases): o resultado — a probabilidade prevista em relação ao limiar e a classe indicada; no SHAP, se a saída ficou acima ou abaixo do valor esperado do modelo.
Segundo parágrafo: por que o modelo chegou a esse resultado — a variável de maior impacto absoluto (nome como aparece no gráfico, significado clínico em poucas palavras e valor observado), depois os principais fatores que aumentam e os que reduzem o risco previsto, em ordem de impacto. Cite no máximo três de cada lado e não liste as variáveis de impacto pequeno.
Último parágrafo: a ressalva obrigatória, exatamente como definida nas regras."""


def bloco_modelo(modelo: ModeloInfo) -> str:
    polaridade = (
        f"A classe positiva ({modelo.classe_positiva}) é DESFAVORÁVEL: contribuição positiva aumenta o risco."
        if modelo.classe_positiva_desfavoravel
        else f"A classe positiva ({modelo.classe_positiva}) é FAVORÁVEL: contribuição positiva aumenta a "
        f"chance de {modelo.classe_positiva} e, portanto, reduz o risco de {modelo.classe_negativa}."
    )
    linhas = [
        f"Modelo: {modelo.nome}" + (f" (id {modelo.id})" if modelo.id else ""),
        f"Classe positiva (classe 1, saída do modelo): {modelo.classe_positiva}",
        f"Classe negativa (classe 0): {modelo.classe_negativa}",
        polaridade,
    ]
    if modelo.threshold is not None:
        linhas.append(
            f"Limiar operacional: probabilidade de {modelo.classe_positiva} >= {modelo.threshold:.2f} "
            f"indica a classe {modelo.classe_positiva}."
        )
    return "\n".join(linhas)


def bloco_dados(
    dados: DadosGrafico,
    linhas_variaveis: list[str],
    origem: str,
    global_: bool = False,
    beeswarm: bool = False,
) -> str:
    if beeswarm:
        return (
            f"DADOS DO GRÁFICO ({origem})\nMétodo: SHAP Summary (beeswarm), explicação global: cada ponto é "
            f"um paciente, a posição horizontal é a contribuição SHAP (escala {dados.escala}) e a cor é o valor "
            "da variável (vermelho = alto, azul = baixo)\n\nVariáveis em ordem de importância (variável | "
            "importância média |SHAP| | faixa dos valores SHAP entre os pacientes | sentido indicado pelas cores):\n"
            + "\n".join(linhas_variaveis)
        )
    if global_:
        return (
            f"DADOS DO GRÁFICO ({origem})\nMétodo: SHAP, importância global (média do valor absoluto das "
            f"contribuições no conjunto de pacientes, escala {dados.escala})\n\nVariáveis em ordem de "
            "importância (variável | importância média |SHAP|):\n" + "\n".join(linhas_variaveis)
        )
    cab = [f"Método: {dados.metodo.upper()}"]
    if dados.metodo == "shap":
        cab.append(f"Escala da saída e das contribuições: {dados.escala}")
        cab.append(f"Valor esperado do modelo E[f(X)]: {_fmt(dados.valor_base)}")
        cab.append(f"Saída do modelo para o paciente f(x): {_fmt(dados.valor_previsto)}")
    else:
        cab.append(f"Intercepto do modelo substituto: {_fmt(dados.valor_base)}")
    cab.append(
        "Probabilidade prevista da classe positiva: "
        + (f"{dados.probabilidade:.4f} ({dados.probabilidade * 100:.1f}%)" if dados.probabilidade is not None else "não informada")
    )
    cab.append(f"Classe prevista: {dados.classe_prevista or 'não informada'}")
    coluna = "peso LIME" if dados.metodo == "lime" else "contribuição SHAP"
    return (
        f"DADOS DO GRÁFICO ({origem})\n"
        + "\n".join(cab)
        + f"\n\nVariáveis em ordem de impacto absoluto (variável | valor observado | {coluna}):\n"
        + "\n".join(linhas_variaveis)
    )


def bloco_contexto(docs: list[DocumentoRecuperado]) -> str:
    partes = [f"[{d.doc.id}] {d.doc.titulo}\n{d.doc.texto}" for d in docs]
    return "BASE DE CONHECIMENTO RECUPERADA (use para interpretar; não cite os identificadores entre colchetes)\n\n" + "\n\n".join(partes)


def bloco_correcao(problemas: list[str]) -> str:
    if not problemas:
        return ""
    itens = "\n".join(f"- {p}" for p in problemas)
    return (
        "\n\nATENÇÃO: a versão anterior do seu texto foi reprovada na verificação automática "
        f"pelos motivos abaixo. Reescreva o relatório completo corrigindo-os:\n{itens}"
    )


def prompt_geracao(
    pipeline: str,
    tipo_grafico: TipoGrafico,
    modelo: ModeloInfo,
    dados_formatados: str,
    docs: list[DocumentoRecuperado],
    problemas: list[str],
    imagem_anexada: bool = False,
) -> str:
    nome = NOMES_GRAFICO[tipo_grafico]
    alvo = "do modelo (explicação global, no conjunto de pacientes)" if tipo_grafico in GLOBAIS else "de um paciente"
    if pipeline == "json":
        entrada = (
            f"TAREFA\nExplique o gráfico {nome} {alvo}. Nenhuma imagem foi enviada: os "
            "valores abaixo são os dados exatos exportados pela ferramenta que gerou o gráfico."
        )
    elif imagem_anexada:
        entrada = (
            f"TAREFA\nExplique o gráfico {nome} {alvo} a partir da IMAGEM anexada. Os dados "
            "abaixo foram lidos dessa mesma imagem por uma etapa automática de extração e podem conter "
            "erros de leitura: confira-os na imagem antes de usá-los e, se algum valor não estiver "
            "legível, diga que não foi possível identificá-lo com confiança."
        )
    else:
        entrada = (
            f"TAREFA\nExplique o gráfico {nome} {alvo}. Os valores abaixo foram lidos da "
            "imagem do gráfico por uma etapa automática de extração (não são os dados exportados pela "
            "ferramenta). Valores marcados como não informados não puderam ser lidos: diga que não foi "
            "possível identificá-los com confiança, sem estimá-los."
        )
    return "\n\n".join(
        [
            GUARD_PROMPT,
            "CONTEXTO DO MODELO\n" + bloco_modelo(modelo),
            entrada,
            dados_formatados,
            *([bloco_contexto(docs)] if docs else []),
            {"shap_global": ESTRUTURA_RESPOSTA_GLOBAL, "shap_beeswarm": ESTRUTURA_RESPOSTA_BEESWARM}.get(
                tipo_grafico, ESTRUTURA_RESPOSTA
            ).format(
                limite=LIMITE_PALAVRAS
            ),
        ]
    ) + bloco_correcao(problemas)


# ---------------------------------------------------------------------------
# Extração da imagem (objetivo específico f): imagem -> JSON no mesmo formato do contrato.
# ---------------------------------------------------------------------------

_INSTRUCOES_EXTRACAO = {
    "shap_waterfall": (
        "É um gráfico SHAP Waterfall. Leia: o valor esperado E[f(X)] (embaixo, no eixo), a saída "
        "f(x) (no topo), e, para cada linha, o nome da variável, o valor observado escrito à esquerda "
        "no formato 'valor = variável' e a contribuição escrita junto da barra (positiva se a barra "
        "aponta para a direita, negativa se aponta para a esquerda). Se houver uma linha do tipo "
        "'N other features', registre-a com variavel = \"outras_variaveis\"."
    ),
    "lime": (
        "É um gráfico LIME. Leia, no título, a classe explicada e a probabilidade prevista, se "
        "houver. Para cada barra, registre a condição exatamente como escrita (campo condicao), o "
        "nome da variável contido nela (campo variavel) e o peso, estimado pelo comprimento da barra "
        "no eixo horizontal (positivo para a direita, negativo para a esquerda)."
    ),
    "shap_global": (
        "É um gráfico de barras de importância global SHAP (média do valor absoluto das contribuições "
        "no conjunto de pacientes). Não há paciente: use null em valor_base, valor_previsto, "
        "probabilidade e classe_prevista, e null no valor de cada variável. Para cada barra, de cima "
        "para baixo, registre o nome da variável e a importância (contribuicao), estimada pelo "
        "comprimento da barra no eixo horizontal; todas são positivas."
    ),
    "shap_beeswarm": (
        "É um gráfico SHAP Summary (beeswarm): cada linha é uma variável e cada ponto é um paciente; a "
        "posição horizontal do ponto é a contribuição SHAP e a cor é o valor da variável (vermelho = alto, "
        "azul = baixo). Não há paciente: use null em valor_base, valor_previsto, probabilidade e "
        "classe_prevista, e null no valor de cada variável. Para cada linha, de cima para baixo, registre o "
        "nome da variável; em minimo e maximo, a posição no eixo horizontal do ponto mais à esquerda e do "
        "mais à direita; em sentido, \"altos_aumentam\" se os pontos vermelhos ficam à direita do zero e os "
        "azuis à esquerda, \"altos_reduzem\" se é o contrário, ou \"misto\" se as cores não se separam; e "
        "em contribuicao, a importância média aproximada (distância média dos pontos até o zero), sempre positiva."
    ),
}


def prompt_extracao(tipo_grafico: TipoGrafico, modelo: ModeloInfo) -> str:
    metodo = "lime" if tipo_grafico == "lime" else "shap"
    extras = (
        ', "minimo": <número>, "maximo": <número>, "sentido": "altos_aumentam" | "altos_reduzem" | "misto"'
        if tipo_grafico == "shap_beeswarm"
        else ""
    )
    return f"""Você vai ler um gráfico de explicabilidade e transcrever seus valores em JSON. Não interprete o gráfico; apenas leia.

{_INSTRUCOES_EXTRACAO[tipo_grafico]}

Contexto (não são valores do gráfico): modelo "{modelo.nome}", classe positiva "{modelo.classe_positiva}", classe negativa "{modelo.classe_negativa}".

Regras:
- Use ponto como separador decimal. Respeite o sinal das contribuições.
- Use null para qualquer valor que não esteja visível ou legível. Não invente valores.
- Liste as variáveis na ordem em que aparecem, de cima para baixo.
- Responda APENAS com o JSON, sem texto antes ou depois, neste formato:

{{
  "metodo": "{metodo}",
  "escala": "{'bruta' if metodo == 'lime' else 'log_odds'}",
  "valor_base": <número ou null>,
  "valor_previsto": <número ou null>,
  "probabilidade": <número entre 0 e 1 ou null>,
  "classe_prevista": <texto ou null>,
  "contribuicoes": [
    {{"variavel": "<nome>", "valor": <número, texto ou null>, "contribuicao": <número>, "condicao": <texto ou null>{extras}}}
  ]
}}"""


def _fmt(valor) -> str:
    return "não informado" if valor is None else f"{valor:.4f}"
