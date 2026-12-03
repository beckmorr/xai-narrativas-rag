"""Fluxo de geração da explicação, orquestrado com LangGraph (seção 3.1.4 do TCC).

    START
      │
      ▼
  validar_entrada ──(pipeline imagem)──► extrair_da_imagem ──┐
      │ (pipeline json)                                       │
      ▼                                                       │
  recuperar_contexto ◄────────────────────────────────────────┘
      │
      ▼
  construir_prompt ◄──────────────────┐
      │                               │ reprovado e ainda há tentativas
      ▼                               │ (volta com os motivos da reprovação)
    gerar ──► verificar ──────────────┘
                  │ aprovado ou tentativas esgotadas
                  ▼
                 END

As duas vias passam pelas MESMAS etapas, com a mesma base de conhecimento, a mesma
recuperação e as mesmas salvaguardas; só muda a origem dos dados: o JSON recebido ou o
JSON que um LLM multimodal extraiu da imagem (etapa extrair_da_imagem).
Assim, a diferença entre os pipelines fica atribuível apenas à forma de entrada.
"""

from __future__ import annotations

import math
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app import catalogo, config
from app.config import ConfigLLM
from app.conhecimento import BaseConhecimento, carregar_base
from app.contrato import (
    GLOBAIS,
    Contribuicao,
    DadosGrafico,
    Fonte,
    PedidoExplicacao,
    RespostaExplicacao,
    Verificacao,
)
from app.extracao import extrair_da_imagem
from app.llm import gerar
from app.metricas import avaliar_extracao
from app.prompts import bloco_dados, prompt_geracao
from app.recuperacao import DocumentoRecuperado, decodificar_valor, recuperar, rotulo_variavel
from app.referencia import (
    NOME_OUTRAS,
    descrever_sentido,
    ordenar_por_impacto,
    resumir_como_no_grafico,
    variavel_principal,
)
from app.verificacao import nucleo_titulo, verificar


class ErroEntrada(ValueError):
    """Requisição recusada na validação (vira HTTP 400)."""


class Estado(TypedDict, total=False):
    pedido: PedidoExplicacao
    base: BaseConhecimento
    llm: ConfigLLM
    dados: DadosGrafico
    visiveis: list[Contribuicao]
    extracao_bruta: str
    docs: list[DocumentoRecuperado]
    prompt: str
    texto: str
    problemas: list[str]
    tentativas: int


# --- Nós -------------------------------------------------------------------


def validar_entrada(estado: Estado) -> Estado:
    pedido = estado["pedido"]
    if pedido.pipeline == "json":
        if pedido.grafico is None or not pedido.grafico.contribuicoes:
            raise ErroEntrada("Pipeline json exige 'grafico' com pelo menos uma contribuição.")
        metodo_esperado = "lime" if pedido.tipo_grafico == "lime" else "shap"
        if pedido.grafico.metodo != metodo_esperado:
            raise ErroEntrada(
                f"tipo_grafico '{pedido.tipo_grafico}' exige grafico.metodo = '{metodo_esperado}'."
            )
    elif not pedido.imagem_base64:
        raise ErroEntrada("Pipeline imagem exige 'imagem_base64' com a imagem do gráfico.")

    try:
        base = carregar_base(pedido.dominio)
    except ValueError as exc:
        raise ErroEntrada(str(exc)) from exc
    return {"base": base, "llm": _escolher_llm(pedido), "tentativas": 0, "problemas": []}


def extrair_da_imagem_no(estado: Estado) -> Estado:
    pedido = estado["pedido"]
    dados, bruta = extrair_da_imagem(
        estado["llm"], pedido.imagem_base64, pedido.tipo_grafico, pedido.modelo
    )
    if not dados.contribuicoes:
        raise ErroEntrada("Não foi possível ler nenhuma variável na imagem do gráfico.")
    # Pós-processamento determinístico: corrige só a GRAFIA dos nomes lidos (acentos,
    # maiúsculas) para o id do glossário. Valores e sinais não são tocados.
    for c in dados.contribuicoes:
        c.variavel = estado["base"].id_canonico(c.variavel) or c.variavel
    return {"dados": dados, "extracao_bruta": bruta}


def completar_dados(dados: DadosGrafico, pedido: PedidoExplicacao) -> DadosGrafico:
    """Deduções determinísticas (sem IA), iguais nas duas vias:
    probabilidade = sigmoide(f(x)) quando o SHAP está em log-odds e ela não veio, e a
    classe prevista pelo limiar do modelo quando ela não veio."""
    dados = dados.model_copy(deep=True)
    if (
        dados.probabilidade is None
        and dados.metodo == "shap"
        and dados.escala == "log_odds"
        and dados.valor_previsto is not None
    ):
        dados.probabilidade = round(1 / (1 + math.exp(-dados.valor_previsto)), 4)
    modelo = pedido.modelo
    if dados.classe_prevista is None and dados.probabilidade is not None and modelo.threshold is not None:
        dados.classe_prevista = (
            modelo.classe_positiva if dados.probabilidade >= modelo.threshold else modelo.classe_negativa
        )
    return dados


def recuperar_contexto(estado: Estado) -> Estado:
    pedido = estado["pedido"]
    dados = completar_dados(estado.get("dados") or pedido.grafico, pedido)
    # O que o gráfico mostra: no pipeline json, as variáveis de maior impacto + a linha
    # "demais variáveis" (como no Waterfall); no de imagem, o que foi lido da imagem.
    if pedido.tipo_grafico in GLOBAIS:
        visiveis = ordenar_por_impacto(dados.contribuicoes)  # os gráficos globais mostram todas
    elif pedido.pipeline == "json":
        visiveis = resumir_como_no_grafico(dados, config.MAX_VARIAVEIS_GRAFICO)
    else:
        visiveis = dados.contribuicoes
    if not pedido.usar_rag:
        return {"dados": dados, "visiveis": visiveis, "docs": []}
    docs = recuperar(
        estado["base"], pedido.tipo_grafico, pedido.modelo, dados, visiveis, pedido.descricoes_variaveis
    )
    return {"dados": dados, "visiveis": visiveis, "docs": docs}


def construir_prompt(estado: Estado) -> Estado:
    pedido, base, dados = estado["pedido"], estado["base"], estado["dados"]
    if pedido.pipeline == "json":
        origem = "valores exatos exportados pela ferramenta"
    else:
        origem = "valores lidos da imagem pela etapa de extração"

    linhas = []
    for c in estado["visiveis"]:
        if c.variavel == NOME_OUTRAS:
            linhas.append(f"- demais variáveis agrupadas | {c.valor} | {c.contribuicao:+.4f}")
            continue
        titulo = (
            rotulo_variavel(base, c.variavel, pedido.modelo.id) or pedido.descricoes_variaveis.get(c.variavel)
            if pedido.usar_rag
            else None
        )
        nome = c.condicao or c.variavel
        nome += f" [{c.variavel}: {titulo}]" if titulo else ""
        if pedido.tipo_grafico == "shap_global":
            linhas.append(f"- {nome} | {c.contribuicao:.4f}")
            continue
        if pedido.tipo_grafico == "shap_beeswarm":
            faixa = (
                f"de {c.minimo:+.2f} a {c.maximo:+.2f}"
                if c.minimo is not None and c.maximo is not None
                else "não informada"
            )
            linhas.append(f"- {nome} | {c.contribuicao:.4f} | {faixa} | {descrever_sentido(c, pedido.modelo)}")
            continue
        valor = decodificar_valor(base, c.variavel, c.valor, pedido.modelo.id) if pedido.usar_rag else c.valor
        linhas.append(f"- {nome} | {valor} | {c.contribuicao:+.4f}")

    prompt = prompt_geracao(
        pedido.pipeline,
        pedido.tipo_grafico,
        pedido.modelo,
        bloco_dados(
            dados,
            linhas,
            origem,
            global_=pedido.tipo_grafico in GLOBAIS,
            beeswarm=pedido.tipo_grafico == "shap_beeswarm",
        ),
        estado["docs"],
        estado.get("problemas", []),
        imagem_anexada=pedido.pipeline == "imagem" and config.REENVIAR_IMAGEM_NA_GERACAO,
    )
    return {"prompt": prompt}


def gerar_texto(estado: Estado) -> Estado:
    pedido = estado["pedido"]
    imagem = (
        pedido.imagem_base64
        if pedido.pipeline == "imagem" and config.REENVIAR_IMAGEM_NA_GERACAO
        else None
    )
    return {"texto": gerar(estado["llm"], estado["prompt"], imagem)}


def verificar_texto(estado: Estado) -> Estado:
    pedido, dados = estado["pedido"], estado["dados"]
    principal = variavel_principal(dados)
    titulo = rotulo_variavel(estado["base"], principal.variavel, pedido.modelo.id)
    alternativos = [n for n in [principal.condicao, titulo, titulo and nucleo_titulo(titulo)] if n]
    problemas = verificar(estado["texto"], principal.variavel, alternativos)
    return {"problemas": problemas, "tentativas": estado.get("tentativas", 0) + 1}


def decidir_apos_verificacao(estado: Estado) -> str:
    if estado["problemas"] and estado["tentativas"] <= config.MAX_RETENTATIVAS:
        return "construir_prompt"
    return END


def rota_inicial(estado: Estado) -> str:
    return "extrair_da_imagem" if estado["pedido"].pipeline == "imagem" else "recuperar_contexto"


# --- Montagem do grafo -----------------------------------------------------


def _construir_grafo():
    g = StateGraph(Estado)
    g.add_node("validar_entrada", validar_entrada)
    g.add_node("extrair_da_imagem", extrair_da_imagem_no)
    g.add_node("recuperar_contexto", recuperar_contexto)
    g.add_node("construir_prompt", construir_prompt)
    g.add_node("gerar", gerar_texto)
    g.add_node("verificar", verificar_texto)

    g.add_edge(START, "validar_entrada")
    g.add_conditional_edges("validar_entrada", rota_inicial, ["extrair_da_imagem", "recuperar_contexto"])
    g.add_edge("extrair_da_imagem", "recuperar_contexto")
    g.add_edge("recuperar_contexto", "construir_prompt")
    g.add_edge("construir_prompt", "gerar")
    g.add_edge("gerar", "verificar")
    g.add_conditional_edges("verificar", decidir_apos_verificacao, ["construir_prompt", END])
    return g.compile()


GRAFO = _construir_grafo()


def _escolher_llm(pedido: PedidoExplicacao) -> ConfigLLM:
    padrao = config.llm_visao_padrao() if pedido.pipeline == "imagem" else config.llm_texto_padrao()
    if pedido.llm and pedido.llm.modelo:
        provedor = pedido.llm.provedor or (padrao.provedor if padrao else config.llm_texto_padrao().provedor)
        # max_tokens: o do catálogo (llms.json) ou, se não houver, o dos padrões do .env.
        conhecidos = [c for c in (config.llm_texto_padrao(), config.llm_visao_padrao()) if c]
        max_tokens = catalogo.max_tokens_de(provedor, pedido.llm.modelo) or next(
            (c.max_tokens for c in conhecidos if (c.provedor, c.modelo) == (provedor, pedido.llm.modelo)),
            None,
        )
        return ConfigLLM(provedor, pedido.llm.modelo, max_tokens)
    if padrao is None:
        raise ErroEntrada(
            "Nenhum LLM multimodal configurado para o pipeline de imagem. Defina LLM_MODELO_VISAO "
            "(e LLM_PROVEDOR_VISAO) no .env ou envie 'llm' na requisição."
        )
    return padrao


def explicar(pedido: PedidoExplicacao) -> RespostaExplicacao:
    inicio = time.perf_counter()
    final: Estado = GRAFO.invoke({"pedido": pedido})

    avaliacao = None
    if pedido.pipeline == "imagem" and pedido.grafico is not None:
        avaliacao = avaliar_extracao(final["dados"], pedido.grafico, pedido.modelo)

    return RespostaExplicacao(
        explicacao=final["texto"],
        fontes=[
            Fonte(id=d.doc.id, titulo=d.doc.titulo, estrategia=d.estrategia, score=d.score)
            for d in final["docs"]
        ],
        modelo_llm=final["llm"].rotulo,
        pipeline=pedido.pipeline,
        tipo_grafico=pedido.tipo_grafico,
        verificacao=Verificacao(
            aprovada=not final["problemas"],
            problemas=final["problemas"],
            tentativas=final["tentativas"],
        ),
        dados_usados=final["dados"],
        avaliacao_extracao=avaliacao,
        tempo_ms=int((time.perf_counter() - inicio) * 1000),
    )
