"""Testes sem rede: o LLM é substituído por funções falsas (monkeypatch)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app import grafo
from app import extracao
from app.contrato import DadosGrafico, ModeloInfo, PedidoExplicacao
from app.conhecimento import carregar_base
from app.main import app
from app.metricas import avaliar_extracao
from app.prompts import RESSALVA
from app.recuperacao import recuperar
from app.referencia import construir_referencia, resumir_como_no_grafico
from app.verificacao import nucleo_titulo, verificar

MODELO_MORT = ModeloInfo(id="MORTALIDADE", nome="Mortalidade", classe_positiva="Óbito",
                         classe_negativa="Sobrevida", classe_positiva_desfavoravel=True, threshold=0.12)
MODELO_EVM = ModeloInfo(id="EXTUBACAO", nome="Sucesso em Extubação", classe_positiva="Sucesso na extubação",
                        classe_negativa="Insucesso na extubação", classe_positiva_desfavoravel=False, threshold=0.84)


def shap_dados(n_extra: int = 0) -> DadosGrafico:
    contribs = [
        {"variavel": "nPropDiasVM", "contribuicao": 1.3, "valor": 1},
        {"variavel": "cFaixaEtaria", "contribuicao": -0.96, "valor": 1},
        {"variavel": "nPropDiasTempCorpElevada", "contribuicao": 0.22, "valor": 0.714},
    ] + [{"variavel": f"x{i}", "contribuicao": 0.001, "valor": 0} for i in range(n_extra)]
    return DadosGrafico(metodo="shap", valor_base=-1.662, contribuicoes=contribs)


TEXTO_BOM = (
    "A saída do modelo ficou acima do valor esperado.\n\n"
    "A variável nPropDiasVM foi a de maior impacto.\n\n" + RESSALVA
)


# --- Regras determinísticas ---------------------------------------------------


def test_valor_previsto_por_aditividade():
    assert shap_dados().valor_previsto == pytest.approx(-1.662 + 1.3 - 0.96 + 0.22)


def test_verificacao_aprova_texto_correto():
    assert verificar(TEXTO_BOM, "nPropDiasVM", []) == []


@pytest.mark.parametrize(
    "texto, trecho",
    [
        ("", "vazia"),
        ("Texto sem ressalva sobre nPropDiasVM.", "ressalva"),
        ("**nPropDiasVM** é importante.\n\n" + RESSALVA, "negrito"),
        ("# Título\nnPropDiasVM\n\n" + RESSALVA, "títulos"),
        ("- nPropDiasVM\n\n" + RESSALVA, "listas"),
        ("Fala de idade apenas.\n\n" + RESSALVA, "maior impacto"),
    ],
)
def test_verificacao_reprova(texto, trecho):
    assert any(trecho in p for p in verificar(texto, "nPropDiasVM", []))


def test_verificacao_aceita_titulo_do_glossario():
    texto = "A proporção de dias em ventilação mecânica pesou mais.\n\n" + RESSALVA
    assert verificar(texto, "nPropDiasVM", ["Proporção de dias em ventilação mecânica"]) == []


def test_verificacao_aceita_nucleo_do_nome_clinico():
    nucleo = nucleo_titulo("Pressão de suporte (PSV), último valor")
    assert nucleo == "Pressão de suporte"
    texto = "A pressão de suporte (PSV) no último registro foi o fator de maior peso.\n\n" + RESSALVA
    assert verificar(texto, "nPSVUltimo", [nucleo]) == []


def test_referencia_aplica_polaridade():
    dados = DadosGrafico(metodo="shap", valor_base=0.5, contribuicoes=[
        {"variavel": "nPSVUltimo", "contribuicao": 0.8},
        {"variavel": "nHCO3Ultimo", "contribuicao": -0.4},
    ])
    ref = construir_referencia(dados, MODELO_EVM)
    # Classe positiva favorável: contribuição positiva REDUZ o risco.
    assert ref["aumentam_saida"] == ["nPSVUltimo"]
    assert ref["reduzem_risco"] == ["nPSVUltimo"]
    assert ref["aumentam_risco"] == ["nHCO3Ultimo"]
    assert ref["principal_aumenta_risco"] is False
    assert ref["sentido_risco"] == {"nPSVUltimo": "reduz", "nHCO3Ultimo": "aumenta"}


def test_resumo_agrupa_como_o_waterfall():
    visiveis = resumir_como_no_grafico(shap_dados(n_extra=20), max_variaveis=10)
    assert len(visiveis) == 10
    assert visiveis[-1].variavel == "outras_variaveis"
    assert "soma de 14" in visiveis[-1].valor


# --- Recuperação --------------------------------------------------------------


def test_recuperacao_tres_estrategias():
    base = carregar_base("exemplo")
    dados = shap_dados()
    docs = recuperar(base, "shap_waterfall", MODELO_MORT, dados, dados.contribuicoes)
    por_estrategia = {}
    for d in docs:
        por_estrategia.setdefault(d.estrategia, []).append(d.doc.id)
    assert por_estrategia["exata"] == ["nPropDiasVM", "cFaixaEtaria", "nPropDiasTempCorpElevada"]
    assert {"guia_shap_waterfall", "escala_log_odds", "modelo:MORTALIDADE",
            "salvaguardas_uso_seguro"} <= set(por_estrategia["fixa"])
    assert len(por_estrategia["similaridade"]) == 2
    assert "modelo:EXTUBACAO" not in [d.doc.id for d in docs]


def test_busca_tolera_acento_lido_da_imagem():
    base = carregar_base("exemplo")
    assert base.id_canonico("cFaixaEtaría") == "cFaixaEtaria"
    assert base.buscar_exato("nPropDiasPAMHipér").id == "nPropDiasPAMHiper"


def test_dominio_inexistente():
    with pytest.raises(ValueError):
        carregar_base("nao_existe")


# --- Fluxo completo com LLM falso ----------------------------------------------


def test_grafo_refaz_ate_aprovar(monkeypatch):
    respostas = iter(["**texto em negrito sem ressalva**", TEXTO_BOM])
    prompts = []

    def llm_falso(config, prompt, imagem=None):
        prompts.append(prompt)
        return next(respostas)

    monkeypatch.setattr(grafo, "gerar", llm_falso)
    r = grafo.explicar(PedidoExplicacao(pipeline="json", tipo_grafico="shap_waterfall",
                                        dominio="exemplo", modelo=MODELO_MORT, grafico=shap_dados()))
    assert r.verificacao.aprovada and r.verificacao.tentativas == 2
    assert "foi reprovada" in prompts[1]  # a 2ª tentativa recebe os motivos
    assert r.dados_usados.probabilidade == pytest.approx(0.2494, abs=1e-3)  # sigmoide de f(x) = -1,102
    assert r.dados_usados.classe_prevista == "Óbito"


def test_grafo_desiste_apos_limite(monkeypatch):
    monkeypatch.setattr(grafo, "gerar", lambda *a, **k: "sem ressalva")
    r = grafo.explicar(PedidoExplicacao(pipeline="json", tipo_grafico="shap_waterfall",
                                        modelo=MODELO_MORT, grafico=shap_dados()))
    assert not r.verificacao.aprovada
    assert r.verificacao.tentativas == 1 + grafo.config.MAX_RETENTATIVAS


def test_pipeline_imagem_extrai_e_avalia(monkeypatch):
    extraido = {
        "metodo": "shap", "escala": "log_odds", "valor_base": -1.66, "valor_previsto": None,
        "probabilidade": None, "classe_prevista": None,
        "contribuicoes": [
            {"variavel": "nPropDiasVM", "valor": 1, "contribuicao": 1.3},
            {"variavel": "cFaixaEtaría", "valor": 1, "contribuicao": -0.96},
            {"variavel": "nPropDiasTempCorpElevada", "valor": 0.714, "contribuicao": 0.22},
        ],
    }
    monkeypatch.setattr(extracao, "gerar", lambda *a, **k: "```json\n" + json.dumps(extraido) + "\n```")
    imagens = []
    monkeypatch.setattr(grafo, "gerar", lambda c, p, img=None: imagens.append(img) or TEXTO_BOM)
    r = grafo.explicar(PedidoExplicacao(
        pipeline="imagem", tipo_grafico="shap_waterfall", dominio="exemplo", modelo=MODELO_MORT,
        grafico=shap_dados(), imagem_base64="iVBORw0KGgo=", llm={"provedor": "groq", "modelo": "visao"},
    ))
    assert imagens == [None]  # por padrão a imagem vai só para a extração
    assert [c.variavel for c in r.dados_usados.contribuicoes][1] == "cFaixaEtaria"  # grafia corrigida
    av = r.avaliacao_extracao
    assert av["variaveis_encontradas_no_gabarito"] == 3
    assert av["proporcao_sinal_correto"] == 1.0
    assert av["variavel_principal_correta"] is True


# --- API ------------------------------------------------------------------------


def test_api_recusa_json_sem_contribuicoes():
    cliente = TestClient(app)
    r = cliente.post("/api/explicar/", json={"pipeline": "imagem", "tipo_grafico": "lime",
                                              "modelo": {"nome": "X"}})
    assert r.status_code == 400


def test_api_renderiza_os_dois_graficos():
    cliente = TestClient(app)
    lime = {"metodo": "lime", "probabilidade": 0.3, "contribuicoes": [
        {"variavel": "a", "contribuicao": 0.2, "condicao": "a > 1"},
        {"variavel": "b", "contribuicao": -0.1, "condicao": "b <= 0"}]}
    for tipo, grafico in [("shap_waterfall", shap_dados().model_dump()), ("lime", lime)]:
        r = cliente.post("/api/renderizar/", json={"tipo_grafico": tipo, "modelo": {"nome": "X"},
                                                    "grafico": grafico})
        assert r.status_code == 200 and r.json()["image_base64"].startswith("iVBOR")


# --- Catálogo de LLMs e adaptador do Claude ------------------------------------------


def test_catalogo_marca_disponibilidade(monkeypatch):
    from app import catalogo

    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(catalogo, "_modelos_ollama", lambda: None)
    modelos = {m["id"]: m for m in catalogo.listar()}
    assert modelos["groq:openai/gpt-oss-120b"]["disponivel"] is True
    assert modelos["groq:openai/gpt-oss-120b"]["visao"] is False
    assert "ANTHROPIC_API_KEY" in modelos["anthropic:claude-sonnet-5-5"]["motivo"]
    assert modelos["ollama:gemma3:4b"]["motivo"] == "Ollama não está rodando"


def test_llm_do_pedido_usa_max_tokens_do_catalogo():
    pedido = PedidoExplicacao(pipeline="json", tipo_grafico="shap_waterfall", modelo=MODELO_MORT,
                              grafico=shap_dados(), llm={"provedor": "groq", "modelo": "qwen/qwen3.8-27b"})
    assert grafo._escolher_llm(pedido).max_tokens == 1000


def test_adaptador_claude_monta_pedido_e_le_so_o_texto(monkeypatch):
    import types

    import anthropic

    from app import llm
    from app.config import ConfigLLM

    chamadas = []

    class Bloco:
        def __init__(self, tipo, texto=""):
            self.type, self.text = tipo, texto

    class ClienteFalso:
        def __init__(self, **kw):
            self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=self._criar))
            self.messages = types.SimpleNamespace(create=self._criar)

        def _criar(self, **kw):
            chamadas.append(kw)
            return types.SimpleNamespace(stop_reason="end_turn", stop_details=None,
                                         content=[Bloco("thinking"), Bloco("text", "Olá")])

    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr(anthropic, "Anthropic", ClienteFalso)
    texto = llm.gerar(ConfigLLM("anthropic", "claude-sonnet-5-5"), "prompt", "iVBORw0KGgo=")
    assert texto == "Olá"
    kw = chamadas[0]
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in kw and kw["max_tokens"] == 16000
    bloco_imagem = kw["messages"][0]["content"][0]
    assert bloco_imagem["type"] == "image" and bloco_imagem["source"]["media_type"] == "image/png"


def test_adaptador_claude_trata_recusa(monkeypatch):
    import types

    import anthropic

    from app import llm
    from app.config import ConfigLLM

    class ClienteFalso:
        def __init__(self, **kw):
            resp = types.SimpleNamespace(stop_reason="refusal", content=[],
                                         stop_details=types.SimpleNamespace(category="bio"))
            self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=lambda **k: resp))

    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr(anthropic, "Anthropic", ClienteFalso)
    with pytest.raises(llm.ErroLLM, match="recusou"):
        llm.gerar(ConfigLLM("anthropic", "claude-opus-5-5"), "prompt")


# --- Concisão (regra 5 da verificação) ---------------------------------------


def test_verificacao_reprova_texto_longo():
    longo = "A variável nPropDiasVM foi a de maior impacto. " + "palavra " * 200
    problemas = verificar(longo + "\n\n" + RESSALVA, "nPropDiasVM", [], limite_palavras=130)
    assert any("palavras antes da ressalva" in p for p in problemas)


def test_verificacao_nao_conta_a_ressalva():
    # A ressalva tem mais de 10 palavras; com limite 10, só o corpo (8 palavras) deve contar.
    texto = "A variável nPropDiasVM foi a de maior impacto.\n\n" + RESSALVA
    assert verificar(texto, "nPropDiasVM", [], limite_palavras=10) == []


def test_prompt_pede_texto_direto():
    from app.config import LIMITE_PALAVRAS
    from app.prompts import ESTRUTURA_RESPOSTA, GUARD_PROMPT

    assert "{limite}" in ESTRUTURA_RESPOSTA and LIMITE_PALAVRAS > 0
    assert "não ensine a lê-lo" in GUARD_PROMPT


def test_todo_documento_da_base_tem_fonte():
    from app.conhecimento import carregar_base

    base = carregar_base("exemplo")
    assert [d.id for d in base.documentos if not d.fonte] == []


# --- Gráfico de importância global SHAP --------------------------------------------


def global_dados(n: int = 12) -> DadosGrafico:
    nomes = ["nPropDiasVM", "nPropDiasUreiaHiper", "cFaixaEtaria"] + [f"x{i}" for i in range(n - 3)]
    return DadosGrafico(metodo="shap", contribuicoes=[
        {"variavel": v, "contribuicao": round(0.7 / (k + 1), 4)} for k, v in enumerate(nomes)])


def test_global_mostra_todas_as_variaveis_e_usa_o_guia_global(monkeypatch):
    prompts = []
    monkeypatch.setattr(grafo, "gerar", lambda c, p, img=None: prompts.append(p) or TEXTO_BOM)
    r = grafo.explicar(PedidoExplicacao(pipeline="json", tipo_grafico="shap_global", dominio="exemplo",
                                        modelo=MODELO_MORT, grafico=global_dados()))
    assert r.verificacao.aprovada
    ids = [f.id for f in r.fontes]
    assert "guia_shap_global" in ids and "guia_shap_waterfall" not in [f.id for f in r.fontes if f.estrategia == "fixa"]
    p = prompts[0]
    assert "explicação global" in p and "x8" in p  # nada agrupado em "demais variáveis"
    assert "demais variáveis agrupadas" not in p and "Probabilidade prevista" not in p


def test_api_renderiza_o_global():
    r = TestClient(app).post("/api/renderizar/", json={"tipo_grafico": "shap_global", "modelo": {"nome": "X"},
                                                         "grafico": global_dados().model_dump()})
    assert r.status_code == 200 and r.json()["image_base64"].startswith("iVBOR")


def test_linha_base_sem_rag_nao_usa_base_nem_glossario(monkeypatch):
    prompts = []
    monkeypatch.setattr(grafo, "gerar", lambda c, p, img=None: prompts.append(p) or TEXTO_BOM)
    r = grafo.explicar(PedidoExplicacao(pipeline="json", tipo_grafico="shap_waterfall", dominio="exemplo",
                                        modelo=MODELO_MORT, grafico=shap_dados(), usar_rag=False))
    assert r.fontes == [] and r.verificacao.aprovada
    assert "BASE DE CONHECIMENTO" not in prompts[0] and "ventilação mecânica" not in prompts[0]
    assert "REGRAS OBRIGATÓRIAS" in prompts[0]  # o guard prompt continua


# --- Gráfico SHAP Summary (beeswarm) ------------------------------------------------


def beeswarm_dados() -> DadosGrafico:
    linhas = [("nPropDiasVM", 0.70, -1.1, 1.5, "altos_aumentam"),
              ("nMediaKcalKgDia_3d", 0.22, -0.54, 0.97, "altos_reduzem"),
              ("cFaixaEtaria", 0.26, -1.0, 0.5, "misto")]
    return DadosGrafico(metodo="shap", contribuicoes=[
        {"variavel": v, "contribuicao": c, "minimo": a, "maximo": b, "sentido": s} for v, c, a, b, s in linhas])


def test_beeswarm_leva_faixa_e_sentido_ao_prompt_com_o_guia_proprio(monkeypatch):
    prompts = []
    monkeypatch.setattr(grafo, "gerar", lambda c, p, img=None: prompts.append(p) or TEXTO_BOM)
    r = grafo.explicar(PedidoExplicacao(pipeline="json", tipo_grafico="shap_beeswarm", dominio="exemplo",
                                        modelo=MODELO_MORT, grafico=beeswarm_dados()))
    assert r.verificacao.aprovada
    assert "guia_shap_beeswarm" in [f.id for f in r.fontes if f.estrategia == "fixa"]
    p = prompts[0]
    assert "explicação global" in p and "SHAP Summary (beeswarm)" in p
    assert "de -0.54 a +0.97" in p and "valores altos reduzem o risco previsto de Óbito" in p
    assert "valores altos aumentam o risco previsto de Óbito" in p and "sem sentido único" in p
    assert "Probabilidade prevista" not in p


def test_referencia_do_beeswarm_usa_as_cores_e_nao_o_sinal():
    ref = construir_referencia(beeswarm_dados(), MODELO_MORT)
    assert ref["sentido_risco"] == {"nPropDiasVM": "aumenta", "nMediaKcalKgDia_3d": "reduz", "cFaixaEtaria": "misto"}
    assert ref["reduzem_risco"] == ["nMediaKcalKgDia_3d"] and ref["faixa_shap"]["nPropDiasVM"] == [-1.1, 1.5]


def test_extracao_do_beeswarm_mede_sentido_e_faixa():
    real = beeswarm_dados()
    lido = real.model_copy(deep=True)
    lido.contribuicoes[1].sentido = "altos_aumentam"
    lido.contribuicoes[0].maximo = 1.6
    m = avaliar_extracao(lido, real, MODELO_MORT)
    assert abs(m["proporcao_sentido_correto"] - 2 / 3) < 1e-9 and abs(m["erro_absoluto_medio_faixa"] - 0.1 / 6) < 1e-9
    assert "proporcao_sinal_correto" not in m


def test_api_renderiza_o_beeswarm():
    r = TestClient(app).post("/api/renderizar/", json={"tipo_grafico": "shap_beeswarm", "modelo": {"nome": "X"},
                                                         "grafico": beeswarm_dados().model_dump()})
    assert r.status_code == 200 and r.json()["image_base64"].startswith("iVBOR")
