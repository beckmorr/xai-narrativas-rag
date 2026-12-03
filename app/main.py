"""API HTTP do narrative-service (camada de serviço da arquitetura do TCC).

Endpoints:
  GET  /api/health/              -> verificação de vida
  GET  /api/dominios/            -> domínios de conhecimento disponíveis
  GET  /api/llm/                 -> LLMs padrão e catálogo de llms.json (com disponibilidade)
  POST /api/explicar/            -> gera a explicação narrativa (pipelines json e imagem)
  POST /api/referencia/          -> leitura correta (gabarito) de um gráfico, a partir do JSON
  POST /api/renderizar/          -> desenha o gráfico (PNG base64) a partir do JSON
Documentação interativa: http://localhost:8005/docs
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app import catalogo, config
from app.conhecimento import dominios_disponiveis
from app.contrato import DadosGrafico, ModeloInfo, PedidoExplicacao, RespostaExplicacao, TipoGrafico
from app.extracao import ErroExtracao
from app.grafo import ErroEntrada, explicar
from app.llm import ErroLLM
from app.referencia import construir_referencia
from app.renderizacao import renderizar_png_base64

app = FastAPI(
    title="narrative-service",
    description="Explicações narrativas de gráficos SHAP e LIME com LLM + RAG",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=config.ORIGENS_CORS, allow_methods=["*"], allow_headers=["*"]
)


@app.get("/api/health/")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/dominios/")
def dominios() -> dict:
    return {"dominios": dominios_disponiveis()}


@app.get("/api/llm/")
def llms() -> dict:
    """LLMs padrão (do .env) e o catálogo de llms.json, com a disponibilidade de cada um."""
    visao = config.llm_visao_padrao()
    return {
        "texto": config.llm_texto_padrao().rotulo,
        "visao": visao.rotulo if visao else None,
        "max_retentativas": config.MAX_RETENTATIVAS,
        "modelos": catalogo.listar(),
    }


@app.post("/api/explicar/", response_model=RespostaExplicacao)
def explicar_endpoint(pedido: PedidoExplicacao) -> RespostaExplicacao:
    try:
        return explicar(pedido)
    except ErroEntrada as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (ErroLLM, ErroExtracao) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


class PedidoGrafico(BaseModel):
    tipo_grafico: TipoGrafico
    modelo: ModeloInfo
    grafico: DadosGrafico
    max_display: int = 10


@app.post("/api/referencia/")
def referencia(pedido: PedidoGrafico) -> dict:
    return construir_referencia(pedido.grafico, pedido.modelo)


@app.post("/api/renderizar/")
def renderizar(pedido: PedidoGrafico) -> dict:
    try:
        imagem = renderizar_png_base64(pedido.tipo_grafico, pedido.grafico, pedido.modelo, pedido.max_display)
    except Exception as exc:  # erro de desenho do matplotlib/shap
        raise HTTPException(status_code=500, detail=f"Falha ao desenhar o gráfico: {exc}") from exc
    return {"image_base64": imagem}
