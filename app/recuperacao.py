"""Etapa de recuperação (retrieval) do RAG — seção 3.1.4 do TCC.

Combina três estratégias:
  1. busca EXATA da definição de cada variável citada no gráfico (pelo id);
  2. inclusão de documentos FIXOS: guia de leitura do tipo de gráfico, fundamentos do
     método, escala log-odds (se for o caso), contexto do modelo e salvaguardas;
  3. busca por SIMILARIDADE de cosseno entre vetores TF-IDF, que acrescenta poucos
     documentos gerais (TOP_K_SIMILARIDADE, inicialmente 2) sem modelos de embedding.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import TOP_K_SIMILARIDADE
from app.conhecimento import BaseConhecimento, Documento
from app.contrato import Contribuicao, DadosGrafico, ModeloInfo, TipoGrafico

DOCS_FIXOS_POR_GRAFICO = {
    "shap_waterfall": ["guia_shap_waterfall", "metodo_shap"],
    "lime": ["guia_lime", "metodo_lime"],
    "shap_global": ["guia_shap_global", "metodo_shap"],
    "shap_beeswarm": ["guia_shap_beeswarm", "metodo_shap"],
}
SALVAGUARDAS = ["salvaguardas_uso_seguro", "salvaguardas_erros_comuns"]


@dataclass
class DocumentoRecuperado:
    doc: Documento
    estrategia: str  # "exata" | "fixa" | "similaridade"
    score: float | None = None


def recuperar(
    base: BaseConhecimento,
    tipo_grafico: TipoGrafico,
    modelo: ModeloInfo,
    dados: DadosGrafico,
    visiveis: list[Contribuicao],
    descricoes_extras: dict[str, str] | None = None,
) -> list[DocumentoRecuperado]:
    """`visiveis` são as variáveis que aparecem no gráfico (as agrupadas em "outras N
    variáveis" não entram, para o prompt não crescer com definições que o leitor não vê)."""
    recuperados: list[DocumentoRecuperado] = []
    usados: set[str] = set()

    def adicionar(doc: Documento | None, estrategia: str, score: float | None = None) -> None:
        if doc and doc.id not in usados:
            usados.add(doc.id)
            recuperados.append(DocumentoRecuperado(doc, estrategia, score))

    # 1) Busca exata: uma definição para cada variável citada no gráfico.
    for c in visiveis:
        doc = base.buscar_exato(c.variavel, modelo.id)
        if doc is None and descricoes_extras and c.variavel in descricoes_extras:
            doc = Documento(
                id=c.variavel,
                titulo=c.variavel,
                texto=f"{c.variavel}: {descricoes_extras[c.variavel]}",
                tipo="variavel",
            )
        adicionar(doc, "exata")

    # 2) Documentos fixos.
    fixos = list(DOCS_FIXOS_POR_GRAFICO[tipo_grafico])
    if dados.metodo == "shap" and dados.escala == "log_odds":
        fixos.append("escala_log_odds")
    if modelo.id:
        fixos.append(f"modelo:{modelo.id}")
    fixos += SALVAGUARDAS
    for doc_id in fixos:
        adicionar(base.buscar_exato(doc_id), "fixa")

    # 3) Similaridade TF-IDF, só sobre documentos gerais (métodos, guias, contexto),
    #    porque as variáveis já vieram pela busca exata.
    titulos = [d.doc.titulo for d in recuperados if d.doc.tipo == "variavel"]
    consulta = " ".join(
        [tipo_grafico.replace("_", " "), dados.metodo, modelo.nome, modelo.classe_positiva, *titulos]
    )
    # O contexto de OUTROS modelos do mesmo domínio nunca é relevante.
    outros_modelos = {d.id for d in base.documentos if d.tipo == "modelo"}
    for doc, score in base.buscar_similares(
        consulta,
        TOP_K_SIMILARIDADE,
        excluir=usados | outros_modelos,
        tipos={"metodo", "guia_grafico", "salvaguarda", "modelo", "geral"},
    ):
        adicionar(doc, "similaridade", round(score, 4))

    return recuperados


def rotulo_variavel(base: BaseConhecimento, variavel: str, modelo_id: str | None) -> str | None:
    doc = base.buscar_exato(variavel, modelo_id)
    return doc.titulo if doc and doc.tipo == "variavel" else None


def decodificar_valor(base: BaseConhecimento, variavel: str, valor, modelo_id: str | None) -> str:
    """Valor observado em texto, com o rótulo do código quando a variável é categórica."""
    if valor is None or valor == "":
        return "não informado"
    doc = base.buscar_exato(variavel, modelo_id)
    if doc and doc.codigos:
        try:
            chave = str(int(float(valor)))
        except (TypeError, ValueError):
            chave = str(valor)
        if chave in doc.codigos:
            return f"{valor} ({doc.codigos[chave]})"
    return str(valor)
