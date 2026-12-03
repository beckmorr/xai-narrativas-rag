"""Contrato de entrada e saída do serviço.

O contrato é genérico: descreve um gráfico SHAP Waterfall, LIME, de importância global SHAP (barras)
ou SHAP Summary (beeswarm) de qualquer modelo de classificação binária, sem nada específico do MediDec. Uma ferramenta
que queira usar o serviço só precisa converter os próprios dados para este formato
(o MediDec faz isso em app-interface/src/integration/controladorDeExplicacaoNarrativa.ts).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

TipoGrafico = Literal["shap_waterfall", "lime", "shap_global", "shap_beeswarm"]
# Gráficos que descrevem o modelo no conjunto de pacientes, e não um paciente.
GLOBAIS = {"shap_global", "shap_beeswarm"}
Sentido = Literal["altos_aumentam", "altos_reduzem", "misto"]
Pipeline = Literal["json", "imagem"]


class Contribuicao(BaseModel):
    variavel: str = Field(description="Nome/identificador da variável, como aparece no gráfico.")
    contribuicao: float = Field(
        description="Valor SHAP da variável, peso da condição no LIME ou, nos gráficos globais "
        "(barras e beeswarm), a importância média |SHAP| da variável no conjunto de pacientes."
    )
    valor: float | str | None = Field(default=None, description="Valor observado no paciente.")
    condicao: str | None = Field(
        default=None, description="Só no LIME: a condição exibida, ex. 'nPropDiasVM > 0.50'."
    )
    minimo: float | None = Field(
        default=None, description="Só no beeswarm: menor valor SHAP da variável entre os pacientes."
    )
    maximo: float | None = Field(
        default=None, description="Só no beeswarm: maior valor SHAP da variável entre os pacientes."
    )
    sentido: Sentido | None = Field(
        default=None,
        description="Só no beeswarm: relação entre o valor da variável e a saída do modelo. "
        "'altos_aumentam' = valores altos da variável empurram a saída para a classe positiva "
        "(pontos vermelhos à direita); 'altos_reduzem' = o contrário; 'misto' = sem sentido único.",
    )


class ModeloInfo(BaseModel):
    """O que o modelo prevê. Não contém valores do paciente (vai para as duas vias)."""

    id: str | None = None
    nome: str
    classe_positiva: str = Field("classe 1", description="Desfecho da classe 1 (saída do modelo).")
    classe_negativa: str = Field("classe 0", description="Desfecho da classe 0.")
    classe_positiva_desfavoravel: bool = Field(
        True,
        description="True se a classe 1 é o desfecho ruim (ex.: óbito). Define se contribuição "
        "positiva significa aumento ou redução de risco.",
    )
    threshold: float | None = Field(None, description="Limiar operacional de probabilidade.")


class DadosGrafico(BaseModel):
    """Os números que geraram o gráfico (o 'JSON exportado' do TCC)."""

    metodo: Literal["shap", "lime"]
    escala: Literal["log_odds", "probabilidade", "bruta"] = Field(
        "log_odds", description="Escala da saída do SHAP. TreeExplainer em XGBoost usa log-odds."
    )
    valor_base: float | None = Field(
        None, description="SHAP: valor esperado E[f(X)]. LIME: intercepto do modelo substituto."
    )
    valor_previsto: float | None = Field(
        None, description="SHAP: f(x), saída do modelo para o paciente (na mesma escala)."
    )
    probabilidade: float | None = Field(None, ge=0, le=1, description="Probabilidade da classe 1.")
    classe_prevista: str | None = None
    contribuicoes: list[Contribuicao] = Field(min_length=1)

    @model_validator(mode="after")
    def _completar_valor_previsto(self) -> "DadosGrafico":
        # No SHAP, f(x) = E[f(X)] + soma das contribuições (propriedade aditiva).
        if self.metodo == "shap" and self.valor_previsto is None and self.valor_base is not None:
            self.valor_previsto = self.valor_base + sum(c.contribuicao for c in self.contribuicoes)
        return self


class ConfigLLMPedido(BaseModel):
    provedor: str | None = None
    modelo: str | None = None


class PedidoExplicacao(BaseModel):
    pipeline: Pipeline = "json"
    tipo_grafico: TipoGrafico
    dominio: str | None = Field(
        None, description="Pasta em conhecimento/dominios/ com o glossário da ferramenta."
    )
    modelo: ModeloInfo
    grafico: DadosGrafico | None = Field(
        None,
        description="Pipeline json: fonte da explicação (obrigatório). Pipeline imagem: usado "
        "apenas como gabarito para medir a fidelidade da extração; nunca é enviado ao LLM.",
    )
    imagem_base64: str | None = Field(None, description="PNG/JPEG do gráfico (pipeline imagem).")
    descricoes_variaveis: dict[str, str] = Field(
        default_factory=dict,
        description="Glossário avulso enviado pelo cliente, para domínios sem pasta própria.",
    )
    llm: ConfigLLMPedido | None = Field(None, description="Troca o LLM só nesta requisição.")
    usar_rag: bool = Field(
        True,
        description="False gera a linha de base sem RAG da avaliação (seção 3.2): mesmo prompt, LLM e "
        "verificação, mas sem documentos recuperados e sem o glossário nos dados do gráfico.",
    )


class Fonte(BaseModel):
    id: str
    titulo: str
    estrategia: Literal["exata", "fixa", "similaridade"]
    score: float | None = None


class Verificacao(BaseModel):
    aprovada: bool
    problemas: list[str]
    tentativas: int


class RespostaExplicacao(BaseModel):
    explicacao: str
    fontes: list[Fonte]
    modelo_llm: str
    pipeline: Pipeline
    tipo_grafico: TipoGrafico
    verificacao: Verificacao
    dados_usados: DadosGrafico | None = Field(
        None, description="Os dados que embasaram o texto: o JSON recebido ou o extraído da imagem."
    )
    avaliacao_extracao: dict | None = Field(
        None, description="Só no pipeline imagem com gabarito: erro da leitura do gráfico."
    )
    tempo_ms: int
