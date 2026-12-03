"""Gera os casos de teste do protocolo de avaliação (seção 3.2.1 do TCC).

Para cada modelo do MediDec (mortalidade e extubação), escolhe pacientes de alto e de
baixo risco e produz, para cada tipo de gráfico (SHAP Waterfall e LIME), uma pasta com:
    caso.json        -> o pedido no contrato do serviço (modelo + dados exatos do gráfico)
    imagem.png       -> o gráfico desenhado a partir desses mesmos dados
    referencia.json  -> a leitura correta do gráfico (seção 3.2.2), gerada antes dos pipelines

Os SHAP são calculados como no MediDec (TreeExplainer sobre o booster, em log-odds).
O LIME ainda não existe no MediDec; aqui ele é calculado com a biblioteca lime sobre a
base transformada do modelo, só para produzir os casos de teste.

ATENÇÃO (ética, seção 3.2.7): as bases vêm do MIMIC-IV. Os casos não levam identificador
de paciente, mas só devem ser enviados a provedores de LLM que não retenham as
requisições nem as usem para treino, ou a modelos locais (Ollama).

Uso (a partir da pasta narrative-service):
    .venv/bin/python ferramentas/gerar_casos_teste.py --saida casos_teste
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from lime.lime_tabular import LimeTabularExplainer

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from app.contrato import Contribuicao, DadosGrafico, ModeloInfo  # noqa: E402
from app.referencia import construir_referencia  # noqa: E402
from app.renderizacao import renderizar_png_base64  # noqa: E402

MODELOS = {
    "mortalidade": {"pasta": "mortalidade", "csv": "mortalidade_transformado_v4.csv", "desfavoravel": True},
    "evm": {"pasta": "evm", "csv": "EVM_transformado_v4.csv", "desfavoravel": False},
}
COLUNAS_FORA = {"idPaciente", "cDesfechoEmUTI", "cSucessoExtubacao"}


def carregar(ps: Path, nome: str):
    cfg = MODELOS[nome]
    pasta = ps / "files" / "prediction_models" / cfg["pasta"]
    meta = json.loads((pasta / "metadata.json").read_text())
    features = [c["id"] for c in meta["campos_modelo"] if c.get("tipo") != "metadado"]
    booster = xgb.Booster()
    booster.load_model(str(pasta / meta["rotaModelo"].split("/")[-1]))
    df = pd.read_csv(pasta / cfg["csv"])
    X = df[features].astype(float)
    modelo = ModeloInfo(
        id=meta["idModelo"],
        nome=meta["nomeModelo"],
        classe_positiva=meta["classes"]["1"],
        classe_negativa=meta["classes"]["0"],
        classe_positiva_desfavoravel=cfg["desfavoravel"],
        threshold=meta["threshold_operacional"],
    )
    return booster, X, modelo


def escolher_casos(prob: np.ndarray, X: pd.DataFrame, modelo: ModeloInfo, limitrofes: bool) -> dict[str, int]:
    """Alto e baixo risco: o paciente mediano de cada lado do limiar (sem valores ausentes,
    para o LIME funcionar). Limítrofe: o mais próximo do limiar."""
    completos = X.notna().all(axis=1).to_numpy()
    acima = np.where(completos & (prob >= modelo.threshold))[0]
    abaixo = np.where(completos & (prob < modelo.threshold))[0]

    def mediano(idx):
        return int(idx[np.argsort(prob[idx])[len(idx) // 2]])

    # "Risco" segue o desfecho ruim: na extubação, alto risco = baixa chance de sucesso.
    alto, baixo = (mediano(acima), mediano(abaixo)) if modelo.classe_positiva_desfavoravel else (mediano(abaixo), mediano(acima))
    casos = {"alto_risco": alto, "baixo_risco": baixo}
    if limitrofes:
        idx = np.where(completos)[0]
        casos["limitrofe"] = int(idx[np.argmin(np.abs(prob[idx] - modelo.threshold))])
    return casos


def dados_shap(explainer, X: pd.DataFrame, i: int, prob: float, modelo: ModeloInfo) -> DadosGrafico:
    linha = X.iloc[[i]].to_numpy()
    valores = explainer.shap_values(linha)[0]
    return DadosGrafico(
        metodo="shap",
        escala="log_odds",
        valor_base=float(np.ravel(explainer.expected_value)[0]),
        probabilidade=round(float(prob), 4),
        classe_prevista=modelo.classe_positiva if prob >= modelo.threshold else modelo.classe_negativa,
        contribuicoes=[
            Contribuicao(variavel=f, contribuicao=round(float(v), 4), valor=_valor(X.iloc[i][f]))
            for f, v in zip(X.columns, valores)
        ],
    )


def dados_lime(booster, X: pd.DataFrame, i: int, prob: float, modelo: ModeloInfo, n: int) -> tuple[DadosGrafico, dict]:
    treino = X.fillna(X.median())
    categoricas = [j for j, f in enumerate(X.columns) if f.startswith("c")]
    explainer = LimeTabularExplainer(
        treino.to_numpy(),
        feature_names=list(X.columns),
        class_names=[modelo.classe_negativa, modelo.classe_positiva],
        categorical_features=categoricas,
        discretize_continuous=True,
        mode="classification",
        random_state=42,
    )

    def prever(matriz):
        p = booster.predict(xgb.DMatrix(pd.DataFrame(matriz, columns=X.columns)))
        return np.column_stack([1 - p, p])

    exp = explainer.explain_instance(treino.iloc[i].to_numpy(), prever, num_features=n, labels=(1,))
    contribs = []
    for (j, peso), (condicao, _) in zip(exp.as_map()[1], exp.as_list(label=1)):
        f = X.columns[j]
        contribs.append(
            Contribuicao(variavel=f, contribuicao=round(float(peso), 4), valor=_valor(X.iloc[i][f]), condicao=condicao)
        )
    dados = DadosGrafico(
        metodo="lime",
        escala="bruta",
        valor_base=round(float(exp.intercept[1]), 4),
        valor_previsto=round(float(exp.local_pred[0]), 4),
        probabilidade=round(float(prob), 4),
        classe_prevista=modelo.classe_positiva if prob >= modelo.threshold else modelo.classe_negativa,
        contribuicoes=contribs,
    )
    return dados, {"r2_modelo_substituto": round(float(exp.score), 4)}


def _valor(v):
    if pd.isna(v):
        return None
    v = float(v)
    return int(v) if v.is_integer() else round(v, 4)


def salvar(pasta: Path, tipo: str, modelo: ModeloInfo, dados: DadosGrafico, extra: dict) -> None:
    pasta.mkdir(parents=True, exist_ok=True)
    caso = {
        "tipo_grafico": tipo,
        "dominio": "medidec",
        "modelo": modelo.model_dump(),
        "grafico": dados.model_dump(exclude_none=False),
    }
    (pasta / "caso.json").write_text(json.dumps(caso, ensure_ascii=False, indent=2))
    ref = construir_referencia(dados, modelo) | extra
    (pasta / "referencia.json").write_text(json.dumps(ref, ensure_ascii=False, indent=2))
    import base64

    (pasta / "imagem.png").write_bytes(base64.b64decode(renderizar_png_base64(tipo, dados, modelo)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prediction-service", type=Path, default=RAIZ.parent / "prediction_service")
    parser.add_argument("--saida", type=Path, default=RAIZ / "casos_teste")
    parser.add_argument("--modelos", nargs="+", default=list(MODELOS), choices=list(MODELOS))
    parser.add_argument("--limitrofes", action="store_true", help="inclui um caso perto do limiar")
    parser.add_argument("--variaveis-lime", type=int, default=10)
    args = parser.parse_args()

    for nome in args.modelos:
        booster, X, modelo = carregar(args.prediction_service, nome)
        prob = booster.predict(xgb.DMatrix(X))
        explainer = shap.TreeExplainer(booster)
        for risco, i in escolher_casos(prob, X, modelo, args.limitrofes).items():
            shap_dados = dados_shap(explainer, X, i, prob[i], modelo)
            # Conferência da aditividade: E[f(X)] + soma(SHAP) deve ser o logito da probabilidade.
            logito = float(np.log(prob[i] / (1 - prob[i])))
            assert abs(shap_dados.valor_previsto - logito) < 1e-2, (shap_dados.valor_previsto, logito)
            salvar(args.saida / f"{nome}_{risco}_shap_waterfall", "shap_waterfall", modelo, shap_dados, {})
            lime_dados, extra = dados_lime(booster, X, i, prob[i], modelo, args.variaveis_lime)
            salvar(args.saida / f"{nome}_{risco}_lime", "lime", modelo, lime_dados, extra)
            print(f"{nome:12s} {risco:12s} p={prob[i]:.3f}  -> 2 gráficos")
    print(f"Casos gravados em {args.saida}")


if __name__ == "__main__":
    main()
