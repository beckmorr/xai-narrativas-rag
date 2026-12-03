"""Gera os casos da avaliação técnica (seção 3.2.1 do TCC): modelo de mortalidade, 1 VP e 1 VN, mais o global.

    VP: paciente informado na variável de ambiente ID_VP (idPaciente da base do MediDec), que
        evoluiu para óbito e teve probabilidade acima do limiar (0,12).
    VN: o paciente mediano, em probabilidade, entre os que sobreviveram, ficaram abaixo do
        limiar e não têm valores ausentes (exigência do LIME).
Para cada paciente, gera o SHAP Waterfall e o LIME pelo mesmo caminho de gerar_casos_teste.py.

Gráfico global: a imagem é a do MediDec (shap_bar_importance_mortalidade.png), a mesma que a
descrição fixa do MediDec explica. O MediDec não exporta os números desse gráfico, e o conjunto
de teste usado para gerá-lo não pôde ser reproduzido. Por isso o JSON é reconstruído a partir da
imagem de forma determinística: o comprimento de cada barra é medido em pixels e convertido em
|SHAP| médio por uma reta ajustada aos 5 valores publicados no metadata.json do MediDec
(0,7037; 0,3246; 0,2645; 0,2405; 0,2201). O erro da reta nesses 5 pontos é impresso no fim.

Gráfico global da avaliação = SHAP Summary (beeswarm) do MediDec (shap_summary_mortalidade.png),
por pedido da orientadora. Ele tem as mesmas 20 variáveis, na mesma ordem, do gráfico de barras,
porque as duas ordens vêm do |SHAP| médio. O JSON também é reconstruído da imagem:
  * importância (contribuicao): a mesma |SHAP| média reconstruída do gráfico de barras;
  * minimo e maximo: o ponto mais à esquerda e o mais à direita de cada linha, convertidos em
    valor SHAP pelos ticks do eixo (-1,0 a 2,0) e descontado o raio do ponto (RAIO_PONTO). O
    raio foi escolhido para reproduzir os extremos publicados no metadata.json para
    nMediaKcalKgDia_3d (-0,54 e +0,97), que entram exatos;
  * sentido: correlação, nos pixels coloridos da linha, entre a posição horizontal e a cor
    (azul = valor baixo, vermelho = valor alto). Correlação > +0,3 = valores altos aumentam a saída;
    < -0,3 = valores altos a reduzem; entre os dois = misto.

Saída: avaliacao/caderno/casos/<id>/ com caso.json, imagem.png e referencia.json.

Uso (a partir da pasta narrative-service):
    .venv/bin/python ferramentas/gerar_casos_avaliacao.py [--so-global]
"""

from __future__ import annotations

import os
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "ferramentas"))

import gerar_casos_teste as G  # noqa: E402
from app.contrato import Contribuicao, DadosGrafico  # noqa: E402
from app.referencia import construir_referencia  # noqa: E402

PS = RAIZ.parent / "prediction_service"
SAIDA = RAIZ / "avaliacao" / "caderno" / "casos"
ID_VP = int(os.environ["ID_VP"])  # idPaciente do verdadeiro positivo (não versionado)
IMAGEM_GLOBAL = PS / "static" / "graphs" / "mortalidade" / "shap_bar_importance_mortalidade.png"
# Ordem das barras, de cima para baixo, como escrita no eixo do gráfico do MediDec.
VARIAVEIS_GLOBAL = [
    "nPropDiasVM", "nPropDiasUreiaHiper", "cFaixaEtaria", "nPropDiasBHPositivo", "nMediaKcalKgDia_3d",
    "nPropDiasLactatoHiper", "nPropDiasPHHipo", "nPropDiasSemUsoNora", "nMediaKcalKgDia", "nPropDiasSodioHiper",
    "nPropDiasCreatininaHiper", "cDiasEmUTI", "nPropDiasWBCHiper", "cFreqFosfatAlcalinaHiper",
    "nPropDiasTempCorpElevada", "cTendenciaBH72h", "nPropDiasPAMHiper", "cFreqASTHiper", "cInicioVM",
    "nPropDiasMagnesioHiper",
]
PUBLICADOS = [0.7037, 0.3246, 0.2645, 0.2405, 0.2201]  # metadata.json do MediDec (descrição do shap_bar)
IMAGEM_BEESWARM = PS / "static" / "graphs" / "mortalidade" / "shap_summary_mortalidade.png"
TICKS_BEESWARM = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]  # rótulos do eixo horizontal, da esquerda para a direita
RAIO_PONTO = 0.025  # em unidades SHAP
EXTREMOS_PUBLICADOS = {"nMediaKcalKgDia_3d": (-0.54, 0.97)}  # metadata.json do MediDec (descrição do shap_summary)


def medir_barras(caminho: Path) -> list[int]:
    """Extremidade direita (pixel) de cada barra azul, de cima para baixo."""
    im = np.asarray(Image.open(caminho).convert("RGB")).astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    azul = (b > 150) & (r < 120) & (g > 100) & (g < 160)
    linhas = np.where(azul.any(axis=1))[0]
    grupos, ini, ant = [], linhas[0], linhas[0]
    for y in linhas[1:]:
        if y != ant + 1:
            grupos.append((ini, ant))
            ini = y
        ant = y
    grupos.append((ini, ant))
    return [int(np.where(azul[(a + z) // 2])[0].max()) for a, z in grupos]


def caso_global(modelo) -> DadosGrafico:
    fins = medir_barras(IMAGEM_GLOBAL)
    assert len(fins) == len(VARIAVEIS_GLOBAL), f"{len(fins)} barras encontradas"
    a, b = np.polyfit(fins[:5], PUBLICADOS, 1)
    erro = max(abs(a * x + b - v) for x, v in zip(fins[:5], PUBLICADOS))
    print(f"global: reta |SHAP| = {a:.6f}·pixel {b:+.4f}; erro máximo nos 5 valores publicados = {erro:.4f}")
    valores = [round(float(a * x + b), 4) for x in fins]
    valores[:5] = PUBLICADOS  # os 5 publicados entram exatos
    return DadosGrafico(metodo="shap", escala="log_odds",
                        contribuicoes=[Contribuicao(variavel=v, contribuicao=c) for v, c in zip(VARIAVEIS_GLOBAL, valores)])


def _grupos(indices) -> list[tuple[int, int]]:
    grupos, ini, ant = [], indices[0], indices[0]
    for i in indices[1:]:
        if i > ant + 3:
            grupos.append((ini, ant))
            ini = i
        ant = i
    grupos.append((ini, ant))
    return grupos


def caso_beeswarm(modelo) -> DadosGrafico:
    im = np.asarray(Image.open(IMAGEM_BEESWARM).convert("RGB")).astype(int)
    r, b = im[..., 0], im[..., 2]
    escuro = (im < 80).all(axis=-1)
    largura = im.shape[1]
    eixo = next(y for y in range(im.shape[0]) if escuro[y, largura // 3 : largura * 6 // 7].sum() > largura // 3)
    # Ticks: traços escuros logo abaixo do eixo; os primeiros são os do eixo horizontal.
    cols = np.where(escuro[eixo + 3 : eixo + 15].any(axis=0))[0]
    ticks = [(a + z) / 2 for a, z in _grupos(list(cols))][: len(TICKS_BEESWARM)]
    a, b0 = np.polyfit(ticks, TICKS_BEESWARM, 1)
    x_min, x_max = int(ticks[0] - 0.3 / a), int(ticks[-1] + 0.3 / a)  # a área dos pontos (com folga)

    colorido = (im.max(axis=-1) - im.min(axis=-1)) > 90
    colorido[:, :x_min] = False
    colorido[:, x_max:] = False
    colorido[eixo - 5 :] = False
    linhas = _grupos(list(np.where(colorido.any(axis=1))[0]))
    assert len(linhas) == len(VARIAVEIS_GLOBAL), f"{len(linhas)} linhas encontradas"

    importancia = {c.variavel: c.contribuicao for c in caso_global(modelo).contribuicoes}
    contribs = []
    for v, (y0, y1) in zip(VARIAVEIS_GLOBAL, linhas):
        mascara = colorido[y0 : y1 + 1]
        xs = np.where(mascara)[1]
        cor = (r[y0 : y1 + 1][mascara] - b[y0 : y1 + 1][mascara] + 255) / 510  # 0 = azul, 1 = vermelho
        corr = float(np.corrcoef(xs, cor)[0, 1])
        minimo = round(float(a * xs.min() + b0) + RAIO_PONTO, 2)
        maximo = round(float(a * xs.max() + b0) - RAIO_PONTO, 2)
        minimo, maximo = EXTREMOS_PUBLICADOS.get(v, (minimo, maximo))
        sentido = "altos_aumentam" if corr > 0.3 else "altos_reduzem" if corr < -0.3 else "misto"
        print(f"beeswarm: {v:26s} {minimo:+.2f} a {maximo:+.2f}  correlação cor×posição {corr:+.2f} -> {sentido}")
        contribs.append(Contribuicao(variavel=v, contribuicao=importancia[v], minimo=minimo, maximo=maximo,
                                     sentido=sentido))
    return DadosGrafico(metodo="shap", escala="log_odds", contribuicoes=contribs)


def gravar(pasta: Path, tipo: str, modelo, dados: DadosGrafico, extra: dict, imagem: Path | None = None) -> None:
    if imagem is None:
        G.salvar(pasta, tipo, modelo, dados, extra)
        return
    pasta.mkdir(parents=True, exist_ok=True)
    caso = {"tipo_grafico": tipo, "dominio": "medidec", "modelo": modelo.model_dump(),
            "grafico": dados.model_dump(exclude_none=False)}
    (pasta / "caso.json").write_text(json.dumps(caso, ensure_ascii=False, indent=2))
    (pasta / "referencia.json").write_text(json.dumps(construir_referencia(dados, modelo) | extra,
                                                      ensure_ascii=False, indent=2))
    shutil.copy(imagem, pasta / "imagem.png")


def gravar_global(modelo) -> None:
    # O gráfico de barras (global_top20) saiu da avaliação; o caso antigo fica em casos_sem_uso/.
    gravar(SAIDA / "global_beeswarm", "shap_beeswarm", modelo, caso_beeswarm(modelo), {}, imagem=IMAGEM_BEESWARM)


def main() -> None:
    booster, X, modelo = G.carregar(PS, "mortalidade")
    df = pd.read_csv(PS / "files" / "prediction_models" / "mortalidade" / "mortalidade_transformado_v4.csv")
    y = df["cDesfechoEmUTI"].to_numpy()
    prob = booster.predict(xgb.DMatrix(X))
    completos = X.notna().all(axis=1).to_numpy()

    i_vp = int(df.index[df["idPaciente"] == ID_VP][0])
    assert y[i_vp] == 1 and prob[i_vp] >= modelo.threshold and completos[i_vp], f"{ID_VP} deixou de ser VP"
    vn = np.where(completos & (y == 0) & (prob < modelo.threshold))[0]
    i_vn = int(vn[np.argsort(prob[vn])[len(vn) // 2]])

    explainer = shap.TreeExplainer(booster)
    resumo = {}
    for rotulo, i in (("P1", i_vp), ("P2", i_vn)):
        sd = G.dados_shap(explainer, X, i, prob[i], modelo)
        gravar(SAIDA / f"{rotulo}_waterfall", "shap_waterfall", modelo, sd, {})
        ld, extra = G.dados_lime(booster, X, i, prob[i], modelo, 10)
        gravar(SAIDA / f"{rotulo}_lime", "lime", modelo, ld, extra)
        resumo[rotulo] = {"tipo": "VP" if rotulo == "P1" else "VN", "probabilidade": round(float(prob[i]), 4),
                          "classe_prevista": sd.classe_prevista, "desfecho_real": "Óbito" if y[i] else "Sobrevida"}
        print(rotulo, resumo[rotulo])

    gravar_global(modelo)
    (SAIDA / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2))
    print("casos em", SAIDA)


if __name__ == "__main__":
    if "--so-global" in sys.argv:  # refaz só o caso global, sem mexer nos casos dos pacientes
        gravar_global(G.carregar(PS, "mortalidade")[2])
    else:
        main()
