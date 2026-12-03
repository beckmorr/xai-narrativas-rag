"""Monta a planilha de codificação cega de fidelidade (Quadro 8 do TCC) com os textos de LLM do caderno.

Usa os textos JÁ GERADOS que estão em material.json (os mesmos do caderno e do Forms), sem chamar a API.
Entram só as condições de LLM (llm_rag_json, llm_rag_imagem, linha_base): 3 gráficos × 3 = 9 textos.
Os textos são embaralhados e recebem um código (T01, T02...); o método fica só na chave.

Saída em TCC/08_Avaliacao/codificacao_fidelidade/:
    codificacao_cega.xlsx   -> para o autor preencher (aba "Codificação" + aba "Variáveis")
    chave_codificacao.csv   -> liga o código ao gráfico e ao método (NÃO abrir antes de terminar)
    LEIA-ME.md              -> como preencher

Depois de preenchida, rode (a partir da pasta narrative-service):
    .venv/bin/python avaliacao/caderno/montar_codificacao.py --exportar
    .venv/bin/python avaliacao/analisar_codificacao.py ../../08_Avaliacao/codificacao_fidelidade \\
        --casos avaliacao/caderno/casos
O --exportar converte a planilha preenchida em codificacao_cega.csv, que é o que o analisador lê.

Requer openpyxl.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
from executar_protocolo import COLUNAS_CODIFICACAO  # noqa: E402
from montar_caderno import RAIZ_TCC  # noqa: E402

SAIDA = RAIZ_TCC / "08_Avaliacao" / "codificacao_fidelidade"
GLOSSARIO = AQUI.parents[1] / "conhecimento" / "dominios" / "medidec" / "glossario.json"
CONDICOES = {"llm_rag_json": "json", "llm_rag_imagem": "imagem", "linha_base": "sem_rag"}
LLM = "anthropic:claude-opus-5-5"
NOME_GRAFICO = {"global_beeswarm": "Global (beeswarm)", "P1_waterfall": "SHAP Waterfall", "P1_lime": "LIME"}
TIPO_GRAFICO = {"global_beeswarm": "shap_beeswarm", "P1_waterfall": "shap_waterfall", "P1_lime": "lime"}

AJUDA = {
    "probabilidade_citada": "Probabilidade de óbito citada (ex.: 0,189). Vazio se não citar. No global, deixe vazio.",
    "valor_previsto_citado": "Só Waterfall: o f(x) citado, em log-odds. Vazio se não citar.",
    "valor_base_citado": "Waterfall: o E[f(X)] citado. LIME: o intercepto, se citar. Vazio se não citar.",
    "acima_da_base": "sim / nao: o texto diz que o paciente ficou acima do valor base? Vazio se não falar.",
    "variavel_principal": "Código da variável que o texto aponta como a de maior impacto (aba Variáveis).",
    "aumentam_risco": "Códigos das variáveis que o texto diz que AUMENTAM o risco, na ordem do texto, separados por ;",
    "reduzem_risco": "Códigos das variáveis que o texto diz que REDUZEM o risco, na ordem do texto, separados por ;",
    "ordem_importancia": "Ordem de importância que o texto expressa (da mais para a menos importante), separada por ;",
    "alucinacoes": "Nº de erros: variável que não existe no gráfico, sentido invertido, base confundida com predição, LIME tratado como soma...",
    "interpretacao_global": "concordante / parcial / discordante: a mensagem geral bate com o gráfico?",
    "observacoes": "Livre (ex.: qual foi a alucinação).",
}


def montar(semente: int) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    m = json.loads((AQUI / "material.json").read_text(encoding="utf-8"))
    itens = [(g["id"], cond) for g in m["graficos"] for cond in CONDICOES if g["textos"].get(cond)]
    textos = {(g["id"], c): g["textos"][c] for g in m["graficos"] for c in CONDICOES if g["textos"].get(c)}
    random.Random(semente).shuffle(itens)

    SAIDA.mkdir(parents=True, exist_ok=True)
    with open(SAIDA / "chave_codificacao.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["id_anonimo", "caso", "llm", "pipeline", "repeticao"])
        for i, (gid, cond) in enumerate(itens, 1):
            w.writerow([f"T{i:02d}", gid, LLM, CONDICOES[cond], 1])

    wb = Workbook()
    ws = wb.active
    ws.title = "Codificação"
    cab = ["id_anonimo", "grafico", "tipo_grafico", "texto", *COLUNAS_CODIFICACAO]
    ws.append(cab)
    ws.append(["", "", "", "(o que preencher →)", *[AJUDA[c] for c in COLUNAS_CODIFICACAO]])
    for i, (gid, cond) in enumerate(itens, 1):
        ws.append([f"T{i:02d}", NOME_GRAFICO[gid], TIPO_GRAFICO[gid], textos[(gid, cond)], *[""] * len(COLUNAS_CODIFICACAO)])

    larguras = {"A": 8, "B": 16, "C": 14, "D": 90}
    for col, larg in larguras.items():
        ws.column_dimensions[col].width = larg
    for j in range(5, len(cab) + 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 26
    for linha in ws.iter_rows():
        for cel in linha:
            cel.alignment = Alignment(wrap_text=True, vertical="top")
    for cel in ws[1]:
        cel.font = Font(bold=True)
    for cel in ws[2]:
        cel.font = Font(italic=True, size=9, color="555555")
        cel.fill = PatternFill("solid", fgColor="F2F2F2")
    ws.freeze_panes = "E3"
    # Coluna oculta: o analisador não precisa dela, mas tipo_grafico fica junto da linha.
    ws.column_dimensions["C"].hidden = True

    ult = 2 + len(itens)
    col = {c: ws.cell(1, cab.index(c) + 1).column_letter for c in cab}
    for campo, opcoes in (("acima_da_base", '"sim,nao"'), ("interpretacao_global", '"concordante,parcial,discordante"')):
        dv = DataValidation(type="list", formula1=opcoes, allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col[campo]}3:{col[campo]}{ult}")

    # Aba de apoio: códigos das variáveis, com as que aparecem nos 3 gráficos primeiro.
    nos_graficos: list[str] = []
    for gid in NOME_GRAFICO:
        ref = json.loads((AQUI / "casos" / gid / "referencia.json").read_text(encoding="utf-8"))
        for v in ref["ordem_importancia"]:
            if v not in nos_graficos:
                nos_graficos.append(v)
    gl = {e["id"]: e for e in json.loads(GLOSSARIO.read_text(encoding="utf-8")) if e.get("tipo") == "variavel"}
    wv = wb.create_sheet("Variáveis")
    wv.append(["código (copie este)", "nome", "aparece em algum dos 3 gráficos?"])
    for v in nos_graficos:
        wv.append([v, gl.get(v, {}).get("titulo", ""), "sim"])
    for v, e in sorted(gl.items()):
        if v not in nos_graficos:
            wv.append([v, e["titulo"], "não"])
    wv.column_dimensions["A"].width = 30
    wv.column_dimensions["B"].width = 55
    wv.column_dimensions["C"].width = 18
    for cel in wv[1]:
        cel.font = Font(bold=True)
    wv.freeze_panes = "A2"

    wb.save(SAIDA / "codificacao_cega.xlsx")
    print(f"{len(itens)} textos -> {SAIDA / 'codificacao_cega.xlsx'}")


def exportar() -> None:
    from openpyxl import load_workbook

    ws = load_workbook(SAIDA / "codificacao_cega.xlsx", data_only=True)["Codificação"]
    linhas = list(ws.iter_rows(values_only=True))
    cab = list(linhas[0])
    with open(SAIDA / "codificacao_cega.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(cab)
        for lin in linhas[2:]:  # pula a linha de ajuda
            if lin[0]:
                w.writerow(["" if v is None else str(v).strip() for v in lin])
    print("gerado:", SAIDA / "codificacao_cega.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exportar", action="store_true", help="converte a planilha preenchida em CSV")
    p.add_argument("--semente", type=int, default=2311)
    a = p.parse_args()
    exportar() if a.exportar else montar(a.semente)
