"""Calcula os resultados da avaliação técnica: notas da equipe (Google Forms) e do LLM juiz.

Entrada:
    respostas_V1.csv...  -> exportados do Forms, um por versão (Respostas > Fazer o download das respostas (.csv));
                            a versão vem do nome do arquivo
    respostas_juiz.csv   -> gerado por juiz_llm.py (mesmas colunas do Forms), opcional
    chave_cegamento.csv  -> gerado por montar_caderno.py (versão, gráfico, letra -> condição)

As linhas cujo avaliador começa com "LLM juiz" formam o grupo "juiz"; as demais, o grupo "equipe".
Os dois grupos são calculados SEPARADAMENTE (as notas do juiz não entram na média da equipe).

Cálculo (por texto avaliado):
    nota de cada critério  = nota de 1 a 5 dada pelo avaliador
    nota geral do texto    = média das notas dos critérios
Para cada condição (método), as notas são resumidas por média, mediana e desvio-padrão,
no geral, por critério e por tipo de gráfico.

Concordância juiz x equipe (quando há os dois grupos): para cada gráfico, condição e critério,
compara a nota do juiz (média das repetições) com a média da equipe. Relata, por critério,
a correlação de Spearman, a diferença absoluta média e o % de casos com diferença de até 1 ponto.

Saídas (na pasta da chave), com sufixo _equipe ou _juiz:
    resultados_por_condicao_<grupo>.csv           -> condição x critério (média, mediana, dp, n)
    resultados_por_condicao_e_grafico_<grupo>.csv -> condição x tipo de gráfico (nota geral)
    problemas_por_condicao_<grupo>.csv            -> % de textos com cada tipo de problema, com cada gravidade
                                                     (0 a 4) por problema e com cada nível de pior gravidade
    preferencias_por_condicao_<grupo>.csv         -> quantas vezes cada condição foi a preferida
    concordancia_juiz_equipe.csv

Uso:
    python avaliacao/caderno/analisar_respostas.py ../../08_Avaliacao/chave_cegamento.csv \\
        respostas_V1.csv respostas_V2.csv respostas_V3.csv ../../08_Avaliacao/respostas_juiz.csv
"""

from __future__ import annotations

import csv
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

GRADE = re.compile(r"^G(\d+) · Texto ([A-Z]) \[(.+)\]$")
PROBLEMAS = re.compile(r"^G(\d+) · Texto ([A-Z]) · problemas encontrados$")  # formato antigo (caixas de seleção)
PROBLEMA_SN = re.compile(r"^G(\d+) · Texto ([A-Z]) · problemas encontrados \[(.+)\]$")  # grade por problema: sim/não
                                                                                         # (antigo) ou gravidade 0 a 4
GRAVIDADE = re.compile(r"^G(\d+) · Texto ([A-Z]) · gravidade do pior problema$")
PREFERIDO = re.compile(r"^G(\d+) · texto que você entregaria")
NIVEIS = {0: "não apresentou", 1: "baixa", 2: "moderada", 3: "alta", 4: "catastrófica"}
AVALIADOR = "Identificação (só no LLM juiz)"  # o Forms é anônimo: as pessoas viram "resposta N"


def numero(val: str) -> int:
    """'4 – Concordo' -> 4; '4' -> 4 (o Forms grava o rótulo da coluna, o juiz grava o número)."""
    return int(re.match(r"\s*(\d+)", val)[1])


def resumo(valores: list[float]) -> list:
    if not valores:
        return ["", "", "", 0]
    dp = round(st.stdev(valores), 2) if len(valores) > 1 else ""
    return [round(st.mean(valores), 2), st.median(valores), dp, len(valores)]


def postos(v: list[float]) -> list[float]:
    ordem = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[ordem[j + 1]] == v[ordem[i]]:
            j += 1
        for k in range(i, j + 1):
            r[ordem[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]) -> float | str:
    if len(x) < 3:
        return ""
    rx, ry = postos(x), postos(y)
    try:
        return round(st.correlation(rx, ry), 3)
    except st.StatisticsError:  # variância zero
        return ""


def ler(caminhos: list[Path]) -> list[dict]:
    """Lê os .csv. Cada Google Forms é de uma versão e não pergunta a versão: ela vem do nome do arquivo
    (respostas_V1.csv, respostas_V2.csv...) quando a coluna "Versão do caderno" não existe."""
    linhas = []
    for c in caminhos:
        achou = re.search(r"V(\d+)", c.stem)
        with open(c, encoding="utf-8") as arq:
            for linha in csv.DictReader(arq):
                if not linha.get("Versão do caderno", "").strip():
                    if not achou:
                        sys.exit(f"{c.name}: sem a coluna 'Versão do caderno'; renomeie para respostas_V1.csv, respostas_V2.csv...")
                    linha["Versão do caderno"] = f"V{achou[1]}"
                linhas.append(linha)
    return linhas


def calcular(linhas: list[dict], chave: dict, saida: Path, grupo: str) -> dict:
    """Gera os 4 arquivos do grupo e devolve {(grafico, condicao, criterio): [notas]}."""
    notas = defaultdict(list)            # (condicao, criterio) -> notas
    geral_tipo = defaultdict(list)       # (condicao, tipo) -> nota geral do texto
    por_texto = defaultdict(dict)        # (avaliador, versao, g, letra) -> {criterio: nota}
    por_celula = defaultdict(list)       # (g, condicao, criterio) -> notas
    problemas = defaultdict(lambda: defaultdict(int))
    textos_cond = defaultdict(int)
    preferencias = defaultdict(int)
    criterios: list[str] = []
    pior = {}                            # (avaliador, versao, g, letra) -> maior gravidade (0 a 4) entre os problemas

    for n, linha in enumerate(linhas, 1):
        versao = linha.get("Versão do caderno", "").strip()
        aval = linha.get(AVALIADOR, "").strip() or f"resposta {n}"
        for col, val in linha.items():
            if not val:
                continue
            if m := GRADE.match(col):
                g, letra, crit = int(m[1]), m[2], m[3].split(":")[0].strip()  # linha = "Critério: afirmação"
                if crit not in criterios:
                    criterios.append(crit)
                por_texto[(aval, versao, g, letra)][crit] = float(numero(val))
            elif m := PROBLEMAS.match(col):
                cond = chave[(versao, int(m[1]), m[2])]["condicao"]
                for p in val.split(";"):
                    problemas[cond][p.strip()] += 1
            elif m := PROBLEMA_SN.match(col):
                cond = chave[(versao, int(m[1]), m[2])]["condicao"]
                if val.strip() in ("Sim", "Não"):  # formato antigo
                    if val.strip() == "Sim":
                        problemas[cond][m[3].strip()] += 1
                    continue
                grav = numero(val)
                k = (aval, versao, int(m[1]), m[2])
                pior[k] = max(pior.get(k, 0), grav)
                if grav > 0:
                    problemas[cond][m[3].strip()] += 1
                    problemas[cond][f"{m[3].strip()} | gravidade {grav} ({NIVEIS[grav]})"] += 1
            elif m := GRAVIDADE.match(col):
                cond = chave[(versao, int(m[1]), m[2])]["condicao"]
                problemas[cond]["gravidade: " + val.strip()] += 1
                textos_cond[cond] += 1
            elif m := PREFERIDO.match(col):
                if val.startswith("Texto "):
                    preferencias[chave[(versao, int(m[1]), val[-1])]["condicao"]] += 1
                else:
                    preferencias["(nenhum)"] += 1

    for (aval, versao, g, letra), grav in pior.items():  # pior problema de cada texto (formato 0 a 4)
        cond = chave[(versao, g, letra)]["condicao"]
        problemas[cond][f"pior gravidade: {grav} ({NIVEIS[grav]})"] += 1
        textos_cond[cond] += 1

    for (aval, versao, g, letra), crits in por_texto.items():
        info = chave[(versao, g, letra)]
        for crit, nota in crits.items():
            notas[(info["condicao"], crit)].append(nota)
            por_celula[(g, info["condicao"], crit)].append(nota)
        geral = st.mean(crits.values())
        notas[(info["condicao"], "NOTA GERAL")].append(geral)
        por_celula[(g, info["condicao"], "NOTA GERAL")].append(geral)
        geral_tipo[(info["condicao"], info["tipo"])].append(geral)

    condicoes = sorted({c for c, _ in notas})
    with open(saida / f"resultados_por_condicao_{grupo}.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["condicao", "criterio", "media", "mediana", "desvio_padrao", "n"])
        for c in condicoes:
            for crit in criterios + ["NOTA GERAL"]:
                w.writerow([c, crit, *resumo(notas[(c, crit)])])
    with open(saida / f"resultados_por_condicao_e_grafico_{grupo}.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["condicao", "tipo_grafico", "media", "mediana", "desvio_padrao", "n"])
        for (c, t), v in sorted(geral_tipo.items()):
            w.writerow([c, t, *resumo(v)])
    with open(saida / f"problemas_por_condicao_{grupo}.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["condicao", "problema_ou_gravidade", "ocorrencias", "textos_avaliados", "percentual"])
        for c, cont in sorted(problemas.items()):
            for p, n in sorted(cont.items()):
                tot = textos_cond[c]
                w.writerow([c, p, n, tot, round(100 * n / tot, 1) if tot else ""])
    with open(saida / f"preferencias_por_condicao_{grupo}.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["condicao", "vezes_preferida"])
        for c, n in sorted(preferencias.items(), key=lambda x: -x[1]):
            w.writerow([c, n])

    print(f"[{grupo}] {len({k[0] for k in por_texto})} avaliadores, {len(por_texto)} textos avaliados")
    for c in condicoes:
        media, _, _, n = resumo(notas[(c, "NOTA GERAL")])
        print(f"  {c:16s} nota geral média {media} (n={n})")
    return por_celula


def concordancia(equipe: dict, juiz: dict, saida: Path) -> None:
    pares = defaultdict(lambda: ([], []))  # criterio -> (juiz, equipe)
    for (g, cond, crit), vj in juiz.items():
        if (g, cond, crit) in equipe:
            pares[crit][0].append(st.mean(vj))
            pares[crit][1].append(st.mean(equipe[(g, cond, crit)]))
    with open(saida / "concordancia_juiz_equipe.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["criterio", "n_textos", "spearman", "diferenca_absoluta_media", "pct_ate_1_ponto",
                    "media_juiz", "media_equipe"])
        print("[concordância juiz x equipe]")
        for crit, (xj, xe) in pares.items():
            dif = [abs(a - b) for a, b in zip(xj, xe)]
            linha = [crit, len(xj), spearman(xj, xe), round(st.mean(dif), 2),
                     round(100 * sum(d <= 1 for d in dif) / len(dif), 1), round(st.mean(xj), 2), round(st.mean(xe), 2)]
            w.writerow(linha)
            print(f"  {crit:22s} spearman {linha[2]}  dif. média {linha[3]}  até 1 ponto {linha[4]}%")


def main(caminho_chave: Path, caminhos_respostas: list[Path]) -> None:
    chave = {}
    with open(caminho_chave, encoding="utf-8") as arq:
        for r in csv.DictReader(arq):
            chave[(r["versao"], int(r["grafico"]), r["letra"])] = r
    linhas = ler(caminhos_respostas)
    juiz = [l for l in linhas if l.get(AVALIADOR, "").strip().startswith("LLM juiz")]
    equipe = [l for l in linhas if l not in juiz]
    saida = caminho_chave.parent
    celulas = {}
    for grupo, ls in (("equipe", equipe), ("juiz", juiz)):
        if ls:
            celulas[grupo] = calcular(ls, chave, saida, grupo)
    if len(celulas) == 2:
        concordancia(celulas["equipe"], celulas["juiz"], saida)
    print("Resultados em", saida)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
