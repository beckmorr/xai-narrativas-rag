"""LLM como juiz: dá ao LLM o mesmo caderno cego que a equipe recebe e grava as notas no formato do Forms.

O juiz faz o papel de mais um avaliador (Zytek et al., 2024; Lukassen et al., 2026a). Para cada gráfico,
ele recebe a imagem e os textos identificados só por letras, na ordem da versão escolhida do caderno.
Também recebe as mesmas afirmações (concordância de 1 a 5) e os mesmos problemas (gravidade de 0 a 4) do Forms. Ele não sabe qual método
gerou cada texto. A saída tem as mesmas colunas do .csv exportado pelo Google Forms, de modo que
analisar_respostas.py trata as notas do juiz e as da equipe do mesmo jeito e depois compara as duas.

Use um juiz DIFERENTE do LLM que gerou os textos, para evitar que ele favoreça os próprios textos.

Uso (a partir da pasta narrative-service):
    .venv/bin/python avaliacao/caderno/juiz_llm.py --provedor gemini --modelo gemini-2.5-flash
    .venv/bin/python avaliacao/caderno/juiz_llm.py --provedor anthropic --modelo claude-sonnet-5-5 --repeticoes 3
    .venv/bin/python avaliacao/caderno/juiz_llm.py --simular       # notas aleatórias, só para testar o fluxo

Saída: 08_Avaliacao/respostas_juiz.csv (uma linha por repetição).
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import random
import re
import string
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))  # pasta narrative-service, para importar app.*

from montar_caderno import RAIZ_TCC, ordem_condicoes, rotulo_criterio  # noqa: E402

PROMPT = """Você é avaliador em um estudo sobre explicações em linguagem natural de gráficos de \
explicabilidade (SHAP e LIME) de um modelo de risco de óbito em UTI.

{contexto}

A imagem anexa é o gráfico. Abaixo estão {n} textos que tentam explicá-lo, identificados só por letras.
Os textos foram gerados por métodos diferentes, e a letra não indica o método. Avalie cada texto de forma
independente, comparando-o com o gráfico. Não avalie o modelo nem o paciente, só o texto.

{textos}

AFIRMAÇÕES (para cada uma, indique o quanto concorda, com um número inteiro de 1 a 5):
{escala}
{criterios}

PROBLEMAS (para cada um, dê a gravidade com um número inteiro de 0 a 4):
{gravidade}
{problemas}

Por fim, indique qual texto você entregaria a um profissional de saúde ("Texto A", "Texto B"... ou "Nenhum").

Responda SOMENTE com um JSON, sem comentários, neste formato:
{{"textos": {{"A": {{"notas": {{"<nome do critério>": <1-5>, ...}}, "problemas": {{"<problema>": <0-4>, ...}},
"justificativa": "<uma ou duas frases>"}}, ...}}, "preferido": "Texto X"}}"""


def contexto(m: dict, g: dict) -> str:
    pac = m["pacientes"].get(g["paciente"]) if g["paciente"] else None
    if pac:
        return f"Gráfico: {g['titulo']} do {pac['rotulo']}. {pac['resumo']}"
    return f"Gráfico: {g['titulo']}. É uma explicação global do modelo, no conjunto de teste, e não de um paciente."


def montar_prompt(m: dict, g: dict, letras_textos: list[tuple[str, str]]) -> str:
    return PROMPT.format(
        contexto=contexto(m, g),
        n=len(letras_textos),
        textos="\n\n".join(f"Texto {le}:\n{tx}" for le, tx in letras_textos),
        escala="; ".join(m["escala_concordancia"]),
        criterios="\n".join(f"- {c['nome']}: {c['afirmacao']}" for c in m["criterios"]),
        problemas="\n".join(f"- {e}" for e in m["tipos_de_erro"]),
        gravidade="; ".join(m["gravidade"]),
    )


def extrair_json(resposta: str) -> dict:
    ini, fim = resposta.find("{"), resposta.rfind("}")
    if ini < 0 or fim < 0:
        raise ValueError("o juiz não devolveu JSON:\n" + resposta[:500])
    return json.loads(resposta[ini:fim + 1])


def resposta_simulada(m: dict, letras: list[str], rng: random.Random) -> dict:
    return {"textos": {le: {"notas": {c["nome"]: rng.randint(2, 5) for c in m["criterios"]},
                            "problemas": {e: rng.choice([0, 0, 0, 1, 2]) for e in m["tipos_de_erro"]},
                            "justificativa": "(simulado)"}
                       for le in letras},
            "preferido": "Texto " + rng.choice(letras)}


def validar(m: dict, r: dict, letras: list[str]) -> None:
    crits = {c["nome"] for c in m["criterios"]}
    for le in letras:
        t = r["textos"][le]
        faltam = crits - set(t["notas"])
        if faltam:
            raise ValueError(f"Texto {le}: faltam notas de {sorted(faltam)}")
        for nome, nota in t["notas"].items():
            if int(nota) not in range(1, 6):
                raise ValueError(f"Texto {le}: nota fora de 1..5 em {nome}: {nota}")
        faltam = set(m["tipos_de_erro"]) - set(t["problemas"])
        if faltam:
            raise ValueError(f"Texto {le}: falta a gravidade de {sorted(faltam)}")
        for nome, grav in t["problemas"].items():
            if int(grav) not in range(0, 5):
                raise ValueError(f"Texto {le}: gravidade fora de 0..4 em {nome}: {grav}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provedor")
    p.add_argument("--modelo")
    p.add_argument("--versao", default="V4", help="versão do caderno que o juiz recebe (padrão V4)")
    p.add_argument("--repeticoes", type=int, default=1, help="quantas vezes o juiz avalia o caderno inteiro")
    p.add_argument("--simular", action="store_true", help="não chama o LLM; gera notas aleatórias")
    p.add_argument("--material", type=Path, default=AQUI / "material.json")
    p.add_argument("--saida", type=Path, default=RAIZ_TCC / "08_Avaliacao" / "respostas_juiz.csv")
    a = p.parse_args()

    m = json.loads(a.material.read_text(encoding="utf-8"))
    v = int(a.versao.lstrip("Vv")) - 1
    if not 0 <= v < m["versoes"]:
        sys.exit(f"versão inválida: {a.versao}")
    pendentes = [g["id"] for g in m["graficos"] if not all(g["textos"].values())]
    if pendentes and not a.simular:
        sys.exit(f"Há textos ainda não gerados em {pendentes}. Gere-os antes de chamar o juiz.")

    if a.simular:
        rotulo, config = "simulado", None
    else:
        if not (a.provedor and a.modelo):
            sys.exit("Informe --provedor e --modelo (ou use --simular).")
        from app.config import ConfigLLM
        from app.llm import gerar
        config = ConfigLLM(a.provedor, a.modelo)
        rotulo = config.rotulo
    rng = random.Random(42)

    colunas = ["Carimbo de data/hora", "Identificação (só no LLM juiz)", "Versão do caderno",
               "Familiaridade com gráficos SHAP e LIME"]
    linhas, detalhes = [], []
    for rep in range(1, a.repeticoes + 1):
        linha = {"Identificação (só no LLM juiz)": f"LLM juiz ({rotulo}) #{rep}", "Versão do caderno": f"V{v + 1}"}
        for i, g in enumerate(m["graficos"]):
            ordem = ordem_condicoes(g, v, i)
            letras = list(string.ascii_uppercase[:len(ordem)])
            par = [(le, g["textos"][c] or "") for le, c in zip(letras, ordem)]
            for tentativa in range(3):
                try:
                    if a.simular:
                        r = resposta_simulada(m, letras, rng)
                    else:
                        img = base64.b64encode((AQUI / g["imagem"]).resolve().read_bytes()).decode()
                        r = extrair_json(gerar(config, montar_prompt(m, g, par), img))
                    validar(m, r, letras)
                    break
                except (ValueError, KeyError, TypeError) as exc:
                    print(f"  G{i + 1}: resposta inválida ({exc}); tentando de novo", file=sys.stderr)
            else:
                sys.exit(f"G{i + 1}: o juiz falhou 3 vezes.")
            for le in letras:
                t = r["textos"][le]
                pre = f"G{i + 1} · Texto {le}"
                for c in m["criterios"]:  # mesmas colunas e rótulos das grades do Forms
                    linha[f"{pre} [{rotulo_criterio(c)}]"] = m["escala_concordancia"][int(t["notas"][c["nome"]]) - 1]
                for e in m["tipos_de_erro"]:
                    linha[f"{pre} · problemas encontrados [{e}]"] = m["gravidade"][int(t["problemas"][e])]
                linha[f"{pre} · comentário (opcional)"] = t.get("justificativa", "")
                detalhes.append({"repeticao": rep, "grafico": i + 1, "letra": le, **t})
            linha[f"G{i + 1} · texto que você entregaria a um profissional de saúde"] = r["preferido"]
            print(f"repetição {rep}, gráfico {i + 1}: ok")
        for k in linha:
            if k not in colunas:
                colunas.append(k)
        linhas.append(linha)

    a.saida.parent.mkdir(parents=True, exist_ok=True)
    with open(a.saida, "w", newline="", encoding="utf-8") as arq:
        w = csv.DictWriter(arq, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)
    a.saida.with_suffix(".json").write_text(json.dumps(detalhes, ensure_ascii=False, indent=1), encoding="utf-8")
    print("gerado:", a.saida)


if __name__ == "__main__":
    main()
