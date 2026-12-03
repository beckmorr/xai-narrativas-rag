"""Compara a codificação manual dos textos com a referência (seção 3.2.5, Quadro 7, do TCC).

Entrada: a pasta de um lote do executar_protocolo.py, depois de preenchida a
codificacao_cega.csv. Saída: metricas_por_texto.csv e metricas_resumo.csv.

Uso:
    .venv/bin/python avaliacao/analisar_codificacao.py resultados/<lote> --casos casos_teste
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from app.conhecimento import normalizar  # noqa: E402
from app.metricas import entropia, jaccard, kendall  # noqa: E402


def _lista(celula: str) -> list[str]:
    return [normalizar(v).replace(" ", "") for v in (celula or "").split(";") if v.strip()]


def _num(celula: str) -> float | None:
    try:
        return float((celula or "").replace(",", "."))
    except ValueError:
        return None


def _prob(celula: str) -> float | None:
    """Probabilidade aceita em 0-1 (0,189) ou em % (18,9% ou 18,9)."""
    texto = (celula or "").strip()
    v = _num(texto.rstrip("%").strip())
    if v is None:
        return None
    return v / 100 if texto.endswith("%") or v > 1 else v


def _erro(citado, real):
    return None if citado is None or real is None else abs(citado - real)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("lote", type=Path)
    p.add_argument("--casos", type=Path, default=RAIZ / "casos_teste")
    args = p.parse_args()

    chave = {r["id_anonimo"]: r for r in csv.DictReader(open(args.lote / "chave_codificacao.csv", encoding="utf-8"))}
    codif = list(csv.DictReader(open(args.lote / "codificacao_cega.csv", encoding="utf-8")))

    por_texto = []
    for c in codif:
        if not c["variavel_principal"].strip():
            continue  # ainda não codificado
        k = chave[c["id_anonimo"]]
        ref = json.loads((args.casos / k["caso"] / "referencia.json").read_text())
        n = lambda lista: [normalizar(v).replace(" ", "") for v in lista]  # noqa: E731
        aum, red = _lista(c["aumentam_risco"]), _lista(c["reduzem_risco"])
        ref_aum, ref_red = n(ref["aumentam_risco"]), n(ref["reduzem_risco"])
        acima = c["acima_da_base"].strip().lower()
        sentido = {normalizar(v).replace(" ", ""): s for v, s in ref["sentido_risco"].items()}
        # Variável citada no sentido certo; citar variável inexistente conta como errado.
        acertos_sentido = sum(sentido.get(v) == "aumenta" for v in aum) + sum(sentido.get(v) == "reduz" for v in red)
        por_texto.append({
            **k,
            "tipo_grafico": c["tipo_grafico"],
            "principal_correta": int(_lista(c["variavel_principal"])[:1] == n([ref["variavel_principal"]])),
            "jaccard_aumentam": jaccard(aum, ref_aum),
            "jaccard_reduzem": jaccard(red, ref_red),
            "prop_sentido_correto": acertos_sentido / (len(aum) + len(red)) if aum or red else None,
            "kendall_tau": kendall(n(ref["ordem_importancia"]), _lista(c["ordem_importancia"])),
            "erro_probabilidade": _erro(_prob(c["probabilidade_citada"]), ref.get("probabilidade")),
            "erro_valor_previsto": _erro(_num(c["valor_previsto_citado"]), ref.get("valor_previsto")),
            "erro_valor_base": _erro(_num(c["valor_base_citado"]), ref.get("valor_base")),
            "acima_base_correto": (
                None if not acima or ref.get("predicao_acima_da_base") is None
                else int((acima == "sim") == ref["predicao_acima_da_base"])
            ),
            "alucinacoes": _num(c["alucinacoes"]) or 0,
            "interpretacao_global": c["interpretacao_global"].strip().lower(),
            "_principal": _lista(c["variavel_principal"])[:1],
            "_top3": tuple(sorted(aum[:3])),
        })

    if not por_texto:
        sys.exit("Nenhuma linha codificada ainda em codificacao_cega.csv.")

    campos = [k for k in por_texto[0] if not k.startswith("_")]
    with open(args.lote / "metricas_por_texto.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.DictWriter(arq, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(por_texto)

    # Consistência: entropia entre as repetições do mesmo caso/LLM/via.
    reps: dict[tuple, list[dict]] = defaultdict(list)
    for r in por_texto:
        reps[(r["caso"], r["llm"], r["pipeline"])].append(r)
    entropias = {k: (entropia([tuple(r["_principal"]) for r in v]), entropia([r["_top3"] for r in v])) for k, v in reps.items()}

    grupos: dict[tuple, list[dict]] = defaultdict(list)
    for r in por_texto:
        grupos[(r["pipeline"], r["llm"], r["tipo_grafico"])].append(r)

    def media(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else ""

    with open(args.lote / "metricas_resumo.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["pipeline", "llm", "tipo_grafico", "textos", "acerto_variavel_principal",
                    "jaccard_aumentam", "jaccard_reduzem", "prop_sentido_correto", "kendall_tau",
                    "erro_probabilidade", "erro_valor_previsto", "erro_valor_base", "acerto_acima_base",
                    "alucinacoes_por_texto", "concordante", "parcial", "discordante",
                    "entropia_principal", "entropia_top3"])
        for (pipeline, llm, tipo), rs in sorted(grupos.items()):
            ents = [entropias[(r["caso"], llm, pipeline)] for r in rs]
            interp = [r["interpretacao_global"] for r in rs]
            w.writerow([
                pipeline, llm, tipo, len(rs),
                media([r["principal_correta"] for r in rs]),
                media([r["jaccard_aumentam"] for r in rs]), media([r["jaccard_reduzem"] for r in rs]),
                media([r["prop_sentido_correto"] for r in rs]), media([r["kendall_tau"] for r in rs]),
                media([r["erro_probabilidade"] for r in rs]), media([r["erro_valor_previsto"] for r in rs]),
                media([r["erro_valor_base"] for r in rs]), media([r["acima_base_correto"] for r in rs]),
                media([r["alucinacoes"] for r in rs]),
                interp.count("concordante"), interp.count("parcial"), interp.count("discordante"),
                media([e[0] for e in ents]), media([e[1] for e in ents]),
            ])
    print(f"Métricas gravadas em {args.lote}/metricas_por_texto.csv e metricas_resumo.csv")


if __name__ == "__main__":
    main()
