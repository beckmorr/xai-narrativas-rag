"""Executa os pipelines sobre os casos de teste (seção 3.2.4, etapa b, do TCC).

Para cada caso, cada LLM, cada via e cada repetição, chama o fluxo de geração e salva:
    resultados.jsonl         -> tudo (texto, fontes, verificação, extração, tempo, erros)
    codificacao_cega.csv     -> textos embaralhados, sem via nem LLM, com colunas vazias
                                para a codificação manual (seção 3.2.3)
    chave_codificacao.csv    -> liga cada id anônimo ao caso/LLM/via/repetição (não abrir
                                antes de terminar a codificação!)
    resumo_automatico.csv    -> taxa de aprovação na verificação, tentativas e erro da
                                extração da imagem por via, LLM e tipo de gráfico

Modelos multimodais rodam nas duas vias (mesmo LLM nas duas, como exige o TCC);
modelos só de texto rodam só na via JSON.

Exemplo (a partir da pasta narrative-service):
    .venv/bin/python avaliacao/executar_protocolo.py \
        --llms-texto groq:openai/gpt-oss-120b \
        --llms-visao groq:qwen/qwen3.8-27b \
        --repeticoes 5 --pausa 20
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from app.contrato import ConfigLLMPedido, PedidoExplicacao  # noqa: E402
from app.grafo import explicar  # noqa: E402

COLUNAS_CODIFICACAO = [
    "probabilidade_citada",     # probabilidade final citada no texto (0 a 1), se houver
    "valor_previsto_citado",    # f(x) citado (SHAP), se houver
    "valor_base_citado",        # E[f(X)] citado (SHAP) ou intercepto (LIME), se houver
    "acima_da_base",            # sim / nao / vazio (o texto diz que a predição ficou acima do valor base?)
    "variavel_principal",       # variável apontada como de maior impacto
    "aumentam_risco",           # variáveis citadas como aumentando o risco, em ordem, separadas por ;
    "reduzem_risco",            # variáveis citadas como reduzindo o risco, em ordem, separadas por ;
    "ordem_importancia",        # ordem de importância expressa no texto, separada por ;
    "alucinacoes",              # nº de ocorrências (variável inexistente, sinal invertido, base x predição, LIME aditivo...)
    "interpretacao_global",     # concordante / parcial / discordante
    "observacoes",
]


def _llm(texto: str) -> ConfigLLMPedido:
    provedor, modelo = texto.split(":", 1)
    return ConfigLLMPedido(provedor=provedor, modelo=modelo)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--casos", type=Path, default=RAIZ / "casos_teste")
    p.add_argument("--llms-texto", nargs="*", default=[], help="provedor:modelo (só via JSON)")
    p.add_argument("--llms-visao", nargs="*", default=[], help="provedor:modelo (vias JSON e imagem)")
    p.add_argument("--repeticoes", type=int, default=5)
    p.add_argument("--pausa", type=float, default=0, help="segundos entre chamadas (limites do plano gratuito)")
    p.add_argument("--saida", type=Path, default=None)
    p.add_argument("--semente", type=int, default=2026)
    args = p.parse_args()

    if not args.llms_texto and not args.llms_visao:
        p.error("informe ao menos um LLM em --llms-texto ou --llms-visao")

    saida = args.saida or RAIZ / "resultados" / datetime.now().strftime("%Y%m%d_%H%M%S")
    saida.mkdir(parents=True, exist_ok=True)
    casos = sorted(d for d in args.casos.iterdir() if (d / "caso.json").exists())

    execucoes = []
    for llm in args.llms_texto:
        execucoes += [(llm, "json")]
    for llm in args.llms_visao:
        execucoes += [(llm, "json"), (llm, "imagem")]
    total = len(casos) * len(execucoes) * args.repeticoes
    print(f"{len(casos)} casos x {len(execucoes)} combinações LLM/via x {args.repeticoes} repetições = {total} chamadas")

    linhas = []
    n = 0
    with open(saida / "resultados.jsonl", "w", encoding="utf-8") as arq:
        for caso_dir in casos:
            caso = json.loads((caso_dir / "caso.json").read_text())
            imagem = base64.b64encode((caso_dir / "imagem.png").read_bytes()).decode()
            for llm, pipeline in execucoes:
                for rep in range(1, args.repeticoes + 1):
                    n += 1
                    registro = {"caso": caso_dir.name, "tipo_grafico": caso["tipo_grafico"], "llm": llm,
                                "pipeline": pipeline, "repeticao": rep}
                    try:
                        pedido = PedidoExplicacao(
                            pipeline=pipeline,
                            imagem_base64=imagem if pipeline == "imagem" else None,
                            llm=_llm(llm),
                            **caso,  # no pipeline imagem, 'grafico' é só o gabarito da extração
                        )
                        r = explicar(pedido)
                        registro.update(r.model_dump(mode="json"))
                    except Exception as exc:  # registra e segue: uma falha não derruba o lote
                        registro["erro"] = f"{type(exc).__name__}: {exc}"
                    arq.write(json.dumps(registro, ensure_ascii=False) + "\n")
                    arq.flush()
                    linhas.append(registro)
                    estado = "ERRO" if "erro" in registro else ("ok" if registro["verificacao"]["aprovada"] else "reprovado")
                    print(f"[{n}/{total}] {caso_dir.name} {llm} {pipeline} #{rep}: {estado}")
                    if args.pausa:
                        time.sleep(args.pausa)

    _planilhas(linhas, saida, args.semente)
    print(f"Resultados em {saida}")


def _planilhas(linhas: list[dict], saida: Path, semente: int) -> None:
    validas = [r for r in linhas if "erro" not in r]
    random.Random(semente).shuffle(validas)
    with open(saida / "codificacao_cega.csv", "w", newline="", encoding="utf-8") as cega, \
         open(saida / "chave_codificacao.csv", "w", newline="", encoding="utf-8") as chave:
        w_cega = csv.writer(cega)
        w_chave = csv.writer(chave)
        w_cega.writerow(["id_anonimo", "tipo_grafico", "texto", *COLUNAS_CODIFICACAO])
        w_chave.writerow(["id_anonimo", "caso", "llm", "pipeline", "repeticao"])
        for i, r in enumerate(validas, 1):
            ident = f"T{i:04d}"
            w_cega.writerow([ident, r["tipo_grafico"], r["explicacao"], *[""] * len(COLUNAS_CODIFICACAO)])
            w_chave.writerow([ident, r["caso"], r["llm"], r["pipeline"], r["repeticao"]])

    grupos: dict[tuple, list[dict]] = defaultdict(list)
    for r in linhas:
        grupos[(r["pipeline"], r["llm"], r["tipo_grafico"])].append(r)
    with open(saida / "resumo_automatico.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["pipeline", "llm", "tipo_grafico", "execucoes", "erros", "taxa_aprovacao",
                    "media_tentativas", "media_tempo_ms", "extracao_erro_medio_contribuicao",
                    "extracao_prop_sinal_correto", "extracao_principal_correta"])
        for (pipeline, llm, tipo), rs in sorted(grupos.items()):
            ok = [r for r in rs if "erro" not in r]
            ext = [r["avaliacao_extracao"] for r in ok if r.get("avaliacao_extracao")]

            def media(valores):
                valores = [v for v in valores if v is not None]
                return round(sum(valores) / len(valores), 4) if valores else ""

            w.writerow([
                pipeline, llm, tipo, len(rs), len(rs) - len(ok),
                media([1.0 if r["verificacao"]["aprovada"] else 0.0 for r in ok]),
                media([r["verificacao"]["tentativas"] for r in ok]),
                media([r["tempo_ms"] for r in ok]),
                media([e.get("erro_absoluto_medio_contribuicao") for e in ext]),
                media([e.get("proporcao_sinal_correto") for e in ext]),
                media([1.0 if e.get("variavel_principal_correta") else 0.0 for e in ext]),
            ])


if __name__ == "__main__":
    main()
