"""Gera os textos do caderno de avaliação e grava em material.json (seção 3.2 do TCC).

Para cada gráfico de material.json (casos em avaliacao/caderno/casos/<id>/):
    llm_rag_json    módulo (LLM + RAG), via dados estruturados: o caso.json do gráfico.
    llm_rag_imagem  módulo (LLM + RAG), via imagem: o LLM lê imagem.png e explica o que leu.
    linha_base      sem RAG: o mesmo módulo, pela via JSON, com usar_rag=False. Mantém o guard prompt
                    (inspirado no ContextualSHAP), a estrutura, o limite de palavras, a verificação e o
                    LLM, mas não recebe documentos recuperados nem o glossário das variáveis. Assim a
                    diferença para llm_rag_json mede só o efeito do RAG. (Uma primeira versão usou o
                    prompt original do ContextualSHAP; os textos, de ~1.100 palavras, quebravam o
                    cegamento e foram descartados; estão em textos_gerados.jsonl.)
    template        só nos gráficos locais: texto montado por regras, sem LLM (template_regras.py).
                    Foi criado para a avaliação; NÃO é a explicação atual do MediDec, que não tem
                    texto por paciente.
    medidec         só no gráfico global: já está preenchido (descrição fixa do MediDec).

Tudo usa um único LLM multimodal (padrão: claude-opus-5-5). O registro completo de cada geração
(fontes, verificação, extração, tempo e prompt da linha de base) vai para textos_gerados.jsonl.

Uso (a partir da pasta narrative-service):
    .venv/bin/python avaliacao/caderno/gerar_textos.py                  # gera só os que faltam
    .venv/bin/python avaliacao/caderno/gerar_textos.py --refazer        # gera tudo de novo
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from datetime import datetime
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))

from app.config import ConfigLLM  # noqa: E402
from app.contrato import ConfigLLMPedido, PedidoExplicacao  # noqa: E402
from app.contrato import DadosGrafico, ModeloInfo  # noqa: E402
from app.grafo import explicar  # noqa: E402
from template_regras import gerar_template  # noqa: E402

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provedor", default="anthropic")
    p.add_argument("--modelo", default="claude-opus-5-5")
    p.add_argument("--refazer", action="store_true")
    a = p.parse_args()

    caminho = AQUI / "material.json"
    m = json.loads(caminho.read_text(encoding="utf-8"))
    llm = ConfigLLM(a.provedor, a.modelo)
    pedido_llm = ConfigLLMPedido(provedor=a.provedor, modelo=a.modelo)
    registro = open(AQUI / "textos_gerados.jsonl", "a", encoding="utf-8")

    for g in m["graficos"]:
        pasta = AQUI / "casos" / g["id"]
        caso = json.loads((pasta / "caso.json").read_text(encoding="utf-8"))
        img = base64.b64encode((pasta / "imagem.png").read_bytes()).decode()
        for cond in g["textos"]:
            if cond == "medidec" or (g["textos"][cond] and not a.refazer):
                continue
            inicio = time.perf_counter()
            reg = {"quando": datetime.now().isoformat(timespec="seconds"), "grafico": g["id"], "condicao": cond,
                   "llm": llm.rotulo}
            if cond == "template":
                texto = gerar_template(caso["tipo_grafico"], DadosGrafico.model_validate(caso["grafico"]),
                                       ModeloInfo.model_validate(caso["modelo"]), caso["dominio"])
                reg |= {"llm": None, "texto": texto, "tempo_s": round(time.perf_counter() - inicio, 1)}
                registro.write(json.dumps(reg, ensure_ascii=False) + "\n")
                g["textos"][cond] = texto
                caminho.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(f"{g['id']:14s} {cond:15s} {len(texto.split()):4d} palavras  (sem LLM)")
                continue
            pedido = PedidoExplicacao(
                pipeline="imagem" if cond == "llm_rag_imagem" else "json",
                tipo_grafico=caso["tipo_grafico"], dominio=caso["dominio"], modelo=caso["modelo"],
                grafico=caso["grafico"], imagem_base64=img if cond == "llm_rag_imagem" else None, llm=pedido_llm,
                usar_rag=cond != "linha_base")
            r = explicar(pedido)
            texto = r.explicacao.strip()
            reg |= {"fontes": [f.model_dump() for f in r.fontes], "verificacao": r.verificacao.model_dump(),
                    "avaliacao_extracao": r.avaliacao_extracao}
            reg |= {"texto": texto, "tempo_s": round(time.perf_counter() - inicio, 1)}
            registro.write(json.dumps(reg, ensure_ascii=False) + "\n")
            registro.flush()
            g["textos"][cond] = texto
            caminho.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            ver = reg.get("verificacao", {})
            print(f"{g['id']:14s} {cond:15s} {len(texto.split()):4d} palavras  {reg['tempo_s']}s"
                  + (f"  verificação: {'ok' if ver.get('aprovada') else ver.get('problemas')}" if ver else ""))


if __name__ == "__main__":
    main()
