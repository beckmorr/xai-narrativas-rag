"""Testa se um LLM lê imagens e se lê um gráfico SHAP corretamente.

1) Sem --modelo: lista os modelos disponíveis no provedor.
       .venv/bin/python ferramentas/testar_llm_visao.py --provedor groq
2) Com --modelo: envia um Waterfall de exemplo (desenhado aqui, com dados sintéticos) e
   confere se o modelo leu f(x) e a variável de maior impacto.
       .venv/bin/python ferramentas/testar_llm_visao.py --provedor ollama --modelo qwen2.5vl:7b

A chave do provedor é lida do .env (veja .env.exemplo). Os dados do teste são inventados,
então pode usar qualquer provedor sem preocupação com o termo de uso do MIMIC.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from app.config import PROVEDORES, ConfigLLM  # noqa: E402
from app.contrato import DadosGrafico, ModeloInfo  # noqa: E402
from app.extracao import extrair_da_imagem  # noqa: E402
from app.llm import ErroLLM, listar_modelos  # noqa: E402
from app.renderizacao import renderizar_png_base64  # noqa: E402

DADOS = DadosGrafico(
    metodo="shap",
    valor_base=-1.5,
    contribuicoes=[
        {"variavel": "lactato", "contribuicao": 0.9, "valor": 4.1},
        {"variavel": "idade", "contribuicao": -0.6, "valor": 35},
        {"variavel": "creatinina", "contribuicao": 0.4, "valor": 2.3},
        {"variavel": "plaquetas", "contribuicao": -0.2, "valor": 210},
    ],
)
MODELO = ModeloInfo(nome="Exemplo", classe_positiva="Óbito", classe_negativa="Alta")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provedor", required=True, choices=list(PROVEDORES))
    p.add_argument("--modelo")
    p.add_argument("--max-tokens", type=int)
    args = p.parse_args()
    config = ConfigLLM(args.provedor, args.modelo or "-", args.max_tokens)

    if not args.modelo:
        try:
            for nome in listar_modelos(config):
                print(nome)
        except Exception as exc:
            sys.exit(f"Não consegui listar os modelos de {args.provedor}: {exc}")
        print("\nNem todo modelo da lista lê imagem. Teste um com --modelo <nome>.")
        return

    imagem = renderizar_png_base64("shap_waterfall", DADOS, MODELO)
    print(f"Enviando um Waterfall de teste para {config.rotulo} ...")
    inicio = time.perf_counter()
    try:
        lido, bruto = extrair_da_imagem(config, imagem, "shap_waterfall", MODELO)
    except ErroLLM as exc:
        texto = str(exc)
        print(f"FALHOU: {texto}")
        sinais = ("image", "vision", "multimodal", "must be a string")
        if any(s in texto.lower() for s in sinais):
            print("-> Este modelo provavelmente não aceita imagens. Escolha um modelo com visão.")
        sys.exit(1)
    except Exception as exc:
        sys.exit(f"FALHOU ao ler o JSON devolvido: {exc}")

    esperado_fx = DADOS.valor_previsto
    ok_fx = lido.valor_previsto is not None and abs(lido.valor_previsto - esperado_fx) < 0.02
    principal = max(lido.contribuicoes, key=lambda c: abs(c.contribuicao)).variavel if lido.contribuicoes else None
    print(f"Respondeu em {time.perf_counter() - inicio:.1f}s")
    print(f"f(x) lido: {lido.valor_previsto}  (correto: {esperado_fx:.3f})  {'OK' if ok_fx else 'ERRADO'}")
    print(f"Variável principal lida: {principal}  (correta: lactato)  {'OK' if principal == 'lactato' else 'ERRADO'}")
    print(f"Contribuições lidas: {[(c.variavel, c.contribuicao) for c in lido.contribuicoes]}")
    if ok_fx and principal == "lactato":
        print("\nO modelo lê imagens e leu o gráfico corretamente. Para usá-lo, ponha no .env:")
        print(f"  LLM_PROVEDOR_VISAO={args.provedor}\n  LLM_MODELO_VISAO={args.modelo}")
        if args.max_tokens:
            print(f"  LLM_MAX_TOKENS_VISAO={args.max_tokens}")


if __name__ == "__main__":
    main()
