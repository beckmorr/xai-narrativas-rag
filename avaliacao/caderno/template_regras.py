"""Linha de base sem LLM: texto montado por regras fixas a partir dos números do gráfico.

Serve como quarto texto nos gráficos locais da avaliação técnica. O MediDec não tem texto por
paciente, então este template foi criado para a avaliação e NÃO é a explicação atual do MediDec.
Ele usa só o JSON do gráfico e os metadados que o próprio MediDec mantém para cada variável
(nome clínico e significado dos códigos), sem LLM e sem busca de documentos.

Segue a mesma estrutura pedida ao LLM: um parágrafo com o resultado, um com as variáveis de
maior impacto (até três de cada lado, entre as exibidas no gráfico) e a ressalva final.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.config import MAX_VARIAVEIS_GRAFICO  # noqa: E402
from app.conhecimento import carregar_base  # noqa: E402
from app.contrato import Contribuicao, DadosGrafico, ModeloInfo  # noqa: E402
from app.prompts import RESSALVA  # noqa: E402
from app.recuperacao import decodificar_valor, rotulo_variavel  # noqa: E402
from app.referencia import NOME_OUTRAS, ordenar_por_impacto, resumir_como_no_grafico  # noqa: E402


def _num(x: float, casas: int = 2) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def _sinal(x: float, casas: int = 2) -> str:
    return ("+" if x >= 0 else "−") + _num(abs(x), casas)


def _lista(itens: list[str]) -> str:
    return itens[0] if len(itens) == 1 else ", ".join(itens[:-1]) + " e " + itens[-1]


def gerar_template(tipo: str, dados: DadosGrafico, modelo: ModeloInfo, dominio: str = "medidec") -> str:
    base = carregar_base(dominio)
    lime = tipo == "lime"
    casas = 3 if lime else 2

    def _valor(c: Contribuicao) -> str:
        if c.valor is None or c.valor == "":
            return "não informado"
        try:
            v = float(c.valor)
        except (TypeError, ValueError):
            return str(c.valor)
        texto = str(int(v)) if v.is_integer() else _num(v, 3).rstrip("0").rstrip(",")
        rotulo = decodificar_valor(base, c.variavel, c.valor, modelo.id)
        codigo = rotulo.split(" (", 1)[1][:-1] if " (" in rotulo else None
        return f"{texto}, {codigo}" if codigo else texto

    def descrever(c: Contribuicao) -> str:
        titulo = rotulo_variavel(base, c.variavel, modelo.id)
        nome = c.condicao if lime and c.condicao else c.variavel
        valor = _valor(c)
        detalhe = "; ".join(x for x in [titulo, f"valor {valor}", f"{'peso' if lime else 'contribuição'} "
                                        f"{_sinal(c.contribuicao, casas)}"] if x)
        return f"{nome} ({detalhe})"

    p = dados.probabilidade
    lado = "acima" if p >= modelo.threshold else "abaixo"
    par1 = (f"A probabilidade prevista de {modelo.classe_positiva.lower()} é de {_num(p * 100, 1)}%, {lado} do "
            f"limiar de {_num(modelo.threshold * 100, 0)}%, e o modelo indica a classe {dados.classe_prevista}.")
    if not lime:
        rel = "acima" if dados.valor_previsto >= dados.valor_base else "abaixo"
        par1 += (f" A saída do modelo para o paciente (f(x) = {_num(dados.valor_previsto)} em log-odds) ficou "
                 f"{rel} do valor esperado do modelo (E[f(X)] = {_num(dados.valor_base)}).")

    visiveis = [c for c in (dados.contribuicoes if lime else resumir_como_no_grafico(dados, MAX_VARIAVEIS_GRAFICO))
                if c.variavel != NOME_OUTRAS]
    ordem = ordenar_por_impacto(visiveis)
    aumenta = (lambda c: c.contribuicao > 0) if modelo.classe_positiva_desfavoravel else (lambda c: c.contribuicao < 0)
    principal = ordem[0]
    # No máximo três de cada lado, contando a principal (como pede o prompt do módulo).
    sobe = [c for c in ordem[1:] if aumenta(c)][: 2 if aumenta(principal) else 3]
    desce = [c for c in ordem[1:] if not aumenta(c)][: 3 if aumenta(principal) else 2]
    item = "condição" if lime else "variável"
    par2 = (f"A {item} de maior {'peso' if lime else 'impacto'} absoluto foi {descrever(principal)}, que "
            f"{'aumentou' if aumenta(principal) else 'reduziu'} o risco previsto.")
    if sobe:
        par2 += f" {'Também aumentaram' if aumenta(principal) else 'Aumentaram'} o risco: {_lista([descrever(c) for c in sobe])}."
    if desce:
        par2 += f" {'Reduziram' if aumenta(principal) else 'Também reduziram'} o risco: {_lista([descrever(c) for c in desce])}."
    if lime:
        par2 += (" Os pesos são de um modelo substituto local e indicam a importância relativa de cada condição; "
                 "eles não somam à probabilidade prevista.")
    return "\n\n".join([par1, par2, RESSALVA])
