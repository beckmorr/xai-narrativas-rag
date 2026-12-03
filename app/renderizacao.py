"""Desenha os gráficos SHAP Waterfall, LIME, de importância global SHAP e o resumo do beeswarm a
partir do contrato.

Serve para produzir a imagem de cada caso de teste a partir do MESMO JSON que vai para o
pipeline estruturado (seção 3.2.1 do TCC), garantindo que as duas vias e a referência
partam do mesmo gráfico. O Waterfall segue o visual do shap-render do MediDec (rótulos
de valor sempre fora da barra; cores invertidas quando a classe 1 é favorável).
"""

from __future__ import annotations

import base64
import io
import threading

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shap  # noqa: E402
from shap.plots._style import get_style, style_context  # noqa: E402

from app.contrato import DadosGrafico, ModeloInfo, TipoGrafico  # noqa: E402

_trava = threading.Lock()  # matplotlib não é thread-safe


def _cores_invertidas(modelo: ModeloInfo) -> dict:
    if modelo.classe_positiva_desfavoravel:
        return {}
    estilo = get_style()
    return {
        "primary_color_positive": estilo.primary_color_negative,
        "primary_color_negative": estilo.primary_color_positive,
        "secondary_color_positive": estilo.secondary_color_negative,
        "secondary_color_negative": estilo.secondary_color_positive,
    }


def _rotulos_para_fora(ax) -> None:
    """Mesma regra do shap-render do MediDec: todo valor fica à direita da barra."""
    fig = ax.figure
    xlen = ax.get_xlim()[1] - ax.get_xlim()[0]
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    margem = (5 / 72) * (xlen / bbox.width)
    setas = [p for p in ax.patches if isinstance(p, mpatches.FancyArrow)]
    if not setas:
        return
    for texto in list(ax.texts):
        _, y = texto.get_position()
        seta = min(
            setas,
            key=lambda p: abs((p.get_path().get_extents().y0 + p.get_path().get_extents().height / 2) - y),
        )
        texto.set_position((seta.get_path().get_extents().x1 + margem, y))
        texto.set_horizontalalignment("left")
        texto.set_verticalalignment("center")
        texto.set_color(seta.get_facecolor())


def _explicacao_shap(dados: DadosGrafico) -> shap.Explanation:
    valores = np.array([c.contribuicao for c in dados.contribuicoes], dtype=float)
    obs = []
    for c in dados.contribuicoes:
        try:
            obs.append(float(c.valor))
        except (TypeError, ValueError):
            obs.append(np.nan)
    return shap.Explanation(
        values=valores,
        base_values=float(dados.valor_base),
        data=np.array(obs, dtype=float),
        feature_names=[c.variavel for c in dados.contribuicoes],
    )


def _waterfall(dados: DadosGrafico, modelo: ModeloInfo, max_display: int) -> None:
    with style_context(**_cores_invertidas(modelo)):
        plt.figure()
        shap.plots.waterfall(_explicacao_shap(dados), max_display=max_display, show=False)
        _rotulos_para_fora(plt.gcf().axes[0])


def _lime(dados: DadosGrafico, modelo: ModeloInfo) -> None:
    itens = sorted(dados.contribuicoes, key=lambda c: abs(c.contribuicao))
    rotulos = [c.condicao or c.variavel for c in itens]
    pesos = [c.contribuicao for c in itens]
    # Verde = favorece o desfecho bom, vermelho = favorece o ruim (como no MediDec).
    positivo_ruim = modelo.classe_positiva_desfavoravel
    cores = ["#d62728" if (p > 0) == positivo_ruim else "#2ca02c" for p in pesos]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(itens) + 1.6))
    ax.barh(range(len(itens)), pesos, color=cores)
    ax.set_yticks(range(len(itens)), rotulos)
    ax.axvline(0, color="#444", linewidth=0.8)
    ax.set_xlabel("Peso no modelo substituto local (LIME)")
    titulo = f"LIME — explicação local para a classe {modelo.classe_positiva}"
    if dados.probabilidade is not None:
        titulo += f"\nprobabilidade prevista = {dados.probabilidade:.2f}"
    ax.set_title(titulo)
    fig.tight_layout()


def _global(dados: DadosGrafico) -> None:
    """Barras horizontais com a importância média |SHAP|, como o shap_bar do MediDec."""
    itens = sorted(dados.contribuicoes, key=lambda c: c.contribuicao)
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(itens) + 1.4))
    ax.barh(range(len(itens)), [c.contribuicao for c in itens], color="#4682b4")
    ax.set_yticks(range(len(itens)), [c.variavel for c in itens])
    ax.set_xlabel(f"|SHAP| médio (impacto absoluto, {dados.escala.replace('_', '-')})")
    ax.set_title(f"Top {len(itens)} — Importância Global SHAP", fontweight="bold")
    fig.tight_layout()


def _beeswarm_resumo(dados: DadosGrafico) -> None:
    """O contrato do beeswarm guarda só o resumo de cada variável (importância média, faixa e
    sentido), e não os pontos de cada paciente. Por isso o desenho é um resumo: a faixa dos
    valores SHAP de cada variável, com a cor indicando o sentido dos valores altos."""
    cores = {"altos_aumentam": "#ff0052", "altos_reduzem": "#008bfb", "misto": "#7f7f7f", None: "#7f7f7f"}
    itens = sorted(dados.contribuicoes, key=lambda c: c.contribuicao)
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(itens) + 1.6))
    for y, c in enumerate(itens):
        if c.minimo is not None and c.maximo is not None:
            ax.plot([c.minimo, c.maximo], [y, y], color=cores[c.sentido], linewidth=4, solid_capstyle="round")
    ax.axvline(0, color="#999", linewidth=0.8)
    ax.set_yticks(range(len(itens)), [c.variavel for c in itens])
    ax.set_xlabel(f"Faixa dos valores SHAP ({dados.escala.replace('_', '-')})")
    ax.set_title("Resumo do SHAP Summary (beeswarm)", fontweight="bold")
    ax.legend(
        handles=[mpatches.Patch(color=cores[k], label=t) for k, t in (
            ("altos_aumentam", "valores altos aumentam a saída"),
            ("altos_reduzem", "valores altos reduzem a saída"),
            ("misto", "sem sentido único"),
        )],
        loc="lower right", fontsize=8,
    )
    fig.tight_layout()


def renderizar_png_base64(
    tipo: TipoGrafico, dados: DadosGrafico, modelo: ModeloInfo, max_display: int = 10, dpi: int = 150
) -> str:
    with _trava:
        plt.close("all")
        if tipo == "shap_waterfall":
            _waterfall(dados, modelo, max_display)
        elif tipo == "shap_global":
            _global(dados)
        elif tipo == "shap_beeswarm":
            _beeswarm_resumo(dados)
        else:
            _lime(dados, modelo)
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", dpi=dpi, facecolor="white")
        plt.close("all")
    return base64.b64encode(buf.getvalue()).decode("ascii")
