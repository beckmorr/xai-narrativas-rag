import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.family"] = "DejaVu Sans"
S = sys.argv[1]

def caixa(ax, x, y, w, h, texto, cor, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=cor, ec="#334155", lw=1.1))
    ax.text(x + w/2, y + h/2, texto, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#0f172a", wrap=True)

def seta(ax, x1, y1, x2, y2, txt=None, cor="#334155", estilo="-|>", rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=estilo, color=cor, lw=1.3, connectionstyle=f"arc3,rad={rad}"))
    if txt:
        ax.text((x1+x2)/2 + 0.08, (y1+y2)/2, txt, fontsize=7.5, color=cor, va="center")

# ---------- Arquitetura ----------
fig, ax = plt.subplots(figsize=(10, 7.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 7.2); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.1, 5.3), 9.8, 1.75, boxstyle="round,pad=0.02", fc="#eef2ff", ec="#6366f1", ls="--"))
ax.text(0.25, 6.85, "Camada de apresentação — MediDec (React, app-interface)", fontsize=9, color="#4338ca", fontweight="bold")
caixa(ax, 0.4, 5.5, 2.6, 1.05, "Visualizar.tsx\nWaterfall SHAP\n(imagem do shap-render)", "#e0e7ff")
caixa(ax, 3.5, 5.5, 2.7, 1.05, "ExplicacaoNarrativa.tsx\nbotão “Explicar com IA”\nvia JSON | via imagem", "#e0e7ff")
caixa(ax, 6.7, 5.5, 3.0, 1.05, "controladorDeExplicacao\nNarrativa.ts\nMediDec → contrato genérico", "#c7d2fe")
seta(ax, 3.0, 6.0, 3.5, 6.0); seta(ax, 6.2, 6.0, 6.7, 6.0)

ax.add_patch(FancyBboxPatch((0.1, 2.35), 9.8, 2.6, boxstyle="round,pad=0.02", fc="#ecfdf5", ec="#10b981", ls="--"))
ax.text(0.25, 4.75, "Camada de serviço — narrative-service (FastAPI, porta 8005)", fontsize=9, color="#047857", fontweight="bold")
caixa(ax, 0.4, 3.75, 2.2, 0.75, "POST /api/explicar/\n(main.py)", "#d1fae5")
caixa(ax, 3.0, 2.55, 6.6, 1.95, "", "#d1fae5")
ax.text(6.3, 4.25, "Fluxo LangGraph (grafo.py) — igual para as duas vias", ha="center", fontsize=8.5, fontweight="bold")
etapas = ["validar", "extrair da\nimagem*", "recuperar\n(RAG)", "montar\nprompt", "gerar\n(LLM)", "verificar"]
for i, e in enumerate(etapas):
    caixa(ax, 3.15 + i*1.07, 2.95, 0.95, 0.85, e, "#a7f3d0", fs=7.5)
    if i: seta(ax, 3.15 + i*1.07 - 0.12, 3.37, 3.15 + i*1.07, 3.37)
seta(ax, 8.975, 2.95, 6.835, 2.95, cor="#b91c1c", rad=0.35)
ax.text(7.55, 2.6, "↺ reprovado: volta ao prompt", fontsize=7.5, color="#b91c1c")
ax.text(3.2, 2.62, "* só na via imagem", fontsize=7, style="italic")
seta(ax, 2.6, 4.1, 3.0, 3.6)
seta(ax, 8.2, 5.5, 1.5, 4.5, rad=0.08)
ax.text(5.2, 5.12, "pedido (JSON)", fontsize=7.5, color="#334155")

ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 2.0, boxstyle="round,pad=0.02", fc="#fff7ed", ec="#f97316", ls="--"))
ax.text(0.25, 1.9, "Camada de apoio", fontsize=9, color="#c2410c", fontweight="bold")
caixa(ax, 0.4, 0.3, 3.0, 1.35, "Base de conhecimento\ngeral/: SHAP, LIME, log-odds,\nguias, salvaguardas\ndominios/medidec/: glossário", "#ffedd5", fs=8)
caixa(ax, 3.7, 0.3, 2.6, 1.35, "Templates de prompt\n(prompts.py)\nguard prompt + estrutura", "#ffedd5", fs=8)
caixa(ax, 6.6, 0.3, 3.1, 1.35, "API do LLM (llm.py)\nformato OpenAI: Groq, Gemini,\nOpenRouter, Ollama (local)", "#ffedd5", fs=8)
seta(ax, 5.765, 2.95, 1.9, 1.65); seta(ax, 6.835, 2.95, 5.0, 1.65); seta(ax, 7.905, 2.95, 8.1, 1.65, estilo="<|-|>")
plt.savefig(f"{S}/fig_arquitetura.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close()

# ---------- Fluxo ----------
fig, ax = plt.subplots(figsize=(8, 8.6)); ax.set_xlim(0, 8); ax.set_ylim(0, 8.6); ax.axis("off")
nos = {
 "START": (3.0, 7.9, 2.0, 0.5, "#e2e8f0"),
 "validar_entrada": (2.6, 6.9, 2.8, 0.65, "#bfdbfe"),
 "extrair_da_imagem": (5.4, 5.85, 2.4, 0.65, "#fde68a"),
 "recuperar_contexto": (2.6, 4.85, 2.8, 0.65, "#bbf7d0"),
 "construir_prompt": (2.6, 3.8, 2.8, 0.65, "#bbf7d0"),
 "gerar": (2.6, 2.75, 2.8, 0.65, "#bbf7d0"),
 "verificar": (2.6, 1.7, 2.8, 0.65, "#fecaca"),
 "END": (3.0, 0.55, 2.0, 0.5, "#e2e8f0"),
}
for n, (x, y, w, h, c) in nos.items():
    caixa(ax, x, y, w, h, n, c, fs=9, bold=True)
def cx(n): x, y, w, h, _ = nos[n]; return x + w/2
def topo(n): x, y, w, h, _ = nos[n]; return y + h
def base(n): return nos[n][1]
seta(ax, 4, base("START"), 4, topo("validar_entrada"))
seta(ax, 3.6, base("validar_entrada"), 3.6, topo("recuperar_contexto"), "pipeline json")
seta(ax, 5.2, base("validar_entrada"), 6.6, topo("extrair_da_imagem"), "pipeline imagem")
seta(ax, 6.6, base("extrair_da_imagem"), 5.2, topo("recuperar_contexto"))
seta(ax, 4, base("recuperar_contexto"), 4, topo("construir_prompt"))
seta(ax, 4, base("construir_prompt"), 4, topo("gerar"))
seta(ax, 4, base("gerar"), 4, topo("verificar"))
seta(ax, 4, base("verificar"), 4, topo("END"), "aprovado ou tentativas esgotadas")
seta(ax, 2.6, 2.0, 2.6, 4.12, cor="#b91c1c", rad=-0.6)
ax.text(0.05, 3.05, "reprovado e\ntentativas ≤\nMAX_RETENTATIVAS\n(volta com os\nmotivos)", fontsize=7.5, color="#b91c1c")
notas = {
 "validar_entrada": "recusa pedido sem variáveis/imagem;\nescolhe o LLM e o domínio",
 "recuperar_contexto": "sigmoide(f(x)) e classe pelo limiar;\nbusca exata + fixa + TF-IDF",
 "construir_prompt": "guard prompt + modelo + dados\n+ documentos + estrutura",
 "gerar": "chamada ao LLM (API OpenAI)",
 "verificar": "4 regras determinísticas, sem IA",
}
for n, t in notas.items():
    x, y, w, h, _ = nos[n]
    if n == "validar_entrada": pos = (0.05, y + 0.95)
    elif n == "recuperar_contexto": pos = (0.05, y + h/2)
    else: pos = (x + w + 0.15, y + h/2)
    ax.text(*pos, t, fontsize=7.2, va="center", color="#475569")
ax.text(5.45, 5.6, "LLM multimodal lê a imagem\n→ JSON no mesmo contrato;\ncorrige só a grafia dos nomes", fontsize=7.2, color="#475569", va="top")
plt.savefig(f"{S}/fig_fluxo.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close()
print("ok")
