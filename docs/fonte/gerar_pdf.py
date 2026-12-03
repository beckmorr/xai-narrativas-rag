"""Gera docs/Guia_narrative-service.pdf (guia de estudo + tutorial de LLMs com visão)."""

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle,
)

S = Path(sys.argv[1])
CASOS = Path(sys.argv[2])
SAIDA = Path(sys.argv[3])

pdfmetrics.registerFont(TTFont("Sans", "/usr/share/fonts/TTF/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Sans-B", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Sans-I", "/usr/share/fonts/TTF/DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("Mono", "/usr/share/fonts/TTF/DejaVuSansMono.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402
registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-B")

AZUL = colors.HexColor("#1e3a8a")
CINZA = colors.HexColor("#475569")
st = {
    "capa": ParagraphStyle("capa", fontName="Sans-B", fontSize=24, leading=30, alignment=TA_CENTER, textColor=AZUL),
    "sub": ParagraphStyle("sub", fontName="Sans", fontSize=12.5, leading=18, alignment=TA_CENTER, textColor=CINZA),
    "h1": ParagraphStyle("h1", fontName="Sans-B", fontSize=16, leading=21, spaceBefore=6, spaceAfter=8, textColor=AZUL),
    "h2": ParagraphStyle("h2", fontName="Sans-B", fontSize=12, leading=16, spaceBefore=10, spaceAfter=4, textColor=AZUL),
    "p": ParagraphStyle("p", fontName="Sans", fontSize=9.6, leading=14, alignment=TA_JUSTIFY, spaceAfter=5),
    "li": ParagraphStyle("li", fontName="Sans", fontSize=9.6, leading=13.5, leftIndent=14, bulletIndent=4, spaceAfter=2.5),
    "cel": ParagraphStyle("cel", fontName="Sans", fontSize=8.3, leading=11),
    "celb": ParagraphStyle("celb", fontName="Sans-B", fontSize=8.3, leading=11, textColor=colors.white),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=7.6, leading=10),
    "leg": ParagraphStyle("leg", fontName="Sans-I", fontSize=8.2, leading=11, alignment=TA_CENTER, textColor=CINZA, spaceAfter=8),
    "box": ParagraphStyle("box", fontName="Sans", fontSize=9.2, leading=13.2, alignment=TA_JUSTIFY),
}

H = []


def h1(t):
    H.append(Paragraph(t, st["h1"]))


def h2(t):
    H.append(Paragraph(t, st["h2"]))


def p(t):
    H.append(Paragraph(t, st["p"]))


def lista(itens, num=False):
    for i, t in enumerate(itens, 1):
        H.append(Paragraph(t, st["li"], bulletText=f"{i}." if num else "•"))
    H.append(Spacer(1, 4))


def codigo(t):
    pre = Preformatted(t.strip("\n"), st["code"])
    tab = Table([[pre]], colWidths=[16.4 * cm])
    tab.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
                             ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                             ("LEFTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 5),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    H.append(tab)
    H.append(Spacer(1, 6))


def caixa(titulo, texto, cor="#eff6ff", borda="#3b82f6"):
    conteudo = [Paragraph(f"<b>{titulo}</b>", st["box"]), Spacer(1, 2), Paragraph(texto, st["box"])]
    tab = Table([[conteudo]], colWidths=[16.4 * cm])
    tab.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(cor)),
                             ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(borda)),
                             ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                             ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    H.append(KeepTogether([tab, Spacer(1, 7)]))


def tabela(cab, linhas, larguras):
    dados = [[Paragraph(c, st["celb"]) for c in cab]] + [[Paragraph(str(c), st["cel"]) for c in l] for l in linhas]
    tab = Table(dados, colWidths=[w * cm for w in larguras], repeatRows=1)
    tab.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), AZUL),
                             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                             ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                             ("VALIGN", (0, 0), (-1, -1), "TOP"),
                             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]))
    H.append(tab)
    H.append(Spacer(1, 8))


def figura(caminho, largura_cm, legenda):
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(str(caminho)).getSize()
    img = Image(str(caminho), width=largura_cm * cm, height=largura_cm * cm * h / w)
    H.append(KeepTogether([img, Paragraph(legenda, st["leg"])]))


# =====================================================================
# CAPA
# =====================================================================
H.append(Spacer(1, 4.2 * cm))
H.append(Paragraph("Módulo de Explicações Narrativas<br/>com LLM + RAG", st["capa"]))
H.append(Spacer(1, 0.6 * cm))
H.append(Paragraph("narrative-service — guia de estudo do que foi implementado<br/>e tutorial de LLMs que leem imagem", st["sub"]))
H.append(Spacer(1, 1.6 * cm))
H.append(Paragraph("TCC: <i>Explicações narrativas com uso de LLM para ferramentas médicas</i><br/>"
                   "Anderson Morbeck Pires — orientação: Profa. Msc. Trícia Souto Santos<br/>"
                   "Ciência da Computação — UESC", st["sub"]))
H.append(Spacer(1, 3.2 * cm))
H.append(Paragraph("Versão de 3 de novembro de 2026", st["sub"]))
H.append(PageBreak())

# =====================================================================
h1("Sumário")
sumario = [
    "PARTE I — O QUE FOI FEITO E POR QUÊ",
    "1. Visão geral em uma página", "2. Onde cada objetivo do TCC foi implementado",
    "3. Conceitos que você precisa dominar", "4. Arquitetura: um serviço separado e genérico",
    "5. O contrato de entrada e saída", "6. O fluxo passo a passo (LangGraph)",
    "7. A base de conhecimento do RAG", "8. Os prompts e as salvaguardas",
    "9. A verificação determinística", "10. O pipeline experimental de imagem",
    "11. A integração com o MediDec", "12. O protocolo de avaliação automatizado",
    "13. O que os primeiros testes mostraram", "14. Decisões de projeto e justificativas",
    "15. Limitações, ética e próximos passos", "16. Perguntas prováveis da banca",
    "17. Como rodar tudo",
    "PARTE II — TUTORIAL: COLOCANDO LLMs QUE LEEM IMAGEM",
    "18. Como um LLM recebe uma imagem", "19. Passo a passo comum a todos os provedores",
    "20. Groq (já configurado)", "21. Ollama — modelo local (recomendado para o MIMIC)",
    "22. Google Gemini", "23. Claude (Anthropic), OpenAI e OpenRouter", "24. Comparando vários LLMs no experimento",
    "25. Problemas comuns e soluções", "Apêndice — arquivos criados e alterados",
]
for s in sumario:
    estilo = st["h2"] if s.startswith("PARTE") else st["li"]
    H.append(Paragraph(s, estilo))
H.append(PageBreak())

# =====================================================================
H.append(Paragraph("PARTE I — O QUE FOI FEITO E POR QUÊ", st["capa"]))
H.append(Spacer(1, 10))
h1("1. Visão geral em uma página")
p("Foi implementado o módulo proposto no seu TCC: um serviço que recebe os dados de um gráfico SHAP "
  "(Waterfall ou Decision Plot) ou LIME, recupera conhecimento relevante numa base própria (RAG), monta um "
  "prompt com salvaguardas, pede a um LLM um relatório narrativo e verifica a resposta com regras "
  "determinísticas antes de entregá-la. Ele tem as duas vias do TCC: a <b>principal</b>, que usa os números "
  "exatos (JSON), e a <b>experimental</b>, em que um LLM multimodal lê a imagem do gráfico.")
p("O módulo se chama <b>narrative-service</b> e fica em <font name='Mono'>06_MediDec/narrative-service/</font>. "
  "Ele é um serviço independente, do mesmo jeito que o <font name='Mono'>shap-render</font> e o "
  "<font name='Mono'>similar-service</font> já eram, e foi feito para ser <b>genérico</b>: o núcleo não sabe "
  "nada sobre o MediDec. Tudo o que é específico do MediDec fica em dois lugares:")
lista([
    "a pasta de conhecimento <font name='Mono'>conhecimento/dominios/medidec/</font> (glossário das 101 variáveis "
    "dos dois modelos e o contexto de cada modelo), gerada automaticamente a partir dos metadados do MediDec;",
    "o arquivo <font name='Mono'>app-interface/src/integration/controladorDeExplicacaoNarrativa.ts</font>, que "
    "converte a predição do MediDec para o contrato genérico do serviço.",
])
p("Outra ferramenta, com outros modelos, usa o mesmo serviço criando a própria pasta de domínio, ou até sem "
  "pasta nenhuma, enviando as descrições das variáveis no pedido.")
caixa("O que foi entregue",
      "• O serviço (FastAPI + LangGraph), com as duas vias, a recuperação em três estratégias, o guard prompt, a "
      "verificação com novas tentativas e a devolução das fontes.<br/>"
      "• A base de conhecimento: guias de leitura do Waterfall, do Decision Plot e do LIME, os fundamentos do SHAP "
      "e do LIME, a escala log-odds, as salvaguardas e o glossário do MediDec.<br/>"
      "• A integração com o MediDec: o botão “Explicar com IA” abaixo do Waterfall, nas duas vias, e o serviço "
      "incluído no <font name='Mono'>rodar_tudo.sh</font> (porta 8005).<br/>"
      "• As ferramentas do protocolo de avaliação: geração dos 12 casos de teste (com imagem, JSON e referência), "
      "o executor que roda casos × LLMs × vias × repetições, a planilha de codificação cega e o cálculo das "
      "métricas do Quadro 7.<br/>"
      "• Seletor do modelo de LLM no painel, alimentado por um catálogo editável (llms.json) com os provedores "
      "recomendados: Groq, Ollama, Claude, OpenAI e Gemini.<br/>"
      "• 24 testes automáticos (sem internet) e testes reais com o MediDec rodando e LLMs da Groq.")
H.append(PageBreak())

# =====================================================================
h1("2. Onde cada objetivo do TCC foi implementado")
tabela(["Objetivo / seção do TCC", "Onde está", "Situação"], [
    ["(b) Base de conhecimento: SHAP, LIME, anatomia dos gráficos, terminologia clínica (3.1.3)",
     "conhecimento/geral/*.json, conhecimento/dominios/medidec/*.json, ferramentas/gerar_conhecimento_medidec.py",
     "Pronto. 8 documentos gerais + 101 variáveis + 2 modelos"],
    ["(c) Arquitetura JSON → recuperação → LLM e protótipo (3.1.4)",
     "app/grafo.py, app/recuperacao.py, app/main.py", "Pronto e testado com o MediDec"],
    ["Recuperação em 3 estratégias: exata, fixa, TF-IDF top-2 (3.1.4)", "app/recuperacao.py, app/conhecimento.py", "Pronto"],
    ["Guard prompt e templates (3.1.6)", "app/prompts.py", "Primeira versão; refinar iterativamente"],
    ["Verificação determinística + nova tentativa (até 2) (3.1.4)", "app/verificacao.py, app/grafo.py", "Pronto"],
    ["Devolver texto, fontes, LLM, pipeline e verificação (3.1.4)", "app/contrato.py (RespostaExplicacao)", "Pronto"],
    ["(f) Pipeline de imagem: LLM multimodal converte imagem em JSON (3.1.5)", "app/extracao.py, nó extrair_da_imagem",
     "Pronto, testado com qwen (Groq)"],
    ["Casos de teste: 2 modelos × 3 gráficos × alto/baixo risco = 12 (3.2.1)", "ferramentas/gerar_casos_teste.py", "Pronto"],
    ["Referência automática extraída do JSON (3.2.2)", "app/referencia.py → referencia.json de cada caso", "Pronto"],
    ["Codificação cega (3.2.3) e procedimento de aplicação (3.2.4)", "avaliacao/executar_protocolo.py", "Pronto"],
    ["(d) Métricas do Quadro 7: acerto, Jaccard, τ de Kendall, erro absoluto, alucinações, entropia (3.2.5)",
     "app/metricas.py, avaliacao/analisar_codificacao.py", "Pronto; a codificação é manual"],
    ["(e) Inspeção de usabilidade com a equipe (3.2.6)", "—", "Atividade humana; os textos saem do executor"],
], [6.2, 6.2, 4.0])
p("Observe que o MediDec ainda <b>não exibe</b> o Decision Plot nem o LIME. O TCC deixa isso fora do escopo "
  "(“o MediDec serve apenas como fonte dos dados”). Para você conseguir testar os três tipos de gráfico, o "
  "gerador de casos calcula o SHAP exatamente como o MediDec faz, calcula o LIME com a biblioteca "
  "<font name='Mono'>lime</font> sobre os mesmos modelos XGBoost e desenha os três gráficos.")

# =====================================================================
h1("3. Conceitos que você precisa dominar")
h2("3.1 SHAP e a propriedade aditiva")
p("O SHAP distribui, entre as variáveis, a diferença entre a saída do modelo para o paciente, <b>f(x)</b>, e o "
  "<b>valor esperado</b> do modelo, <b>E[f(X)]</b>, que é igual para todos os pacientes. A propriedade central é:")
codigo("f(x) = E[f(X)] + soma das contribuições SHAP de todas as variáveis")
p("Essa propriedade é usada em dois lugares do código. No <font name='Mono'>contrato.py</font>, se o pedido "
  "não traz f(x), o serviço calcula f(x) pela soma. No gerador de casos, um <i>assert</i> confere que E[f(X)] + "
  "soma(SHAP) bate com o logito da probabilidade prevista, e confere isso para todo caso gerado.")
h2("3.2 Por que log-odds (e por que isso importa)")
p("O MediDec calcula o SHAP com <font name='Mono'>shap.TreeExplainer(booster)</font> "
  "(<font name='Mono'>prediction_service/api/prediction/model_registry.py</font>). Num XGBoost de "
  "classificação, isso dá valores em <b>log-odds</b> (logito), não em probabilidade. A conversão é a sigmoide:")
codigo("p = 1 / (1 + e^(-f(x)))        f(x) = 0  →  p = 50%")
p("Exemplo real (caso de mortalidade de alto risco): E[f(X)] = −1,662, a soma dos SHAP é +1,160, então "
  "f(x) = −0,502 e p = 1/(1+e^0,502) = 37,7%. Uma contribuição de +1,3 (nPropDiasVM) <b>não</b> significa "
  "“+1,3 ponto percentual”: ela soma 1,3 ao logito. Por isso a base de conhecimento tem um documento só sobre "
  "a escala log-odds, e o guard prompt proíbe converter contribuições individuais em pontos percentuais.")
h2("3.3 Polaridade: o caso do modelo de extubação")
p("No modelo de mortalidade, a classe 1 (óbito) é <b>desfavorável</b>: SHAP positivo aumenta o risco. No "
  "modelo de extubação (EVM), a classe 1 (sucesso) é <b>favorável</b>: SHAP positivo <b>reduz</b> o risco. "
  "Inverter isso é o erro de “inversão de polaridade” documentado por Lee et al. (2025). O contrato tem o "
  "campo <font name='Mono'>classe_positiva_desfavoravel</font>, e essa informação aparece no prompt, na "
  "referência e nas cores dos gráficos.")
h2("3.4 LIME")
p("O LIME perturba o paciente, consulta o modelo nas amostras perturbadas e ajusta um modelo linear local. "
  "Cada barra é uma <b>condição</b> (por exemplo, “nPSVUltimo ≤ 5,00”) com um <b>peso</b>. Ao contrário do "
  "SHAP, os pesos não somam a predição, o intercepto não é o valor esperado e o resultado varia com a "
  "amostragem. Por isso o LIME tem guia de leitura próprio e uma regra específica no guard prompt.")
h2("3.5 RAG, TF-IDF e similaridade de cosseno")
p("RAG (<i>Retrieval-Augmented Generation</i>) significa buscar trechos de uma base no momento da geração e "
  "colocá-los no prompt. A busca por similaridade usa <b>TF-IDF</b>: cada documento vira um vetor em que cada "
  "termo tem peso TF (frequência no documento) × IDF (raridade na base). Termos raros e específicos pesam "
  "mais. A <b>similaridade de cosseno</b> entre o vetor da consulta e o de cada documento mede o quanto eles "
  "compartilham termos relevantes (1 = mesma direção, 0 = nada em comum). O código usa "
  "<font name='Mono'>TfidfVectorizer</font> do scikit-learn, com unigramas e bigramas e sem acentos, e não "
  "precisa de modelo de <i>embedding</i>, como o TCC previa.")
h2("3.6 LangGraph")
p("O LangGraph descreve o fluxo como um <b>grafo de estados</b>. Cada <b>nó</b> é uma função Python que recebe "
  "o estado (um dicionário compartilhado) e devolve as chaves que alterou. As <b>arestas</b> ligam os nós, e "
  "as <b>arestas condicionais</b> escolhem o próximo nó com base no estado. No serviço, uma aresta "
  "condicional escolhe a via (com ou sem extração da imagem) e outra decide se o texto volta à montagem do "
  "prompt. Ver <font name='Mono'>app/grafo.py</font>, função <font name='Mono'>_construir_grafo</font>.")
H.append(PageBreak())

# =====================================================================
h1("4. Arquitetura: um serviço separado e genérico")
figura(S / "fig_arquitetura.png", 16, "Figura 1 — Arquitetura em três camadas, como na Figura 2 do TCC.")
p("As três camadas são as da seção 3.1.4 do TCC. A <b>apresentação</b> é o MediDec em React. O "
  "<b>serviço</b> é uma API FastAPI que executa o fluxo. O <b>apoio</b> reúne a base de conhecimento, os "
  "templates e a API do LLM.")
p("<b>Por que um serviço separado?</b> O MediDec já é organizado em serviços independentes "
  "(<font name='Mono'>prediction_service</font> em Django, <font name='Mono'>shap-render</font> e "
  "<font name='Mono'>similar-service</font> em FastAPI). O módulo do TCC segue o mesmo padrão, e isso "
  "mantém o escopo do TCC separado do desenvolvimento do MediDec: o único arquivo do MediDec com lógica nova "
  "é o controlador de integração.")
p("<b>Por que genérico?</b> A questão de pesquisa fala de “ferramentas médicas de apoio à decisão”, no plural. "
  "O contrato descreve qualquer gráfico SHAP/LIME de classificação binária, e o conhecimento de cada "
  "ferramenta é um plugin (pasta de domínio). O mesmo vale para o LLM: há um único cliente no formato da "
  "API da OpenAI, que Groq, Gemini, OpenRouter, OpenAI e Ollama aceitam.")

# =====================================================================
h1("5. O contrato de entrada e saída")
p("Pedido mínimo para a via principal (<font name='Mono'>POST /api/explicar/</font>):")
codigo("""{
  "pipeline": "json",                      // ou "imagem"
  "tipo_grafico": "shap_waterfall",        // "shap_decision" | "lime"
  "dominio": "medidec",                    // pasta em conhecimento/dominios (opcional)
  "modelo": {
    "id": "BASEPACIENTES21D", "nome": "Mortalidade",
    "classe_positiva": "Óbito", "classe_negativa": "Sobrevida",
    "classe_positiva_desfavoravel": true, "threshold": 0.12
  },
  "grafico": {
    "metodo": "shap", "escala": "log_odds",
    "valor_base": -1.662,                  // E[f(X)]
    "probabilidade": 0.377,                // opcional: calculada por sigmoide se faltar
    "contribuicoes": [
      {"variavel": "nPropDiasVM",  "contribuicao": 1.3022, "valor": 1},
      {"variavel": "cFaixaEtaria", "contribuicao": -0.9628, "valor": 1}
      // ... todas as variáveis
    ]
  },
  "imagem_base64": null,                   // PNG do gráfico, na via imagem
  "descricoes_variaveis": {},              // glossário avulso (ferramentas sem domínio)
  "llm": {"provedor": "groq", "modelo": "openai/gpt-oss-120b"}   // opcional
}""")
p("No LIME, cada contribuição tem também <font name='Mono'>condicao</font> (“nPSVUltimo &lt;= 5.00”), e "
  "<font name='Mono'>valor_base</font> é o intercepto do modelo substituto. Na via imagem, o campo "
  "<font name='Mono'>grafico</font> é opcional e funciona só como <b>gabarito</b>: ele nunca vai para o "
  "LLM e serve apenas para calcular o erro da extração.")
p("A resposta traz: <font name='Mono'>explicacao</font> (o texto), <font name='Mono'>fontes</font> (os "
  "documentos usados, cada um com a estratégia que o recuperou), <font name='Mono'>modelo_llm</font>, "
  "<font name='Mono'>pipeline</font>, <font name='Mono'>verificacao</font> (aprovada, problemas, "
  "tentativas), <font name='Mono'>dados_usados</font> (o JSON recebido ou o extraído da imagem), "
  "<font name='Mono'>avaliacao_extracao</font> e <font name='Mono'>tempo_ms</font>. Devolver as fontes e o "
  "resultado da verificação atende à explicabilidade e à responsabilização (<i>accountability</i>) de "
  "Ni et al. (2025).")
H.append(PageBreak())

# =====================================================================
h1("6. O fluxo passo a passo (LangGraph)")
figura(S / "fig_fluxo.png", 12.5, "Figura 2 — O grafo de estados de app/grafo.py.")
h2("validar_entrada")
p("Recusa pedidos sem as variáveis do gráfico (via JSON) ou sem imagem (via imagem), devolvendo HTTP 400, "
  "como o TCC exige (“evitando um texto sem base nos dados”). Também confere se o tipo de gráfico combina "
  "com o método (lime ↔ lime), carrega a base do domínio e escolhe o LLM: o padrão do .env ou o enviado no "
  "pedido.")
h2("extrair_da_imagem (só na via imagem)")
p("Um LLM multimodal recebe a imagem e um prompt de transcrição (“não interprete, apenas leia”) com as "
  "instruções de leitura de cada tipo de gráfico, e devolve um JSON no mesmo contrato. A resposta é "
  "validada pelo mesmo modelo pydantic da via principal. Se o JSON vier quebrado, o serviço tenta mais uma "
  "vez, informando o erro. Depois há um pós-processamento determinístico que corrige <b>só a grafia</b> dos "
  "nomes (por exemplo, “cFaixaEtaría” → “cFaixaEtaria”), comparando sem acentos e sem maiúsculas com os ids "
  "do glossário. Valores e sinais não são tocados.")
h2("recuperar_contexto")
p("Primeiro faz deduções determinísticas iguais nas duas vias: se a probabilidade não veio e o SHAP está em "
  "log-odds, calcula p = sigmoide(f(x)); se a classe não veio, decide pelo limiar. Depois define o que o "
  "gráfico <b>mostra</b>: as 9 variáveis de maior |contribuição| mais uma linha “demais variáveis”, como o "
  "Waterfall com <font name='Mono'>max_display=10</font>. Em seguida aplica as três estratégias do TCC:")
lista([
    "<b>Busca exata:</b> a definição de cada variável <i>visível</i> no gráfico, pelo id. No caso de "
    "mortalidade são 9 definições, e não 57.",
    "<b>Documentos fixos:</b> o guia de leitura do tipo de gráfico, os fundamentos do método, a escala "
    "log-odds (se for o caso), o contexto do modelo e as duas salvaguardas.",
    "<b>Similaridade TF-IDF:</b> os 2 documentos gerais mais parecidos com a consulta (tipo de gráfico + método "
    "+ modelo + títulos das variáveis), excluindo os já escolhidos e o contexto de outros modelos.",
])
h2("construir_prompt (aumento)")
p("Monta o prompt nesta ordem: guard prompt → contexto do modelo (classes, polaridade, limiar) → tarefa "
  "→ dados do gráfico → documentos recuperados → estrutura da resposta → (nas novas tentativas) os motivos da "
  "reprovação. Os valores categóricos são decodificados pelo glossário (por exemplo, “cFaixaEtaria = 1 "
  "(18 ≤ idade &lt; 50)”). Ver a seção 8.")
h2("gerar")
p("Chama o LLM pelo cliente único (<font name='Mono'>app/llm.py</font>), que trata os limites dos planos "
  "gratuitos: no HTTP 429 espera o tempo que o provedor indica e tenta de novo.")
h2("verificar → nova tentativa ou fim")
p("Aplica as 4 regras (seção 9). Se o texto for reprovado e "
  "<font name='Mono'>tentativas ≤ MAX_RETENTATIVAS</font> (padrão 2), volta para "
  "<font name='Mono'>construir_prompt</font> com os motivos. Esgotado o limite, entrega o texto marcado "
  "como não aprovado. Assim são no máximo 3 gerações, e a taxa de aprovação vira métrica.")
caixa("Por que o fluxo único importa para a metodologia",
      "O TCC exige que as diferenças entre as vias possam ser atribuídas só à forma de entrada. Como as duas "
      "vias passam pelos mesmos nós, com a mesma base, a mesma recuperação, os mesmos templates e a mesma "
      "verificação, essa equivalência é garantida pela estrutura do código, e não por disciplina do "
      "programador. A única diferença é a origem dos números: exatos ou lidos da imagem.")

# =====================================================================
h1("7. A base de conhecimento do RAG")
tabela(["Documento", "Tipo", "Para quê"], [
    ["guia_shap_waterfall", "guia de gráfico", "Como ler o Waterfall: E[f(X)] embaixo, f(x) no topo, setas, 'N other features', erros comuns"],
    ["guia_shap_decision", "guia de gráfico", "Trajetória cumulativa; valor esperado na linha cinza; variáveis omitidas deslocam a entrada"],
    ["guia_lime", "guia de gráfico", "Barras de condições; pesos sem valores escritos; não somar"],
    ["metodo_shap / metodo_lime", "método", "Fundamentos, aditividade (SHAP) e limitações (LIME)"],
    ["escala_log_odds", "método", "Sigmoide; não converter contribuição em pontos percentuais"],
    ["salvaguardas_uso_seguro", "salvaguarda", "Limites da explicação (sem diagnóstico, sem conduta, ressalva)"],
    ["salvaguardas_erros_comuns", "salvaguarda", "Erros documentados: polaridade, base × predição, LIME aditivo..."],
    ["modelo:BASEPACIENTES21D / modelo:EVM", "modelo (domínio)", "Classes, limiar, polaridade e resumo do FAQ do modelo"],
    ["101 variáveis (ex.: nPropDiasVM)", "variável (domínio)", "Definição clínica + códigos das categóricas"],
], [4.6, 2.6, 9.2])
p("O glossário é gerado por <font name='Mono'>ferramentas/gerar_conhecimento_medidec.py</font> a partir de "
  "dados que o MediDec já mantém: <font name='Mono'>mortalidade_feature_schema.json</font> (descrições e "
  "rótulos), a codificação em <font name='Mono'>metadata.json</font>, o dicionário "
  "<font name='Mono'>ALIASES</font> do sprc-transform (as variáveis “...VM” do EVM são as mesmas da "
  "mortalidade, calculadas só nos dias de ventilação) e o FAQ de cada modelo. As 9 variáveis do EVM sem "
  "equivalente (FR, PSV, FiO2, PEEP, HCO3, etc.) foram escritas à mão no script. Se os modelos mudarem, é só "
  "rodar o script de novo.")
caixa("Revisão recomendada",
      "O glossário foi montado a partir dos metadados existentes, e as 9 definições manuais foram escritas por "
      "mim. Peça para alguém da equipe com formação clínica revisar o arquivo "
      "<font name='Mono'>conhecimento/dominios/medidec/glossario.json</font>, porque a qualidade do RAG depende "
      "diretamente dele.", "#fefce8", "#ca8a04")
p("<b>Para adicionar outra ferramenta:</b> crie <font name='Mono'>conhecimento/dominios/&lt;nome&gt;/</font> "
  "com arquivos JSON no formato <font name='Mono'>{id, tipo, titulo, texto, codigos?, modelos?}</font> e "
  "envie <font name='Mono'>\"dominio\": \"&lt;nome&gt;\"</font> no pedido.")

# =====================================================================
h1("8. Os prompts e as salvaguardas")
p("O guard prompt (<font name='Mono'>app/prompts.py</font>, <font name='Mono'>GUARD_PROMPT</font>) vai em "
  "todo prompt, nas duas vias. Cada regra tem uma origem na literatura do seu referencial:")
tabela(["Regra", "Origem"], [
    ["Saída é de modelo estatístico, nunca diagnóstico; sem condutas", "Guard prompt do ContextualSHAP (Dwiyanti et al., 2025); segurança de Lee et al. (2025)"],
    ["Usar só variáveis/valores presentes; declarar o que não puder ser identificado", "Lee et al. (2025); seção 3.1.6 do TCC"],
    ["Diferenciar valor esperado e predição", "Definição de símbolos do ContextualSHAP; erro observado por Lee et al."],
    ["Respeitar a polaridade (classe positiva favorável ou desfavorável)", "Inversão de polaridade em Lee et al. (2025)"],
    ["Não converter log-odds em pontos percentuais", "Decisão deste trabalho (escala real do MediDec)"],
    ["LIME: pesos não aditivos, condições como faixas", "Seções 2.2 e 3.1.6 do TCC"],
    ["Associação, não causalidade", "Confundimento por indicação, citado no FAQ dos modelos"],
    ["Só parágrafos; terminar com a ressalva literal", "Regras verificáveis da seção 3.1.4"],
    ["Interpretar o gráfico sem ensinar a lê-lo; no máximo LIMITE_PALAVRAS (130) palavras",
     "Concisão de Zytek et al. (2024); limite de palavras de Lukassen et al. (2026a)"],
], [8.2, 8.2])
p("A estrutura pedida tem 2 parágrafos curtos e a ressalva: o resultado (probabilidade × limiar e, no SHAP, "
  "saída × valor base) → por que o modelo chegou a ele, a começar pela variável de maior impacto e com no "
  "máximo três fatores de cada lado → ressalva. Ela adapta as etapas de Lee et al. (2025) sem o plano clínico, "
  "por segurança. Na primeira versão, com 3 ou 4 parágrafos e um parágrafo de síntese e limitações, os "
  "textos ficavam longos e explicavam o método em vez de interpretar o gráfico. Por isso o prompt passou a "
  "proibir a explicação do método e a impor o limite de palavras. A ressalva obrigatória é:")
codigo("Este texto é uma interpretação estatística do modelo preditivo e não substitui o\n"
       "julgamento clínico do profissional responsável.")

# =====================================================================
h1("9. A verificação determinística")
tabela(["Regra (seção 3.1.4)", "Como é checada (app/verificacao.py)"], [
    ["Resposta não vazia", "texto sem conteúdo após strip()"],
    ["Termina com a ressalva", "o último parágrafo contém “não substitui” e “julgamento clínico” (sem acentos/maiúsculas)"],
    ["Só parágrafos", "expressões regulares para negrito (** ou __), títulos (#), listas (-, *, •, 1.) e tabelas (|)"],
    ["Cita a variável de maior |contribuição| (ou |peso| no LIME)",
     "aceita o id (nPSVUltimo), o título do glossário, o núcleo do título (“Pressão de suporte”) ou a condição LIME"],
    ["No máximo LIMITE_PALAVRAS palavras (padrão 130)", "conta as palavras dos parágrafos antes da ressalva"],
], [5.5, 10.9])
p("Essas regras não avaliam a qualidade clínica, que é papel do protocolo da seção 3.2. Elas só garantem "
  "requisitos objetivos. Durante os testes, a regra 4 reprovou um texto que citava “pressão de suporte "
  "(PSV)” em vez de “nPSVUltimo”. Era um falso negativo, e a regra passou a aceitar o núcleo do nome "
  "clínico (seção 13).")

# =====================================================================
h1("10. O pipeline experimental de imagem")
p("Seguindo o objetivo (f), a via imagem tem uma etapa de <b>extração</b>: o LLM multimodal converte a imagem "
  "num JSON com a mesma estrutura do exportado pelo MediDec. Daí em diante, o fluxo é o mesmo da via JSON.")
p("Isso permite medir as duas coisas que o objetivo (f) pede:")
lista([
    "<b>Fidelidade da extração</b>, automaticamente: quando o pedido traz o gabarito, a resposta inclui "
    "<font name='Mono'>avaliacao_extracao</font>, com as variáveis encontradas e as inexistentes, o erro "
    "absoluto médio e máximo das contribuições, a proporção de sinais corretos, o erro no valor base, em f(x) "
    "e na probabilidade, o acerto da variável principal, o Jaccard dos top-3 e o τ de Kendall da ordem.",
    "<b>Qualidade da explicação resultante</b>: pela mesma codificação e pelas mesmas métricas da via JSON.",
])
caixa("Decisão: a geração recebe o JSON extraído, não a imagem de novo",
      "Por padrão, a imagem vai só para a extração. A geração recebe o JSON extraído, avisada de que ele "
      "pode conter erros de leitura. Com isso, a única diferença entre as vias é a <b>origem dos números</b> "
      "(exatos ou lidos), o que isola o efeito da leitura visual e é o que o objetivo (f) descreve. Há uma "
      "opção (<font name='Mono'>REENVIAR_IMAGEM_NA_GERACAO=true</font>) para a geração também receber a "
      "imagem, mas o prompt fica bem maior e não cabe no limite gratuito da Groq. Se você quiser testar essa "
      "variante, ela pode virar uma terceira condição do experimento.")

# =====================================================================
h1("11. A integração com o MediDec")
lista([
    "<b>controladorDeExplicacaoNarrativa.ts</b> (novo): converte <font name='Mono'>PredictionData</font> "
    "(probabilidade, threshold, shap.expected_value, shap.features) e as classes do modelo para o contrato, "
    "com <font name='Mono'>dominio: \"medidec\"</font>, <font name='Mono'>escala: \"log_odds\"</font> e "
    "a polaridade dada por <font name='Mono'>classe1EhDesfavoravel()</font>, a mesma função que colore os "
    "gráficos.",
    "<b>ExplicacaoNarrativa.tsx</b> (novo): o painel “Explicação narrativa (LLM + RAG)”, com o seletor de via, o "
    "botão “Explicar com IA”, o texto, o selo da verificação, o LLM, as tentativas, o tempo e as fontes "
    "consultadas.",
    "<b>ShapWaterfallChart.tsx</b>: nova propriedade <font name='Mono'>onImagemPronta</font>, que entrega o "
    "PNG exatamente como exibido. A via imagem usa essa imagem, como pede a seção 3.2.1.",
    "<b>Visualizar.tsx</b>: o painel aparece abaixo do Waterfall, na amostra original e na ajustada.",
    "<b>Seletor de modelo</b>: o mesmo painel tem um seletor do LLM usado no RAG, com os modelos do "
    "catálogo <font name='Mono'>llms.json</font> (seção 19).",
    "<b>rodar_tudo.sh</b>: cria o ambiente do serviço, sobe-o na porta 8005 e define "
    "<font name='Mono'>VITE_NARRATIVE_URL</font>.",
])
p("A verificação foi feita assim: TypeScript e ESLint sem erros. Com os 5 serviços no ar, uma predição real "
  "do paciente de alto risco (98,0%) foi convertida pelo mesmo mapeamento do controlador e explicada em 4 s, "
  "com a verificação aprovada. O CORS libera a origem do frontend. <b>Ainda não foi testado</b> o clique "
  "no botão dentro do navegador.")
H.append(PageBreak())

# =====================================================================
h1("12. O protocolo de avaliação automatizado")
h2("Passo 1 — gerar os casos (seção 3.2.1)")
codigo(".venv/bin/python ferramentas/gerar_casos_teste.py            # 12 casos\n"
       ".venv/bin/python ferramentas/gerar_casos_teste.py --limitrofes   # + casos perto do limiar")
p("Para cada modelo, o script escolhe o paciente mediano acima e abaixo do limiar (alto e baixo risco; no "
  "EVM, alto risco é baixa chance de sucesso) e cria uma pasta por gráfico, com "
  "<font name='Mono'>caso.json</font> (o pedido), <font name='Mono'>imagem.png</font> (desenhada a partir "
  "desses mesmos dados) e <font name='Mono'>referencia.json</font>. A opção "
  "<font name='Mono'>--limitrofes</font> atende à priorização de “casos de interpretação menos evidente” "
  "prevista no TCC.")
h2("Passo 2 — a referência (seção 3.2.2)")
p("<font name='Mono'>app/referencia.py</font> extrai do JSON, antes de rodar os pipelines e sem avaliador: "
  "(a) a predição, o valor base e se a predição ficou acima da base; (b) e (c) as 3 variáveis que mais "
  "aumentam e as 3 que mais reduzem o risco, já com a polaridade aplicada; (d) a variável principal e o "
  "sentido dela. Também guarda a ordem completa de importância e o sentido de <i>todas</i> as variáveis, "
  "para conferir qualquer variável que o texto citar.")
h2("Passo 3 — rodar (seção 3.2.4 b)")
codigo(""".venv/bin/python avaliacao/executar_protocolo.py \\
    --llms-texto groq:openai/gpt-oss-120b \\
    --llms-visao groq:qwen/qwen3.8-27b ollama:qwen2.5vl:7b \\
    --repeticoes 5 --pausa 20""")
p("Os modelos multimodais rodam nas <b>duas</b> vias, para que cada comparação use o mesmo LLM, e os de texto "
  "rodam só na via JSON, como define a seção 3.1.5. O executor gera <font name='Mono'>resultados.jsonl</font>, "
  "<font name='Mono'>resumo_automatico.csv</font> (aprovação na verificação, tentativas, tempo e erro da "
  "extração), <font name='Mono'>codificacao_cega.csv</font> (os textos embaralhados, sem via nem LLM) e "
  "<font name='Mono'>chave_codificacao.csv</font>, que você só deve abrir depois de codificar.")
h2("Passo 4 — codificar (seção 3.2.3) e analisar (seção 3.2.5)")
p("Preencha as colunas da planilha cega. Listas de variáveis vão separadas por ponto e vírgula, "
  "interpretação global como concordante/parcial/discordante e alucinações como número. Depois rode:")
codigo(".venv/bin/python avaliacao/analisar_codificacao.py resultados/<lote>")
tabela(["Critério do Quadro 3", "Coluna em metricas_resumo.csv"], [
    ["Leitura global", "erro_probabilidade, erro_valor_previsto, erro_valor_base, acerto_acima_base"],
    ["Variável principal", "acerto_variavel_principal"],
    ["Fatores de aumento e redução", "jaccard_aumentam, jaccard_reduzem, prop_sentido_correto"],
    ["Ordem de importância", "kendall_tau"],
    ["Alucinações", "alucinacoes_por_texto"],
    ["Interpretação global", "concordante / parcial / discordante"],
    ["Consistência", "entropia_principal, entropia_top3 (entre as repetições do mesmo caso)"],
], [5.0, 11.4])
p("A entropia é a de Shannon (em bits) da distribuição das respostas entre repetições: 0 significa que as 5 "
  "gerações apontaram a mesma variável principal. O teste de Wilcoxon pareado, citado no TCC, pode ser feito "
  "a partir de <font name='Mono'>metricas_por_texto.csv</font> com "
  "<font name='Mono'>scipy.stats.wilcoxon</font>, que já está instalado.")

# =====================================================================
h1("13. O que os primeiros testes mostraram")
caixa("Atenção",
      "Estes números vêm de testes de desenvolvimento, quase todos com uma única execução. Eles servem para "
      "mostrar que o instrumento funciona, não como resultados do TCC.", "#fef2f2", "#dc2626")
h2("Via JSON — mortalidade, alto risco (gpt-oss-120b, aprovado na 1ª tentativa, 2,8 s)")
p("<i>“O modelo de mortalidade apresenta um valor esperado de log-odds de –1,6622 [...]. Para este paciente, a "
  "soma das contribuições das variáveis eleva o log-odds para –0,5018, o que se traduz em uma probabilidade "
  "prevista de óbito de 37,7%. Como esse valor está acima do limiar operacional de 12%, a classe indicada pelo "
  "modelo é Óbito. A maior contribuição positiva vem da proporção de dias em ventilação mecânica "
  "(nPropDiasVM = 1,0), que adiciona +1,3022 ao log-odds [...]. Em contraste, a faixa etária jovem "
  "(cFaixaEtaria = 1, correspondente a 18-49 anos) gera uma contribuição negativa de –0,9628 [...]”</i>")
p("O texto separa o valor base da predição, mantém os números em log-odds, decodifica a faixa etária pelo "
  "glossário e respeita a polaridade.")
figura(CASOS / "mortalidade_alto_risco_shap_waterfall" / "imagem.png", 12.5,
       "Figura 3 — Waterfall do caso acima, gerado no mesmo estilo do shap-render do MediDec.")
h2("Via JSON — extubação, LIME (gpt-oss-120b)")
p("O texto leu corretamente que “nPSVUltimo ≤ 5,00” tem peso positivo e por isso <i>aumenta a probabilidade "
  "de sucesso</i> (classe favorável), e citou as condições como faixas. Houve uma falha de formatação "
  "(“nFiO2Ultimo 40,00 &lt; ≤ 50,00”), do tipo que a codificação manual deve registrar.")
h2("Via imagem — fidelidade da extração (qwen/qwen3.8-27b)")
tabela(["Gráfico", "Valores escritos?", "Erro médio das contribuições", "Sinal correto", "Principal correta"], [
    ["SHAP Waterfall (mortalidade)", "sim", "0,002", "100%", "sim"],
    ["SHAP Waterfall (EVM, imagem real do shap-render)", "sim", "0,002", "100%", "sim"],
    ["SHAP Decision Plot (mortalidade, baixo risco)", "não", "0,550", "40%", "sim"],
    ["LIME (mortalidade, alto risco)", "não (só eixo)", "0,004", "100%", "sim"],
], [5.6, 2.6, 3.4, 2.4, 2.4])
p("O padrão bate com a hipótese da seção 3.1.5 (He et al., 2026): quando os valores estão escritos, a "
  "leitura é quase perfeita, e no Decision Plot, que exige inferir a contribuição pelo deslocamento da linha, "
  "o erro cresce muito. O LIME foi melhor do que se esperava, talvez por ter poucas barras e eixo com marcas "
  "bem espaçadas. Isso merece atenção no experimento completo.")
h2("Dois achados qualitativos")
lista([
    "<b>Falso negativo da verificação.</b> O texto da via imagem (EVM) citou “pressão de suporte (PSV)” e foi "
    "reprovado 3 vezes por não citar “nPSVUltimo”. A regra foi ajustada para aceitar o núcleo do nome "
    "clínico, e há um teste automático para isso. Vale citar como exemplo de calibração das regras.",
    "<b>Imprecisão clínica que nenhuma regra pega.</b> No mesmo texto, uma PSV de 10 cmH2O foi chamada de "
    "“pressão de suporte baixa”. Isso mostra por que a verificação determinística não substitui a "
    "codificação manual nem a inspeção pela equipe, em linha com Lukassen et al. (2026b) e Marusich et al. "
    "(2026).",
])

# =====================================================================
h1("14. Decisões de projeto e justificativas")
tabela(["Decisão", "Justificativa"], [
    ["Serviço separado (porta 8005)", "Mesmo padrão dos outros serviços do MediDec; separa o escopo do TCC"],
    ["Contrato genérico + domínios", "A questão de pesquisa é sobre ferramentas médicas em geral; o MediDec é o estudo de caso"],
    ["Busca exata só nas variáveis visíveis", "O TCC diz “cada variável citada no gráfico”; com as 57 definições o prompt estourava o limite (9,6 mil tokens) e trazia conteúdo que o leitor não vê"],
    ["TF-IDF, sem embeddings", "Previsto no TCC; base pequena e com termos técnicos; sem dependência de outro modelo"],
    ["Excluir contexto de outros modelos da similaridade", "O teste mostrou o contexto do EVM entrando num caso de mortalidade"],
    ["Probabilidade por sigmoide e classe pelo limiar", "Conta exata e sem IA; o Waterfall mostra f(x), não p; vale igual para as duas vias"],
    ["Imagem só na extração", "Isola a origem dos números (objetivo f); cabe no plano gratuito"],
    ["Correção só da grafia dos nomes lidos", "Sem ela a busca exata falha por um acento; valores não são alterados"],
    ["Cliente único no formato OpenAI", "Trocar de LLM é só configuração; atende “testar diferentes LLMs” (Lukassen et al., 2026a)"],
    ["max_tokens configurável por modelo", "O qwen gratuito na Groq aceita no máximo 1.000 tokens de saída por minuto"],
    ["Até 2 novas tentativas (3 gerações)", "“Limite inicial de duas tentativas” (seção 3.1.4); configurável"],
    ["Temperatura 0,2", "Pouca variação, mas não zero, para a entropia entre repetições ter o que medir; configurável"],
    ["LIME calculado no gerador de casos", "O MediDec ainda não tem LIME; os pesos vêm dos mesmos modelos XGBoost"],
], [5.2, 11.2])

# =====================================================================
h1("15. Limitações, ética e próximos passos")
caixa("Ponto ético que você precisa resolver (seção 3.2.7)",
      "Os casos de teste e os pacientes de <font name='Mono'>pacientes_teste/</font> vêm de bases derivadas do "
      "MIMIC-IV. Durante o desenvolvimento, <b>enviei à Groq</b> os valores agregados das variáveis (proporções, "
      "faixa etária, últimos parâmetros ventilatórios), as contribuições SHAP e as imagens dos gráficos de "
      "cerca de seis pacientes, sem identificador nem datas. O protótipo anterior, do PIBITI, também usava a "
      "Groq. O TCC diz que os casos só serão processados por provedores que não retenham as requisições nem as "
      "usem para treino, ou por modelos locais. <b>Antes do experimento</b>, confira a política de dados da "
      "Groq e as orientações do PhysioNet para LLMs on-line, e converse com a orientadora sobre esses envios. "
      "O caminho mais seguro é rodar o experimento com o <b>Ollama</b> (seção 21), que não envia nada para "
      "fora.", "#fef2f2", "#dc2626")
lista([
    "O MediDec só exibe o Waterfall. O Decision Plot e o LIME existem no serviço e nos casos de teste, mas não "
    "na tela.",
    "Os templates são uma primeira versão; a seção 3.1.6 prevê refiná-los iterativamente. Os textos de teste "
    "estão longos, e Dwiyanti et al. (2025) notaram que médicos preferem textos concisos.",
    "Os limites da Groq gratuita (≈ 7 a 8 mil tokens de entrada e 1.000 de saída por minuto no qwen) deixam "
    "a via imagem lenta, perto de 1 minuto por caso. Para 12 casos × 5 repetições × vias × LLMs, planeje "
    "horas ou use o Ollama.",
    "O glossário precisa de revisão clínica (seção 7).",
    "Não houve teste do botão no navegador; faça um teste manual antes de mostrar à equipe.",
    "Próximos passos: (1) resolver a questão ética e escolher os LLMs; (2) rodar o executor completo; "
    "(3) codificar às cegas; (4) inspeção pela equipe; (5) escrever os capítulos 5 e 6.",
])

# =====================================================================
h1("16. Perguntas prováveis da banca")
qa = [
    ("Por que RAG, se o glossário caberia inteiro no prompt?",
     "Porque o RAG escolhe o que é relevante para <i>este</i> gráfico: as 9 variáveis visíveis, o guia "
     "<i>deste</i> tipo de gráfico e o contexto <i>deste</i> modelo. A base completa tem mais de 110 "
     "documentos e estouraria o limite do prompt; além disso, contexto irrelevante piora a geração. A "
     "resposta também devolve as fontes, o que dá rastreabilidade (Ni et al., 2025)."),
    ("Por que TF-IDF e não embeddings?",
     "A base é pequena e técnica, os nomes de variáveis funcionam como chaves exatas (por isso a busca "
     "principal é exata), e o TF-IDF não exige outro modelo nem envio de dados a terceiros. A similaridade só "
     "complementa com 2 documentos gerais."),
    ("Como você garante que as duas vias são comparáveis?",
     "Pela estrutura: o mesmo grafo, os mesmos nós, a mesma base, a mesma recuperação, os mesmos templates e a "
     "mesma verificação, e o mesmo LLM multimodal nas duas vias. Só muda a origem dos números."),
    ("A verificação garante que o texto está correto?",
     "Não, e isso é intencional: ela garante requisitos objetivos (formato, ressalva, variável principal). A "
     "correção é medida pelo protocolo contra a referência. O exemplo da “PSV baixa” mostra a diferença."),
    ("Os valores SHAP no texto estão em quê?",
     "Em log-odds, porque o MediDec usa TreeExplainer sobre o booster XGBoost. A probabilidade é a sigmoide de "
     "f(x). O gerador de casos confere a aditividade em todo caso."),
    ("O que acontece se o LLM inventar uma variável?",
     "Na via imagem, a extração registra as variáveis inexistentes no gabarito. No texto, isso entra como "
     "alucinação na codificação, e as variáveis citadas fora da referência contam como sentido errado em "
     "prop_sentido_correto."),
    ("Isso funciona fora do MediDec?",
     "Sim. O contrato é genérico; basta outra pasta de domínio, ou nenhuma, enviando "
     "descricoes_variaveis. O endpoint /api/renderizar/ e os testes usam variáveis inventadas."),
]
for pergunta, resposta in qa:
    H.append(KeepTogether([Paragraph(f"<b>P: {pergunta}</b>", st["p"]), Paragraph(f"R: {resposta}", st["p"])]))

# =====================================================================
h1("17. Como rodar tudo")
codigo("""# Tudo junto (MediDec + narrative-service), a partir de 06_MediDec/
./rodar_tudo.sh                      # abre http://localhost:5173

# Só o serviço, a partir de 06_MediDec/narrative-service/
.venv/bin/uvicorn app.main:app --port 8005     # docs em http://localhost:8005/docs

# Testes automáticos (sem internet)
.venv/bin/python -m pytest

# Regenerar o glossário do MediDec e os casos de teste
.venv/bin/python ferramentas/gerar_conhecimento_medidec.py
.venv/bin/python ferramentas/gerar_casos_teste.py""")
p("No MediDec: escolha um modelo no Preditor, carregue um paciente, gere a predição e, na tela de resultados, "
  "use o painel “Explicação narrativa (LLM + RAG)” abaixo do gráfico Waterfall.")
H.append(PageBreak())

# =====================================================================
H.append(Paragraph("PARTE II — TUTORIAL: COLOCANDO LLMs QUE LEEM IMAGEM", st["capa"]))
H.append(Spacer(1, 10))
h1("18. Como um LLM recebe uma imagem")
p("Um LLM multimodal (ou “com visão”) aceita imagens junto com o texto. Todos os provedores usados aqui "
  "aceitam o mesmo formato, o da API da OpenAI: a imagem vai em base64 dentro da mensagem. É isso que "
  "<font name='Mono'>app/llm.py</font> monta:")
codigo("""POST {base_url}/chat/completions
{
  "model": "qwen/qwen3.8-27b",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "Leia este gráfico e devolva um JSON ..."},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo..."}}
    ]
  }],
  "temperature": 0.2
}""")
p("Um modelo só de texto recusa esse formato (na Groq, o erro é “messages[0].content must be a string”). Por "
  "isso, antes de usar um modelo, teste-o com o script da seção 19.")

h1("19. Passo a passo comum a todos os provedores")
lista([
    "Obtenha a chave de API do provedor (o Ollama não precisa).",
    "Coloque-a no arquivo <font name='Mono'>narrative-service/.env</font> (copie de "
    "<font name='Mono'>.env.exemplo</font> se não existir). <b>Nunca</b> versione o .env.",
    "Liste os modelos: <font name='Mono'>.venv/bin/python ferramentas/testar_llm_visao.py --provedor "
    "&lt;provedor&gt;</font>",
    "Teste a leitura de um gráfico com dados inventados: <font name='Mono'>... --provedor &lt;provedor&gt; "
    "--modelo &lt;nome&gt;</font>. O script desenha um Waterfall de exemplo, pede a extração e confere f(x) "
    "e a variável principal. No fim, mostra as linhas exatas para colocar no .env.",
    "No .env, preencha <font name='Mono'>LLM_PROVEDOR_VISAO</font>, <font name='Mono'>LLM_MODELO_VISAO</font> e, "
    "se o plano exigir, <font name='Mono'>LLM_MAX_TOKENS_VISAO</font>.",
    "Reinicie o serviço (ou o <font name='Mono'>rodar_tudo.sh</font>). Confira em "
    "<font name='Mono'>http://localhost:8005/api/llm/</font>.",
], num=True)
h2("Escolhendo o modelo na interface")
p("No painel “Explicação narrativa (LLM + RAG)” do MediDec há um seletor <b>Modelo</b> ao lado do seletor de via. "
  "“Modelo padrão” usa o que está no .env. A lista vem do arquivo <font name='Mono'>narrative-service/llms.json</font>, "
  "que já traz os modelos recomendados: GPT-OSS 120B e Qwen 3.8 (Groq), Gemma 3 4B e Qwen 2.5 VL 7B (Ollama), "
  "Claude Opus 5.5 e Sonnet 5.5, GPT-4o e Gemini 2.5 Flash. Um modelo aparece desabilitado, com o motivo, enquanto "
  "faltar a chave no .env ou, no Ollama, enquanto o servidor não estiver rodando ou o modelo não estiver baixado. "
  "Na via imagem só aparecem os modelos que leem imagem. Assim que você colocar a chave no .env e reiniciar o "
  "serviço, o modelo fica disponível, sem mexer no código.")
p("Para acrescentar um modelo, inclua uma entrada no <font name='Mono'>llms.json</font>:")
codigo('''{
  "provedor": "ollama",            // groq | ollama | anthropic | openai | gemini
  "modelo": "gemma3:12b",          // nome exato no provedor
  "rotulo": "Gemma 3 12B — Ollama (local)",
  "visao": true,                   // lê imagem? (define se aparece na via imagem)
  "max_tokens": 1000,              // opcional (limites de planos gratuitos)
  "observacao": "texto de ajuda mostrado ao passar o mouse"
}''')
codigo("""# Exemplo de saída do teste
Enviando um Waterfall de teste para groq:qwen/qwen3.8-27b ...
f(x) lido: -1.0  (correto: -1.000)  OK
Variável principal lida: lactato  (correta: lactato)  OK
O modelo lê imagens e leu o gráfico corretamente. Para usá-lo, ponha no .env:
  LLM_PROVEDOR_VISAO=groq
  LLM_MODELO_VISAO=qwen/qwen3.8-27b""")
caixa("Os nomes de modelos mudam",
      "Os provedores lançam e retiram modelos com frequência; o llama-4-scout que o protótipo do PIBITI usava, "
      "por exemplo, não existe mais na Groq. Os nomes deste tutorial valem para novembro de 2026. Se algum "
      "não funcionar, liste os modelos (passo 3) e teste outro.", "#fefce8", "#ca8a04")

h1("20. Groq (já configurado)")
p("Hoje o seu <font name='Mono'>.env</font> já usa a Groq nas duas vias: "
  "<font name='Mono'>openai/gpt-oss-120b</font> (só texto, via JSON) e <font name='Mono'>qwen/qwen3.8-27b</font> "
  "(lê imagem). A conta gratuita não pede cartão, mas tem limites por minuto: no qwen, cerca de 7 mil tokens de "
  "entrada e 1.000 de saída, por isso <font name='Mono'>LLM_MAX_TOKENS_VISAO=1000</font>. O serviço espera "
  "sozinho quando a Groq pede (HTTP 429), mas uma explicação pela via imagem leva perto de 1 minuto. Chaves "
  "em console.groq.com → API Keys.")
codigo("LLM_PROVEDOR=groq\nLLM_MODELO=openai/gpt-oss-120b\n"
       "LLM_PROVEDOR_VISAO=groq\nLLM_MODELO_VISAO=qwen/qwen3.8-27b\nLLM_MAX_TOKENS_VISAO=1000\nGROQ_API_KEY=gsk_...")

h1("21. Ollama — modelo local (recomendado para o MIMIC)")
p("O Ollama roda o LLM no seu computador. Nada sai da máquina, o que resolve a questão ética da seção 15. "
  "Não tem custo nem limite por minuto; o preço é precisar de hardware e ser mais lento sem GPU.")
lista([
    "Instale. No Arch Linux: <font name='Mono'>sudo pacman -S ollama</font> (CPU), "
    "<font name='Mono'>ollama-cuda</font> (GPU NVIDIA) ou <font name='Mono'>ollama-rocm</font> (GPU AMD).",
    "Inicie o servidor: <font name='Mono'>sudo systemctl start ollama</font> (ou <font name='Mono'>ollama serve</font> "
    "num terminal).",
    "Baixe um modelo com visão, por exemplo <font name='Mono'>ollama pull qwen2.5vl:7b</font> (≈ 6 GB). "
    "Alternativas: <font name='Mono'>gemma3:12b</font>, <font name='Mono'>llama3.2-vision:11b</font>. Modelos "
    "de 7B a 12B precisam de cerca de 8 a 16 GB de RAM (ou de VRAM, na GPU).",
    "Teste: <font name='Mono'>.venv/bin/python ferramentas/testar_llm_visao.py --provedor ollama --modelo "
    "qwen2.5vl:7b</font>",
    "Configure o .env (abaixo). Em CPU, aumente o <font name='Mono'>LLM_TIMEOUT</font>.",
], num=True)
codigo("LLM_PROVEDOR_VISAO=ollama\nLLM_MODELO_VISAO=qwen2.5vl:7b\nLLM_TIMEOUT=600\n"
       "# OLLAMA_BASE_URL=http://localhost:11434/v1   (padrão)\n\n"
       "# Também dá para usar o Ollama na via JSON:\n# LLM_PROVEDOR=ollama\n# LLM_MODELO=qwen2.5vl:7b")

h1("22. Google Gemini")
p("Os modelos Gemini leem imagens e o Google oferece um endpoint compatível com a OpenAI, que o serviço já "
  "conhece. Crie a chave em aistudio.google.com → Get API key.")
codigo("LLM_PROVEDOR_VISAO=gemini\nLLM_MODELO_VISAO=gemini-2.5-flash\nGEMINI_API_KEY=AIza...")
p("No PIBITI, a chave autenticava mas a geração devolvia <b>403 PERMISSION_DENIED</b>, porque o projeto do "
  "Google Cloud exigia faturamento. Se isso acontecer, ative o faturamento no projeto ligado à chave; a cota "
  "gratuita continua valendo. Atenção ética: no nível gratuito, o Google pode usar os dados enviados para "
  "melhorar os produtos, então não envie casos do MIMIC por esse plano.")

h1("23. Claude (Anthropic), OpenAI e OpenRouter")
p("<b>Claude</b> (console.anthropic.com → API Keys) lê imagens e é chamado pelo SDK oficial da Anthropic, porque "
  "a API dele não usa o formato da OpenAI: o adaptador está em <font name='Mono'>app/llm.py</font> "
  "(<font name='Mono'>_gerar_anthropic</font>). O catálogo já traz o Claude Opus 5.5 (US$ 4 / 20 por milhão de "
  "tokens de entrada/saída) e o Claude Sonnet 5.5 (US$ 2 / 10). Se um classificador de segurança recusar o "
  "pedido, o serviço pede à Anthropic que tente de novo em outro modelo (<font name='Mono'>fallbacks: "
  "\"default\"</font>); se ainda assim houver recusa, o erro aparece na tela.")
codigo("LLM_PROVEDOR_VISAO=anthropic\nLLM_MODELO_VISAO=claude-sonnet-5-5\nANTHROPIC_API_KEY=sk-ant-...")
p("<b>OpenRouter</b> (openrouter.ai) dá acesso, com uma só chave, a modelos de vários fabricantes, inclusive "
  "alguns gratuitos (sufixo <font name='Mono'>:free</font>). Na lista de modelos, filtre por entrada de "
  "imagem (<i>input modalities: image</i>). Nas configurações de privacidade da conta, dá para bloquear "
  "provedores que retêm dados ou treinam com eles.")
codigo("LLM_PROVEDOR_VISAO=openrouter\nLLM_MODELO_VISAO=<id copiado do site, ex.: qwen/...-vl...>\nOPENROUTER_API_KEY=sk-or-...")
p("<b>OpenAI</b> (platform.openai.com) é paga, mas é a referência da literatura (GPT-4o em Ravishankara, 2026).")
codigo("LLM_PROVEDOR_VISAO=openai\nLLM_MODELO_VISAO=gpt-4o-mini\nOPENAI_API_KEY=sk-...")
p("<b>Outros servidores</b> compatíveis (LM Studio, vLLM): use <font name='Mono'>LLM_PROVEDOR_VISAO=custom</font> "
  "e <font name='Mono'>CUSTOM_BASE_URL</font>/<font name='Mono'>CUSTOM_API_KEY</font>.")

h1("24. Comparando vários LLMs no experimento")
p("O .env define só o padrão. Para o experimento, informe os LLMs na linha de comando do executor, no formato "
  "<font name='Mono'>provedor:modelo</font>. Cada provedor usado precisa da própria chave no .env:")
codigo(""".venv/bin/python avaliacao/executar_protocolo.py \\
    --llms-texto groq:openai/gpt-oss-120b \\
    --llms-visao ollama:qwen2.5vl:7b ollama:gemma3:12b groq:qwen/qwen3.8-27b \\
    --repeticoes 5""")
p("Pela API, um pedido isolado também pode escolher o LLM: "
  "<font name='Mono'>\"llm\": {\"provedor\": \"ollama\", \"modelo\": \"gemma3:12b\"}</font>.")

h1("25. Problemas comuns e soluções")
tabela(["Sintoma", "Causa provável", "O que fazer"], [
    ["“Nenhum LLM multimodal configurado”", "LLM_MODELO_VISAO vazio", "Preencha no .env e reinicie"],
    ["“Falta a chave de API do provedor”", "Variável *_API_KEY vazia", "Coloque a chave no .env"],
    ["HTTP 400 “content must be a string” / “does not support images”", "Modelo só de texto", "Use um modelo com visão (seção 19)"],
    ["HTTP 413 “Request too large”", "Prompt maior que o limite por minuto do plano", "Mantenha REENVIAR_IMAGEM_NA_GERACAO=false; reduza MAX_VARIAVEIS_GRAFICO; troque de plano ou provedor"],
    ["HTTP 429 “output tokens per minute”", "max_tokens padrão acima do limite", "Defina LLM_MAX_TOKENS_VISAO (ex.: 1000)"],
    ["HTTP 429 repetido", "Limite por minuto", "O serviço já espera; no executor, use --pausa 20"],
    ["HTTP 403 PERMISSION_DENIED (Gemini)", "Projeto sem faturamento", "Ative o faturamento no Google Cloud"],
    ["“não devolveu um JSON válido”", "Modelo fraco para extração", "Teste outro modelo; modelos maiores leem melhor"],
    ["Timeout", "Modelo local em CPU", "Aumente LLM_TIMEOUT; use um modelo menor"],
    ["Texto “não aprovado na verificação”", "LLM descumpriu as regras 3 vezes", "Veja os problemas na resposta; ajuste o prompt ou troque o LLM"],
], [4.6, 4.2, 7.6])

# =====================================================================
h1("Apêndice — arquivos criados e alterados")
codigo("""06_MediDec/
├── narrative-service/                      (NOVO — o módulo do TCC)
│   ├── app/            main, contrato, grafo, conhecimento, recuperacao, prompts, llm,
│   │                   catalogo, extracao, verificacao, referencia, metricas, renderizacao, config
│   ├── conhecimento/   geral/ (8 documentos)  dominios/medidec/ (glossário + modelos)
│   ├── ferramentas/    gerar_conhecimento_medidec, gerar_casos_teste, testar_llm_visao
│   ├── avaliacao/      executar_protocolo, analisar_codificacao
│   ├── llms.json       catálogo de LLMs do seletor da interface (catalogo.py)
│   ├── tests/          test_servico.py (24 testes)
│   ├── casos_teste/    12 casos gerados (fora do git: dados do MIMIC)
│   ├── docs/           este guia
│   ├── .env            chaves (fora do git)   .env.exemplo   README.md   requirements*.txt
├── app-interface/src/
│   ├── integration/controladorDeExplicacaoNarrativa.ts   (NOVO)
│   ├── components/ExplicacaoNarrativa.tsx                (NOVO)
│   ├── components/ShapWaterfallChart.tsx                 (alterado: onImagemPronta)
│   └── pages/Visualizar.tsx                              (alterado: painel abaixo do Waterfall)
├── app-interface/.env.development.local                  (+ VITE_NARRATIVE_URL)
└── rodar_tudo.sh                                         (alterado: 5º serviço, porta 8005)""")


def rodape(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7.5)
    canvas.setFillColor(CINZA)
    if doc.page > 1:
        canvas.drawString(2 * cm, 1.2 * cm, "narrative-service — guia de estudo e tutorial")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
    canvas.restoreState()


doc = SimpleDocTemplate(str(SAIDA), pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm,
                        topMargin=2 * cm, bottomMargin=2 * cm, title="Guia do narrative-service",
                        author="Anderson Morbeck Pires", subject="Módulo de explicações narrativas com LLM + RAG")
doc.build(H, onFirstPage=rodape, onLaterPages=rodape)
print("PDF gerado:", SAIDA)
