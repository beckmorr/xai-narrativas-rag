"""Monta o material da avaliação técnica da qualidade das explicações (seção 3.2 do TCC).

Lê material.json (gráficos, condições, textos e critérios) e gera, na pasta de saída:

    caderno_V1.pdf ... caderno_VN.pdf  -> um caderno por versão do rodízio. Em cada gráfico,
                                          os textos aparecem como Texto A, B, C... numa ordem
                                          que muda de versão para versão (quadrado latino), sem
                                          indicar de qual condição veio cada texto (avaliação cega).
    chave_cegamento.csv                -> versão, gráfico, letra -> condição. Fica só com o
                                          pesquisador; é usada por analisar_respostas.py.
    criar_formulario.gs                -> Google Apps Script que cria um Google Forms completo por
                                          versão (V1..V<versoes_formulario>), com instruções, imagens
                                          e textos; o avaliador não precisa do PDF.
    imagens_formulario/                -> G1.png, G2.png... que o script lê do Google Drive.

Distribuição: o avaliador 1 recebe a V1, o 2 a V2, ... o 5 volta à V1, e assim por diante.

Uso (a partir da pasta narrative-service):
    .venv/bin/python avaliacao/caderno/montar_caderno.py
    .venv/bin/python avaliacao/caderno/montar_caderno.py --rascunho   # todas as versões em rascunho/, com a condição de
                                                                       # cada texto (só para revisão)
"""

from __future__ import annotations

import argparse
import csv
import json
import string
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

AQUI = Path(__file__).resolve().parent
RAIZ_TCC = AQUI.parents[3]  # .../TCC

# Visual no padrão do TCC (abnTeX2): Latin Modern, texto preto, tabelas só com filetes.
FONTES = AQUI / "fontes"  # gere com fontes/converter_fontes.py
for nome, arq in [("LM", "lmroman12-regular"), ("LMB", "lmroman12-bold"),
                  ("LMI", "lmroman10-italic"), ("LMBI", "lmroman10-bolditalic")]:
    pdfmetrics.registerFont(TTFont(nome, str(FONTES / f"{arq}.ttf")))
pdfmetrics.registerFontFamily("LM", normal="LM", bold="LMB", italic="LMI", boldItalic="LMBI")

PRETO = colors.black
CINZA = colors.HexColor("#555555")
VERMELHO = colors.HexColor("#9B1C1C")
ST = {
    "inst": ParagraphStyle("inst", fontName="LMB", fontSize=11, leading=14, alignment=TA_CENTER),
    "titulo": ParagraphStyle("t", fontName="LMB", fontSize=14, leading=18, alignment=TA_CENTER, spaceBefore=26, spaceAfter=6),
    "sub": ParagraphStyle("s", fontName="LM", fontSize=11, leading=14, alignment=TA_CENTER, spaceAfter=4),
    "campo": ParagraphStyle("c", fontName="LM", fontSize=11, leading=14, spaceBefore=16, spaceAfter=4),
    "h1": ParagraphStyle("h1", fontName="LMB", fontSize=12, leading=15, spaceBefore=14, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="LMB", fontSize=11, leading=14, spaceBefore=10, spaceAfter=3),
    "p": ParagraphStyle("p", fontName="LM", fontSize=11, leading=15.5, alignment=TA_JUSTIFY, firstLineIndent=1.25 * cm, spaceAfter=4),
    "texto": ParagraphStyle("tx", fontName="LM", fontSize=11, leading=15.5, alignment=TA_JUSTIFY, leftIndent=0.8 * cm, spaceAfter=6),
    "item": ParagraphStyle("it", fontName="LM", fontSize=11, leading=15, alignment=TA_JUSTIFY, leftIndent=1.0 * cm, firstLineIndent=-0.6 * cm, spaceAfter=2),
    "pq": ParagraphStyle("pq", fontName="LM", fontSize=10, leading=12.5),
    "pqb": ParagraphStyle("pqb", fontName="LMB", fontSize=10, leading=12.5),
    "legenda": ParagraphStyle("lg", fontName="LM", fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=4),
    "fonte": ParagraphStyle("f", fontName="LM", fontSize=10, leading=13, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10),
    "nota": ParagraphStyle("n", fontName="LMI", fontSize=10, leading=13, alignment=TA_JUSTIFY, spaceBefore=12),
    "aviso": ParagraphStyle("a", fontName="LMB", fontSize=10, leading=12.5, textColor=VERMELHO, leftIndent=0.8 * cm),
}
FILETES = [("LINEABOVE", (0, 0), (-1, 0), 1.0, PRETO), ("LINEBELOW", (0, 0), (-1, 0), 0.5, PRETO),
           ("LINEBELOW", (0, -1), (-1, -1), 1.0, PRETO), ("VALIGN", (0, 0), (-1, -1), "TOP"),
           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]


NUM = {1: "um", 2: "dois", 3: "três", 4: "quatro", 5: "cinco", 6: "seis", 7: "sete"}


def ordem_condicoes(grafico: dict, versao: int, indice: int) -> list[str]:
    """Quadrado latino: a cada versão (e a cada gráfico) a ordem dos textos gira uma posição."""
    conds = list(grafico["textos"].keys())
    k = (versao + indice) % len(conds)
    return conds[k:] + conds[:k]


def imagem(caminho: Path, largura_max: float, altura_max: float) -> Image:
    w, h = ImageReader(str(caminho)).getSize()
    esc = min(largura_max / w, altura_max / h)
    return Image(str(caminho), width=w * esc, height=h * esc)


def leitura_graficos(m: dict) -> list:
    """Seção 2: como ler cada tipo de gráfico (texto em material.json, campo como_ler)."""
    el = [Paragraph("2 Como ler os gráficos", ST["h1"]),
          Paragraph(escape(m["como_ler"]["introducao"]), ST["p"])]
    for item in m["como_ler"]["graficos"]:
        el.append(Paragraph(escape(item["titulo"]), ST["h2"]))
        for linha in item["texto"].split("\n"):
            if linha.startswith("- "):  # item de lista
                el.append(Paragraph("&bull;&nbsp;&nbsp;" + escape(linha[2:]), ST["item"]))
            else:
                el.append(Paragraph(escape(linha), ST["p"]))
    return el


def instrucoes(m: dict, versao: int) -> list:
    n = len(m["graficos"])
    el = [Paragraph("UNIVERSIDADE ESTADUAL DE SANTA CRUZ", ST["inst"]),
          Paragraph("DEPARTAMENTO DE CIÊNCIAS EXATAS E TECNOLÓGICAS", ST["inst"]),
          Paragraph("CURSO DE CIÊNCIA DA COMPUTAÇÃO", ST["inst"]),
          Paragraph("Caderno de avaliação das explicações narrativas", ST["titulo"]),
          Paragraph("Trabalho de Conclusão de Curso: <i>Explicações narrativas com uso de LLM para ferramentas médicas</i>", ST["sub"]),
          Paragraph(f"Modelo avaliado: {escape(m['modelo'])}. Versão do caderno: <b>V{versao + 1}</b>", ST["sub"]),
          Paragraph("Data: ____/____/________", ST["campo"]),

          Paragraph("1 Apresentação", ST["h1"]),
          Paragraph(
              "Você está prestes a iniciar a avaliação técnica das explicações em linguagem natural associadas a "
              "gráficos SHAP e LIME. A avaliação é feita pelos membros da equipe do projeto de pesquisa "
              "“Modelos preditivos de aprendizado de máquina aplicados a terapia nutricional em pacientes gravemente enfermos”, no qual este trabalho de conclusão de curso se insere. "
              f"Este caderno reúne {NUM[n]} gráficos que explicam as predições de um modelo de risco de óbito em UTI. "
              "Um deles, o Beeswarm (SHAP), mostra a importância geral das variáveis nas predições do modelo. "
              "Os outros dois explicam a predição de um paciente: um gráfico SHAP Waterfall "
              "e um gráfico LIME. Abaixo de cada gráfico há quatro textos que tentam explicá-lo.", ST["p"]),
          Paragraph(
              "Os textos foram gerados por métodos diferentes e aparecem identificados apenas por letras. "
              "A ordem muda de um caderno para outro, de modo que a letra não indica o método. "
              "O objetivo é saber se cada texto descreve bem o gráfico, e não avaliar o modelo ou o paciente.", ST["p"]),

          *leitura_graficos(m),
          Paragraph("3 Como avaliar", ST["h1"])]
    passos = [
        "Cada página traz um gráfico e alguns textos gerados para explicá-lo. "
        "Observe atentamente o gráfico antes de ler os textos.",
        "Leia cada texto e compare o que ele diz com o que o gráfico mostra.",
        f"Para cada texto, no formulário on-line (versão <b>V{versao + 1}</b>), indique o quanto você concorda "
        "com cada afirmação do Quadro 1, de 1 (discordo totalmente) a 5 (concordo totalmente).",
        "Para cada tipo de problema listado no formulário, indique se ele aparece no texto e com que gravidade, "
        "de 0 (não apresentou o problema) a 4 (gravidade catastrófica).",
        "Depois de avaliar todos os textos de um gráfico, indique qual deles você entregaria a um profissional de saúde.",
    ]
    el += [Paragraph(f"{k}.&nbsp;&nbsp;{p}", ST["item"]) for k, p in enumerate(passos, 1)]
    el += [Spacer(1, 4), Paragraph("Faça a avaliação sozinho, sem consultar os outros avaliadores.",
                                   ParagraphStyle("p0", parent=ST["p"], firstLineIndent=0))]

    quadro = [Paragraph("4 Critérios", ST["h1"]),
           Paragraph("Quadro 1 – Critérios de avaliação", ST["legenda"])]
    linhas = [[Paragraph("Critério", ST["pqb"]), Paragraph("Afirmação", ST["pqb"])]]
    for c in m["criterios"]:
        linhas.append([Paragraph(escape(c["nome"]), ST["pq"]), Paragraph(escape(c["afirmacao"]), ST["pq"])])
    t = Table(linhas, colWidths=[3.2 * cm, 13.3 * cm], repeatRows=1)
    t.setStyle(TableStyle(FILETES))
    escala = Paragraph("Escala (igual para todos os critérios): " + " · ".join(
        escape(e).replace(" – ", " = ") for e in m["escala_concordancia"]) + ".", ST["fonte"])
    quadro += [t, Paragraph("Fonte: adaptado de Lee et al. (2025), Zytek et al. (2024), Lukassen et al. (2026a), "
                            "Ahmed et al. (2026) e Hou e Wang (2025).", ST["fonte"]), escala]
    el.append(KeepTogether(quadro))

    # Os tipos de problema ficam só no formulário (grade de gravidade 0 a 4 por problema), não no caderno.
    el += [Paragraph("Os gráficos e os textos servem apenas para esta avaliação. Os casos vêm de uma base de dados "
                     "desidentificada, e nenhum texto deve ser usado em decisões assistenciais.", ST["nota"]),
           PageBreak()]
    return el


def pagina_grafico(m: dict, g: dict, i: int, versao: int, rascunho: bool) -> list:
    pac = m["pacientes"].get(g["paciente"]) if g["paciente"] else None
    leg = f"Gráfico {i + 1} – {escape(g['titulo'])}" + (f", {escape(pac['rotulo'])}" if pac else "")
    el = []
    if pac:
        el.append(Paragraph(f"<b>{escape(pac['rotulo'])}.</b> {escape(pac['resumo'])}", ST["texto"]))
        if rascunho and pac.get("provisorio"):
            el.append(Paragraph("RASCUNHO: " + escape(pac["provisorio"]), ST["aviso"]))
    else:
        el.append(Paragraph("<b>Explicação global do modelo.</b> O gráfico não se refere a um paciente, "
                            "e sim ao conjunto de teste.", ST["texto"]))
    el += [Spacer(1, 4), Paragraph(leg, ST["legenda"]),
           imagem((AQUI / g["imagem"]).resolve(), 15.5 * cm, 10.5 * cm),
           Paragraph("Fonte: MediDec, modelo de mortalidade.", ST["fonte"])]
    for letra, cond in zip(string.ascii_uppercase, ordem_condicoes(g, versao, i)):
        texto = g["textos"][cond]
        corpo = escape(texto).replace("\n", "<br/>") if texto else "<i>[texto ainda não gerado]</i>"
        bloco = [Paragraph(f"Texto {letra}", ST["h2"])]
        if rascunho:
            bloco.append(Paragraph("RASCUNHO, condição: " + escape(m["condicoes"][cond]), ST["aviso"]))
        bloco.append(Paragraph(corpo, ST["texto"]))
        el.append(KeepTogether(bloco))
    el.append(PageBreak())
    return el


def cabecalho(versao: int):
    def desenhar(canvas, doc):
        canvas.saveState()
        canvas.setFont("LM", 10)
        canvas.setFillColor(CINZA)
        if doc.page > 1:
            canvas.drawString(2.5 * cm, A4[1] - 1.5 * cm, f"Caderno de avaliação, versão V{versao + 1}")
        canvas.setFillColor(PRETO)
        canvas.drawRightString(A4[0] - 2.5 * cm, A4[1] - 1.5 * cm, str(doc.page))
        canvas.restoreState()
    return desenhar


def gerar_pdf(m: dict, versao: int, saida: Path, rascunho: bool) -> Path:
    nome = f"caderno_V{versao + 1}{'_RASCUNHO' if rascunho else ''}.pdf"
    doc = SimpleDocTemplate(str(saida / nome), pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.0 * cm,
                            topMargin=2.3 * cm, bottomMargin=2.0 * cm, author="Anderson Morbeck Pires",
                            title=f"Caderno de avaliação, versão V{versao + 1}")
    el = instrucoes(m, versao)
    for i, g in enumerate(m["graficos"]):
        el += pagina_grafico(m, g, i, versao, rascunho)
    el.pop()  # sem página em branco no fim
    doc.build(el, onFirstPage=cabecalho(versao), onLaterPages=cabecalho(versao))
    return saida / nome


def gerar_chave(m: dict, saida: Path) -> None:
    with open(saida / "chave_cegamento.csv", "w", newline="", encoding="utf-8") as arq:
        w = csv.writer(arq)
        w.writerow(["versao", "grafico", "id_grafico", "tipo", "paciente", "letra", "condicao"])
        for v in range(m["versoes"]):
            for i, g in enumerate(m["graficos"]):
                for letra, cond in zip(string.ascii_uppercase, ordem_condicoes(g, v, i)):
                    w.writerow([f"V{v + 1}", i + 1, g["id"], g["titulo"], g["paciente"] or "global", letra, cond])


def rotulo_criterio(c: dict) -> str:
    """Linha da grade de notas no Forms: critério + afirmação (analisar_respostas.py usa o trecho antes de ':')."""
    return f"{c['nome']}: {c['afirmacao']}"


def negrito(s: str) -> str:
    """Letras e algarismos em negrito do Unicode (sans-serif), para títulos do Forms."""
    out = []
    for ch in s:
        if "A" <= ch <= "Z":
            out.append(chr(0x1D5D4 + ord(ch) - ord("A")))
        elif "a" <= ch <= "z":
            out.append(chr(0x1D5EE + ord(ch) - ord("a")))
        elif "0" <= ch <= "9":
            out.append(chr(0x1D7EC + ord(ch) - ord("0")))
        else:
            out.append(ch)
    return "".join(out)


def js(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


PASTA_IMAGENS = "imagens_formulario"  # pasta (em 08_Avaliacao e, depois, no Google Drive) com G1.png, G2.png...

JS_FORMULARIO = r"""
// Cria um formulário completo por versão (gráficos, textos e perguntas), sem precisar do caderno em PDF.
// Antes de rodar: envie a pasta IMAGENS (que está em 08_Avaliacao) para o seu Google Drive, sem renomear.
//
// FORMULÁRIO NOVO (outro link): rode novosFormularios_todos ou novoV1, novoV2... Para manter os links, NÃO use estas.
// ATUALIZAR UM FORMULÁRIO QUE JÁ EXISTE, mantendo o mesmo link: cole o link de EDIÇÃO de cada versão em
// LINKS_EDICAO (ou em 08_Avaliacao/links_formularios.json, antes de gerar o script) e rode atualizarV1,
// atualizarV2... A função apaga todas as perguntas e monta de novo. Ela se recusa a rodar se o formulário
// já tiver respostas, porque apagar uma pergunta apaga também as respostas dela.
// Os links para responder e para editar aparecem em "Registro de execução".
// As colunas do .csv exportado seguem os títulos das perguntas, que são os mesmos em todas as versões;
// salve as respostas de cada formulário como respostas_V1.csv, respostas_V2.csv... (a versão vem do nome do arquivo).

function novosFormularios_todos() {
  DADOS.versoes.forEach(function (v) { criarVersao(v.versao); });
}

function imagensDoDrive() {
  var pastas = DriveApp.getFoldersByName(IMAGENS);
  if (!pastas.hasNext()) throw new Error('Envie a pasta "' + IMAGENS + '" para o Google Drive antes de rodar.');
  var pasta = pastas.next(), blobs = {};
  DADOS.versoes[0].graficos.forEach(function (g) {
    var arqs = pasta.getFilesByName(g.imagem);
    if (!arqs.hasNext()) throw new Error('Falta a imagem ' + g.imagem + ' na pasta "' + IMAGENS + '".');
    blobs[g.imagem] = arqs.next().getBlob();
  });
  return blobs;
}

function versaoDados(versao) {
  var v = DADOS.versoes.filter(function (x) { return x.versao === versao; })[0];
  if (!v) throw new Error('Versão desconhecida: ' + versao);
  return v;
}

function criarVersao(versao) {
  var v = versaoDados(versao);
  var form = FormApp.create(DADOS.titulo + ' (' + versao + ')');
  montar(form, v, imagensDoDrive());
}

function atualizarVersao(versao) {
  var v = versaoDados(versao);
  var url = LINKS_EDICAO[versao];
  if (!url) throw new Error('Cole o link de edição da ' + versao + ' em LINKS_EDICAO, no topo do script.');
  var form = FormApp.openByUrl(url);
  var n = form.getResponses().length;
  if (n > 0) throw new Error('A ' + versao + ' já tem ' + n + ' resposta(s). Apagar as perguntas apagaria essas respostas; '
                             + 'baixe o .csv e crie um formulário novo com novo' + versao + '.');
  var imagens = imagensDoDrive();
  form.getItems().forEach(function (it) { form.deleteItem(it); });
  form.setTitle(DADOS.titulo + ' (' + versao + ')');
  montar(form, v, imagens);
}

function imagem(form, g, imagens) {
  form.addImageItem().setTitle(g.legenda).setHelpText('Fonte: MediDec, modelo de mortalidade.')
      .setImage(imagens[g.imagem]).setAlignment(FormApp.Alignment.CENTER).setWidth(740);
}

function montar(form, v, imagens) {
  form.setDescription(DADOS.descricao);
  form.setProgressBar(true);
  form.setCollectEmail(false);
  form.setShuffleQuestions(false);
  form.addScaleItem().setTitle('Familiaridade com gráficos SHAP e LIME').setBounds(1, 5)
      .setLabels('nenhuma', 'muita').setRequired(true);

  form.addPageBreakItem().setTitle('Como ler os gráficos').setHelpText(DADOS.como_ler.introducao);
  DADOS.como_ler.graficos.forEach(function (c) {
    form.addSectionHeaderItem().setTitle(c.titulo).setHelpText(c.texto);
  });

  // Uma página por gráfico (a troca de página marca a mudança de gráfico). Dentro dela, uma subseção por
  // texto, cada uma com o gráfico repetido logo acima do texto, e no fim a escolha do melhor texto.
  // As perguntas de nota são obrigatórias. Os títulos das perguntas não mudaram.
  v.graficos.forEach(function (g) {
    form.addPageBreakItem().setTitle(g.aviso_titulo).setHelpText(g.aviso);
    if (g.n === 1) form.addSectionHeaderItem().setTitle('Como avaliar').setHelpText(DADOS.como_avaliar);

    g.textos.forEach(function (t) {
      var p = 'G' + g.n + ' · Texto ' + t.letra;
      form.addSectionHeaderItem().setTitle(t.secao).setHelpText(t.lembrete);
      imagem(form, g, imagens);
      // O Apps Script não aplica negrito; o título usa letras em negrito do Unicode (só aparência).
      form.addSectionHeaderItem().setTitle(t.titulo).setHelpText(t.texto);
      form.addGridItem().setTitle(p).setHelpText(DADOS.ajuda_criterios)
          .setRows(DADOS.criterios).setColumns(DADOS.escala).setRequired(true);
      form.addGridItem().setTitle(p + ' · problemas encontrados').setHelpText(DADOS.ajuda_problemas)
          .setRows(DADOS.erros).setColumns(DADOS.gravidade).setRequired(true);
      form.addParagraphTextItem().setTitle(p + ' · comentário (opcional)');
    });

    form.addSectionHeaderItem().setTitle(g.escolha_titulo).setHelpText(g.escolha);
    form.addMultipleChoiceItem().setTitle('G' + g.n + ' · texto que você entregaria a um profissional de saúde')
        .setChoiceValues(g.textos.map(function (t) { return 'Texto ' + t.letra; }).concat(['Nenhum'])).setRequired(true);
  });

  form.addPageBreakItem().setTitle('Perguntas finais')
      .setHelpText('Fim dos gráficos. As perguntas abaixo são sobre a avaliação como um todo.');
  DADOS.perguntas_finais.forEach(function (q) {
    if (q.tipo === 'escala') {
      form.addScaleItem().setTitle(q.texto).setBounds(1, 5).setLabels(q.ancora_1, q.ancora_5).setRequired(true);
    } else if (q.tipo === 'escolha') {
      form.addMultipleChoiceItem().setTitle(q.texto).setChoiceValues(q.opcoes).setRequired(true);
    } else {
      form.addParagraphTextItem().setTitle(q.texto);
    }
  });
  Logger.log(v.versao + ' para responder: ' + form.getPublishedUrl());
  Logger.log(v.versao + ' para editar: ' + form.getEditUrl());
}
"""


def gerar_apps_script(m: dict, saida: Path) -> None:
    """Gera um Apps Script que cria um Google Forms completo por versão (cole em script.google.com).

    Cada formulário traz as instruções, a imagem de cada gráfico e os textos na ordem daquela versão,
    então dispensa o caderno em PDF. As imagens são copiadas para <saida>/imagens_formulario/ e o script
    as lê dessa pasta no Google Drive (são grandes demais para ir dentro do script).
    """
    pasta = saida / PASTA_IMAGENS
    pasta.mkdir(parents=True, exist_ok=True)
    for i, g in enumerate(m["graficos"]):
        (pasta / f"G{i + 1}.png").write_bytes((AQUI / g["imagem"]).resolve().read_bytes())

    n_form = m.get("versoes_formulario", m["versoes"])
    versoes = []
    for v in range(n_form):
        graficos = []
        for i, g in enumerate(m["graficos"]):
            pac = m["pacientes"].get(g["paciente"]) if g["paciente"] else None
            graficos.append({
                "n": i + 1,
                "titulo": f"Gráfico {i + 1} de {len(m['graficos'])}: {g['titulo']}" + (f", {pac['rotulo']}" if pac else ""),
                "contexto": (f"{pac['rotulo']}. {pac['resumo']}" if pac else
                             "Explicação global do modelo. O gráfico não se refere a um paciente, e sim ao conjunto de teste."),
                "legenda": f"Gráfico {i + 1} – {g['titulo']}" + (f", {pac['rotulo']}" if pac else ""),
                "imagem": f"G{i + 1}.png",
                "textos": [{"letra": le, "titulo": negrito(f"Texto {le}"),
                            "texto": g["textos"][c] or "[texto ainda não gerado]"}
                           for le, c in zip(string.ascii_uppercase, ordem_condicoes(g, v, i))],
            })
            gr = graficos[-1]
            nome = f"Gráfico {i + 1} – {g['titulo']}"
            nt = len(gr["textos"])
            letras = [t["letra"] for t in gr["textos"]]
            gr["aviso_titulo"] = (f"Gráfico {i + 1} de {len(m['graficos'])}: {g['titulo']}"
                                  + (f", {pac['rotulo']}" if pac else ""))
            gr["aviso"] = (("Primeiro gráfico. " if i == 0 else
                            f"▶ MUDANÇA DE GRÁFICO: a partir daqui, os textos explicam o {nome}. O Gráfico {i} "
                            "não aparece mais. ")
                           + gr["contexto"] + "\n\n"
                           + f"Esta página tem {NUM[nt]} subseções, uma para cada texto "
                           f"(Textos {', '.join(letras[:-1])} e {letras[-1]}). Em cada uma, este mesmo gráfico aparece "
                           "logo acima do texto. No fim da página, escolha o melhor texto.")
            gr["lembrete"] = f"{nome}. Compare o texto abaixo com o gráfico."
            for k, t in enumerate(gr["textos"]):
                t["secao"] = f"Gráfico {i + 1} · Subseção {k + 1} de {nt}: Texto {t['letra']}"
                t["lembrete"] = (gr["lembrete"] if k == 0 else
                                 f"Atenção: o gráfico abaixo é exatamente o mesmo da Subseção 1 desta página, o {nome}. "
                                 "Ele foi repetido só para facilitar a comparação com o texto.")
            gr["escolha_titulo"] = f"Gráfico {i + 1} de {len(m['graficos'])} · Escolha do texto"
            gr["escolha"] = (f"Considerando os {NUM[nt]} textos acima, indique qual deles você entregaria a um "
                             "profissional de saúde."
                             + ("" if i + 1 == len(m["graficos"]) else
                                f" Na próxima página, o gráfico muda para o Gráfico {i + 2}."))
        versoes.append({"versao": f"V{v + 1}", "graficos": graficos})

    n = len(m["graficos"])
    dados = {
        "titulo": m["titulo"],
        "descricao": (
            "Você está prestes a iniciar a avaliação técnica das explicações em linguagem natural associadas a gráficos "
            "SHAP e LIME. A avaliação é feita pelos membros da equipe do projeto de pesquisa "
            "“Modelos preditivos de aprendizado de máquina aplicados a terapia nutricional em pacientes gravemente enfermos”, no qual este trabalho de conclusão de curso se insere. "
            f"O formulário reúne {NUM[n]} gráficos que explicam as predições de um modelo de risco de óbito em UTI. "
            "Um deles, o Beeswarm (SHAP), mostra a importância geral das variáveis nas predições do modelo. Os outros "
            "dois explicam a predição de um paciente: um gráfico SHAP Waterfall e um gráfico LIME. "
            "Cada gráfico tem quatro textos que tentam explicá-lo.\n\n"
            "Como o formulário está organizado: cada gráfico ocupa uma página, e o título da página avisa quando o "
            "gráfico muda. Dentro da página há quatro subseções, uma para cada texto (A, B, C e D). Em cada "
            "subseção, o gráfico aparece de novo logo acima do texto, para você compará-los sem precisar rolar a "
            "página para cima. O título indica onde você está (por exemplo, “Gráfico 2 · Subseção 2 de 4: Texto B”). "
            "No fim da página, você escolhe o melhor texto.\n\n"
            "Os textos foram gerados por métodos diferentes e aparecem identificados apenas por letras; a letra não indica "
            "o método. O objetivo é saber se cada texto descreve bem o gráfico, e não avaliar o modelo ou o paciente.\n\n"
            "As respostas são anônimas: não informe seu nome em nenhum campo. Os gráficos e os textos servem apenas para "
            "esta avaliação. Os casos vêm de uma base de dados desidentificada, e nenhum texto deve ser usado em decisões "
            "assistenciais."),
        "como_ler": m["como_ler"],
        "como_avaliar": (
            "Cada página traz um gráfico e quatro subseções, uma por texto, com o mesmo gráfico logo acima de cada "
            "texto. Observe "
            "atentamente o gráfico antes de ler os textos.\n"
            "Leia cada texto e compare o que ele diz com o que o gráfico mostra.\n\n"
            "Para cada texto:\n"
            "1) Indique o quanto você concorda com cada afirmação, de 1 (discordo totalmente) a 5 (concordo totalmente).\n"
            "2) Para cada tipo de problema, indique se ele aparece no texto e com que gravidade, de 0 (não apresentou "
            "o problema) a 4 (gravidade catastrófica).\n\n"
            "Depois de avaliar todos os textos de um gráfico, indique qual deles você entregaria a um profissional de saúde.\n\n"
            "Faça a avaliação sozinho, sem consultar os outros avaliadores."),
        "ajuda_criterios": "Indique o quanto você concorda com cada afirmação sobre o texto.",
        "ajuda_problemas": ("Para cada problema, marque 0 se ele não aparece no texto; se aparece, marque a gravidade "
                            "(1 = baixa, 2 = moderada, 3 = alta, 4 = catastrófica). Outros problemas podem ir no comentário."),
        "criterios": [rotulo_criterio(c) for c in m["criterios"]],
        "escala": m["escala_concordancia"],
        "erros": m["tipos_de_erro"],
        "gravidade": m["gravidade"],
        "perguntas_finais": m["perguntas_finais"],
        "versoes": versoes,
    }
    arq_links = saida / "links_formularios.json"  # opcional: {"V1": "<link de edição>", ...}
    links = json.loads(arq_links.read_text(encoding="utf-8")) if arq_links.exists() else {}
    links = {v["versao"]: links.get(v["versao"], "") for v in versoes}
    L = ["// Gerado por montar_caderno.py — não edite à mão; edite material.json e gere de novo.",
         "",
         "// ATALHO: o botão ▶ Executar roda a PRIMEIRA função do arquivo, que é esta. Troque atualizarV1 por",
         "// atualizarV2 e depois por atualizarV3 (uma versão por execução, para não estourar o tempo de 6 min).",
         "function aaaExecutar() { atualizarV1(); }",
         "",
         f"var IMAGENS = {js(PASTA_IMAGENS)};",
         "// Links de EDIÇÃO (terminam em /edit) dos formulários que já existem, usados por atualizarV1, atualizarV2...",
         "var LINKS_EDICAO = " + json.dumps(links, ensure_ascii=False, indent=1) + ";",
         "var DADOS = " + json.dumps(dados, ensure_ascii=False, indent=1) + ";",
         JS_FORMULARIO]
    L += [f"function novo{v['versao']}() {{ criarVersao({js(v['versao'])}); }}" for v in versoes]
    L += [f"function atualizar{v['versao']}() {{ atualizarVersao({js(v['versao'])}); }}" for v in versoes]
    (saida / "criar_formulario.gs").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--material", type=Path, default=AQUI / "material.json")
    p.add_argument("--saida", type=Path, default=RAIZ_TCC / "08_Avaliacao")
    p.add_argument("--rascunho", action="store_true", help="mostra a condição de cada texto (não distribuir!)")
    args = p.parse_args()

    m = json.loads(args.material.read_text(encoding="utf-8"))
    args.saida.mkdir(parents=True, exist_ok=True)
    pendentes = sum(1 for g in m["graficos"] for t in g["textos"].values() if not t)
    # Rascunho: todas as versões, em <saida>/rascunho/, com a condição (método) escrita acima de cada texto.
    destino = args.saida / "rascunho" if args.rascunho else args.saida
    destino.mkdir(parents=True, exist_ok=True)
    for v in range(m["versoes"]):
        print("gerado:", gerar_pdf(m, v, destino, args.rascunho))
    if not args.rascunho:
        gerar_chave(m, args.saida)
        gerar_apps_script(m, args.saida)
        print("gerado:", args.saida / "chave_cegamento.csv")
        print("gerado:", args.saida / "criar_formulario.gs")
        print("gerado:", args.saida / PASTA_IMAGENS, "(envie esta pasta ao Google Drive)")
    if pendentes:
        print(f"ATENÇÃO: {pendentes} textos ainda não gerados (aparecem como pendentes no caderno).")


if __name__ == "__main__":
    main()
