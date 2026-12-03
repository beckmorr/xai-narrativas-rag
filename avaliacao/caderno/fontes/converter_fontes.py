"""Converte as fontes Latin Modern (OTF/CFF) para TTF, formato que o reportlab aceita.
Uso: .venv/bin/python avaliacao/caderno/fontes/converter_fontes.py"""
from pathlib import Path
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

ORIGEM = Path.home() / ".local/share/fonts/latin-modern"
DESTINO = Path(__file__).resolve().parent
NOMES = ["lmroman12-regular", "lmroman12-bold", "lmroman10-italic", "lmroman10-bolditalic"]

for nome in NOMES:
    f = TTFont(ORIGEM / f"{nome}.otf")
    gs = f.getGlyphSet()
    glyf = newTable("glyf"); glyf.glyphs = {}; glyf.glyphOrder = f.getGlyphOrder()
    for g in f.getGlyphOrder():
        pen = TTGlyphPen(gs)
        gs[g].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyf[g] = pen.glyph()
    f["glyf"] = glyf
    f["loca"] = newTable("loca")
    del f["CFF "]
    if "VORG" in f: del f["VORG"]
    f["maxp"].tableVersion = 0x00010000
    for k in ("maxZones","maxTwilightPoints","maxStorage","maxFunctionDefs","maxInstructionDefs",
              "maxStackElements","maxSizeOfInstructions","maxComponentElements","maxPoints",
              "maxContours","maxCompositePoints","maxCompositeContours","maxComponentDepth"):
        setattr(f["maxp"], k, 0)
    f["maxp"].maxZones = 1
    f["head"].glyphDataFormat = 0
    f["post"].formatType = 2.0; f["post"].extraNames = []; f["post"].mapping = {}
    f.sfntVersion = "\x00\x01\x00\x00"
    f.save(DESTINO / f"{nome}.ttf")
    print("ok", nome)
