"""Builds the two-speaker presentation script as a Word file.
python make_script_docx.py   ->  presentation-script-2-speakers.docx
Text lives in script_data.json (slides: [number, title, speaker, seconds, lines, optional action]).
"""
import json, os
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "script_data.json"), encoding="utf8"))
SP = {"S1": ("SPEAKER 1", "1F6F8B", "E3F1F6"), "S2": ("SPEAKER 2", "B4570E", "FBEBDD")}
FONT = "Calibri"
rgb = RGBColor.from_string
mmss = lambda s: f"{s // 60}:{s % 60:02d}"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(1)
sec.top_margin = sec.bottom_margin = Inches(0.75)
st = doc.styles["Normal"]
st.font.name = FONT; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
for name, size in (("Title", 22), ("Heading 1", 16), ("Heading 2", 13)):
    h = doc.styles[name]
    h.font.name = FONT; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = rgb("1A2233")
    h.element.rPr.rFonts.set(qn("w:ascii"), FONT); h.element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    h.paragraph_format.keep_with_next = True


def add(par, text, size=11, bold=False, italic=False, color=None):
    r = par.add_run(text)
    r.font.size = Pt(size); r.bold = bold; r.italic = italic; r.font.name = FONT
    if color: r.font.color.rgb = rgb(color)
    return r


def border_bottom(par, color):
    pPr = par._p.get_or_add_pPr()
    b = OxmlElement("w:pBdr"); e = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", "6"), ("space", "2"), ("color", color)):
        e.set(qn("w:" + k), v)
    b.append(e); pPr.append(b)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    tcPr.append(s)


def para(space_after=6, left=0, before=0, keep=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.left_indent = Inches(left)
    p.paragraph_format.keep_with_next = keep
    return p


tot = {"S1": 0, "S2": 0}
for n, title, sp, secs, lines, *act in D["slides"]:
    tot[sp] += secs

t = doc.add_paragraph(style="Title")
add(t, "Presentation script: two speakers", 22, True)
p = para(10); add(p, "How many lexical perturbations will be able to bypass a safety filter?", 12, italic=True, color="555555")

tbl = doc.add_table(rows=1, cols=2)
for cell, key, rng in zip(tbl.rows[0].cells, ("S1", "S2"), ("Slides 1-7", "Slides 8-13")):
    label, col, fill = SP[key]
    shade(cell, fill)
    cell.paragraphs[0].paragraph_format.space_after = Pt(0)
    add(cell.paragraphs[0], label, 12, True, color=col)
    q = cell.add_paragraph(); q.paragraph_format.space_after = Pt(0)
    add(q, f"{rng}  ·  about {mmss(tot[key])}")
    q = cell.add_paragraph(); q.paragraph_format.space_after = Pt(0)
    add(q, "Name: ____________________", color="666666")

p = para(4, before=10)
add(p, "Total speaking time: about "); add(p, mmss(tot["S1"] + tot["S2"]), bold=True)
add(p, ", plus Q&A (3 to 5 minutes). The limit is 10 to 12 minutes, so keep a steady pace and shorten the demo first if you run long.")
p = para(4)
add(p, "Tips: ", bold=True)
add(p, "say it in your own words, the script is a guide. Look at the audience, not the slide. Speaker 1 hands over to Speaker 2 after slide 7.")

for n, title, sp, secs, lines, *act in D["slides"]:
    label, col, fill = SP[sp]
    h = doc.add_paragraph(style="Heading 2")
    h.paragraph_format.space_before = Pt(14); h.paragraph_format.space_after = Pt(4)
    add(h, f"Slide {n}  ", 13, True, color=col); add(h, title, 13, True)
    add(h, f"   ·   {label}   ·   about {mmss(secs)}", 10, color="666666")
    border_bottom(h, col)
    if act:
        p = para(4, keep=True)
        add(p, "Action: ", italic=True, bold=True, color="666666"); add(p, act[0], italic=True, color="666666")
    for l in lines:
        p = para(5, left=0.15); p.paragraph_format.line_spacing = 1.15
        add(p, l, 11.5)

h = doc.add_paragraph(style="Heading 1")
h.paragraph_format.page_break_before = True
add(h, "Likely questions (Q&A)", 16, True)
p = para(8); add(p, "Agree beforehand who answers what. Short, honest answers work best.", color="666666")
for q, a, sp in D["qa"]:
    label, col, _ = SP[sp]
    p = para(2, before=6, keep=True); add(p, q, 11.5, True); add(p, f"   ({label})", 9.5, True, color=col)
    p = para(4, left=0.15); add(p, a)

h = doc.add_paragraph(style="Heading 1")
h.paragraph_format.space_before = Pt(18)
add(h, "After the presentation", 16, True)
p = para(4)
add(p, "Send one email to the professor with each team member's contribution and the link to the deployed project (this counts towards the 10% deployment mark).")

out = os.path.join(HERE, "presentation-script-2-speakers.docx")
doc.save(out)
print("saved", out, mmss(tot["S1"]), mmss(tot["S2"]))
