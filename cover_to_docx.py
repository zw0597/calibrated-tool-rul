"""Convert cover_letter.tex to Cover_letter.docx (python-docx). usage: python cover_to_docx.py <cover_letter.tex> <out.docx>"""
import sys, re, datetime
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
src = open(sys.argv[1]).read(); body = src.split('\\begin{document}')[1].split('\\end{document}')[0]
def clean(t):
    t = t.replace('``', '\u201c').replace("''", '\u201d').replace('---', '\u2014').replace('--', '\u2013').replace('\\&', '&').replace('\\%', '%')
    t = t.replace('~', '\u00a0').replace('\\today', datetime.date.today().strftime('%-d %B %Y'))
    t = re.sub(r'\\url\{([^}]*)\}', r'\1', t); t = re.sub(r'\\\\\[[^\]]*\]', '\n', t); t = t.replace('\\\\', '\n')
    t = t.replace('\\ ', ' ').replace('\\,', ' ')
    return t
doc = Document(); sec = doc.sections[0]; sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for m in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'): setattr(sec, m, Cm(2.5))
st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(11)
st.element.rPr.rFonts.set('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia', 'Times New Roman')
st.paragraph_format.space_after = Pt(8); st.paragraph_format.line_spacing = 1.15
def add_runs(p, text):
    for part in re.split(r'(\\textbf\{[^}]*\}|\\emph\{[^}]*\})', text):
        if not part: continue
        m = re.match(r'\\(textbf|emph)\{([^}]*)\}', part)
        if m:
            r = p.add_run(m.group(2)); r.bold = m.group(1) == 'textbf'; r.italic = m.group(1) == 'emph'
        else: p.add_run(part)
fr = re.search(r'\\begin\{flushright\}(.*?)\\end\{flushright\}', body, re.S).group(1)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
lines = [l.strip() for l in clean(fr).split('\n') if l.strip()]
for i, l in enumerate(lines):
    add_runs(p, l)
    if i < len(lines) - 1: p.add_run().add_break()
rest = body.split('\\end{flushright}')[1]
items = re.search(r'\\begin\{enumerate\}(.*?)\\end\{enumerate\}', rest, re.S)
before, after = rest[:items.start()], rest[items.end():]
def paras(t):
    for blk in re.split(r'\n\s*\n', t):
        blk = blk.strip()
        if not blk: continue
        p = doc.add_paragraph(); ls = [l.strip() for l in clean(blk).split('\n') if l.strip()]
        for i, l in enumerate(ls):
            add_runs(p, l)
            if i < len(ls) - 1: p.add_run().add_break()
paras(before)
for i, it in enumerate([x.strip() for x in items.group(1).split('\\item') if x.strip()], 1):
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.6)
    add_runs(p, f'{i}.\u2002' + clean(' '.join(it.split())))
paras(after)
doc.save(sys.argv[2]); print('saved', sys.argv[2])
