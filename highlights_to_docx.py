#!/usr/bin/env python3
"""Convert latex/highlights.tex into an Elsevier-style Highlights .docx.

Usage: python highlights_to_docx.py <highlights.tex> <out.docx>
"""
import re
import sys

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

src, out = sys.argv[1], sys.argv[2]
tex = open(src, encoding='utf-8').read()

items = re.findall(r'\\item\s+(.*?)(?=\\item|\\end\{itemize\})', tex, re.S)
items = [' '.join(i.split()) for i in items]

def clean(s):
    s = s.replace('--', '–')
    s = s.replace('\\%', '%').replace('\\&', '&').replace('\\_', '_')
    s = s.replace('~', ' ')
    s = re.sub(r'\\emph\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\textbf\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\url\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\$([^$]*)\$', r'\1', s)
    return re.sub(r'\s+', ' ', s).strip()

doc = docx.Document()
st = doc.styles['Normal']
st.font.name = 'Times New Roman'
st.font.size = Pt(11)

h = doc.add_paragraph()
r = h.add_run('Highlights')
r.bold = True
r.font.size = Pt(13)
h.alignment = WD_ALIGN_PARAGRAPH.LEFT

for it in items:
    t = clean(it)
    p = doc.add_paragraph(t, style='List Bullet')
    p.paragraph_format.space_after = Pt(6)

doc.save(out)
for it in items:
    t = clean(it)
    print(len(t), '|', t)
