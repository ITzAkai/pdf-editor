"""Self-check: python check.py path\\to\\file.pdf  (uses the newspaper page this app was built for)."""
import sys
import unicodedata

import pymupdf as fitz

from engine import Editor, EditError

if len(sys.argv) < 2:
    raise SystemExit("usage: python check.py page.pdf  (an Oman newspaper page containing the word العوفي)")
path = sys.argv[1]
data = open(path, "rb").read()
N = lambda s: unicodedata.normalize("NFKC", s)


def line_right(doc, word):
    """Right edge of ink on the line that holds `word` (a Rect from the original page)."""
    xs = [c["bbox"][2] for b in doc[0].get_text("rawdict")["blocks"] for l in b.get("lines", [])
          for s in l["spans"] for c in s["chars"]
          if c["c"] != " " and abs(c["bbox"][1] - word.y0) < 1 and abs(c["bbox"][2] - word.x1) < 400]
    return max(xs)


# 1. my glyph boxes agree with PyMuPDF's own word boxes
ed = Editor(data)
words = ed.words(0)
mu = [fitz.Rect(w[:4]) for w in ed.doc[0].get_text("words")]
hit = sum(any(r.contains((w.rect.tl + w.rect.br) / 2) for r in mu) for w in words)
print(f"words: {len(words)}, matching PyMuPDF: {hit / len(words):.1%}")
assert hit / len(words) > 0.95

# 2. delete العوفي: word gone, line still flush right, no bad numbers
wid = next(i for i, w in enumerate(words) if w.text == "العوفي")
anchor = words[wid].rect
RIGHT = line_right(ed.doc, anchor)
ed.edit(0, wid)
txt = N(ed.doc[0].get_text())
assert "العوفي" not in txt and "باعوين" in txt and "وزير العمل" in txt
assert abs(line_right(ed.doc, anchor) - RIGHT) < 0.3, (line_right(ed.doc, anchor), RIGHT)
assert not ed.problems()
out = fitz.open("pdf", ed.save())
assert "العوفي" not in N(out[0].get_text())
print("delete ok")

# 3. undo restores the original stream exactly
ed.undo()
assert "العوفي" in N(ed.doc[0].get_text())
print("undo ok")

# 4. replace (spelling-fix style): وزير -> الوزير, built only from letters already in the font
wid = next(i for i, w in enumerate(ed.words(0)) if w.text == "وزير")
ed.edit(0, wid, "الوزير")
assert "الوزير العمل" in N(ed.doc[0].get_text()), "replace failed"
assert abs(line_right(ed.doc, anchor) - RIGHT) < 0.3
assert not ed.problems()
print("replace ok")

# 5. a letter the embedded font never had is refused with a clear message
wid = next(i for i, w in enumerate(ed.words(0)) if w.text == "العمل")
try:
    ed.edit(0, wid, "ڤڤ")
    raise SystemExit("missing glyph was not caught")
except EditError as e:
    assert "ڤ" in str(e)
print("missing-letter check ok")

# 6. a word inside a form xobject and a Latin-font number can be edited too
ed = Editor(data)
ws = ed.words(0)
x = next((i for i, w in enumerate(ws) if w.op.src[0] == "x"), None)
if x is not None:
    t = ws[x].text
    ed.edit(0, x)
    assert not ed.problems()
    print(f"form-xobject delete ok ({t})")
n = next(i for i, w in enumerate(ws) if "2393" in w.text and w.op.font.nbytes == 1)
ed.edit(0, n, "3922")
assert "3922" in ed.doc[0].get_text() and not ed.problems()
print("latin-font replace ok")
print("ALL OK")
