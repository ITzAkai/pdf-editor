"""Delete or replace a word inside a PDF's own text-drawing commands.

Only the one drawing command (Tj/TJ) that holds the word is rewritten; everything
else in the file stays byte-for-byte as it was. Arabic is shaped (initial/medial/
final forms, lam-alef) and laid out right-to-left before it is written.
"""
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import groupby

import pymupdf as fitz


class EditError(Exception):
    pass


# ---------------------------------------------------------------- PDF lexer
WS = b" \t\r\n\f\x00"
DELIM = b"()<>[]{}/%"
NUM = re.compile(rb"[+-]?(?:\d+\.?\d*|\.\d+)\Z")
NUMLIKE = re.compile(r"[+\-.\d]+\Z")
ESC = {ord("n"): b"\n", ord("r"): b"\r", ord("t"): b"\t", ord("b"): b"\b", ord("f"): b"\f"}


class Name(str):
    pass


class Kw(str):  # operator or keyword
    pass


class Ref(tuple):
    pass


def _lit(buf, i):
    out, depth, n = bytearray(), 1, len(buf)
    while i < n:
        c = buf[i]
        i += 1
        if c == 0x5C:
            if i >= n:
                break
            c = buf[i]
            i += 1
            if c in ESC:
                out += ESC[c]
            elif 0x30 <= c <= 0x37:
                o = c - 0x30
                for _ in range(2):
                    if i < n and 0x30 <= buf[i] <= 0x37:
                        o = o * 8 + buf[i] - 0x30
                        i += 1
                out.append(o & 255)
            elif c == 0x0D:
                if buf[i:i + 1] == b"\n":
                    i += 1
            elif c != 0x0A:
                out.append(c)
        elif c == 0x28:
            depth += 1
            out.append(c)
        elif c == 0x29:
            depth -= 1
            if depth == 0:
                break
            out.append(c)
        else:
            out.append(c)
    return bytes(out), i


def token(buf, i):
    """Next token at or after i -> (value, start, end), or None at end."""
    n = len(buf)
    while i < n:
        c = buf[i]
        if c in WS:
            i += 1
        elif c == 0x25:  # % comment
            while i < n and buf[i] not in b"\r\n":
                i += 1
        else:
            break
    if i >= n:
        return None
    s, c = i, buf[i]
    if c == 0x2F:  # /Name
        i += 1
        while i < n and buf[i] not in WS and buf[i] not in DELIM:
            i += 1
        raw = re.sub(rb"#([0-9A-Fa-f]{2})", lambda m: bytes([int(m.group(1), 16)]), buf[s + 1:i])
        return Name(raw.decode("latin1")), s, i
    if c == 0x28:
        v, i = _lit(buf, i + 1)
        return v, s, i
    if c == 0x3C:
        if buf[i + 1:i + 2] == b"<":
            return Kw("<<"), s, i + 2
        j = buf.find(b">", i)
        j = n if j < 0 else j
        h = re.sub(rb"[^0-9A-Fa-f]", b"", buf[i + 1:j])
        if len(h) % 2:
            h += b"0"
        return bytes.fromhex(h.decode()), s, j + 1
    if c == 0x3E:
        if buf[i + 1:i + 2] == b">":
            return Kw(">>"), s, i + 2
        return Kw(">"), s, i + 1
    if c in b"[]{})":
        return Kw(chr(c)), s, i + 1
    while i < n and buf[i] not in WS and buf[i] not in DELIM:
        i += 1
    t = buf[s:i]
    if NUM.match(t):
        return (float(t) if b"." in t else int(t)), s, i
    return Kw(t.decode("latin1")), s, i


CONSTS = {"true": True, "false": False, "null": None}
EI = re.compile(rb"\sEI(?=[\s/\[<(%]|\Z)")


def operations(buf):
    """Yield (operator, operands, start, end) for a content stream."""
    i, operands, nest, start = 0, [], [], None
    while True:
        t = token(buf, i)
        if t is None:
            return
        tok, s, i = t
        if start is None:
            start = s
        cur = nest[-1][1] if nest else operands
        if isinstance(tok, Kw):
            if tok in ("[", "<<"):
                nest.append((tok, []))
                continue
            if tok in ("]", ">>"):
                if nest:
                    kind, lst = nest.pop()
                    v = lst if kind == "[" else dict(zip(lst[::2], lst[1::2]))
                    (nest[-1][1] if nest else operands).append(v)
                continue
            if tok in CONSTS:
                cur.append(CONSTS[tok])
                continue
            if nest:  # stray keyword inside an array: keep it as a value
                cur.append(tok)
                continue
            if tok == "BI":  # inline image: skip its raw bytes
                while (t := token(buf, i)) and t[0] != "ID":
                    i = t[2]
                m = EI.search(buf, (t[2] + 1) if t else i)
                i = m.end() if m else len(buf)
            yield str(tok), operands, start, i
            operands, start = [], None
        else:
            cur.append(tok)


def parse_obj(text):
    buf = text.encode("latin1")
    vals, nest, i = [], [], 0
    while (t := token(buf, i)):
        tok, _, i = t
        cur = nest[-1][1] if nest else vals
        if isinstance(tok, Kw):
            if tok in ("[", "<<"):
                nest.append((tok, []))
            elif tok in ("]", ">>"):
                if nest:
                    kind, lst = nest.pop()
                    v = lst if kind == "[" else dict(zip(lst[::2], lst[1::2]))
                    (nest[-1][1] if nest else vals).append(v)
            elif tok == "R" and len(cur) >= 2:
                g, n = cur.pop(), cur.pop()
                cur.append(Ref((n, g)))
            else:
                cur.append(CONSTS.get(tok, tok))
        else:
            cur.append(tok)
    return vals[0] if vals else None


def deref(doc, v):
    return parse_obj(doc.xref_object(v[0])) if isinstance(v, Ref) else v


def key(doc, xref, k):
    typ, val = doc.xref_get_key(xref, k)
    return None if typ == "null" else deref(doc, parse_obj(val))


def num(v):
    """Format a number the way every PDF reader accepts it (never '--1', never '1e-5')."""
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "", "-") else s


# ---------------------------------------------------------------- Arabic shaping
FORMS, LIGS = {}, {}
for _cp in list(range(0xFE70, 0xFEFD)) + list(range(0xFB50, 0xFE00)):
    _d = unicodedata.decomposition(chr(_cp)).split()
    if len(_d) >= 2 and _d[0] in ("<isolated>", "<final>", "<initial>", "<medial>"):
        _base = "".join(chr(int(x, 16)) for x in _d[1:])
        (FORMS if len(_base) == 1 else LIGS).setdefault(_base, {}).setdefault(_d[0][1:-1], chr(_cp))
TATWEEL = "ـ"
ALEFS = "آأإا"
ARABIC = re.compile("[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
LTR = re.compile(r"[0-9A-Za-z٠-٩۰-۹]")
MIRROR = dict(zip("()[]{}<>«»", ")(][}{><»«"))


def _joins_prev(c):
    return c == TATWEEL or "final" in FORMS.get(c, {})


def _joins_next(c):
    return c == TATWEEL or "initial" in FORMS.get(c, {})


def _transparent(c):
    return unicodedata.category(c) == "Mn"


def shape(text):
    """Logical Arabic text -> [(glyph char, base chars it stands for)] in logical order."""
    out, n, i = [], len(text), 0

    def neighbour(k, step):
        k += step
        while 0 <= k < n and _transparent(text[k]):
            k += step
        return text[k] if 0 <= k < n else None

    while i < n:
        c = text[i]
        if c not in FORMS:
            out.append((c, c))
            i += 1
            continue
        prev = neighbour(i, -1)
        jp = prev is not None and _joins_next(prev) and _joins_prev(c)
        if c == "ل" and i + 1 < n and text[i + 1] in ALEFS and c + text[i + 1] in LIGS:
            lig = LIGS[c + text[i + 1]]
            f = "final" if jp else "isolated"
            if f in lig:
                out.append((lig[f], c + text[i + 1]))
                i += 2
                continue
        nxt = neighbour(i, 1)
        jn = nxt is not None and _joins_next(c) and _joins_prev(nxt)
        f = ("isolated", "initial", "final", "medial")[jp * 2 + jn]
        out.append((FORMS[c].get(f) or FORMS[c].get("isolated") or c, c))
        i += 1
    return out


def visual_order(seq, base_of):
    """Logical -> left-to-right drawing order for a right-to-left line (numbers/Latin stay LTR)."""
    out = []
    for ltr, grp in reversed([(k, list(g)) for k, g in groupby(seq, key=lambda u: bool(LTR.match(base_of(u))))]):
        out += grp if ltr else grp[::-1]
    return out


# ---------------------------------------------------------------- fonts
class Font:
    def __init__(self, doc, xref):
        self.xref, self.ok, self.why = xref, True, ""
        self.widths, self.tu = {}, {}
        self.rev = defaultdict(Counter)       # unicode -> codes seen for it
        self.learned = defaultdict(Counter)   # presentation form -> codes (learned from the text itself)
        self.used = set()
        st = key(doc, xref, "Subtype")
        self.name = str(key(doc, xref, "BaseFont") or "")
        fd = None
        if st == "Type0":
            self.nbytes = 2
            if key(doc, xref, "Encoding") != "Identity-H":
                self.ok, self.why = False, "ترميز الخط غير مدعوم"
            desc = deref(doc, (key(doc, xref, "DescendantFonts") or [{}])[0]) or {}
            self.dw = deref(doc, desc.get("DW")) or 1000
            w = deref(doc, desc.get("W")) or []
            i = 0
            while i + 1 < len(w):
                c, nxt = deref(doc, w[i]), deref(doc, w[i + 1])
                if isinstance(nxt, list):
                    for k, v in enumerate(nxt):
                        self.widths[c + k] = deref(doc, v)
                    i += 2
                else:
                    for k in range(c, min(nxt, c + 65535) + 1):
                        self.widths[k] = deref(doc, w[i + 2])
                    i += 3
            fd = deref(doc, desc.get("FontDescriptor"))
        else:
            self.nbytes = 1
            if st == "Type3":
                self.ok, self.why = False, "خط من نوع Type3 غير مدعوم"
            fc = key(doc, xref, "FirstChar") or 0
            for k, v in enumerate(key(doc, xref, "Widths") or []):
                self.widths[fc + k] = deref(doc, v)
            fd = key(doc, xref, "FontDescriptor")
            self.dw = (fd or {}).get("MissingWidth", 0)
            enc = key(doc, xref, "Encoding")
            self.codec = "cp1252" if enc == "WinAnsiEncoding" else "latin1"
        fd = fd or {}
        self.ascent = (fd.get("Ascent") or 800) / 1000
        self.descent = (fd.get("Descent") or -200) / 1000
        if self.ascent - self.descent < 0.5:
            self.ascent, self.descent = 0.8, -0.2
        typ, val = doc.xref_get_key(xref, "ToUnicode")
        if typ == "xref":
            self.tu = parse_cmap(doc.xref_stream(int(val.split()[0])) or b"")
            if self.nbytes == 2:  # in a Type0 subset the ToUnicode table lists exactly the glyphs present
                for c, u in self.tu.items():
                    self.rev[u][c] += 0

    def width(self, code):
        return self.widths.get(code, self.dw)

    def unicode(self, code):
        u = self.tu.get(code)
        if u is None and self.nbytes == 1:
            u = bytes([code]).decode(self.codec, "replace")
        return u or ""

    def codes(self, data):
        if self.nbytes == 2:
            return [int.from_bytes(data[i:i + 2], "big") for i in range(0, len(data) - 1, 2)]
        return list(data)

    def see(self, code):
        if code not in self.used:
            self.used.add(code)
            self.rev[self.unicode(code)][code] += 1

    def space_code(self):
        for u in (" ", " "):
            if self.rev.get(u):
                return self.rev[u].most_common(1)[0][0]
        return None

    def code_for(self, glyph, base):
        if glyph == " ":
            return self.space_code()
        for table, k in ((self.rev, glyph), (self.learned, glyph)):
            if table.get(k):
                return table[k].most_common(1)[0][0]
        if glyph == base or glyph == FORMS.get(base, {}).get("isolated"):
            if self.rev.get(base):
                return self.rev[base].most_common(1)[0][0]
        return None


def parse_cmap(data):
    m = {}

    def u(h):
        return bytes.fromhex(h.decode()).decode("utf-16-be", "replace")

    for blk in re.findall(rb"beginbfchar(.*?)endbfchar", data, re.S):
        for a, b in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]*)>", blk):
            m[int(a, 16)] = u(b)
    for blk in re.findall(rb"beginbfrange(.*?)endbfrange", data, re.S):
        for a, b, rest in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(<[0-9A-Fa-f]*>|\[[^\]]*\])", blk):
            lo, hi = int(a, 16), min(int(b, 16), int(a, 16) + 65535)
            if rest.startswith(b"["):
                for k, d in enumerate(re.findall(rb"<([0-9A-Fa-f]*)>", rest)):
                    m[lo + k] = u(d)
            else:
                h = rest[1:-1]
                base = int(h, 16) if h else 0
                for k in range(hi - lo + 1):
                    m[lo + k] = (base + k).to_bytes(max(len(h) // 2, 2), "big").decode("utf-16-be", "replace")
    return m


# ---------------------------------------------------------------- text interpretation
class TextOp:
    __slots__ = ("src", "start", "end", "kind", "args", "font", "fs", "tc", "tw", "th", "items")


class Word:
    __slots__ = ("op", "lo", "hi", "text", "rect")


def is_space(op, it):
    return it[0] == "g" and (it[2].isspace() or (op.font.nbytes == 1 and it[1] == 32 and not it[2]))


def units(op, items):
    """Advance of items in thousandths of the font size (the unit TJ kerns use)."""
    u = 0.0
    for it in items:
        if it[0] == "k":
            u -= it[1]
        else:
            extra = op.tc + (op.tw if op.font.nbytes == 1 and it[1] == 32 else 0)
            u += op.font.width(it[1]) + (extra * 1000 / op.fs if op.fs else 0)
    return u


def to_logical(visual_unis):
    """Glyphs as drawn (left to right) -> reading order."""
    if not any(ARABIC.search(u) for u in visual_unis):
        return visual_unis
    out = []
    for ltr, grp in reversed([(k, list(g)) for k, g in groupby(visual_unis, key=lambda u: bool(LTR.match(u)))]):
        out += grp if ltr else [MIRROR.get(u, u) for u in grp[::-1]]
    return out


class Editor:
    def __init__(self, data, name="file.pdf"):
        self.name = name
        self.doc = fitz.open("pdf", data)
        self.orig = fitz.open("pdf", data)
        if self.doc.needs_pass:
            raise EditError("الملف محمي بكلمة سر")
        self.fonts, self.bufs, self.cache = {}, {}, {}
        self.history = []  # (src, old buffer, description)
        self.touched = set()
        for p in range(len(self.doc)):
            self._learn(p)

    # -- sources: a page's content (all its streams joined) or a form xobject
    def _src_xrefs(self, src):
        return self.doc[src[1]].get_contents() if src[0] == "p" else [src[1]]

    def buf(self, src):
        if src not in self.bufs:
            self.bufs[src] = b"\n".join(self.doc.xref_stream(x) or b"" for x in self._src_xrefs(src))
        return self.bufs[src]

    def _write(self, src, data):
        xrefs = self._src_xrefs(src)
        self.bufs[src] = data
        self.doc.update_stream(xrefs[0], data)
        for x in xrefs[1:]:
            self.doc.update_stream(x, b"")
        self.cache.clear()

    def font(self, xref):
        if xref not in self.fonts:
            try:
                self.fonts[xref] = Font(self.doc, xref)
            except Exception as e:  # unreadable font: show nothing editable for it
                f = Font.__new__(Font)
                f.ok, f.why, f.nbytes, f.widths, f.dw, f.tu = False, str(e), 1, {}, 0, {}
                f.ascent, f.descent, f.codec = 0.8, -0.2, "latin1"
                f.rev, f.learned, f.used, f.name = defaultdict(Counter), defaultdict(Counter), set(), ""
                self.fonts[xref] = f
        return self.fonts[xref]

    # -- run the drawing commands and record where every glyph lands
    def ops(self, pno):
        if ("ops", pno) in self.cache:
            return self.cache[("ops", pno)]
        page = self.doc[pno]
        fonts, forms = defaultdict(dict), defaultdict(dict)
        for f in page.get_fonts(full=True):
            fonts[f[6]][f[4]] = f[0]
        for x in page.get_xobjects():
            forms[x[2]][x[1]] = x[0]
        out = []
        to_page = page.transformation_matrix
        self._run(("p", pno), fitz.Matrix(1, 0, 0, 1, 0, 0), fonts, forms, 0, to_page, out, 0)
        self.cache[("ops", pno)] = out
        return out

    def _run(self, src, ctm, fonts, forms, owner, to_page, out, depth):
        if depth > 8:
            return
        fnames = {**fonts[0], **fonts[owner]}
        gs = dict(ctm=ctm, font=None, fs=0, tc=0, tw=0, th=1, tl=0, rise=0)
        stack, tm, tlm = [], fitz.Matrix(1, 0, 0, 1, 0, 0), fitz.Matrix(1, 0, 0, 1, 0, 0)
        for op, a, s, e in operations(self.buf(src)):
            try:
                if op == "q":
                    stack.append(dict(gs))
                elif op == "Q":
                    gs = stack.pop() if stack else gs
                elif op == "cm" and len(a) == 6:
                    gs["ctm"] = fitz.Matrix(*a) * gs["ctm"]
                elif op == "BT":
                    tm = tlm = fitz.Matrix(1, 0, 0, 1, 0, 0)
                elif op == "Tf" and len(a) == 2:
                    gs["font"] = self.font(fnames[a[0]]) if a[0] in fnames else None
                    gs["fs"] = a[1]
                elif op in ("Tc", "Tw", "TL", "Ts") and a:
                    gs[{"Tc": "tc", "Tw": "tw", "TL": "tl", "Ts": "rise"}[op]] = a[0]
                elif op == "Tz" and a:
                    gs["th"] = a[0] / 100
                elif op in ("Td", "TD") and len(a) == 2:
                    if op == "TD":
                        gs["tl"] = -a[1]
                    tm = tlm = fitz.Matrix(1, 0, 0, 1, a[0], a[1]) * tlm
                elif op == "Tm" and len(a) == 6:
                    tm = tlm = fitz.Matrix(*a)
                elif op == "T*":
                    tm = tlm = fitz.Matrix(1, 0, 0, 1, 0, -gs["tl"]) * tlm
                elif op in ("Tj", "TJ", "'", '"') and a:
                    if op in ("'", '"'):
                        if op == '"' and len(a) == 3:
                            gs["tw"], gs["tc"] = a[0], a[1]
                        tm = tlm = fitz.Matrix(1, 0, 0, 1, 0, -gs["tl"]) * tlm
                    tm = self._show(src, op, a, s, e, gs, tm, to_page, out)
                elif op == "Do" and a and a[0] in forms[owner]:
                    fx = forms[owner][a[0]]
                    m = key(self.doc, fx, "Matrix")
                    fm = fitz.Matrix(*m) if isinstance(m, list) and len(m) == 6 else fitz.Matrix(1, 0, 0, 1, 0, 0)
                    self._run(("x", fx), fm * gs["ctm"], fonts, forms, fx, to_page, out, depth + 1)
            except (TypeError, ValueError, IndexError, KeyError):
                continue

    def _show(self, src, kind, a, s, e, gs, tm, to_page, out):
        font, fs, th = gs["font"], gs["fs"], gs["th"]
        arr = a[-1] if kind == "TJ" else [a[-1]]
        if not isinstance(arr, list):
            return tm
        t = TextOp()
        t.src, t.start, t.end, t.kind = src, s, e, kind
        t.args = a[:2] if kind == '"' else []
        t.font, t.fs, t.tc, t.tw, t.th, t.items = font, fs, gs["tc"], gs["tw"], th, []
        for el in arr:
            if isinstance(el, (int, float)):
                t.items.append(["k", el])
                tm = fitz.Matrix(1, 0, 0, 1, -el / 1000 * fs * th, 0) * tm
            elif isinstance(el, bytes) and font is not None:
                for code in font.codes(el):
                    w0 = font.width(code) / 1000
                    trm = fitz.Matrix(fs * th, 0, 0, fs, 0, gs["rise"]) * tm * gs["ctm"] * to_page
                    rect = fitz.Rect(0, font.descent, w0, font.ascent).transform(trm)
                    t.items.append(["g", code, font.unicode(code), rect])
                    extra = gs["tc"] + (gs["tw"] if font.nbytes == 1 and code == 32 else 0)
                    tm = fitz.Matrix(1, 0, 0, 1, (w0 * fs + extra) * th, 0) * tm
        if font is not None and font.ok and fs:
            out.append(t)
        return tm

    # -- words
    def words(self, pno):
        if ("words", pno) in self.cache:
            return self.cache[("words", pno)]
        words, visible = [], self.doc[pno].rect * self.doc[pno].derotation_matrix  # text outside the page (e.g. the other half of a spread) is skipped
        for op in self.ops(pno):
            run = []
            for i, it in enumerate(op.items + [["k", 1e9]]):
                brk = (it[0] == "k" and -it[1] > 250) or (it[0] == "g" and is_space(op, it)) or i == len(op.items)
                if it[0] == "g" and not brk:
                    run.append(i)
                elif brk and run:
                    w = Word()
                    w.op, w.lo, w.hi = op, run[0], run[-1]
                    w.text = unicodedata.normalize("NFKC", "".join(to_logical([op.items[j][2] for j in run])))
                    w.rect = fitz.Rect(op.items[run[0]][3])
                    for j in run:
                        w.rect |= op.items[j][3]
                    if w.text.strip() and not w.rect.is_empty and w.rect.intersects(visible):
                        words.append(w)
                    run = []
        self.cache[("words", pno)] = words
        return words

    def _learn(self, pno):
        """Record which glyph code the font uses for each letter shape, from the text already there."""
        for w in self.words(pno):
            op = w.op
            glyphs = [it for it in op.items[w.lo:w.hi + 1] if it[0] == "g"]
            for it in glyphs:
                op.font.see(it[1])
            if not any(ARABIC.search(it[2]) for it in glyphs):
                continue
            logical = [(it[1], unicodedata.normalize("NFKC", it[2])) for it in glyphs[::-1]]
            if any(LTR.match(b) for _, b in logical):
                continue
            units_ = shape("".join(b for _, b in logical))
            if len(units_) != len(logical):
                continue
            for (code, b), (g, ub) in zip(logical, units_):
                if b != ub:
                    break
                op.font.learned[g][code] += 1
        for op in self.ops(pno):  # spaces and other glyphs outside words
            for it in op.items:
                if it[0] == "g":
                    op.font.see(it[1])

    # -- editing
    def encode(self, font, text):
        text = unicodedata.normalize("NFC", text)
        if ARABIC.search(text):
            seq = visual_order(shape(text), lambda u: u[1])
            seq = [(MIRROR.get(g, g), MIRROR.get(b, b)) if not LTR.match(b) else (g, b) for g, b in seq]
        else:
            seq = [(c, c) for c in text]
        codes, missing = [], []
        for g, b in seq:
            c = font.code_for(g, b)
            if c is None:
                missing.append(b)
            else:
                codes.append(["g", c, g, None])
        return codes, missing

    def edit(self, pno, wid, new_text=None, spread=True):
        words = self.words(pno)
        if not 0 <= wid < len(words):
            raise EditError("الكلمة مو موجودة، حدّث الصفحة")
        w = words[wid]
        op = w.op
        items = [list(it) for it in op.items]
        lo, hi = w.lo, w.hi
        if new_text is None:
            glyph_idx = [i for i, it in enumerate(items) if it[0] == "g"]
            left = [i for i in glyph_idx if i < lo]
            right = [i for i in glyph_idx if i > hi]
            if left and is_space(op, items[left[-1]]):
                lo = left[-1]
            elif right and is_space(op, items[right[0]]):
                hi = right[0]
            new = []
            desc = f"حذف «{w.text}»"
        else:
            new_text = new_text.strip()
            if not new_text:
                raise EditError("اكتب النص الجديد")
            new, missing = self.encode(op.font, new_text)
            if missing:
                letters = "، ".join(dict.fromkeys(missing))
                raise EditError(f"هذي الحروف مو موجودة في خط الملف: {letters}\nالخط داخل الملف فيه بس الحروف اللي انكتبت فيه، فما أقدر أرسمها.")
            desc = f"«{w.text}» ← «{new_text}»"
        delta = units(op, new) - units(op, items[lo:hi + 1])  # kern total that keeps the line's width
        items[lo:hi + 1] = new
        note = ""
        if abs(delta) > 0.01:
            ink = [i for i, it in enumerate(items) if it[0] == "g" and not is_space(op, it)]
            gaps = [i for i, it in enumerate(items) if is_space(op, it) and ink and ink[0] < i < ink[-1]] if spread else []
            if gaps:
                per = delta / len(gaps)
                for g in reversed(gaps):
                    items.insert(g + 1, ["k", per])
                sp = op.font.space_code()
                if sp is not None and per > 0.6 * op.font.width(sp):
                    note = "السطر صار مزحوم شوي. لو ما عجبك تراجع واكتب نص أقصر."
            else:
                items.insert(lo, ["k", delta])
        data = self.buf(op.src)
        self.history.append((op.src, data, desc))
        self._write(op.src, data[:op.start] + b" " + serialize(op, items) + b" " + data[op.end:])
        self.touched.add(pno)
        return note

    def undo(self):
        if not self.history:
            raise EditError("ما فيه شي أتراجع عنه")
        src, data, _ = self.history.pop()
        self._write(src, data)

    # -- output
    def render(self, pno, original=False):
        page = (self.orig if original else self.doc)[pno]
        s = max(0.5, min(3.0, 2000 / max(page.rect.width, 1)))
        return page.get_pixmap(matrix=fitz.Matrix(s, s)).tobytes("png")

    def page_info(self, pno):
        page = self.doc[pno]
        rot, pr = page.rotation_matrix, page.rect
        out = []
        for i, w in enumerate(self.words(pno)):
            r = w.rect * rot
            out.append({"id": i, "text": w.text,
                        "box": [r.x0 / pr.width, r.y0 / pr.height, r.x1 / pr.width, r.y1 / pr.height]})
        return {"pages": len(self.doc), "words": out, "name": self.name,
                "log": [h[2] for h in self.history], "ratio": pr.height / pr.width}

    def problems(self):
        """Things that would make a strict viewer (phones) drop text."""
        issues = []
        for src in {h[0] for h in self.history}:
            data, i = self.buf(src), 0
            while (t := token(data, i)):
                tok, _, i = t
                if isinstance(tok, Kw) and NUMLIKE.match(tok):
                    issues.append(f"رقم غير صالح: {tok}")
        for p in self.touched:
            fitz.TOOLS.reset_mupdf_warnings()
            self.orig[p].get_pixmap(matrix=fitz.Matrix(0.3, 0.3))
            before = fitz.TOOLS.mupdf_warnings()
            fitz.TOOLS.reset_mupdf_warnings()
            self.doc[p].get_pixmap(matrix=fitz.Matrix(0.3, 0.3))
            after = fitz.TOOLS.mupdf_warnings()
            if after != before:
                issues.append(f"تحذير في صفحة {p + 1}: {after}")
        return issues

    def save(self):
        if self.problems():
            raise EditError("\n".join(self.problems()))
        return self.doc.tobytes(garbage=0, deflate=True)


def serialize(op, items):
    parts, run, pending = [], [], 0.0
    width = 2 * op.font.nbytes

    def flush():
        if run:
            parts.append("<" + "".join(f"{c:0{width}X}" for c in run) + ">")
            run.clear()

    for it in items:
        if it[0] == "k":
            pending += it[1]
            continue
        if num(pending) != "0":
            flush()
            parts.append(num(pending))
        pending = 0.0
        run.append(it[1])
    flush()
    if num(pending) != "0":
        parts.append(num(pending))
    body = "[" + " ".join(parts) + "]TJ"
    if op.kind == "'":
        body = "T* " + body
    elif op.kind == '"':
        body = f"{num(op.args[0])} Tw {num(op.args[1])} Tc T* " + body
    return body.encode("latin1")
