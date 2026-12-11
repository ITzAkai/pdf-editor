"""Delete or replace a word inside a PDF's own text-drawing commands.

Only the targeted drawing command(s) (Tj/TJ) are rewritten; everything else in
the file stays byte-for-byte as it was. Arabic is shaped (initial/medial/final
forms, lam-alef with optional diacritics) and laid out right-to-left before it
is written.
"""
import difflib
import io
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import pymupdf as fitz

try:
    from fontTools.ttLib import TTFont
except ImportError:
    TTFont = None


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
            if nest:
                cur.append(tok)
                continue
            if tok == "BI":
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


# ---------------------------------------------------------------- Arabic shaping & BiDi
FORMS, LIGS = {}, {}
FORM_TO_BASE_KIND = {}
for _cp in list(range(0xFE70, 0xFEFD)) + list(range(0xFB50, 0xFE00)):
    _d = unicodedata.decomposition(chr(_cp)).split()
    if len(_d) >= 2 and _d[0] in ("<isolated>", "<final>", "<initial>", "<medial>"):
        _kind = _d[0][1:-1]
        _base = "".join(chr(int(x, 16)) for x in _d[1:])
        (FORMS if len(_base) == 1 else LIGS).setdefault(_base, {}).setdefault(_kind, chr(_cp))
        if len(_base) == 1:
            FORM_TO_BASE_KIND[chr(_cp)] = (_base, _kind)

TATWEEL = "ـ"
ZWNJ = "\u200c"
ZWJ = "\u200d"
BIDI_STRIP = dict.fromkeys(map(ord, "\u200e\u200f\ufeff\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"), None)
ALEFS = "آأإا"
ARABIC = re.compile("[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
ARABIC_LETTER = re.compile("[ء-يٱ-ۓە]")
DIGITS = set("0123456789٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹")
LTR_CHAR = re.compile(r"[0-9A-Za-z٠-٩۰-۹]")
NUM_SEPS = set("./:,-٫٬")
MIRROR = dict(zip("()[]{}<>«»", ")(][}{><»«"))

# Presentation-form harakat & Shadda ligatures whose standard NFKC adds a bogus leading space or tatweel.
TASHKEEL_NORM = {
    "\ufc5e": "\u0651\u064c", "\ufc5f": "\u0651\u064d", "\ufc60": "\u0651\u064e",
    "\ufc61": "\u0651\u064f", "\ufc62": "\u0651\u0650", "\ufc63": "\u0651\u0670",
    "\ufcf2": "\u0651\u064e", "\ufcf3": "\u0651\u064f", "\ufcf4": "\u0651\u0650",
    "\ufe70": "\u064b", "\ufe71": "\u064b", "\ufe72": "\u064c", "\ufe74": "\u064d",
    "\ufe76": "\u064e", "\ufe77": "\u064e", "\ufe78": "\u064f", "\ufe79": "\u064f",
    "\ufe7a": "\u0650", "\ufe7b": "\u0650", "\ufe7c": "\u0651", "\ufe7d": "\u0651",
    "\ufe7e": "\u0652", "\ufe7f": "\u0652",
    "\ufd3c": "\u0627\u064b", "\ufd3d": "\u0627\u064b",
}
TASHKEEL_EQUIV = {
    "\u064b": ("\u064b", "\ufe70", "\ufe71"),
    "\u064c": ("\u064c", "\ufe72"),
    "\u064d": ("\u064d", "\ufe74"),
    "\u064e": ("\u064e", "\ufe76", "\ufe77"),
    "\u064f": ("\u064f", "\ufe78", "\ufe79"),
    "\u0650": ("\u0650", "\ufe7a", "\ufe7b"),
    "\u0651": ("\u0651", "\ufe7c", "\ufe7d"),
    "\u0652": ("\u0652", "\ufe7e", "\ufe7f"),
    "\u0653": ("\u0653",),
    "\u0654": ("\u0654",),
    "\u0655": ("\u0655",),
    "\u0670": ("\u0670",),
}
SHADDA_LIGS = {
    "\u064c": ("\ufc5e",),
    "\u064d": ("\ufc5f",),
    "\u064e": ("\ufcf2", "\ufc60"),
    "\u064f": ("\ufcf3", "\ufc61"),
    "\u0650": ("\ufcf4", "\ufc62"),
    "\u0670": ("\ufc63",),
}
HARAKA_PRES = set(TASHKEEL_NORM) | set(TASHKEEL_EQUIV)


def _normalize_arabic(s):
    """Normalize Arabic presentation forms without injecting bogus NFKC spaces on tashkeel."""
    if not s:
        return ""
    s = _strip_controls(s)
    out = []
    for ch in s:
        if ch in TASHKEEL_NORM:
            out.append(TASHKEEL_NORM[ch])
        else:
            out.append(unicodedata.normalize("NFKC", ch))
    return "".join(out)


def _joins_prev(c):
    return c in (TATWEEL, ZWJ) or "final" in FORMS.get(c, {})


def _joins_next(c):
    return c in (TATWEEL, ZWJ) or "initial" in FORMS.get(c, {})


def _transparent(c):
    return bool(c) and all(unicodedata.category(ch) == "Mn" or ch in HARAKA_PRES for ch in c)


def _strip_controls(text):
    return text.translate(BIDI_STRIP)


def _canonical_marks(text):
    """Strip directional controls while preserving logical mark sequences."""
    return _strip_controls(text)


def shape(text):
    """Logical Arabic text -> [(glyph char, base chars it stands for)] in logical order."""
    text = _strip_controls(text)
    out, n, i = [], len(text), 0

    def neighbour(k, step):
        k += step
        while 0 <= k < n and _transparent(text[k]):
            k += step
        return (k, text[k]) if 0 <= k < n else (None, None)

    while i < n:
        c = text[i]
        if c == ZWNJ:
            i += 1
            continue
        if c not in FORMS:
            out.append((c, c))
            i += 1
            continue
        _, prev = neighbour(i, -1)
        jp = prev is not None and prev != ZWNJ and _joins_next(prev) and _joins_prev(c)
        nxt_idx, nxt = neighbour(i, 1)
        if c == "ل" and nxt is not None and nxt in ALEFS and c + nxt in LIGS:
            lig = LIGS[c + nxt]
            f = "final" if jp else "isolated"
            if f in lig:
                # Emit any harakat that sat on ل first, then ligature (harakat on ا follow naturally).
                between = [text[m] for m in range(i + 1, nxt_idx) if _transparent(text[m])]
                out.append((lig[f], c + nxt))
                for mch in between:
                    out.append((mch, mch))
                i = nxt_idx + 1
                continue
        jn = nxt is not None and nxt != ZWNJ and _joins_next(c) and _joins_prev(nxt)
        f = ("isolated", "initial", "final", "medial")[jp * 2 + jn]
        out.append((FORMS[c].get(f) or FORMS[c].get("isolated") or c, c))
        i += 1
    return out


def _ltr_mask(seq, base_of):
    """Mark LTR runs including internal numeric/URL separators like 12.5 or 2026/12/11."""
    chars = [base_of(u) for u in seq]
    n = len(chars)
    mask = [bool(LTR_CHAR.match(c)) for c in chars]
    # Keep separators (., /, :, -, ,) between two LTR chars as LTR; also trailing % on a number.
    for i, c in enumerate(chars):
        if not mask[i] and c in NUM_SEPS:
            if 0 < i < n - 1 and mask[i - 1] and mask[i + 1]:
                mask[i] = True
        elif not mask[i] and c in ("%", "٪") and i > 0 and mask[i - 1] and chars[i - 1] in DIGITS:
            mask[i] = True
    return mask


def visual_order(seq, base_of):
    """Logical -> left-to-right drawing order for a right-to-left line (numbers/Latin stay LTR)."""
    mask = _ltr_mask(seq, base_of)
    out = []
    for ltr, grp in reversed([(k, list(g)) for k, g in groupby(zip(seq, mask), key=lambda p: p[1])]):
        items = [p[0] for p in grp]
        out += items if ltr else items[::-1]
    return out


def _reverse_rtl_run(items):
    """Reverse an RTL visual glyph sequence to logical order, preserving mark attachment."""
    n = len(items)
    if n <= 1:
        return [MIRROR.get(u, u) for u in items]
    # If marks follow their base letter in visual LTR order ([base, m1, m2]), the last item is a mark
    # while the first is not (or a mark follows a non-mark immediately). Group base+marks as a cluster!
    first_mark = _transparent(items[0])
    last_mark = _transparent(items[-1])
    if last_mark and not first_mark:
        clusters = []
        for u in items:
            if _transparent(u) and clusters:
                clusters[-1].append(u)
            else:
                clusters.append([MIRROR.get(u, u)])
        out = []
        for cl in reversed(clusters):
            out.extend(cl)
        return out
    return [MIRROR.get(u, u) for u in items[::-1]]


def to_logical(visual_unis):
    """Glyphs as drawn (left to right) -> reading order."""
    if not any(ARABIC.search(u) for u in visual_unis):
        return visual_unis
    mask = _ltr_mask(visual_unis, lambda u: u)
    out = []
    for ltr, grp in reversed([(k, list(g)) for k, g in groupby(zip(visual_unis, mask), key=lambda p: p[1])]):
        items = [p[0] for p in grp]
        out += items if ltr else _reverse_rtl_run(items)
    return out


def _normalize_search(s):
    s = _normalize_arabic(s or "")
    s = "".join(ch for ch in s if not _transparent(ch) and ch != TATWEEL)
    s = s.translate(str.maketrans("أإآىة", "ااايه"))
    return " ".join(s.lower().split())


# Legacy AXt Arabic Type1 encoding repairs (Adobe InDesign / QuarkXPress exports).
AXT_SPLIT_HEADS = {0x53: "س", 0x54: "ش", 0x55: "ص", 0x56: "ض", 0x86: "ض", 0xF9: "س", 0xFB: "ش", 0xFC: "ص"}
AXT_SPLIT_BOWLS = {0xA2, 0xB0}
AXT_LIG_FIX = {
    0xC8: ("ر", "بر"),
    0xCC: ("ر", "ثر"),
    0xCE: ("ر", "تر"),
    0xCF: ("ن", "تن"),
    0xD2: ("ر", "ير"),
    0xD4: ("ر", "نر"),
    0xDA: ("ن", "ين"),
}
AXT_HAMZA_STEMS = {
    0x47: ("ا", {"أ", "إ", "آ"}),
    0xC9: ("ا", {"أ", "إ", "آ"}),
    0x68: ("و", {"ؤ"}),
    0x83: ("و", {"ؤ"}),
}


def _decode_pdf_text(raw):
    """Decode PDF literal text (UTF-16BE with BOM or Latin-1) into clean Unicode."""
    if not isinstance(raw, bytes):
        return ""
    s = raw[2:].decode("utf-16-be", "replace") if raw.startswith(b"\xfe\xff") else raw.decode("latin1", "replace")
    return _strip_controls(s)


# ---------------------------------------------------------------- fonts
class Font:
    def __init__(self, doc, xref):
        self.doc = doc
        self.xref, self.ok, self.why = xref, True, ""
        self.widths, self.tu = {}, {}
        self.rev = defaultdict(Counter)       # unicode -> codes seen for it
        self.learned = defaultdict(Counter)   # presentation form -> codes (learned from the text itself)
        self.used = set()
        self._gsub_checked = False
        self._gsub_map = {}  # (base_char, kind) -> cid
        st = key(doc, xref, "Subtype")
        self.subtype = str(st or "")
        self.name = str(key(doc, xref, "BaseFont") or "")
        clean = re.sub(r"#([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)), self.name)
        self.clean_name = re.sub(r"^[A-Z]{6}\+", "", clean) or "(خط بدون اسم)"
        self.encoding = ""
        self.embedded = False
        fd = None
        if st == "Type0":
            self.nbytes = 2
            enc = key(doc, xref, "Encoding")
            self.encoding = str(enc or "")
            if enc != "Identity-H":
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
            self.dw = (fd or {}).get("MissingWidth", 0) or (500 if not self.widths else 0)
            enc = key(doc, xref, "Encoding")
            self.encoding = str(enc or "")
            self.codec = "cp1252" if enc == "WinAnsiEncoding" else "latin1"
        fd = fd or {}
        self.embedded = any(k in fd for k in ("FontFile", "FontFile2", "FontFile3"))
        self.ascent = (fd.get("Ascent") or 800) / 1000
        self.descent = (fd.get("Descent") or -200) / 1000
        if self.ascent - self.descent < 0.5:
            self.ascent, self.descent = 0.8, -0.2
        typ, val = doc.xref_get_key(xref, "ToUnicode")
        if typ == "xref":
            self.tu = parse_cmap(doc.xref_stream(int(val.split()[0])) or b"")
            if self.is_axt:
                for c, (short_u, full_u) in AXT_LIG_FIX.items():
                    if self.tu.get(c) == short_u:
                        self.tu[c] = full_u
            if self.nbytes == 2:
                for c, u in self.tu.items():
                    self.rev[u][c] += 0

    @property
    def is_axt(self):
        return getattr(self, "subtype", "") == "Type1" and "axt" in getattr(self, "clean_name", "").lower()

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
        for u in (" ", "\u00a0"):
            if self.rev.get(u):
                return self.rev[u].most_common(1)[0][0]
        return None

    def _is_contextual_char(self, base):
        """True if this font uses multiple positional glyphs for Arabic letters."""
        if len(self.rev.get(base, {})) > 1:
            return True
        if base in FORMS:
            return any(k in self.learned for k in FORMS[base].values()) or any(
                k in self.learned for forms in FORMS.values() for k in forms.values()
            )
        return False

    def _inspect_embedded_forms(self):
        """Lazy GSUB / embedded-cmap disambiguation for unlearned positional forms."""
        if self._gsub_checked:
            return
        self._gsub_checked = True
        if self.nbytes != 2 or not self.doc:
            return
        try:
            _, ext, _, buf = self.doc.extract_font(self.xref)
            if not buf:
                return
            # Build CID -> GID mapping from DescendantFonts CIDToGIDMap.
            desc = deref(self.doc, (key(self.doc, self.xref, "DescendantFonts") or [{}])[0]) or {}
            ctg = desc.get("CIDToGIDMap")
            gid_of_cid = None
            if isinstance(ctg, Ref):
                raw = self.doc.xref_stream(ctg[0]) or b""
                gid_of_cid = lambda cid: int.from_bytes(raw[cid * 2:cid * 2 + 2], "big") if cid * 2 + 2 <= len(raw) else None
            else:
                gid_of_cid = lambda cid: cid  # /Identity or omitted defaults to Identity

            # Fast check via pymupdf.Font (always bundled, handles embedded cmaps cleanly).
            mfont = fitz.Font(fontbuffer=buf)
            cid_by_gid = defaultdict(list)
            for u, cnt in self.rev.items():
                if len(u) == 1 and u in FORMS:
                    for cid in cnt:
                        g = gid_of_cid(cid)
                        if g is not None:
                            cid_by_gid[g].append((cid, u))

            for base in list({u for u in self.rev if len(u) == 1 and u in FORMS}):
                for kind, form_ch in FORMS[base].items():
                    if self.learned.get(form_ch) or self.rev.get(form_ch):
                        continue
                    gid = mfont.has_glyph(ord(form_ch))
                    if gid and gid in cid_by_gid:
                        for cid, u in cid_by_gid[gid]:
                            if u == base:
                                self._gsub_map[(base, kind)] = cid
                                break

            if TTFont is not None and ext in ("ttf", "otf"):
                tt = TTFont(io.BytesIO(buf), lazy=True)
                gorder = tt.getGlyphOrder()
                gid_by_name = {gn: idx for idx, gn in enumerate(gorder)}
                cmap = tt.getBestCmap() or {}
                if "GSUB" in tt:
                    gsub = tt["GSUB"].table
                    tag_lookups = defaultdict(list)
                    if gsub.FeatureList:
                        for fr in gsub.FeatureList.FeatureRecord:
                            if fr.FeatureTag in ("isol", "fina", "init", "medi"):
                                tag_lookups[fr.FeatureTag].extend(fr.Feature.LookupListIndex)
                    for base in list({u for u in self.rev if len(u) == 1 and u in FORMS}):
                        b_gn = cmap.get(ord(base))
                        if not b_gn:
                            continue
                        for tag, kind in (("isol", "isolated"), ("fina", "final"), ("init", "initial"), ("medi", "medial")):
                            if (base, kind) in self._gsub_map:
                                continue
                            for li in tag_lookups.get(tag, ()):
                                lp = gsub.LookupList.Lookup[li]
                                for st in lp.SubTable:
                                    sub = getattr(st, "ExtSubTable", st)
                                    mapping = getattr(sub, "mapping", None)
                                    if mapping and b_gn in mapping:
                                        out_gid = gid_by_name.get(mapping[b_gn])
                                        if out_gid and out_gid in cid_by_gid:
                                            for cid, u in cid_by_gid[out_gid]:
                                                if u == base:
                                                    self._gsub_map[(base, kind)] = cid
                                                    break
        except Exception:
            pass

    def code_for(self, glyph, base):
        if glyph == " ":
            return self.space_code()
        if glyph in TASHKEEL_EQUIV:
            for alt in TASHKEEL_EQUIV[glyph]:
                for table in (self.rev, self.learned):
                    if table.get(alt):
                        return table[alt].most_common(1)[0][0]
            return None
        for table, k in ((self.rev, glyph), (self.learned, glyph)):
            if table.get(k):
                return table[k].most_common(1)[0][0]
        # Recover unlearned positional forms from embedded font GSUB / cmap if available.
        bk = FORM_TO_BASE_KIND.get(glyph)
        if bk is not None:
            self._inspect_embedded_forms()
            if bk in self._gsub_map:
                return self._gsub_map[bk]
        # Never substitute a mixed base bucket (e.g. initial مـ) when the font uses positional forms!
        if glyph == base or (glyph == FORMS.get(base, {}).get("isolated") and not self._is_contextual_char(base)):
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
                    cp = base + k
                    if 0 <= cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF):
                        m[lo + k] = chr(cp)
    return m


# ---------------------------------------------------------------- text interpretation
class TextOp:
    __slots__ = ("src", "start", "end", "kind", "args", "font", "fs", "eff_fs", "tm_xscale", "tc", "tw", "th", "items", "baseline_y", "is_rtl", "actual_text", "owns_pos", "pos_cmd", "user_to_page", "bt_id")


class Word:
    __slots__ = ("op", "lo", "hi", "segs", "text", "rect")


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


def _op_scale_pts(op):
    """Points per 1/1000 TJ unit for `op`."""
    return (op.fs * op.th * getattr(op, "tm_xscale", 1.0)) / 1000.0 if op.fs else 0.0


def _font_space_width(font):
    sp = font.space_code()
    if sp is None and font.nbytes == 1 and 32 in font.widths:
        sp = 32
    w = font.width(sp) if sp is not None else 0
    return w if w > 0 else 250.0


def _rect_gap_pts(r1, r2):
    """Horizontal gap between two non-overlapping ink rects in unrotated space (negative if overlapping)."""
    if r1.x1 <= r2.x0:
        return r2.x0 - r1.x1
    if r2.x1 <= r1.x0:
        return r1.x0 - r2.x1
    return -min(r1.x1 - r2.x0, r2.x1 - r1.x0)


def _find_system_arabic_font():
    fonts = list_system_fonts()
    return fonts[0]["path"] if fonts else None


_SYS_FONT_CANDIDATES = (
    ("majallab", "Sakkal Majalla Bold (صحفي عريض)", "majallab.ttf", True),
    ("majalla", "Sakkal Majalla (صحفي)", "majalla.ttf", False),
    ("amiri-b", "Amiri Bold (أميري عريض)", "ArbFONTS-Amiri Bold.ttf", True),
    ("amiri", "Amiri (أميري)", "ArbFONTS-Amiri.ttf", False),
    ("tradbdo", "Traditional Arabic Bold (تقليدي عريض)", "tradbdo.ttf", True),
    ("trado", "Traditional Arabic (تقليدي)", "trado.ttf", False),
    ("simpbdo", "Simplified Arabic Bold (مبسّط عريض)", "simpbdo.ttf", True),
    ("simpo", "Simplified Arabic (مبسّط)", "simpo.ttf", False),
    ("arialbd", "Arial Bold (عريض)", "arialbd.ttf", True),
    ("arial", "Arial", "arial.ttf", False),
    ("tahomabd", "Tahoma Bold (عريض)", "tahomabd.ttf", True),
    ("tahoma", "Tahoma", "tahoma.ttf", False),
    ("timesbd", "Times New Roman Bold (عريض)", "timesbd.ttf", True),
    ("times", "Times New Roman", "times.ttf", False),
)
_SYS_FONTS_CACHE = None


def list_system_fonts():
    """Discover installed Arabic-capable TTF fonts supporting presentation-form glyphs."""
    global _SYS_FONTS_CACHE
    if _SYS_FONTS_CACHE is not None:
        return _SYS_FONTS_CACHE
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    found = []
    for fid, label, fname, is_bold in _SYS_FONT_CANDIDATES:
        p = win_fonts / fname
        if not p.exists():
            continue
        try:
            f = fitz.Font(fontfile=str(p))
            if f.has_glyph(0x0628) and f.has_glyph(0x0645) and f.has_glyph(0xFE91) and f.has_glyph(0xFEE3):
                found.append({"id": fid, "name": label, "path": str(p), "bold": is_bold})
        except Exception:
            continue
    _SYS_FONTS_CACHE = found
    return found


def match_system_font(pdf_font_name=""):
    """Pick the closest installed Arabic TTF ID matching `pdf_font_name` weight/style."""
    fonts = list_system_fonts()
    if not fonts:
        return ""
    low = (pdf_font_name or "").lower()
    want_bold = any(k in low for k in ("bold", "black", "heavy", "semi", "demi", "75", "85", "bd"))
    by_id = {f["id"]: f for f in fonts}
    if want_bold:
        for fid in ("majallab", "tradbdo", "amiri-b", "simpbdo", "arialbd", "tahomabd", "timesbd"):
            if fid in by_id:
                return fid
    else:
        for fid in ("majalla", "trado", "amiri", "simpo", "arial", "tahoma", "times"):
            if fid in by_id:
                return fid
    return fonts[0]["id"]


def _resolve_system_font(font_id=None, pdf_font_name=""):
    fonts = list_system_fonts()
    by_id = {f["id"]: f for f in fonts}
    if font_id and font_id in by_id:
        return by_id[font_id]
    fid = match_system_font(pdf_font_name)
    return by_id.get(fid) if fid else (fonts[0] if fonts else None)


def _shape_token_visual(tok):
    """Shape an Arabic/LTR/mixed word into visual glyph order for direct TTF `insert_text`."""
    tok = _normalize_arabic(unicodedata.normalize("NFC", _strip_controls(tok)))
    if ARABIC.search(tok):
        vis = visual_order(shape(tok), lambda u: u[1])
        return "".join(MIRROR.get(g, g) if not LTR_CHAR.match(b) else g for g, b in vis)
    return tok


def _parse_hex_color(hex_str, default=(0.0, 0.0, 0.0)):
    if not isinstance(hex_str, str):
        return default
    s = hex_str.strip().lstrip("#")
    if len(s) == 6:
        try:
            return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        except ValueError:
            pass
    return default


class Editor:
    def __init__(self, data, name="file.pdf"):
        self.name = name
        self._initial_data = data
        self.doc = fitz.open("pdf", data)
        self.orig = fitz.open("pdf", data)
        if self.doc.needs_pass:
            raise EditError("الملف محمي بكلمة سر")
        self.fonts, self.bufs, self.cache = {}, {}, {}
        self.learned_pages = set()
        self.history = []      # list of atomic step dicts
        self.redo_stack = []   # list of atomic step dicts
        self.touched = set()
        self._page_sources_cache = {}
        self.learn_page(0)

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
            except Exception as e:
                f = Font.__new__(Font)
                f.doc = self.doc
                f.xref = xref
                f.ok, f.why, f.nbytes, f.widths, f.dw, f.tu = False, str(e), 1, {}, 0, {}
                f.ascent, f.descent, f.codec = 0.8, -0.2, "latin1"
                f.rev, f.learned, f.used, f.name = defaultdict(Counter), defaultdict(Counter), set(), ""
                f.subtype, f.clean_name, f.encoding, f.embedded = "", "(خط غير معروف)", "", False
                f._gsub_checked, f._gsub_map = True, {}
                self.fonts[xref] = f
        return self.fonts[xref]

    def learn_page(self, pno):
        if pno not in self.learned_pages and 0 <= pno < len(self.doc):
            self.learned_pages.add(pno)
            self._learn(pno)

    def ensure_all_learned(self):
        for p in range(len(self.doc)):
            self.learn_page(p)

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
        used_srcs = {("p", pno)}
        to_page = page.transformation_matrix
        self._run(("p", pno), fitz.Matrix(1, 0, 0, 1, 0, 0), fonts, forms, 0, to_page, out, used_srcs, 0)
        self._page_sources_cache[pno] = used_srcs
        self.cache[("ops", pno)] = out
        return out

    def _run(self, src, ctm, fonts, forms, owner, to_page, out, used_srcs, depth):
        if depth > 8:
            return
        fnames = {**fonts[0], **fonts[owner]}
        gs = dict(ctm=ctm, font=None, fs=0, tc=0, tw=0, th=1, tl=0, rise=0)
        stack, tm, tlm = [], fitz.Matrix(1, 0, 0, 1, 0, 0), fitz.Matrix(1, 0, 0, 1, 0, 0)
        mc_stack = []
        pos_dirty = True
        last_pos = None
        bt_id = 0
        for op, a, s, e in operations(self.buf(src)):
            try:
                if op == "q":
                    stack.append(dict(gs))
                elif op == "Q":
                    gs = stack.pop() if stack else gs
                elif op == "BDC":
                    at = ""
                    if len(a) >= 2 and isinstance(a[1], dict):
                        s_at = _decode_pdf_text(a[1].get("ActualText"))
                        if s_at and "\ufffd" not in s_at:
                            at = s_at
                    mc_stack.append(at)
                elif op == "BMC":
                    mc_stack.append("")
                elif op == "EMC":
                    if mc_stack:
                        mc_stack.pop()
                elif op == "cm" and len(a) == 6:
                    gs["ctm"] = fitz.Matrix(*a) * gs["ctm"]
                elif op == "BT":
                    tm = tlm = fitz.Matrix(1, 0, 0, 1, 0, 0)
                    pos_dirty = True
                    bt_id += 1
                    last_pos = ("BT", [], s, e)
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
                    pos_dirty = True
                    last_pos = (op, list(a), s, e)
                elif op == "Tm" and len(a) == 6:
                    tm = tlm = fitz.Matrix(*a)
                    pos_dirty = True
                    last_pos = ("Tm", list(a), s, e)
                elif op == "T*":
                    tm = tlm = fitz.Matrix(1, 0, 0, 1, 0, -gs["tl"]) * tlm
                    pos_dirty = True
                elif op in ("Tj", "TJ", "'", '"') and a:
                    if op in ("'", '"'):
                        if op == '"' and len(a) == 3:
                            gs["tw"], gs["tc"] = a[0], a[1]
                        tm = tlm = fitz.Matrix(1, 0, 0, 1, 0, -gs["tl"]) * tlm
                        pos_dirty = True
                    active_at = next((x for x in reversed(mc_stack) if x), "")
                    tm = self._show(src, op, a, s, e, gs, tm, to_page, out, active_at, pos_dirty, last_pos, bt_id)
                    pos_dirty = False
                    last_pos = None
                elif op == "Do" and a and a[0] in forms[owner]:
                    fx = forms[owner][a[0]]
                    used_srcs.add(("x", fx))
                    m = key(self.doc, fx, "Matrix")
                    fm = fitz.Matrix(*m) if isinstance(m, list) and len(m) == 6 else fitz.Matrix(1, 0, 0, 1, 0, 0)
                    self._run(("x", fx), fm * gs["ctm"], fonts, forms, fx, to_page, out, used_srcs, depth + 1)
            except (TypeError, ValueError, IndexError, KeyError):
                continue

    def _show(self, src, kind, a, s, e, gs, tm, to_page, out, actual_text="", owns_pos=True, pos_cmd=None, bt_id=0):
        font, fs, th = gs["font"], gs["fs"], gs["th"]
        arr = a[-1] if kind == "TJ" else [a[-1]]
        if not isinstance(arr, list):
            return tm
        t = TextOp()
        t.src, t.start, t.end, t.kind = src, s, e, kind
        t.args = a[:2] if kind == '"' else []
        t.font, t.fs, t.tc, t.tw, t.th, t.items = font, fs, gs["tc"], gs["tw"], th, []
        t.actual_text = actual_text
        t.owns_pos = owns_pos
        t.pos_cmd = pos_cmd
        t.user_to_page = gs["ctm"] * to_page
        t.bt_id = bt_id
        m_full = fitz.Matrix(fs * th, 0, 0, fs, 0, 0) * tm * gs["ctm"] * to_page
        t.eff_fs = math.hypot(m_full.c, m_full.d) or abs(fs)
        denom = abs(fs * th)
        t.tm_xscale = (math.hypot(m_full.a, m_full.b) / denom) if denom > 1e-6 else 1.0
        base_pt = fitz.Point(0, 0) * (tm * gs["ctm"] * to_page)
        t.baseline_y = base_pt.y
        has_arabic = False
        for el in arr:
            if isinstance(el, (int, float)):
                t.items.append(["k", el])
                tm = fitz.Matrix(1, 0, 0, 1, -el / 1000 * fs * th, 0) * tm
            elif isinstance(el, bytes) and font is not None:
                for code in font.codes(el):
                    w0 = font.width(code) / 1000
                    u = font.unicode(code)
                    is_mark = bool(u) and all(_transparent(ch) for ch in u)
                    rw = max(w0, 0.05) if (is_mark or ARABIC.search(u) or (u == "\ufffd" and font.is_axt)) else w0
                    trm = fitz.Matrix(fs * th, 0, 0, fs, 0, gs["rise"]) * tm * gs["ctm"] * to_page
                    rect = fitz.Rect(0, font.descent, rw, font.ascent).transform(trm)
                    if ARABIC.search(u) or (u == "\ufffd" and font.is_axt):
                        has_arabic = True
                    t.items.append(["g", code, u, rect])
                    extra = gs["tc"] + (gs["tw"] if font.nbytes == 1 and code == 32 else 0)
                    tm = fitz.Matrix(1, 0, 0, 1, (w0 * fs + extra) * th, 0) * tm
        # Promote clean ActualText for single-glyph U+FFFD spans (excluding kashida 0x60 padding).
        if actual_text and font is not None:
            glyphs = [it for it in t.items if it[0] == "g" and not is_space(t, it)]
            if len(glyphs) == 1 and "\ufffd" in glyphs[0][2] and not (font.is_axt and glyphs[0][1] == 0x60):
                glyphs[0][2] = actual_text
                if ARABIC.search(actual_text):
                    has_arabic = True
        t.is_rtl = has_arabic
        if font is not None and font.ok and fs:
            out.append(t)
        return tm

    def _is_kern_word_break(self, op, items, k_idx, sw):
        kv = items[k_idx][1]
        if -kv <= max(260.0, 0.55 * sw):
            return False
        # Find nearest previous and next non-space glyphs in this op to check true visual gap.
        prev_g = next((items[j] for j in range(k_idx - 1, -1, -1) if items[j][0] == "g"), None)
        next_g = next((items[j] for j in range(k_idx + 1, len(items)) if items[j][0] == "g"), None)
        if not prev_g or not next_g:
            # Leading/trailing positioning kern before first glyph or after last glyph is never an inter-word space.
            return False
        if is_space(op, prev_g) or is_space(op, next_g):
            return True
        gap_pts = _rect_gap_pts(prev_g[3], next_g[3])
        eff_fs = max(op.fs * abs(op.th), 1.0)
        # Inside Arabic cursive words, kerns align adjacent touching glyphs (gap < 0.12*fs).
        if gap_pts < 0.12 * eff_fs and -kv < max(550.0, 1.3 * sw):
            return False
        return True

    # -- words
    def words(self, pno):
        self.learn_page(pno)
        if ("words", pno) in self.cache:
            return self.cache[("words", pno)]
        frags = []
        visible = self.doc[pno].rect * self.doc[pno].derotation_matrix
        for op_idx, op in enumerate(self.ops(pno)):
            sw = _font_space_width(op.font)
            run = []
            items_ext = op.items + [["k", 1e9]]
            for i, it in enumerate(items_ext):
                if i == len(op.items):
                    brk = True
                elif it[0] == "g" and is_space(op, it):
                    brk = True
                elif it[0] == "k":
                    brk = self._is_kern_word_break(op, op.items, i, sw)
                else:
                    brk = False
                if it[0] == "g" and not brk:
                    run.append(i)
                elif brk and run:
                    rect = fitz.Rect(op.items[run[0]][3])
                    for j in run:
                        rect |= op.items[j][3]
                    if not rect.is_empty and rect.intersects(visible):
                        # Track whether a fragment has leading/trailing whitespace or large kern break
                        has_left_sep = run[0] > 0 and (
                            is_space(op, op.items[run[0] - 1])
                            or (op.items[run[0] - 1][0] == "k" and self._is_kern_word_break(op, op.items, run[0] - 1, sw))
                        )
                        has_right_sep = run[-1] + 1 < len(op.items) and (
                            is_space(op, op.items[run[-1] + 1])
                            or (op.items[run[-1] + 1][0] == "k" and self._is_kern_word_break(op, op.items, run[-1] + 1, sw))
                        )
                        frags.append((op_idx, op, run[0], run[-1], rect, has_left_sep, has_right_sep))
                    run = []

        # Merge word fragments split across consecutive TextOps on the same baseline with zero gap.
        merged_groups = self._merge_adjacent_fragments(frags)
        words = []
        for grp in merged_groups:
            segs = [(f[1], f[2], f[3]) for f in grp]
            raw_glyphs = []
            rect = fitz.Rect(grp[0][4])
            # Order segments left-to-right geometrically to read visual glyph sequence accurately.
            for _, op, lo, hi, r, _, _ in sorted(grp, key=lambda f: f[4].x0):
                rect |= r
                for it in op.items[lo:hi + 1]:
                    if it[0] == "g":
                        raw_glyphs.append((op.font, it[1], it[2]))
            resolved = self._resolve_visual_glyphs(raw_glyphs)
            visual_unis = [u for _, _, u, _ in resolved if u]
            txt = _normalize_arabic("".join(to_logical(visual_unis)))
            if not txt.strip() or all(_transparent(ch) for ch in txt):
                continue
            w = Word()
            w.segs = segs
            # Pick largest glyph segment as primary op/lo/hi for compatibility with single-op checks.
            main = max(segs, key=lambda s: sum(1 for it in s[0].items[s[1]:s[2] + 1] if it[0] == "g"))
            w.op, w.lo, w.hi = main[0], main[1], main[2]
            w.text = txt
            w.rect = rect
            words.append(w)

        self.cache[("words", pno)] = words
        return words

    @staticmethod
    def _resolve_visual_glyphs(raw_glyphs):
        """Resolve AXt split-glyph pairs, hamza base stems, and kashida padding in visual LTR order.

        Returns [(font, code, resolved_unicode, learnable_bool), ...].
        """
        n = len(raw_glyphs)
        if not n:
            return []
        has_non_kashida = any(not (f.is_axt and c == 0x60) for f, c, _ in raw_glyphs)
        out = []
        for i, (f, c, u) in enumerate(raw_glyphs):
            if not f.is_axt:
                out.append([f, c, u, True])
                continue
            if c == 0x60 and u in ("\ufffd", "\u0640", ""):
                # Drop inline kashida stretch strokes inside AXt words; keep pure kashida runs as tatweel.
                out.append([f, c, "" if has_non_kashida else "\u0640", False])
                continue
            if "\ufffd" in u and c in AXT_SPLIT_HEADS:
                # Consume matching generic bowl (0xB0 / 0xA2) to the visual left across optional 0x60s.
                j = i - 1
                while j >= 0 and raw_glyphs[j][0].is_axt and raw_glyphs[j][1] == 0x60:
                    j -= 1
                if j >= 0 and raw_glyphs[j][0].is_axt and raw_glyphs[j][1] in AXT_SPLIT_BOWLS:
                    for idx_o in range(len(out) - 1, -1, -1):
                        if out[idx_o][0] is raw_glyphs[j][0] and out[idx_o][1] in AXT_SPLIT_BOWLS:
                            out[idx_o][2] = ""
                            out[idx_o][3] = False
                            break
                out.append([f, c, AXT_SPLIT_HEADS[c], False])
                continue
            if "\ufffd" in u and c in AXT_HAMZA_STEMS:
                fallback, hamza_set = AXT_HAMZA_STEMS[c]
                j = i - 1
                while j >= 0 and raw_glyphs[j][0].is_axt and raw_glyphs[j][1] == 0x60:
                    j -= 1
                has_hamza = j >= 0 and raw_glyphs[j][2] in hamza_set
                out.append([f, c, "" if has_hamza else fallback, not has_hamza])
                continue
            out.append([f, c, u, True])
        return [tuple(x) for x in out]

    def _merge_adjacent_fragments(self, frags):
        if len(frags) <= 1:
            return [[f] for f in frags]
        # Only merge fragments that live on the same visual line, have different ops, and touch horizontally.
        groups = []
        used = [False] * len(frags)
        # Index by approximate y band while preserving original order preference
        for idx, f in enumerate(frags):
            if used[idx]:
                continue
            used[idx] = True
            cur = [f]
            changed = True
            while changed:
                changed = False
                cur_rect = fitz.Rect(cur[0][4])
                for item in cur[1:]:
                    cur_rect |= item[4]
                cur_h = max(cur_rect.height, 1.0)
                cur_ymid = (cur_rect.y0 + cur_rect.y1) / 2.0
                cur_left_sep = min(cur, key=lambda x: x[4].x0)[5]
                cur_right_sep = max(cur, key=lambda x: x[4].x1)[6]
                for j, cand in enumerate(frags):
                    if used[j]:
                        continue
                    # Do not merge two separate fragments from the exact same TextOp (those were separated cleanly).
                    if any(cand[1] is c[1] for c in cur):
                        continue
                    cr = cand[4]
                    c_h = max(cr.height, 1.0)
                    c_ymid = (cr.y0 + cr.y1) / 2.0
                    if abs(c_ymid - cur_ymid) > 0.35 * max(cur_h, c_h):
                        continue
                    if max(cur_h, c_h) > 1.8 * min(cur_h, c_h):
                        continue
                    gap = _rect_gap_pts(cur_rect, cr)
                    eff_h = min(cur_h, c_h)
                    overlap = min(cur_rect.x1, cr.x1) - max(cur_rect.x0, cr.x0)
                    min_w = max(min(cur_rect.width, cr.width), 1.0)
                    # Do not merge stacked/shadow duplicates (>20% horizontal overlap) or identical repeating labels.
                    if overlap > 0.20 * min_w:
                        continue
                    # Touching/overlapping fragments with no explicit space separating either edge.
                    if gap <= max(0.06 * eff_h, 0.5):
                        if cr.x1 <= cur_rect.x0 + 1.0 and (cand[6] or cur_left_sep):
                            continue
                        if cur_rect.x1 <= cr.x0 + 1.0 and (cand[5] or cur_right_sep):
                            continue
                        cur.append(cand)
                        used[j] = True
                        changed = True
                        break
            groups.append(cur)
        return groups

    def _learn(self, pno):
        """Record which glyph code the font uses for each letter shape, from existing text."""
        # Record all seen codes in ops first
        for op in self.ops(pno):
            for it in op.items:
                if it[0] == "g":
                    op.font.see(it[1])
        for w in self.words(pno):
            # Walk glyphs across ALL segments of `w` in visual left-to-right order so split Arabic words
            # teach exact medial/final forms instead of treating split boundaries as word ends.
            segs_sorted = sorted(
                w.segs,
                key=lambda s: min((it[3].x0 for it in s[0].items[s[1]:s[2] + 1] if it[0] == "g"), default=0.0),
            )
            raw_glyphs = [
                (seg_op.font, it[1], it[2])
                for seg_op, slo, shi in segs_sorted
                for it in seg_op.items[slo:shi + 1]
                if it[0] == "g"
            ]
            seg_glyphs = [
                (f if learnable else None, c, _normalize_arabic(u))
                for f, c, u, learnable in self._resolve_visual_glyphs(raw_glyphs)
                if u
            ]
            if not seg_glyphs or not any(ARABIC.search(ch) for _, _, ch in seg_glyphs):
                continue
            # Preserve mark attachment when PDF emits [base, mark] vs [mark, base] in visual LTR order.
            n_g = len(seg_glyphs)
            first_m = bool(seg_glyphs[0][2]) and all(_transparent(c) for c in seg_glyphs[0][2])
            last_m = bool(seg_glyphs[-1][2]) and all(_transparent(c) for c in seg_glyphs[-1][2])
            if n_g > 1 and last_m and not first_m:
                clusters = []
                for g_item in seg_glyphs:
                    if g_item[2] and all(_transparent(c) for c in g_item[2]) and clusters:
                        clusters[-1].append(g_item)
                    else:
                        clusters.append([g_item])
                logical_all = [x for cl in reversed(clusters) for x in cl]
            else:
                logical_all = list(reversed(seg_glyphs))
            run = []
            prev_unknown = False
            for item in logical_all + [(None, None, "")]:
                ch = item[2]
                if ch and "\ufffd" in ch:
                    # Unknown glyph makes adjacent joining context ambiguous; skip contaminated run.
                    run = []
                    prev_unknown = True
                    continue
                if ch and not LTR_CHAR.match(ch) and (ARABIC.search(ch) or any(_transparent(x) for x in ch)):
                    run.append(item)
                else:
                    if run and not prev_unknown:
                        self._learn_arabic_run_multi(run)
                    run = []
                    prev_unknown = False

    def _learn_arabic_run_multi(self, logical):
        """Align a pure-Arabic logical [(font, code, text)] sequence with shape()."""
        joined = "".join(b for _, _, b in logical)
        units_ = shape(joined)
        if len(units_) == len(logical):
            for (font, code, b), (g, ub) in zip(logical, units_):
                if b == ub and font is not None:
                    font.learned[g][code] += 1
            return
        ui = 0
        for font, code, b in logical:
            if not b or ui >= len(units_):
                break
            g, ub = units_[ui]
            if b == ub:
                if font is not None:
                    font.learned[g][code] += 1
                ui += 1
            elif len(b) > 1 and ui + len(b) <= len(units_) and "".join(u[1] for u in units_[ui:ui + len(b)]) == b:
                ui += len(b)
            else:
                matched = False
                for step in range(1, min(4, len(units_) - ui)):
                    if units_[ui + step][1] == b:
                        if font is not None:
                            font.learned[units_[ui + step][0]][code] += 1
                        ui += step + 1
                        matched = True
                        break
                if not matched:
                    break

    # -- editing
    def encode(self, font, text):
        text = _normalize_arabic(unicodedata.normalize("NFC", _strip_controls(text)))
        if ARABIC.search(text):
            seq = visual_order(shape(text), lambda u: u[1])
            seq = [(MIRROR.get(g, g), MIRROR.get(b, b)) if not LTR_CHAR.match(b) else (g, b) for g, b in seq]
        else:
            seq = [(c, c) for c in text]
        codes, missing = [], []
        i, n = 0, len(seq)
        while i < n:
            g, b = seq[i]
            # Check visual Shadda+Haraka pair (in visual LTR order: haraka followed by shadda, or shadda followed by haraka)
            if i + 1 < n:
                g2, b2 = seq[i + 1]
                lig_ch = None
                if b == "\u0651" and b2 in SHADDA_LIGS:
                    lig_ch = b2
                elif b2 == "\u0651" and b in SHADDA_LIGS:
                    lig_ch = b
                if lig_ch is not None:
                    # Only compress into ligature if either separate marks are missing OR ligature is natively present
                    c_lig = None
                    for cand in SHADDA_LIGS[lig_ch]:
                        c_lig = font.code_for(cand, cand)
                        if c_lig is not None:
                            break
                    c1, c2 = font.code_for(g, b), font.code_for(g2, b2)
                    if c_lig is not None and (c1 is None or c2 is None):
                        codes.append(["g", c_lig, g, None])
                        i += 2
                        continue
            c = font.code_for(g, b)
            if c is None:
                missing.append(b if g == b else f"{b} ({unicodedata.name(g, g).split()[-1].lower()})")
            else:
                codes.append(["g", c, g, None])
            i += 1
        return codes, missing

    def _line_ops(self, pno, w):
        """Return contiguous same-column TextOps on the same visual baseline as `w`, sorted left-to-right."""
        wy = w.op.baseline_y
        efs = getattr(w.op, "eff_fs", w.op.fs)
        tol = max(0.4 * efs, 2.0)
        # Column gutters in multi-column layouts start around ~0.8*fs (10-12pt at 13pt), whereas
        # intra-column justified word gaps stay under ~0.65*fs; measure ink bounds ignoring leading/trailing spaces.
        gutter = max(0.75 * efs, 9.0)
        row = []
        for op in self.ops(pno):
            if abs(op.baseline_y - wy) <= tol:
                rects = [it[3] for it in op.items if it[0] == "g" and not is_space(op, it)]
                if not rects:
                    rects = [it[3] for it in op.items if it[0] == "g"]
                if not rects:
                    continue
                x0 = min(r.x0 for r in rects)
                x1 = max(r.x1 for r in rects)
                row.append((x0, x1, op))
        row.sort(key=lambda t: t[0])
        if not row:
            return []
        seg_ids = {id(s[0]) for s in w.segs}
        anchors = [i for i, t in enumerate(row) if id(t[2]) in seg_ids]
        if not anchors:
            return [w.op]
        lo_i, hi_i = anchors[0], anchors[-1]
        while lo_i > 0 and (row[lo_i][0] - row[lo_i - 1][1]) <= gutter:
            lo_i -= 1
        while hi_i + 1 < len(row) and (row[hi_i + 1][0] - row[hi_i][1]) <= gutter:
            hi_i += 1
        return [t[2] for t in row[lo_i:hi_i + 1]]

    def _spread_line_gaps(self, line_ops, op_items_map, delta_pts, primary_op):
        """Spread `delta_pts` across ALL word gaps on the visual line (returns leftover_pts, note)."""
        # Collect every adjustable gap across all ops on the line: (op, item_idx, is_space_glyph)
        gap_locs = []
        space_widths_pts = []
        for op in line_ops:
            items = op_items_map[id(op)]
            ink = [i for i, it in enumerate(items) if it[0] == "g" and not is_space(op, it)]
            if not ink:
                continue
            lo_ink, hi_ink = ink[0], ink[-1]
            scale = _op_scale_pts(op)
            if scale <= 0:
                continue
            sw_pts = _font_space_width(op.font) * scale
            for i in range(lo_ink + 1, hi_ink):
                it = items[i]
                if is_space(op, it):
                    gap_locs.append((op, i, True))
                    space_widths_pts.append(op.font.width(it[1]) * scale)
                elif it[0] == "k" and -it[1] > max(200.0, 0.45 * _font_space_width(op.font)):
                    # Only count kern gap if adjacent to non-space glyphs (don't double-count glyph spaces)
                    prev_g = items[i - 1][0] == "g" and not is_space(op, items[i - 1])
                    next_g = i + 1 < len(items) and items[i + 1][0] == "g" and not is_space(op, items[i + 1])
                    if prev_g and next_g:
                        gap_locs.append((op, i, False))
                        space_widths_pts.append(abs(it[1]) * scale)

        if not gap_locs:
            return delta_pts, ""

        avg_sw = (sum(space_widths_pts) / len(space_widths_pts)) if space_widths_pts else (0.25 * getattr(primary_op, "eff_fs", primary_op.fs))
        per_pts = delta_pts / len(gap_locs)
        note = ""
        # Cap gap expansion on deletion (`per_pts < 0`) so remaining words never have giant canyons.
        leftover_pts = 0.0
        if per_pts < 0 and abs(per_pts) > 1.15 * avg_sw:
            capped_per = -1.15 * avg_sw
            leftover_pts = delta_pts - capped_per * len(gap_locs)
            per_pts = capped_per
            note = "السطر قصير: تم توزيع أقصى مسافة طبيعية وسحب الباقي عشان ما تكبر المسافات."
        elif per_pts > 0.6 * avg_sw:
            note = "السطر صار مزحوم شوي. لو ما عجبك تراجع واكتب نص أقصر."

        # Apply kerns in reverse index order per op so insertion indices stay valid.
        by_op = defaultdict(list)
        for op, idx, is_glyph in gap_locs:
            by_op[id(op)].append((op, idx, is_glyph))
        for lst in by_op.values():
            op = lst[0][0]
            scale = _op_scale_pts(op)
            if scale <= 0:
                continue
            per_units = per_pts / scale
            items = op_items_map[id(op)]
            for _, idx, is_glyph in reversed(lst):
                if is_glyph:
                    items.insert(idx + 1, ["k", per_units])
                else:
                    items[idx][1] += per_units
        return leftover_pts, note

    def _source_shared_pages(self, src):
        """Return sorted list of 1-based page numbers that use `src`."""
        if src[0] == "p":
            return [src[1] + 1]
        pages = []
        for p in range(len(self.doc)):
            if p not in self._page_sources_cache:
                self.ops(p)
            if src in self._page_sources_cache.get(p, ()):
                pages.append(p + 1)
        return sorted(pages)

    def _recompute_touched(self):
        t = set()
        for step in self.history:
            t |= set(step.get("pages", ()))
        self.touched = t

    def edit(self, pno, wid, new_text=None, spread=True, mode=None):
        """Delete or replace word `wid` on page `pno`.

        `mode`: "spread" (justify across whole visual line), "close" (close gap cleanly),
        or "keep" (leave remaining words in place). Defaults via `spread` flag for backwards compat.
        """
        if mode is None:
            mode = "spread" if spread else "keep"
        words = self.words(pno)
        if not 0 <= wid < len(words):
            raise EditError("الكلمة مو موجودة، حدّث الصفحة")
        w = words[wid]
        line_ops = self._line_ops(pno, w)
        op_items_map = {id(op): [list(it) for it in op.items] for op in line_ops}
        for op, _, _ in w.segs:
            if id(op) not in op_items_map:
                op_items_map[id(op)] = [list(it) for it in op.items]

        segs_lr = sorted(
            w.segs,
            key=lambda s: min((it[3].x0 for it in s[0].items[s[1]:s[2] + 1] if it[0] == "g"), default=0.0),
        )
        # Prefer putting new_items into the leftmost segment if it uses the same font, so multi-op words
        # keep trailing segments cleanly anchored without splitting neighboring text ops.
        anchor_op = segs_lr[0][0] if (segs_lr and segs_lr[0][0].font is w.op.font) else w.op
        primary_op = anchor_op
        if id(primary_op) not in {id(o) for o in line_ops}:
            line_ops.append(primary_op)

        # Compute old width across all segments of the word in page points.
        old_pts = 0.0
        seg_ranges = {}
        seg_pts_map = {}
        for seg_op, slo, shi in w.segs:
            sitems = op_items_map[id(seg_op)]
            if new_text is None and seg_op is primary_op:
                glyph_idx = [i for i, it in enumerate(sitems) if it[0] == "g"]
                left = [i for i in glyph_idx if i < slo]
                right = [i for i in glyph_idx if i > shi]
                if left and is_space(seg_op, sitems[left[-1]]):
                    slo = left[-1]
                elif right and is_space(seg_op, sitems[right[0]]):
                    shi = right[0]
            s_pts = units(seg_op, sitems[slo:shi + 1]) * _op_scale_pts(seg_op)
            old_pts += s_pts
            seg_pts_map[id(seg_op)] = s_pts
            seg_ranges[id(seg_op)] = (seg_op, slo, shi)

        if new_text is None:
            new_items = []
            desc = f"حذف «{w.text}»"
        else:
            new_text = new_text.strip()
            if not new_text:
                raise EditError("اكتب النص الجديد")
            # Ensure all pages are learned if a needed glyph form hasn't been seen on this page yet.
            new_items, missing = self.encode(primary_op.font, new_text)
            if missing:
                self.ensure_all_learned()
                new_items, missing = self.encode(primary_op.font, new_text)
            if missing:
                letters = "، ".join(dict.fromkeys(missing))
                raise EditError(
                    f"هذي الحروف مو موجودة في خط الملف: {letters}\n"
                    "الخط داخل الملف فيه بس الحروف اللي انكتبت فيه، فما أقدر أرسمها بالخط الأصلي."
                )
            desc = f"«{w.text}» ← «{new_text}»"

        new_pts = units(primary_op, new_items) * _op_scale_pts(primary_op)
        delta_pts = new_pts - old_pts

        # Replace primary segment with new_items; clear secondary segments cleanly.
        plo_final = seg_ranges[id(primary_op)][1]
        for seg_id, (seg_op, slo, shi) in seg_ranges.items():
            sitems = op_items_map[seg_id]
            if seg_op is primary_op:
                sitems[slo:shi + 1] = new_items
            elif mode == "keep":
                has_right_ink = any(it[0] == "g" and not is_space(seg_op, it) for it in sitems[shi + 1:])
                scale = _op_scale_pts(seg_op)
                repl = [["k", -seg_pts_map[seg_id] / scale]] if (has_right_ink and scale > 0 and abs(seg_pts_map[seg_id]) > 0.01) else []
                sitems[slo:shi + 1] = repl
            else:
                sitems[slo:shi + 1] = []

        note = ""
        is_rtl = bool(ARABIC.search(w.text) or primary_op.is_rtl)
        if abs(delta_pts) > 0.01 or mode == "spread":
            if mode == "spread":
                _, note = self._spread_line_gaps(line_ops, op_items_map, delta_pts, primary_op)
                self._align_line_ops(line_ops, op_items_map, is_rtl=is_rtl)
            elif mode == "close":
                self._align_line_ops(line_ops, op_items_map, is_rtl=is_rtl)
            else:  # "keep"
                scale = _op_scale_pts(primary_op)
                if scale > 0:
                    # Compensate primary_op's gap for any unpinned secondary segments in keep mode.
                    keep_delta = delta_pts if len(seg_ranges) == 1 else (
                        units(primary_op, new_items) * _op_scale_pts(primary_op) - seg_pts_map[id(primary_op)]
                    )
                    if abs(keep_delta) > 0.01:
                        op_items_map[id(primary_op)].insert(plo_final, ["k", keep_delta / scale])

        # Commit modified ops cleanly in reverse source-offset order so stream slices stay exact!
        changes_by_src = defaultdict(list)
        all_touched_ops = []
        seen_ids = set()
        for seg_op, _, _ in w.segs:
            if id(seg_op) not in seen_ids:
                seen_ids.add(id(seg_op))
                all_touched_ops.append(seg_op)
        for op in line_ops:
            if id(op) not in seen_ids and op_items_map[id(op)] != op.items:
                seen_ids.add(id(op))
                all_touched_ops.append(op)

        for op in all_touched_ops:
            changes_by_src[op.src].append((op, op_items_map[id(op)]))

        snapshot = []
        affected_pages = {pno}
        for src, op_list in changes_by_src.items():
            old_buf = self.buf(src)
            snapshot.append((src, old_buf))
            affected_pages.update(p - 1 for p in self._source_shared_pages(src))
            buf_new = old_buf
            for op, new_it in sorted(op_list, key=lambda pair: pair[0].start, reverse=True):
                buf_new = buf_new[:op.start] + b" " + serialize(op, new_it) + b" " + buf_new[op.end:]
            self._write(src, buf_new)

        if any(src[0] == "x" for src in changes_by_src):
            shared = sorted({p for src in changes_by_src if src[0] == "x" for p in self._source_shared_pages(src)})
            if len(shared) > 1:
                note = (note + "\n" if note else "") + f"ملاحظة: هالنص مشترك ويظهر في صفحات: {', '.join(map(str, shared))}"

        self.history.append({"kind": "stream", "writes": snapshot, "desc": desc, "pages": sorted(affected_pages)})
        self.redo_stack.clear()
        self._recompute_touched()
        return note

    def _align_line_ops(self, line_ops, op_items_map, is_rtl):
        """Maintain flush-right (RTL) or flush-left (LTR) line geometry across all positioned ops on the baseline."""
        if not line_ops:
            return
        d_widths = [
            (units(op, op_items_map[id(op)]) - units(op, op.items)) * _op_scale_pts(op)
            for op in line_ops
        ]
        n = len(line_ops)
        for k, op in enumerate(line_ops):
            if not getattr(op, "owns_pos", True):
                continue
            scale = _op_scale_pts(op)
            if scale <= 0:
                continue
            # Negative TJ kern moves RIGHT (+X); positive moves LEFT (-X).
            kern_pts = sum(d_widths[k:]) if is_rtl else -sum(d_widths[:k])
            if abs(kern_pts) > 0.01:
                op_items_map[id(op)].insert(0, ["k", kern_pts / scale])

    def replace_with_fallback(self, pno, wid, new_text):
        """Cover `wid`'s exact rect and redraw using a system Arabic font when subset lacks glyphs."""
        words = self.words(pno)
        if not 0 <= wid < len(words):
            raise EditError("الكلمة مو موجودة، حدّث الصفحة")
        w = words[wid]
        new_text = _strip_controls((new_text or "").strip())
        if not new_text:
            raise EditError("اكتب النص الجديد")
        font_path = _find_system_arabic_font()
        if not font_path:
            raise EditError("ما لقيت خط عربي في النظام للرسم البديل")

        # Snapshot entire PDF bytes for clean undo/redo (since insert_font/redact modifies page dictionaries too)
        prev_bytes = self.doc.tobytes(garbage=0, deflate=True)
        page = self.doc[pno]
        rect = w.rect * page.rotation_matrix
        # Sample background color near top-left outside rect if possible, else white
        bg = (1.0, 1.0, 1.0)
        fg = (0.0, 0.0, 0.0)
        try:
            clip = fitz.Rect(rect) + (-2, -2, 2, 2)
            pix = page.get_pixmap(clip=clip & page.rect, alpha=False)
            if pix.width >= 4 and pix.height >= 4:
                c = pix.pixel(0, 0)
                bg = tuple(v / 255.0 for v in c[:3])
                # Pick darkest pixel inside rect as ink color heuristic
                dark = min((pix.pixel(x, y)[:3] for y in range(pix.height) for x in range(pix.width)), key=sum)
                if sum(dark) < sum(c[:3]) - 60:
                    fg = tuple(v / 255.0 for v in dark)
        except Exception:
            pass

        # Remove underlying text glyphs in rect via redaction annotation without disturbing surrounding text
        page.add_redact_annot(rect, fill=bg)
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
        shaped_vis = "".join(g for g, _ in visual_order(shape(new_text), lambda u: u[1]))
        fs = max(6.0, min(rect.height * 0.78, getattr(w.op, "eff_fs", w.op.fs) or rect.height * 0.78))
        fname = "FallbackArabic"
        page.insert_font(fontname=fname, fontfile=font_path)
        baseline = fitz.Point(rect.x1 - fitz.Font(fontfile=font_path).text_length(shaped_vis, fontsize=fs), rect.y1 - rect.height * 0.22)
        if not ARABIC.search(new_text):
            baseline = fitz.Point(rect.x0, rect.y1 - rect.height * 0.22)
        page.insert_text(baseline, shaped_vis, fontname=fname, fontsize=fs, color=fg)
        self.bufs.clear()
        self.fonts.clear()
        self.cache.clear()
        self.learned_pages.clear()
        desc = f"«{w.text}» ← «{new_text}» (خط بديل)"
        self.history.append({"kind": "doc", "before": prev_bytes, "after": self.doc.tobytes(garbage=0, deflate=True), "desc": desc, "pages": [pno]})
        self.redo_stack.clear()
        self._recompute_touched()
        return "انرسمت الكلمة بخط بديل بدون تغيير باقي الصفحة."

    def _layout_paragraph_lines(self, text, font_obj, fs, box_w, word_spacing, is_rtl):
        """Wrap paragraphs separated by newlines into visual lines with exact word metrics."""
        paragraphs = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
        wrapped = []  # list of (words_list, is_last_line_of_para)
        max_w = max(float(box_w), fs * 1.5)
        wsp = float(word_spacing)
        for p_txt in paragraphs:
            tokens = [t for t in p_txt.split() if t]
            if not tokens:
                wrapped.append(([], True))
                continue
            cur_words = []
            cur_w = 0.0
            for tok in tokens:
                vis = _shape_token_visual(tok)
                tw = max(font_obj.text_length(vis, fontsize=fs), 0.5)
                needed = tw if not cur_words else (cur_w + wsp + tw)
                if cur_words and needed > max_w:
                    wrapped.append((cur_words, False))
                    cur_words = [(tok, vis, tw)]
                    cur_w = tw
                else:
                    cur_words.append((tok, vis, tw))
                    cur_w = needed
            if cur_words:
                wrapped.append((cur_words, True))
        return wrapped

    def edit_paragraph(
        self,
        pno,
        word_ids,
        text,
        font_id=None,
        font_size=None,
        line_height=None,
        word_spacing=None,
        align="justify",
        dx=0.0,
        dy=0.0,
        dw=0.0,
        color="#000000",
        bg_fill="transparent",
    ):
        """Photoshop-style grouped paragraph/line reflow with exact typography & spacing control."""
        if not 0 <= pno < len(self.doc):
            raise EditError("الصفحة غير موجودة")
        words = self.words(pno)
        valid_ids = sorted({int(i) for i in (word_ids or []) if 0 <= int(i) < len(words)})
        if not valid_ids:
            raise EditError("اختر سطر أو فقرة أولاً")
        new_text = _strip_controls(text or "").strip()
        if not new_text:
            raise EditError("اكتب النص الجديد أو استخدم حذف")

        sys_font = _resolve_system_font(font_id, words[valid_ids[0]].op.font.clean_name)
        if not sys_font:
            raise EditError("ما لقيت خط عربي مناسب في النظام")

        page = self.doc[pno]
        rot = page.rotation_matrix
        target_ws = [words[i] for i in valid_ids]
        target_rects = [w.rect * rot for w in target_ws]

        # Build tight per-line redaction rects so adjacent columns/lines are never clipped.
        line_clusters = []
        for r in target_rects:
            ymid = (r.y0 + r.y1) / 2.0
            placed = False
            for cl in line_clusters:
                if abs(cl["ymid"] - ymid) <= max(4.0, 0.45 * cl["h"]):
                    cl["rects"].append(r)
                    u = fitz.Rect(cl["rects"][0])
                    for rr in cl["rects"][1:]:
                        u |= rr
                    cl["ymid"] = (u.y0 + u.y1) / 2.0
                    cl["h"] = u.height
                    placed = True
                    break
            if not placed:
                line_clusters.append({"ymid": ymid, "h": max(r.height, 4.0), "rects": [r]})

        line_clusters.sort(key=lambda c: c["ymid"])
        box_rect = fitz.Rect(target_rects[0])
        for r in target_rects[1:]:
            box_rect |= r

        def_fs = round(sum(getattr(w.op, "eff_fs", w.op.fs) for w in target_ws) / len(target_ws), 2)
        fs = max(4.0, min(144.0, float(font_size if font_size is not None else def_fs)))
        if line_height is None:
            if len(line_clusters) >= 2:
                gaps = [line_clusters[k]["ymid"] - line_clusters[k - 1]["ymid"] for k in range(1, len(line_clusters))]
                lh = round(sum(gaps) / len(gaps), 2)
            else:
                lh = round(fs * 1.15, 2)
        else:
            lh = max(4.0, min(200.0, float(line_height)))
        wsp = float(word_spacing if word_spacing is not None else max(fs * 0.16, 1.5))
        is_rtl = bool(ARABIC.search(new_text) or any(ARABIC.search(w.text) for w in target_ws))

        dx, dy, dw = float(dx or 0.0), float(dy or 0.0), float(dw or 0.0)
        if align in ("right", "justify") and is_rtl:
            bx1 = box_rect.x1 + dx
            bx0 = box_rect.x0 + dx - dw
        else:
            bx0 = box_rect.x0 + dx
            bx1 = box_rect.x1 + dx + dw
        box_w = max(20.0, bx1 - bx0)

        prev_bytes = self.doc.tobytes(garbage=0, deflate=True)

        # Redact each original line tightly with transparent (default) or explicit fill.
        redact_fill = False if bg_fill == "transparent" else _parse_hex_color(bg_fill, default=(1.0, 1.0, 1.0))
        for cl in line_clusters:
            u = fitz.Rect(cl["rects"][0])
            for rr in cl["rects"][1:]:
                u |= rr
            tight = fitz.Rect(u.x0 + 0.3, u.y0 + 0.3, u.x1 - 0.3, u.y1 - 0.3)
            if tight.is_empty:
                tight = u
            page.add_redact_annot(tight, fill=redact_fill)
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)

        ttf = fitz.Font(fontfile=sys_font["path"])
        fname = f"PS_{sys_font['id']}"
        page.insert_font(fontname=fname, fontfile=sys_font["path"])
        rgb = _parse_hex_color(color, default=(0.0, 0.0, 0.0))

        lines_layout = self._layout_paragraph_lines(new_text, ttf, fs, box_w, wsp, is_rtl)
        top_u = fitz.Rect(line_clusters[0]["rects"][0])
        for rr in line_clusters[0]["rects"][1:]:
            top_u |= rr
        # Match original visual baseline of first line cleanly.
        start_y = (top_u.y1 - top_u.height * 0.22) + dy

        for li, (wlist, is_last_para_line) in enumerate(lines_layout):
            if not wlist:
                continue
            by = start_y + li * lh
            sum_w = sum(item[2] for item in wlist)
            gaps = len(wlist) - 1
            eff_gap = wsp
            eff_align = align
            if align == "justify":
                if not is_last_para_line and gaps > 0:
                    natural = (box_w - sum_w) / gaps
                    if -wsp * 0.5 <= natural <= max(fs * 1.4, wsp * 6.0):
                        eff_gap = natural
                    else:
                        eff_align = "right" if is_rtl else "left"
                else:
                    eff_align = "right" if is_rtl else "left"
            total_w = sum_w + gaps * eff_gap
            if is_rtl:
                if eff_align in ("right", "justify"):
                    cur_right = bx1
                elif eff_align == "center":
                    cur_right = bx0 + (box_w + total_w) / 2.0
                else:
                    cur_right = bx0 + total_w
                for _, vis, tw in wlist:
                    wx = cur_right - tw
                    page.insert_text((wx, by), vis, fontname=fname, fontsize=fs, color=rgb)
                    cur_right -= tw + eff_gap
            else:
                if eff_align in ("left", "justify"):
                    cur_left = bx0
                elif eff_align == "center":
                    cur_left = bx0 + (box_w - total_w) / 2.0
                else:
                    cur_left = bx1 - total_w
                for _, vis, tw in wlist:
                    page.insert_text((cur_left, by), vis, fontname=fname, fontsize=fs, color=rgb)
                    cur_left += tw + eff_gap

        self.bufs.clear()
        self.fonts.clear()
        self.cache.clear()
        self.learned_pages.clear()
        desc = f"تعديل فقرة ({len(lines_layout)} أسطر)"
        self.history.append({"kind": "doc", "before": prev_bytes, "after": self.doc.tobytes(garbage=0, deflate=True), "desc": desc, "pages": [pno]})
        self.redo_stack.clear()
        self._recompute_touched()
        overflow = (start_y + len(lines_layout) * lh) > (box_rect.y1 + dy + lh * 0.5)
        return {"ok": True, "lines": len(lines_layout), "overflow": overflow}

    def edit_native_group(
        self,
        pno,
        word_ids,
        text=None,
        orig_text=None,
        dx=0.0,
        dy=0.0,
        leading_delta=0.0,
        wgap_delta=0.0,
        align=None,
    ):
        """Edit spacing, X/Y offset, leading, or words on a grouped block while keeping the original PDF font."""
        if not 0 <= pno < len(self.doc):
            raise EditError("الصفحة غير موجودة")
        words = self.words(pno)
        valid_ids = sorted({int(i) for i in (word_ids or []) if 0 <= int(i) < len(words)})
        if not valid_ids:
            raise EditError("اختر سطر أو فقرة أولاً")

        page = self.doc[pno]
        rot = page.rotation_matrix
        target_set = set(valid_ids)
        # Cluster selected words into reading-order lines.
        selected_lines = []
        for wid in valid_ids:
            w = words[wid]
            r = w.rect * rot
            ymid = (r.y0 + r.y1) / 2.0
            efs = float(getattr(w.op, "eff_fs", w.op.fs) or r.height)
            placed = False
            for ln in selected_lines:
                if abs(ln["ymid"] - ymid) <= 0.45 * max(ln["efs"], efs):
                    ln["wids"].append(wid)
                    placed = True
                    break
            if not placed:
                selected_lines.append({"ymid": ymid, "efs": efs, "wids": [wid]})
        selected_lines.sort(key=lambda ln: ln["ymid"])
        for ln in selected_lines:
            is_rtl_ln = any(ARABIC.search(words[i].text) for i in ln["wids"])
            ln["is_rtl"] = is_rtl_ln
            ln["wids"].sort(key=lambda i: (words[i].rect * rot).x0, reverse=is_rtl_ln)

        dx, dy = float(dx or 0.0), float(dy or 0.0)
        leading_delta = float(leading_delta or 0.0)
        wgap_delta = float(wgap_delta or 0.0)

        new_lines = None
        if text is not None and orig_text is not None and text.strip() != orig_text.strip():
            new_lines = [s.strip() for s in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
            while len(new_lines) < len(selected_lines):
                new_lines.append("")

        # Collect all TextOps to mutate across stream patches
        op_items_map = {}
        patches_by_src = defaultdict(list)  # src -> [(start, end, replacement_bytes)]

        # 1. Per-line word edits + word-spacing delta + horizontal X shift / alignment
        for li, ln in enumerate(selected_lines):
            wids_ln = ln["wids"]
            is_rtl = ln["is_rtl"]
            rep_w = words[wids_ln[0]]
            line_ops = self._line_ops(pno, rep_w)
            for op in line_ops:
                if id(op) not in op_items_map:
                    op_items_map[id(op)] = [list(it) for it in op.items]
            for wid in wids_ln:
                for op, _, _ in words[wid].segs:
                    if id(op) not in op_items_map:
                        op_items_map[id(op)] = [list(it) for it in op.items]

            # Apply line word-level diff if line text changed
            line_changed = False
            if new_lines is not None:
                # If extra trailing lines were typed onto the last line, fold into last line.
                target_str = (
                    " ".join(new_lines[li:]) if (li == len(selected_lines) - 1 and len(new_lines) > len(selected_lines))
                    else new_lines[li]
                )
                old_toks = [words[i].text for i in wids_ln]
                new_toks = [t for t in target_str.split() if t]
                if old_toks != new_toks:
                    line_changed = True
                    sm = difflib.SequenceMatcher(None, old_toks, new_toks)
                    # Build replacement ranges for words on this line before mutating op_items_map
                    word_repls = {}  # wid -> new_word_text_or_None (None = delete)
                    append_tail = {}  # wid -> extra words string
                    for tag, i1, i2, j1, j2 in sm.get_opcodes():
                        if tag == "equal":
                            continue
                        if tag == "delete":
                            for k in range(i1, i2):
                                word_repls[wids_ln[k]] = None
                        elif tag == "replace":
                            repl_txt = " ".join(new_toks[j1:j2])
                            word_repls[wids_ln[i1]] = repl_txt
                            for k in range(i1 + 1, i2):
                                word_repls[wids_ln[k]] = None
                        elif tag == "insert":
                            ins_txt = " ".join(new_toks[j1:j2])
                            anchor_k = max(0, i1 - 1) if i1 > 0 else 0
                            if wids_ln[anchor_k] in word_repls and word_repls[wids_ln[anchor_k]]:
                                word_repls[wids_ln[anchor_k]] += " " + ins_txt
                            else:
                                append_tail[wids_ln[anchor_k]] = (
                                    (old_toks[anchor_k] + " " + ins_txt) if i1 > 0 else (ins_txt + " " + old_toks[0])
                                )
                    for wid_a, merged_txt in append_tail.items():
                        word_repls.setdefault(wid_a, merged_txt)

                    # Apply per-word edits sorted reverse within each op so indices stay valid!
                    seg_edits = []  # (seg_op, slo, shi, repl_items)
                    for wid_k, repl_val in word_repls.items():
                        wk = words[wid_k]
                        segs_lr = sorted(wk.segs, key=lambda s: min((it[3].x0 for it in s[0].items[s[1]:s[2] + 1] if it[0] == "g"), default=0.0))
                        anchor_op = segs_lr[0][0] if (segs_lr and segs_lr[0][0].font is wk.op.font) else wk.op
                        if repl_val is None:
                            new_it = []
                        else:
                            new_it, missing = self.encode(anchor_op.font, repl_val)
                            if missing:
                                self.ensure_all_learned()
                                new_it, missing = self.encode(anchor_op.font, repl_val)
                            if missing:
                                letters = "، ".join(dict.fromkeys(missing))
                                raise EditError(
                                    f"هذي الحروف مو موجودة في خط الملف: {letters}\n"
                                    "تقدر تغيّر الخط من القائمة عشان يقبل أي حرف جديد."
                                )
                        for seg_op, slo, shi in wk.segs:
                            sitems = op_items_map[id(seg_op)]
                            if repl_val is None and seg_op is anchor_op:
                                gidx = [ii for ii, it in enumerate(sitems) if it[0] == "g"]
                                left = [ii for ii in gidx if ii < slo]
                                right = [ii for ii in gidx if ii > shi]
                                if left and is_space(seg_op, sitems[left[-1]]):
                                    slo = left[-1]
                                elif right and is_space(seg_op, sitems[right[0]]):
                                    shi = right[0]
                            seg_edits.append((seg_op, slo, shi, new_it if seg_op is anchor_op else []))

                    # Sort reverse by segment start index per op
                    for seg_op, slo, shi, repl_it in sorted(seg_edits, key=lambda x: (id(x[0]), x[1]), reverse=True):
                        op_items_map[id(seg_op)][slo:shi + 1] = repl_it

            # Adjust inter-word space gaps across ops in this line when wgap_delta != 0
            if abs(wgap_delta) > 0.01:
                for op in line_ops:
                    items = op_items_map[id(op)]
                    scale = _op_scale_pts(op)
                    if scale <= 0:
                        continue
                    ink = [ii for ii, it in enumerate(items) if it[0] == "g" and not is_space(op, it)]
                    if not ink:
                        continue
                    lo_i, hi_i = ink[0], ink[-1]
                    locs = []
                    for ii in range(lo_i + 1, hi_i):
                        it = items[ii]
                        if is_space(op, it):
                            locs.append((ii, True))
                        elif it[0] == "k" and -it[1] > max(200.0, 0.45 * _font_space_width(op.font)):
                            prev_g = items[ii - 1][0] == "g" and not is_space(op, items[ii - 1])
                            next_g = ii + 1 < len(items) and items[ii + 1][0] == "g" and not is_space(op, items[ii + 1])
                            if prev_g and next_g:
                                locs.append((ii, False))
                    du = -wgap_delta / scale
                    for ii, is_gl in reversed(locs):
                        if is_gl:
                            items.insert(ii + 1, ["k", du])
                        else:
                            items[ii][1] += du

            # Maintain alignment across line_ops when line width changed (`justify`/`right`/`left` align)
            if line_changed or abs(wgap_delta) > 0.01:
                eff_align_rtl = (align in ("right", "justify")) if align in ("right", "left", "justify") else is_rtl
                self._align_line_ops(line_ops, op_items_map, is_rtl=eff_align_rtl)

            # Horizontal X offset across the whole group line
            if abs(dx) > 0.01:
                for op in line_ops:
                    if getattr(op, "owns_pos", True):
                        scale = _op_scale_pts(op)
                        if scale > 0:
                            op_items_map[id(op)].insert(0, ["k", -dx / scale])

            # Vertical Y + per-line leading shift
            v_shift = dy + li * leading_delta
            if abs(v_shift) > 0.01:
                ln_ops_seen = set()
                for op in line_ops:
                    pc = getattr(op, "pos_cmd", None)
                    if not pc or (id(op.src), pc[2], pc[3]) in ln_ops_seen:
                        continue
                    ln_ops_seen.add((id(op.src), pc[2], pc[3]))
                    mat = getattr(op, "user_to_page", None)
                    if mat is None:
                        continue
                    lin = fitz.Matrix(mat.a, mat.b, mat.c, mat.d, 0, 0)
                    try:
                        inv = ~lin
                    except Exception:
                        continue
                    vec = fitz.Point(0, v_shift) * inv
                    cmd, args, ps, pe = pc
                    if cmd == "Tm" and len(args) == 6:
                        new_args = list(args)
                        new_args[4] += vec.x
                        new_args[5] += vec.y
                        repl_b = (" ".join(num(v) for v in new_args) + " Tm").encode()
                        patches_by_src[op.src].append((ps, pe, repl_b))
                    elif cmd in ("Td", "TD") and len(args) == 2:
                        repl_b = (f"{num(args[0] + vec.x)} {num(args[1] + vec.y)} {cmd}").encode()
                        patches_by_src[op.src].append((ps, pe, repl_b))
                    elif cmd == "BT":
                        repl_b = (f"BT 1 0 0 1 {num(vec.x)} {num(vec.y)} Tm").encode()
                        patches_by_src[op.src].append((ps, pe, repl_b))

        # Collect item mutations into patches_by_src cleanly
        for op in self.ops(pno):
            if id(op) in op_items_map and op_items_map[id(op)] != op.items:
                patches_by_src[op.src].append((op.start, op.end, serialize(op, op_items_map[id(op)])))

        if not patches_by_src:
            return {"ok": True, "lines": len(selected_lines), "note": "ما تغيّر شي"}

        snapshot = []
        affected_pages = {pno}
        for src, plist in patches_by_src.items():
            old_buf = self.buf(src)
            snapshot.append((src, old_buf))
            affected_pages.update(p - 1 for p in self._source_shared_pages(src))
            buf_new = old_buf
            # Deduplicate identical byte ranges before reverse splicing
            uniq = {(s, e): rep for s, e, rep in plist}
            for (ps, pe), rep in sorted(uniq.items(), key=lambda kv: kv[0][0], reverse=True):
                buf_new = buf_new[:ps] + b" " + rep + b" " + buf_new[pe:]
            self._write(src, buf_new)

        desc = f"تعديل فقرة ({len(selected_lines)} أسطر بالخط الأصلي)"
        self.history.append({"kind": "stream", "writes": snapshot, "desc": desc, "pages": sorted(affected_pages)})
        self.redo_stack.clear()
        self._recompute_touched()
        return {"ok": True, "lines": len(selected_lines), "note": "انعدّلت الفقرة بنفس الخط الأصلي"}

    def _apply_step(self, step, forward=True):
        if step["kind"] == "stream":
            if forward:
                # Re-read target bytes stored during redo, or apply writes
                for src, new_buf in step["redoes"]:
                    self._write(src, new_buf)
            else:
                redoes = []
                for src, old_buf in step["writes"]:
                    redoes.append((src, self.buf(src)))
                    self._write(src, old_buf)
                step["redoes"] = redoes
        else:
            blob = step["after"] if forward else step["before"]
            self.doc = fitz.open("pdf", blob)
            self.bufs.clear()
            self.fonts.clear()
            self.cache.clear()
            self.learned_pages.clear()

    def undo(self):
        if not self.history:
            raise EditError("ما فيه شي أتراجع عنه")
        step = self.history.pop()
        self._apply_step(step, forward=False)
        self.redo_stack.append(step)
        self._recompute_touched()
        return step["pages"][0] if step.get("pages") else 0

    def redo(self):
        if not self.redo_stack:
            raise EditError("ما فيه شي أعيده")
        step = self.redo_stack.pop()
        self._apply_step(step, forward=True)
        self.history.append(step)
        self._recompute_touched()
        return step["pages"][0] if step.get("pages") else 0

    # -- page & search tools
    def search(self, query, pno=None):
        nq = _normalize_search(query)
        if not nq:
            return []
        tokens = nq.split()
        pages = [pno] if pno is not None else range(len(self.doc))
        hits = []
        for p in pages:
            ws = self.words(p)
            norm_words = [_normalize_search(w.text) for w in ws]
            if len(tokens) == 1:
                for i, nw in enumerate(norm_words):
                    if tokens[0] in nw:
                        hits.append({"page": p, "id": i, "text": ws[i].text})
            else:
                for i in range(len(norm_words) - len(tokens) + 1):
                    if all(tokens[k] in norm_words[i + k] for k in range(len(tokens))):
                        hits.append({"page": p, "id": i, "text": " ".join(ws[i + k].text for k in range(len(tokens)))})
        return hits

    def rotate_page(self, pno, delta=90):
        if not 0 <= pno < len(self.doc):
            raise EditError("الصفحة غير موجودة")
        prev_bytes = self.doc.tobytes(garbage=0, deflate=True)
        page = self.doc[pno]
        page.set_rotation((page.rotation + delta) % 360)
        self.bufs.clear()
        self.cache.clear()
        self.history.append({
            "kind": "doc",
            "before": prev_bytes,
            "after": self.doc.tobytes(garbage=0, deflate=True),
            "desc": f"تدوير صفحة {pno + 1}",
            "pages": [pno],
        })
        self.redo_stack.clear()
        self._recompute_touched()

    def delete_page(self, pno):
        if len(self.doc) <= 1:
            raise EditError("ما تقدر تحذف الصفحة الوحيدة في الملف")
        if not 0 <= pno < len(self.doc):
            raise EditError("الصفحة غير موجودة")
        prev_bytes = self.doc.tobytes(garbage=0, deflate=True)
        self.doc.delete_page(pno)
        self.bufs.clear()
        self.fonts.clear()
        self.cache.clear()
        self.learned_pages.clear()
        self.history.append({
            "kind": "doc",
            "before": prev_bytes,
            "after": self.doc.tobytes(garbage=0, deflate=True),
            "desc": f"حذف صفحة {pno + 1}",
            "pages": [min(pno, len(self.doc) - 1)],
        })
        self.redo_stack.clear()
        self._recompute_touched()

    # -- output
    def render(self, pno, original=False, zoom=1.0):
        page = (self.orig if original else self.doc)[pno]
        if original and pno >= len(self.orig):
            page = self.doc[pno]
        target = min(3600, max(2000, int(2000 * max(1.0, float(zoom)))))
        s = max(0.5, min(4.0, target / max(page.rect.width, 1)))
        return page.get_pixmap(matrix=fitz.Matrix(s, s)).tobytes("png")

    def _group_lines_and_paragraphs(self, pno, words_obj, words_out, rot, pr):
        """Group words on `pno` into visual column lines and multi-line paragraphs."""
        if not words_obj:
            return [], []
        # Step 1: visual baseline bucketing + horizontal column gutter splitting
        raw_rows = []
        for idx, w in enumerate(words_obj):
            r = w.rect * rot
            ymid = (r.y0 + r.y1) / 2.0
            efs = float(getattr(w.op, "eff_fs", w.op.fs) or r.height)
            placed = False
            for row in raw_rows:
                if abs(row["ymid"] - ymid) <= 0.45 * max(row["efs"], efs):
                    row["items"].append((idx, w, r, efs))
                    placed = True
                    break
            if not placed:
                raw_rows.append({"ymid": ymid, "efs": efs, "items": [(idx, w, r, efs)]})

        lines = []
        for row in sorted(raw_rows, key=lambda rw: rw["ymid"]):
            items = sorted(row["items"], key=lambda it: it[2].x0)
            chunks = [[items[0]]]
            for it in items[1:]:
                prev = chunks[-1][-1]
                gap = it[2].x0 - prev[2].x1
                gutter = max(0.75 * max(prev[3], it[3]), 9.0)
                if gap > gutter:
                    chunks.append([it])
                else:
                    chunks[-1].append(it)
            for ch in chunks:
                is_rtl = any(ARABIC.search(it[1].text) for it in ch)
                ordered = list(reversed(ch)) if is_rtl else ch
                u = fitz.Rect(ch[0][2])
                for it in ch[1:]:
                    u |= it[2]
                avg_fs = round(sum(it[3] for it in ch) / len(ch), 1)
                font_counts = Counter(words_out[it[0]]["font_idx"] for it in ch)
                dom_font = font_counts.most_common(1)[0][0]
                gaps = [ch[k][2].x0 - ch[k - 1][2].x1 for k in range(1, len(ch)) if ch[k][2].x0 > ch[k - 1][2].x1]
                wgap = round(sorted(gaps)[len(gaps) // 2], 2) if gaps else round(avg_fs * 0.16, 2)
                lines.append({
                    "id": len(lines),
                    "word_ids": [it[0] for it in ordered],
                    "text": " ".join(it[1].text for it in ordered),
                    "box": [(u.x0 - pr.x0) / pr.width, (u.y0 - pr.y0) / pr.height, (u.x1 - pr.x0) / pr.width, (u.y1 - pr.y0) / pr.height],
                    "rect_pts": [round(u.x0, 2), round(u.y0, 2), round(u.x1, 2), round(u.y1, 2)],
                    "ymid": round((u.y0 + u.y1) / 2.0, 2),
                    "baseline": round(u.y1 - u.height * 0.22, 2),
                    "fs": avg_fs,
                    "word_gap": wgap,
                    "font_idx": dom_font,
                    "is_rtl": is_rtl,
                })

        # Step 2: group contiguous same-column lines top-to-bottom into paragraphs
        used = [False] * len(lines)
        paragraphs = []
        # Process column-wise top-to-bottom: pick top-most unused line, greedily extend downward
        order = sorted(range(len(lines)), key=lambda i: (lines[i]["rect_pts"][1], -lines[i]["rect_pts"][2]))
        for start_i in order:
            if used[start_i]:
                continue
            used[start_i] = True
            grp = [lines[start_i]]
            col_w = grp[0]["rect_pts"][2] - grp[0]["rect_pts"][0]
            while True:
                prev = grp[-1]
                px0, py0, px1, py1 = prev["rect_pts"]
                pw = px1 - px0
                col_w = max(col_w, pw)
                # Stop paragraph if `prev` clearly ends early (short line / terminal punctuation).
                ptxt = prev["text"].rstrip()
                ends_punct = bool(ptxt) and ptxt[-1] in ".!؟:»)\""
                if pw < 0.72 * col_w or (pw < 0.88 * col_w and (ends_punct or len(grp) >= 2)):
                    break
                best_j = None
                best_dy = 1e9
                for j, cand in enumerate(lines):
                    if used[j] or cand["is_rtl"] != prev["is_rtl"]:
                        continue
                    cx0, cy0, cx1, cy1 = cand["rect_pts"]
                    dy = cand["baseline"] - prev["baseline"]
                    max_fs = max(prev["fs"], cand["fs"], 1.0)
                    min_fs = max(min(prev["fs"], cand["fs"]), 1.0)
                    if not (0.60 * min_fs <= dy <= 1.75 * max_fs):
                        continue
                    if abs(prev["fs"] - cand["fs"]) > max(1.8, 0.22 * min_fs):
                        continue
                    # Column alignment check: shared X overlap OR matching column edge margin.
                    ov = min(px1, cx1) - max(px0, cx0)
                    cw = cx1 - cx0
                    edge_match = abs(px1 - cx1) <= 1.5 * max_fs if prev["is_rtl"] else abs(px0 - cx0) <= 1.5 * max_fs
                    if ov < 0.35 * min(pw, cw) and not edge_match:
                        continue
                    # Ensure same weight tier (avoid swallowing subheadings into body text)
                    prev_bold = any(k in words_obj[prev["word_ids"][0]].op.font.clean_name.lower() for k in ("bold", "black", "heavy", "75"))
                    cand_bold = any(k in words_obj[cand["word_ids"][0]].op.font.clean_name.lower() for k in ("bold", "black", "heavy", "75"))
                    if prev_bold != cand_bold:
                        continue
                    if dy < best_dy:
                        best_dy = dy
                        best_j = j
                if best_j is None:
                    break
                used[best_j] = True
                grp.append(lines[best_j])

            u = fitz.Rect(*grp[0]["rect_pts"])
            all_wids = []
            for ln in grp:
                u |= fitz.Rect(*ln["rect_pts"])
                all_wids.extend(ln["word_ids"])
            gaps_y = [grp[k]["baseline"] - grp[k - 1]["baseline"] for k in range(1, len(grp))]
            leading = round(sorted(gaps_y)[len(gaps_y) // 2], 1) if gaps_y else round(grp[0]["fs"] * 1.15, 1)
            wgaps = [ln["word_gap"] for ln in grp]
            wgap = round(sorted(wgaps)[len(wgaps) // 2], 2) if wgaps else 2.2
            is_rtl = grp[0]["is_rtl"]
            align = "justify" if len(grp) >= 2 else ("right" if is_rtl else "left")
            paragraphs.append({
                "id": len(paragraphs),
                "line_ids": [ln["id"] for ln in grp],
                "word_ids": all_wids,
                "text": " ".join(ln["text"] for ln in grp),
                "box": [(u.x0 - pr.x0) / pr.width, (u.y0 - pr.y0) / pr.height, (u.x1 - pr.x0) / pr.width, (u.y1 - pr.y0) / pr.height],
                "rect_pts": [round(u.x0, 2), round(u.y0, 2), round(u.x1, 2), round(u.y1, 2)],
                "fs": grp[0]["fs"],
                "leading": leading,
                "word_gap": wgap,
                "align": align,
                "font_idx": grp[0]["font_idx"],
                "is_rtl": is_rtl,
                "color": "#000000",
            })
        return lines, paragraphs

    def page_info(self, pno):
        page = self.doc[pno]
        rot, pr = page.rotation_matrix, page.rect
        font_list = []
        font_index_by_xref = {}
        # Seed page fonts from get_fonts() too (captures unreadable/Type3 fonts as well as active ones).
        for gf in page.get_fonts(full=True):
            fx = gf[0]
            if fx not in font_index_by_xref:
                fobj = self.font(fx)
                font_index_by_xref[fx] = len(font_list)
                font_list.append({
                    "name": fobj.clean_name,
                    "raw": fobj.name,
                    "type": fobj.subtype or gf[2],
                    "encoding": fobj.encoding or gf[5],
                    "embedded": fobj.embedded,
                    "editable": fobj.ok,
                    "why": fobj.why,
                    "sys_match": match_system_font(fobj.clean_name),
                    "count": 0,
                })
        words_obj = self.words(pno)
        out = []
        for i, w in enumerate(words_obj):
            r = w.rect * rot
            fx = w.op.font.xref
            if fx not in font_index_by_xref:
                fobj = w.op.font
                font_index_by_xref[fx] = len(font_list)
                font_list.append({
                    "name": fobj.clean_name,
                    "raw": fobj.name,
                    "type": fobj.subtype,
                    "encoding": fobj.encoding,
                    "embedded": fobj.embedded,
                    "editable": fobj.ok,
                    "why": fobj.why,
                    "sys_match": match_system_font(fobj.clean_name),
                    "count": 0,
                })
            fidx = font_index_by_xref[fx]
            font_list[fidx]["count"] += 1
            out.append({
                "id": i,
                "text": w.text,
                "font_idx": fidx,
                "fs": round(getattr(w.op, "eff_fs", w.op.fs), 1),
                "box": [
                    (r.x0 - pr.x0) / pr.width,
                    (r.y0 - pr.y0) / pr.height,
                    (r.x1 - pr.x0) / pr.width,
                    (r.y1 - pr.y0) / pr.height,
                ],
            })
        lines, paragraphs = self._group_lines_and_paragraphs(pno, words_obj, out, rot, pr)
        line_of_word = {}
        para_of_word = {}
        for ln in lines:
            for wid in ln["word_ids"]:
                line_of_word[wid] = ln["id"]
        for pa in paragraphs:
            for wid in pa["word_ids"]:
                para_of_word[wid] = pa["id"]
        for wdict in out:
            wdict["line_id"] = line_of_word.get(wdict["id"], -1)
            wdict["para_id"] = para_of_word.get(wdict["id"], -1)
        sys_fonts = [{"id": f["id"], "name": f["name"], "bold": f["bold"]} for f in list_system_fonts()]
        return {
            "pages": len(self.doc),
            "page_w": round(pr.width, 2),
            "page_h": round(pr.height, 2),
            "words": out,
            "lines": lines,
            "paragraphs": paragraphs,
            "fonts": font_list,
            "sys_fonts": sys_fonts,
            "name": self.name,
            "log": [{"desc": h["desc"], "page": h["pages"][0] if h.get("pages") else 0} for h in self.history],
            "can_redo": len(self.redo_stack) > 0,
            "ratio": pr.height / pr.width,
        }

    def problems(self):
        """Things that would make a strict viewer (phones) drop text."""
        issues = []
        stream_srcs = {
            src
            for h in self.history
            if h["kind"] == "stream"
            for src, _ in h["writes"]
        }
        for src in stream_srcs:
            data, i = self.buf(src), 0
            while (t := token(data, i)):
                tok, _, i = t
                if isinstance(tok, Kw) and NUMLIKE.match(tok):
                    issues.append(f"رقم غير صالح: {tok}")
        for p in sorted(self.touched):
            if p >= len(self.doc):
                continue
            fitz.TOOLS.reset_mupdf_warnings()
            before = ""
            if p < len(self.orig):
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
