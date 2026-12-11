"""Automated tests covering Arabic shaping, word detection, spacing, CropBox, and API endpoints."""
import io
import json
import os
import re
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import pymupdf as fitz

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as pdf_app
import engine


ARIAL = r"C:\Windows\Fonts\arial.ttf"


def _make_base_tounicode_arabic_pdf():
    """Create a realistic Arabic PDF whose ToUnicode maps contextual glyphs to base Unicode (e.g. U+0645)."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    page.insert_font(fontname="ar", fontfile=ARIAL)

    # Line 1: many initial/medial م (من مع محمد محمود) + end-of-word م next to digit and period!
    lines = [
        ("من مع محمد محمود اليوم. 2026م", 320, 80),
        ("قال الوزير كلام مهم في الاجتماع اليوم", 520, 140),
    ]
    for txt, x_right, y in lines:
        vis = "".join(g for g, _ in engine.visual_order(engine.shape(txt), lambda u: u[1]))
        f = fitz.Font(fontfile=ARIAL)
        w = f.text_length(vis, fontsize=16)
        page.insert_text((x_right - w, y), vis, fontname="ar", fontsize=16)

    data = doc.tobytes()
    # Rewrite font ToUnicode CMap so presentation forms (0xFE70..0xFEFC) map back to base Arabic letters,
    # mimicking InDesign/HarfBuzz newspaper PDFs where isolated/final/initial/medial م all share U+0645.
    d2 = fitz.open("pdf", data)
    for f in d2[0].get_fonts(full=True):
        xref = f[0]
        typ, val = d2.xref_get_key(xref, "ToUnicode")
        if typ == "xref":
            tu_xref = int(val.split()[0])
            raw = d2.xref_stream(tu_xref)
            cmap = engine.parse_cmap(raw)
            lines_cmap = [
                b"/CIDInit /ProcSet findresource begin",
                b"12 dict begin",
                b"begincmap",
                b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
                b"/CMapName /Adobe-Identity-UCS def",
                b"/CMapType 2 def",
                b"1 begincodespacerange",
                b"<0000> <FFFF>",
                b"endcodespacerange",
            ]
            items = sorted(cmap.items())
            for i in range(0, len(items), 100):
                chunk = items[i:i + 100]
                lines_cmap.append(f"{len(chunk)} beginbfchar".encode())
                for cid, u in chunk:
                    import unicodedata
                    base = unicodedata.normalize("NFKC", u)
                    hx = base.encode("utf-16-be").hex().upper()
                    lines_cmap.append(f"<{cid:04X}> <{hx}>".encode())
                lines_cmap.append(b"endbfchar")
            lines_cmap += [b"endcmap", b"CMapName currentdict /CMap defineresource pop", b"end", b"end"]
            d2.update_stream(tu_xref, b"\n".join(lines_cmap))
    return d2.tobytes()


class EngineTests(unittest.TestCase):
    def test_mim_end_of_word_uses_final_or_isolated_never_initial(self):
        pdf_bytes = _make_base_tounicode_arabic_pdf()
        ed = engine.Editor(pdf_bytes)
        ws = ed.words(0)
        wid = next(i for i, w in enumerate(ws) if w.text == "مهم")
        # Check what codes the font learned for isolated vs initial م
        f = ws[wid].op.font
        init_codes = set(f.learned.get("\ufee3", {}).keys())
        isol_codes = set(f.learned.get("\ufee1", {}).keys())
        final_codes = set(f.learned.get("\ufee2", {}).keys())
        self.assertTrue(isol_codes, f"isolated م should be learned from اليوم./2026م, learned={dict(f.learned)}")
        self.assertTrue(final_codes, "final ـم should be learned")
        self.assertTrue(init_codes.isdisjoint(isol_codes), "initial and isolated م codes must be distinct")

        # Replace 'مهم' -> 'كلام' (ends with isolated م after ا)
        ed.edit(0, wid, "كلام", mode="close")
        # In visual order inside the stream, 'كلام' puts isolated م leftmost: verify first glyph of new op is isolated!
        ws_after = ed.words(0)
        new_w = next(w for w in ws_after if w.text == "كلام")
        first_glyph_code = next(it[1] for it in new_w.op.items[new_w.lo:new_w.hi + 1] if it[0] == "g")
        self.assertIn(first_glyph_code, isol_codes)
        self.assertNotIn(first_glyph_code, init_codes)
        self.assertEqual(ed.problems(), [])

    def test_never_falls_back_isolated_mim_to_initial_code(self):
        f = engine.Font.__new__(engine.Font)
        f.doc = None
        f.xref = 0
        f.ok, f.why, f.nbytes, f.widths, f.dw, f.tu = True, "", 2, {}, 1000, {}
        f.rev = __import__("collections").defaultdict(__import__("collections").Counter)
        f.learned = __import__("collections").defaultdict(__import__("collections").Counter)
        f.used = set()
        f._gsub_checked, f._gsub_map = True, {}
        # Simulate font where initial مـ (0x10) and medial ـمـ (0x11) map to base 'م',
        # and isolated ﻡ was NEVER learned.
        f.rev["م"][0x10] = 20
        f.rev["م"][0x11] = 10
        f.learned["\ufee3"][0x10] = 20
        f.learned["\ufee4"][0x11] = 10
        # Must return None rather than silently returning 0x10 (initial مـ without tail)!
        self.assertIsNone(f.code_for("\ufee1", "م"))

    def test_lam_alef_with_diacritic_and_numeric_bidi(self):
        sh = engine.shape("لَا")
        self.assertEqual(len(sh), 2)
        self.assertEqual(sh[0][0], "\ufefb")  # ﻷ/ﻻ isolated lam-alef
        text = "نسبة 12.5% بتاريخ 2026/12/11 هنا"
        vis = "".join(g for g, _ in engine.visual_order(engine.shape(text), lambda u: u[1]))
        self.assertIn("12.5%", vis)
        self.assertIn("2026/12/11", vis)

    def test_intra_word_kern_and_multi_op_word_merging(self):
        doc = fitz.open()
        page = doc.new_page(width=500, height=300)
        # Write 'hello' split across two adjacent Tj calls (he + llo) and 'world' with -265 intra-word kern
        # where original engine (>250) wrongly split 'world' into 'wo' + 'rld'.
        stream = b"BT /F1 14 Tf 1 0 0 1 100 200 Tm (he)Tj (llo)Tj 1 0 0 1 100 160 Tm [(wo) -265 (rld)]TJ ET"
        cx = doc.get_new_xref()
        doc.update_object(cx, "<<>>")
        doc.update_stream(cx, stream)
        px = page.xref
        doc.xref_set_key(px, "Contents", f"{cx} 0 R")
        fx = doc.get_new_xref()
        # Type1 font with space width = 500 (at index 32) and 500 widths for ASCII
        widths = " ".join(["500"] * 96)
        doc.update_object(fx, f"<</Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 32 /LastChar 127 /Widths [{widths}]>>")
        doc.xref_set_key(px, "Resources", f"<</Font <</F1 {fx} 0 R>>>>")

        ed = engine.Editor(doc.tobytes())
        texts = [w.text for w in ed.words(0)]
        self.assertEqual(texts, ["hello", "world"])
        ed.edit(0, 0, "hero", mode="close")
        self.assertEqual([w.text for w in ed.words(0)], ["hero", "world"])

    def test_arabic_split_word_and_delete_spacing(self):
        # Verify Arabic newspaper lines: word split across two adjacent Tj ops merges cleanly,
        # and deleting a word in RTL keeps flush-right margin without huge gaps.
        doc = fitz.open()
        page = doc.new_page(width=600, height=300)
        page.insert_font(fontname="ar", fontfile=ARIAL)
        f = fitz.Font(fontfile=ARIAL)
        vis_line = "".join(g for g, _ in engine.visual_order(engine.shape("قال الوزير كلام مهم اليوم"), lambda u: u[1]))
        page.insert_text((500 - f.text_length(vis_line, fontsize=16), 100), vis_line, fontname="ar", fontsize=16)

        ed = engine.Editor(doc.tobytes())
        ws = ed.words(0)
        right_before = max(w.rect.x1 for w in ws)
        wid = next(i for i, w in enumerate(ws) if w.text == "كلام")
        ed.edit(0, wid, None, mode="close")
        ws_after = ed.words(0)
        self.assertNotIn("كلام", [w.text for w in ws_after])
        right_after = max(w.rect.x1 for w in ws_after)
        self.assertAlmostEqual(right_before, right_after, delta=0.5)
        # Adjacent remaining words 'مهم' and 'الوزير' must have normal ~1x space gap, not a deleted-word canyon!
        r_mhm = next(w.rect for w in ws_after if w.text == "مهم")
        r_wzr = next(w.rect for w in ws_after if w.text == "الوزير")
        self.assertLess(r_wzr.x0 - r_mhm.x1, 12.0)

    def test_delete_word_close_and_spread_spacing_and_column_gutter(self):
        doc = fitz.open()
        page = doc.new_page(width=600, height=300)
        cx = doc.get_new_xref()
        doc.update_object(cx, "<<>>")
        # Two columns on same y=200 separated by large gutter, and short line on y=150
        stream = (
            b"BT /F1 12 Tf "
            b"1 0 0 1 50 200 Tm [(one) 0 ( ) 0 (two) 0 ( ) 0 (three) 0 ( ) 0 (four)]TJ "
            b"1 0 0 1 350 200 Tm [(col2a) 0 ( ) 0 (col2b)]TJ "
            b"1 0 0 1 50 150 Tm [(alpha) 0 ( ) 0 (beta)]TJ "
            b"ET"
        )
        doc.update_stream(cx, stream)
        fx = doc.get_new_xref()
        widths = " ".join(["500"] * 96)
        doc.update_object(fx, f"<</Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 32 /LastChar 127 /Widths [{widths}]>>")
        doc.xref_set_key(page.xref, "Resources", f"<</Font <</F1 {fx} 0 R>>>>")
        doc.xref_set_key(page.xref, "Contents", f"{cx} 0 R")

        ed = engine.Editor(doc.tobytes())
        ws = ed.words(0)
        col2_x_before = next(w.rect.x0 for w in ws if w.text == "col2a")

        # Delete 'two' with close mode: 'three' pulls right next to 'one', col2 untouched
        two_id = next(i for i, w in enumerate(ws) if w.text == "two")
        ed.edit(0, two_id, None, mode="close")
        ws_after = ed.words(0)
        col2_x_after = next(w.rect.x0 for w in ws_after if w.text == "col2a")
        self.assertAlmostEqual(col2_x_before, col2_x_after, places=2)
        one_r = next(w.rect for w in ws_after if w.text == "one")
        three_r = next(w.rect for w in ws_after if w.text == "three")
        # Normal single space width (~3.3pt at 12pt Helvetica), NOT a huge 25pt hole!
        self.assertLess(three_r.x0 - one_r.x1, 8.0)

        # Undo + redo
        ed.undo()
        self.assertEqual(ed.touched, set())
        ed.redo()
        self.assertIn(0, ed.touched)

    def test_cropbox_offset_normalized_boxes(self):
        doc = fitz.open()
        page = doc.new_page(width=600, height=800)
        page.insert_text((100, 100), "hello", fontsize=16)
        page.set_cropbox(fitz.Rect(50, 50, 550, 750))
        ed = engine.Editor(doc.tobytes())
        info = ed.page_info(0)
        bx0, by0, bx1, by1 = info["words"][0]["box"]
        # Word at x=100 inside CropBox [50..550] (width 500) -> normalized x0 should be ~0.10, NOT 0.20!
        self.assertAlmostEqual(bx0, 0.10, delta=0.03)
        self.assertTrue(0.0 <= by0 < by1 <= 1.0)

    def test_all_arabic_tashkeel_and_cluster_order(self):
        # 1. Presentation harakat and Shadda ligatures normalize without fake NFKC spaces
        self.assertEqual(engine._normalize_arabic("\ufc60"), "\u0651\u064e")
        self.assertEqual(engine._normalize_arabic("\ufe76"), "\u064e")
        self.assertEqual(engine._normalize_arabic("\ufd3c"), "\u0627\u064b")

        # 2. HarfBuzz/InDesign visual [base, mark] order restores exact [base, mark] logical text
        hb_visual = ["ﺪ", "ﻤ", "ّ", "َ", "ﺤ", "َ", "ﻣ", "ُ"]  # [m, u], [h, a], [m, shadda, a], [d] in RTL
        self.assertEqual("".join(engine.to_logical(hb_visual)), "ﻣُﺤَﻤ\u0651\u064eﺪ")

        # 3. Full PDF round-trip with all tashkeel marks in Arial Type0 PDF
        sample = "مُحَمَّدْ كِتَابًا عِلْمٌ قَلَمٍ لاَ يَأْكُلُ"
        doc = fitz.open()
        page = doc.new_page(width=600, height=300)
        page.insert_font(fontname="ar", fontfile=ARIAL)
        vis = "".join(g for g, _ in engine.visual_order(engine.shape(sample), lambda u: u[1]))
        f = fitz.Font(fontfile=ARIAL)
        page.insert_text((500 - f.text_length(vis, fontsize=16), 100), vis, fontname="ar", fontsize=16)

        ed = engine.Editor(doc.tobytes())
        ws = ed.words(0)
        texts = [w.text for w in ws]
        self.assertIn("مُحَمَّدْ", texts)
        self.assertIn("كِتَابًا", texts)
        self.assertIn("عِلْمٌ", texts)
        self.assertIn("قَلَمٍ", texts)
        self.assertIn("لاَ", texts)
        wid = next(i for i, w in enumerate(ws) if w.text == "قَلَمٍ")
        # Edit using different tashkeel present in font (e.g. كِتَابٌ or عِلْمٍ)
        ed.edit(0, wid, "عِلْمٍ", mode="close")
        self.assertIn("عِلْمٍ", [w.text for w in ed.words(0)])
        self.assertEqual(ed.problems(), [])

    def test_search_fallback_rotate_delete_page_and_http_api(self):
        doc = fitz.open()
        for i in range(2):
            p = doc.new_page(width=500, height=300)
            p.insert_font(fontname="ar", fontfile=ARIAL)
            txt = f"الصفحة {i + 1}"
            vis = "".join(g for g, _ in engine.visual_order(engine.shape(txt), lambda u: u[1]))
            p.insert_text((200, 100), vis, fontname="ar", fontsize=16)

        ed = engine.Editor(doc.tobytes())
        info = ed.page_info(0)
        self.assertTrue(info["fonts"])
        f0 = info["fonts"][info["words"][0]["font_idx"]]
        self.assertIn("Arial", f0["name"])
        self.assertEqual(f0["type"], "Type0")
        self.assertTrue(f0["embedded"])
        self.assertEqual(info["words"][0]["fs"], 16.0)
        hits = ed.search("الصفحه")  # normalized ة -> ه
        self.assertEqual(len(hits), 2)
        ed.rotate_page(0, 90)
        self.assertEqual(ed.doc[0].rotation, 90)
        ed.delete_page(1)
        self.assertEqual(len(ed.doc), 1)
        ed.undo()
        self.assertEqual(len(ed.doc), 2)
        note = ed.replace_with_fallback(0, 0, "جريدة")
        self.assertIn("بديل", note)
        self.assertEqual(ed.problems(), [])

        # Headless HTTP API smoke test
        pdf_app.open_bytes(doc.tobytes(), "t.pdf", None)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), pdf_app.Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            with urlopen(f"http://127.0.0.1:{port}/search?q=%D8%A7%D9%84%D8%B5%D9%81%D8%AD%D9%87") as r:
                res = json.loads(r.read())
                self.assertEqual(len(res["hits"]), 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_axt_type1_fffd_actualtext_and_tm_scale(self):
        # Synthetic AXt Type1 font with broken ToUnicode (<FFFD>), truncated 0xC8 ligature, ActualText & Tm scaling
        doc = fitz.open()
        page = doc.new_page(width=600, height=300)
        tu_cmap = "\n".join([
            "/CIDInit /ProcSet findresource begin 12 dict begin begincmap",
            "/CMapName /Adobe-Identity-UCS def /CMapType 2 def",
            "1 begincodespacerange <0000> <FFFF> endcodespacerange",
            "12 beginbfchar",
            "<20> <0020>",
            "<47> <FFFD>",
            "<4F> <062F>",
            "<60> <FFFD>",
            "<62> <0642>",
            "<B0> <0634>",
            "<C8> <0631>",
            "<E0> <062A>",
            "<E4> <062A>",
            "<FC> <FFFD>",
            "<FF> <0644062E>",
            "<48> <0628>",
            "endbfchar",
            "endcmap CMapName currentdict /CMap defineresource pop end end",
        ]).encode("ascii")
        tu_xref = doc.get_new_xref()
        doc.update_object(tu_xref, "<<>>")
        doc.update_stream(tu_xref, tu_cmap)

        widths = [500] * 256
        font_xref = doc.get_new_xref()
        w_str = " ".join(str(x) for x in widths)
        doc.update_object(
            font_xref,
            f"<< /Type /Font /Subtype /Type1 /BaseFont /AAAAAA+AXtManalBold /Encoding /WinAnsiEncoding "
            f"/FirstChar 0 /LastChar 255 /Widths [{w_str}] /ToUnicode {tu_xref} 0 R >>",
        )
        p_xref = page.xref
        doc.xref_set_key(p_xref, "Resources", f"<< /Font << /T1_3 {font_xref} 0 R >> >>")

        # Content stream at Tf=1 with Tm=13: الخبرات, أ (via ActualText), اقتصد
        stream = (
            b"BT /T1_3 1 Tf 13 0 0 13 100 200 Tm "
            b"(\\344G\\310``\\377G)Tj "
            b"ET\n"
            b"BT /T1_3 1 Tf 13 0 0 13 300 200 Tm "
            b"/Span <</ActualText (\xfe\xff\x06\x23)>>BDC (G)Tj EMC "
            b"ET\n"
            b"BT /T1_3 1 Tf 13 0 0 13 400 200 Tm "
            b"(O\\260\\374\\340bG)Tj "
            b"ET\n"
        )
        c_xref = doc.get_new_xref()
        doc.update_object(c_xref, "<<>>")
        doc.update_stream(c_xref, stream)
        doc.xref_set_key(p_xref, "Contents", f"{c_xref} 0 R")

        ed = engine.Editor(doc.tobytes())
        # Inject missing ActualText/non-hamza check: word 0 has 0x47 (\ufffd with no hamza beside it -> ا) + 0xFF (لخ) + 0x60 0x60 (dropped) + 0xC8 (بر) + 0x47 (ا) + 0xE4 (ت) = الخبرات!
        info = ed.page_info(0)
        texts = [w["text"] for w in info["words"]]
        self.assertIn("الخبرات", texts)
        self.assertIn("أ", texts)
        self.assertIn("اقتصد", texts)
        self.assertFalse(any("\ufffd" in t for t in texts))
        self.assertTrue(all(w["fs"] == 13.0 for w in info["words"]))

    def test_close_mode_multi_tm_ops_no_split_word(self):
        # Line split across two independent Tm ops; an adjacent word spans the Tm boundary.
        # Deleting an earlier word in RTL close mode must shift the left Tm op in lockstep so no split/hole occurs.
        doc = fitz.open()
        page = doc.new_page(width=600, height=300)
        fx = doc.get_new_xref()
        widths = " ".join(["500"] * 96)
        doc.update_object(fx, f"<</Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 32 /LastChar 127 /Widths [{widths}]>>")
        # Visual RTL line at y=200 (10pt Helvetica, 5pt/char):
        # Op1 (x=100..135): "aa bbb" -> wait use Arabic AXt or ASCII letters? Use RTL test with AXtManalBold or Latin?
        # Even simpler: test RTL with Arabic BaseFont AXtManalBold!
        # Let's build a minimal AXt line with 2 Tm ops where 'كلمتان' spans op1('ان') + op2('كلمت') followed by ' تجربة انتهى' in op2:
        tu_cmap = "\n".join([
            "/CIDInit /ProcSet findresource begin 12 dict begin begincmap",
            "/CMapName /Adobe-Identity-UCS def /CMapType 2 def",
            "1 begincodespacerange <0000> <FFFF> endcodespacerange",
            "8 beginbfchar",
            "<20> <0020>",
            "<61> <0627>",
            "<62> <0628>",
            "<63> <062C>",
            "<64> <062F>",
            "<65> <0647>",
            "<66> <0648>",
            "<67> <064A>",
            "endbfchar",
            "endcmap CMapName currentdict /CMap defineresource pop end end",
        ]).encode("ascii")
        tx = doc.get_new_xref()
        doc.update_object(tx, "<<>>")
        doc.update_stream(tx, tu_cmap)
        doc.update_object(fx, f"<</Type /Font /Subtype /Type1 /BaseFont /AAAAAA+AXtTest /Encoding /WinAnsiEncoding /FirstChar 0 /LastChar 255 /Widths [{' '.join(['500']*256)}] /ToUnicode {tx} 0 R>>")
        doc.xref_set_key(page.xref, "Resources", f"<</Font <</F1 {fx} 0 R>>>>")
        # op1 at x=100..130 (6 chars = 30pt @ 10pt): "abc de" -> right edge 130
        # op2 at x=130..200 (14 chars = 70pt @ 10pt): "fg abcde abcde" -> joins "de" + "fg" into 1 word "gfed"!
        stream = (
            b"BT /F1 10 Tf "
            b"1 0 0 1 100 200 Tm (abc de)Tj "
            b"1 0 0 1 130 200 Tm (fg abcde abcde)Tj "
            b"ET"
        )
        cx = doc.get_new_xref()
        doc.update_object(cx, "<<>>")
        doc.update_stream(cx, stream)
        doc.xref_set_key(page.xref, "Contents", f"{cx} 0 R")

        ed = engine.Editor(doc.tobytes())
        ws = ed.words(0)
        # Words RTL->logical: [op2 right, op2 mid -> delete, op1+op2 merged ('يوهد'), op1 left]
        self.assertEqual(len(ws), 4)
        self.assertEqual(ws[1].text, "يوهد")
        right_before = max(w.rect.x1 for w in ws)
        # Delete op2's middle word wid=2 in close mode:
        ed.edit(0, 2, None, mode="close")
        ws_after = ed.words(0)
        self.assertEqual(len(ws_after), 3)
        self.assertIn("يوهد", [w.text for w in ws_after])
        right_after = max(w.rect.x1 for w in ws_after)
        self.assertAlmostEqual(right_before, right_after, delta=0.5)
        r_merged = next(w.rect for w in ws_after if w.text == "يوهد")
        r_right = max(ws_after, key=lambda w: w.rect.x1).rect
        self.assertLess(r_right.x0 - r_merged.x1, 8.0)
        self.assertEqual(ed.problems(), [])

        # Also verify spread mode on the exact same multi-Tm boundary without overlap or split words!
        ed.undo()
        ed.edit(0, 2, None, mode="spread")
        ws_sp = sorted(ed.words(0), key=lambda w: w.rect.x0)
        self.assertEqual(len(ws_sp), 3)
        self.assertIn("يوهد", [w.text for w in ws_sp])
        for a, b in zip(ws_sp, ws_sp[1:]):
            self.assertLessEqual(a.rect.x1, b.rect.x0 + 0.5)
        self.assertAlmostEqual(right_before, max(w.rect.x1 for w in ws_sp), delta=0.5)
        self.assertEqual(ed.problems(), [])

        # Narrow 12pt newspaper column gutter at 13pt font must NOT cross into adjacent columns.
        doc2 = fitz.open()
        p2 = doc2.new_page(width=600, height=300)
        cx2 = doc2.get_new_xref()
        doc2.update_object(cx2, "<<>>")
        # Col A at x=100..150, 12pt gutter (150..162), Col B at x=162..262 (at Tf=1, Tm=13 -> width = 500/1000*13 = 6.5pt/char)
        stream2 = (
            b"BT /F1 1 Tf "
            b"13 0 0 13 100 200 Tm (abc de)Tj "
            b"13 0 0 13 162 200 Tm (fg abcdef)Tj "
            b"ET"
        )
        doc2.update_stream(cx2, stream2)
        fx2 = doc2.get_new_xref()
        doc2.update_object(fx2, f"<</Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 32 /LastChar 127 /Widths [{' '.join(['500']*96)}]>>")
        doc2.xref_set_key(p2.xref, "Resources", f"<</Font <</F1 {fx2} 0 R>>>>")
        doc2.xref_set_key(p2.xref, "Contents", f"{cx2} 0 R")
        ed2 = engine.Editor(doc2.tobytes())
        ws2 = ed2.words(0)
        colA_before = [(w.text, round(w.rect.x0, 2), round(w.rect.x1, 2)) for w in ws2 if w.rect.x1 < 155]
        # Delete first word in Col B in spread & close mode; Col A must not shift at all!
        colB_id = next(i for i, w in enumerate(ws2) if w.rect.x0 >= 160)
        ed2.edit(0, colB_id, None, mode="close")
        colA_after = [(w.text, round(w.rect.x0, 2), round(w.rect.x1, 2)) for w in ed2.words(0) if w.rect.x1 < 155]
        self.assertEqual(colA_before, colA_after)

    def test_paragraph_grouping_and_photoshop_reflow(self):
        # Verify multi-line Arabic paragraph grouping, system font listing, and Photoshop-style reflow
        doc = fitz.open()
        page = doc.new_page(width=600, height=500)
        page.insert_font(fontname="ar", fontfile=ARIAL)
        f = fitz.Font(fontfile=ARIAL)
        para_lines = [
            "شهد افتتاح معرض ومؤتمر عُمان للبترول والطاقة",
            "الذي انطلقت أعماله أمس بمركز عُمان للمؤتمرات.",
        ]
        for idx, ln in enumerate(para_lines):
            vis = "".join(g for g, _ in engine.visual_order(engine.shape(ln), lambda u: u[1]))
            page.insert_text((500 - f.text_length(vis, fontsize=13), 100 + idx * 18), vis, fontname="ar", fontsize=13)

        ed = engine.Editor(doc.tobytes())
        info = ed.page_info(0)
        self.assertTrue(info["sys_fonts"])
        self.assertEqual(len(info["paragraphs"]), 1)
        p0 = info["paragraphs"][0]
        self.assertEqual(len(p0["line_ids"]), 2)
        fid = info["sys_fonts"][0]["id"]
        res = ed.edit_paragraph(
            0,
            p0["word_ids"],
            "تم تعديل الفقرة بالكامل مع ضبط التباعد ٢٠٢٦ بنجاح.",
            font_id=fid,
            font_size=12.0,
            line_height=16.0,
            word_spacing=3.5,
            align="justify",
            dx=-5.0,
            dy=2.0,
            dw=20.0,
        )
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["lines"], 1)
        self.assertEqual(ed.problems(), [])
        ws_after = [w.text for w in ed.words(0)]
        self.assertIn("تعديل", ws_after)
        self.assertIn("٢٠٢٦", ws_after)
        ed.undo()
        self.assertIn("معرض", [w.text for w in ed.words(0)])

        # Also test edit_native_group preserving exact original PDF font (`__orig__`) with spacing & Y/leading shifts
        ed.edit_native_group(
            0, p0["word_ids"],
            dx=-5.0, dy=4.0, leading_delta=3.0, wgap_delta=2.0,
        )
        self.assertEqual(ed.problems(), [])
        ws_nat = ed.words(0)
        self.assertIn("معرض", [w.text for w in ws_nat])
        # Original line 1 moved down ~4pt and line 2 moved down ~7pt -> increased leading!
        y0_before = info["lines"][0]["baseline"]
        y1_before = info["lines"][1]["baseline"]
        info_nat = ed.page_info(0)
        self.assertGreater(info_nat["lines"][1]["baseline"] - info_nat["lines"][0]["baseline"], (y1_before - y0_before) + 1.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
