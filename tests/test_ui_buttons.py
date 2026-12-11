"""Real Edge WebView2 end-to-end verification of every button, shortcut, and Ctrl+Scroll zoom."""
import json
import sys
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import pymupdf as fitz
import webview

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as pdf_app
import engine

ARIAL = r"C:\Windows\Fonts\arial.ttf"


def _sample_two_page_pdf():
    doc = fitz.open()
    for pno, txt in enumerate(("مُحَمَّدْ كِتَابًا عِلْمٌ", "صحيفة عمان اليوم")):
        p = doc.new_page(width=500, height=300)
        p.insert_font(fontname="ar", fontfile=ARIAL)
        f = fitz.Font(fontfile=ARIAL)
        vis = "".join(g for g, _ in engine.visual_order(engine.shape(txt), lambda u: u[1]))
        p.insert_text((420 - f.text_length(vis, fontsize=16), 100), vis, fontname="ar", fontsize=16)
    return doc.tobytes()


class UIButtonsTests(unittest.TestCase):
    def test_all_buttons_and_ctrl_scroll_zoom(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), pdf_app.Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        api = pdf_app.Api()
        win = webview.create_window("UI Test", f"http://127.0.0.1:{port}/", js_api=api, hidden=True)
        api._window = win
        pdf_bytes = _sample_two_page_pdf()
        results = {}

        def driver():
            try:
                # Wait until DOM & pywebview api bridge are ready
                for _ in range(60):
                    time.sleep(0.25)
                    ready = win.evaluate_js("!!(window.pywebview && window.pywebview.api && document.getElementById('zoomIn'))")
                    if ready:
                        break
                self.assertTrue(ready)

                # Load 2-page PDF via /open + showFile
                pdf_app.open_bytes(pdf_bytes, "test_ui.pdf", None)
                win.evaluate_js("showFile('test_ui.pdf')")
                time.sleep(0.6)

                # 1. Word selection & font display
                win.evaluate_js("document.querySelector('#boxes button').click()")
                time.sleep(0.15)
                results["word_font"] = win.evaluate_js("document.getElementById('wordFont').textContent")
                results["fonts_count"] = win.evaluate_js("document.querySelectorAll('#fontsList li').length")

                # 2. Font filter click highlights words
                win.evaluate_js("document.querySelector('#fontsList li').click()")
                results["font_filter_hits"] = win.evaluate_js("document.querySelectorAll('#boxes button.fhit').length")
                win.evaluate_js("document.querySelector('#fontsList li').click()")

                # 3. Search + Next + Prev
                win.evaluate_js("document.getElementById('searchInput').value = 'عمان'; document.getElementById('searchBtn').click()")
                time.sleep(0.4)
                results["search_page"] = win.evaluate_js("st.page")
                win.evaluate_js("document.getElementById('searchNext').click(); document.getElementById('searchPrev').click()")

                # 4. Page navigation Prev/Next/Input
                win.evaluate_js("document.getElementById('prevBtn').click()")
                time.sleep(0.4)
                results["after_prev_page"] = win.evaluate_js("st.page")
                win.evaluate_js("document.getElementById('nextBtn').click()")
                time.sleep(0.4)
                results["after_next_page"] = win.evaluate_js("st.page")
                win.evaluate_js("document.getElementById('pageInput').value = '1'; document.getElementById('pageInput').dispatchEvent(new Event('change'))")
                time.sleep(0.4)
                results["after_input_page"] = win.evaluate_js("st.page")

                # 5. Strip diacritics button (#stripBtn)
                win.evaluate_js("document.querySelector('#boxes button').click(); document.getElementById('stripBtn').click()")
                results["stripped_text"] = win.evaluate_js("document.getElementById('newText').value")

                # 6. Replace button (#replaceBtn) & Missing glyph -> fallback button (#fallbackBtn)
                win.evaluate_js("document.getElementById('newText').value = 'علم'; document.getElementById('replaceBtn').click()")
                time.sleep(0.5)
                results["after_replace_edits"] = win.evaluate_js("st.edits")

                # Trigger missing glyph ('漢') to reveal #fallbackBtn, then click #fallbackBtn with Arabic text
                win.evaluate_js("document.querySelector('#boxes button').click(); document.getElementById('newText').value = '漢'; document.getElementById('replaceBtn').click()")
                time.sleep(0.5)
                results["fallback_visible"] = win.evaluate_js("!document.getElementById('fallbackBox').hidden")
                win.evaluate_js("document.getElementById('newText').value = 'بديل'; document.getElementById('fallbackBtn').click()")
                time.sleep(0.6)
                results["after_fallback_edits"] = win.evaluate_js("st.edits")

                # 7. Delete button (#deleteBtn)
                win.evaluate_js("document.querySelector('#boxes button').click(); document.getElementById('deleteBtn').click()")
                time.sleep(0.5)
                results["after_delete_edits"] = win.evaluate_js("st.edits")

                # 8. Undo + Redo buttons (#undoBtn, #redoBtn) & Esc in textarea + Ctrl+Z/Ctrl+Y
                win.evaluate_js("document.getElementById('undoBtn').click()")
                time.sleep(0.4)
                results["after_undo_edits"] = win.evaluate_js("st.edits")
                win.evaluate_js("document.getElementById('redoBtn').click()")
                time.sleep(0.4)
                results["after_redo_edits"] = win.evaluate_js("st.edits")
                win.evaluate_js("document.querySelector('#boxes button').click(); const ta = document.getElementById('newText'); ta.focus(); ta.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))")
                results["esc_cleared_sel"] = win.evaluate_js("st.sel === null")
                win.evaluate_js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'z', ctrlKey: true, bubbles: true}))")
                time.sleep(0.4)
                results["ctrl_z_edits"] = win.evaluate_js("st.edits")
                win.evaluate_js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'y', ctrlKey: true, bubbles: true}))")
                time.sleep(0.4)
                results["ctrl_y_edits"] = win.evaluate_js("st.edits")

                # 9. Rotate page button (#rotateBtn) & Delete page 2-click (#delPageBtn)
                win.evaluate_js("document.getElementById('rotateBtn').click()")
                time.sleep(0.4)
                results["rotated_ratio"] = win.evaluate_js("st.ratio")
                win.evaluate_js("document.getElementById('delPageBtn').click()")
                results["del_armed_text"] = win.evaluate_js("document.getElementById('delPageBtn').textContent")
                win.evaluate_js("document.getElementById('delPageBtn').click()")
                time.sleep(0.5)
                results["pages_after_del"] = win.evaluate_js("st.pages")

                # 10. Compare button (#compareBtn)
                win.evaluate_js("document.getElementById('compareBtn').dispatchEvent(new PointerEvent('pointerdown'))")
                results["compare_on"] = win.evaluate_js("document.getElementById('sheet').classList.contains('orig')")
                win.evaluate_js("document.getElementById('compareBtn').dispatchEvent(new PointerEvent('pointerup'))")
                results["compare_off"] = win.evaluate_js("!document.getElementById('sheet').classList.contains('orig')")

                # 11. Zoom buttons (#zoomIn, #zoomOut) + Ctrl+Scroll wheel zoom!
                z0 = win.evaluate_js("st.zoom")
                win.evaluate_js("document.getElementById('zoomIn').click()")
                z1 = win.evaluate_js("st.zoom")
                win.evaluate_js("document.getElementById('zoomOut').click()")
                z2 = win.evaluate_js("st.zoom")
                win.evaluate_js("document.dispatchEvent(new WheelEvent('wheel', {ctrlKey: true, deltaY: -120, clientX: 600, clientY: 400, cancelable: true}))")
                zw_up = win.evaluate_js("st.zoom")
                win.evaluate_js("document.dispatchEvent(new WheelEvent('wheel', {ctrlKey: true, deltaY: 120, clientX: 600, clientY: 400, cancelable: true}))")
                zw_down = win.evaluate_js("st.zoom")
                results["zooms"] = (z0, z1, z2, zw_up, zw_down)

                # 12. Save endpoint check (store result on window since evaluate_js doesn't await Promises)
                win.evaluate_js("window._saveSize = 0; api('/save').then(b => window._saveSize = b.size);")
                for _ in range(20):
                    time.sleep(0.15)
                    sz = win.evaluate_js("window._saveSize")
                    if sz:
                        break
                results["save_ok"] = bool(sz and sz > 500)

                # 13. Photoshop Paragraph mode (#modeParaBtn): keeps original font untouched on click!
                win.evaluate_js("document.getElementById('modeParaBtn').click()")
                time.sleep(0.15)
                win.evaluate_js("document.querySelector('#boxes button')?.click()")
                time.sleep(0.2)
                results["ps_open"] = win.evaluate_js("!document.getElementById('psPanel').hidden")
                results["ps_orig_default"] = win.evaluate_js("document.getElementById('psFont').value === '__orig__'")
                results["ps_no_mask_on_click"] = win.evaluate_js("document.querySelectorAll('#psLayer .ps-mask').length === 0")
                results["ps_overlay"] = win.evaluate_js("!!document.querySelector('#psLayer .ps-overlay')")
                # 13a. Adjust word spacing with original font preserved (__orig__)
                e_before_ps = win.evaluate_js("st.edits")
                win.evaluate_js("document.getElementById('psWgapNum').value = '6.0'; document.getElementById('psWgapNum').dispatchEvent(new Event('input'))")
                win.evaluate_js("document.getElementById('psApplyBtn').click()")
                time.sleep(0.8)
                results["ps_native_edits"] = win.evaluate_js("st.edits") - e_before_ps
                # 13b. Explicitly pick a system font -> live mask & preview overlay activate
                win.evaluate_js("document.querySelector('#boxes button')?.click()")
                time.sleep(0.2)
                win.evaluate_js("const s = document.getElementById('psFont'); if (s.options.length > 1) { s.selectedIndex = 1; s.dispatchEvent(new Event('change')); }")
                time.sleep(0.15)
                results["ps_reflow_mask"] = win.evaluate_js("document.querySelectorAll('#psLayer .ps-mask').length > 0")
                win.evaluate_js("document.getElementById('psText').value = 'فقرة معدلة بالكامل بنجاح'; document.getElementById('psText').dispatchEvent(new Event('input'))")
                e_before_reflow = win.evaluate_js("st.edits")
                win.evaluate_js("document.getElementById('psApplyBtn').click()")
                time.sleep(1.0)
                results["ps_applied_edits"] = win.evaluate_js("st.edits") - e_before_reflow
                results["ps_msg"] = win.evaluate_js("document.getElementById('msg').textContent")
                win.evaluate_js("document.getElementById('modeWordBtn').click()")
            except Exception as e:
                results["error"] = repr(e)
            finally:
                win.destroy()

        try:
            webview.start(driver, private_mode=True)
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertNotIn("error", results)
        self.assertIn("Arial", results["word_font"])
        self.assertGreaterEqual(results["fonts_count"], 1)
        self.assertGreaterEqual(results["font_filter_hits"], 1)
        self.assertEqual(results["search_page"], 1)
        self.assertEqual(results["after_prev_page"], 0)
        self.assertEqual(results["after_next_page"], 1)
        self.assertEqual(results["after_input_page"], 0)
        self.assertNotRegex(results["stripped_text"], r"[\u0640\u064B-\u065F\u0670]")
        self.assertEqual(results["after_replace_edits"], 1)
        self.assertTrue(results["fallback_visible"])
        self.assertEqual(results["after_fallback_edits"], 2)
        self.assertEqual(results["after_delete_edits"], 3)
        self.assertEqual(results["after_undo_edits"], 2)
        self.assertEqual(results["after_redo_edits"], 3)
        self.assertTrue(results["esc_cleared_sel"])
        self.assertEqual(results["ctrl_z_edits"], 2)
        self.assertEqual(results["ctrl_y_edits"], 3)
        self.assertGreater(results["rotated_ratio"], 1.0)
        self.assertEqual(results["del_armed_text"], "تأكيد الحذف؟")
        self.assertEqual(results["pages_after_del"], 1)
        self.assertTrue(results["compare_on"])
        self.assertTrue(results["compare_off"])
        z0, z1, z2, zw_up, zw_down = results["zooms"]
        self.assertGreater(z1, z0)
        self.assertLess(z2, z1)
        self.assertGreater(zw_up, z2)
        self.assertLess(zw_down, zw_up)
        self.assertTrue(results["save_ok"])
        self.assertTrue(results["ps_open"])
        self.assertTrue(results["ps_orig_default"])
        self.assertTrue(results["ps_no_mask_on_click"])
        self.assertTrue(results["ps_overlay"])
        self.assertEqual(results["ps_native_edits"], 1)
        self.assertTrue(results["ps_reflow_mask"])
        self.assertEqual(results["ps_applied_edits"], 1)
        self.assertIn("الفقرة", results["ps_msg"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
