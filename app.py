"""Desktop app for engine.py: a native window (pywebview) showing index.html, backed by a local HTTP server.

Run: pythonw app.py
Testing without a window: set PDFFIX_PORT=8799 and pass --headless (serves until killed).
"""
import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from engine import Editor, EditError

HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))  # inside the exe, files unpack to _MEIPASS
TITLE = "PDF Editor"
state = {"ed": None, "path": None, "saved_edits": 0}
lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, ctype="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def handle_safely(self, fn):
        try:
            with lock:
                fn()
        except EditError as e:
            self.reply(400, {"error": str(e)})
        except Exception as e:  # show the real reason instead of failing silently
            traceback.print_exc()
            self.reply(500, {"error": f"صار خطأ غير متوقع: {e}"})

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}

        def go():
            if url.path == "/":
                return self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/ping":
                return self.reply(200, {"ok": True})
            ed = state["ed"]
            if ed is None:
                raise EditError("افتح ملف PDF أول")
            if url.path == "/page":
                return self.reply(200, ed.render(int(q["i"]), q.get("orig") == "1"), "image/png")
            if url.path == "/words":
                return self.reply(200, ed.page_info(int(q["i"])))
            if url.path == "/save":
                data = ed.save()
                state["saved_edits"] = len(ed.history)
                return self.reply(200, data, "application/pdf")
            self.reply(404, {"error": "not found"})

        self.handle_safely(go)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        url = urlparse(self.path)

        def go():
            if url.path == "/open":
                open_bytes(body, unquote(self.headers.get("X-Name", "file.pdf")), None)
                return self.reply(200, {"ok": True})
            ed = state["ed"]
            if ed is None:
                raise EditError("افتح ملف PDF أول")
            d = json.loads(body or b"{}")
            if url.path == "/delete":
                return self.reply(200, {"note": ed.edit(d["page"], d["id"], None, d.get("spread", True))})
            if url.path == "/replace":
                return self.reply(200, {"note": ed.edit(d["page"], d["id"], d["text"], d.get("spread", True))})
            if url.path == "/undo":
                ed.undo()
                return self.reply(200, {"ok": True})
            self.reply(404, {"error": "not found"})

        self.handle_safely(go)


def open_bytes(data, name, path):
    state["ed"] = Editor(data, name)
    state["path"], state["saved_edits"] = path, 0


def unsaved():
    ed = state["ed"]
    return ed is not None and len(ed.history) != state["saved_edits"]


class Api:
    """Called from the page as window.pywebview.api.*: native Open / Save As dialogs."""

    def __init__(self):
        self._window = None

    def open_file(self):
        import webview
        picked = self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=("PDF (*.pdf)",))
        if not picked:
            return None
        path = picked[0]
        try:
            with lock:
                open_bytes(Path(path).read_bytes(), Path(path).name, path)
        except EditError as e:
            return {"error": str(e)}
        except Exception as e:
            return {"error": f"ما قدرت أفتح الملف: {e}"}
        return {"name": Path(path).name}

    def save_file(self):
        import webview
        ed = state["ed"]
        if ed is None:
            return {"error": "افتح ملف PDF أول"}
        src = Path(state["path"]) if state["path"] else Path.home() / "Downloads" / ed.name
        picked = self._window.create_file_dialog(webview.FileDialog.SAVE, directory=str(src.parent),
                                                save_filename=src.stem + "_edited.pdf",
                                                file_types=("PDF (*.pdf)",))
        if not picked:
            return None
        out = picked if isinstance(picked, str) else picked[0]
        if not out.lower().endswith(".pdf"):
            out += ".pdf"
        if state["path"] and Path(out).resolve() == Path(state["path"]).resolve():
            return {"error": "اختر اسم غير اسم الملف الأصلي، عشان يبقى الأصل محفوظ."}
        try:
            with lock:
                data = ed.save()
            Path(out).write_bytes(data)
        except EditError as e:
            return {"error": str(e)}
        except Exception as e:
            return {"error": f"ما قدرت أحفظ: {e}"}
        state["saved_edits"] = len(ed.history)
        return {"path": out}


def main():
    port = int(os.environ.get("PDFFIX_PORT", 0))  # 0 = any free port, so two copies never collide
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    if "--headless" in sys.argv:
        server.serve_forever()
        return
    threading.Thread(target=server.serve_forever, daemon=True).start()

    import webview
    test_out = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--selftest=")), None)
    api = Api()
    window = webview.create_window(TITLE, url, js_api=api, width=1400, height=900, min_size=(900, 600),
                                   background_color="#F4F1EA", hidden=bool(test_out))
    api._window = window  # underscore: pywebview must not expose the window object to the page

    def on_closing():
        if unsaved():
            return window.create_confirmation_dialog(
                TITLE, "فيه تعديلات ما انحفظت.\n\nOK: سكّر بدون حفظ\nCancel: ارجع للتطبيق")
        return True

    window.events.closing += on_closing
    if test_out:  # hidden window: check the page and the native bridge load, write the result, quit
        def selftest():
            import time
            ok = {}
            for _ in range(60):
                time.sleep(0.5)
                try:
                    ok = window.evaluate_js("({title: document.title, api: !!(window.pywebview && window.pywebview.api"
                                            " && window.pywebview.api.open_file && window.pywebview.api.save_file),"
                                            " open: !!document.getElementById('picker')})")
                    if ok and ok.get("api"):
                        break
                except Exception as e:
                    ok = {"error": str(e)}
            Path(test_out).write_text(json.dumps(ok, ensure_ascii=False), encoding="utf-8")
            window.destroy()

        webview.start(selftest, private_mode=True)
    else:
        webview.start(private_mode=True)
    server.shutdown()


if __name__ == "__main__":
    main()
