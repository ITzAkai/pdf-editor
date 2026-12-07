# Slim build: drop pymupdf's optional layout/AI extras and libraries the app never imports.
# Rebuild (from this folder): python -m PyInstaller --noconfirm build-exe.spec   (needs: pip install pyinstaller pywebview)
EXCL = ['numpy', 'onnxruntime', 'PIL', 'lxml', 'pathops', 'uharfbuzz', 'tkinter', 'pymupdf.layout',
        'matplotlib', 'pandas', 'scipy', 'fontTools', 'pymupdf4llm', 'tabulate']
DROP = ('pymupdf/layout', 'pymupdf/mupdf-devel', 'numpy', 'onnxruntime', 'PIL', 'lxml', 'pathops', 'uharfbuzz', 'scipy')
import os
APP = os.path.dirname(os.path.abspath(SPEC)).replace(os.sep, '/') + '/'  # the folder this spec is in

a = Analysis([APP + 'app.py'], pathex=[APP], datas=[(APP + 'index.html', '.')], excludes=EXCL)
keep = lambda toc: [t for t in toc if not t[0].replace(chr(92), '/').startswith(DROP)]
a.binaries, a.datas = keep(a.binaries), keep(a.datas)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name='PDF Editor', console=False, upx=False, icon=APP + 'icon.ico')
