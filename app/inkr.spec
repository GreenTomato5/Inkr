# PyInstaller spec for inkr (12-19): one-folder app (fewer antivirus false positives than one-file; starts faster).
#   pyinstaller --noconfirm app/inkr.spec      (run from strip_annotator/; app/build.sh does this)  -> app/dist/inkr/
# Bundles ONLY the annotator: server.py, labels3d.py, dataset.py, trillwill.py, xsec.py, index.html, static/ (three.js), library/README.md.
# Nothing from data/ or library/ datasets, no models or model code.
import os, sys
from PyInstaller.utils.hooks import collect_all, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, '..'))
datas = [(os.path.join(ROOT, 'index.html'), '.'), (os.path.join(ROOT, 'static'), 'static'), (os.path.join(ROOT, 'library', 'README.md'), 'library')]
binaries, hidden = [], ['server', 'dataset', 'labels3d', 'trillwill', 'xsec', 'fsspec.implementations.http', 'aiohttp']   # https zarr (3D labels read the scan)
for pkg in ('zarr', 'numcodecs', 'donfig', 'webview', 'fsspec'):                   # zarr 3 finds its codecs through package metadata / entry points
    try:
        d, b, h = collect_all(pkg); datas += d; binaries += b; hidden += h
    except Exception as e: print('collect_all', pkg, 'skipped:', e)
for pkg in ('zarr', 'numcodecs'):
    try: datas += copy_metadata(pkg)
    except Exception: pass
if sys.platform.startswith('linux'):                                     # Linux window: Qt WebEngine if the build env has it (CI), else GTK WebKit
    try:
        import PyQt6.QtWebEngineWidgets  # noqa: F401
        hidden += ['qtpy', 'PyQt6.QtWebEngineWidgets', 'PyQt6.QtWebEngineCore', 'PyQt6.QtWebChannel']
    except ImportError:
        hidden += ['gi', 'gi.repository.Gtk', 'gi.repository.Gdk', 'gi.repository.GLib', 'gi.repository.WebKit2']

a = Analysis([os.path.join(SPECPATH, 'inkr_app.py')], pathex=[ROOT], binaries=binaries, datas=datas, hiddenimports=hidden,
             hookspath=[os.path.join(SPECPATH, 'hooks')],   # hook-numpy.py: works from a venv on top of Anaconda (app/README.md)
             excludes=['torch', 'tensorflow', 'jax', 'matplotlib', 'IPython', 'jupyter', 'notebook', 'pandas', 'sklearn', 'cv2', 'numba', 'dask',
                       'PyQt5', 'PySide2', 'PySide6', 'tkinter', 'test', 'tests'],
             noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='inkr', console=False, upx=False,
          icon=os.path.join(SPECPATH, 'icon.ico') if sys.platform == 'win32' and os.path.exists(os.path.join(SPECPATH, 'icon.ico')) else None)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='inkr')
if sys.platform == 'darwin':
    app = BUNDLE(coll, name='inkr.app', bundle_identifier='org.inkr.app',
                 info_plist={'NSHighResolutionCapable': True, 'CFBundleShortVersionString': '0.1.0'})
