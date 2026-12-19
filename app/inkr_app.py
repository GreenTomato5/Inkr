#!/usr/bin/env python3
"""inkr: the shareable desktop app around the strip annotator (12-19).

A native window (pywebview: Edge WebView2 on Windows, WKWebView on macOS, Qt WebEngine on Linux; no address bar) shows the annotator page.
- **Home screen:** this process serves it (server.py without a strip): the user's datasets, File > Import data, and how to start.
- **Datasets:** each opened dataset runs its own annotator server, as a child process of this same program.
  - In the frozen app there is no Python, so the binary re-runs itself with `--server STRIP --port P`.
  - Every child watches this process and exits when the window closes (ANNOT_PARENT_PID).

User data (default ~/inkr, or --home DIR, or $ANNOT_HOME):
  library/inbox/       drop a tifxyz folder (+ CT / ink / labels) or a .twill / .trill here, then File > Import data
  library/<dataset>/   imported datasets: meshes, viewer data, annotations (events.jsonl = the user's work), exports
  viewers.json         the datasets and their ports (the scroll switch)
  logs/                one log per viewer
  webview/             the window's storage (view preferences)

  python3 app/inkr_app.py [--home DIR] [--debug]       run from source (needs: pip install pywebview qtpy, PyQt6 + PyQt6-WebEngine on Linux)
  app/build.sh                                              one-folder app with PyInstaller -> app/dist/inkr/
"""
import argparse, os, socket, sys, threading

APP_NAME = 'inkr'
VERSION = '0.1.0 (2026-12-19)'


def code_dir():                                   # the annotator's code: the PyInstaller bundle, or strip_annotator/ next to app/
    if getattr(sys, 'frozen', False): return getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


sys.path.insert(0, code_dir())


def free_port(start, tries=200):
    for p in range(start, start + tries):
        s = socket.socket()
        try: s.bind(('127.0.0.1', p)); return p
        except OSError: continue
        finally: s.close()
    raise RuntimeError('no free local port')


def init_home(home):
    """The user's data folder, with a short README the first time."""
    for d in ('library/inbox', 'logs', 'webview'): os.makedirs(os.path.join(home, d), exist_ok=True)
    rd = os.path.join(home, 'README.txt')
    if not os.path.exists(rd):
        src = os.path.join(code_dir(), 'library', 'README.md')
        txt = open(src, encoding='utf-8').read() if os.path.exists(src) else ''
        open(rd, 'w', encoding='utf-8').write(f'{APP_NAME} data folder\n\n' + txt.replace('`../data/viewers.json`', '`viewers.json`'))


def main():
    if '--server' in sys.argv:                     # internal: one dataset's viewer (started by dataset.start_server in the frozen app)
        i = sys.argv.index('--server'); import server; server.main(sys.argv[i + 1:]); return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--home', default=None, help='data folder (default ~/inkr or $ANNOT_HOME)')
    ap.add_argument('--debug', action='store_true', help='web inspector (right-click > Inspect)')
    ap.add_argument('--port', type=int, default=0, help='home screen port (default: the first free one from 8790)')
    ap.add_argument('--no-window', action='store_true', help='serve only; open the printed URL in a browser (tests, headless boxes)')
    a = ap.parse_args()
    home = os.path.abspath(os.path.expanduser(a.home or os.environ.get('ANNOT_HOME') or os.path.join('~', 'inkr')))
    init_home(home)
    port = a.port or free_port(8790)
    os.environ.update(ANNOT_HOME=home, ANNOT_PARENT_PID=str(os.getpid()), ANNOT_HOME_URL=f'http://127.0.0.1:{port}/')
    import server, dataset                         # after the environment: both read ANNOT_HOME when imported
    srv = server.main(['--port', str(port)], serve=False)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{port}/'; print(f'{APP_NAME} {VERSION}: data {home}, home screen {url}', flush=True)
    try:
        if a.no_window:
            threading.Event().wait()
        import webview

        class Api:                                 # window.pywebview.api in every page of the window: native dialogs
            def pick_folder(self, start=''):
                d = start if start and os.path.isdir(start) else home
                kind = getattr(getattr(webview, 'FileDialog', None), 'FOLDER', None) or webview.FOLDER_DIALOG
                r = webview.windows[0].create_file_dialog(kind, directory=d)
                return (r[0] if isinstance(r, (list, tuple)) else r) if r else None

            def pick_file(self, start=''):
                d = start if start and os.path.isdir(start) else home
                kind = getattr(getattr(webview, 'FileDialog', None), 'OPEN', None) or webview.OPEN_DIALOG
                r = webview.windows[0].create_file_dialog(kind, directory=d, file_types=('inkr labels (*.twill;*.trill)', 'All files (*.*)'))
                return (r[0] if isinstance(r, (list, tuple)) else r) if r else None

        webview.settings['ALLOW_DOWNLOADS'] = True  # the .trill / .twill exports
        webview.create_window(APP_NAME, url, width=1500, height=950, min_size=(900, 600), background_color='#121315', js_api=Api())
        webview.start(debug=a.debug, private_mode=False, storage_path=os.path.join(home, 'webview'))   # backend: whatever the build bundled
    except KeyboardInterrupt: pass
    finally:
        for p in dataset.CHILDREN:                 # the viewers this process started (their own children watch the pid and exit too)
            try: p.terminate()
            except Exception: pass
        srv.shutdown()


if __name__ == '__main__':
    main()
