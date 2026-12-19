# inkr: the shareable app

A desktop window around the strip annotator, so other people can label ink in 2D and 3D on their own data without installing Python.

## How it works
- **One program, one window.**
  - The window is pywebview: Edge WebView2 on Windows, WKWebView on macOS, Qt WebEngine on Linux. There is no address bar.
  - The program first shows the **home screen**: your datasets, plus File > Import data.
- **One local server per open dataset.**
  - Opening a dataset starts its own annotator server (server.py), as a child of the same program.
  - The frozen app has no Python, so it re-runs its own executable with `--server STRIP --port P`.
  - Each child exits within 3 s when the window closes, even after a crash: it watches the app's pid.
  - Everything is served on 127.0.0.1 only.
- **Data lives in `~/inkr`** (or `--home DIR`, or `$ANNOT_HOME`). The code bundle never holds user data:
  ```
  ~/inkr/
    library/inbox/      drop a tifxyz folder (+ CT / ink / labels) or a .twill / .trill here, then File > Import data
    library/<dataset>/  dataset.json, meshes/, strip/, annotations/ (events.jsonl = the user's work, labels3d/, exports/)
    viewers.json        datasets and their ports (the scroll switch)
    logs/               one log per viewer
    webview/            window storage (view preferences)
  ```
- **Dataset paths are relative.**
  - Inside a dataset, `strip.json` refers to `../annotations` and `../meshes`, so a dataset folder can be moved or zipped.
  - `viewers.json` keeps absolute paths, because it is per machine.
- **The 3D editor works offline:** three.js r160 (MIT) ships in `static/three/`.
- **3D labels read the CT** from the dataset's scan URL (public S3 zarr), so they need internet. Everything else works offline.

## Run from source
```
python3 -m venv --system-site-packages app/.venv
app/.venv/bin/pip install pywebview qtpy pyinstaller        # Linux also needs PyQt6 + PyQt6-WebEngine
app/.venv/bin/python app/inkr_app.py [--home DIR] [--debug]
app/.venv/bin/python app/inkr_app.py --no-window       # serve only, then open the printed URL in a browser
```

## Build
- **This machine (Linux):** run `app/build.sh`. It produces `app/dist/inkr/` (one folder) and `inkr-linux-x86_64.tar.gz`, then smoke-tests the built binary with an offscreen window.
- **Windows and macOS:** PyInstaller cannot cross-build, so these come from GitHub Actions (`app/github-build.yml`; see the comment at its top).
  - The builds are unsigned. Windows SmartScreen asks "More info > Run anyway". macOS needs right-click > Open, or notarisation ($99/yr Apple developer account).
- **Spec:** `app/inkr.spec`, one-folder build (fewer antivirus false positives than one-file).
  - `app/hooks/hook-numpy.py` overrides PyInstaller's numpy hook: when the build venv sits on top of Anaconda, the built-in hook fails importing its conda helper.

## What goes into a build or the repository
- **The repository:** the `.gitignore` is an allow-list. Only the code files it names can be committed, never data, annotations, logs or local settings (`local_defaults.json`).
- **The app bundle:** only server.py, dataset.py, labels3d.py, trillwill.py, xsec.py, index.html, `static/` and `library/README.md`. User data stays in `~/inkr`.

## Tests
- `app/smoke_test.py --home DIR [--exe BINARY]`: starts the app with an offscreen window and checks that:
  - the home screen, the library and three.js answer;
  - a dataset opens through `/open`;
  - the window process stays up after the page loads.
- The annotator's own suites still apply: `test_server.py`, `test_labels.py`, `test_library.py`.
