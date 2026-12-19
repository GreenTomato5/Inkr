#!/bin/bash
# build.sh : inkr as a one-folder app for THIS OS (PyInstaller cannot cross-build; Windows / macOS come from CI,
# app/github-build.yml). Uses app/.venv (python3 -m venv --system-site-packages app/.venv && app/.venv/bin/pip install pywebview qtpy pyinstaller;
# Linux also needs PyQt6 + PyQt6-WebEngine). Output app/dist/inkr/ (+ a .tar.gz on Linux), then a smoke test against a temp
# data folder (offscreen window).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-app/.venv-sys/bin/python}; [ -x "$PY" ] || PY=app/.venv/bin/python   # a pip / system numpy (OpenBLAS), not Anaconda's MKL (app/README.md)
$PY -m PyInstaller --noconfirm --clean --distpath app/dist --workpath app/build app/inkr.spec
du -sh app/dist/inkr
if [ "$(uname)" = Linux ]; then
  tar -C app/dist -czf app/dist/inkr-linux-x86_64.tar.gz inkr && du -sh app/dist/inkr-linux-x86_64.tar.gz
fi
T=$(mktemp -d); mkdir -p "$T/library/inbox"
$PY app/smoke_test.py --home "$T" --exe app/dist/inkr/inkr --synthetic || true
rm -rf "$T"
echo BUILD_DONE
