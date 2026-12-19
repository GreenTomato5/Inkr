#!/usr/bin/env python3
"""smoke_test.py --home DIR [--exe PATH] [--synthetic] [--no-window] : start inkr (source or a built binary), check it end to end over HTTP,
close it.
  - the home screen, the library and the bundled three.js answer;
  - --synthetic: a small synthetic tifxyz segment (mesh + CT + ink + labels) is dropped into the inbox and imported through the app
    (dataset folder, meshes linked: symlink / Windows junction / copy), then opened: its viewer runs as a child of the app (`--server`),
    its CT and label tiles and its boxes answer;
  - every dataset already in DIR/viewers.json opens;
  - the app process is still alive after the page loaded (Linux + Qt: offscreen window; GTK without xvfb-run: no window).
Prints SMOKE_OK / SMOKE_FAIL (exit code 0 / 1)."""
import argparse, json, os, shutil, subprocess, sys, time, urllib.request

ap = argparse.ArgumentParser(); ap.add_argument('--home', required=True); ap.add_argument('--exe', default=None); ap.add_argument('--port', type=int, default=8896)
ap.add_argument('--synthetic', action='store_true'); ap.add_argument('--no-window', action='store_true'); a = ap.parse_args()
env = dict(os.environ, QT_QPA_PLATFORM='offscreen', QTWEBENGINE_CHROMIUM_FLAGS='--disable-gpu')
here = os.path.dirname(os.path.abspath(__file__))
cmd = [a.exe] if a.exe else [sys.executable, os.path.join(here, 'inkr_app.py')]
extra = ['--no-window'] if a.no_window else []
if not a.no_window and sys.platform.startswith('linux'):
    try: import PyQt6.QtWebEngineWidgets; qt = True                       # noqa: F401  Qt: a real window, offscreen
    except Exception: qt = False
    if not qt:                                                            # GTK has no offscreen mode: a virtual display, else no window
        if shutil.which('xvfb-run'): cmd = ['xvfb-run', '-a'] + cmd
        else: extra = ['--no-window']; print('no xvfb-run: GTK window not tested (it would open on the desktop); serving only')


def synthetic_drop(inbox):
    """A 40 x 70 node tifxyz (4 px / node) with CT, ink and 3-level labels (two labelled regions) in INBOX/synthetic_seg."""
    import numpy as np, tifffile
    rng = np.random.default_rng(0); Hn, Wn, ppn = 40, 70, 4; h, w = Hn * ppn, Wn * ppn
    src = os.path.join(inbox, 'synthetic_seg'); md = os.path.join(src, 'synthetic_seg.tifxyz'); os.makedirs(md, exist_ok=True)
    r, c = np.mgrid[0:Hn, 0:Wn].astype(np.float32)
    for k, arr in zip('xyz', (1000 + 4 * c, 2000 + 0 * c, 3000 + 4 * r)): tifffile.imwrite(os.path.join(md, f'{k}.tif'), arr)
    json.dump(dict(format='tifxyz', type='seg', scale=[0.25, 0.25]), open(os.path.join(md, 'meta.json'), 'w'))
    ct = rng.integers(60, 200, (h, w)).astype(np.uint8); ink = rng.integers(0, 255, (h, w)).astype(np.uint8)
    lab = np.zeros((h, w), np.uint8); lab[20:60, 30:90] = 128; lab[30:50, 40:70] = 255; lab[100:140, 150:260] = 128; lab[110:120, 160:180] = 255
    tifffile.imwrite(os.path.join(src, 'synthetic_seg_ct.tif'), ct); tifffile.imwrite(os.path.join(src, 'synthetic_seg_ink.tif'), ink)
    tifffile.imwrite(os.path.join(src, 'synthetic_seg_inklabels.tif'), lab); return src


os.makedirs(os.path.join(a.home, 'library', 'inbox'), exist_ok=True)
drop = synthetic_drop(os.path.join(a.home, 'library', 'inbox')) if a.synthetic else None
p = subprocess.Popen(cmd + ['--home', a.home, '--port', str(a.port)] + extra, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
url = f'http://127.0.0.1:{a.port}'
def get(path, base=None, raw=False, timeout=30):
    r = urllib.request.urlopen((base or url) + path, timeout=timeout).read(); return r if raw else json.loads(r)
def post(path, body):
    rq = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}); return json.loads(urllib.request.urlopen(rq, timeout=30).read())
ok, bad = [], []
try:
    for _ in range(120):
        try: info = get('/api/info'); break
        except Exception: time.sleep(0.5)
    else: raise SystemExit('SMOKE_FAIL: the home screen never answered')
    ok.append(f"home screen {info.get('home')}")
    lib = get('/api/library'); ok.append(f"{len(lib['datasets'])} dataset(s), inbox {len(lib['inbox'])}")
    three = get('/static/three/three.module.js', raw=True); ok.append(f'three.js {len(three)} bytes')
    if drop:
        post('/api/import', dict(src=drop, name='synthetic', scroll='Test', volume='none'))
        st = {}
        for _ in range(240):
            st = get('/api/import_status')
            if not st.get('running'): break
            time.sleep(0.5)
        if not st.get('url'): bad.append(f"import failed: {st.get('error')} {st.get('log', [])[-3:]}")
        else:
            ok.append('import -> ' + st['url'])
            boxes = get('api/boxes', base=st['url']); tile = get('tile/ct/0/0/0.png', base=st['url'], raw=True); lab = get('tile/lab/0/0/0.png?v=1', base=st['url'], raw=True)
            (ok if len(boxes) == 2 and tile[:4] == b'\x89PNG' and lab[:4] == b'\x89PNG' else bad).append(f'synthetic viewer: {len(boxes)} boxes, CT tile {len(tile)} B, label tile {len(lab)} B')
            ok.append(f"meshes linked: {os.listdir(os.path.join(a.home, 'library', 'synthetic', 'meshes'))}")
    V = json.load(open(os.path.join(a.home, 'viewers.json'))) if os.path.exists(os.path.join(a.home, 'viewers.json')) else []
    for v in V:
        try:
            r = urllib.request.urlopen(url + '/open?strip=' + urllib.request.quote(v['strip']), timeout=120)
            dinfo = json.loads(urllib.request.urlopen(r.geturl().rstrip('/') + '/api/info', timeout=30).read()); ok.append(f"opened {v['label']}: {len(dinfo['turns'])} turn(s)")
        except Exception as e: bad.append(f"open {v.get('label')}: {e}")
    time.sleep(6)                                   # let the window load the page
    alive = p.poll() is None; (ok if alive else bad).append(f'app process alive after load: {alive}')
    print(('SMOKE_OK ' if not bad else 'SMOKE_FAIL ') + ' | '.join(ok + bad), flush=True)
finally:
    p.terminate()
    try: out = p.communicate(timeout=15)[0]
    except Exception: p.kill(); out = ''
    print('--- app output (last lines) ---'); print('\n'.join((out or '').strip().splitlines()[-12:]))
sys.exit(1 if bad else 0)
