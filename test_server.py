#!/usr/bin/env python3
"""test_server.py : end-to-end tests of strip_annotator/server.py on a synthetic strip (run: python3 test_server.py).
Every mask state is compared with an independent brute-force rasteriser and with a fresh replay of the event log."""
import io, json, math, os, random, shutil, sys, tempfile, threading, urllib.request, urllib.error
import numpy as np, zarr
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server as S

H0, W0 = 1300, 5000                       # level-0 size (not multiples of the tile size on purpose)


def make_strip(d):
    rng = np.random.default_rng(0)
    ct = rng.integers(1, 256, (H0, W0), dtype=np.uint8); ct[:40] = 0; ct[:, 4900:] = 0      # empty margins like the real strip
    ink = rng.integers(0, 256, (H0, W0), dtype=np.uint8)
    for name, a in (('ct', ct), ('ink', ink)):
        g = zarr.open_group(os.path.join(d, f'strip_{name}.zarr'), mode='w', zarr_format=2)
        lev = a
        for L in range(6):
            g.create_array(str(L), shape=lev.shape, chunks=(256, 256), dtype='u1', fill_value=0)[:] = lev
            h2, w2 = (lev.shape[0] + 1) // 2, (lev.shape[1] + 1) // 2
            p = np.pad(lev.astype(np.float32), ((0, lev.shape[0] % 2), (0, lev.shape[1] % 2)))
            lev = p.reshape(h2, 2, w2, 2).mean((1, 3)).astype(np.uint8)
    turns = [dict(turn=f'T{i:03d}', ring=f'L{i:03d}', x0=i * 1700, y0=10 * i, w=1700 if i < 2 else W0 - 3400, h=H0 - 30, flipped=i == 1) for i in range(3)]
    json.dump(dict(turns=turns, width=W0, height=H0, arm=1, px_um=9.362), open(os.path.join(d, 'layout.json'), 'w'))
    return ct, ink


def ref_raster(ops, shape):
    """Brute force: every cell centre tested against every alive mask op, in order (independent of server._raster)."""
    m = np.zeros(shape, np.uint8); yy, xx = np.mgrid[0:shape[0], 0:shape[1]]; X = (xx + 0.5) * S.MF; Y = (yy + 0.5) * S.MF
    for op in ops:
        v = 1 if op['mode'] == 'add' else 0
        if op['kind'] == 'rect':
            sel = (X >= min(op['x0'], op['x1'])) & (X <= max(op['x0'], op['x1'])) & (Y >= min(op['y0'], op['y1'])) & (Y <= max(op['y0'], op['y1']))
        else:
            p = np.asarray(op['pts'], float); r2 = op['r'] ** 2; sel = np.zeros(shape, bool)
            segs = [(p[0], p[0])] if len(p) == 1 else list(zip(p[:-1], p[1:]))
            for a, b in segs:
                d = b - a; L2 = float(d @ d)
                t = np.zeros_like(X) if L2 == 0 else np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / L2, 0, 1)
                sel |= (X - (a[0] + t * d[0])) ** 2 + (Y - (a[1] + t * d[1])) ** 2 <= r2
        m[sel] = v
    return m


class Srv:
    def __init__(self, strip_dir, annot_dir):
        self.strip = S.Strip(strip_dir); self.annot = S.Annotations(self.strip, annot_dir)
        self.httpd = S.ThreadingHTTPServer(('127.0.0.1', 0), S.Handler); self.httpd.strip, self.httpd.annot = self.strip, self.annot
        self.port = self.httpd.server_address[1]; threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
    def get(self, path):
        with urllib.request.urlopen(f'http://127.0.0.1:{self.port}{path}') as r: return r.status, r.read()
    def img(self, path):
        st, b = self.get(path)
        if st == 204: return np.zeros((512, 512, 4), np.uint8)              # 204 = nothing on this tile
        im = Image.open(io.BytesIO(b)); return np.asarray(im.convert('RGBA') if im.mode == 'P' else im)
    def post(self, path, obj):
        req = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', data=json.dumps(obj).encode(), headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req) as r: return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
    def stop(self): self.httpd.shutdown(); self.httpd.server_close()


def alive_mask_ops(A): return [A.ops[i] for i in A.order if A.alive[i] and A.ops[i]['kind'] in ('stroke', 'rect')]


def main():
    tmp = tempfile.mkdtemp(prefix='strip_annot_test_'); ok = 0
    def check(cond, msg):
        nonlocal ok
        if not cond: raise AssertionError(msg)
        ok += 1
    try:
        ct, ink = make_strip(tmp); ad = os.path.join(tmp, 'annot'); s = Srv(tmp, ad); A = s.annot
        info = json.loads(s.get('/api/info')[1]); check(info['width'] == W0 and info['height'] == H0 and info['levels'] == 6, 'info')
        e_lo, e_hi = np.percentile(ct[ct > 0], [1, 99.5])                # default CT window = full-resolution percentiles (not the 1/32 level's)
        check(abs(info['ct_lo'] - e_lo) <= 3 and abs(info['ct_hi'] - e_hi) <= 3, f'CT window from level 0 ({info["ct_lo"]}, {info["ct_hi"]}) vs ({e_lo:.0f}, {e_hi:.0f})')
        # --- image tiles
        lo, hi = 30, 220
        t = s.img(f'/tile/ct/0/1/0.png?lo={lo}&hi={hi}'); a = ct[0:512, 512:1024].astype(np.float32)
        exp = np.clip((a - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8); exp[ct[0:512, 512:1024] == 0] = 0
        check(t.shape == (512, 512) and np.array_equal(t, exp), 'ct tile values')
        e = s.img('/tile/ct/0/9/2.png'); check(e.shape == (H0 - 1024, W0 - 9 * 512), f'edge tile shape {e.shape}')
        t = s.img('/tile/ink/0/0/0.png?fl=0'); check(t.shape == (512, 512, 4) and np.array_equal(t[..., 3], ink[:512, :512]), 'ink alpha')
        for L in range(6):
            h, w = s.strip.level_shape(L); t = s.img(f'/tile/ct/{L}/0/0.png'); check(t.shape == (min(512, h), min(512, w)), f'level {L} tile shape')
        try: s.get('/tile/ct/0/99/0.png'); check(False, 'out of range tile must 404')
        except urllib.error.HTTPError as err: check(err.code == 404, '404')
        # --- mask ops vs brute force
        rng = random.Random(1); ops = []
        for k in range(25):
            if rng.random() < 0.6:
                n = rng.randint(1, 12); x, y = rng.uniform(0, W0), rng.uniform(0, H0); pts = []
                for _ in range(n): x += rng.uniform(-150, 150); y += rng.uniform(-80, 80); pts.append([x, y])
                op = dict(kind='stroke', mode='add' if rng.random() < 0.75 else 'remove', r=rng.uniform(1, 90), pts=pts)
            else:
                x0, y0 = rng.uniform(-100, W0), rng.uniform(-100, H0); op = dict(kind='rect', mode='add' if rng.random() < 0.7 else 'remove', x0=x0, y0=y0, x1=x0 + rng.uniform(5, 900), y1=y0 + rng.uniform(5, 400))
            c, j = s.post('/api/op', op)
            if op['kind'] == 'rect' and (op['x0'] >= W0 or op['y0'] >= H0): check(c == 400, 'rect outside strip rejected'); continue
            check(c == 200 and j['bbox'] is not None, f'op accepted {j}'); ops.append(op)
        check(np.array_equal(A.mask, ref_raster(alive_mask_ops(A), A.mask.shape)), 'mask == brute force after 25 ops')
        # --- undo: several steps, each compared with a fresh replay
        for k in range(6):
            c, j = s.post('/api/undo', {}); check(c == 200 and j['undone'] is not None, 'undo')
            check(np.array_equal(A.mask, ref_raster(alive_mask_ops(A), A.mask.shape)), f'mask == replay after undo {k}')
        # --- mask tiles at every level vs the mask array
        for L in range(6):
            f = 2 ** L; h, w = s.strip.level_shape(L)
            for ty in range(-(-h // 512)):
                for tx in range(-(-w // 512)):
                    t = s.img(f'/tile/mask/{L}/{tx}/{ty}.png?v=1')[..., 3] > 0
                    th, tw = min(512, h - ty * 512), min(512, w - tx * 512)
                    py, px = np.mgrid[0:th, 0:tw]; X0 = (tx * 512 + px) * f; Y0 = (ty * 512 + py) * f
                    if f <= S.MF: exp = A.mask[np.minimum(Y0 // S.MF, A.mh - 1), np.minimum(X0 // S.MF, A.mw - 1)] > 0
                    else:
                        k = f // S.MF; exp = np.zeros((th, tw), bool)
                        for dy in range(k):
                            for dx in range(k):
                                yy, xx = Y0 // S.MF + dy, X0 // S.MF + dx; inside = (yy < A.mh) & (xx < A.mw)
                                exp |= inside & (A.mask[np.minimum(yy, A.mh - 1), np.minimum(xx, A.mw - 1)] > 0)
                    check((t.shape == (th, tw) or not t.any()) and np.array_equal(t[:th, :tw], exp), f'mask tile L{L} {tx},{ty}')
        # --- boxes
        c, b1 = s.post('/api/op', dict(kind='box', cls='char', x0=1800.4, y0=300, x1=1700.2, y1=200)); check(c == 200, 'box add')
        c, b2 = s.post('/api/op', dict(kind='box', cls='noink', x0=10, y0=10, x1=60, y1=40)); check(c == 200, 'box2 add')
        bx = json.loads(s.get('/api/boxes')[1]); check(len(bx) == 2 and bx[0]['x0'] == 1700 and bx[0]['x1'] == 1800 and bx[0]['turn'] == 'T001', f'box normalised {bx[0]}')
        c, _ = s.post('/api/op', dict(kind='box_del', target=b1['id'])); check(c == 200 and len(json.loads(s.get('/api/boxes')[1])) == 1, 'box delete')
        c, _ = s.post('/api/op', dict(kind='box_del', target=b1['id'])); check(c == 400, 'double delete rejected')
        s.post('/api/undo', {}); check(len(json.loads(s.get('/api/boxes')[1])) == 2, 'undo delete restores')
        s.post('/api/undo', {}); bx = json.loads(s.get('/api/boxes')[1]); check(len(bx) == 1 and bx[0]['id'] == b1['id'], 'undo add removes newest box')
        # --- bad input
        for bad in (dict(kind='stroke', mode='add', r=0, pts=[[1, 1]]), dict(kind='stroke', mode='x', r=5, pts=[[1, 1]]), dict(kind='stroke', mode='add', r=5, pts=[]),
                    dict(kind='stroke', mode='add', r=5, pts=[[1, float('nan')]]), dict(kind='box', cls='other', x0=0, y0=0, x1=5, y1=5), dict(kind='nope'), dict(kind='box_del', target=99999)):
            c, j = s.post('/api/op', bad); check(c == 400 and 'error' in j, f'rejected {bad}')
        # --- concurrency: parallel strokes from 8 threads, then compare with replay
        def worker(seed):
            r = random.Random(seed)
            for _ in range(10): s.post('/api/op', dict(kind='stroke', mode='add' if r.random() < 0.7 else 'remove', r=r.uniform(2, 40), pts=[[r.uniform(0, W0), r.uniform(0, H0)] for _ in range(r.randint(1, 5))]))
        th = [threading.Thread(target=worker, args=(i,)) for i in range(8)]; [t.start() for t in th]; [t.join() for t in th]
        check(np.array_equal(A.mask, ref_raster(alive_mask_ops(A), A.mask.shape)), 'mask == replay after concurrent edits')
        mask_before = A.mask.copy(); boxes_before = A.boxes(); s.stop()
        # --- restart from the log (cache path and rebuild path), and a torn last line
        s2 = Srv(tmp, ad); check(np.array_equal(s2.annot.mask, mask_before) and s2.annot.boxes() == boxes_before, 'restart: same state (rebuild)'); s2.stop()
        s2.annot._save_cache(s2.annot.mask)
        s3 = Srv(tmp, ad); check(np.array_equal(s3.annot.mask, mask_before), 'restart: same state (cache)'); s3.stop()
        with open(os.path.join(ad, 'events.jsonl'), 'a') as f: f.write('{"t": "op", "id": 9999, "op": {"kind": "str')   # simulated crash mid-write
        s4 = Srv(tmp, ad); check(np.array_equal(s4.annot.mask, mask_before), 'torn line ignored')
        c, j = s4.post('/api/op', dict(kind='rect', mode='add', x0=0, y0=0, x1=50, y1=50)); check(c == 200, 'edits work after torn line'); s4.stop()
        lines = open(os.path.join(ad, 'events.jsonl')).read().splitlines(); check(all(l.startswith('{') for l in lines), 'log lines')
        check(json.loads(lines[-1])['op']['kind'] == 'rect', 'the op after the torn line is on its own, valid line')
        s5 = Srv(tmp, ad); A5 = s5.annot
        check(A5.mask[0:12, 0:12].all() and any(A5.ops[i]['kind'] == 'rect' and A5.ops[i]['x1'] == 50 for i in A5.order), 'op written after a torn line survives a restart')
        check(np.array_equal(A5.mask, ref_raster(alive_mask_ops(A5), A5.mask.shape)), 'replay after torn line + new op')
        mask_final = A5.mask.copy(); s5.stop()
        check(json.load(open(os.path.join(ad, 'layout_sig.json')))['sig'] == S.Strip(tmp).layout_signature()[0], 'layout signature recorded')
        # --- optional / partial ink: the same layout rebuilt with ink on some turns, or none, reuses the annotations
        lay0 = json.load(open(os.path.join(tmp, 'layout.json')))
        def variant(name, inked=None, drop_ink=False, **change):
            d = os.path.join(tmp, name); os.makedirs(d)
            for z in ('ct',) + (() if drop_ink else ('ink',)): os.symlink(os.path.join(tmp, f'strip_{z}.zarr'), os.path.join(d, f'strip_{z}.zarr'))
            lay = json.loads(json.dumps(lay0)); lay.update(change)
            if inked is not None: lay['inked_turns'] = inked
            json.dump(lay, open(os.path.join(d, 'layout.json'), 'w')); return d
        dp = variant('partial', inked=['T000']); sp = Srv(dp, ad); ip = json.loads(sp.get('/api/info')[1])
        check(np.array_equal(sp.annot.mask, mask_final), 'partial-ink rebuild of the same layout reuses the annotations')
        check(ip['has_ink'] and ip['inked'] == ['T000'], f'partial ink info {ip["inked"]}')
        exp_fl = np.percentile(ink[:, :1700][ct[:, :1700] > 0], 70)          # level-0 truth: p70 of the ink on T000's papyrus only
        check(abs(ip['ink_floor'] - exp_fl) <= 3, f'ink floor from the inked turns only, at full resolution ({ip["ink_floor"]} vs {exp_fl:.1f})')
        marked = S.Strip(dp); marked.arr['ink'] = [np.where(np.arange(W0)[None, :] < 1700, 7, 250).astype(np.uint8) * np.ones((H0, 1), np.uint8)]
        smp = marked.sample_level0('ink', [marked.turns[0]]); check(smp.size > 1000 and (smp == 7).all(), 'level-0 ink sample never leaves the inked turns')
        check(sp.img('/tile/ink/0/0/0.png?fl=0').shape == (512, 512, 4), 'partial ink tiles served'); sp.stop()
        for name, kw in (('ctonly', dict(drop_ink=True)), ('noinked', dict(inked=[]))):
            dc = variant(name, **kw); sc = Srv(dc, ad); ic = json.loads(sc.get('/api/info')[1])
            check(not ic['has_ink'] and ic['inked'] == [] and ic['levels'] == 6 and ic['ink_floor'] == 0, f'{name}: CT-only info')
            check(sc.img('/tile/ct/0/0/0.png').shape == (512, 512) and np.array_equal(sc.annot.mask, mask_final), f'{name}: CT tiles + annotations')
            for path in ('/tile/ink/0/0/0.png', '/overview/ink.png?w=100&h=10'):
                try: sc.get(path); check(False, f'{name}: {path} must 404')
                except urllib.error.HTTPError as err: check(err.code == 404, f'{name}: {path} 404')
            check(sc.get('/overview/ct.png?w=100&h=10')[0] == 200, f'{name}: CT overview'); sc.stop()
        # --- a strip with another layout must not open these annotations (they would land on the wrong turns)
        moved = [dict(t, y0=t['y0'] + 4) if t['turn'] == 'T001' else t for t in lay0['turns']]
        dm = variant('moved', turns=moved)
        try: S.Annotations(S.Strip(dm), ad); check(False, 'other layout must be refused')
        except SystemExit as e: check('another strip layout' in str(e), 'other layout refused')
        check(json.load(open(os.path.join(ad, 'layout_sig.json')))['sig'] == S.Strip(tmp).layout_signature()[0], 'refusal leaves the recorded layout alone')
        ae = os.path.join(tmp, 'annot_empty'); S.Annotations(S.Strip(tmp), ae); A6 = S.Annotations(S.Strip(dm), ae)
        check(json.load(open(os.path.join(ae, 'layout_sig.json')))['sig'] == A6.s.layout_signature()[0], 'an edit-free annotation folder follows a new layout')
        print(f'ALL TESTS PASSED ({ok} checks)')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
