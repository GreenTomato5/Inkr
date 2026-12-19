#!/usr/bin/env python3
"""test_labels.py : tests of the ink-label features (run: python3 test_labels.py): box_set edits / undo / replay, the label tiles against a
brute-force label of the synthetic strip at levels 0 and 2, the automatic cutoff, and migrate_annot.py onto a strip whose turns moved."""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server as S, labels3d as L3
from test_server import make_strip, Srv

ok = 0
def check(c, msg):
    global ok
    if not c: raise SystemExit(f'FAIL: {msg}')
    ok += 1


def main():
    tmp = tempfile.mkdtemp(); sd = os.path.join(tmp, 'strip'); ad = os.path.join(tmp, 'annot'); os.makedirs(sd)
    ct, ink = make_strip(sd)
    srv = Srv(sd, ad); srv.httpd.labels = S.LabelSvc(srv.strip, srv.annot, None)
    st, j = srv.post('/api/op', dict(kind='box', cls='char', x0=100, y0=100, x1=400, y1=300)); b1 = j['id']; check(st == 200, 'box')
    st, j = srv.post('/api/op', dict(kind='box', cls='charp', x0=1800, y0=200, x1=1950, y1=420, cut=180)); b2 = j['id']; check(st == 200, 'box with cut')
    st, j = srv.post('/api/op', dict(kind='box', cls='noink', x0=3500, y0=500, x1=3600, y1=600)); b3 = j['id']
    check(srv.post('/api/op', dict(kind='box_set', target=b1))[0] == 400, 'empty box_set refused')
    check(srv.post('/api/op', dict(kind='box_set', target=999, cls='char'))[0] == 400, 'unknown target refused')
    check(srv.post('/api/op', dict(kind='box_set', target=b1, cut=300))[0] == 400, 'cut out of range refused')
    check(srv.post('/api/op', dict(kind='box_set', target=b1, x0=5, x1=5, y0=1, y1=9))[0] == 400, 'empty rect refused')
    srv.post('/api/op', dict(kind='box_set', target=b1, cls='charp')); srv.post('/api/op', dict(kind='box_set', target=b1, x0=120, y0=90, x1=420, y1=310))
    srv.post('/api/op', dict(kind='box_set', target=b1, cut=150)); srv.post('/api/op', dict(kind='box_set', target=b1, cls='char'))
    B = {b['id']: b for b in json.loads(srv.get('/api/boxes')[1])}
    check(B[b1]['cls'] == 'char' and (B[b1]['x0'], B[b1]['y0'], B[b1]['x1'], B[b1]['y1']) == (120, 90, 420, 310) and B[b1]['cut'] == 150, f'box_set applied {B[b1]}')
    check(B[b2]['cut'] == 180, 'cut on creation')
    srv.post('/api/undo', {}); B = {b['id']: b for b in json.loads(srv.get('/api/boxes')[1])}
    check(B[b1]['cls'] == 'charp' and B[b1]['cut'] == 150, 'undo of the last box_set')
    srv.post('/api/op', dict(kind='box_set', target=b1, cls='char'))
    rb = {b['id']: b for b in L3.read_boxes(ad)}
    for i, b in B.items():
        check(all(rb[i][k] == b[k] for k in ('cls', 'x0', 'y0', 'x1', 'y1', 'cut')) or i == b1, f'read_boxes == server boxes ({i})')
    check(rb[b1]['cls'] == 'char', 'read_boxes sees the redo')
    # automatic cutoff
    used, auto = srv.httpd.labels.cut(dict(B[b2], cut=None))
    x0, y0, x1, y1 = B[b2]['x0'], B[b2]['y0'], B[b2]['x1'], B[b2]['y1']; pap = ct[y0:y1, x0:x1] > 0
    check(auto == max(srv.strip.ink_floor + 10, L3.otsu(ink[y0:y1, x0:x1][pap])), 'auto cut = max(floor + 10, Otsu)')
    j = json.loads(srv.get(f'/api/boxcut?box={b2}')[1]); check(j['used'] == 180 and j['cut'] == 180, 'boxcut endpoint (set)')
    # toolbar offset (12-18): a new box gets its own automatic cutoff + offset, fixed at creation; box_set cut_off changes only that box
    before = {b['id']: b['cut'] for b in json.loads(srv.get('/api/boxes')[1])}
    st, j = srv.post('/api/op', dict(kind='box', cls='char', x0=2100, y0=300, x1=2300, y1=520, cut_off=-20)); b3 = j['id']; check(st == 200, 'box with cut_off')
    a3 = srv.httpd.labels.cut(dict(x0=2100, y0=300, x1=2300, y1=520, cut=None))[1]
    cut3 = lambda: next(b for b in json.loads(srv.get('/api/boxes')[1]) if b['id'] == b3)['cut']
    check(cut3() == max(0, min(255, a3 - 20)), f'cut_off on creation = auto - 20 ({cut3()} vs {a3})')
    srv.post('/api/op', dict(kind='box_set', target=b3, cut_off=15)); check(cut3() == min(255, a3 + 15), 'box_set cut_off = auto + 15')
    srv.post('/api/op', dict(kind='box_set', target=b3, cut_off=0)); check(cut3() is None, 'box_set cut_off 0 = automatic')
    check(srv.post('/api/op', dict(kind='box_set', target=b3, cut_off=999))[0] == 400, 'cut_off out of range refused')
    st, j = srv.post('/api/op', dict(kind='box', cls='noink', x0=2400, y0=300, x1=2500, y1=400, cut_off=-30)); b4 = j['id']
    check(next(b for b in json.loads(srv.get('/api/boxes')[1]) if b['id'] == b4)['cut'] is None, 'no-ink box ignores cut_off')
    after = {b['id']: b['cut'] for b in json.loads(srv.get('/api/boxes')[1])}
    check(all(after[i] == c for i, c in before.items()), 'earlier boxes keep their cutoffs')
    for i in (b3, b4): srv.post('/api/op', dict(kind='box_del', target=i))
    # label tiles vs brute force
    boxes = json.loads(srv.get('/api/boxes')[1]); ref = np.zeros(ct.shape, np.uint8)
    for b in boxes:
        x0, y0, x1, y1 = b['x0'], b['y0'], b['x1'], b['y1']; p = ct[y0:y1, x0:x1] > 0; sub = ref[y0:y1, x0:x1]
        if b['cls'] == 'noink': sub[p] = np.maximum(sub[p], 1); continue
        c = b['cut'] if b['cut'] is not None else srv.httpd.labels.cut(b)[1]; isk = p & (ink[y0:y1, x0:x1] >= c)
        lab = np.zeros_like(sub); lab[isk] = 2
        if b['cls'] == 'char': lab[p & ~isk] = 1
        np.maximum(sub, lab, out=sub)
    col = {0: (0, 0, 0, 0), 1: S.LabelSvc.COL[1], 2: S.LabelSvc.COL[2]}
    for L in (0, 2):
        f = 2 ** L; h, w = srv.strip.level_shape(L)
        for ty in range(-(-h // S.T)):
            for tx in range(-(-w // S.T)):
                a = srv.img(f'/tile/lab/{L}/{tx}/{ty}.png?v=t')
                Y0, X0 = ty * S.T * f, tx * S.T * f; th, tw = a.shape[:2]
                R = ref[Y0:Y0 + th * f, X0:X0 + tw * f]; R = np.pad(R, ((0, th * f - R.shape[0]), (0, tw * f - R.shape[1])))
                R = R.reshape(th, f, tw, f).max((1, 3)) if f > 1 else R
                exp = np.zeros((th, tw, 4), np.uint8)
                for v, c in col.items(): exp[R == v] = c
                check(np.array_equal(a, exp), f'label tile L{L} {tx},{ty}')
    srv.stop()
    # migration onto a strip with an extra turn in front and rows moved down by 8
    sd2 = os.path.join(tmp, 'strip2'); shutil.copytree(sd, sd2); lay = json.load(open(os.path.join(sd2, 'layout.json')))
    for t in lay['turns']: t['x0'] += 300; t['y0'] += 8
    lay['turns'].insert(0, dict(turn='T999', ring='', x0=0, y0=0, w=300, h=100, flipped=False)); json.dump(lay, open(os.path.join(sd2, 'layout.json'), 'w'))
    sig = json.load(open(os.path.join(ad, 'layout_sig.json'))); check(len(sig['turns']) == 3, 'layout recorded')
    srv1 = Srv(sd, ad); srv1.post('/api/op', dict(kind='stroke', mode='add', r=20, pts=[[2000, 300], [2100, 320]])); srv1.stop()
    ad2 = os.path.join(tmp, 'annot2')
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'migrate_annot.py'), ad, sd2, ad2], capture_output=True, text=True)
    check(r.stdout.startswith('MIGRATE_OK'), f'migrate ran: {r.stdout} {r.stderr}')
    B2 = {b['id']: b for b in L3.read_boxes(ad2)}; B1 = {b['id']: b for b in L3.read_boxes(ad)}
    check(set(B2) == set(B1), 'all boxes carried')
    for i in B1: check((B2[i]['x0'] - B1[i]['x0'], B2[i]['y0'] - B1[i]['y0'], B2[i]['cls'], B2[i]['cut']) == (300, 8, B1[i]['cls'], B1[i]['cut']), f'box {i} moved with its turn')
    ev1 = [json.loads(l) for l in open(os.path.join(ad, 'events.jsonl'))]; ev2 = [json.loads(l) for l in open(os.path.join(ad2, 'events.jsonl'))]
    s1 = [e for e in ev1 if e.get('t') == 'op' and e['op']['kind'] == 'stroke'][-1]; s2 = next(e for e in ev2 if e.get('t') == 'op' and e['id'] == s1['id'])
    check([[x + 300, y + 8] for x, y in s1['op']['pts']] == s2['op']['pts'], 'stroke moved with its turn')
    check(sum(e.get('t') == 'undo' for e in ev2) == sum(e.get('t') == 'undo' for e in ev1), 'undo events carried')
    shutil.rmtree(tmp)
    print(f'ALL LABEL TESTS PASSED ({ok} checks)')


if __name__ == '__main__':
    main()
