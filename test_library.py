#!/usr/bin/env python3
"""test_library.py : the data library (dataset.py) and the label brush (12-19) on a synthetic segment, no network.
A drop folder with a tifxyz mesh + CT + ink + 3-level labels -> import -> starter boxes from the labels -> 2D labels equal the import ->
brush strokes (ink / bg / erase) change exactly the painted pixels, in order -> .twill round trip reproduces the labels exactly."""
import json, os, shutil, sys, tempfile
import numpy as np, tifffile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dataset as DS, trillwill
from labels3d import label2d, replay_boxes
from server import Strip, Annotations

ok = 0
def check(c, msg):
    global ok
    if not c: raise SystemExit(f'FAILED: {msg}')
    ok += 1

tmp = tempfile.mkdtemp(prefix='annot_lib_test_'); lib0, inbox0 = DS.LIB, DS.INBOX
DS.LIB = os.path.join(tmp, 'library'); DS.INBOX = os.path.join(DS.LIB, 'inbox')
try:
    rng = np.random.default_rng(0); Hn, Wn, ppn = 40, 70, 4; h, w = Hn * ppn, Wn * ppn
    src = os.path.join(tmp, 'drop', 'segA'); md = os.path.join(src, 'segA.tifxyz'); os.makedirs(md)
    r, c = np.mgrid[0:Hn, 0:Wn].astype(np.float32)
    for k, a in zip('xyz', (1000 + 4 * c, 2000 + 0 * c, 3000 + 4 * r)): tifffile.imwrite(f'{md}/{k}.tif', a)
    json.dump(dict(format='tifxyz', type='seg', scale=[0.25, 0.25]), open(f'{md}/meta.json', 'w'))
    ct = rng.integers(60, 200, (h, w)).astype(np.uint8); ct[:, :8] = 0                          # a strip with no papyrus
    ink = rng.integers(0, 255, (h, w)).astype(np.uint8)
    lab = np.zeros((h, w), np.uint8); lab[20:60, 30:90] = 128; lab[30:50, 40:70] = 255; lab[100:140, 150:260] = 128; lab[110:120, 160:180] = 255
    lab[ct == 0] = 0
    tifffile.imwrite(f'{src}/segA_ct.tif', ct); tifffile.imwrite(f'{src}/segA_ink.tif', ink); tifffile.imwrite(f'{src}/segA_inklabels.tif', lab)
    sc = DS.scan(os.path.join(tmp, 'drop'))
    check(len(sc['meshes']) == 1 and sc['meshes'][0]['name'] == 'segA', 'scan finds the mesh (named without .tifxyz)')
    check(set(sc['meshes'][0]['images']) == {'ct', 'ink', 'labels'}, f'scan finds ct / ink / labels: {sc["meshes"][0]["images"]}')
    ds = DS.import_dataset(os.path.join(tmp, 'drop'), 'testset', 'PHercTest', 'none', log=lambda m: None)
    check(ds['starter_boxes'] == 2, f'two labelled regions -> two starter boxes ({ds["starter_boxes"]})')
    S = Strip(os.path.join(DS.LIB, 'testset', 'strip')); A = Annotations(S, os.path.join(DS.LIB, 'testset', 'annotations'))
    check(S.limp is not None and S.has_ink and len(S.turns) == 1 and abs(S.turns[0]['px_per_node'] - 4) < 1e-6, 'strip with imported labels, ink, 4 px per node')
    bx = A.boxes(); check(all(b['src'] == 'labels' and b['cls'] == 'char' for b in bx), 'starter boxes: complete, from the imported labels')
    want = np.where(lab == 255, 2, np.where(lab == 128, 1, 0))
    got = np.zeros_like(want)
    for b in bx: L = label2d(S, b); sub = got[b['y0']:b['y1'], b['x0']:b['x1']]; np.maximum(sub, L, out=sub)
    check(np.array_equal(got, want), f'2D labels of the boxes = the imported labels ({int((got != want).sum())} px differ)')
    b0 = min(bx, key=lambda b: b['x0'])                                                       # the box around lab[20:60, 30:90]
    A.apply(dict(kind='lstroke', mode='ink', r=3, pts=[[60, 25], [60, 35]]))
    A.apply(dict(kind='lstroke', mode='erase', r=2, pts=[[45, 40]]))
    A.apply(dict(kind='lstroke', mode='bg', r=2.5, pts=[[60, 30]]))
    b0 = next(b for b in A.boxes() if b['id'] == b0['id']); check(len(b0['paint']) == 3, 'three strokes attached to the box they cross')
    L = label2d(S, b0); y0, x0 = b0['y0'], b0['x0']
    yy, xx = np.mgrid[y0:b0['y1'], x0:b0['x1']] + 0.5
    capsule = lambda ax, ay, bx_, by, r: (lambda t: (xx - (ax + t * (bx_ - ax))) ** 2 + (yy - (ay + t * (by - ay))) ** 2 <= r * r)(np.clip(((xx - ax) * (bx_ - ax) + (yy - ay) * (by - ay)) / max((bx_ - ax) ** 2 + (by - ay) ** 2, 1e-9), 0, 1))
    m_ink, m_er, m_bg = capsule(60, 25, 60, 35, 3), capsule(45, 40, 45, 40, 2), capsule(60, 30, 60, 30, 2.5)
    exp = want[y0:b0['y1'], x0:b0['x1']].copy(); pap = ct[y0:b0['y1'], x0:b0['x1']] > 0
    exp[m_ink & pap] = 2; exp[m_er] = 0; exp[m_bg & pap] = 1
    check(np.array_equal(L, exp), f'strokes applied in order, pixel-exact ({int((L != exp).sum())} px differ)')
    check(A.undo()['kind'] == 'lstroke' and len(next(b for b in A.boxes() if b['id'] == b0['id'])['paint']) == 2, 'undo removes the last stroke')
    try: A.apply(dict(kind='lstroke', mode='paint', r=3, pts=[[1, 1]])); check(False, 'bad stroke mode refused')
    except AssertionError: check(True, '')
    A.apply(dict(kind='box_set', target=b0['id'], src='cut')); check(next(b for b in A.boxes() if b['id'] == b0['id'])['src'] == 'cut', 'box source switches to the ink cutoff')
    A.undo(); A.undo(); A.undo()                                                                # box_set, erase, ink: back to the imported labels
    A.apply(dict(kind='box_set', target=b0['id'], name=' α? ')); check(next(b for b in A.boxes() if b['id'] == b0['id'])['name'] == 'α?', 'letter name set (trimmed)')
    try: A.apply(dict(kind='box_set', target=b0['id'], name='x' * 25)); check(False, 'long name refused')
    except AssertionError: check(True, '')
    f = os.path.join(tmp, 'x.twill'); man = trillwill.write(f, S, A.boxes(), label2d, lambda b: (None, None), mesh_dir=lambda T: os.path.join(DS.LIB, 'testset', 'meshes', T))
    check(man['turns']['segA']['ink_px'] == int((want == 2).sum()), '.twill manifest ink count')
    check(any(b.get('name') == 'α?' for b in man['boxes']), 'letter name in the .twill box records')
    out = os.path.join(tmp, 'rt'); trillwill.to_tifs(f, out)
    sg = next(x for x in json.load(open(f'{out}/segments.json'))['segments'] if x.endswith('segA'))          # villa layout: <scroll>_<turn>/<seg>_<kind>.tif
    check(np.array_equal(tifffile.imread(f'{out}/{sg}/{sg}_inklabels.tif') > 0, want == 2) and np.array_equal(tifffile.imread(f'{out}/{sg}/{sg}_supervision_mask.tif') > 0, want > 0),
          '.twill -> tifs reproduces ink and labelled area exactly')
    ds2 = DS.import_dataset(f, 'again', 'PHercTest', 'none', log=lambda m: None)
    check(ds2['starter_boxes'] == 2 and os.path.isdir(os.path.join(DS.LIB, 'again', 'unpacked')), 'a .twill imports as a dataset again')
    try: DS.import_dataset(os.path.join(tmp, 'drop'), 'testset', 'PHercTest', 'none', log=lambda m: None); check(False, 'refuses to overwrite annotations')
    except ValueError: check(True, '')
    print(f'ALL LIBRARY TESTS PASSED ({ok} checks)')
finally:
    DS.LIB, DS.INBOX = lib0, inbox0; shutil.rmtree(tmp, ignore_errors=True)
