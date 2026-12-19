#!/usr/bin/env python3
"""export.py STRIP_DIR [--annot DIR] [--out DIR] : per-turn export of the strip annotations (replayed from events.jsonl, exactly as the server).

For every turn in layout.json:
  OUT/<turn>_mask.png   uint8 0/255, one pixel per node of the FLATTENED turn mesh (turn render px / 4; rows = mesh rows, cols = mesh cols,
                        column order of the turn's own render, i.e. un-flipped if layout says the strip shows it flipped). 255 = masked out.
  OUT/boxes.json        every box with its class, strip px, turn, turn render px (u0, v0, u1, v1) and flattened-mesh nodes (= px / 4).
Turn render px (u, v) <-> strip px (X, Y):  X = x0 + (w - 1 - u if flipped else u),  Y = y0 + v   (layout.json).
Flattened node (i, j) = turn render px (4 i .. 4 i + 3, 4 j .. 4 j + 3); turns_flat/<turn>/_flatmap.npz maps nodes back to the unflattened
turn grid (si, sj) and turns/<turn>/src.npz to the source v2 level and column."""
import argparse, json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from server import Strip, Annotations, MF

ap = argparse.ArgumentParser(); ap.add_argument('strip'); ap.add_argument('--annot'); ap.add_argument('--out'); a = ap.parse_args()
S = Strip(a.strip); A = Annotations(S, a.annot or os.path.join(a.strip, 'annotations'), readonly=True)
out = a.out or os.path.join(A.dir, 'export'); os.makedirs(out, exist_ok=True)
summary = []
for t in S.turns:
    nh, nw = t['h'] // 4, t['w'] // 4                                          # flattened-mesh nodes
    i = np.arange(nh)[:, None]; j = np.arange(nw)[None, :]
    u = 4 * j + 2; v = 4 * i + 2                                               # node centre in turn render px
    X = t['x0'] + (t['w'] - 1 - u if t['flipped'] else u); Y = t['y0'] + v
    cy = np.clip(Y // MF, 0, A.mh - 1); cx = np.clip(X // MF, 0, A.mw - 1)
    m = (A.mask[cy, cx] > 0) & (Y < S.H) & (X < S.W)
    Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(out, f"{t['turn']}_mask.png"))
    summary.append(dict(turn=t['turn'], ring=t.get('ring'), nodes=[int(nh), int(nw)], masked_nodes=int(m.sum()), masked_frac=round(float(m.mean()), 4)))
boxes = []
for b in A.boxes():
    rec = dict(id=b['id'], cls=b['cls'], strip=[b['x0'], b['y0'], b['x1'], b['y1']], turns=[])
    for t in S.turns:                                                         # a box may straddle a turn border: one entry per turn
        X0, X1 = max(b['x0'], t['x0']), min(b['x1'], t['x0'] + t['w'])
        if X1 <= X0: continue
        ua, ub = X0 - t['x0'], X1 - t['x0']
        if t['flipped']: ua, ub = t['w'] - ub, t['w'] - ua
        v0, v1 = b['y0'] - t['y0'], b['y1'] - t['y0']
        rec['turns'].append(dict(turn=t['turn'], px=[int(ua), int(v0), int(ub), int(v1)], nodes=[ua / 4, v0 / 4, ub / 4, v1 / 4]))
    boxes.append(rec)
json.dump(dict(boxes=boxes, turns=summary, strip=os.path.abspath(a.strip), note=__doc__), open(os.path.join(out, 'boxes.json'), 'w'), indent=1)
print(f'EXPORT_OK {out}: {len(summary)} turn masks ({sum(s["masked_nodes"] for s in summary)} masked nodes), {len(boxes)} boxes '
      f'({sum(b["cls"] == "char" for b in boxes)} complete + {sum(b["cls"] == "charp" for b in boxes)} partial character, {sum(b["cls"] == "noink" for b in boxes)} no-ink)')
