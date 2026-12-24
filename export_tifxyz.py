#!/usr/bin/env python3
"""export_tifxyz.py STRIP_DIR ANNOT_DIR OUT_DIR [--name NAME] : one scroll's strip as ONE standard tifxyz segment + letter label masks (12-20).
  OUT/NAME/x.tif y.tif z.tif meta.json   the whole strip as one tifxyz (scale 0.25 = 4 voxels per node): node (i, j) is strip pixel
                                         (4 i, 4 j), i.e. every winding side by side as in the annotator; xyz bilinear from each winding's
                                         flattened mesh (strip.json 'flat'); -1 = no surface (gaps between windings, holes)
  OUT/NAME/NAME_complete_inklabels.tif   uint8 at the render resolution (strip pixels = 4 x the node grid): 255 = ink of COMPLETE letters
                                         (boxes 'char'), labelled exactly as inkr exports them (per-box cutoff, brush strokes not included)
  OUT/NAME/NAME_partial_inklabels.tif    the same for PARTIAL letters (boxes 'charp')
  OUT/NAME/NAME_complete_supervision.tif 255 where complete-letter boxes are labelled (ink or certain background): the region where the
                                         complete labels are trustworthy (partial boxes label ink only: no background)
  OUT/NAME/boxes.json                    every box (class, letter name, cutoff, strip px, winding)
  --painted (12-23, PHerc1451: letters drawn by hand with the ink brush, 'paint' ops):
  OUT/NAME/NAME_painted_inklabels.tif    255 = every hand-drawn ink stroke on the whole strip (plain manual labels, no boxes)
  OUT/NAME/NAME_painted_background.tif   255 = hand-painted background (brush 'bg')
  and boxes that contain hand-drawn ink take it as their label (ink = drawn ink; complete boxes: the rest of the papyrus in the box =
  background) instead of the ink-map cutoff; label-brush strokes still apply on top. boxes.json 'src' = 'painted' or 'cut'.
Masks are tiled BigTIFF (zlib), written tile by tile, so the full-size arrays never sit in memory."""
import argparse, json, os, sys, time
import numpy as np, tifffile
from scipy.ndimage import map_coordinates
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('strip'); ap.add_argument('annot'); ap.add_argument('out'); ap.add_argument('--name', default=None); ap.add_argument('--painted', action='store_true', help='hand-drawn ink brush strokes: own masks + box labels')
    a = ap.parse_args(); t0 = time.time()
    import server, labels3d
    S = server.Strip(a.strip); st, _ = server.strip_settings(a.strip); name = a.name or os.path.basename(a.strip.rstrip('/'))
    O = os.path.join(a.out, name); os.makedirs(O, exist_ok=True); H, W = S.H, S.W; hN, wN = -(-H // 4), -(-W // 4)
    flat = [f for f in (st.get('flat') or '').split(',') if f]
    # 1. one tifxyz on the strip grid (node = 4 strip px)
    XYZ = np.full((hN, wN, 3), -1, np.float32)
    for t in S.turns:
        md = next((f.format(T=t['turn']) for f in flat if os.path.exists(os.path.join(f.format(T=t['turn']), 'x.tif'))), None)
        if md is None: print('  no mesh for', t['turn'], flush=True); continue
        M = np.stack([tifffile.imread(os.path.join(md, f'{c}.tif')).astype(np.float32) for c in 'xyz'], -1); V = (M > 0).all(-1); ppn = float(t.get('px_per_node', 4.0))
        j0, j1 = -(-t['x0'] // 4), (t['x0'] + t['w'] - 1) // 4 + 1; i0, i1 = -(-t['y0'] // 4), (t['y0'] + t['h'] - 1) // 4 + 1
        jj, ii = np.meshgrid(np.arange(j0, j1), np.arange(i0, i1)); X, Y = jj * 4, ii * 4
        u = (t['x0'] + t['w'] - 1 - X) if t.get('flipped') else (X - t['x0']); v = Y - t['y0']; r, c = v / ppn, u / ppn
        ok = (r >= 0) & (c >= 0) & (r <= M.shape[0] - 1) & (c <= M.shape[1] - 1)
        r0 = np.clip(np.floor(r).astype(int), 0, M.shape[0] - 2); c0 = np.clip(np.floor(c).astype(int), 0, M.shape[1] - 2)
        ok &= V[r0, c0] & V[r0 + 1, c0] & V[r0, c0 + 1] & V[r0 + 1, c0 + 1]
        for k in range(3):
            val = map_coordinates(M[..., k], [r, c], order=1, mode='nearest'); sub = XYZ[i0:i1, j0:j1, k]; sub[ok] = val[ok]
    for k, ch in enumerate('xyz'): tifffile.imwrite(os.path.join(O, f'{ch}.tif'), XYZ[..., k], bigtiff=True, compression='zlib')
    nvalid = int((XYZ[..., 0] > 0).sum()); del XYZ
    json.dump(dict(type='seg', uuid=name, format='tifxyz', scale=[0.25, 0.25], volume=st.get('ct_url'), scroll=st.get('scroll'),
                   note=f'export_tifxyz.py: the whole annotator strip {os.path.basename(a.strip.rstrip("/"))} as one segment ({len(S.turns)} windings side by side); '
                        f'node (i, j) = strip pixel (4 i, 4 j); labels at the strip pixel resolution'), open(os.path.join(O, 'meta.json'), 'w'), indent=1)
    print(f'tifxyz {hN} x {wN} nodes, {nvalid} valid, {time.time() - t0:.0f} s', flush=True)
    # 2. labels of every box, as inkr labels them (label2d: 2 ink, 1 background)
    TS = 1024; PT = {}                                         # painted strokes: sparse TSxTS tiles, 1 ink / 2 bg / 0 none (inkr's paint raster)
    if a.painted:
        pops, palive, porder = {}, {}, []
        for line in open(os.path.join(a.annot, 'events.jsonl')):
            try: ev = json.loads(line)
            except ValueError: continue
            if ev.get('t') == 'op' and ev['op'].get('kind') == 'paint': i = int(ev['id']); pops[i] = ev['op']; palive[i] = True; porder.append(i)
            elif ev.get('t') == 'undo' and int(ev['id']) in palive: palive[int(ev['id'])] = False
        for i in porder:
            if not palive[i]: continue
            op = pops[i]; val = {'ink': 1, 'bg': 2}.get(op['mode'], 0); r = float(op['r']); p = np.asarray(op['pts'], float).reshape(-1, 2)
            for A_, B_ in ([(p[0], p[0])] if len(p) == 1 else list(zip(p[:-1], p[1:]))):
                x0_, x1_ = max(0, int(np.floor(min(A_[0], B_[0]) - r))), min(W, int(np.ceil(max(A_[0], B_[0]) + r)) + 1)
                y0_, y1_ = max(0, int(np.floor(min(A_[1], B_[1]) - r))), min(H, int(np.ceil(max(A_[1], B_[1]) + r)) + 1)
                if x1_ <= x0_ or y1_ <= y0_: continue
                X = (np.arange(x0_, x1_) + 0.5)[None, :]; Y = (np.arange(y0_, y1_) + 0.5)[:, None]; d = B_ - A_; L2 = float(d @ d)
                t_ = np.zeros_like(X * Y) if L2 == 0 else np.clip(((X - A_[0]) * d[0] + (Y - A_[1]) * d[1]) / L2, 0, 1)
                hit = (X - (A_[0] + t_ * d[0])) ** 2 + (Y - (A_[1] + t_ * d[1])) ** 2 <= r * r
                for ty in range(y0_ // TS * TS, y1_, TS):
                    for tx in range(x0_ // TS * TS, x1_, TS):
                        ya, yb, xa, xb = max(ty, y0_), min(ty + TS, y1_), max(tx, x0_), min(tx + TS, x1_)
                        if yb <= ya or xb <= xa: continue
                        if val == 0 and (ty, tx) not in PT: continue
                        T_ = PT.setdefault((ty, tx), np.zeros((TS, TS), np.uint8)); h_ = hit[ya - y0_:yb - y0_, xa - x0_:xb - x0_]
                        T_[ya - ty:yb - ty, xa - tx:xb - tx][h_] = val
        print(f'painted: {sum(1 for i in porder if palive[i])} strokes, {sum(int((t == 1).sum()) for t in PT.values())} ink px, {sum(int((t == 2).sum()) for t in PT.values())} background px', flush=True)
    def painted(y0, y1, x0, x1):
        out = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for (ty, tx), T_ in PT.items():
            ya, yb, xa, xb = max(ty, y0), min(ty + TS, y1), max(tx, x0), min(tx + TS, x1)
            if yb > ya and xb > xa: out[ya - y0:yb - y0, xa - x0:xb - x0] = T_[ya - ty:yb - ty, xa - tx:xb - tx]
        return out
    boxes = labels3d.read_boxes(a.annot); crops = {'char': [], 'charp': []}; recs = []
    for b in boxes:
        if b['cls'] not in crops: continue
        cut = b.get('cut') if b.get('cut') is not None else labels3d.box_cut(S, b)[0]
        bx0, by0, bx1, by1 = (int(b[k]) for k in ('x0', 'y0', 'x1', 'y1')); pb = painted(by0, by1, bx0, bx1) if PT else None
        if pb is not None and (pb == 1).any():                 # hand-drawn letter: the drawn ink is the label
            ct_ = np.asarray(S.arr['ct'][0][by0:by1, bx0:bx1]); pap = ct_ > 0; lab = np.zeros(pap.shape, np.uint8)
            if b['cls'] == 'char': lab[pap] = 1
            lab[pb == 2] = 1; lab[pb == 1] = 2
            if b.get('paint'): labels3d.paint_strokes(lab, pap, b['paint'], bx0, by0)
            b['src'] = 'painted'
        else: lab = labels3d.label2d(S, b, cut=cut)
        crops[b['cls']].append((b['y0'], b['x0'], lab))
        t = next((t for t in S.turns if t['x0'] <= (b['x0'] + b['x1']) / 2 < t['x0'] + t['w']), None)
        recs.append(dict(id=b['id'], cls=b['cls'], name=b.get('name'), src=b.get('src', 'cut'), cut=float(cut) if cut is not None else None, strip_box=[b['x0'], b['y0'], b['x1'], b['y1']], winding=t['turn'] if t else None,
                         ink_px=int((lab == 2).sum()), background_px=int((lab == 1).sum())))
    json.dump(dict(strip=os.path.basename(a.strip.rstrip('/')), classes=dict(char='complete letter', charp='partial letter'), boxes=recs), open(os.path.join(O, 'boxes.json'), 'w'), indent=1)
    def tiles(items, want):
        for ty in range(0, H, TS):
            for tx in range(0, W, TS):
                blk = np.zeros((TS, TS), np.uint8)
                for y0, x0, lab in items:
                    h, w = lab.shape
                    if y0 >= ty + TS or y0 + h <= ty or x0 >= tx + TS or x0 + w <= tx: continue
                    ya, yb = max(ty, y0), min(ty + TS, y0 + h); xa, xb = max(tx, x0), min(tx + TS, x0 + w)
                    sub = lab[ya - y0:yb - y0, xa - x0:xb - x0]; dst = blk[ya - ty:yb - ty, xa - tx:xb - tx]
                    dst[np.isin(sub, want)] = 255
                yield blk
    for cls, fn, want in (('char', 'complete_inklabels', [2]), ('charp', 'partial_inklabels', [2]), ('char', 'complete_supervision', [1, 2])):
        tifffile.imwrite(os.path.join(O, f'{name}_{fn}.tif'), tiles(crops[cls], want), shape=(H, W), dtype=np.uint8, tile=(TS, TS), bigtiff=True, compression='zlib')
        print(f'  {fn}: {len(crops[cls])} boxes', flush=True)
    if a.painted:
        def ptiles(v):
            for ty in range(0, H, TS):
                for tx in range(0, W, TS):
                    T_ = PT.get((ty, tx)); yield (np.where(T_ == v, 255, 0).astype(np.uint8) if T_ is not None else np.zeros((TS, TS), np.uint8))
        for v, fn in ((1, 'painted_inklabels'), (2, 'painted_background')):
            tifffile.imwrite(os.path.join(O, f'{name}_{fn}.tif'), ptiles(v), shape=(H, W), dtype=np.uint8, tile=(TS, TS), bigtiff=True, compression='zlib'); print(f'  {fn}: written', flush=True)
    print(f'EXPORT_TIFXYZ_OK {O}: {len(recs)} boxes ({len(crops["char"])} complete, {len(crops["charp"])} partial), {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
