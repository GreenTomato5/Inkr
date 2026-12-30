#!/usr/bin/env python3
"""trillwill.py : ink-label exchange files of the strip annotator (12-19).

Both formats are plain zip files (open with any unzip; members are .json, .png and .npy), so no special code is needed to read them.

.twill  2D labels on the flattened turn images (for 2D models that take the projections), per labelled turn:
  manifest.json            format, version, scroll / strip / scan, label convention, boxes (name = the letter, class, cutoff, strip box, turn box), per turn:
                           turn image size, crop, strip placement (x0, y0, flipped), px_per_node, mesh crop, sources
  labels/<T>/<box>.png     label of each box (+32 px margin; placement in manifest turns[T].tiles): 255 ink, 128 background, 0 unlabelled
  ct/<T>/<box>.png, ink/<T>/<box>.png  the CT and ink-prediction images the labels were drawn on (same crops)
  mesh/<T>/{x,y,z}.npy     the flattened mesh nodes under the crop (float32 voxel xyz, -1 = no surface) + mesh/<T>/meta.json:
                           with the scan URL this re-renders the surface-volume layers (vc_render_tifxyz) for training
.trill  3D labels in the scan's voxel grid (level 0):
  manifest.json            as above + volume URL, voxel size, labels3d version and parameters, voxel bbox (zyx, inclusive-exclusive)
  zyx.npy (int32, n x 3), v.npy (uint8: 1 ink, 0 background)   every labelled voxel
  plus everything of the .twill (labels/, ct/, ink/, mesh/), so one .trill holds both views.

Reconstruct:  python3 trillwill.py to-tifs FILE OUT_DIR
  .twill/.trill -> villa's segment folders: OUT/<scroll>_<T>/<scroll>_<T>_inklabels.tif (255 ink, full turn size), <..>_supervision_mask.tif
                   (255 = labelled ink or background), ct.tif, ink.tif, + OUT/segments.json,
                   mesh/ (tifxyz: x.tif y.tif z.tif meta.json, full turn grid, -1 outside the crop)
  .trill        -> OUT/labels_zyx.tif (uint8 volume crop: 2 ink, 1 background, 0 none) + OUT/origin.json (z0, y0, x0, voxel size, URL)
"""
import io, json, os, sys, time, zipfile
import numpy as np, tifffile
from PIL import Image

FORMAT_VERSION = 1
MARGIN = 32                                    # px around the labelled area of a turn


def _png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, 'PNG', optimize=False, compress_level=6); return b.getvalue()


def _npy(a):
    b = io.BytesIO(); np.save(b, a); return b.getvalue()


def turn_labels(strip, boxes, label2d, cut):
    """Per turn: full-size label (0 none, 1 bg, 2 ink) in turn-image px, plus the box records. label2d / cut: labels3d / server functions."""
    T = {t['turn']: t for t in strip.turns}; out, recs, strokes = {}, [], {}
    for b in boxes:
        if b['cls'] == 'note': continue                                    # comment boxes carry no label
        t = T.get(b.get('turn')) or next((u for u in strip.turns if u['x0'] <= b['x0'] < u['x0'] + u['w']), None)
        if t is None: continue
        c = cut(b) if b['cls'] != 'noink' and b.get('src', 'cut') == 'cut' else None
        if isinstance(c, (tuple, list)): c = c[0]                            # LabelSvc.cut -> (cutoff, source)
        lab = label2d(strip, b, cut=c)                                       # strip px crop: 2 ink, 1 background, 0 none
        if t['turn'] not in out: out[t['turn']] = np.zeros((t['h'], t['w']), np.uint8)
        L = out[t['turn']]; ys = np.arange(b['y0'], b['y1']) - t['y0']; xs = np.arange(b['x0'], b['x1']) - t['x0']
        if t['flipped']: xs = t['w'] - 1 - xs
        okY = (ys >= 0) & (ys < t['h']); okX = (xs >= 0) & (xs < t['w'])
        sub = lab[np.ix_(okY, okX)]; yy, xx = np.ix_(ys[okY], xs[okX]); L[yy, xx] = np.maximum(L[yy, xx], sub)
        tx = sorted(int(v) for v in xs[okX][[0, -1]]) if okX.any() else [0, 0]
        recs.append(dict(id=b['id'], name=b.get('name'), cls=b['cls'], cut=None if c is None else float(c), turn=t['turn'], src=b.get('src', 'cut'), painted_strokes=len(b.get('paint') or []),
                         strip_box=[b['x0'], b['y0'], b['x1'], b['y1']],
                         turn_box=[tx[0], int(ys[okY][0]) if okY.any() else 0, tx[1] + 1, int(ys[okY][-1]) + 1 if okY.any() else 0],
                         ink_px=int((sub == 2).sum()), bg_px=int((sub == 1).sum()), cut_set=b.get('cut')))
        for pnt in b.get('paint') or []:                                     # 3D label-brush strokes, in turn px (u, v): survive a re-laid-out strip
            if pnt['id'] in strokes: continue
            uv = [[(t['w'] - 1 - (X - t['x0'])) if t['flipped'] else (X - t['x0']), Y - t['y0']] for X, Y in pnt['pts']]
            strokes[pnt['id']] = dict(id=pnt['id'], turn=t['turn'], mode=pnt['mode'], r=pnt['r'], pts_turn=[[round(float(a), 1), round(float(c), 1)] for a, c in uv])
    turn_labels.strokes = list(strokes.values())
    return out, recs


def write(path, strip, boxes, label2d, cut, mesh_dir=None, info=None, vox=None, painted=None):
    """Write a .twill (vox None) or .trill (vox = dict(zyx, v, params...)) file. strip: server.Strip (turns, arr['ct'/'ink'] level 0).
    painted (ink brush): dict(turns={T: bool (h, w) turn px}, strokes=[(id, op)]) -> certain ink, written as one extra tile per turn
    (labels/<T>/painted.png, ct/ and ink/ crops alike; manifest turns[T].tiles box 'painted') + manifest paint_strokes in turn px."""
    t0 = time.time(); labs, recs = turn_labels(strip, boxes, label2d, cut); T = {t['turn']: t for t in strip.turns}
    P = dict((painted or {}).get('turns') or {}); PB = (painted or {}).get('bg') or {}
    for name, M in P.items():                                                # painted ink overrides background (assignment, as in the strip)
        if name not in labs: labs[name] = np.zeros(M.shape, np.uint8)
        labs[name][M] = 2
    for name, M in PB.items():                                               # 12-22 negative brush: certain background (ink and negative never overlap)
        if name not in labs: labs[name] = np.zeros(M.shape, np.uint8)
        labs[name][M] = 1
        P[name] = (P[name] | M) if name in P else M                          # the painted tile covers both
    pstrokes = []
    for i, o in (painted or {}).get('strokes') or []:
        t = next((u for u in strip.turns if u['x0'] <= o['pts'][0][0] < u['x0'] + u['w']), None)
        if t is None: continue
        uv = [[(t['w'] - 1 - (X - t['x0'])) if t['flipped'] else (X - t['x0']), Y - t['y0']] for X, Y in o['pts']]
        pstrokes.append(dict(id=i, turn=t['turn'], mode=o['mode'], r=o['r'], pts_turn=[[round(float(a), 1), round(float(c), 1)] for a, c in uv]))
    man = dict(format='trill' if vox is not None else 'twill', format_version=FORMAT_VERSION, made=time.strftime('%Y-%m-%d %H:%M:%S'),
               label_values=dict(ink=255, background=128, unlabelled=0), boxes=recs, strokes=getattr(turn_labels, 'strokes', []), paint_strokes=pstrokes,
               turns={}, **(info or {}))
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, L in labs.items():
            t = T[name]; yy, xx = np.nonzero(L)
            if not len(yy): continue
            y0, y1 = max(0, yy.min() - MARGIN), min(t['h'], yy.max() + 1 + MARGIN); x0, x1 = max(0, xx.min() - MARGIN), min(t['w'], xx.max() + 1 + MARGIN)
            tiles = []                                                       # one crop per box (+ margin): small files, nothing outside the boxes
            for r_ in (r for r in recs if r['turn'] == name):
                bx0, by0, bx1, by1 = r_['turn_box']; ty0, ty1 = max(0, by0 - MARGIN), min(t['h'], by1 + MARGIN); tx0, tx1 = max(0, bx0 - MARGIN), min(t['w'], bx1 + MARGIN)
                if ty1 <= ty0 or tx1 <= tx0: continue
                k_ = f'{name}/{r_["id"]}'; tiles.append(dict(box=r_['id'], yx_hw=[int(ty0), int(tx0), int(ty1 - ty0), int(tx1 - tx0)]))
                z.writestr(f'labels/{k_}.png', _png(np.choose(L[ty0:ty1, tx0:tx1], [0, 128, 255]).astype(np.uint8)))
                sx0, sx1 = (t['x0'] + t['w'] - tx1, t['x0'] + t['w'] - tx0) if t['flipped'] else (t['x0'] + tx0, t['x0'] + tx1)
                for k in ('ct', 'ink'):                                      # strip crops back in turn orientation
                    if k not in strip.arr: continue
                    a = np.asarray(strip.arr[k][0][t['y0'] + ty0:t['y0'] + ty1, sx0:sx1])
                    z.writestr(f'{k}/{k_}.png', _png(a[:, ::-1] if t['flipped'] else a))
            if name in P and P[name].any():                                  # the ink brush: one tile around all painted ink of the turn
                py, px = np.nonzero(P[name]); ty0, ty1 = max(0, py.min() - MARGIN), min(t['h'], py.max() + 1 + MARGIN)
                tx0, tx1 = max(0, px.min() - MARGIN), min(t['w'], px.max() + 1 + MARGIN); k_ = f'{name}/painted'
                tiles.append(dict(box='painted', yx_hw=[int(ty0), int(tx0), int(ty1 - ty0), int(tx1 - tx0)], painted_px=int(P[name].sum())))
                z.writestr(f'labels/{k_}.png', _png(np.choose(L[ty0:ty1, tx0:tx1], [0, 128, 255]).astype(np.uint8)))
                sx0, sx1 = (t['x0'] + t['w'] - tx1, t['x0'] + t['w'] - tx0) if t['flipped'] else (t['x0'] + tx0, t['x0'] + tx1)
                for k in ('ct', 'ink'):
                    if k not in strip.arr: continue
                    a = np.asarray(strip.arr[k][0][t['y0'] + ty0:t['y0'] + ty1, sx0:sx1])
                    z.writestr(f'{k}/{k_}.png', _png(a[:, ::-1] if t['flipped'] else a))
            rec = dict(image_hw=[t['h'], t['w']], crop_yx_hw=[int(y0), int(x0), int(y1 - y0), int(x1 - x0)], tiles=tiles, strip_x0=t['x0'], strip_y0=t['y0'],
                       flipped=t['flipped'], px_per_node=t['px_per_node'], ink_px=int((L == 2).sum()), bg_px=int((L == 1).sum()))
            md = mesh_dir(name) if mesh_dir else None
            if md and os.path.exists(os.path.join(md, 'x.tif')):
                ppn = t['px_per_node']; X = [tifffile.imread(os.path.join(md, f'{c}.tif')) for c in 'xyz']; hN, wN = X[0].shape
                r0, r1 = max(0, int(y0 / ppn) - 2), min(hN, int(np.ceil(y1 / ppn)) + 2); c0, c1 = max(0, int(x0 / ppn) - 2), min(wN, int(np.ceil(x1 / ppn)) + 2)
                for c, A in zip('xyz', X): z.writestr(f'mesh/{name}/{c}.npy', _npy(A[r0:r1, c0:c1].astype(np.float32)))
                mm = json.load(open(os.path.join(md, 'meta.json'))) if os.path.exists(os.path.join(md, 'meta.json')) else {}
                z.writestr(f'mesh/{name}/meta.json', json.dumps(mm, indent=1))
                rec.update(mesh_source=os.path.abspath(md), mesh_grid_hw=[hN, wN], mesh_crop_rc=[r0, c0, r1 - r0, c1 - c0])
            man['turns'][name] = rec
        if vox is not None:
            zyx = np.asarray(vox['zyx'], np.int32); v = np.asarray(vox['v'], np.uint8)
            z.writestr('zyx.npy', _npy(zyx)); z.writestr('v.npy', _npy(v))
            man.update(voxels=dict(n=int(len(v)), ink=int((v == 1).sum()), background=int((v == 0).sum()),
                                   bbox_zyx=[[int(a) for a in zyx.min(0)], [int(a) + 1 for a in zyx.max(0)]] if len(v) else None,
                                   values=dict(ink=1, background=0)), **{k: vox[k] for k in vox if k not in ('zyx', 'v')})
        man['seconds'] = round(time.time() - t0, 1); z.writestr('manifest.json', json.dumps(man, indent=1))
    return man


def to_tifs(path, out):
    """Rebuild full-size tifs (and the 3D label crop for a .trill) from a .twill / .trill."""
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        man = json.loads(z.read('manifest.json')); names = set(z.namelist())
        rd = lambda n: np.array(Image.open(io.BytesIO(z.read(n))))
        scroll = str(man.get('scroll') or 'segment').replace(' ', '_'); segs = []
        for T, r in man['turns'].items():
            seg = f'{scroll}_{T}'; segs.append(seg)                       # villa: one folder per segment, labels named <seg>_<kind>.tif
            d = os.path.join(out, seg); os.makedirs(d, exist_ok=True); H, W = r['image_hw']; y0, x0, h, w = r['crop_yx_hw']
            L = np.zeros((H, W), np.uint8); A = {k: np.zeros((H, W), np.uint8) for k in ('ct', 'ink')}
            for tl in r['tiles']:
                ty, tx, th, tw = tl['yx_hw']; k_ = f'{T}/{tl["box"]}'
                L[ty:ty + th, tx:tx + tw] = np.maximum(L[ty:ty + th, tx:tx + tw], rd(f'labels/{k_}.png'))
                for k in A:
                    if f'{k}/{k_}.png' in names: A[k][ty:ty + th, tx:tx + tw] = rd(f'{k}/{k_}.png')
            tifffile.imwrite(f'{d}/{seg}_inklabels.tif', np.where(L == 255, 255, 0).astype(np.uint8), compression='zlib')
            tifffile.imwrite(f'{d}/{seg}_supervision_mask.tif', np.where(L > 0, 255, 0).astype(np.uint8), compression='zlib')
            for k in A:
                if A[k].any(): tifffile.imwrite(f'{d}/{k}.tif', A[k], compression='zlib')
            if 'mesh_crop_rc' in r:
                md = f'{d}/mesh'; os.makedirs(md, exist_ok=True); hN, wN = r['mesh_grid_hw']; r0, c0, rh, cw = r['mesh_crop_rc']
                for c in 'xyz':
                    A = np.full((hN, wN), -1, np.float32); A[r0:r0 + rh, c0:c0 + cw] = np.load(io.BytesIO(z.read(f'mesh/{T}/{c}.npy'))); tifffile.imwrite(f'{md}/{c}.tif', A)
                open(f'{md}/meta.json', 'wb').write(z.read(f'mesh/{T}/meta.json'))
        json.dump(dict(format='villa ink_detection segment folders (vesuvius.ink_detection.data.segment)', volume=man.get('volume_url'), voxel_um=man.get('voxel_um'),
                       segments=segs, files={'<seg>_inklabels.tif': 'uint8, 255 = ink', '<seg>_supervision_mask.tif': 'uint8, 255 = labelled (ink or background); 0 = unknown',
                                             'ct.tif / ink.tif': 'the 2D images the labels were drawn on (same pixel grid)',
                                             'mesh/': 'tifxyz (x.tif y.tif z.tif meta.json) of the segment; the surface volume for training is rendered from it '
                                                      '(vc_render_tifxyz with the volume above), on the same pixel grid as the labels'},
                       made=time.strftime('%Y-%m-%d %H:%M:%S')), open(os.path.join(out, 'segments.json'), 'w'), indent=1)
        if man['format'] == 'trill' and man.get('voxels', {}).get('bbox_zyx'):
            zyx = np.load(io.BytesIO(z.read('zyx.npy'))); v = np.load(io.BytesIO(z.read('v.npy'))); lo, hi = man['voxels']['bbox_zyx']
            Vol = np.zeros(tuple(int(b - a) for a, b in zip(lo, hi)), np.uint8); i = zyx - np.array(lo)
            b_, k_ = i[v != 1], i[v == 1]; Vol[b_[:, 0], b_[:, 1], b_[:, 2]] = 1; Vol[k_[:, 0], k_[:, 1], k_[:, 2]] = 2   # ink wins
            tifffile.imwrite(f'{out}/labels_zyx.tif', Vol, compression='zlib')
            json.dump(dict(z0=lo[0], y0=lo[1], x0=lo[2], shape_zyx=list(Vol.shape), values=dict(ink=2, background=1, none=0),
                           volume=man.get('volume_url'), voxel_um=man.get('voxel_um')), open(f'{out}/origin.json', 'w'), indent=1)
    return man


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'to-tifs':
        m = to_tifs(sys.argv[2], sys.argv[3]); print('TO_TIFS_OK', m['format'], len(m['turns']), 'turns', m.get('voxels', {}).get('n', 0), 'voxels')
    else: print(__doc__)
