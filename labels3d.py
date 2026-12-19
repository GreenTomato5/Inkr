#!/usr/bin/env python3
"""labels3d.py : character boxes on the strip -> 2D ink labels -> 3D ink labels in the PHerc0814 volume (level-0 voxels, 9.362 um).

The user's plan (12-18): box each letter in the annotator and mark it complete (char) or partial (charp); a box marks certain no-ink (noink).
  char  : ink = prediction >= cutoff on the papyrus inside the box; background = the rest of the papyrus inside the box.
  charp : ink only; the rest of the box stays unlabelled.
  noink : all papyrus inside the box = background.
  cutoff: per box (set in the editor; 0-255 on the strip's ink map), else automatic = Otsu of the box's ink values on the papyrus, at least
          the display floor + 10.
  3D    : every labelled pixel -> its point on the flattened turn mesh the strip was rendered from (turn image px / 4 = node, bilinear) and
          the mesh normal, turned to the ink side (--ink-side inward = toward the turn's centre / umbilicus: the strip images show each
          sheet as seen from inside the scroll (orient_copy.py: cross(d/dcol, d/drow) = outward, image u right / v down -> the viewer
          looks outward), and the text reads correctly there, so the ink is on the sheet's inward face, as on a papyrus roll written
          inside; the user saw mirrored letters and ink on the wrong face in the 3D view with 'outward', 12-18). Along that normal the label column runs from the
          front face of the nearest verso fibres BEHIND the surface (AFV fibres running along the mesh's vertical axis: centreline depth +
          fibre radius; verso points between --verso-window voxels behind and the surface) forward until the CT reaches void, the next winding's surface comes within --wind-gap voxels, or --max-front voxels.
          A background column runs from the same verso face to the mesh surface (--bg-front surface; 'void' = as far as ink). So in 3D the
          background is a slab of papyrus (a green rectangle under the box) and the ink rises out of it (extruded to the void) and reaches
          back into it to the verso face (ink leaking into the sheet). A pixel with no verso fibre nearby takes the box median face (else
          --default-face). Face and end are solved on the mesh nodes (4 vox), median-smoothed over 3 x 3 nodes and interpolated per pixel.
          Ink wins where an ink and a background column share a voxel.
Mapping check: the CT sampled on the mapped surface points is correlated with the strip's own CT pixels over shifts of +-3 px; a correct
mapping peaks at shift (0, 0) (reported in stats.json and on check.png).

Outputs per box (OUT/box_<id>/): label2d.png (box crop in strip px: 255 ink, 128 background, 0 none), labels3d.npz (zyx int32 voxels,
v uint8 1 ink / 0 background, plus the box and turn), check.png (strip crop with the label; normal sections through the box with the label
columns, surface, verso face and fibres), stats.json. OUT/labels3d_all.npz = all boxes merged (ink wins), OUT/summary.json.

CLI:  python3 labels3d.py STRIP_DIR --annot ANNOT_DIR --flat 'MESH_DIR_FMT with {T}' [--box ID ...] [--out DIR]
"""
import argparse, glob, io, json, math, os, sys, time
import numpy as np, tifffile
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates, distance_transform_edt
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
CT_URL = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/'
DEF = dict(max_back=12.0, max_front=12.0, default_face=-3.0, fibre_r=1.5, face_radius=8.0, wind_gap=3.0, step=0.5, px_offset=0.0, edge_ignore=0, bg_front='surface', verso_window=7.0, ink_side='inward')
VERSION = 'labels3d 1.2 (12-19: label brush strokes, imported labels)'


def otsu(v):
    v = np.asarray(v).ravel()
    if v.size < 16: return None
    h = np.bincount(v.astype(np.int64).clip(0, 255), minlength=256).astype(np.float64); p = h / h.sum(); w = np.cumsum(p); m = np.cumsum(p * np.arange(256))
    with np.errstate(divide='ignore', invalid='ignore'): s = (m[-1] * w - m) ** 2 / (w * (1 - w))
    s[~np.isfinite(s)] = -1; return int(np.argmax(s))


# ------------------------------------------------------------------------------------------------------------------------------ 2D labels
def box_cut(strip, box):
    """(cutoff used, automatic cutoff) for a box on the strip's ink map."""
    auto = None
    if strip.has_ink:
        x0, y0, x1, y1 = (int(box[k]) for k in ('x0', 'y0', 'x1', 'y1'))
        ink = np.asarray(strip.arr['ink'][0][y0:y1, x0:x1]); ct = np.asarray(strip.arr['ct'][0][y0:y1, x0:x1]); pap = ct > 0
        o = otsu(ink[pap]) if pap.sum() >= 16 else None
        auto = max(int(strip.ink_floor) + 10, o if o is not None else 0)
    c = box.get('cut'); return (int(c) if c is not None else auto), auto


def label2d(strip, box, cut=None, ink=None, ct=None, edge_ignore=0):
    """uint8 label of the box crop (strip px): 2 ink, 1 background, 0 none. ink / ct: the box crops if already read.
    Base label: box src 'cut' (default) = the ink map >= the box's cutoff; src 'labels' = the strip's imported labels (strip_labels.zarr,
    dataset.py). Then the class rule (charp: no background; noink: all papyrus background) and last the box's painted strokes
    (box['paint'], label-brush ops 'lstroke' in order: ink / bg set the pixels under the brush, erase unlabels them)."""
    x0, y0, x1, y1 = (int(box[k]) for k in ('x0', 'y0', 'x1', 'y1'))
    if ct is None: ct = np.asarray(strip.arr['ct'][0][y0:y1, x0:x1])
    pap = ct > 0; lab = np.zeros(pap.shape, np.uint8)
    if box.get('src') == 'labels' and getattr(strip, 'limp', None) is not None:
        L = np.asarray(strip.limp[y0:y1, x0:x1])
        if box['cls'] == 'noink': lab[pap & (L > 0)] = 1      # the imported labelled area, all background
        else:
            lab[pap & (L == 2)] = 2
            if box['cls'] == 'char': lab[pap & (L == 1)] = 1
    elif box['cls'] == 'noink': lab[pap] = 1
    elif strip.has_ink:
        if ink is None: ink = np.asarray(strip.arr['ink'][0][y0:y1, x0:x1])
        if cut is None: cut = box_cut(strip, box)[0]
        is_ink = pap & (ink >= cut); lab[is_ink] = 2
        if box['cls'] == 'char':
            bg = pap & ~is_ink
            if edge_ignore > 0 and is_ink.any():               # optional unlabelled band around the ink
                bg &= distance_transform_edt(~is_ink) > edge_ignore
            lab[bg] = 1
    if box.get('paint'): paint_strokes(lab, pap, box['paint'], x0, y0)
    return lab


PAINT_VAL = {'ink': 2, 'bg': 1, 'erase': 0}


def paint_strokes(lab, pap, strokes, x0, y0):
    """Apply label-brush strokes (strip px; capsules of radius r through the points; pixel centres at +0.5) to a box crop, in order."""
    h, w = lab.shape
    for s in strokes:
        val = PAINT_VAL[s['mode']]; r = float(s['r']); p = np.asarray(s['pts'], np.float64).reshape(-1, 2) - [x0, y0]
        segs = [(p[0], p[0])] if len(p) == 1 else list(zip(p[:-1], p[1:]))
        for a, b in segs:
            xa, xb = max(0, int(np.floor(min(a[0], b[0]) - r))), min(w, int(np.ceil(max(a[0], b[0]) + r)) + 1)
            ya, yb = max(0, int(np.floor(min(a[1], b[1]) - r))), min(h, int(np.ceil(max(a[1], b[1]) + r)) + 1)
            if xb <= xa or yb <= ya: continue
            X = np.arange(xa, xb)[None, :] + 0.5; Y = np.arange(ya, yb)[:, None] + 0.5; d = b - a; L2 = float(d @ d)
            t = np.zeros_like(X * Y) if L2 == 0 else np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / L2, 0, 1)
            hit = (X - (a[0] + t * d[0])) ** 2 + (Y - (a[1] + t * d[1])) ** 2 <= r * r
            sub = lab[ya:yb, xa:xb]
            if val: hit &= pap[ya:yb, xa:xb]
            sub[hit] = val
    return lab


def _afv_points(blob):
    """One AFV block's points: float64 x, y, z interleaved, stored raw or zlib / gzip compressed."""
    import gzip, zlib
    b = bytes(blob)
    for dec in (lambda x: x, zlib.decompress, gzip.decompress):
        try: raw = dec(b)
        except Exception: continue
        if len(raw) and len(raw) % 24 == 0: return np.frombuffer(raw, '<f8').reshape(-1, 3)
    raise ValueError('undecodable AFV block')


def load_fibres_afv(path, lo, hi):
    """Fibres (xyz point arrays, >= 8 points) of an AFV file (SQLite: blocks + block_bounds R-tree) with a block inside [lo, hi] (xyz).
    Same fibres and point order as afv_refine's AfvDB reader (checked on PHerc0814 and PHerc0841 files), ~50x faster."""
    import sqlite3
    con = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    rows = con.execute('SELECT b.fiber_id, b.first_segment, b.points FROM blocks b JOIN block_bounds r ON r.id = b.id WHERE r.max_x >= ? AND r.min_x <= ? '
                       'AND r.max_y >= ? AND r.min_y <= ? AND r.max_z >= ? AND r.min_z <= ?',
                       (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2]))).fetchall()
    con.close(); fib = {}
    for fid, fs, blob in rows:
        try: fib.setdefault(fid, []).append((fs, _afv_points(blob)))
        except ValueError: continue
    return [np.concatenate([q for _, q in sorted(v, key=lambda t: t[0])]) for v in fib.values() if sum(len(q) for _, q in v) >= 8]


# ------------------------------------------------------------------------------------------------------------------------------ meshes
class Mesh:
    """Flattened turn mesh (tifxyz, 4 vox nodes): xyz, validity, unit normals and the unit row (vertical) / column directions per node."""
    def __init__(self, d):
        X = np.stack([tifffile.imread(os.path.join(d, f'{c}.tif')).astype(np.float64) for c in 'xyz'], -1)
        self.V = (X[..., 0] > 0) & (X[..., 1] > 0) & (X[..., 2] > 0); self.X = X; self.d = d
        if not self.V.any(): raise ValueError(f'empty mesh {d}')
        idx = distance_transform_edt(~self.V, return_distances=False, return_indices=True)   # invalid nodes -> nearest valid (for gradients only)
        Xf = X[idx[0], idx[1]]; gr = np.gradient(Xf, axis=0); gc = np.gradient(Xf, axis=1)
        nrm = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
        self.er, self.ec = nrm(gr), nrm(gc); self.N = nrm(np.cross(gc, gr)); self.Xf = Xf

    def sample(self, r, c):
        """Bilinear xyz / normal / row direction at fractional nodes (r, c); ok = all four corners valid (else the nearest valid node)."""
        H, W = self.V.shape; r = np.asarray(r, np.float64); c = np.asarray(c, np.float64)
        r0 = np.clip(np.floor(r).astype(int), 0, H - 2); c0 = np.clip(np.floor(c).astype(int), 0, W - 2); fr = np.clip(r - r0, 0, 1)[:, None]; fc = np.clip(c - c0, 0, 1)[:, None]
        ok = self.V[r0, c0] & self.V[r0 + 1, c0] & self.V[r0, c0 + 1] & self.V[r0 + 1, c0 + 1]
        lerp = lambda A: (A[r0, c0] * (1 - fr) * (1 - fc) + A[r0 + 1, c0] * fr * (1 - fc) + A[r0, c0 + 1] * (1 - fr) * fc + A[r0 + 1, c0 + 1] * fr * fc)
        P, N, E = lerp(self.Xf), lerp(self.N), lerp(self.er)
        nr, nc = np.clip(np.round(r).astype(int), 0, H - 1), np.clip(np.round(c).astype(int), 0, W - 1); near = self.V[nr, nc]
        bad = ~ok & near; P[bad] = self.X[nr[bad], nc[bad]]; N[bad] = self.N[nr[bad], nc[bad]]; E[bad] = self.er[nr[bad], nc[bad]]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        return P, N, E, ok | near


class CT:
    """Level-0 CT of the 814 volume (public S3 zarr, zyx uint8), read per box as one block and sampled trilinearly."""
    def __init__(self, url=CT_URL):
        import zarr
        self.a = zarr.open_group(url, mode='r')['0']

    def block(self, lo, hi, margin=24, keep=4):
        """CT [lo, hi] (xyz). The last `keep` blocks are cached with a margin, so a box edited in the editor (cut, class, a small resize)
        is recomputed without reading S3 again."""
        shp = np.array(self.a.shape)[::-1]
        lo = np.maximum(np.floor(lo).astype(int), 0); hi = np.minimum(np.ceil(hi).astype(int) + 1, shp)
        if not hasattr(self, '_cache'): self._cache = []
        for k, (clo, chi, v) in enumerate(self._cache):
            if np.all(lo >= clo) and np.all(hi <= chi):
                self._cache.insert(0, self._cache.pop(k)); d0, d1 = lo - clo, hi - clo
                return v[d0[2]:d1[2], d0[1]:d1[1], d0[0]:d1[0]], lo
        flo = np.maximum(lo - margin, 0); fhi = np.minimum(hi + margin, shp)
        v = np.asarray(self.a[flo[2]:fhi[2], flo[1]:fhi[1], flo[0]:fhi[0]]); self._cache.insert(0, (flo, fhi, v)); del self._cache[keep:]
        d0, d1 = lo - flo, hi - flo; return v[d0[2]:d1[2], d0[1]:d1[1], d0[0]:d1[0]], lo

    @staticmethod
    def sample(v, lo, pts):
        q = (pts - lo[None, :])[:, ::-1].T                     # xyz -> zyx block coordinates
        return map_coordinates(v, q, order=1, mode='constant', cval=0).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------------------------ 3D labels
class Labeler:
    def __init__(self, strip, flat_fmt, afvs=None, ct_url=CT_URL, **params):
        self.s = strip; self.flat_fmt = os.path.expanduser(flat_fmt); self.p = {**DEF, **{k: v for k, v in params.items() if v is not None}}
        self.afvs = list(afvs or []); self.ct_url = ct_url; self._ct = None; self._mesh = {}
        self.order = [t['turn'] for t in strip.turns]; self.by_turn = {t['turn']: t for t in strip.turns}

    def mesh_dir(self, T):                                     # flat_fmt may list several formats (comma-separated): the first that exists
        fm = [f.strip() for f in self.flat_fmt.split(',') if f.strip()]
        for f in fm:
            d = os.path.expanduser(f.format(T=T))
            if os.path.exists(os.path.join(d, 'x.tif')): return d
        return os.path.expanduser(fm[0].format(T=T))
    def has_mesh(self, T): return all(os.path.exists(os.path.join(self.mesh_dir(T), f'{c}.tif')) for c in 'xyz')

    def mesh(self, T):
        if T not in self._mesh:
            self._mesh[T] = Mesh(self.mesh_dir(T))
            while len(self._mesh) > 12: self._mesh.pop(next(iter(self._mesh)))
        return self._mesh[T]

    def ct(self):
        if self._ct is None: self._ct = CT(self.ct_url)
        return self._ct

    def run(self, box, out_dir=None, log=print):
        """Full 2D + 3D label for one box. Returns (stats, arrays); writes OUT/box_<id>/ when out_dir is given."""
        p = self.p; t0 = time.time(); S = self.s
        x0, y0, x1, y1 = (int(box[k]) for k in ('x0', 'y0', 'x1', 'y1'))
        t = next((t for t in S.turns if t['x0'] <= (x0 + x1) / 2 < t['x0'] + t['w']), None)
        if t is None: raise ValueError('box is not on a turn')
        T = t['turn']
        if not self.has_mesh(T): raise ValueError(f'no flattened mesh for {T} at {self.mesh_dir(T)}')
        M = self.mesh(T)
        ink = np.asarray(S.arr['ink'][0][y0:y1, x0:x1]) if S.has_ink else np.zeros((y1 - y0, x1 - x0), np.uint8)
        ctp = np.asarray(S.arr['ct'][0][y0:y1, x0:x1])
        cut, auto = box_cut(S, box) if box['cls'] != 'noink' and box.get('src', 'cut') == 'cut' else (None, None)
        lab = label2d(S, box, cut=cut, ink=ink, ct=ctp, edge_ignore=p['edge_ignore'])
        # strip px -> turn image px -> node (image px / 4; flipped turns mirrored)
        yy, xx = np.mgrid[y0:y1, x0:x1]; u = (t['x0'] + t['w'] - 1 - xx) if t.get('flipped') else (xx - t['x0']); v = yy - t['y0']
        ppn = float(t.get('px_per_node', 4.0)); rr = (v + p['px_offset']) / ppn; cc = (u + p['px_offset']) / ppn      # 4 on 814 / 841, 20 on 0139's segments
        P, N, E, ok = M.sample(rr.ravel(), cc.ravel()); ok = ok.reshape(lab.shape); P = P.reshape(lab.shape + (3,)); N = N.reshape(lab.shape + (3,)); E = E.reshape(lab.shape + (3,))
        # ink side = outward: away from the turn's centre (mean x, y of the full winding over the box's rows +- 60 nodes)
        r_lo, r_hi = max(0, int(rr.min()) - 60), min(M.V.shape[0], int(rr.max()) + 61); Vs = M.V[r_lo:r_hi]
        cen = M.X[r_lo:r_hi][Vs][:, :2].mean(0) if Vs.any() else M.X[M.V][:, :2].mean(0)
        sgn = np.sign(((P[..., :2] - cen) * N[..., :2]).sum(-1)); sgn[sgn == 0] = 1
        if p['ink_side'] == 'inward': sgn = -sgn                          # normal = the ink side (see the module doc)
        N = N * sgn[..., None]
        lab[~ok] = 0
        sel = lab > 0; nlab = int(sel.sum())
        pap = (ctp > 0) & ok
        st = dict(version=VERSION, box=dict(id=box.get('id'), cls=box['cls'], x0=x0, y0=y0, x1=x1, y1=y1, src=box.get('src', 'cut'), paint=len(box.get('paint') or [])),
                  turn=T, ring=t.get('ring'), mesh=self.mesh_dir(T),
                  cut=cut, cut_auto=auto, cut_source=('set' if box.get('cut') is not None else 'auto') if cut is not None else None, params=p,
                  px_ink=int((lab == 2).sum()), px_bg=int((lab == 1).sum()), px_unmapped=int(((ctp > 0) & ~ok).sum()),
                  nodes=dict(r0=float(rr.min()), r1=float(rr.max()), c0=float(cc.min()), c1=float(cc.max())))
        if nlab == 0:
            st.update(vox_ink=0, vox_bg=0, note='nothing labelled (no papyrus / no ink above the cutoff / no mesh)')
            if pap.any() and out_dir:                               # still show the surface, so the label brush can paint on it
                z0 = np.zeros(lab.shape, np.float32)
                A = dict(lab=lab, sel=lab > 0, pap=pap, P=P, N=N, E=E, face=z0, end=z0, u=u.astype(np.float32), v=v.astype(np.float32))
                d = os.path.join(out_dir, f'box_{box.get("id", "x")}'); os.makedirs(d, exist_ok=True)
                for f in ('labels3d.npz', 'check.png'):
                    if os.path.exists(os.path.join(d, f)): os.remove(os.path.join(d, f))
                np.savez_compressed(os.path.join(d, 'view.npz'), **self.view_points(A)); st['view_only'] = True
                with open(os.path.join(d, 'stats.json'), 'w') as f: json.dump(st, f, indent=1)
            return st, None
        # ---- node fields over the box (the mesh's 4-vox nodes): CT profile along the outward normal -> back of our sheet and the void in
        #      front; verso face (fibres), next winding; 3 x 3 node median; then bilinear per pixel
        nr0, nr1 = max(0, int(np.floor(rr.min())) - 1), min(M.V.shape[0], int(np.ceil(rr.max())) + 2)
        nc0, nc1 = max(0, int(np.floor(cc.min())) - 1), min(M.V.shape[1], int(np.ceil(cc.max())) + 2)
        NV = M.V[nr0:nr1, nc0:nc1]; NN = M.N[nr0:nr1, nc0:nc1].copy(); NP = M.X[nr0:nr1, nc0:nc1]
        s2 = np.sign(((NP[..., :2] - cen) * NN[..., :2]).sum(-1)); s2[s2 == 0] = 1
        if p['ink_side'] == 'inward': s2 = -s2
        NN *= s2[..., None]
        Pn, Nn, En = NP[NV], NN[NV], M.er[nr0:nr1, nc0:nc1][NV]
        if len(Pn) == 0: st.update(vox_ink=0, vox_bg=0, note='no mesh nodes under the box'); return st, None
        Pc, Nc, Lc = P[sel], N[sel], lab[sel]
        tmin, tmax = -p['max_back'] - 4, p['max_front'] + 4
        ends = np.concatenate([Pn + tmin * Nn, Pn + tmax * Nn, Pc + tmin * Nc, Pc + tmax * Nc]); lo, hi = ends.min(0) - 2, ends.max(0) + 2
        nbytes = float(np.prod(hi - lo + 1))
        if nbytes > 1.2e9: raise ValueError(f'box too large for one CT block ({nbytes / 1e9:.1f} GB): split it')
        tc = time.time(); vol, vlo = self.ct().block(lo, hi); log(f'  CT block {vol.shape} read in {time.time() - tc:.1f}s')
        st['mapping_check'] = self._map_check(vol, vlo, P, N, ok, ctp)
        stp = p['step']; ts = np.arange(-p['max_back'], p['max_front'] + 1e-6, stp); i0 = int(np.argmin(np.abs(ts)))
        prof = np.stack([CT.sample(vol, vlo, Pn + q * Nn) for q in ts], 1)
        thr = otsu(np.clip(prof, 0, 255)); thr = 0 if thr is None else thr; void = prof < thr
        fw = void[:, i0 + 1:-1] & void[:, i0 + 2:]; hf = fw.any(1); front_void = np.where(hf, ts[i0 + 1 + fw.argmax(1)] - stp, p['max_front'])
        rv = void[:, :i0][:, ::-1]; bw = rv[:, :-1] & rv[:, 1:]; hb = bw.any(1); back = np.where(hb, ts[i0 - 1 - bw.argmax(1)] + stp, -p['max_back'])
        in_void = void[:, i0] & (void[:, i0 - 1] | void[:, i0 + 1])                     # the surface itself sits in a gap
        front_void = np.where(in_void, stp, front_void); back = np.where(in_void, -stp, np.minimum(back, -stp))
        face_f, fst, fib = self._verso_face(Pn, Nn, En, back, lo, hi)
        front_w, nst = self._next_winding(T, Pn, Nn, ts[ts > 0])
        have = np.isfinite(face_f)
        fill = float(np.median(face_f[have])) if have.sum() >= 5 else p['default_face']
        fst['fill_face'] = round(fill, 2); fst['fill_source'] = 'box median' if have.sum() >= 5 else 'default'; fst['nodes_with_fibres'] = int(have.sum()); fst['nodes'] = int(len(Pn))
        face_n = np.clip(np.where(have, face_f, fill), -p['verso_window'], -1.0); face_n = np.where(in_void, -stp, face_n)
        front_n = np.maximum(np.minimum(front_void, front_w), stp)
        why = np.where(in_void, 3, np.where(front_w < front_void, 2, np.where(hf, 1, 0)))
        G = lambda a: self._grid(a, NV)
        Fg, Rg, Bg = G(face_n), G(front_n), G(back)
        smp = lambda g: map_coordinates(g, [rr - nr0, cc - nc0], order=1, mode='nearest')
        face, front, backp = smp(Fg), smp(Rg), smp(Bg)
        face = np.clip(face, -p['max_back'], -stp); front = np.maximum(front, stp)
        st['void_threshold'] = int(thr); st['verso'] = fst; st['next_winding'] = nst
        st['nodes_stop'] = dict(void=int((why == 1).sum()), next_winding=int((why == 2).sum()), max=int((why == 0).sum()), surface_in_gap=int((why == 3).sum()))
        st['back'] = self._pct(back); st['face'] = self._pct(face[sel]); st['front'] = self._pct(front[sel]); st['thickness'] = self._pct((front - face)[sel])
        bg_end = front if p['bg_front'] == 'void' else np.clip(np.zeros_like(front), face, front)
        end = np.where(lab == 2, front, bg_end); st['ink_height'] = self._pct(front[lab == 2]); st['bg_height'] = self._pct(bg_end[lab == 1])
        vox, val = self._rasterise(Pc, Nc, face[sel], end[sel], Lc)
        st['vox_ink'] = int((val == 1).sum()); st['vox_bg'] = int((val == 0).sum())
        st['z_range'] = [int(vox[:, 0].min()), int(vox[:, 0].max())] if len(vox) else None
        st['seconds'] = round(time.time() - t0, 1)
        arrays = dict(lab=lab, vox=vox, val=val, P=P, N=N, E=E, ok=ok, face=face, front=front, end=end, back=backp, sel=sel, pap=pap, vol=vol, vlo=vlo, fib=fib, thr=thr,
                      u=(u - 0).astype(np.float32), v=v.astype(np.float32))
        arrays['view'] = self.view_points(arrays)
        if out_dir: self.write(box, st, arrays, out_dir, ink, ctp)
        return st, arrays

    @staticmethod
    def _grid(a, NV):
        """Node values -> grid (nan off the mesh) -> 3 x 3 nan-median -> nan filled from the nearest node."""
        g = np.full(NV.shape, np.nan); g[NV] = a; pad = np.pad(g, 1, constant_values=np.nan)
        st = np.stack([pad[i:i + NV.shape[0], j:j + NV.shape[1]] for i in range(3) for j in range(3)])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning); m = np.nanmedian(st, 0)
        bad = ~np.isfinite(m)
        if bad.all(): return np.zeros(NV.shape)
        if bad.any(): ii = distance_transform_edt(bad, return_distances=False, return_indices=True); m = m[ii[0], ii[1]]
        return m

    @staticmethod
    def _pct(a):
        a = np.asarray(a, float); return dict(p10=round(float(np.percentile(a, 10)), 2), p50=round(float(np.percentile(a, 50)), 2), p90=round(float(np.percentile(a, 90)), 2)) if a.size else None

    def _map_check(self, vol, vlo, P, N, ok, ctp):
        h, w = ok.shape; A = np.zeros((h, w), np.float32)
        Q = P[ok]; Nq = N[ok]; A[ok] = np.mean([CT.sample(vol, vlo, Q + q * Nq) for q in (-1.0, 0.0, 1.0)], 0)
        B = ctp.astype(np.float32); m = ok & (ctp > 0)
        if m.sum() < 200: return dict(note='too few pixels')
        best = None; res = {}
        for dv in range(-3, 4):
            for du in range(-3, 4):
                ys, xs = np.nonzero(m); ys2, xs2 = ys + dv, xs + du; k = (ys2 >= 0) & (ys2 < h) & (xs2 >= 0) & (xs2 < w)
                k &= ok[ys2.clip(0, h - 1), xs2.clip(0, w - 1)]
                a = A[ys2[k], xs2[k]]; b = B[ys[k], xs[k]]
                if a.size < 100 or a.std() == 0 or b.std() == 0: continue
                cval = float(np.corrcoef(a, b)[0, 1]); res[(du, dv)] = cval
                if best is None or cval > best[1]: best = ((du, dv), cval)
        if best is None: return dict(note='flat CT')
        return dict(best_shift_px=list(best[0]), corr_best=round(best[1], 3), corr_at_0=round(res.get((0, 0), float('nan')), 3), ok=best[0] == (0, 0))

    def _verso_face(self, Pn, Nn, En, back, lo, hi):
        """Per node: front face of the verso fibres behind the surface, inside our own sheet (depth between the sheet's back and +1.5):
        75th percentile of the verso centreline depths within face_radius of the node, + fibre_r. nan where fewer than 3 points."""
        p = self.p
        load = load_fibres_afv                                 # built-in AFV reader (identical fibres and point order to afv_refine's AfvDB)
        fibs = []
        for af in self.afvs:
            try: fibs += load(af, lo - 10, hi + 10)
            except Exception as e: print(f'  AFV {af}: {e}', file=sys.stderr)
        stt = dict(fibres=len(fibs)); face = np.full(len(Pn), np.nan)
        pts, tan = [], []
        for f in fibs:
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f, axis=0), axis=1))]
            if s[-1] < 6: continue
            q = np.stack([np.interp(np.arange(0, s[-1], 1.0), s, f[:, k]) for k in range(3)], 1)
            if len(q) < 5: continue
            tq = np.zeros_like(q); tq[2:-2] = q[4:] - q[:-4]; tq[:2] = tq[2]; tq[-2:] = tq[-3]
            pts.append(q); tan.append(tq / np.maximum(np.linalg.norm(tq, axis=1, keepdims=True), 1e-9))
        fib = dict(pts=np.zeros((0, 3)), d=np.zeros(0), verso=np.zeros(0, bool))
        if not pts: return face, stt, fib
        Q = np.concatenate(pts); Tq = np.concatenate(tan)
        tree = cKDTree(Pn); dq, k = tree.query(Q, distance_upper_bound=p['max_back'] + 6); has = np.isfinite(dq); k = np.minimum(k, len(Pn) - 1)
        dvec = Q - Pn[k]; d = (dvec * Nn[k]).sum(1); lat = np.linalg.norm(dvec - d[:, None] * Nn[k], axis=1)
        near = has & (lat <= 3.0) & (d >= -p['max_back'] - 4) & (d <= p['max_front'])
        verso = near & (np.abs((Tq * En[k]).sum(1)) >= 0.8)
        fib = dict(pts=Q[near], d=d[near], verso=verso[near])
        own = verso & (d <= 0.5) & (d >= -p['verso_window'])                      # our own verso layer: between verso_window behind and the surface
                                                                                   # (crushed 814: sheets ~10 vox apart, our verso at -4..-6, the next
                                                                                   # sheet's verso in front at +2..+6; the CT seam between recto and verso
                                                                                   # layers is too dark to use as the sheet's back)
        stt.update(points_near=int(near.sum()), verso_points=int(verso.sum()), verso_in_sheet=int(own.sum()), verso_front=int((verso & (d > 1.5)).sum()))
        if own.sum() >= 3:
            foot = Q[own] - d[own][:, None] * Nn[k[own]]; db = d[own]
            nb = cKDTree(foot).query_ball_point(Pn, r=p['face_radius'])
            face = np.array([np.percentile(db[i], 75) + p['fibre_r'] if len(i) >= 3 else np.nan for i in nb])
        return face, stt, fib

    def _next_winding(self, T, Pn, Nn, ts):
        """Per node: forward depth at which another turn's surface comes within wind_gap (lateral <= 4 vox of one of its nodes); inf if none."""
        p = self.p; i = self.order.index(T); out = np.full(len(Pn), np.inf); used = []
        lo = Pn.min(0) - p['max_front'] - 8; hi = Pn.max(0) + p['max_front'] + 8
        for j in (i - 2, i - 1, i + 1, i + 2):
            if not (0 <= j < len(self.order)) or not self.has_mesh(self.order[j]): continue
            Mn = self.mesh(self.order[j]); X = Mn.X[Mn.V]; Nm = Mn.N[Mn.V]                 # cached: edits of a box reuse its neighbours
            inb = np.all((X >= lo) & (X <= hi), 1)
            if not inb.any(): continue
            used.append(self.order[j]); tree = cKDTree(X[inb]); Xn, Nnn = X[inb], Nm[inb]
            for q in ts:
                S = Pn + q * Nn; d, k = tree.query(S, distance_upper_bound=8.0); has = np.isfinite(d); k = np.minimum(k, len(Xn) - 1)
                dv = S - Xn[k]; pl = np.abs((dv * Nnn[k]).sum(1)); lat = np.sqrt(np.maximum((dv ** 2).sum(1) - pl ** 2, 0))
                hit = has & (pl < p['wind_gap']) & (lat <= 4.0) & ~np.isfinite(out); out[hit] = q - p['step']
        return out, dict(turns_checked=used, nodes_stopped=int(np.isfinite(out).sum()))

    def _rasterise(self, Pc, Nc, fc, front, Lc):
        p = self.p; tq = np.arange(-p['max_back'], p['max_front'] + 1e-6, p['step'])
        keys, vals = [], []
        for q in tq:
            m = (q >= fc - 1e-6) & (q <= front + 1e-6)
            if not m.any(): continue
            V = np.round(Pc[m] + q * Nc[m]).astype(np.int64); keys.append(V); vals.append((Lc[m] == 2).astype(np.uint8))
        V = np.concatenate(keys); L = np.concatenate(vals)
        zyx = V[:, ::-1]; o = np.lexsort((-L, zyx[:, 2], zyx[:, 1], zyx[:, 0]))      # per voxel: ink first
        zyx, L = zyx[o], L[o]; first = np.r_[True, np.any(zyx[1:] != zyx[:-1], axis=1)]
        return zyx[first].astype(np.int32), L[first]

    def view_points(self, A, max_cols=60000):
        """Columns for the 3D view (every stride-th mapped papyrus pixel of the box, stride chosen to stay under max_cols): surface point P
        and ink-side normal N (level-0 voxels), turn image u, v, the column's start (face) and end depth, class (1 ink, 0 background,
        2 unlabelled: a thin tile on the surface, so the label brush can paint there), plus the box's mean normal and up direction."""
        sel, lab = A['sel'], A['lab']; show = sel | A.get('pap', sel); n_col = int(show.sum())
        stride = max(1, int(math.ceil(math.sqrt(n_col / max_cols))))
        m = np.zeros_like(show); m[::stride, ::stride] = True; m &= show
        ref = sel if sel.any() else show
        nm = A['N'][ref].mean(0); nm /= max(np.linalg.norm(nm), 1e-9); up = -(A['E'][ref].mean(0)); up -= (up @ nm) * nm; up /= max(np.linalg.norm(up), 1e-9)
        cls = np.where(lab[m] == 2, 1, np.where(lab[m] == 1, 0, 2)).astype(np.uint8)
        fe = np.stack([A['face'][m], A['end'][m]], 1).astype(np.float32); fe[cls == 2] = (-0.2, 0.2)
        return dict(P=A['P'][m].astype(np.float32), N=A['N'][m].astype(np.float32), uv=np.stack([A['u'][m], A['v'][m]], 1).astype(np.float32),
                    fe=fe, cls=cls, stride=stride, nrm=nm, up=up)

    # -------------------------------------------------------------------------------------------------------------------------- outputs
    def write(self, box, st, A, out_dir, ink, ctp):
        d = os.path.join(out_dir, f'box_{box.get("id", "x")}'); os.makedirs(d, exist_ok=True)
        lab = A['lab']; Image.fromarray(np.where(lab == 2, 255, np.where(lab == 1, 128, 0)).astype(np.uint8)).save(os.path.join(d, 'label2d.png'))
        V = A['view']; np.savez_compressed(os.path.join(d, 'view.npz'), **V)
        np.savez_compressed(os.path.join(d, 'labels3d.npz'), zyx=A['vox'], v=A['val'], box=np.array([st['box']['x0'], st['box']['y0'], st['box']['x1'], st['box']['y1']]),
                            turn=st['turn'], cls=st['box']['cls'])
        self.check_image(box, st, A, ink, ctp).save(os.path.join(d, 'check.png'), optimize=True)
        with open(os.path.join(d, 'stats.json'), 'w') as f: json.dump(st, f, indent=1)

    def check_image(self, box, st, A, ink, ctp, rows=(0.25, 0.5, 0.75)):
        """Top: strip crop (CT + ink | label: red ink, green background). Below: normal sections at 3 box rows (ink side = up; 1 px column
        = 3 image px, 1 voxel of depth = 6 image px): plain CT along each pixel's normal; yellow dashes = mesh surface, blue = label start
        (verso face), orange = label end (void / next winding), grey dots = back of the sheet; top band = the column's label (red ink,
        green background); circles = AFV fibres within 2.5 vox of the row (cyan verso, magenta other)."""
        p = self.p; lab = A['lab']; h, w = lab.shape
        lo_, hi_ = np.percentile(ctp[ctp > 0], [1, 99.5]) if (ctp > 0).any() else (0, 255)
        g = np.clip((ctp.astype(np.float32) - lo_) / max(hi_ - lo_, 1) * 255, 0, 255); rgb = np.stack([g] * 3, -1)
        a = np.clip((ink.astype(np.float32) - self.s.ink_floor) / max(255 - self.s.ink_floor, 1), 0, 1)[..., None] * 0.6
        rgb = rgb * (1 - a) + np.array([255, 210, 0]) * a
        L = np.zeros_like(rgb); L[lab == 2] = (255, 40, 60); L[lab == 1] = (40, 220, 120); la = (lab > 0)[..., None] * 0.45
        gl = np.stack([g] * 3, -1)
        top = np.concatenate([rgb, gl * (1 - la) + L * la], 1).astype(np.uint8)
        k = max(1, min(3, 1500 // max(1, 2 * w))); top = Image.fromarray(top).resize((top.shape[1] * k, top.shape[0] * k), Image.NEAREST)
        dt = ImageDraw.Draw(top)
        for fr in rows: y = int(fr * (h - 1)) * k + k // 2; dt.line([(0, y), (6, y)], fill=(80, 160, 255)); dt.line([(w * k, y), (w * k + 6, y)], fill=(80, 160, 255))
        top = np.asarray(top)
        tq = np.arange(-p['max_back'] - 4, p['max_front'] + 4 + 1e-6, 0.5); vol, vlo = A['vol'], A['vlo']; secs = []
        ys = lambda q: (len(tq) - 1 - (q - tq[0]) / 0.5) * 3 + 1 + 8
        for fr in rows:
            r = int(fr * (h - 1)); P, N, ok = A['P'][r], A['N'][r], A['ok'][r]
            img = np.stack([CT.sample(vol, vlo, P + q * N) for q in tq]); img[:, ~ok] = 0
            gg = np.clip((img - lo_) / max(hi_ - lo_, 1) * 255, 0, 255)[::-1]
            im = np.zeros((len(tq) * 3 + 8, w * 3, 3), np.uint8); im[8:] = np.repeat(np.repeat(gg, 3, 0), 3, 1)[..., None].astype(np.uint8)
            sec = Image.fromarray(im); dr = ImageDraw.Draw(sec, 'RGBA')
            for c in range(w):
                x = c * 3
                if lab[r, c] == 2: dr.rectangle([x, 0, x + 2, 5], fill=(255, 40, 60, 255))
                elif lab[r, c] == 1: dr.rectangle([x, 0, x + 2, 5], fill=(40, 220, 120, 255))
                if not ok[c]: continue
                dr.line([(x, ys(A['face'][r, c])), (x + 2, ys(A['face'][r, c]))], fill=(70, 150, 255, 255), width=2)
                dr.line([(x, ys(A['end'][r, c])), (x + 2, ys(A['end'][r, c]))], fill=(255, 150, 30, 255), width=2)
                if c % 2 == 0: dr.point([(x + 1, ys(A['back'][r, c]))], fill=(170, 170, 170, 255))
            for x in range(0, w * 3, 8): dr.line([(x, ys(0)), (x + 3, ys(0))], fill=(255, 220, 0, 255))
            fb = A['fib']
            if len(fb['pts']) and ok.any():
                cols = np.nonzero(ok)[0]; tr = cKDTree(P[ok]); dd, kk = tr.query(fb['pts'], distance_upper_bound=p['max_back'] + 6)
                for dv, isv, dist, k_ in zip(fb['d'], fb['verso'], dd, kk):
                    if not np.isfinite(dist) or np.sqrt(max(dist ** 2 - dv ** 2, 0)) > 2.5: continue
                    cx, cy = cols[k_] * 3 + 1, ys(dv); dr.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], outline=(0, 230, 255, 255) if isv else (255, 0, 220, 220))
            secs.append(np.asarray(sec))
        W = max(top.shape[1], max(s.shape[1] for s in secs)); pad = lambda x: np.pad(x, ((0, 0), (0, W - x.shape[1]), (0, 0)))
        mc = st.get('mapping_check', {})
        l1 = (f"box {st['box']['id']} {st['box']['cls']} {st['turn']}  cut {st['cut']} ({st['cut_source']})  ink {st['px_ink']} px -> {st['vox_ink']} vox  "
              f"bg {st['px_bg']} px -> {st['vox_bg']} vox  void thr {st['void_threshold']}  map check shift {mc.get('best_shift_px')} r {mc.get('corr_best')}")
        l2 = (f"label start (verso face) p10/50/90 {st['face']['p10']}/{st['face']['p50']}/{st['face']['p90']}  end {st['front']['p10']}/{st['front']['p50']}/{st['front']['p90']}  "
              f"node stops {st['nodes_stop']}  verso in sheet {st['verso'].get('verso_in_sheet', 0)} ({st['verso']['nodes_with_fibres']}/{st['verso']['nodes']} nodes, else {st['verso']['fill_source']} {st['verso']['fill_face']})")
        bar = Image.new('RGB', (W, 34), (16, 16, 18)); ImageDraw.Draw(bar).text((6, 3), l1 + '\n' + l2, fill=(225, 225, 225))
        parts = [np.asarray(bar), pad(top)]
        for s in secs: parts += [np.full((8, W, 3), 45, np.uint8), pad(s)]
        return Image.fromarray(np.concatenate(parts, 0))


def replay_boxes(ops):
    """Live boxes from (id, op) pairs in log order (undone ops already removed): box, box_set (class / corners / cutoff), box_del."""
    out = {}
    for i, op in ops:
        k = op['kind']
        if k == 'box': out[i] = dict(id=i, cls=op['cls'], x0=op['x0'], y0=op['y0'], x1=op['x1'], y1=op['y1'], cut=op.get('cut'), src=op.get('src', 'cut'), name=op.get('name'))
        elif k == 'box_set' and op['target'] in out:
            b = out[op['target']]
            for f in ('cls', 'x0', 'y0', 'x1', 'y1', 'src'):
                if f in op: b[f] = op[f]
            if 'cut' in op: b['cut'] = op['cut']
            if 'name' in op: b['name'] = op['name']
        elif k == 'box_del': out.pop(op['target'], None)
    return list(out.values())


def read_boxes(annot_dir):
    """Boxes from an annotation folder's events.jsonl, read only (safe while the annotator server is running)."""
    ops, alive, order = {}, {}, []
    with open(os.path.join(annot_dir, 'events.jsonl')) as f:
        for line in f:
            try: ev = json.loads(line)
            except ValueError: continue
            if ev.get('t') == 'op': i = int(ev['id']); ops[i] = ev['op']; alive[i] = True; order.append(i)
            elif ev.get('t') == 'undo' and int(ev['id']) in alive: alive[int(ev['id'])] = False
    return replay_boxes([(i, ops[i]) for i in order if alive[i]])


def merge(out_dir, box_ids):
    Z, V = [], []
    for i in box_ids:
        f = os.path.join(out_dir, f'box_{i}', 'labels3d.npz')
        if os.path.exists(f): d = np.load(f); Z.append(d['zyx']); V.append(d['v'])
    if not Z: return 0, 0
    zyx = np.concatenate(Z); v = np.concatenate(V); o = np.lexsort((-v.astype(int), zyx[:, 2], zyx[:, 1], zyx[:, 0])); zyx, v = zyx[o], v[o]
    first = np.r_[True, np.any(zyx[1:] != zyx[:-1], axis=1)]; zyx, v = zyx[first], v[first]
    np.savez_compressed(os.path.join(out_dir, 'labels3d_all.npz'), zyx=zyx, v=v); return int((v == 1).sum()), int((v == 0).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('strip'); ap.add_argument('--annot', default=None); ap.add_argument('--flat', required=True, help="flattened mesh dir format with {T}")
    ap.add_argument('--box', type=int, nargs='*', default=None); ap.add_argument('--out', default=None)
    for k, v in DEF.items(): ap.add_argument('--' + k.replace('_', '-'), type=type(v), default=None)
    a = ap.parse_args()
    sys.path.insert(0, HERE); from server import Strip
    S = Strip(a.strip); adir = os.path.abspath(a.annot or os.path.join(a.strip, 'annotations'))
    out = a.out or os.path.join(adir, 'labels3d'); os.makedirs(out, exist_ok=True)
    boxes = [b for b in read_boxes(adir) if a.box is None or b['id'] in a.box]
    lab = Labeler(S, a.flat, **{k: getattr(a, k) for k in DEF})
    done = []
    for b in boxes:
        print(f'box {b["id"]} {b["cls"]}', flush=True)
        try: st, _ = lab.run(b, out); done.append(b['id']); print('  ', json.dumps({k: st.get(k) for k in ('px_ink', 'px_bg', 'vox_ink', 'vox_bg', 'cut', 'face', 'front', 'front_stop', 'mapping_check', 'seconds')}), flush=True)
        except Exception as e: print(f'  FAILED: {e}', flush=True)
    ni, nb = merge(out, done)
    json.dump(dict(version=VERSION, strip=os.path.abspath(a.strip), annot=adir, flat=a.flat, boxes=done, vox_ink=ni, vox_bg=nb, made=time.strftime('%Y-%m-%d %H:%M:%S')),
              open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    print('LABELS3D_OK', out, len(done), 'boxes', ni, 'ink voxels', nb, 'background voxels', flush=True)


if __name__ == '__main__':
    main()
