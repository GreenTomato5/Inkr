"""onesheet.py (12-29): 3D labels on a strip that is ONE continuous sheet cut into 50 cm pieces (Forrest's unrolls), strip.json "one_sheet": true.
 - the surface is read window by window from the uncompressed x/y/z.tif of each piece (a piece has 20 million nodes; labels3d.Mesh would load it whole);
 - the ink side is minus cross(d/dcol, d/drow): the pictures show the sheet as seen from the core, so that vector points at the reader everywhere,
   also where the sheet folds back (labels3d takes the side from the direction to the turn's centre, which is wrong in folds);
 - the next winding is another part of the same strip: INDEX tiles.npz holds the box in space of every 32 x 32 nodes (tiles.py), nodes nearer than
   NEAR columns along the strip are our own winding and are left out.
VolcompCT: scan copies stored as zarr v3 shards with the volcomp codec (dl.ash2txt.org/.../volcomp/): only the wanted 128^3 block is fetched (HTTP range)."""
import ctypes, json, math, os, struct, threading, time, urllib.error, urllib.request
import numpy as np, tifffile
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import labels3d as L3
NEAR = 60; TILE = 32
LIB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'vcbundle', 'lib', 'libvolcomp.so')


class VolcompCT(L3.CT):
    def __init__(self, url, cache_dir=None, threads=16):
        import hashlib
        from collections import OrderedDict
        from numcodecs import Blosc
        self.url = url.rstrip('/') + '/0'; self.threads = threads; base = cache_dir or os.environ.get('INKR_CACHE') or os.path.join(os.path.expanduser('~'), 'inkr', 'cache')
        self.dir = os.path.join(base, 'ct', hashlib.sha1(self.url.encode()).hexdigest()[:16]); os.makedirs(self.dir, exist_ok=True); mp = os.path.join(self.dir, 'zarr.json')
        if os.path.exists(mp): m = json.load(open(mp))
        else:
            m = json.loads(self._get(self.url + '/zarr.json'))
            with open(mp + '.tmp', 'w') as f: json.dump(m, f)
            os.replace(mp + '.tmp', mp)
        c = m['codecs'][0]; assert m['data_type'] == 'uint8' and c['name'] == 'sharding_indexed' and c['configuration']['codecs'][0]['name'] == 'volcomp', m['codecs']
        self.shape = tuple(m['shape']); self.C = tuple(c['configuration']['chunk_shape']); self.S = tuple(m['chunk_grid']['configuration']['chunk_shape']); self.per = tuple(a // b for a, b in zip(self.S, self.C))
        self.fill = m.get('fill_value') or 0; self.disk = Blosc(cname='zstd', clevel=3, shuffle=Blosc.NOSHUFFLE); self.mem = OrderedDict(); self.lock = threading.Lock(); self.a = self
        self.idx = {}; self.ilock = threading.Lock(); self.dlock = threading.Lock(); self.dec = ctypes.CDLL(LIB).volcomp_lib_decode
        self.dec.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]; self.dec.restype = ctypes.c_int

    @staticmethod
    def _get(url, rng=None):
        for t in range(6):
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, headers={'Range': f'bytes={rng}'} if rng else {}), timeout=60); b = r.read()
                if rng and r.status != 206: raise RuntimeError('the server ignored the byte range')
                return b
            except urllib.error.HTTPError as e:
                if e.code in (403, 404): return None
            except RuntimeError: raise
            except Exception: pass
            time.sleep(1 + 2 * t)
        raise RuntimeError(f'CT download failed: {url}')

    def index(self, s):
        with self.ilock: k = self.idx.setdefault(s, [threading.Lock(), None])
        with k[0]:
            if k[1] is None:
                p = os.path.join(self.dir, 'idx_%d_%d_%d.npy' % s)
                if os.path.exists(p): k[1] = np.load(p)
                else:
                    n = int(np.prod(self.per)) * 16; b = self._get('%s/c/%d/%d/%d' % (self.url, *s), f'-{n + 4}')
                    a = np.frombuffer(b[:n], '<u8').reshape(self.per + (2,)) if b else np.full(self.per + (2,), 2 ** 64 - 1, '<u8'); tmp = p + f'.{os.getpid()}.npy'; np.save(tmp, a); os.replace(tmp, p); k[1] = a
            return k[1]

    def _download(self, k):
        s = tuple(a // b for a, b in zip(k, self.per)); o, n = (int(a) for a in self.index(s)[tuple(a % b for a, b in zip(k, self.per))]); a = None
        if o != 2 ** 64 - 1:
            b = self._get('%s/c/%d/%d/%d' % (self.url, *s), f'{o}-{o + n - 1}'); assert b is not None and len(b) == n, (k, n); a = np.empty(self.C, np.uint8)
            with self.dlock: e = self.dec(b, n, a.ctypes.data, a.size)
            if e: raise RuntimeError(f'CT block {k} cannot be decoded ({e})')
        p = self._path(k); tmp = p + f'.{os.getpid()}.{threading.get_ident()}.tmp'
        with open(tmp, 'wb') as f: f.write(b'' if a is None else self.disk.encode(a))
        os.replace(tmp, p); return a


class Window(L3.Mesh):
    """labels3d.Mesh of rows r0.., columns c0.. of a piece; sample() takes the piece's own node numbers."""
    def __init__(self, X, r0, c0):
        self.r0, self.c0 = r0, c0; self.V = (X > 0).all(-1); self.er = self.N = None
        if not self.V.any(): self.X = self.Xf = X; self.N = np.zeros_like(X); self.er = np.zeros_like(X); return
        idx = L3.distance_transform_edt(~self.V, return_distances=False, return_indices=True); self.X = self.Xf = X[idx[0], idx[1]]
        nrm = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
        gr, gc = np.gradient(self.Xf, axis=0), np.gradient(self.Xf, axis=1); self.er = nrm(gr); self.N = -nrm(np.cross(gc, gr))      # ink side: toward the reader (the core)
    def sample(self, r, c): return super().sample(np.asarray(r) - self.r0, np.asarray(c) - self.c0)


class OneSheetLabeler(L3.Labeler):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self._tif = {}; self._tl = threading.local(); self._tiles = None

    def ct(self):
        if self._ct is None: self._ct = VolcompCT(self.ct_url) if '/volcomp/' in self.ct_url else L3.CT(self.ct_url)
        return self._ct

    def window(self, T, r0, r1, c0, c1):
        if T not in self._tif: self._tif[T] = [tifffile.memmap(os.path.join(self.mesh_dir(T), f'{c}.tif'), mode='r') for c in 'xyz']
        q = self._tif[T]; H, W = q[0].shape; r0, c0, r1, c1 = max(0, r0), max(0, c0), min(H, r1), min(W, c1)
        return Window(np.stack([np.asarray(m[r0:r1, c0:c1], np.float64) for m in q], -1), r0, c0)

    def geometry(self, box, t):
        from collections import OrderedDict
        x0, y0, x1, y1 = (int(box[k]) for k in ('x0', 'y0', 'x1', 'y1')); T = t['turn']; key = (T, x0, y0, x1, y1, json.dumps(self.p, sort_keys=True))
        if not hasattr(self, '_geo'): self._geo = OrderedDict()
        if key in self._geo: self._geo.move_to_end(key); return self._geo[key]
        S, p = self.s, self.p; ink = np.asarray(S.arr['ink'][0][y0:y1, x0:x1]) if S.has_ink else np.zeros((y1 - y0, x1 - x0), np.uint8); ctp = np.asarray(S.arr['ct'][0][y0:y1, x0:x1])
        yy, xx = np.mgrid[y0:y1, x0:x1]; u, v = xx - t['x0'], yy - t['y0']; ppn = float(t.get('px_per_node', 8.0)); rr, cc = (v + p['px_offset']) / ppn, (u + p['px_offset']) / ppn; shp = ctp.shape
        M = self.window(T, int(rr.min()) - 5, int(rr.max()) + 7, int(cc.min()) - 5, int(cc.max()) + 7); P, N, E, ok = M.sample(rr.ravel(), cc.ravel())
        g = dict(T=T, col0=t['x0'] / ppn, M=M, cen=None, ink=ink, ctp=ctp, u=u, v=v, rr=rr, cc=cc, P=P.reshape(shp + (3,)), N=N.reshape(shp + (3,)), E=E.reshape(shp + (3,)), ok=ok.reshape(shp), fields=None)
        self._geo[key] = g
        while len(self._geo) > 8: self._geo.popitem(last=False)
        return g

    def node_window(self, g):
        p = self.p; M = g['M']; rr, cc = g['rr'], g['cc']; a, b = M.r0, M.c0; H, W = M.V.shape
        nr0, nr1 = max(a, int(np.floor(rr.min())) - 1), min(a + H, int(np.ceil(rr.max())) + 2); nc0, nc1 = max(b, int(np.floor(cc.min())) - 1), min(b + W, int(np.ceil(cc.max())) + 2); s = np.s_[nr0 - a:nr1 - a, nc0 - b:nc1 - b]
        NV = M.V[s]; Pn, Nn, En = M.X[s][NV], M.N[s][NV], M.er[s][NV]; Pk, Nk = g['P'][g['ok']], g['N'][g['ok']]; tmin, tmax = -p['max_back'] - 4, p['max_front'] + 4
        ends = np.concatenate([Pn + tmin * Nn, Pn + tmax * Nn, Pk + tmin * Nk, Pk + tmax * Nk]) if len(Pn) else np.zeros((0, 3)); lo, hi = (ends.min(0) - 2, ends.max(0) + 2) if len(ends) else (None, None)
        self._tl.cols = np.broadcast_to(np.arange(nc0, nc1) + g['col0'], NV.shape)[NV]; return dict(nr0=nr0, nc0=nc0, NV=NV, Pn=Pn, Nn=Nn, En=En, lo=lo, hi=hi)

    def _next_winding(self, T, Pn, Nn, ts):
        """as in labels3d, against every other winding of this strip near the box"""
        p = self.p; out = np.full(len(Pn), np.inf); lo = Pn.min(0) - p['max_front'] - 8; hi = Pn.max(0) + p['max_front'] + 8; cols = self._tl.cols
        if self._tiles is None: d = np.load(os.path.join(os.path.dirname(self.mesh_dir(T).rstrip('/')), 'tiles.npz')); self._tiles = d['box'], d['at']
        B, at = self._tiles; hit = np.flatnonzero((B[:, :3] <= hi).all(1) & (B[:, 3:] >= lo).all(1)); X, N, C = [], [], []; x0 = {t['turn']: t['x0'] / t['px_per_node'] for t in self.s.turns}
        for i, r, c in at[hit]:
            n = self.order[i]; M = self.window(n, r - 1, r + TILE + 1, c - 1, c + TILE + 1); q = np.s_[r - M.r0:r - M.r0 + TILE, c - M.c0:c - M.c0 + TILE]; V = M.V[q] & ((M.X[q] >= lo) & (M.X[q] <= hi)).all(-1)
            if V.any(): X.append(M.X[q][V]); N.append(M.N[q][V]); C.append(np.broadcast_to(np.arange(c, c + V.shape[1]) + x0[n], V.shape)[V])
        used = sorted({self.order[i] for i, _, _ in at[hit]})
        if X:
            X, N, C = map(np.concatenate, (X, N, C)); tree = cKDTree(X); k = min(12, len(X))
            for q in ts:
                S = Pn + q * Nn; d, j = tree.query(S, k=k, distance_upper_bound=8.0); d, j = d.reshape(len(S), -1), j.reshape(len(S), -1); has = np.isfinite(d); j = np.minimum(j, len(X) - 1); has &= np.abs(C[j] - cols[:, None]) > NEAR
                dv = S[:, None] - X[j]; pl = np.abs((dv * N[j]).sum(-1)); lat = np.sqrt(np.maximum((dv ** 2).sum(-1) - pl ** 2, 0)); h = (has & (pl < p['wind_gap']) & (lat <= 6.0)).any(1) & ~np.isfinite(out); out[h] = q - p['step']
        return out, dict(turns_checked=used, nodes_stopped=int(np.isfinite(out).sum()))


def tiles(root, names):
    """root/tiles.npz: box in space (x y z low, high) of every TILE x TILE nodes of every piece, and where it is (piece, row, column)"""
    B, A = [], []
    for i, n in enumerate(names):
        q = [np.asarray(tifffile.memmap(os.path.join(root, n, f'{c}.tif'), mode='r')) for c in 'xyz']; H, W = q[0].shape; V = q[0] > 0; r, c = np.arange(0, H, TILE), np.arange(0, W, TILE)
        f = lambda a, e, w: e.reduceat(e.reduceat(np.where(V, a, w), r, 0), c, 1); b = np.stack([f(a, np.minimum, np.float32(1e9)) for a in q] + [f(a, np.maximum, np.float32(-1e9)) for a in q], -1).reshape(-1, 6)
        k = b[:, 0] < 1e9; g = np.stack(np.meshgrid(r, c, indexing='ij'), -1).reshape(-1, 2); B.append(b[k]); A.append(np.c_[np.full(k.sum(), i), g[k]])
    np.savez(os.path.join(root, 'tiles.npz'), box=np.concatenate(B).astype('f4'), at=np.concatenate(A).astype('i4')); print('TILES_OK', root, sum(map(len, B)))


if __name__ == '__main__':
    import sys; tiles(sys.argv[1], sorted(d for d in os.listdir(sys.argv[1]) if os.path.isdir(os.path.join(sys.argv[1], d))))
