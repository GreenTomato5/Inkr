"""xsec.py : z cross-section support for the strip annotator (optional; the server enables it when the data exists locally).

XSec   CT planes (make_xsec.py): uint8 zarr '0' (n, H, W), attrs z0, step (L0 voxels between planes), x0, y0 (L0 voxel of
       pixel 0,0), scale (L0 voxels per pixel). Rendered as windowed PNG crops of the plane nearest a z.
Meshes the turn meshes the strip was built from:
       turns4/<T>/{x,y,z}.tif       unflattened turns: row = one z (z0 + 4 row), col = angle  -> the ring of every turn at a z plane
       turns4_flat/<T>/{x,y,z}.tif  flattened turns the strip shows: strip px (X - x0, Y - y0) / 4 = node (col, row) -> 3D point
All coordinates in and out are level-0 voxels of the PHerc0814 volume (x, y, z)."""
import os, threading, warnings
from collections import OrderedDict
import numpy as np, tifffile, zarr
from PIL import Image


def _open(path):
    try: return tifffile.memmap(path, mode='r')              # uncompressed tifxyz: no full read per request
    except Exception: return tifffile.imread(path)


class XSec:
    def __init__(self, path):
        g = zarr.open_group(path, mode='r'); self.a = g['0']; at = g.attrs
        self.z0, self.step, self.x0, self.y0, self.sc = int(at['z0']), int(at['step']), float(at['x0']), float(at['y0']), float(at['scale'])
        self.n, self.H, self.W = self.a.shape
        smp = np.concatenate([np.asarray(self.a[k, ::8, ::8]).ravel() for k in np.linspace(0, self.n - 1, 9).astype(int)]); smp = smp[smp > 0]
        self.lo, self.hi = (int(np.percentile(smp, 1)), int(np.percentile(smp, 99.5))) if smp.size else (0, 255)

    def plane(self, z):
        k = int(np.clip(round((z - self.z0) / self.step), 0, self.n - 1)); return k, self.z0 + k * self.step

    def render(self, z, cx, cy, s, w, h, lo=None, hi=None):
        """w x h uint8 view of the plane nearest z: output pixel (u, v) shows L0 point (cx + (u + 0.5 - w / 2) s, cy + (v + 0.5 - h / 2) s)."""
        k, zk = self.plane(z); f = s / self.sc                  # plane px per output px
        X0 = (cx - w / 2 * s - self.x0) / self.sc; Y0 = (cy - h / 2 * s - self.y0) / self.sc
        xa, ya = max(int(np.floor(X0)), 0), max(int(np.floor(Y0)), 0)
        xb, yb = min(int(np.ceil(X0 + w * f)) + 1, self.W), min(int(np.ceil(Y0 + h * f)) + 1, self.H)
        if xb <= xa or yb <= ya: return np.zeros((h, w), np.uint8), zk
        im = Image.fromarray(np.ascontiguousarray(self.a[k, ya:yb, xa:xb])); r = max(1, int(f))
        if r > 1: im = im.reduce(r)                              # box filter before sampling when zoomed out
        box = ((X0 - xa) / r, (Y0 - ya) / r, (X0 - xa + w * f) / r, (Y0 - ya + h * f) / r)
        a = np.asarray(im.transform((w, h), Image.EXTENT, box, resample=Image.BILINEAR, fillcolor=0)).astype(np.float32)
        lo = self.lo if lo is None else lo; hi = self.hi if hi is None else max(hi, lo + 1)
        v = np.clip((a - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8); v[a == 0] = 0
        return v, zk


class Meshes:
    def __init__(self, root, strip, flat_fmt=None):
        self.root, self.s, self.lock = root, strip, threading.Lock()
        self.flat_fmt = flat_fmt or os.path.join(root, 'turns4_flat', '{T}')        # the meshes the strip was rendered from (comma list: first that exists)
        self.by_turn = {t['turn']: t for t in strip.turns}
        ok = lambda d: all(os.path.exists(os.path.join(root, d, f'{c}.tif')) for c in 'xyz')
        self.ring_turns = [t['turn'] for t in strip.turns if ok(f'turns4/{t["turn"]}')]
        self.flat_turns = {t['turn'] for t in strip.turns if self.flat_dir(t['turn'])}
        # strips without row-aligned turn meshes (e.g. PHerc0139's published segments): rings from the flattened meshes themselves
        self.flat_ring_turns = [t['turn'] for t in strip.turns if t['turn'] in self.flat_turns] if not self.ring_turns else []
        self._u, self._f, self._fr = {}, OrderedDict(), {}

    def flat_dir(self, T):
        for f in self.flat_fmt.split(','):
            d = os.path.expanduser(f.strip().format(T=T))
            if all(os.path.exists(os.path.join(d, f'{c}.tif')) for c in 'xyz'): return d
        return None

    def _unflat(self, T):                                       # (X, Y, row z) of the unflattened turn; row z from the mesh itself
        with self.lock:
            if T not in self._u:
                d = os.path.join(self.root, 'turns4', T); X, Y, Z = (_open(f'{d}/{c}.tif') for c in 'xyz')
                zz = np.array(Z[:, ::16], dtype=np.float32); zz[zz <= 0] = np.nan       # a copy: the memmap is read-only
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning); rz = np.nanmedian(zz, axis=1)   # empty rows -> nan
                self._u[T] = (X, Y, rz)
            return self._u[T]

    def _flat(self, T):
        with self.lock:
            if T not in self._f:
                d = self.flat_dir(T); self._f[T] = tuple(_open(f'{d}/{c}.tif') for c in 'xyz')
                while len(self._f) > 12: self._f.popitem(last=False)
            self._f.move_to_end(T); return self._f[T]

    def _flat_rings_mesh(self, T):                              # (X, Y, Z) float with NaN holes, for plane crossings
        with self.lock:
            if T not in self._fr:
                X, Y, Z = (np.asarray(_open(f'{self.flat_dir(T)}/{c}.tif'), np.float32) for c in 'xyz')
                ok = (X > 0) & (Y > 0) & (Z > 0); self._fr[T] = (X, Y, np.where(ok, Z, np.nan))
            return self._fr[T]

    def rings(self, z, every=4):
        """Every turn's intersection with the plane z: its unflattened row nearest z (within 3 voxels), every `every`-th column,
        rounded to voxels; -1 marks invalid points (pen up). Strips without row-aligned turn meshes: the flattened mesh's grid-column crossings of z."""
        out = []
        for T in self.flat_ring_turns:
            X, Y, Z = self._flat_rings_mesh(T); sz = Z - z; a, b = sz[:-1], sz[1:]
            cross = np.isfinite(a) & np.isfinite(b) & (((a <= 0) & (b > 0)) | ((a > 0) & (b <= 0)))
            r, c = np.nonzero(cross)
            if not len(r): continue
            o = np.lexsort((r, c)); r, c = r[o], c[o]; tt = a[r, c] / (a[r, c] - b[r, c])
            x = X[r, c] + tt * (X[r + 1, c] - X[r, c]); y = Y[r, c] + tt * (Y[r + 1, c] - Y[r, c])
            out.append(dict(turn=T, ring=self.by_turn[T].get('ring'), x=np.round(x).astype(np.int32).tolist(), y=np.round(y).astype(np.int32).tolist()))
        for T in self.ring_turns:
            X, Y, rz = self._unflat(T)
            if not np.isfinite(rz).any(): continue
            r = int(np.nanargmin(np.abs(rz - z)))
            if abs(rz[r] - z) > 3: continue
            x = np.asarray(X[r, ::every], np.float32); y = np.asarray(Y[r, ::every], np.float32); bad = ~((x > 0) & (y > 0))
            xs = np.round(x).astype(np.int32); ys = np.round(y).astype(np.int32); xs[bad] = -1; ys[bad] = -1
            out.append(dict(turn=T, ring=self.by_turn[T].get('ring'), x=xs.tolist(), y=ys.tolist()))
        return out

    def probe(self, X, Y):
        """Strip px -> turn, flattened node and its 3D point (nearest valid node within 4 nodes)."""
        t = next((t for t in self.s.turns if t['x0'] <= X < t['x0'] + t['w']), None)
        if t is None or t['turn'] not in self.flat_turns: return None
        ppn = float(t.get('px_per_node', 4.0)); u = (t['x0'] + t['w'] - 1 - X) if t.get('flipped') else (X - t['x0'])
        Xm, Ym, Zm = self._flat(t['turn']); i0, j0 = int((Y - t['y0']) // ppn), int(u // ppn); nh, nw = Xm.shape
        best = None
        for rad in range(5):
            ia, ib, ja, jb = max(i0 - rad, 0), min(i0 + rad + 1, nh), max(j0 - rad, 0), min(j0 + rad + 1, nw)
            if ia >= ib or ja >= jb: continue
            v = np.asarray(Xm[ia:ib, ja:jb]) > 0
            if v.any():
                ii, jj = np.nonzero(v); k = int(np.argmin((ii + ia - i0) ** 2 + (jj + ja - j0) ** 2)); best = (int(ii[k] + ia), int(jj[k] + ja)); break
        if best is None: return None
        i, j = best
        return dict(turn=t['turn'], ring=t.get('ring'), i=i, j=j, x=float(Xm[i, j]), y=float(Ym[i, j]), z=float(Zm[i, j]),
                    X=self._strip_x(t, j), Y=t['y0'] + ppn * i + ppn / 2, exact=(i, j) == (i0, j0))

    @staticmethod
    def _strip_x(t, j):                                         # node column -> strip px (centre of the node; flipped turns mirrored)
        ppn = float(t.get('px_per_node', 4.0)); u = ppn * j + ppn / 2
        return (t['x0'] + t['w'] - 1 - u) if t.get('flipped') else (t['x0'] + u)

    def locate(self, T, x, y, z, zwin=6.0):
        """3D point near turn T's surface -> the flattened node closest to it (within +-zwin in z) and its strip px."""
        if T not in self.flat_turns: return None
        Xm, Ym, Zm = self._flat(T); Zs = np.asarray(Zm); sel = (np.abs(Zs - z) <= zwin) & (Zs > 0)
        if not sel.any(): return None
        ii, jj = np.nonzero(sel); d2 = (np.asarray(Xm)[ii, jj] - x) ** 2 + (np.asarray(Ym)[ii, jj] - y) ** 2 + (Zs[ii, jj] - z) ** 2
        k = int(np.argmin(d2)); i, j = int(ii[k]), int(jj[k]); t = self.by_turn[T]
        ppn = float(t.get('px_per_node', 4.0))
        return dict(turn=T, ring=t.get('ring'), i=i, j=j, x=float(Xm[i, j]), y=float(Ym[i, j]), z=float(Zs[i, j]), dist=float(np.sqrt(d2[k])),
                    X=self._strip_x(t, j), Y=t['y0'] + ppn * i + ppn / 2)





def pull_planes(out, url, z0, z1, step, bbox, progress=None, threads=16):
    """Download the z cross-section planes (File > Pull z slices) from a public volume's level-1 array (url ends in /1; uncompressed uint8
    128^3 chunks): a plane every `step` L0 voxels from z0 to z1, cropped to bbox = [X0, X1, Y0, Y1] (L0 voxels) -> zarr like the packs'
    xsec.zarr (attrs z0, step, x0, y0, scale 2). Written to out + '.part' and renamed when complete. progress(done, total) per chunk row."""
    import json as _json, shutil, time as _time, urllib.request, urllib.error
    from concurrent.futures import ThreadPoolExecutor
    from numcodecs import Blosc
    URL = url.rstrip('/'); meta = _json.load(urllib.request.urlopen(URL + '/.zarray', timeout=60)); C = meta['chunks'][0]; sep = meta.get('dimension_separator', '.')
    assert meta['compressor'] is None and meta['dtype'] == '|u1', 'expected an uncompressed uint8 level-1 array'
    X0, X1, Y0, Y1 = [int(v) // 2 for v in bbox]; Wd, Hd = X1 - X0, Y1 - Y0; zs = np.arange(int(z0), int(z1) + 1, int(step)) // 2
    tmp = out.rstrip('/\\') + '.part'; shutil.rmtree(tmp, ignore_errors=True)
    kw = dict(shape=(len(zs), Hd, Wd), chunks=(1, 512, 512), dtype='u1', compressor=Blosc(cname='zstd', clevel=3, shuffle=Blosc.BITSHUFFLE), fill_value=0)
    try: g = zarr.open_group(tmp, mode='w', zarr_format=2); arr = zarr.open_array(os.path.join(tmp, '0'), mode='w', zarr_format=2, **kw)   # zarr 3
    except TypeError: g = zarr.open_group(tmp, mode='w'); arr = zarr.open_array(os.path.join(tmp, '0'), mode='w', **kw)                  # zarr 2
    g.attrs.update(z0=int(z0), step=int(step), x0=X0 * 2, y0=Y0 * 2, scale=2, source=URL, note='inkr File > Pull z slices (xsec.pull_planes)')
    def fetch(key):
        for t in range(6):
            try: return urllib.request.urlopen(f'{URL}/{key}', timeout=60).read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404): return None             # missing chunk = empty
            except Exception: _time.sleep(2 ** t)
        raise RuntimeError(f'download failed: {key}')
    cys = range(Y0 // C, (Y1 - 1) // C + 1); cxs = range(X0 // C, (X1 - 1) // C + 1); czs = sorted(set(int(z) // C for z in zs))
    for i, cz in enumerate(czs):
        sel = [(k, int(z) - cz * C) for k, z in enumerate(zs) if int(z) // C == cz]; buf = np.zeros((len(sel), Hd, Wd), np.uint8)
        keys = [(cy, cx) for cy in cys for cx in cxs]
        with ThreadPoolExecutor(threads) as ex:
            for (cy, cx), b in zip(keys, ex.map(lambda k: fetch(sep.join(map(str, (cz,) + k))), keys)):
                if b is None: continue
                blk = np.frombuffer(b, np.uint8).reshape(C, C, C)
                ya, yb = max(cy * C, Y0), min((cy + 1) * C, Y1); xa, xb = max(cx * C, X0), min((cx + 1) * C, X1)
                buf[:, ya - Y0:yb - Y0, xa - X0:xb - X0] = blk[[s for _, s in sel]][:, ya - cy * C:yb - cy * C, xa - cx * C:xb - cx * C]
        arr[sel[0][0]:sel[-1][0] + 1] = buf
        if progress: progress(i + 1, len(czs))
    shutil.rmtree(out, ignore_errors=True); os.replace(tmp, out); return out
