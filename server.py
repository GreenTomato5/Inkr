#!/usr/bin/env python3
"""strip_annotator/server.py STRIP_DIR [--annot DIR] [--port 8810]      (or without STRIP_DIR: the home screen, library + import only)

Local annotator for an unrolled scroll strip (strip_fs.py / dataset.py output: strip_ct.zarr + strip_ink.zarr, uint8 pyramids levels 0-5,
layout.json; the ink is optional: a strip without strip_ink.zarr, or whose layout lists no inked turns, is served as CT only). Serves 512-px PNG tiles of CT (windowed), ink (RGBA overlay) and the mask, plus a JSON API for edits. Open
http://127.0.0.1:PORT in a browser. Binds to 127.0.0.1 only.

Annotations live in ANNOT_DIR (default STRIP_DIR/annotations):
  events.jsonl  append-only edit log, one JSON event per line, fsync'd after every write. It is the single source of truth.
                {"t": "op", "id": n, "op": {...}}  /  {"t": "undo", "id": n}
                op kinds: mask stroke {"kind": "stroke", "mode": "add"|"remove", "r": radius_px, "pts": [[x, y], ...]}
                          mask rect   {"kind": "rect", "mode": ..., "x0", "y0", "x1", "y1"}
                          box         {"kind": "box", "cls": "char"|"noink", "x0", "y0", "x1", "y1"}
                          box delete  {"kind": "box_del", "target": op_id}
                          box change  {"kind": "box_set", "target": op_id, ["cls"], ["x0", "y0", "x1", "y1"], ["cut": 0-255 | null = automatic], ["src"], ["name": "α" | null]}
                          label brush {"kind": "lstroke", "mode": "ink"|"bg"|"erase", "r": radius_px, "pts": [[x, y], ...]}: paints the label
                                      of every box it crosses (after the box's own rule), drawn in the 3D label editor
                          ink brush   {"kind": "paint", "mode": "ink"|"bg"|"erase", "r": radius_px, "pts": [[x, y], ...]}: ink (or, 12-22, negative =
                                      certain background) labels painted freehand on the strip (tool K), anywhere, at full resolution; erase removes
                                      painted ink / negative only. Exported as certain ink
                                      (.twill tile 'painted', TIF export ink + supervision). Kept as sparse 512-px level-0 tiles rebuilt from the log.
                box "src": "cut" (default: ink map >= cut) or "labels" (the dataset's imported labels, strip_labels.zarr; dataset.py)
                box classes: char = complete character, charp = partial character, noink = certain no ink. "cut" = the box's ink cutoff on
                the strip's ink map (labels3d.py: ink = prediction >= cut inside the box).
                All coordinates are level-0 strip pixels (1 px = 1 voxel of 9.362 um).
  mask cache    mask_cache.npy + mask_cache.json: the mask rebuilt from the log, reused only when the log is unchanged.
  layout_sig.json  the strip layout the edits were drawn on (turn placement and size, not the images). A strip rebuilt later with more
                ink keeps the signature and reuses the annotations; a strip with a different layout is refused.
Shareable app (app/annotator_app.py, 12-19): ANNOT_HOME = the user's data folder (library/, viewers.json); ANNOT_HOME_URL = the home
screen's URL (shown as File > Home); ANNOT_PARENT_PID = the app's pid (the server exits when the app is gone).
The mask grid is the strip at 1/4 (MF = 4 px per cell = one node of the flattened turn meshes). Undo re-rasterises exactly the undone
op's bounding box from all remaining ops, so the mask always equals a fresh replay of the log.
"""
import argparse, hashlib, io, json, math, os, re, struct, sys, threading, time, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
import zarr
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labels3d import Labeler, label2d, box_cut, replay_boxes, merge as l3d_merge, VERSION as L3D_VERSION

T = 512                 # tile size (px of the tile's own level)
MF = 4                  # mask cell = MF x MF level-0 px
MAX_BODY = 8 << 20
HERE = os.path.dirname(os.path.abspath(__file__))


def _png_raw(a, ctype, extra=b''):
    """8-bit one-channel image as a PNG stored without compression: made in well under a millisecond, and size does not matter on localhost."""
    h, w = a.shape; rows = np.zeros((h, w + 1), np.uint8); rows[:, 1:] = a                # leading 0 = filter 'none'
    ch = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(d, zlib.crc32(t)))
    return b'\x89PNG\r\n\x1a\n' + ch(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, ctype, 0, 0, 0)) + extra + ch(b'IDAT', zlib.compress(rows.tobytes(), 0)) + ch(b'IEND', b'')


def png_grey(a): return _png_raw(a, 0)


def png_pal(a, pal):
    """Index image + 256 x 4 RGBA table (same pixels as an RGBA PNG, a quarter of the data)."""
    ch = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(d, zlib.crc32(t)))
    pal = np.asarray(pal, np.uint8); return _png_raw(a, 3, ch(b'PLTE', pal[:, :3].tobytes()) + ch(b'tRNS', pal[:, 3].tobytes()))


def png(arr, mode):
    b = io.BytesIO(); Image.fromarray(arr, mode).save(b, 'PNG', compress_level=1); return b.getvalue()


class Strip:
    """Read-only access to the uint8 pyramids (CT, optional ink) and the layout."""
    def __init__(self, d):
        self.dir = d
        self.layout = json.load(open(os.path.join(d, 'layout.json')))
        self.W, self.H = int(self.layout['width']), int(self.layout['height'])
        self.turns = [dict(turn=t['turn'], x0=int(t['x0']), y0=int(t['y0']), w=int(t['w']), h=int(t['h']), flipped=bool(t.get('flipped')), px_per_node=float(t.get('px_per_node', 4.0)),
                           ring=t.get('ring')) for t in self.layout['turns']]
        self.arr = {}
        for kind in ('ct', 'ink'):
            zp = os.path.join(d, f'strip_{kind}.zarr')
            if kind == 'ink' and not os.path.isdir(zp): continue
            g = zarr.open_group(zp, mode='r')
            levels = sorted(int(k) for k in g.array_keys() if k.isdigit())
            self.arr[kind] = [g[str(l)] for l in levels]
        lp_ = os.path.join(d, 'strip_labels.zarr')              # imported 2D labels (dataset.py): 0 none / 1 background / 2 ink, level 0
        self.limp = zarr.open_group(lp_, mode='r')['0'] if os.path.isdir(lp_) else None
        self.lpyr = []                                           # its pyramid (import_official_labels.py writes levels 0-5): the reference overlay (O)
        if self.limp is not None:
            lg = zarr.open_group(lp_, mode='r'); lv = sorted(int(k) for k in lg.array_keys() if k.isdigit())
            if lv == list(range(len(lv))): self.lpyr = [lg[str(l)] for l in lv]
        inked = self.layout.get('inked_turns')                  # strip.py lists the turns whose ink it placed (older strips: all of them)
        self.inked = [t['turn'] for t in self.turns] if inked is None else [str(n) for n in inked]
        if not self.inked: self.arr.pop('ink', None)
        self.has_ink = 'ink' in self.arr
        if not self.has_ink: self.inked = []
        self.ink_sets = []                                       # 12-29: more ink maps of the same strip (layout.json "ink_sets": [{id, label, store?, note?}]); no store = strip_ink.zarr
        if self.has_ink:
            for e in self.layout.get('ink_sets') or []:
                k = 'ink'
                if e.get('store'):
                    k = 'ink:' + str(e['id']); g = zarr.open_group(os.path.join(d, os.path.basename(e['store'])), mode='r')
                    self.arr[k] = [g[str(l)] for l in sorted(int(x) for x in g.array_keys() if x.isdigit())]
                    assert self.arr[k][0].shape == self.arr['ct'][0].shape, (k, self.arr[k][0].shape)
                self.ink_sets.append(dict(id=str(e['id']), label=str(e.get('label', e['id'])), note=str(e.get('note', '')), kind=k))
        self._ck, self._ck_lock = {}, threading.Lock()          # recently unpacked chunks (tile())
        self.nlev = min(len(a) for a in self.arr.values())
        assert self.arr['ct'][0].shape == (self.H, self.W), (self.arr['ct'][0].shape, self.H, self.W)
        top = self.nlev - 1
        self.small = {k: np.asarray(a[top][:]) for k, a in self.arr.items()}            # coarsest level, for the overview and CT defaults
        # Display defaults come from FULL-RESOLUTION samples: the coarse levels are 2x2 means, so their percentiles are far too narrow
        # (real strip: CT p1-p99.5 = 4-150 at 1/32 vs ~39-182 at level 0, which washed the CT out at working zoom).
        ct_px = self.sample_level0('ct', None)
        self.ct_lo, self.ct_hi = (int(np.percentile(ct_px, 1)), int(np.percentile(ct_px, 99.5))) if ct_px.size else (0, 255)
        if self.ct_hi <= self.ct_lo: self.ct_lo, self.ct_hi = 0, 255
        self.ink_floor = 0
        if self.has_ink:                                        # ink background level: p70 over the papyrus of the inked turns (the submission cutoff)
            ink_set = set(self.inked); ink_px = self.sample_level0('ink', [t for t in self.turns if t['turn'] in ink_set])
            self.ink_floor = int(np.percentile(ink_px, 70)) if ink_px.size else 0
        for e in self.ink_sets:                                 # each map has its own background level (p70 of the pixels it has read)
            v = self.sample_level0(e['kind'], None); v = v[v > 0]; e['floor'] = self.ink_floor if e['kind'] == 'ink' else int(np.percentile(v, 70)) if v.size else 0
        lp = os.path.join(d, 'layout.json')                    # strip id: every tile URL carries it, so a browser never shows another strip's cached tiles
        self.sid = hashlib.sha1(f'{os.path.abspath(d)}|{os.path.getmtime(lp)}|{self.W}x{self.H}'.encode()).hexdigest()[:12]

    def sample_level0(self, kind, turns, n=48, win=256, seed=0):
        """Level-0 pixels of `kind` on the papyrus (CT > 0) from n windows centred on random papyrus pixels of the coarsest level,
        restricted to the columns of `turns` (None = whole strip). Deterministic (fixed seed); ~n chunk reads."""
        sct = self.small['ct']; sx = sct.shape[1] / self.W; sy = sct.shape[0] / self.H
        ok = sct > 0
        if turns is not None:
            cols = np.zeros(sct.shape[1], bool)
            for t in turns: cols[int(t['x0'] * sx):int(math.ceil((t['x0'] + t['w']) * sx))] = True
            ok &= cols[None, :]
        cand = np.argwhere(ok)
        if not len(cand): return np.zeros(0, np.uint8)
        pick = cand[np.random.default_rng(seed).choice(len(cand), min(n, len(cand)), replace=False)]
        out = []
        for cy, cx in pick:
            y0 = int(np.clip((cy + 0.5) / sy - win // 2, 0, max(0, self.H - win))); x0 = int(np.clip((cx + 0.5) / sx - win // 2, 0, max(0, self.W - win)))
            c = np.asarray(self.arr['ct'][0][y0:y0 + win, x0:x0 + win]); sel = c > 0
            if turns is not None:                               # exact column restriction at level 0
                xs = np.arange(x0, x0 + c.shape[1]); inc = np.zeros(c.shape[1], bool)
                for t in turns: inc |= (xs >= t['x0']) & (xs < t['x0'] + t['w'])
                sel &= inc[None, :]
            v = c if kind == 'ct' else np.asarray(self.arr[kind][0][y0:y0 + win, x0:x0 + win])
            out.append(v[sel])
        return np.concatenate(out)

    def layout_signature(self):
        """What edits depend on: strip size, mask grid and where every turn sits. Not the pixel content."""
        key = dict(width=self.W, height=self.H, mf=MF, turns=[[t['turn'], t['x0'], t['y0'], t['w'], t['h'], t['flipped']] for t in self.turns])
        return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16], key

    def ink_kind(self, q):
        """which ink map a tile request wants (?set=ID); unknown or absent = the strip's main map"""
        i = (q.get('set') or [''])[0]
        return next((e['kind'] for e in self.ink_sets if e['id'] == i), 'ink')

    def level_shape(self, L):
        return self.arr['ct'][L].shape

    def tile(self, kind, L, tx, ty):
        if kind not in self.arr or not (0 <= L < self.nlev): return None
        a = self.arr[kind][L]; h, w = a.shape
        y0, x0 = ty * T, tx * T
        if y0 >= h or x0 >= w or y0 < 0 or x0 < 0: return None
        ch = getattr(a, 'chunks', None)
        if not ch or len(ch) != 2 or ch[0] % T or ch[1] % T or ch[0] * ch[1] > 4 << 20: return np.asarray(a[y0:min(y0 + T, h), x0:min(x0 + T, w)])
        cy, cx = y0 // ch[0], x0 // ch[1]; k = (kind, L, cy, cx)         # one stored chunk holds several tiles: unpack it once
        with self._ck_lock:
            e = self._ck.pop(k, None) or [threading.Lock(), None]; self._ck[k] = e
            while len(self._ck) > 96: self._ck.pop(next(iter(self._ck)))
        with e[0]:
            if e[1] is None: e[1] = np.asarray(a[cy * ch[0]:min((cy + 1) * ch[0], h), cx * ch[1]:min((cx + 1) * ch[1], w)])
        return e[1][y0 - cy * ch[0]:y0 - cy * ch[0] + T, x0 - cx * ch[1]:x0 - cx * ch[1] + T]


def pid_alive(pid):
    if not pid: return False
    if os.name == 'nt':                                      # os.kill(pid, 0) would terminate the process on Windows
        import ctypes
        k = ctypes.windll.kernel32; h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h: return False
        code = ctypes.c_ulong(); ok = k.GetExitCodeProcess(h, ctypes.byref(code)); k.CloseHandle(h); return bool(ok) and code.value == 259
    try: os.kill(int(pid), 0); return True
    except OSError: return False


def annot_lock_owner(d):
    """(pid, port) of the live viewer holding annotation folder d, or None. Two viewers appending to one events.jsonl would interleave
    their op ids, so a folder is served by one viewer at a time (server.lock: pid + port, removed on exit, ignored once its pid is gone)."""
    try: L = json.load(open(os.path.join(d, 'server.lock')))
    except (OSError, ValueError): return None
    return (L.get('pid'), L.get('port')) if L.get('pid') != os.getpid() and pid_alive(L.get('pid')) else None


class Annotations:
    """Edit log + derived mask + derived boxes. All mutation under self.lock."""
    def __init__(self, strip, d, port=None, readonly=False):
        self.s, self.dir = strip, d; os.makedirs(d, exist_ok=True)
        own = None if readonly else annot_lock_owner(d)      # readonly: scripts that only read (export.py) while a viewer runs
        if own: raise SystemExit(f'ANNOT_LOCKED: {d} is already open in another viewer (pid {own[0]}, http://127.0.0.1:{own[1]}/)')
        if port is not None:
            with open(os.path.join(d, 'server.lock'), 'w') as f: json.dump(dict(pid=os.getpid(), port=port, started=time.strftime('%Y-%m-%d %H:%M:%S')), f)
            import atexit; atexit.register(self.release)
        self.log_path = os.path.join(d, 'events.jsonl')
        self.lock = threading.RLock()
        self.mh, self.mw = -(-strip.H // MF), -(-strip.W // MF)
        self.ops = {}; self.order = []; self.alive = {}; self.next_id = 1
        if os.path.exists(self.log_path):
            with open(self.log_path) as f:
                for n, line in enumerate(f, 1):
                    line = line.strip()
                    if not line: continue
                    try: ev = json.loads(line)
                    except json.JSONDecodeError:
                        print(f'warning: events.jsonl line {n} is not valid JSON (truncated write?) - ignored', file=sys.stderr); continue
                    if ev.get('t') == 'op':
                        i = int(ev['id']); self.ops[i] = ev['op']; self.order.append(i); self.alive[i] = True; self.next_id = max(self.next_id, i + 1)
                    elif ev.get('t') == 'undo' and int(ev['id']) in self.alive:
                        self.alive[int(ev['id'])] = False
            with open(self.log_path, 'rb+') as f:              # a write torn by a crash leaves no final newline: terminate it so the
                f.seek(0, 2)                                    # next event starts on its own line instead of being glued to it
                if f.tell() > 0:
                    f.seek(-1, 2)
                    if f.read(1) != b'\n': f.write(b'\n'); f.flush(); os.fsync(f.fileno())
        self._check_layout()
        self.mask = self._load_or_rebuild_mask()
        self._ppyr = {}                                        # (ty, tx) -> {f: flags at 1/f}, built on demand, dropped when the tile changes
        self.paint = {}                                        # (ty, tx) -> uint8 T x T level-0 tile, 1 = painted ink, 2 = painted negative (ink brush)
        n = 0
        for i in self.order:
            if self.alive[i] and self.ops[i]['kind'] == 'paint': self._paint_raster(self.ops[i], None); n += 1
        if n: print(f'ink brush: {n} strokes, {sum(int(a.sum()) for a in self.paint.values())} px')

    def release(self):
        try:
            p = os.path.join(self.dir, 'server.lock')
            if json.load(open(p)).get('pid') == os.getpid(): os.remove(p)
        except (OSError, ValueError): pass

    def _check_layout(self):
        """Edits are strip pixels, valid only on the layout they were drawn on. The first start records the layout; a later start on a
        strip with another layout is refused (unless no edit was ever made), so a mask can never land on the wrong turn."""
        sig, key = self.s.layout_signature(); p = os.path.join(self.dir, 'layout_sig.json')
        if os.path.exists(p):
            try: old = json.load(open(p))
            except ValueError: old = {}
            if old.get('sig') == sig: return
            if self.order:
                raise SystemExit(f'refusing to start: the annotations in {self.dir} ({len(self.order)} edits) were drawn on another strip layout '
                                 f'(recorded {old.get("sig")} from {old.get("strip")}, this strip {sig}). Use --annot with a new folder for this strip.')
        tmp = p + '.tmp'
        with open(tmp, 'w') as f: json.dump(dict(sig=sig, strip=os.path.abspath(self.s.dir), recorded=time.strftime('%Y-%m-%d %H:%M:%S'), **key), f)
        os.replace(tmp, p)

    # ---------------------------------------------------------------------------------------------------------------- persistence
    def _log_digest(self):
        if not os.path.exists(self.log_path): return 'empty'
        h = hashlib.sha1()
        with open(self.log_path, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
        return h.hexdigest()

    def _load_or_rebuild_mask(self):
        cp, cm = os.path.join(self.dir, 'mask_cache.npy'), os.path.join(self.dir, 'mask_cache.json')
        dig = self._log_digest()
        try:
            meta = json.load(open(cm))
            if meta.get('digest') == dig and tuple(meta.get('shape', ())) == (self.mh, self.mw):
                m = np.load(cp); print(f'mask: cache reused ({int(m.sum())} cells)'); return m
        except (OSError, ValueError): pass
        m = np.zeros((self.mh, self.mw), np.uint8); t0 = time.time(); n = 0
        for i in self.order:
            if self.alive[i] and self.ops[i]['kind'] in ('stroke', 'rect'): self._raster(m, self.ops[i], None); n += 1
        print(f'mask: rebuilt from {n} ops in {time.time() - t0:.1f}s ({int(m.sum())} cells)')
        self._save_cache(m, dig); return m

    def _save_cache(self, m, dig=None):
        cp, cm = os.path.join(self.dir, 'mask_cache.npy'), os.path.join(self.dir, 'mask_cache.json')
        np.save(cp + '.tmp.npy', m); os.replace(cp + '.tmp.npy', cp)
        with open(cm + '.tmp', 'w') as f: json.dump(dict(digest=dig or self._log_digest(), shape=[self.mh, self.mw]), f)
        os.replace(cm + '.tmp', cm)

    def _append(self, ev):
        line = json.dumps(ev, separators=(',', ':')) + '\n'
        with open(self.log_path, 'a') as f:
            f.write(line); f.flush(); os.fsync(f.fileno())

    # ---------------------------------------------------------------------------------------------------------------- geometry
    def _bbox_cells(self, op):
        """Inclusive-exclusive cell bbox [cy0, cy1) x [cx0, cx1) touched by a mask op, clipped to the grid."""
        if op['kind'] == 'stroke':
            p = np.asarray(op['pts'], float).reshape(-1, 2); r = float(op['r'])
            x0, y0 = p.min(0) - r; x1, y1 = p.max(0) + r
        else:
            x0, y0, x1, y1 = op['x0'], op['y0'], op['x1'], op['y1']
        cx0 = max(0, int(math.floor(x0 / MF))); cy0 = max(0, int(math.floor(y0 / MF)))
        cx1 = min(self.mw, int(math.ceil(x1 / MF)) + 1); cy1 = min(self.mh, int(math.ceil(y1 / MF)) + 1)
        return cy0, cy1, cx0, cx1

    def _raster(self, m, op, clip):
        """Apply one mask op to array m (assignment: add -> 1, remove -> 0), restricted to clip = (cy0, cy1, cx0, cx1) or its own bbox.
        A cell is covered when its centre ((c + 0.5) * MF in level-0 px) lies inside the shape."""
        cy0, cy1, cx0, cx1 = self._bbox_cells(op)
        if clip is not None:
            cy0, cy1, cx0, cx1 = max(cy0, clip[0]), min(cy1, clip[1]), max(cx0, clip[2]), min(cx1, clip[3])
        if cy1 <= cy0 or cx1 <= cx0: return
        val = 1 if op['mode'] == 'add' else 0
        if op['kind'] == 'rect':
            yc = (np.arange(cy0, cy1) + 0.5) * MF; xc = (np.arange(cx0, cx1) + 0.5) * MF
            ys = (yc >= min(op['y0'], op['y1'])) & (yc <= max(op['y0'], op['y1'])); xs = (xc >= min(op['x0'], op['x1'])) & (xc <= max(op['x0'], op['x1']))
            sub = m[cy0:cy1, cx0:cx1]; sub[np.ix_(ys, xs)] = val; return
        p = np.asarray(op['pts'], float).reshape(-1, 2); r = float(op['r']); r2 = r * r
        segs = [(p[0], p[0])] if len(p) == 1 else list(zip(p[:-1], p[1:]))
        for a, b in segs:                                   # capsule per segment, evaluated on the segment's own cell window
            sx0 = max(cx0, int(math.floor((min(a[0], b[0]) - r) / MF))); sx1 = min(cx1, int(math.ceil((max(a[0], b[0]) + r) / MF)) + 1)
            sy0 = max(cy0, int(math.floor((min(a[1], b[1]) - r) / MF))); sy1 = min(cy1, int(math.ceil((max(a[1], b[1]) + r) / MF)) + 1)
            if sx1 <= sx0 or sy1 <= sy0: continue
            X = (np.arange(sx0, sx1) + 0.5)[None, :] * MF; Y = (np.arange(sy0, sy1) + 0.5)[:, None] * MF
            d = b - a; L2 = float(d @ d)
            if L2 == 0: dist2 = (X - a[0]) ** 2 + (Y - a[1]) ** 2
            else:
                t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / L2, 0, 1)
                dist2 = (X - (a[0] + t * d[0])) ** 2 + (Y - (a[1] + t * d[1])) ** 2
            sub = m[sy0:sy1, sx0:sx1]; sub[dist2 <= r2] = val

    # ---------------------------------------------------------------------------------------------------------------- API
    def boxes(self):
        out = replay_boxes([(i, self.ops[i]) for i in self.order if self.alive[i] and self.ops[i]['kind'] in ('box', 'box_set', 'box_del')])
        strokes = [(i, self.ops[i]) for i in self.order if self.alive[i] and self.ops[i]['kind'] == 'lstroke']
        for b in out:
            b['turn'] = self.turn_at(b['x0'], b['y0'])
            pt = [dict(id=i, mode=o['mode'], r=o['r'], pts=o['pts']) for i, o in strokes if self._hits(o, b)]
            if pt: b['paint'] = pt
        return out

    def _hits(self, op, b):                                    # label-brush stroke bbox overlaps the box
        bb = op.get('_bb')
        if bb is None:
            p = np.asarray(op['pts'], float).reshape(-1, 2); r = float(op['r']); bb = op['_bb'] = (*(p.min(0) - r), *(p.max(0) + r))
        return bb[0] < b['x1'] and bb[2] > b['x0'] and bb[1] < b['y1'] and bb[3] > b['y0']

    def turn_at(self, x, y):
        for t in self.s.turns:
            if t['x0'] <= x < t['x0'] + t['w']: return t['turn']
        return None

    def validate(self, op):
        k = op.get('kind'); W, H = self.s.W, self.s.H
        num = lambda v: isinstance(v, (int, float)) and math.isfinite(v)
        if k == 'stroke':
            assert op.get('mode') in ('add', 'remove'), 'mode'
            assert num(op.get('r')) and 1 <= op['r'] <= 4096, 'radius'
            pts = op.get('pts'); assert isinstance(pts, list) and 1 <= len(pts) <= 20000, 'pts'
            assert all(isinstance(q, list) and len(q) == 2 and num(q[0]) and num(q[1]) for q in pts), 'pts values'
            return dict(kind='stroke', mode=op['mode'], r=float(op['r']), pts=[[round(float(q[0]), 1), round(float(q[1]), 1)] for q in pts])
        if k == 'lstroke':                                    # label brush (3D label editor): ink / background / erase
            assert op.get('mode') in ('ink', 'bg', 'erase'), 'mode'
            assert num(op.get('r')) and 0.5 <= op['r'] <= 512, 'radius'
            pts = op.get('pts'); assert isinstance(pts, list) and 1 <= len(pts) <= 20000, 'pts'
            assert all(isinstance(q, list) and len(q) == 2 and num(q[0]) and num(q[1]) for q in pts), 'pts values'
            return dict(kind='lstroke', mode=op['mode'], r=round(float(op['r']), 2), pts=[[round(float(q[0]), 1), round(float(q[1]), 1)] for q in pts])
        if k == 'paint':                                      # ink brush on the strip: ink / bg (negative, 12-22) / erase (painted only)
            assert op.get('mode') in ('ink', 'bg', 'erase'), 'mode'
            assert num(op.get('r')) and 0.5 <= op['r'] <= 512, 'radius'
            pts = op.get('pts'); assert isinstance(pts, list) and 1 <= len(pts) <= 20000, 'pts'
            assert all(isinstance(q, list) and len(q) == 2 and num(q[0]) and num(q[1]) for q in pts), 'pts values'
            return dict(kind='paint', mode=op['mode'], r=round(float(op['r']), 2), pts=[[round(float(q[0]), 1), round(float(q[1]), 1)] for q in pts])
        if k in ('rect', 'box'):
            assert all(num(op.get(c)) for c in ('x0', 'y0', 'x1', 'y1')), 'coords'
            x0, x1 = sorted((float(op['x0']), float(op['x1']))); y0, y1 = sorted((float(op['y0']), float(op['y1'])))
            x0, x1 = max(0.0, x0), min(float(W), x1); y0, y1 = max(0.0, y0), min(float(H), y1)
            assert x1 > x0 and y1 > y0, 'empty rectangle'
            if k == 'rect':
                assert op.get('mode') in ('add', 'remove'), 'mode'
                return dict(kind='rect', mode=op['mode'], x0=round(x0, 1), y0=round(y0, 1), x1=round(x1, 1), y1=round(y1, 1))
            assert op.get('cls') in ('char', 'charp', 'noink', 'note'), 'cls'   # char = complete character, charp = partial, note = comment box (no label)
            out = dict(kind='box', cls=op['cls'], x0=int(round(x0)), y0=int(round(y0)), x1=int(round(x1)), y1=int(round(y1)))
            assert out['x1'] > out['x0'] and out['y1'] > out['y0'], 'empty box'
            if op.get('src', 'cut') != 'cut': assert op['src'] == 'labels' and self.s.limp is not None, 'src'; out['src'] = 'labels'
            if op.get('name'): out['name'] = self._name(op['name'])
            if op.get('text'): out['text'] = self._text(op['text'])
            if op.get('cut') is not None: assert num(op['cut']) and 0 <= op['cut'] <= 255, 'cut'; out['cut'] = int(round(op['cut']))
            elif op.get('cut_off') and out['cls'] != 'noink':     # the toolbar offset: cut = this box's automatic cutoff + offset, fixed now
                out['cut_off'] = self._off(op['cut_off']); out['cut'] = self._cut_from_off(out, out['cut_off'])
            return out
        if k == 'box_set':
            tid = op.get('target'); assert isinstance(tid, int) and any(b['id'] == tid for b in self.boxes()), 'no such box'
            out = dict(kind='box_set', target=tid)
            if 'cls' in op: assert op['cls'] in ('char', 'charp', 'noink', 'note'), 'cls'; out['cls'] = op['cls']
            if 'text' in op: out['text'] = self._text(op['text']) if op['text'] else None
            if 'src' in op: assert op['src'] == 'cut' or (op['src'] == 'labels' and self.s.limp is not None), 'src'; out['src'] = op['src']
            if 'name' in op: out['name'] = self._name(op['name']) if op['name'] else None
            if any(c in op for c in ('x0', 'y0', 'x1', 'y1')):
                assert all(num(op.get(c)) for c in ('x0', 'y0', 'x1', 'y1')), 'coords'
                x0, x1 = sorted((float(op['x0']), float(op['x1']))); y0, y1 = sorted((float(op['y0']), float(op['y1'])))
                x0, x1 = max(0.0, x0), min(float(W), x1); y0, y1 = max(0.0, y0), min(float(H), y1)
                c = dict(x0=int(round(x0)), y0=int(round(y0)), x1=int(round(x1)), y1=int(round(y1))); assert c['x1'] > c['x0'] and c['y1'] > c['y0'], 'empty box'
                out.update(c)
            if 'cut' in op:
                assert op['cut'] is None or (num(op['cut']) and 0 <= op['cut'] <= 255), 'cut'
                out['cut'] = None if op['cut'] is None else int(round(op['cut']))
            elif 'cut_off' in op:                                # offset from the box's automatic cutoff (0 = automatic)
                off = self._off(op['cut_off']); cur = next(b for b in self.boxes() if b['id'] == tid)
                c = {k: out.get(k, cur[k]) for k in ('x0', 'y0', 'x1', 'y1')}
                out['cut_off'] = off; out['cut'] = None if off == 0 else self._cut_from_off(c, off)
            assert len(out) > 2, 'nothing to change'
            return out
        if k == 'box_del':
            tid = op.get('target'); assert isinstance(tid, int) and any(b['id'] == tid for b in self.boxes()), 'no such box'
            return dict(kind='box_del', target=tid)
        raise AssertionError(f'unknown kind {k!r}')

    @staticmethod
    def _name(v):                                            # what the letter is (e.g. 'α', 'ω?', 'αι'): free text, trimmed, at most 24 characters
        assert isinstance(v, str) and len(v.strip()) <= 24 and not any(c in v for c in '\n\r\t'), 'name: text of at most 24 characters'
        return v.strip() or None

    @staticmethod
    def _text(v):                                            # a comment box's text (reviews): free text, at most 4000 characters
        assert isinstance(v, str) and len(v) <= 4000, 'text: at most 4000 characters'
        return v.strip() or None

    @staticmethod
    def _off(v):
        assert isinstance(v, (int, float)) and math.isfinite(v) and -255 <= v <= 255, 'cut_off'
        return int(round(v))

    def _cut_from_off(self, c, off):                          # automatic (Otsu) cutoff of the box at corners c, plus off, in 0-255
        auto = box_cut(self.s, dict(c, cut=None))[1]; assert auto is not None, 'no ink map: no automatic cutoff to offset'
        return int(min(255, max(0, auto + off)))

    def apply(self, raw):
        with self.lock:
            op = self.validate(raw); i = self.next_id; self.next_id += 1
            self._append(dict(t='op', id=i, op=op))            # log first: a crash after this replays the op on restart
            self.ops[i] = op; self.order.append(i); self.alive[i] = True
            bbox = None
            if op['kind'] in ('stroke', 'rect'): self._raster(self.mask, op, None); bbox = self._bbox_cells(op)
            if op['kind'] == 'paint': self._paint_raster(op, None); return dict(id=i, kind='paint', bbox=self._paint_bbox(op))
            return dict(id=i, kind=op['kind'], bbox=self._bbox_px(bbox))

    def undo(self):
        with self.lock:
            live = [i for i in self.order if self.alive[i]]
            if not live: return dict(undone=None)
            i = live[-1]; op = self.ops[i]
            self._append(dict(t='undo', id=i)); self.alive[i] = False
            bbox = None
            if op['kind'] in ('stroke', 'rect'):
                bbox = self._bbox_cells(op); cy0, cy1, cx0, cx1 = bbox
                self.mask[cy0:cy1, cx0:cx1] = 0
                for j in self.order:                         # exact replay of every remaining mask op over the undone box
                    if self.alive[j] and self.ops[j]['kind'] in ('stroke', 'rect'): self._raster(self.mask, self.ops[j], bbox)
            if op['kind'] == 'paint':                        # same for the ink brush: clear its box, replay the remaining paint strokes
                pb = self._paint_bbox(op); self._paint_clear(pb)
                for j in self.order:
                    if self.alive[j] and self.ops[j]['kind'] == 'paint': self._paint_raster(self.ops[j], pb)
                return dict(undone=i, kind='paint', bbox=pb)
            return dict(undone=i, kind=op['kind'], bbox=self._bbox_px(bbox))

    # ---------------------------------------------------------------------------------------------------------------- ink brush
    def _paint_bbox(self, op):
        """Level-0 px box [x0, y0, x1, y1) touched by a paint stroke, clipped to the strip."""
        p = np.asarray(op['pts'], float).reshape(-1, 2); r = float(op['r'])
        x0, y0 = np.floor(p.min(0) - r); x1, y1 = np.ceil(p.max(0) + r) + 1
        return [max(0, int(x0)), max(0, int(y0)), min(self.s.W, int(x1)), min(self.s.H, int(y1))]

    def _paint_clear(self, bb):
        x0, y0, x1, y1 = bb
        for ty in range(y0 // T, (y1 - 1) // T + 1):
            for tx in range(x0 // T, (x1 - 1) // T + 1):
                a = self.paint.get((ty, tx))
                if a is None: continue
                a[max(0, y0 - ty * T):max(0, min(T, y1 - ty * T)), max(0, x0 - tx * T):max(0, min(T, x1 - tx * T))] = 0
                self._ppyr.pop((ty, tx), None)
                if not a.any(): del self.paint[(ty, tx)]

    def _paint_raster(self, op, clip):
        """Apply one paint stroke (ink -> 1, bg -> 2, erase -> 0) at full resolution; a pixel is covered when its centre lies within r of the
        stroke polyline. clip = [x0, y0, x1, y1) level-0 px limits the change (undo replay)."""
        bx0, by0, bx1, by1 = self._paint_bbox(op)
        if clip is not None: bx0, by0, bx1, by1 = max(bx0, clip[0]), max(by0, clip[1]), min(bx1, clip[2]), min(by1, clip[3])
        if bx1 <= bx0 or by1 <= by0: return
        val = {'ink': 1, 'bg': 2}.get(op['mode'], 0); r = float(op['r']); r2 = r * r
        p = np.asarray(op['pts'], float).reshape(-1, 2); segs = [(p[0], p[0])] if len(p) == 1 else list(zip(p[:-1], p[1:]))
        for a, b in segs:
            sx0 = max(bx0, int(math.floor(min(a[0], b[0]) - r))); sx1 = min(bx1, int(math.ceil(max(a[0], b[0]) + r)) + 1)
            sy0 = max(by0, int(math.floor(min(a[1], b[1]) - r))); sy1 = min(by1, int(math.ceil(max(a[1], b[1]) + r)) + 1)
            if sx1 <= sx0 or sy1 <= sy0: continue
            X = (np.arange(sx0, sx1) + 0.5)[None, :]; Y = (np.arange(sy0, sy1) + 0.5)[:, None]; d = b - a; L2 = float(d @ d)
            if L2 == 0: dist2 = (X - a[0]) ** 2 + (Y - a[1]) ** 2
            else:
                t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / L2, 0, 1)
                dist2 = (X - (a[0] + t * d[0])) ** 2 + (Y - (a[1] + t * d[1])) ** 2
            hit = dist2 <= r2
            if not hit.any(): continue
            for ty in range(sy0 // T, (sy1 - 1) // T + 1):
                for tx in range(sx0 // T, (sx1 - 1) // T + 1):
                    ya, yb = max(sy0, ty * T), min(sy1, (ty + 1) * T); xa, xb = max(sx0, tx * T), min(sx1, (tx + 1) * T)
                    h = hit[ya - sy0:yb - sy0, xa - sx0:xb - sx0]
                    if not h.any(): continue
                    tile = self.paint.get((ty, tx))
                    if tile is None:
                        if val == 0: continue
                        tile = self.paint[(ty, tx)] = np.zeros((T, T), np.uint8)
                    tile[ya - ty * T:yb - ty * T, xa - tx * T:xb - tx * T][h] = val; self._ppyr.pop((ty, tx), None)
                    if val == 0 and not tile.any(): del self.paint[(ty, tx)]

    def _paint_flags(self, py, px, a, f):
        """Tile (py, px) at 1/f as flags (1 = some ink, 2 = some negative), each level made from the one below and kept until the tile changes."""
        c = self._ppyr.setdefault((py, px), {})
        if f not in c:
            if f == 1: c[1] = a                                   # stored values are already the flags: 1 ink, 2 negative
            else:
                b = self._paint_flags(py, px, a, f // 2); c[f] = b[::2, ::2] | b[1::2, ::2] | b[::2, 1::2] | b[1::2, 1::2]
        return c[f]

    def paint_tile(self, L, tx, ty):
        """Painted labels at level L as bit flags per px (1 = some painted ink in the block, 2 = some painted negative), or None outside the strip."""
        h, w = self.s.level_shape(L); y0, x0 = ty * T, tx * T
        if y0 >= h or x0 >= w or y0 < 0 or x0 < 0: return None
        th, tw = min(T, h - y0), min(T, w - x0); f = 2 ** L; out = np.zeros((th, tw), np.uint8)
        X0, Y0, X1, Y1 = x0 * f, y0 * f, (x0 + tw) * f, (y0 + th) * f
        with self.lock:
            for (py, px), a in self.paint.items():
                if px * T >= X1 or (px + 1) * T <= X0 or py * T >= Y1 or (py + 1) * T <= Y0: continue
                a = self._paint_flags(py, px, a, min(f, T))
                n = a.shape[0]; gy, gx = (py * T) // f, (px * T) // f
                ya, yb = max(gy, y0), min(gy + n, y0 + th); xa, xb = max(gx, x0), min(gx + n, x0 + tw)
                if yb <= ya or xb <= xa: continue
                o = out[ya - y0:yb - y0, xa - x0:xb - x0]; np.bitwise_or(o, a[ya - gy:yb - gy, xa - gx:xb - gx], out=o)
        return out

    def painted_turns(self, val=1):
        """Painted ink (val 1; val 2 = painted negative) per turn, in turn-image px (un-flipped): {turn: bool (h, w)}; turns without it are left out."""
        out = {}
        with self.lock: tiles = list(self.paint.items())
        for (py, px), a in tiles:
            if not a.any(): continue
            for t in self.s.turns:
                X0, X1 = max(px * T, t['x0']), min((px + 1) * T, t['x0'] + t['w']); Y0, Y1 = max(py * T, t['y0']), min((py + 1) * T, t['y0'] + t['h'])
                if X1 <= X0 or Y1 <= Y0: continue
                sub = a[Y0 - py * T:Y1 - py * T, X0 - px * T:X1 - px * T] == val
                if not sub.any(): continue
                M = out.get(t['turn'])
                if M is None: M = out[t['turn']] = np.zeros((t['h'], t['w']), bool)
                u0, u1 = X0 - t['x0'], X1 - t['x0']
                if t['flipped']: M[Y0 - t['y0']:Y1 - t['y0'], t['w'] - u1:t['w'] - u0] |= sub[:, ::-1]
                else: M[Y0 - t['y0']:Y1 - t['y0'], u0:u1] |= sub
        return out

    def paint_strokes(self):
        with self.lock: return [(i, self.ops[i]) for i in self.order if self.alive[i] and self.ops[i]['kind'] == 'paint']

    def _bbox_px(self, b):
        if b is None: return None
        cy0, cy1, cx0, cx1 = b; return [cx0 * MF, cy0 * MF, cx1 * MF, cy1 * MF]

    def mask_tile(self, L, tx, ty):
        h, w = self.s.level_shape(L); y0, x0 = ty * T, tx * T
        if y0 >= h or x0 >= w or y0 < 0 or x0 < 0: return None
        th, tw = min(T, h - y0), min(T, w - x0); f = 2 ** L
        with self.lock:
            if f >= MF:                                       # each tile px covers k x k cells: max-pool
                k = f // MF; cy0, cx0 = y0 * k, x0 * k
                sub = self.mask[cy0:cy0 + th * k, cx0:cx0 + tw * k]
                ph, pw = th * k - sub.shape[0], tw * k - sub.shape[1]
                if ph or pw: sub = np.pad(sub, ((0, ph), (0, pw)))
                out = sub.reshape(th, k, tw, k).max((1, 3))
            else:                                             # each cell covers k x k tile px: repeat
                k = MF // f; cy0, cx0 = (y0 * f) // MF, (x0 * f) // MF
                sub = self.mask[cy0:cy0 + -(-th // k), cx0:cx0 + -(-tw // k)].copy()
                out = np.repeat(np.repeat(sub, k, 0), k, 1)[:th, :tw]
                ph, pw = th - out.shape[0], tw - out.shape[1]
                if ph or pw: out = np.pad(out, ((0, ph), (0, pw)))
        return out

    def mask_overview(self, oh, ow):
        with self.lock:
            m = self.mask
            ys = np.linspace(0, m.shape[0], oh + 1).astype(int); xs = np.linspace(0, m.shape[1], ow + 1).astype(int)
            rows = np.maximum.reduceat(m, ys[:-1], axis=0) if m.shape[0] else m
            return np.maximum.reduceat(rows, xs[:-1], axis=1)



class LetterSvc:
    """Letter examples (View > Letter examples, key L): every named box of every dataset of this strip's scroll (viewers.json entries with
    the same "scroll"; this dataset's boxes live, the others read from their events.jsonl), grouped by Greek letter. A name counts for each
    Greek letter in it ('αι' -> α and ι); case, accents and final / lunate sigma are folded; '?' marks the example as uncertain."""
    GREEK = 'αβγδεζηθικλμνξοπρστυφχψω'
    FOLD = {'ς': 'σ', 'ϲ': 'σ', 'Ϲ': 'σ', 'ϐ': 'β', 'ϑ': 'θ', 'ϕ': 'φ', 'ϖ': 'π', 'ϱ': 'ρ', 'ϰ': 'κ', 'µ': 'μ'}

    def __init__(self, strip, annot, viewers_path):
        self.s, self.a, self.vp = strip, annot, viewers_path; self._strips = {}; self.lock = threading.Lock()
        self.scroll = strip_settings(strip.dir)[0].get('scroll')

    @classmethod
    def letters_of(cls, name):
        import unicodedata
        s = ''.join(c for c in unicodedata.normalize('NFD', str(name)) if not unicodedata.combining(c))
        out = []
        for c in s:
            c = cls.FOLD.get(c, c).lower(); c = cls.FOLD.get(c, c)
            if c in cls.GREEK and c not in out: out.append(c)
        return out

    def datasets(self):
        """[(key, label, strip_dir, annot_dir, url, is_this)] of this scroll; the open dataset first."""
        me = os.path.abspath(self.s.dir); out = [('0', 'this dataset', me, os.path.abspath(self.a.dir), None, True)]
        try: V = json.load(open(self.vp)) if self.vp and os.path.exists(self.vp) else []
        except Exception: V = []
        for v in V:
            sd = v.get('strip')
            if not sd or v.get('scroll') != self.scroll: continue
            sd = sd if os.path.isabs(sd) else os.path.join(HERE, sd); sd = os.path.abspath(os.path.expanduser(sd))
            if sd == me:
                out[0] = ('0', v.get('label') or 'this dataset', me, out[0][3], v.get('url'), True); continue
            if not os.path.isfile(os.path.join(sd, 'layout.json')): continue
            try: ad = strip_settings(sd)[0]['annot']
            except Exception: continue
            if os.path.isfile(os.path.join(ad, 'events.jsonl')): out.append((str(len(out)), v.get('label') or os.path.basename(sd), sd, ad, v.get('url'), False))
        # older versions of the same annotations (re-flattened / re-laid-out strips; migrate_*.py writes migrated_from.json) count once:
        # one dataset per lineage, the open one, else the most recently edited
        def root(ad, seen=()):
            try: src = json.load(open(os.path.join(ad, 'migrated_from.json'))).get('old_annot')
            except Exception: src = None
            src = os.path.abspath(src) if src else None
            return ad if not src or src == ad or src in seen or not os.path.isdir(src) else root(src, seen + (ad,))
        best = {}
        for d in out:
            r = root(d[3]); m = os.path.getmtime(os.path.join(d[3], 'events.jsonl')) if os.path.exists(os.path.join(d[3], 'events.jsonl')) else 0
            if r not in best or d[5] or (not best[r][1][5] and m > best[r][0]): best[r] = (m, d)
        keep = {id(v[1]) for v in best.values()}
        return [d for d in out if id(d) in keep]

    def index(self):
        res = {c: [] for c in self.GREEK}; other = []; ds = []
        for key, label, sd, ad, url, me in self.datasets():
            if me:
                with self.a.lock: boxes = self.a.boxes()
            else:
                try: boxes = labels3d_read_boxes(ad)
                except Exception: continue
            lay = self.s.turns if me else json.load(open(os.path.join(sd, 'layout.json')))['turns']; n = 0
            for b in boxes:
                if not b.get('name') or b['cls'] == 'noink': continue
                t = next((u['turn'] for u in lay if u['x0'] <= (b['x0'] + b['x1']) / 2 < u['x0'] + u['w']), None)
                ex = dict(ds=key, id=b['id'], name=b['name'], cls=b['cls'], turn=t, w=b['x1'] - b['x0'], h=b['y1'] - b['y0'], uncertain='?' in b['name'],
                          box=[b['x0'], b['y0'], b['x1'], b['y1']])
                L = self.letters_of(b['name']); n += 1
                for c in L: res[c].append(ex)
                if not L: other.append(ex)
            ds.append(dict(key=key, label=label, url=url, this=me, named=n))
        return dict(scroll=self.scroll, letters=res, other=other, datasets=ds)

    def strip_for(self, key):
        d = next((x for x in self.datasets() if x[0] == key), None)
        if d is None: return None
        if d[5]: return self.s
        with self.lock:
            if d[2] not in self._strips: self._strips[d[2]] = Strip(d[2])
            return self._strips[d[2]]

    def _other_boxes(self, ad):
        """Boxes of another dataset with their label-brush strokes attached (as Annotations.boxes does), read only."""
        ops, alive, order = {}, {}, []
        with open(os.path.join(ad, 'events.jsonl')) as f:
            for line in f:
                try: ev = json.loads(line)
                except ValueError: continue
                if ev.get('t') == 'op': i = int(ev['id']); ops[i] = ev['op']; alive[i] = True; order.append(i)
                elif ev.get('t') == 'undo' and int(ev['id']) in alive: alive[int(ev['id'])] = False
        out = replay_boxes([(i, ops[i]) for i in order if alive[i] and ops[i]['kind'] in ('box', 'box_set', 'box_del')])
        strokes = [(i, ops[i]) for i in order if alive[i] and ops[i]['kind'] == 'lstroke']
        for b in out:
            pt = []
            for i, o in strokes:
                p = np.asarray(o['pts'], float).reshape(-1, 2); r = float(o['r']); lo, hi = p.min(0) - r, p.max(0) + r
                if lo[0] < b['x1'] and hi[0] > b['x0'] and lo[1] < b['y1'] and hi[1] > b['y0']: pt.append(dict(id=i, mode=o['mode'], r=o['r'], pts=o['pts']))
            if pt: b['paint'] = pt
        return out

    def label_for(self, key, bid, labels_svc):
        """(box, 2D label of the box crop: 2 ink, 1 background) exactly as the export makes it, or (None, None)."""
        d = next((x for x in self.datasets() if x[0] == key), None)
        if d is None: return None, None
        if d[5]:
            with self.a.lock: b = next((q for q in self.a.boxes() if q['id'] == bid), None)
            return (b, labels_svc.label(b)) if b is not None and labels_svc is not None else (b, None)
        b = next((q for q in self._other_boxes(d[3]) if q['id'] == bid), None)
        if b is None: return None, None
        S_ = self.strip_for(key); c = None
        if b['cls'] != 'noink' and b.get('src', 'cut') == 'cut': c = b['cut'] if b.get('cut') is not None else box_cut(S_, dict(b, cut=None))[1]
        return b, label2d(S_, b, cut=c)

    def crop(self, key, box, h=160, mode='mix', margin=14, lab=None):
        S_ = self.strip_for(key)
        if S_ is None: return None
        bx0, by0 = int(box[0]), int(box[1])
        x0, y0, x1, y1 = [int(v) for v in box]; x0, y0 = max(0, x0 - margin), max(0, y0 - margin); x1, y1 = min(S_.W, x1 + margin), min(S_.H, y1 + margin)
        if x1 <= x0 or y1 <= y0: return None
        ct = np.asarray(S_.arr['ct'][0][y0:y1, x0:x1]).astype(np.float32)
        g = np.clip((ct - S_.ct_lo) * (255.0 / max(1, S_.ct_hi - S_.ct_lo)), 0, 255); rgb = np.repeat(g[..., None], 3, -1)
        if mode != 'ct' and S_.has_ink:
            ink = np.asarray(S_.arr['ink'][0][y0:y1, x0:x1]).astype(np.float32); fl = S_.ink_floor
            al = (np.clip((ink - fl) / max(1.0, 255.0 - fl), 0, 1) * 0.85)[..., None]
            rgb = rgb * (1 - al) + np.array([255, 210, 0], np.float32) * al
        if lab is not None:                                    # the box's label as exported: red ink, green background (as Labels P)
            L = np.zeros(rgb.shape[:2], np.uint8); oy, ox = by0 - y0, bx0 - x0; lh, lw = min(lab.shape[0], L.shape[0] - oy), min(lab.shape[1], L.shape[1] - ox)
            if lh > 0 and lw > 0: L[oy:oy + lh, ox:ox + lw] = lab[:lh, :lw]
            for v, col, a_ in ((1, (40, 220, 120), 0.35), (2, (255, 40, 60), 0.7)):
                m = L == v; rgb[m] = rgb[m] * (1 - a_) + np.array(col, np.float32) * a_
        im = Image.fromarray(rgb.clip(0, 255).astype(np.uint8)); h = int(min(512, max(32, h)))
        if im.height != h: im = im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS)
        b = io.BytesIO(); im.save(b, 'PNG', compress_level=1); return b.getvalue()


def labels3d_read_boxes(annot_dir):
    from labels3d import read_boxes
    return read_boxes(annot_dir)


class LabelSvc:
    """Ink labels from the boxes (labels3d.py): 2D label tiles for the strip (exactly what the export uses), the 3D label of one box
    (cached on disk under ANNOT/labels3d/box_<id>/ with key.json = what it was made from) and the export of all boxes."""
    COL = {2: (255, 40, 60, 210), 1: (40, 220, 120, 120)}

    def __init__(self, strip, annot, flat_fmt, ct_url=None, afvs=None):
        self.s, self.a = strip, annot; self.out = os.path.join(annot.dir, 'labels3d'); self.lock = threading.Lock(); self.run_lock = threading.Lock()
        self._lab, self._cut = {}, {}; self.export = dict(running=False, done=0, total=0, errors=[], finished=None)
        self.labeler = None
        if ct_url == 'none': print('3D labels: off (no scan URL for this strip)'); flat_fmt = None
        if flat_fmt:
            kw = dict(ct_url=ct_url) if ct_url else {}
            try: one = bool(json.load(open(os.path.join(strip.dir, 'strip.json'))).get('one_sheet'))      # one continuous sheet in 50 cm pieces (onesheet.py)
            except (OSError, ValueError): one = False
            if one: from onesheet import OneSheetLabeler as Lab
            else: Lab = Labeler
            L = Lab(strip, flat_fmt, afvs=afvs, **kw); n = sum(L.has_mesh(t['turn']) for t in strip.turns)
            if n: self.labeler = L
            print(f'3D labels: {n}/{len(strip.turns)} turns have a flattened mesh at {flat_fmt}')

    @staticmethod
    def sig(b): return (b['cls'], b['x0'], b['y0'], b['x1'], b['y1'], b.get('cut'), b.get('src', 'cut'), tuple(p['id'] for p in b.get('paint') or ()))

    def cut(self, b):
        k = (b['x0'], b['y0'], b['x1'], b['y1'])
        with self.lock:
            if k not in self._cut: self._cut[k] = box_cut(self.s, dict(b, cut=None))[1]
            while len(self._cut) > 4000: self._cut.pop(next(iter(self._cut)))
            auto = self._cut[k]
        return (b['cut'] if b.get('cut') is not None else auto), auto

    def label(self, b):
        k = self.sig(b)
        with self.lock: lab = self._lab.get(k)
        if lab is None:
            lab = label2d(self.s, b, cut=self.cut(b)[0] if b['cls'] != 'noink' and b.get('src', 'cut') == 'cut' else None)
            with self.lock:
                self._lab[k] = lab
                while len(self._lab) > 400: self._lab.pop(next(iter(self._lab)))
        return lab

    def tile(self, L, tx, ty):
        h, w = self.s.level_shape(L); y0, x0 = ty * T, tx * T
        if y0 >= h or x0 >= w or y0 < 0 or x0 < 0: return None
        th, tw = min(T, h - y0), min(T, w - x0); f = 2 ** L; X0, Y0, X1, Y1 = x0 * f, y0 * f, (x0 + tw) * f, (y0 + th) * f
        out = np.zeros((th, tw), np.uint8)
        with self.a.lock: boxes = self.a.boxes()
        for b in boxes:
            if b['cls'] == 'note' or b['x1'] <= X0 or b['x0'] >= X1 or b['y1'] <= Y0 or b['y0'] >= Y1: continue
            lab = self.label(b); oy, ox = b['y0'] % f, b['x0'] % f; hh, ww = lab.shape
            if f > 1:                                       # block max on the global level-L grid (ink 2 wins over background 1)
                P = np.zeros(((oy + hh + f - 1) // f * f, (ox + ww + f - 1) // f * f), np.uint8); P[oy:oy + hh, ox:ox + ww] = lab
                lab = P.reshape(P.shape[0] // f, f, P.shape[1] // f, f).max((1, 3))
            gy, gx = b['y0'] // f, b['x0'] // f              # level-L origin of lab
            ya, xa = max(gy, y0), max(gx, x0); yb, xb = min(gy + lab.shape[0], y0 + th), min(gx + lab.shape[1], x0 + tw)
            if yb <= ya or xb <= xa: continue
            sub = lab[ya - gy:yb - gy, xa - gx:xb - gx]; o = out[ya - y0:yb - y0, xa - x0:xb - x0]; np.maximum(o, sub, out=o)
        if not out.any(): return np.zeros((th, tw, 4), np.uint8)
        rgba = np.zeros((th, tw, 4), np.uint8)
        for v, c in self.COL.items(): rgba[out == v] = c
        return rgba

    def box(self, bid):
        with self.a.lock: return next((b for b in self.a.boxes() if b['id'] == bid), None)

    def prefetch_near(self, b, n=6):
        """After a box opens: download (disk cache only) the CT of the n boxes before and after it in strip order, nearest first, so
        moving to the next box needs no download. A newer call replaces a running one."""
        if self.labeler is None: return
        if getattr(self, '_pf_stop', None) is not None: self._pf_stop.set()
        stop = self._pf_stop = threading.Event()
        def work():
            try:
                with self.a.lock: boxes = sorted(self.a.boxes(), key=lambda q: (q['x0'], q['y0']))
                ids = [q['id'] for q in boxes]
                if b.get('id') not in ids: return
                i = ids.index(b['id']); order = []
                for k in range(1, n + 1):
                    order += [boxes[j] for j in (i + k, i - k) if 0 <= j < len(boxes)]
                for q in order:
                    if stop.is_set(): return
                    with self.run_lock: keys = self.labeler.ct_keys(q)          # geometry only (mesh sampling), no CT read
                    self.labeler.ct().prefetch(keys, threads=8, stop=stop)
            except Exception as e: print(f'prefetch: {e}', flush=True)
        threading.Thread(target=work, daemon=True).start()

    def prefetch_all(self):
        """Download the CT of every box (disk cache; e.g. File > Download CT for all boxes). Progress in self.pf_all."""
        if self.labeler is None: return dict(error='no 3D labels for this strip')
        if getattr(self, 'pf_all', {}).get('running'): return dict(self.pf_all)
        self.pf_all = st = dict(running=True, boxes=0, total=0, chunks=0, error=None)
        def work():
            try:
                with self.a.lock: boxes = sorted(self.a.boxes(), key=lambda q: (q['x0'], q['y0']))
                st['total'] = len(boxes)
                for q in boxes:
                    with self.run_lock: keys = self.labeler.ct_keys(q)
                    st['chunks'] += self.labeler.ct().prefetch(keys, threads=12); st['boxes'] += 1
            except Exception as e: st['error'] = str(e)
            finally: st['running'] = False
        threading.Thread(target=work, daemon=True).start(); return dict(st)

    def run3d(self, b, force=False):
        """3D label of one box (cached: reused while the box, its cutoff, the parameters and the mesh are unchanged)."""
        if self.labeler is None: raise ValueError('no flattened turn meshes for this strip (server --flat)')
        L = self.labeler; d = os.path.join(self.out, f'box_{b["id"]}'); kp = os.path.join(d, 'key.json')
        T = b.get('turn'); md = L.mesh_dir(T) if T else ''
        key = dict(box=[b['cls'], b['x0'], b['y0'], b['x1'], b['y1']], cut=b.get('cut'), src=b.get('src', 'cut'), paint=[p['id'] for p in b.get('paint') or []],
                   params=L.p, version=L3D_VERSION, mesh=md,
                   mesh_mtime=os.path.getmtime(os.path.join(md, 'x.tif')) if md and os.path.exists(os.path.join(md, 'x.tif')) else None)
        if not force and os.path.exists(kp) and os.path.exists(os.path.join(d, 'stats.json')):
            try:
                if json.load(open(kp)) == json.loads(json.dumps(key)): return json.load(open(os.path.join(d, 'stats.json'))), True
            except ValueError: pass
        with self.run_lock:
            st, arrays = L.run(b, self.out, log=lambda m: print(m, flush=True))
            if arrays is None:
                os.makedirs(d, exist_ok=True); json.dump(st, open(os.path.join(d, 'stats.json'), 'w'), indent=1)
                for f in (('check.png', 'labels3d.npz') if st.get('view_only') else ('view.npz', 'check.png', 'labels3d.npz')):
                    if os.path.exists(os.path.join(d, f)): os.remove(os.path.join(d, f))
            with open(kp + '.tmp', 'w') as f: json.dump(key, f)
            os.replace(kp + '.tmp', kp)
        return st, False

    def file_path(self, kind):                                # ANNOT/exports/<strip>_<time>.<twill|trill>
        d = os.path.join(self.a.dir, 'exports'); os.makedirs(d, exist_ok=True)
        return os.path.join(d, f'{os.path.basename(os.path.abspath(self.s.dir))}_{time.strftime("%m%d_%H%M%S")}.{kind}')

    def write_file(self, path, boxes, vox=None):
        import trillwill
        cfg = {}
        try: cfg = json.load(open(os.path.join(self.s.dir, 'strip.json')))
        except Exception: pass
        info = dict(scroll=cfg.get('scroll', 'PHerc0814'), strip=os.path.abspath(self.s.dir), annot=os.path.abspath(self.a.dir),
                    volume_url=getattr(self.labeler, 'ct_url', None) if self.labeler else cfg.get('ct_url'),
                    voxel_um=float(self.s.layout.get('px_um', 9.362)), strip_note=self.s.layout.get('note'), layout_turns=len(self.s.turns))
        painted = dict(turns=self.a.painted_turns(1), bg=self.a.painted_turns(2), strokes=self.a.paint_strokes())   # ink brush: certain ink / negative
        return trillwill.write(path, self.s, boxes, label2d, self.cut, mesh_dir=self.labeler.mesh_dir if self.labeler else None, info=info, vox=vox, painted=painted)

    def make_tifs(self):
        """File > Export labels as TIFs: villa's training layout (one folder per labelled turn: <seg>_inklabels.tif,
        <seg>_supervision_mask.tif, ct.tif, ink.tif, mesh/ tifxyz; segments.json) under ANNOT/exports/tifs_<time>/, made from a fresh .twill."""
        import trillwill
        p, _ = self.make_twill(); out = p[:-len('.twill')] + '_tifs'; m = trillwill.to_tifs(p, out); return out, len(m['turns'])

    def import_labels(self, path):
        """File > Import labels: the boxes (class, cutoff, letter name) and 3D brush strokes of a .twill / .trill, placed on this strip by
        winding name and position on the winding (turn px), so any copy of the same dataset works even if its strip is laid out differently.
        Boxes already here (same class and place) and strokes already here are skipped; anything that cannot be placed is reported."""
        import zipfile
        with zipfile.ZipFile(path) as z: man = json.loads(z.read('manifest.json'))
        T = {t['turn']: t for t in self.s.turns}; rep = dict(boxes_added=0, boxes_skipped_existing=0, strokes_added=0, strokes_skipped_existing=0, problems=[])
        with self.a.lock: have = {(b['cls'], b['x0'], b['y0'], b['x1'], b['y1']) for b in self.a.boxes()}
        def fits(name):
            t = T.get(name); r = man.get('turns', {}).get(name)
            if t is None: return None, f'winding {name} is not in this strip'
            if r and list(r['image_hw']) != [t['h'], t['w']]: return None, f'winding {name} has another size here ({t["h"]}x{t["w"]} vs {r["image_hw"][0]}x{r["image_hw"][1]}): a different flattening'
            return t, None
        for b in man.get('boxes', []):
            t, why = fits(b['turn'])
            if t is None: rep['problems'].append(f'box {b["id"]}: {why}'); continue
            if b.get('src', 'cut') != 'cut': rep['problems'].append(f'box {b["id"]}: its label came from an imported label image (not carried)'); continue
            u0, v0, u1, v1 = b['turn_box']
            x0, x1 = (t['x0'] + t['w'] - u1, t['x0'] + t['w'] - u0) if t['flipped'] else (t['x0'] + u0, t['x0'] + u1)
            op = dict(kind='box', cls=b['cls'], x0=x0, y0=t['y0'] + v0, x1=x1, y1=t['y0'] + v1)
            if (op['cls'], op['x0'], op['y0'], op['x1'], op['y1']) in have: rep['boxes_skipped_existing'] += 1; continue
            if b.get('cut') is not None and b['cls'] != 'noink': op['cut'] = b['cut']
            if b.get('name'): op['name'] = b['name']
            try: self.a.apply(op); rep['boxes_added'] += 1
            except Exception as e: rep['problems'].append(f'box {b["id"]}: {e}')
        with self.a.lock: old = {(o['mode'], o['r'], json.dumps(o['pts'])) for i, o in enumerate(self.a.ops) if o and self.a.alive[i] and o.get('kind') == 'lstroke'} if isinstance(self.a.ops, list) else \
                          {(o['mode'], o['r'], json.dumps(o['pts'])) for i, o in self.a.ops.items() if o and self.a.alive.get(i) and o.get('kind') == 'lstroke'}
        for k in man.get('strokes', []):
            t, why = fits(k['turn'])
            if t is None: rep['problems'].append(f'stroke {k["id"]}: {why}'); continue
            pts = [[round(float((t['x0'] + t['w'] - 1 - u) if t['flipped'] else (t['x0'] + u)), 1), round(float(t['y0'] + vv), 1)] for u, vv in k['pts_turn']]
            if (k['mode'], round(float(k['r']), 2), json.dumps(pts)) in old: rep['strokes_skipped_existing'] += 1; continue
            try: self.a.apply(dict(kind='lstroke', mode=k['mode'], r=k['r'], pts=pts)); rep['strokes_added'] += 1
            except Exception as e: rep['problems'].append(f'stroke {k["id"]}: {e}')
        have_p = {(o['mode'], o['r'], json.dumps(o['pts'])) for _, o in self.a.paint_strokes()}; rep.update(paint_added=0, paint_skipped_existing=0)
        for k in man.get('paint_strokes', []):                 # ink-brush strokes (turn px), placed like the label-brush strokes
            t, why = fits(k['turn'])
            if t is None: rep['problems'].append(f'ink-brush stroke {k["id"]}: {why}'); continue
            pts = [[round(float((t['x0'] + t['w'] - 1 - u) if t['flipped'] else (t['x0'] + u)), 1), round(float(t['y0'] + vv), 1)] for u, vv in k['pts_turn']]
            if (k['mode'], round(float(k['r']), 2), json.dumps(pts)) in have_p: rep['paint_skipped_existing'] += 1; continue
            try: self.a.apply(dict(kind='paint', mode=k['mode'], r=k['r'], pts=pts)); rep['paint_added'] += 1
            except Exception as e: rep['problems'].append(f'ink-brush stroke {k["id"]}: {e}')
        rep['source'] = dict(format=man.get('format'), scroll=man.get('scroll'), made=man.get('made'), boxes=len(man.get('boxes', [])), strokes=len(man.get('strokes', [])),
                             paint_strokes=len(man.get('paint_strokes', [])))
        return rep

    def make_twill(self):
        with self.a.lock: boxes = self.a.boxes()
        p = self.file_path('twill'); m = self.write_file(p, boxes); return p, m

    def start_export(self):
        with self.lock:
            if self.export['running']: return dict(self.export)
            with self.a.lock: boxes = self.a.boxes()
            self.export = dict(running=True, done=0, total=len(boxes), errors=[], finished=None, out=self.out)
        def work():
            ok = []
            for b in boxes:
                if b['cls'] == 'note': self.export['done'] += 1; continue          # comment boxes carry no label
                try: self.run3d(b); ok.append(b['id'])
                except Exception as e: self.export['errors'].append(f'box {b["id"]}: {e}')
                self.export['done'] += 1
            if self.labeler: self.labeler.flush()                  # background writes of labels3d.npz finish first
            ni, nb = l3d_merge(self.out, ok)
            json.dump(dict(version=L3D_VERSION, strip=os.path.abspath(self.s.dir), annot=self.a.dir, flat=self.labeler.flat_fmt if self.labeler else None,
                           boxes=ok, vox_ink=ni, vox_bg=nb, made=time.strftime('%Y-%m-%d %H:%M:%S'), errors=self.export['errors']),
                      open(os.path.join(self.out, 'summary.json'), 'w'), indent=1)
            try:                                              # the .trill: 3D voxels + the 2D view, one file (trillwill.py)
                A_ = np.load(os.path.join(self.out, 'labels3d_all.npz')); okb = [b for b in boxes if b['id'] in set(ok)]
                p_ = self.file_path('trill'); self.write_file(p_, okb, dict(zyx=A_['zyx'], v=A_['v'], labels3d_version=L3D_VERSION,
                                                                          labels3d_params=dict(self.labeler.p) if self.labeler else None))
                self.export['trill'] = os.path.basename(p_)
            except Exception as e: self.export['errors'].append(f'trill: {e}')
            self.export.update(running=False, finished=time.strftime('%H:%M:%S'), vox_ink=ni, vox_bg=nb, boxes_ok=len(ok))
        os.makedirs(self.out, exist_ok=True); threading.Thread(target=work, daemon=True).start(); return dict(self.export)


PAL_PAINT = np.zeros((256, 4), np.uint8); PAL_PAINT[1] = PAL_PAINT[3] = (0, 230, 255, 255); PAL_PAINT[2] = (255, 150, 50, 235)     # flags: 1 ink, 2 negative
PAL_MASK = np.zeros((256, 4), np.uint8); PAL_MASK[1:] = (255, 48, 48, 255)


class Handler(BaseHTTPRequestHandler):
    server_version = 'strip-annotator/1'
    protocol_version = 'HTTP/1.1'                          # connections stay open between tiles
    disable_nagle_algorithm = True

    def log_message(self, fmt, *args):
        if getattr(self, '_code', 200) >= 400: sys.stderr.write('%s %s\n' % (self.address_string(), fmt % args))

    def _send(self, code, body, ctype, cache=False):
        self._code = code
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'max-age=86400, immutable' if cache else 'no-store')
        self.end_headers(); self.wfile.write(body)

    def _empty(self):                                      # nothing on this tile: the page skips it
        self._code = 204; self.send_response(204); self.send_header('Cache-Control', 'max-age=86400, immutable'); self.end_headers()

    def _json(self, obj, code=200): self._send(code, json.dumps(obj).encode(), 'application/json')

    def _json_cors(self, obj):                            # readable from the other local viewers (the strip switch shows each one's box count)
        body = json.dumps(obj).encode(); self.send_response(200); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store'); self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers(); self.wfile.write(body)

    def _int(self, q, k, d, lo, hi):
        try: v = int(q.get(k, [d])[0])
        except ValueError: v = d
        return max(lo, min(hi, v))

    def do_GET(self):
        S, A = self.server.strip, self.server.annot
        u = urlparse(self.path); q = parse_qs(u.query); p = u.path
        try:
            if p in ('/', '/index.html'):
                return self._send(200, open(os.path.join(HERE, 'index.html'), 'rb').read(), 'text/html; charset=utf-8')
            if p.startswith('/static/'):                     # bundled files (three.js for the 3D editor: works offline)
                f = os.path.normpath(os.path.join(HERE, p.lstrip('/')))
                if not f.startswith(os.path.join(HERE, 'static') + os.sep) or not os.path.isfile(f): return self._send(404, b'', 'text/plain')
                ct = 'text/javascript' if f.endswith('.js') else 'text/plain; charset=utf-8'
                return self._send(200, open(f, 'rb').read(), ct, cache=True)
            if p == '/open': return self._open(q)
            if S is None:                                    # home screen: no strip, only the library, import and the viewers list
                if p == '/api/info': return self._json(dict(home=True, lib=DATA_LIB(), home_url=os.environ.get('ANNOT_HOME_URL')))
                if p == '/api/summary': return self._json_cors(dict(boxes=0, home=True))
                if p == '/viewers.json':
                    vp = self.server.viewers_path
                    try: return self._json(json.load(open(vp)) if vp and os.path.exists(vp) else [])
                    except Exception: return self._json([])
                if p in ('/api/fs', '/api/library', '/api/import_status', '/api/scan'): return self._library(p, q)
                return self._json(dict(error='no dataset open (home screen)'), 404)
            if p == '/api/info':
                return self._json(dict(width=S.W, height=S.H, levels=S.nlev, tile=T, mf=MF, ct_lo=S.ct_lo, ct_hi=S.ct_hi, ink_floor=S.ink_floor, sid=S.sid, turns=S.turns, has_ink=S.has_ink, inked=S.inked, ink_sets=S.ink_sets,
                                      
                                       px_um=S.layout.get('px_um', 9.362), strip=os.path.abspath(S.dir), annot=os.path.abspath(A.dir), has_labels=S.limp is not None, has_ref=bool(S.lpyr),
                                       home_url=os.environ.get('ANNOT_HOME_URL')))
            if p == '/viewers.json':                       # other strips (batches) for the switch in the top bar; re-read on every request
                vp = getattr(self.server, 'viewers_path', None)
                try: return self._json(json.load(open(vp)) if vp and os.path.exists(vp) else [])
                except Exception: return self._json([])
            if p == '/api/summary':
                with A.lock: bx = A.boxes()
                cnt = {}
                for b in bx: cnt[b['cls']] = cnt.get(b['cls'], 0) + 1
                return self._json_cors(dict(boxes=len(bx), by_cls=cnt, turns=len(S.turns), width=S.W, has_ink=S.has_ink, strip=os.path.basename(os.path.abspath(S.dir))))
            if p == '/api/boxes':
                with A.lock: return self._json(A.boxes())
            if p in ('/api/comments', '/api/comments.json'):       # comment boxes (reviews): text, strip box, turn and turn-local box
                with A.lock: bx = [b for b in A.boxes() if b['cls'] == 'note']
                out = []
                for b in sorted(bx, key=lambda b: (b['x0'], b['y0'])):
                    t = next((u for u in S.turns if u['turn'] == b.get('turn')), None)
                    out.append(dict(id=b['id'], text=b.get('text') or '', turn=b.get('turn'), ring=t.get('ring') if t else None, strip_box=[b['x0'], b['y0'], b['x1'], b['y1']],
                                    turn_box=[b['x0'] - t['x0'], b['y0'] - t['y0'], b['x1'] - t['x0'], b['y1'] - t['y0']] if t else None))
                if p.endswith('.json'):
                    body = json.dumps(dict(strip=os.path.abspath(S.dir), comments=out), indent=1).encode(); self._code = 200; self.send_response(200)
                    self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body)))
                    self.send_header('Content-Disposition', 'attachment; filename="comments.json"'); self.end_headers(); self.wfile.write(body); return
                return self._json(out)
            if p == '/api/letters': return self._json(self.server.letters.index())
            if p == '/api/letter_crop':                          # ?ds=<dataset key>&box=x0,y0,x1,y1&h=160&mode=mix|ct
                bx = [int(float(v)) for v in q.get('box', [''])[0].split(',')]
                if len(bx) != 4: return self._json(dict(error='box'), 400)
                ds_ = q.get('ds', ['0'])[0]; lab_ = None
                if q.get('lab', ['0'])[0] == '1' and q.get('id'):         # the box's own label (ds + id), drawn over the crop
                    _, lab_ = self.server.letters.label_for(ds_, int(q['id'][0]), getattr(self.server, 'labels', None))
                png_ = self.server.letters.crop(ds_, bx, h=self._int(q, 'h', 160, 32, 512), mode=q.get('mode', ['mix'])[0], lab=lab_)
                if png_ is None: return self._send(404, b'', 'text/plain')
                return self._send(200, png_, 'image/png', cache=True)    # URL carries the box corners
            if p in ('/api/export_twill', '/api/download'):    # .twill made now (2D, seconds); .trill comes from the full Export (3D)
                LS = self.server.labels
                if p == '/api/export_twill': fp, _ = LS.make_twill()
                else:
                    fp = os.path.join(A.dir, 'exports', os.path.basename(q.get('f', [''])[0]))
                    if not (fp.endswith(('.twill', '.trill')) and os.path.isfile(fp)): return self._json(dict(error='no such export'), 404)
                body = open(fp, 'rb').read(); self._code = 200; self.send_response(200)
                self.send_header('Content-Type', 'application/zip'); self.send_header('Content-Length', str(len(body)))
                self.send_header('Content-Disposition', f'attachment; filename="{os.path.basename(fp)}"'); self.send_header('Cache-Control', 'no-store')
                self.end_headers(); self.wfile.write(body); return
            if p in ('/api/xinfo', '/api/probe', '/api/rings', '/api/locate', '/xsec.png'): return self._xsec(p, q)
            if p in ('/api/fs', '/api/library', '/api/import_status', '/api/dataset_info', '/api/scan'): return self._library(p, q)
            if p.startswith('/api/label') or p.startswith('/labels3d/') or p in ('/api/boxcut', '/api/export_status'): return self._labels(p, q)
            m = re.fullmatch(r'/tile/(ct|ink|mask|lab|paint|ref)/(\d+)/(\d+)/(\d+)\.png', p)
            if m:
                kind, L, tx, ty = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
                if L >= S.nlev: return self._send(404, b'', 'text/plain')
                if kind == 'ref':                                 # imported reference labels: magenta ink, faint blue supervised background
                    if L >= len(S.lpyr): return self._send(404, b'', 'text/plain')
                    a_ = S.lpyr[L]; h_, w_ = a_.shape; y0_, x0_ = ty * T, tx * T
                    if y0_ >= h_ or x0_ >= w_: return self._send(404, b'', 'text/plain')
                    a = np.asarray(a_[y0_:min(y0_ + T, h_), x0_:min(x0_ + T, w_)]); rgba = np.zeros(a.shape + (4,), np.uint8)
                    rgba[a == 2] = (255, 40, 200, 230); rgba[a == 1] = (70, 130, 255, 60)
                    return self._send(200, png(rgba, 'RGBA'), 'image/png', cache=True)
                if kind == 'paint':                               # ink brush: solid cyan where painted ink, orange where painted negative
                    a = A.paint_tile(L, tx, ty)
                    if a is None: return self._send(404, b'', 'text/plain')
                    if not a.any(): return self._empty()
                    return self._send(200, png_pal(a, PAL_PAINT), 'image/png', cache=True)    # URL carries a version -> safe to cache
                if kind == 'lab':
                    a = self.server.labels.tile(L, tx, ty)
                    if a is None: return self._send(404, b'', 'text/plain')
                    if not a.any(): return self._empty()
                    return self._send(200, png(a, 'RGBA'), 'image/png', cache=True)    # URL carries the boxes' version
                if kind == 'mask':
                    a = A.mask_tile(L, tx, ty)
                    if a is None: return self._send(404, b'', 'text/plain')
                    if not a.any(): return self._empty()
                    return self._send(200, png_pal(a, PAL_MASK), 'image/png', cache=True)    # URL carries a version -> safe to cache
                a = S.tile(S.ink_kind(q) if kind == 'ink' else kind, L, tx, ty)
                if a is None: return self._send(404, b'', 'text/plain')
                if kind == 'ct':
                    lo = self._int(q, 'lo', S.ct_lo, 0, 254); hi = self._int(q, 'hi', S.ct_hi, lo + 1, 255)
                    v = np.clip((np.arange(256, dtype=np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8); v[0] = 0      # one table for all 256 values
                    return self._send(200, png_grey(v[a]), 'image/png', cache=True)
                g = self._int(q, 'g', 100, 20, 500) / 100.0; fl = self._int(q, 'fl', S.ink_floor, 0, 254)
                pal = np.zeros((256, 4), np.uint8); pal[:, 0] = 255; pal[:, 1] = 210
                pal[:, 3] = (255.0 * np.clip((np.arange(256, dtype=np.float32) - fl) / (255.0 - fl), 0, 1) ** g).astype(np.uint8)
                return self._send(200, png_pal(a, pal), 'image/png', cache=True)
            m = re.fullmatch(r'/overview/(ct|ink|mask)\.png', p)
            if m:
                kind = m.group(1); ow = self._int(q, 'w', 1600, 16, 8192); oh = self._int(q, 'h', 48, 4, 512)
                if kind == 'mask':
                    a = A.mask_overview(oh, ow); rgba = np.zeros(a.shape + (4,), np.uint8); rgba[..., 0] = 255; rgba[..., 1] = 48; rgba[..., 2] = 48; rgba[..., 3] = a * 255
                    return self._send(200, png(rgba, 'RGBA'), 'image/png')
                if kind not in S.small: return self._send(404, b'', 'text/plain')
                a = S.small[S.ink_kind(q) if kind == 'ink' else kind]
                im = Image.fromarray(a).resize((ow, oh), Image.BOX)
                if kind == 'ct':
                    lo = self._int(q, 'lo', S.ct_lo, 0, 254); hi = self._int(q, 'hi', S.ct_hi, lo + 1, 255)
                    v = np.asarray(im).astype(np.float32); v = np.clip((v - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
                    return self._send(200, png(v, 'L'), 'image/png', cache=True)
                fl = self._int(q, 'fl', S.ink_floor, 0, 254)
                v = np.asarray(im).astype(np.float32); rgba = np.zeros(v.shape + (4,), np.uint8); rgba[..., 0] = 255; rgba[..., 1] = 210
                rgba[..., 3] = (255.0 * np.clip((v - fl) / (255.0 - fl), 0, 1)).astype(np.uint8)
                return self._send(200, png(rgba, 'RGBA'), 'image/png', cache=True)
            return self._send(404, b'not found', 'text/plain')
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _xsec(self, p, q):
        X, M = getattr(self.server, "xsec", None), getattr(self.server, "meshes", None)
        f = lambda k: float(q[k][0])
        try:
            if p == '/api/xinfo':
                return self._json(dict(xsec=X is not None, meshes=M is not None and bool(M.ring_turns or M.flat_ring_turns), ring_turns=len(M.ring_turns) + len(M.flat_ring_turns) if M else 0,
                                       flat_turns=len(M.flat_turns) if M else 0, z0=X.z0 if X else None, step=X.step if X else None,
                                       z1=X.z0 + (X.n - 1) * X.step if X else None, lo=X.lo if X else None, hi=X.hi if X else None,
                                       pullable=X is None and bool(getattr(self.server, 'xsec_spec', None)), pull_mb=xsec_pull_mb(getattr(self.server, 'xsec_spec', None)),
                                       pull=getattr(self.server, 'pull', None)))
            if p == '/xsec.png' and X:
                w = self._int(q, 'w', 512, 16, 4096); h = self._int(q, 'h', 512, 16, 4096); sc = min(64.0, max(0.05, f('s')))
                lo = self._int(q, 'lo', X.lo, 0, 254); hi = self._int(q, 'hi', X.hi, 1, 255)
                img, _ = X.render(f('z'), f('cx'), f('cy'), sc, w, h, lo, hi); return self._send(200, png(img, 'L'), 'image/png', cache=True)
            if M is None: return self._json(dict(error='no turn meshes'), 404)
            if p == '/api/rings':
                z = f('z'); return self._json(dict(z=z, rings=M.rings(z)))
            r = M.probe(f('x'), f('y')) if p == '/api/probe' else M.locate(q.get('turn', [''])[0], f('x'), f('y'), f('z'))
            return self._json(r) if r else self._json(dict(error='no mesh point there'), 404)
        except (KeyError, ValueError, IndexError) as e:
            return self._json(dict(error=f'bad request: {e}'), 400)

    def _labels(self, p, q):
        LS = self.server.labels
        try:
            if p == '/api/export_status': return self._json(dict(LS.export))
            if p == '/api/label_info': return self._json(dict(enabled=LS.labeler is not None, flat=LS.labeler.flat_fmt if LS.labeler else None, out=LS.out, version=L3D_VERSION))
            m = re.fullmatch(r'/labels3d/box_(\d+)/(check\.png|label2d\.png|stats\.json)', p)
            if m:
                f = os.path.join(LS.out, f'box_{m.group(1)}', m.group(2))
                if not os.path.exists(f): return self._send(404, b'', 'text/plain')
                ct = 'image/png' if f.endswith('.png') else 'application/json'
                return self._send(200, open(f, 'rb').read(), ct)
            bid = int(q.get('box', ['-1'])[0]); b = LS.box(bid)
            if b is None: return self._json(dict(error='no such box'), 404)
            if p == '/api/boxcut':
                used, auto = LS.cut(b) if b['cls'] != 'noink' and b.get('src', 'cut') == 'cut' else (None, None)
                return self._json(dict(id=bid, cut=b.get('cut'), auto=auto, used=used, src=b.get('src', 'cut')))
            if p == '/api/label3d':
                st, cached = LS.run3d(b, force=q.get('force', ['0'])[0] == '1'); d = os.path.join(LS.out, f'box_{bid}'); LS.prefetch_near(b)
                v = int(os.path.getmtime(os.path.join(d, 'stats.json')))
                return self._json(dict(stats=st, cached=cached, check=f'/labels3d/box_{bid}/check.png?v={v}' if os.path.exists(os.path.join(d, 'check.png')) else None,
                                       pts=f'/api/label3d_pts?box={bid}&v={v}' if os.path.exists(os.path.join(d, 'view.npz')) else None, dir=d))
            if p == '/api/label3d_pts':
                f = os.path.join(LS.out, f'box_{bid}', 'view.npz')
                if not os.path.exists(f): return self._json(dict(error='no 3D label yet'), 404)
                z = np.load(f); n = len(z['cls'])              # int32 n, stride | f32 mean normal, up | f32 P n*3, N n*3, uv n*2, face/end n*2 | u8 cls n | u8 ct n
                body = (np.array([n, int(z['stride'])], '<i4').tobytes() + np.r_[z['nrm'], z['up']].astype('<f4').tobytes()
                        + b''.join(z[k].astype('<f4').tobytes() for k in ('P', 'N', 'uv', 'fe')) + z['cls'].astype(np.uint8).tobytes())
                body += self._l3_ct(LS, b, z['uv']).tobytes()      # 12-23: strip CT under every column (the editor's CT overlay)
                return self._send(200, body, 'application/octet-stream')
            return self._json(dict(error='not found'), 404)
        except (ValueError, KeyError, OSError) as e:
            return self._json(dict(error=str(e)), 400)

    @staticmethod
    def _l3_ct(LS, b, uv):
        """Strip CT (uint8, the flattened render) at each 3D-view column: turn image px (u, v) -> strip px of the box's winding."""
        S_ = LS.s; cx = (b['x0'] + b['x1']) / 2; t = next((t for t in S_.turns if t['x0'] <= cx < t['x0'] + t['w']), None)
        out = np.zeros(len(uv), np.uint8)
        if t is None or not len(uv): return out
        u, v = uv[:, 0], uv[:, 1]; x = (t['x0'] + t['w'] - 1 - u) if t.get('flipped') else (t['x0'] + u); y = t['y0'] + v
        xi = np.clip(np.round(x).astype(np.int64), 0, S_.W - 1); yi = np.clip(np.round(y).astype(np.int64), 0, S_.H - 1)
        x0, x1, y0, y1 = int(xi.min()), int(xi.max()) + 1, int(yi.min()), int(yi.max()) + 1
        crop = np.asarray(S_.arr['ct'][0][y0:y1, x0:x1]); out[:] = crop[yi - y0, xi - x0]; return out

    def _library(self, p, q):
        """Data library (dataset.py): browse local folders, list the inbox and the datasets, import progress, this dataset's files."""
        import dataset as DS
        if p == '/api/fs':
            raw = q.get('path', [DS.INBOX])[0]
            if os.name == 'nt' and raw in ('', 'drives'):         # Windows: the drive list above every drive root
                ents = [dict(name=f'{c}:\\', path=f'{c}:\\', dir=True, tifxyz=False) for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' if os.path.exists(f'{c}:\\')]
                return self._json(dict(path='drives', parent=None, home=os.path.expanduser('~'), entries=ents))
            path = os.path.abspath(os.path.expanduser(raw or DS.INBOX))
            if not os.path.isdir(path): return self._json(dict(error=f'not a folder: {path}'), 404)
            ents = []
            try: names = sorted(os.listdir(path), key=str.lower)
            except OSError as e: return self._json(dict(error=str(e)), 403)
            for n in names[:3000]:
                f = os.path.join(path, n)
                if n.startswith('.') or n.startswith('$'): continue
                try:
                    if os.path.isdir(f): ents.append(dict(name=n, path=f, dir=True, tifxyz=DS._is_tifxyz(f), strip=os.path.isfile(os.path.join(f, 'layout.json'))))
                    elif n.endswith(('.twill', '.trill')): ents.append(dict(name=n, path=f, dir=False, export=True, mb=round(os.path.getsize(f) / 1e6, 1)))
                except OSError: continue
            par = os.path.dirname(path)
            par = ('drives' if os.name == 'nt' else None) if par == path else par
            return self._json(dict(path=path, parent=par, home=os.path.expanduser('~'), entries=ents))
        if p == '/api/library':
            os.makedirs(DS.INBOX, exist_ok=True); inbox = []
            for n in sorted(os.listdir(DS.INBOX), key=str.lower):
                f = os.path.join(DS.INBOX, n)
                if n.startswith('.') or not (os.path.isdir(f) or n.endswith(('.twill', '.trill'))): continue
                sc = DS.scan(f); inbox.append(dict(name=n, path=f, meshes=[dict(name=m['name'], grid=m['grid'], images=sorted(m['images'])) for m in sc['meshes']],
                                                   exports=[os.path.basename(e) for e in sc['exports']], notes=sc['notes'], scroll=sc.get('scroll')))
            V = {}
            try: V = {v.get('strip'): v.get('url') for v in json.load(open(self.server.viewers_path))}
            except Exception: pass
            sets = []
            for n in sorted(os.listdir(DS.LIB), key=str.lower):
                dj = os.path.join(DS.LIB, n, 'dataset.json')
                if not os.path.exists(dj): continue
                try: d = json.load(open(dj))
                except ValueError: continue
                sets.append(dict(name=n, scroll=d.get('scroll'), imported=d.get('imported'), segments=len([m for m in d.get('meshes', []) if 'skipped' not in m]),
                                 boxes=d.get('starter_boxes'), url=V.get(d.get('strip'))))
            return self._json(dict(lib=DS.LIB, inbox_path=DS.INBOX, inbox=inbox, datasets=sets, volumes=DS.known_volumes()))
        if p == '/api/import_status': return self._json(dict(getattr(self.server, 'imp', None) or dict(running=False, log=[])))
        if p == '/api/scan':
            sc = DS.scan(q.get('path', [''])[0])
            return self._json(dict(src=sc['src'], scroll=sc.get('scroll'), notes=sc['notes'], exports=[os.path.basename(e) for e in sc['exports']],
                                   meshes=[dict(name=m['name'], grid=m['grid'], scale=m['scale'], images={k: os.path.relpath(v, sc['src']) if v.startswith(sc['src']) else v for k, v in m['images'].items()}) for m in sc['meshes']]))
        S, A = self.server.strip, self.server.annot; LS = self.server.labels; ex = os.path.join(A.dir, 'exports')
        cfg = {}
        try: cfg = json.load(open(os.path.join(S.dir, 'strip.json')))
        except Exception: pass
        dj = os.path.join(os.path.dirname(os.path.abspath(S.dir)), 'dataset.json')
        return self._json(dict(strip=os.path.abspath(S.dir), annot=os.path.abspath(A.dir), exports=ex, scroll=cfg.get('scroll', 'PHerc0814'),
                               volume=LS.labeler.ct_url if LS.labeler else None, meshes=LS.labeler.flat_fmt if LS.labeler else None, turns=len(S.turns),
                               dataset=json.load(open(dj)) if os.path.exists(dj) else None,
                               export_files=sorted(os.listdir(ex))[-20:] if os.path.isdir(ex) else []))

    def _open(self, q):
        """/open?strip=PATH : the viewer of that strip (the one holding its annotations if it runs anywhere, else from the viewers list,
        started if needed); 302 to it."""
        import dataset as DS
        want = os.path.abspath(os.path.expanduser(q.get('strip', [''])[0]))
        if not os.path.isfile(os.path.join(want, 'layout.json')): return self._json(dict(error=f'not a strip folder: {want}'), 404)
        url = DS.open_strip(want, self.server.viewers_path)
        if not url: return self._json(dict(error='the viewer did not start (see the logs folder)'), 500)
        self._code = 302; self.send_response(302); self.send_header('Location', url); self.send_header('Content-Length', '0'); self.end_headers()

    def _open_folder(self, body):
        """File > Open folder: a strip folder (layout.json) or an imported dataset (dataset.json + strip/) opens directly (registered in the
        viewers list, nothing copied); a folder with tifxyz meshes (or a .twill / .trill) goes to the import dialog."""
        import dataset as DS
        f = os.path.abspath(os.path.expanduser(str(body.get('path') or '')))
        if not os.path.exists(f): return self._json(dict(error=f'no such folder: {f}'), 404)
        strip = f if os.path.isfile(os.path.join(f, 'layout.json')) else os.path.join(f, 'strip') if os.path.isfile(os.path.join(f, 'strip', 'layout.json')) else None
        if strip is None and os.path.isdir(f):                # a folder of packs (the unzipped share bundle): add every one, open the first
            subs = [os.path.join(f, n, 'strip') for n in sorted(os.listdir(f)) if os.path.isfile(os.path.join(f, n, 'strip', 'layout.json'))]
            if subs:
                urls = [u for u in (DS.open_strip(s_, self.server.viewers_path) for s_ in subs) if u]
                if not urls: return self._json(dict(error='the viewers did not start (see the logs folder)'), 500)
                return self._json(dict(action='open', url=urls[0], opened=len(urls)))
        if strip is None: return self._json(dict(action='import', path=f))
        url = DS.open_strip(strip, self.server.viewers_path)
        return self._json(dict(action='open', url=url)) if url else self._json(dict(error=f'the viewer did not start (see the logs folder)'), 500)

    def _start_import(self, body):
        import dataset as DS
        cur = getattr(self.server, 'imp', None)
        if cur and cur.get('running'): return self._json(dict(error='an import is already running'), 409)
        src = os.path.abspath(os.path.expanduser(str(body.get('src') or '')))
        if not os.path.exists(src): return self._json(dict(error=f'no such folder or file: {src}'), 400)
        st = self.server.imp = dict(running=True, log=[], url=None, error=None, src=src, started=time.strftime('%H:%M:%S'))
        def log(m):
            st['log'].append(m); del st['log'][:-400]
        def work():
            try:
                ds = DS.import_dataset(src, body.get('name') or None, body.get('scroll') or None, body.get('volume') or None, bool(body.get('copy')), log=log)
                url, port = DS.register(ds, self.server.viewers_path); log(f'starting its viewer on port {port}')
                ok = DS.start_server(ds, port); st['url'] = url
                log('ready: ' + url if ok else f'the viewer did not answer yet: see annotator_{port}.log')
            except Exception as e: st['error'] = str(e); log(f'FAILED: {e}')
            finally: st['running'] = False
        threading.Thread(target=work, daemon=True).start(); return self._json(dict(st))

    def do_POST(self):
        A = self.server.annot; p = urlparse(self.path).path
        try:
            n = int(self.headers.get('Content-Length', 0))
            if p == '/api/import_labels' and A is not None:          # raw .twill / .trill bytes (File > Import labels)
                import tempfile
                fd, tmp = tempfile.mkstemp(suffix='.twill'); os.close(fd)
                try:
                    with open(tmp, 'wb') as f:
                        left = n
                        while left > 0: c = self.rfile.read(min(left, 1 << 22)); f.write(c); left -= len(c) if c else left
                    return self._json(self.server.labels.import_labels(tmp))
                finally: os.remove(tmp)
            if n > MAX_BODY: self.close_connection = True; return self._json(dict(error='body too large'), 413)
            body = json.loads(self.rfile.read(n) or b'{}')
            if A is None and p not in ('/api/import', '/api/serve', '/api/reveal', '/api/open_folder'): return self._json(dict(error='no dataset open (home screen)'), 404)
            sid = self.headers.get('X-Strip-Sid')
            if sid and sid != self.server.strip.sid and p in ('/api/op', '/api/undo'):   # page made on an older strip: its coordinates are stale
                return self._json(dict(error='this strip was rebuilt since the page loaded: reload the page (your earlier edits were carried over)', stale=True), 409)
            if p == '/api/op': return self._json(A.apply(body))
            if p == '/api/undo': return self._json(A.undo())
            if p == '/api/export_labels': return self._json(self.server.labels.start_export())
            if p == '/api/pull_xsec': return self._json(start_pull_xsec(self.server))
            if p == '/api/prefetch_ct': return self._json(self.server.labels.prefetch_all() if not body.get('status') else dict(getattr(self.server.labels, 'pf_all', {}) or {}))
            if p == '/api/export_tifs':
                out, n = self.server.labels.make_tifs(); return self._json(dict(dir=out, segments=n))
            if p == '/api/import': return self._start_import(body)
            if p == '/api/reveal':                               # open a folder in the system file manager (the server runs on this machine)
                import dataset as DS
                f = os.path.abspath(os.path.expanduser(str(body.get('path') or DS.HOME or DATA_LIB())))
                if not os.path.exists(f): return self._json(dict(error=f'no such folder: {f}'), 404)
                DS.reveal(f); return self._json(dict(ok=True, path=f))
            if p == '/api/open_folder': return self._open_folder(body)
            if p == '/api/serve':                                # a library dataset not in the viewers list yet: register it and start its viewer
                import dataset as DS
                dj = os.path.join(DS.LIB, DS.safe_name(str(body.get('name', ''))), 'dataset.json')
                if not os.path.exists(dj): return self._json(dict(error='no such dataset'), 404)
                ds = json.load(open(dj)); url, port = DS.register(ds, self.server.viewers_path)
                return self._json(dict(url=url)) if DS.start_server(ds, port) else self._json(dict(error=f'its viewer did not start: annotator_{port}.log'), 500)
            return self._json(dict(error='not found'), 404)
        except (AssertionError, ValueError, KeyError, TypeError) as e:
            return self._json(dict(error=str(e) or type(e).__name__), 400)
        except (BrokenPipeError, ConnectionResetError):
            pass


STRIP_KEYS = ('annot', 'xsec', 'meshes', 'flat', 'ct_url', 'afv')


def legacy_defaults():
    """Settings for strip folders WITHOUT strip.json: local_defaults.json next to this file (a machine's own older strips; not shared), else none."""
    p = os.path.join(HERE, 'local_defaults.json')
    try: return json.load(open(p))
    except (OSError, ValueError): return {}


def _resolve_path(x, strip):
    """A relative path of strip.json: './' or '../' = relative to the strip folder; otherwise relative to this annotator folder, or (a strip
    opened from elsewhere, e.g. File > Open folder in the app) to the first folder above the strip where it exists."""
    if os.path.isabs(os.path.expanduser(x)): return os.path.expanduser(x)
    if x.startswith(('./', '../')): return os.path.normpath(os.path.join(strip, x))
    probe = x.split('{T}')[0].rstrip('/\\') or x
    for base in [HERE] + [os.path.dirname(strip.rstrip(os.sep))] + [os.path.abspath(os.path.join(strip, *['..'] * k)) for k in range(2, 6)]:
        if os.path.exists(os.path.join(base, probe if '{T}' not in x else os.path.dirname(probe) or probe)): return os.path.join(base, x)
    return os.path.join(HERE, x)


def xsec_pull_mb(spec):
    """Rough download size of File > Pull z slices (level-1 chunk rows covering the planes and the crop), MB."""
    if not spec: return None
    X0, X1, Y0, Y1 = spec['bbox']; zr = spec['z1'] - spec['z0'] + 1
    return int(round(((X1 - X0) / 2 + 256) * ((Y1 - Y0) / 2 + 256) * (zr / 2 + 128) / 1e6))


def start_pull_xsec(srv):
    """Background download of the z cross-section planes for a share pack (strip.json xsec_spec): written next to the strip as
    ../xsec.zarr (pack root), strip.json gets "xsec", and the panel uses it at once (no restart)."""
    spec = getattr(srv, 'xsec_spec', None)
    if not spec: return dict(error='this dataset has no z-slice source (xsec_spec in strip.json)')
    if srv.pull['running'] or srv.xsec is not None: return dict(srv.pull, have=srv.xsec is not None)
    sd = os.path.abspath(srv.strip.dir); out = os.path.join(os.path.dirname(sd), 'xsec.zarr')
    srv.pull.update(running=True, done=0, total=0, error=None, finished=None, out=out)
    def work():
        try:
            from xsec import XSec, pull_planes
            pull_planes(out, spec['url'], spec['z0'], spec['z1'], spec['step'], spec['bbox'], progress=lambda d, t: srv.pull.update(done=d, total=t))
            srv.xsec = XSec(out)
            p = os.path.join(sd, 'strip.json'); cfg = json.load(open(p)); cfg['xsec'] = '../xsec.zarr'; json.dump(cfg, open(p, 'w'), indent=1, ensure_ascii=False)
            srv.pull.update(running=False, finished=time.strftime('%H:%M:%S'))
        except Exception as e: srv.pull.update(running=False, error=str(e))
    threading.Thread(target=work, daemon=True).start(); return dict(srv.pull)


def strip_settings(strip, overrides=None):
    """Resolved settings of a strip folder: overrides (command line) > STRIP/strip.json > local_defaults.json (strips without strip.json).
    strip.json: {"scroll", "label", "annot", "xsec", "meshes", "flat", "ct_url", "afv"};
    null / missing = not used. Returns (dict of the STRIP_KEYS + 'scroll', 'source')."""
    strip = os.path.abspath(strip); p = os.path.join(strip, 'strip.json'); cfg = json.load(open(p)) if os.path.exists(p) else None
    base = cfg if cfg is not None else legacy_defaults(); out = dict(scroll=(cfg or {}).get('scroll'))
    for k in STRIP_KEYS:
        v = (overrides or {}).get(k)
        if v is None:
            v = base.get(k)
            if isinstance(v, str) and k != 'ct_url' and v != 'none': v = ','.join(_resolve_path(x, strip) for x in v.split(','))
        out[k] = os.path.expanduser(v) if isinstance(v, str) and k != 'ct_url' else v
    if not out.get('annot'): out['annot'] = os.path.join(strip, 'annotations')
    return out, ('strip.json' if cfg is not None else 'local_defaults.json' if base else 'defaults')


def resolve_strip_config(a):
    """Fill a's settings from strip_settings (command-line values win)."""
    a.strip = os.path.abspath(a.strip)
    st, src = strip_settings(a.strip, {k: getattr(a, k, None) for k in STRIP_KEYS})
    for k, v in st.items(): setattr(a, k, v)
    print(f'strip config: {src}' + (f' ({a.scroll})' if a.scroll else ''), flush=True)


def DATA_LIB():                                           # where imported datasets live: $ANNOT_HOME/library (app) or strip_annotator/library
    h = os.environ.get('ANNOT_HOME'); return os.path.join(h, 'library') if h else os.path.join(HERE, 'library')


def DATA_VIEWERS():
    h = os.environ.get('ANNOT_HOME'); return os.path.join(h, 'viewers.json') if h else os.path.join(HERE, 'data', 'viewers.json')


def watch_parent():
    """In the app: exit when the app process (ANNOT_PARENT_PID) is gone, so no viewer outlives its window."""
    pid = int(os.environ.get('ANNOT_PARENT_PID') or 0)
    if not pid: return
    def loop():
        while True:
            time.sleep(3)
            if not pid_alive(pid): os._exit(0)
    threading.Thread(target=loop, daemon=True).start()


def main(argv=None, serve=True):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('strip', nargs='?', default=None, help='strip folder; none = the home screen (library and import only)')
    ap.add_argument('--annot', default=None); ap.add_argument('--port', type=int, default=8810)
    ap.add_argument('--viewers', default=DATA_VIEWERS(), help='JSON list [{scroll, label, desc, url, strip}] of strips to switch between (top-bar menu)')
    ap.add_argument('--xsec', default=None, help='CT planes for the z cross-section panel (make_xsec.py)')
    ap.add_argument('--meshes', default=None, help='folder with turns4/ (row-aligned turn meshes, rings) and turns4_flat/; or any folder when --flat is given')
    ap.add_argument('--flat', default=None, help="the flattened turn meshes the strip was rendered from, a dir format with {T} "
                    "(default MESHES/turns4_flat/{T}); used for the cross-section mark and the 3D ink labels")
    ap.add_argument('--ct-url', default=None, help='level-0 zarr group URL of the scan for the 3D labels')
    ap.add_argument('--afv', default=None, help='AFV fibre files for the 3D labels, comma-separated; none = no fibres (the verso face falls back to default_face)')
    a = ap.parse_args(argv)
    watch_parent()
    if a.strip is None:                                      # home screen
        srv = ThreadingHTTPServer(('127.0.0.1', a.port), Handler); srv.daemon_threads = True
        srv.strip = srv.annot = srv.labels = srv.xsec = srv.meshes = None; srv.viewers_path = a.viewers
        print(f'home screen (library {DATA_LIB()}) on http://127.0.0.1:{a.port}', flush=True)
        if serve: srv.serve_forever()
        return srv
    resolve_strip_config(a)
    S = Strip(a.strip); A = Annotations(S, a.annot or os.path.join(a.strip, 'annotations'), port=a.port)
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), Handler); srv.daemon_threads = True; srv.strip, srv.annot = S, A; srv.viewers_path = a.viewers
    srv.letters = LetterSvc(S, A, a.viewers)
    from xsec import XSec, Meshes
    srv.xsec = XSec(a.xsec) if a.xsec and os.path.exists(os.path.join(a.xsec, '0', '.zarray')) else None
    try: srv.xsec_spec = json.load(open(os.path.join(a.strip, 'strip.json'))).get('xsec_spec')      # share packs: planes downloadable on demand
    except Exception: srv.xsec_spec = None
    srv.pull = dict(running=False, done=0, total=0, error=None, finished=None)
    flat = os.path.expanduser(a.flat) if a.flat else (os.path.join(a.meshes, 'turns4_flat', '{T}') if a.meshes else '/nonexistent/{T}')
    srv.meshes = Meshes(a.meshes, S, flat) if a.meshes and os.path.isdir(a.meshes) else None
    srv.labels = LabelSvc(S, A, flat, ct_url=a.ct_url, afvs=([] if a.afv == 'none' else [f for f in a.afv.split(',') if f]) if a.afv else None)
    print(f'cross-section panel: CT planes {"yes" if srv.xsec else "no"}, turn meshes {(len(srv.meshes.ring_turns) + len(srv.meshes.flat_ring_turns)) if srv.meshes else 0} rings / '
          f'{len(srv.meshes.flat_turns) if srv.meshes else 0} flattened')
    print(f'strip {S.W} x {S.H} px, {len(S.turns)} turns ({len(S.inked)} with ink), {S.nlev} levels; annotations in {A.dir}')
    print(f'open http://127.0.0.1:{a.port}', flush=True)
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        with A.lock: A._save_cache(A.mask)
        A.release(); print('mask cache saved')


if __name__ == '__main__':
    main()
