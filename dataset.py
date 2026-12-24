#!/usr/bin/env python3
"""dataset.py : the annotator's data library (12-19). Turns a folder holding tifxyz meshes (+ CT / ink images, + 2D labels) into a dataset
the annotator opens: strip viewer data, a 3D-label setup (the meshes + the scan URL) and starter boxes around every imported label.

  python3 dataset.py scan FOLDER                  what would be imported (meshes, images, labels per mesh)
  python3 dataset.py import FOLDER [--name N] [--scroll S] [--volume URL] [--copy]   build library/<N>/ (prints DATASET_OK)
  python3 dataset.py import FILE.twill|FILE.trill [...]                                   unpack an export (trillwill.py) and import it

Library layout (strip_annotator/library/):
  inbox/                  drop folders (or .twill / .trill files) here; they are listed under File > Import data
  <dataset>/
    dataset.json          what was imported: source, meshes, images and labels found, scroll, scan URL, date
    meshes/<T>/           x.tif y.tif z.tif meta.json per segment (symlinks to the source, or copies with --copy)
    strip/                built viewer data: strip_ct.zarr, strip_ink.zarr, strip_labels.zarr, layout.json, strip.json (do not edit)
    annotations/          your work: events.jsonl (the edit log; back this up), labels3d/, exports/ (.trill / .twill)
Re-importing the same name refuses to overwrite a dataset that has annotations.

Recognised files (case-insensitive, next to the mesh or in its parent folder; a name containing the mesh name wins):
  mesh     any folder with x.tif, y.tif and z.tif (tifxyz); named after the folder (or its parent when the folder is called mesh / tifxyz / ...)
  CT       *ct*, *mean*, *composite*, *surface*, *render* image, or a layers/ folder of numbered slices (mean of the central 6);
           none -> rendered from the scan (--volume; 5-voxel mean along the normal; slow over the internet)
  ink      *ink*, *pred*, *prob* image, or a model output named *_t<NN>* (not *label*)
  labels   *inklabel* / *label* image: 0-255 (ink > 127) or 0/1; a 3-level image 0 / 128 / 255 = none / background / ink (the .twill convention)
  mask     *labelmask* / *mask* image next to the labels: labelled area (background = labelled and not ink); without a mask every papyrus
           pixel in a box around the ink is background (as a 'complete' box)
Images must have the mesh's grid shape times its pixels per node (VC3D: scale 0.05 -> 20 px per node); others are rejected with a message.
"""
import argparse, json, os, re, shutil, sys, time, urllib.request
import numpy as np, tifffile, zarr
from numcodecs import Blosc
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.environ.get('ANNOT_HOME')                              # the app's per-user data folder; unset = this folder (development setup)
LIB = os.path.join(HOME, 'library') if HOME else os.path.join(HERE, 'library'); INBOX = os.path.join(LIB, 'inbox')
VIEWERS = os.path.join(HOME, 'viewers.json') if HOME else os.path.join(HERE, 'data', 'viewers.json')
CHILDREN = []                                                    # viewer processes started by this process (the app stops them on exit)
IMG_EXT = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')
GENERIC = {'mesh', 'tifxyz', 'segment', 'surface', 'seg', 'meshes', 'xyz'}
TIFXYZ_SKIP = {'x', 'y', 'z', 'mask', 'generations', 'generation', 'normals', 'nx', 'ny', 'nz'}
MAXBOX = 768                                     # starter boxes larger than this (px) are split (one 3D label must fit one CT block)
BASE_VOL = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com'
DEFAULT_VOLUMES = {
    'PHerc0814': f'{BASE_VOL}/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/',
    'PHerc0139': f'{BASE_VOL}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/',
    'PHerc0841': f'{BASE_VOL}/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/',
}


def known_volumes():
    """Scan URLs by scroll: the defaults + every strip.json in data/ and library/."""
    out = dict(DEFAULT_VOLUMES)
    for root in (os.path.join(HERE, 'data'), LIB):              # (data/ exists only in the development setup)
        if not os.path.isdir(root): continue
        for d in os.listdir(root):
            for p in (os.path.join(root, d, 'strip.json'), os.path.join(root, d, 'strip', 'strip.json')):
                try: c = json.load(open(p))
                except Exception: continue
                if c.get('scroll') and isinstance(c.get('ct_url'), str) and c['ct_url'].startswith('http'): out.setdefault(c['scroll'], c['ct_url'])
    return out


def guess_scroll(path):
    m = re.search(r'PHerc[_-]?(\d{3,4}[A-Z0-9]*)', path, re.I)
    if m: return 'PHerc' + m.group(1).zfill(4) if m.group(1).isdigit() else 'PHerc' + m.group(1)
    for k in DEFAULT_VOLUMES:
        if re.search(rf'(^|[^0-9]){k[5:].lstrip("0")}([^0-9]|$)', os.path.basename(path)): return k
    return None


def link_dir(src, dst):
    """dst -> src without copying: a symlink; on Windows (symlinks need admin / Developer Mode) a directory junction; else a copy."""
    try: os.symlink(src, dst, target_is_directory=True); return 'symlink'
    except (OSError, NotImplementedError):
        if os.name == 'nt':
            try: import _winapi; _winapi.CreateJunction(os.path.abspath(src), os.path.abspath(dst)); return 'junction'
            except OSError: pass
        shutil.copytree(src, dst); return 'copy'


def reveal(path):
    """Show a folder (or a file's folder) in the system file manager."""
    import subprocess
    f = path if os.path.isdir(path) else os.path.dirname(path)
    if os.name == 'nt': os.startfile(f)
    elif sys.platform == 'darwin': subprocess.Popen(['open', f])
    else: subprocess.Popen(['xdg-open', f], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def open_strip(strip, viewers=None):
    """URL of a viewer for an existing strip folder (File > Open folder): the viewer already holding its annotations if one runs (any
    port, also outside the app), else the one in the viewers list, started if needed, else a newly registered one."""
    import server
    strip = os.path.abspath(strip); st, _ = server.strip_settings(strip); own = server.annot_lock_owner(st['annot'])
    if own and own[1] and running(own[1]): return f'http://127.0.0.1:{own[1]}/'
    viewers = viewers or VIEWERS; V = json.load(open(viewers)) if os.path.exists(viewers) else []
    v = next((v for v in V if v.get('strip') and os.path.abspath(os.path.join(HERE, v['strip'])) == strip), None)
    if v is None:
        lay = json.load(open(os.path.join(strip, 'layout.json'))); nm = os.path.basename(strip) if os.path.basename(strip) != 'strip' else os.path.basename(os.path.dirname(strip))
        ds = dict(strip=strip, scroll=st.get('scroll') or 'Opened', name=nm, imported=time.strftime('%Y-%m-%d %H:%M:%S'), meshes=lay.get('turns', []), starter_boxes=0)
        url, port = register(ds, viewers)
        V = json.load(open(viewers)); v = next(x for x in V if x['url'] == url); v['desc'] = f'opened {time.strftime("%Y-%m-%d %H:%M")} · {len(lay.get("turns", []))} turn(s) · {strip}'
        json.dump(V, open(viewers + '.tmp', 'w'), indent=1); os.replace(viewers + '.tmp', viewers)
    port = int(re.search(r':(\d+)', v['url']).group(1))
    if running(port) or start_server(dict(strip=strip), port): return v['url']
    return None


def safe_name(s):
    s = re.sub(r'[^A-Za-z0-9_.-]+', '_', s).strip('._'); return s[:60] or 'dataset'


# ------------------------------------------------------------------------------------------------------------------------------ detection
def _is_tifxyz(d):
    return all(os.path.isfile(os.path.join(d, f'{c}.tif')) for c in 'xyz')


def find_meshes(src, depth=4):
    out = []
    if _is_tifxyz(src): return [src]
    for root, dirs, files in os.walk(src, followlinks=True):
        if root[len(src):].count(os.sep) >= depth: dirs[:] = []; continue
        dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d not in ('strip', 'annotations', 'layers'))
        if _is_tifxyz(root) and root != src: out.append(root); dirs[:] = []
    return sorted(out)


def mesh_name(d):
    b = os.path.basename(os.path.normpath(d)); b = re.sub(r'\.tifxyz$', '', b)
    if b.lower() in GENERIC: b = os.path.basename(os.path.dirname(os.path.normpath(d)))
    return safe_name(re.sub(r'^x_', '', b))


def _role(fname):
    s = os.path.splitext(fname)[0].lower()
    if s in TIFXYZ_SKIP: return None
    if re.search(r'label.?mask|valid.?mask|(^|[_-])mask($|[_-])', s): return 'mask'
    if re.search(r'ink.?label|label', s): return 'labels'
    if re.search(r'ink|pred|prob|_t[0-9]{2}($|_)', s): return 'ink'
    if re.search(r'(^|[_-])ct($|[_-])|mean|composite|surface|render|^ct', s): return 'ct'
    return None


def find_images(mdir, src, name, n_mesh):
    """{role: path} for one mesh: files in the mesh folder, then its parent (and the source root when it holds a single mesh)."""
    places = [mdir, os.path.dirname(os.path.normpath(mdir))]
    if n_mesh == 1 and os.path.normpath(src) not in [os.path.normpath(p) for p in places]: places.append(src)
    got = {}
    for pl in places:
        if not os.path.isdir(pl): continue
        files = sorted(f for f in os.listdir(pl) if f.lower().endswith(IMG_EXT) and os.path.isfile(os.path.join(pl, f)))
        if pl != mdir and n_mesh > 1: files = [f for f in files if name.lower() in f.lower()]     # shared folder: only files naming this mesh
        for f in sorted(files, key=lambda f: (name.lower() not in f.lower(), f)):
            r = _role(f)
            if r and r not in got: got[r] = os.path.join(pl, f)
        lay = os.path.join(pl, 'layers')
        if 'ct' not in got and os.path.isdir(lay) and len([f for f in os.listdir(lay) if f.lower().endswith(IMG_EXT)]) >= 3: got['ct'] = lay
    return got


def scan(src):
    """What an import of src would use. Returns dict(src, meshes=[{name, dir, grid, scale, images}], exports=[...], notes)."""
    src = os.path.abspath(os.path.expanduser(src)); notes = []
    if os.path.isfile(src) and src.endswith(('.twill', '.trill')): return dict(src=src, meshes=[], exports=[src], notes=['export file: unpacked on import'])
    if not os.path.isdir(src): return dict(src=src, meshes=[], exports=[], notes=['not a folder'])
    exports = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith(('.twill', '.trill')))
    ms = find_meshes(src); out = []; names = set()
    for d in ms:
        n = mesh_name(d)
        while n in names: n += '_'
        names.add(n)
        try:
            with tifffile.TiffFile(os.path.join(d, 'x.tif')) as t: grid = list(t.pages[0].shape)
        except Exception as e: notes.append(f'{n}: unreadable x.tif ({e})'); continue
        meta = {}
        try: meta = json.load(open(os.path.join(d, 'meta.json')))
        except Exception: pass
        sc = meta.get('scale'); sc = float(sc[0]) if isinstance(sc, list) and sc else None
        out.append(dict(name=n, dir=d, grid=grid, scale=sc, images=find_images(d, src, n, len(ms))))
    if not out and not exports: notes.append('no tifxyz mesh (a folder with x.tif, y.tif, z.tif) found within 4 levels')
    return dict(src=src, meshes=out, exports=exports, notes=notes, scroll=guess_scroll(src))


# ------------------------------------------------------------------------------------------------------------------------------ images
def img_size(p):
    """(h, w) of an image (or layers/ folder) without decoding it"""
    if os.path.isdir(p):
        fs = sorted(f for f in os.listdir(p) if f.lower().endswith(IMG_EXT)); return img_size(os.path.join(p, fs[0]))
    if p.lower().endswith(('.tif', '.tiff')):
        with tifffile.TiffFile(p) as tf: sh = tf.pages[0].shape
        return int(sh[0]), int(sh[1])
    with Image.open(p) as im: w, h = im.size
    return h, w


def read_img(p):
    if os.path.isdir(p):                                        # layers/: mean of the central 6 numbered slices
        fs = sorted((f for f in os.listdir(p) if f.lower().endswith(IMG_EXT)), key=lambda f: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', f)])
        c = len(fs) // 2; sel = fs[max(0, c - 3):c + 3]
        acc = None
        for f in sel:
            a = read_img(os.path.join(p, f)).astype(np.float32); acc = a if acc is None else acc + a
        return np.clip(acc / len(sel), 0, 255).round().astype(np.uint8)
    a = tifffile.imread(p) if p.lower().endswith(('.tif', '.tiff')) else np.asarray(Image.open(p))
    if a.ndim == 3: a = a[..., :3].mean(-1) if a.shape[-1] in (3, 4) else a[0]
    if a.dtype == np.uint8: return a
    a = a.astype(np.float32)
    if a.max() <= 1.0: return np.clip(a * 255, 0, 255).round().astype(np.uint8)
    if a.max() > 255: return np.clip(a / 257.0, 0, 255).round().astype(np.uint8)
    return np.clip(a, 0, 255).round().astype(np.uint8)


def labels_from(lab_img, mask_img, ct):
    """0 none / 1 background / 2 ink, and whether a 'labelled area' was given (mask or 3-level image)."""
    u = np.unique(lab_img[::7, ::7])
    if set(u.tolist()) <= {0, 128, 255} and 128 in u:               # .twill convention
        return np.where(lab_img >= 192, 2, np.where(lab_img >= 64, 1, 0)).astype(np.uint8), True
    ink = lab_img > (0 if lab_img.max() <= 1 else 127)
    if mask_img is not None:
        lab = np.where(mask_img > 0, 1, 0).astype(np.uint8); lab[ink] = 2; return lab, True
    lab = np.where(ct > 0, 1, 0).astype(np.uint8); lab[ink] = 2; return lab, False


def render_ct(mdir, ppn, url, log, tile=512):
    """CT image of a mesh from the scan: per image px the mesh point (bilinear on the nodes), mean of 5 voxels along the normal."""
    sys.path.insert(0, HERE); from labels3d import Mesh, CT
    M = Mesh(mdir); C = CT(url); Hn, Wn = M.V.shape; h, w = int(round(Hn * ppn)), int(round(Wn * ppn)); out = np.zeros((h, w), np.uint8)
    n = 0; total = -(-h // tile) * -(-w // tile); t0 = time.time()
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            n += 1; yy, xx = np.mgrid[y0:min(h, y0 + tile), x0:min(w, x0 + tile)]; rr, cc = yy / ppn, xx / ppn
            r0, c0 = np.clip(rr.astype(int), 0, Hn - 1), np.clip(cc.astype(int), 0, Wn - 1)
            if not M.V[r0, c0].any(): continue
            P, N, _, ok = M.sample(rr.ravel(), cc.ravel()); ok &= M.V[r0, c0].ravel()
            if not ok.any(): continue
            P, N = P[ok], N[ok]; lo = (P - 3 * np.abs(N)).min(0) - 2; hi = (P + 3 * np.abs(N)).max(0) + 2
            vol, vlo = C.block(lo, hi, margin=4, keep=1); v = np.mean([CT.sample(vol, vlo, P + q * N) for q in (-2, -1, 0, 1, 2)], 0)
            sub = np.zeros(yy.size, np.uint8); sub[ok] = np.clip(v, 0, 255).round().astype(np.uint8); out[y0:y0 + yy.shape[0], x0:x0 + yy.shape[1]] = sub.reshape(yy.shape)
            log(f'  CT render {n}/{total} tiles ({time.time() - t0:.0f} s)')
    return out


# ------------------------------------------------------------------------------------------------------------------------------ build
def _group(path):
    return zarr.open_group(path, mode='w', zarr_format=2) if int(zarr.__version__.split('.')[0]) >= 3 else zarr.open_group(path, mode='w')


def _arr(g, name, shape, comp):                                  # zarr v2 format arrays with either zarr 2 or 3 installed
    if hasattr(g, 'create_array'): return g.create_array(name, shape=shape, chunks=(1024, 1024), dtype='u1', compressors=comp, fill_value=0)
    return g.create_dataset(name, shape=shape, chunks=(1024, 1024), dtype='u1', compressor=comp, fill_value=0)


def load_turn_img(t, key):
    """one turn's image for key (ct / ink / labels / mask), decoded now, at the CT size"""
    p = t.get(key + '_path')
    if p is None: return None
    a = np.load(p) if p.endswith('.npy') else read_img(p)
    if a.shape != (t['h'], t['w']): a = np.asarray(Image.fromarray(a).resize((t['w'], t['h']), Image.BILINEAR if key == 'ink' else Image.NEAREST))
    return a


def _pyramid(path, H, W, turns, key, comp):
    """streaming (12-24): one turn decoded at a time for level 0; lower levels from the level above in 2048 x 8192 tiles (bounded RAM)"""
    g = _group(path); L0 = _arr(g, '0', (H, W), comp)
    for t in turns:
        a = load_turn_img(t, key)
        if a is not None: L0[t['y0']:t['y0'] + a.shape[0], t['x0']:t['x0'] + a.shape[1]] = a
        del a
    prev = L0; TY, TX = 2048, 8192
    for lev in range(1, 6):
        h2, w2 = (prev.shape[0] + 1) // 2, (prev.shape[1] + 1) // 2; Ln = _arr(g, str(lev), (h2, w2), comp)
        for y in range(0, h2, TY):
            for x in range(0, w2, TX):
                blk = np.asarray(prev[2 * y:2 * y + 2 * TY, 2 * x:2 * x + 2 * TX]).astype(np.float32); blk = np.pad(blk, ((0, blk.shape[0] % 2), (0, blk.shape[1] % 2)))
                Ln[y:y + blk.shape[0] // 2, x:x + blk.shape[1] // 2] = blk.reshape(blk.shape[0] // 2, 2, blk.shape[1] // 2, 2).mean((1, 3)).astype(np.uint8)
        prev = Ln
    g.attrs['multiscales'] = [{'version': '0.4', 'axes': [{'name': 'y', 'type': 'space'}, {'name': 'x', 'type': 'space'}],
                               'datasets': [{'path': str(i), 'coordinateTransformations': [{'type': 'scale', 'scale': [2.0 ** i, 2.0 ** i]}]} for i in range(6)]}]


def starter_boxes(lab, x0, y0, had_area):
    """Boxes around the imported labels of one turn (strip px): components of the labelled area (ink only when no area was given),
    joined only within 3 px (one box per letter, not merged neighbours), + 6 px margin; split when larger than MAXBOX. Class from the content: ink + background -> char, ink only -> charp,
    background only -> noink."""
    base = (lab > 0) if had_area else (lab == 2)
    if not base.any(): return []
    J = 3; comp, n = ndimage.label(ndimage.binary_dilation(base, iterations=J)); out = []
    for sl in ndimage.find_objects(comp):
        ya, yb = max(0, sl[0].start - 6 + J), min(lab.shape[0], sl[0].stop + 6 - J); xa, xb = max(0, sl[1].start - 6 + J), min(lab.shape[1], sl[1].stop + 6 - J)
        if yb <= ya or xb <= xa: continue
        ny, nx = -(-(yb - ya) // MAXBOX), -(-(xb - xa) // MAXBOX)
        for i in range(ny):
            for j in range(nx):
                a, b = ya + (yb - ya) * i // ny, ya + (yb - ya) * (i + 1) // ny; c, d = xa + (xb - xa) * j // nx, xa + (xb - xa) * (j + 1) // nx
                sub = lab[a:b, c:d]; hi, hb = (sub == 2).any(), (sub == 1).any()
                if not (hi or hb): continue
                out.append(dict(kind='box', cls='char' if hi and hb else 'charp' if hi else 'noink', x0=int(x0 + c), y0=int(y0 + a), x1=int(x0 + d), y1=int(y0 + b), src='labels'))
    return out


def import_dataset(src, name=None, scroll=None, volume=None, copy=False, log=print, render_missing_ct=True):
    """Build library/<name>/ from src (a folder, or a .twill / .trill). Returns the dataset dict (also written to dataset.json)."""
    t0 = time.time(); src = os.path.abspath(os.path.expanduser(src)); man = None
    name = safe_name(name or os.path.splitext(os.path.basename(os.path.normpath(src)))[0]); D = os.path.join(LIB, name)
    if os.path.exists(os.path.join(D, 'annotations', 'events.jsonl')) and os.path.getsize(os.path.join(D, 'annotations', 'events.jsonl')) > 0:
        raise ValueError(f'dataset {name} already exists and has annotations: choose another name')
    if os.path.isdir(D): shutil.rmtree(D)
    os.makedirs(D); log(f'dataset {name}: {D}')
    if os.path.isfile(src) and src.endswith(('.twill', '.trill')):             # an export: unpack it as a folder of turns (tifs + meshes)
        sys.path.insert(0, HERE); import trillwill
        un = os.path.join(D, 'unpacked'); log(f'unpacking {os.path.basename(src)}'); man = trillwill.to_tifs(src, un); src_scan = un; copy = True
    else: src_scan = src
    sc = scan(src_scan)
    if not sc['meshes']: raise ValueError('; '.join(sc['notes']) or 'no meshes found')
    scroll = scroll or sc.get('scroll') or guess_scroll(src) or 'Imported'
    vols = known_volumes(); volume = volume or vols.get(scroll)
    os.makedirs(os.path.join(D, 'meshes')); turns = []; report = []
    for m in sc['meshes']:
        n = m['name']; md = os.path.join(D, 'meshes', n)
        if copy: shutil.copytree(m['dir'], md)
        else: link_dir(m['dir'], md)
        Hn, Wn = m['grid']; imgs = m['images']; rec = dict(name=n, source=m['dir'], grid=[Hn, Wn], images={k: v for k, v in imgs.items()})
        ct = None; ct_path = imgs.get('ct')
        if ct_path is None:
            ppn = 1.0 / m['scale'] if m['scale'] else None
            if not (ppn and volume and render_missing_ct): rec['skipped'] = 'no CT image and ' + ('no scan URL' if not volume else 'no scale in meta.json'); report.append(rec); log(f'{n}: skipped ({rec["skipped"]})'); continue
            log(f'{n}: no CT image: rendering from the scan at {ppn:g} px per node'); ct = render_ct(md, ppn, volume, log); rec['images']['ct'] = 'rendered from ' + volume
            ct_path = os.path.join(D, f'.ct_{n}.npy'); np.save(ct_path, ct); ct = None                # rendered CT kept on disk, not in RAM
        h, w = (np.load(ct_path, mmap_mode='r').shape if ct_path.endswith('.npy') else img_size(ct_path)); ppn = h / Hn
        if abs(w / Wn - ppn) > max(0.06 * ppn, 1.01):
            rec['skipped'] = f'CT image {w}x{h} does not match the mesh grid {Wn}x{Hn}'; report.append(rec); log(f'{n}: skipped ({rec["skipped"]})'); continue
        t = dict(turn=n, name=n, h=h, w=w, px_per_node=float(ppn), flipped=False, ring='', mesh=md, ct_path=ct_path)
        for k in ('ink', 'labels', 'mask'):
            if k not in imgs: continue
            ah, aw = img_size(imgs[k])
            if (ah, aw) != (h, w) and not abs(ah / h - aw / w) < 0.01: rec.setdefault('ignored', []).append(f'{k} {(aw, ah)} != CT {(w, h)}'); continue
            t[k + '_path'] = imgs[k]                                       # read (and resampled to the CT size) only when written
        if 'labels_path' in t:                                             # labels: computed now (needs the CT), kept on disk
            ctA = load_turn_img(t, 'ct'); labA = load_turn_img(t, 'labels'); mkA = load_turn_img(t, 'mask') if 'mask_path' in t else None
            lab, t['area'] = labels_from(labA, mkA, ctA); lab[ctA == 0] = 0; del ctA, labA, mkA
            rec['labels'] = dict(ink_px=int((lab == 2).sum()), background_px=int((lab == 1).sum()), labelled_area_given=t['area'])
            t['lab_path'] = os.path.join(D, f'.lab_{n}.npy'); np.save(t['lab_path'], lab); del lab
        t.pop('mask_path', None)
        rec.update(px_per_node=round(ppn, 4), image=[w, h], ink='ink_path' in t); turns.append(t); report.append(rec)
        log(f'{n}: mesh {Wn}x{Hn} nodes, image {w}x{h} ({ppn:g} px/node), ink {"yes" if "ink_path" in t else "no"}, labels {"yes" if "lab_path" in t else "no"}')
    if not turns: raise ValueError('nothing importable: ' + '; '.join(r.get('skipped', '') for r in report))
    x = 0
    for t in turns: t['x0'] = x; t['y0'] = 0; x += 4 * int(np.ceil((t['w'] + 64) / 4))     # left to right, 64 px apart, 4-px grid
    W = 4 * int(np.ceil((x - 64) / 4)); H = 4 * int(np.ceil(max(t['h'] for t in turns) / 4)); S = os.path.join(D, 'strip'); os.makedirs(S)
    comp = Blosc(cname='zstd', clevel=3, shuffle=Blosc.BITSHUFFLE)
    log(f'building the strip: {len(turns)} segment(s), {W} x {H} px')
    _pyramid(os.path.join(S, 'strip_ct.zarr'), H, W, turns, 'ct', comp)
    inked = [t['turn'] for t in turns if t.get('ink_path') is not None]
    if inked: _pyramid(os.path.join(S, 'strip_ink.zarr'), H, W, turns, 'ink', comp)
    boxes = []
    if any('lab_path' in t for t in turns):
        g = _group(os.path.join(S, 'strip_labels.zarr')); L = _arr(g, '0', (H, W), comp)
        for t in turns:
            if 'lab_path' in t:
                t['lab'] = np.load(t['lab_path']); L[t['y0']:t['y0'] + t['h'], t['x0']:t['x0'] + t['w']] = t['lab']
                mb = [b for b in (man or {}).get('boxes', []) if b.get('turn') == t['turn']]
                if mb:                                     # an export: its own boxes (class, name), not boxes guessed from the labels
                    boxes += [dict({k: v for k, v in dict(kind='box', cls=b['cls'], x0=t['x0'] + b['turn_box'][0], y0=t['y0'] + b['turn_box'][1], x1=t['x0'] + b['turn_box'][2],
                                                             y1=t['y0'] + b['turn_box'][3], src='labels', name=b.get('name')).items() if v is not None}) for b in mb if b['turn_box'][2] > b['turn_box'][0]]
                else: boxes += starter_boxes(t['lab'], t['x0'], t['y0'], t['area'])
                del t['lab']
        g.attrs['values'] = dict(none=0, background=1, ink=2)
    def rel(p):                                                   # dataset.json: for display only
        try: return os.path.relpath(p, HERE)
        except ValueError: return os.path.abspath(p)              # Windows: another drive than the app (no relative path exists)
    lay = dict(turns=[{k: t[k] for k in ('turn', 'name', 'x0', 'y0', 'h', 'w', 'px_per_node', 'flipped', 'ring')} for t in turns], width=W, height=H, px_um=9.362,
               inked_turns=inked, note=f'imported by dataset.py from {src}: strip px (X, Y) -> segment image px (X - x0, Y - y0); image px / px_per_node = mesh node')
    json.dump(lay, open(os.path.join(S, 'layout.json'), 'w'), indent=1)
    json.dump(dict(scroll=scroll, label=name, annot='../annotations', meshes='../meshes', flat='../meshes/{T}',          # relative to strip/: the dataset can move
                   ct_url=volume or 'none', afv='none', xsec=None), open(os.path.join(S, 'strip.json'), 'w'), indent=1)
    A = os.path.join(D, 'annotations'); os.makedirs(A, exist_ok=True)
    if boxes:
        with open(os.path.join(A, 'events.jsonl'), 'w') as f:
            for i, b in enumerate(boxes, 1): f.write(json.dumps(dict(t='op', id=i, op=b), separators=(',', ':')) + '\n')
    ds = dict(name=name, scroll=scroll, volume=volume, source=src, copied=bool(copy), imported=time.strftime('%Y-%m-%d %H:%M:%S'), meshes=report,
              strip=rel(S), annotations=rel(A), starter_boxes=len(boxes), width=W, height=H, seconds=round(time.time() - t0, 1))
    json.dump(ds, open(os.path.join(D, 'dataset.json'), 'w'), indent=1)
    log(f'done in {ds["seconds"]} s: {len(turns)} segment(s), {len(boxes)} starter boxes from the labels' + ('' if volume else ' (no scan URL: 3D labels off)'))
    return ds


# ------------------------------------------------------------------------------------------------------------------------------ viewers
def running(port):
    try: urllib.request.urlopen(f'http://127.0.0.1:{port}/api/summary', timeout=2).read(); return True
    except Exception: return False


def register(ds, viewers=None):
    """Add the dataset to the viewers list (scroll switch / File > Open) on a free port; returns its URL. The strip path is stored
    absolute (the list is per machine)."""
    import socket
    viewers = viewers or VIEWERS; ds = dict(ds, strip=os.path.abspath(os.path.join(HERE, ds['strip'])))
    V = json.load(open(viewers)) if os.path.exists(viewers) else []
    V = [v for v in V if not v.get('strip') or os.path.abspath(os.path.join(HERE, v['strip'])) != ds['strip']]
    used = {int(re.search(r':(\d+)', v['url']).group(1)) for v in V if re.search(r':(\d+)', v.get('url', ''))}
    port = max([8829] + [p for p in used if p >= 8830]) + 1
    while True:
        s = socket.socket()
        try: s.bind(('127.0.0.1', port)); s.close(); break
        except OSError: port += 1
        finally: s.close()
    url = f'http://127.0.0.1:{port}/'
    V.append(dict(scroll=ds['scroll'], label=ds['name'], desc=f'imported {ds["imported"][:16]} · {len([m for m in ds["meshes"] if "skipped" not in m])} segment(s) · '
                  f'{ds["starter_boxes"]} label boxes', url=url, strip=ds['strip']))
    os.makedirs(os.path.dirname(viewers), exist_ok=True); tmp = viewers + '.tmp'; json.dump(V, open(tmp, 'w'), indent=1); os.replace(tmp, viewers); return url, port


def server_cmd(strip, port):
    """The command that runs one viewer: the frozen app re-runs itself with --server (no Python on the user's machine)."""
    if getattr(sys, 'frozen', False): return [sys.executable, '--server', strip, '--port', str(port)]
    return [sys.executable, os.path.join(HERE, 'server.py'), strip, '--port', str(port)]


def start_server(ds, port, wait=60):
    import subprocess
    logdir = os.path.join(HOME, 'logs') if HOME else HERE; os.makedirs(logdir, exist_ok=True)
    log = open(os.path.join(logdir, f'annotator_{port}.log'), 'a')
    kw = dict(creationflags=0x08000000) if os.name == 'nt' else dict(start_new_session=True)      # no console window on Windows
    CHILDREN.append(subprocess.Popen(server_cmd(os.path.normpath(os.path.join(HERE, ds['strip'])), port), cwd=HERE, stdout=log, stderr=log, stdin=subprocess.DEVNULL, **kw))
    for _ in range(wait * 2):
        try: urllib.request.urlopen(f'http://127.0.0.1:{port}/api/summary', timeout=2).read(); return True
        except Exception: time.sleep(0.5)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest='cmd', required=True)
    s1 = sp.add_parser('scan'); s1.add_argument('src')
    s2 = sp.add_parser('import'); s2.add_argument('src'); s2.add_argument('--name'); s2.add_argument('--scroll'); s2.add_argument('--volume')
    s2.add_argument('--copy', action='store_true'); s2.add_argument('--serve', action='store_true', help='add to data/viewers.json and start its server')
    a = ap.parse_args()
    if a.cmd == 'scan': print(json.dumps(scan(a.src), indent=1)); return
    ds = import_dataset(a.src, a.name, a.scroll, a.volume, a.copy)
    if a.serve: url, port = register(ds); ok = start_server(ds, port); print('SERVED' if ok else 'NOT_STARTED', url)
    print('DATASET_OK', os.path.join(LIB, ds['name']))


if __name__ == '__main__':
    main()
