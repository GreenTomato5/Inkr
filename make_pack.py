#!/usr/bin/env python3
"""make_pack.py STRIP_DIR OUT_DIR [--name N] [--with-xsec] [--with-afv] [--archive]   |   make_pack.py bundle OUT.zip PACK_DIR... : a self-contained share pack of one strip (12-19), openable in inkr
(File > Open folder) and loss-free:
  OUT/dataset.json, README.txt
  OUT/strip/         layout.json, overviews, strip.json (all paths relative: ../meshes, ../annotations, ...), and strip_ct.zarr / strip_ink.zarr /
                     strip_labels.zarr re-encoded loss-free with blosc zstd 9 without shuffle (uint8 images: CT ~84 %, ink ~60 % of the zstd-3
                     bitshuffle size; already-compressed chunks gain nothing from zip / zstd of the folder)
  OUT/meshes/x_<turn>/  the flattened meshes the strip was rendered from (x.tif y.tif z.tif meta.json; symlinks resolved, hard-linked when on
                     the same disk); the cross-section rings come from these
  z planes           NOT shipped by default: strip.json gets xsec_spec (public scan URL, z range, step, crop) and inkr downloads them on
                     request (File > Pull z slices; Ctrl+click tells the user). --with-xsec ships OUT/xsec.zarr instead.
  fibres             NOT shipped by default (only the 3D labels' verso depth uses them; without, the depth falls back to the default
                     face). --with-afv ships OUT/fibres/*.afv.
  OUT/annotations/   a SNAPSHOT of the annotations: events.jsonl (all edits), layout_sig.json, labels3d/ (computed 3D labels), exports/;
                     no mask cache (rebuilt from the log) and no lock
Not included: model code or weights.
--archive also writes OUT.zip (one file to share: unzip, inkr > File > Open folder > the unzipped folder). Zip64; the zarr chunks are stored
(already compressed), meshes / annotations / text deflated. Windows and macOS open it natively. No local paths are written into the pack."""
import argparse, json, os, shutil, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, zarr
from numcodecs import Blosc
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from server import strip_settings

COMP = Blosc(cname='zstd', clevel=9, shuffle=Blosc.NOSHUFFLE)


def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)


def reencode(src, dst, log):
    """Copy a zarr v2 group / array tree chunk by chunk, re-encoding every uint8 array with COMP (loss-free; values checked per chunk)."""
    n = 0
    for root, dirs, files in os.walk(src):
        rel = os.path.relpath(root, src); out = os.path.join(dst, rel); os.makedirs(out, exist_ok=True)
        za = os.path.join(root, '.zarray')
        if os.path.exists(za):
            m = json.load(open(za)); cfg = dict(m.get('compressor') or {}); cid = cfg.pop('id', None)
            old = Blosc(**cfg) if cid == 'blosc' else None
            if m.get('dtype') in ('|u1', 'uint8') and (cid in ('blosc', None)):
                m['compressor'] = COMP.get_config(); json.dump(m, open(os.path.join(out, '.zarray'), 'w'), indent=1)
                for f in files:
                    if f.startswith('.'): shutil.copy2(os.path.join(root, f), os.path.join(out, f)) if f != '.zarray' else None; continue
                def one(f):
                    raw = open(os.path.join(root, f), 'rb').read(); a = old.decode(raw) if old else raw
                    b = COMP.encode(np.frombuffer(a, np.uint8))
                    assert bytes(COMP.decode(b)) == bytes(a), f'round trip failed {f}'
                    open(os.path.join(out, f), 'wb').write(b); return 1
                with ThreadPoolExecutor(8) as ex: n += sum(ex.map(one, [f for f in files if not f.startswith('.')]))
                continue
        for f in files: link_or_copy(os.path.join(root, f), os.path.join(out, f))
    log(f'  {os.path.basename(src)}: {n} chunks re-encoded')


def du(p):
    t = 0
    for r, _, fs in os.walk(p):
        for f in fs: t += os.path.getsize(os.path.join(r, f))
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('strip'); ap.add_argument('out'); ap.add_argument('--name', default=None)
    ap.add_argument('--with-xsec', action='store_true'); ap.add_argument('--with-afv', action='store_true')
    ap.add_argument('--afv-skip', default=None, help='leave out AFV files whose name contains this (e.g. another batch)')
    ap.add_argument('--archive', action='store_true'); a = ap.parse_args()
    log = lambda m: print(m, flush=True); t0 = time.time()
    S = os.path.abspath(a.strip); O = os.path.abspath(a.out); st, src = strip_settings(S)
    if os.path.exists(O): raise SystemExit(f'{O} exists: remove it or choose another folder')
    lay = json.load(open(os.path.join(S, 'layout.json'))); turns = [t['turn'] for t in lay['turns']]
    log(f'pack {a.name or os.path.basename(O)}: {len(turns)} turns from {S} ({src})')
    # strip
    os.makedirs(os.path.join(O, 'strip'))
    for f in os.listdir(S):
        p = os.path.join(S, f)
        if f.endswith('.zarr') and os.path.isdir(p): reencode(p, os.path.join(O, 'strip', f), log)
        elif os.path.isfile(p) and f != 'strip.json': link_or_copy(p, os.path.join(O, 'strip', f))
    # meshes (the flattened meshes the strip was rendered from)
    flat = [f for f in (st.get('flat') or '').split(',') if f]; nm = 0; missing = []
    for T in turns:
        d = next((f.format(T=T) for f in flat if os.path.exists(os.path.join(f.format(T=T), 'x.tif'))), None)
        if d is None: missing.append(T); continue
        d = os.path.realpath(d)
        for f in os.listdir(d):
            if os.path.isfile(os.path.join(d, f)) and (f in ('x.tif', 'y.tif', 'z.tif', 'meta.json') or f.endswith('.json')): link_or_copy(os.path.join(d, f), os.path.join(O, 'meshes', f'x_{T}', f))
        nm += 1
    log(f'  meshes: {nm}/{len(turns)}' + (f' (missing {missing[:5]}...)' if missing else ''))
    # cross-section planes, fibres
    xs = st.get('xsec'); spec = None
    if xs and os.path.isdir(xs):
        g = zarr.open_group(xs, mode='r'); at = dict(g.attrs); n, H, W = g['0'].shape; sc = int(at.get('scale', 2))
        if at.get('source'): spec = dict(url=at['source'], z0=int(at['z0']), z1=int(at['z0']) + (n - 1) * int(at['step']), step=int(at['step']),
                                          bbox=[int(at['x0']), int(at['x0']) + W * sc, int(at['y0']), int(at['y0']) + H * sc])
        if a.with_xsec or spec is None: reencode(xs, os.path.join(O, 'xsec.zarr'), log)
        else: log(f'  z planes: not shipped (File > Pull z slices: {n} planes from {at["source"]})')
    afv = [f for f in (st.get('afv') or '').split(',') if f and f != 'none' and os.path.isfile(f) and not (a.afv_skip and a.afv_skip in os.path.basename(f))] if a.with_afv else []
    for f in afv: link_or_copy(f, os.path.join(O, 'fibres', os.path.basename(f)))
    # annotations snapshot
    A = st['annot']; OA = os.path.join(O, 'annotations'); os.makedirs(OA)
    for f in ('events.jsonl', 'layout_sig.json', 'migrated_from.json'):
        if os.path.exists(os.path.join(A, f)): shutil.copy2(os.path.join(A, f), os.path.join(OA, f))
    for d in ('labels3d', 'exports'):
        if os.path.isdir(os.path.join(A, d)): shutil.copytree(os.path.join(A, d), os.path.join(OA, d))
    nev = sum(1 for _ in open(os.path.join(OA, 'events.jsonl'))) if os.path.exists(os.path.join(OA, 'events.jsonl')) else 0
    sj = dict(scroll=st.get('scroll'), label=a.name or os.path.basename(O), annot='../annotations', meshes='../meshes', flat='../meshes/x_{T}',
              xsec='../xsec.zarr' if os.path.isdir(os.path.join(O, 'xsec.zarr')) else None, ct_url=st.get('ct_url'),
              afv=','.join(f'../fibres/{os.path.basename(f)}' for f in afv) or 'none', xsec_spec=spec)
    json.dump(sj, open(os.path.join(O, 'strip', 'strip.json'), 'w'), indent=1)
    ds = dict(name=a.name or os.path.basename(O), scroll=st.get('scroll'), volume=st.get('ct_url'), source=os.path.basename(S), packed=time.strftime('%Y-%m-%d %H:%M:%S'),
              turns=len(turns), meshes=nm, annotation_events=nev, fibres=[os.path.basename(f) for f in afv], strip='strip', annotations='annotations',
              note='inkr share pack (make_pack.py): open with inkr > File > Open folder. Annotations are a snapshot taken when the pack was made.')
    json.dump(ds, open(os.path.join(O, 'dataset.json'), 'w'), indent=1)
    open(os.path.join(O, 'README.txt'), 'w').write(f"""{ds['name']} ({ds['scroll']})
An inkr dataset: {len(turns)} unrolled windings (strip/), their flattened meshes (meshes/)
and the annotations (annotations/events.jsonl: every box, class, letter name and label-brush stroke; labels3d/: computed 3D ink labels).
Open it with inkr: File > Open folder > this folder. The z cross-section slices download on request: File > Pull z slices.
Scan: {ds['volume']}
Packed {ds['packed']}.
""")
    scrub(O, log)
    log(f'PACK_OK {O}: {du(O) / 1e9:.2f} GB, {time.time() - t0:.0f} s')
    if a.archive:
        arc = O.rstrip('/') + '.zip'; base = os.path.dirname(O.rstrip('/')); t1 = time.time()
        with zipfile.ZipFile(arc + '.part', 'w', allowZip64=True) as z:
            for root, dirs, files in os.walk(O):
                dirs.sort()
                for f in sorted(files):
                    p = os.path.join(root, f); rel = os.path.relpath(p, base)
                    stored = '.zarr' + os.sep in p and not f.startswith('.')            # zarr chunks: already blosc-compressed
                    z.write(p, rel, compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED, compresslevel=None if stored else 6)
        os.replace(arc + '.part', arc); log(f'ARCHIVE_OK {arc} {os.path.getsize(arc) / 1e9:.2f} GB, {time.time() - t1:.0f} s')


import re as _re
_HOME_PATH = _re.compile(r'(?:/home/[^/\s"\']+|/Users/[^/\s"\']+|/root|[A-Za-z]:\\\\Users\\\\[^\\"\']+)(?:[/\\][^\s"\',;|)]*)?')
def scrub(pack, log=print):
    """Remove local paths (home folders) from every text file of a pack (.json, .jsonl, .txt, .zattrs, .zgroup): each path becomes its last
    component. Files are rewritten through a temp file + rename, so hard links into the source data are never modified."""
    n = 0
    for root, dirs, files in os.walk(pack):
        for f in files:
            if not (f.endswith(('.json', '.jsonl', '.txt')) or f in ('.zattrs', '.zgroup')): continue
            p = os.path.join(root, f)
            try: t = open(p, encoding='utf-8').read()
            except (UnicodeDecodeError, OSError): continue
            t2 = _HOME_PATH.sub(lambda m: os.path.basename(m.group(0).replace('\\\\', '/').replace('\\', '/').rstrip('/')), t)
            if t2 != t:
                tmp = p + '.scrub'; open(tmp, 'w', encoding='utf-8').write(t2); os.replace(tmp, p); n += 1
    log(f'  scrubbed local paths in {n} files'); return n


def zip_tree(z, src, arc_root):
    """Add folder src to open ZipFile z under arc_root/: zarr chunks stored (already compressed), everything else deflated."""
    for root, dirs, files in os.walk(src):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(root, f); rel = os.path.join(arc_root, os.path.relpath(p, src))
            stored = '.zarr' + os.sep in p and not f.startswith('.')
            z.write(p, rel, compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED, compresslevel=None if stored else 6)


def bundle(out_zip, packs, top='inkr_packs'):
    """ONE zip with several packs: top/<pack>/... plus top/README.txt. Unzip, then inkr > File > Open folder > top (or any one pack)."""
    t0 = time.time(); names = [os.path.basename(p.rstrip('/')) for p in packs]
    readme = (f"inkr datasets ({len(packs)}): " + ', '.join(names) + "\nOpen with inkr: File > Open folder > this folder (all datasets are listed) or one dataset folder.\n"
              "The z cross-section slices download on request: File > Pull z slices (Ctrl+click on the strip tells you too).\n")
    with zipfile.ZipFile(out_zip + '.part', 'w', allowZip64=True) as z:
        z.writestr(f'{top}/README.txt', readme)
        for p in packs: zip_tree(z, os.path.abspath(p), f'{top}/{os.path.basename(p.rstrip("/"))}'); print(f'  zipped {p} ({time.time() - t0:.0f} s)', flush=True)
    os.replace(out_zip + '.part', out_zip); print(f'BUNDLE_OK {out_zip} {os.path.getsize(out_zip) / 1e9:.2f} GB, {len(packs)} packs, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'bundle': bundle(sys.argv[2], sys.argv[3:])   # make_pack.py bundle OUT.zip PACK_DIR ...
    elif len(sys.argv) > 2 and sys.argv[1] == 'scrub': [scrub(p) for p in sys.argv[2:]]   # make_pack.py scrub PACK_DIR ...
    else: main()
