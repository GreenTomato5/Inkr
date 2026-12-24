#!/usr/bin/env python3
"""migrate_annot.py OLD_ANNOT NEW_STRIP NEW_ANNOT : carry an annotation log over to a rebuilt strip whose turns moved (more turns added,
rows re-aligned). Edits are strip pixels, so every op is moved by the shift of the turn it lies on: old placement from
OLD_ANNOT/layout_sig.json (recorded by the server when the edits were made), new placement from NEW_STRIP/layout.json.
  box, rect      : the turn under the box centre;   stroke, lstroke, paint : each point by the turn under it
  box_set        : coordinates by the turn of the box it changes;   box_del : unchanged
A turn that is missing in the new strip, or whose size / flip changed, cannot be carried: its ops (and box_set / box_del / undo events
that refer to them) are dropped and listed. Event ids are kept. OLD_ANNOT is only read. NEW_ANNOT must not exist or be empty.
Writes NEW_ANNOT/events.jsonl and NEW_ANNOT/migrated_from.json; the server records the new layout signature on its first start.
Prints MIGRATE_OK <kept> <dropped>."""
import json, os, sys


def turn_index(turns, x):
    for t in turns:
        if t['x0'] <= x < t['x0'] + t['w']: return t['turn']
    return None


def main():
    old_annot, new_strip, new_annot = sys.argv[1:4]
    sig = json.load(open(os.path.join(old_annot, 'layout_sig.json')))
    old = [dict(turn=t[0], x0=t[1], y0=t[2], w=t[3], h=t[4], flipped=t[5]) for t in sig['turns']]
    new = {t['turn']: t for t in json.load(open(os.path.join(new_strip, 'layout.json')))['turns']}
    shift = {}
    for t in old:
        n = new.get(t['turn'])
        if n is None or int(n['w']) != t['w'] or int(n['h']) != t['h'] or bool(n.get('flipped')) != bool(t['flipped']): continue
        shift[t['turn']] = (int(n['x0']) - t['x0'], int(n['y0']) - t['y0'])
    if os.path.exists(os.path.join(new_annot, 'events.jsonl')) and os.path.getsize(os.path.join(new_annot, 'events.jsonl')) > 0:
        raise SystemExit(f'{new_annot} already has edits')
    os.makedirs(new_annot, exist_ok=True)
    events = []
    src = os.path.join(old_annot, 'events.jsonl')
    if os.path.exists(src):
        for line in open(src):
            try: events.append(json.loads(line))
            except ValueError: pass
    box_turn, kept, dropped, out = {}, set(), [], []
    for ev in events:
        if ev.get('t') == 'undo':
            if ev['id'] in kept: out.append(ev)
            continue
        if ev.get('t') != 'op': continue
        i, op = int(ev['id']), dict(ev['op']); k = op['kind']; why = None
        if k in ('box', 'rect'):
            T = turn_index(old, (op['x0'] + op['x1']) / 2)
            if T not in shift: why = f'turn {T} not carried'
            else:
                dx, dy = shift[T]; op.update(x0=op['x0'] + dx, x1=op['x1'] + dx, y0=op['y0'] + dy, y1=op['y1'] + dy)
                if k == 'box': box_turn[i] = T
        elif k in ('stroke', 'lstroke', 'paint'):                 # mask strokes, 3D label-brush strokes, ink-brush strokes: point by point
            pts = []
            for x, y in op['pts']:
                T = turn_index(old, x)
                if T not in shift: why = f'turn {T} not carried'; break
                dx, dy = shift[T]; pts.append([x + dx, y + dy])
            op['pts'] = pts
        elif k in ('box_set', 'box_del'):
            T = box_turn.get(op['target'])
            if op['target'] not in kept or T is None: why = 'its box was not carried'
            elif k == 'box_set' and 'x0' in op:
                dx, dy = shift[T]; op.update(x0=op['x0'] + dx, x1=op['x1'] + dx, y0=op['y0'] + dy, y1=op['y1'] + dy)
        if why: dropped.append(dict(id=i, kind=k, why=why)); continue
        kept.add(i); out.append(dict(t='op', id=i, op=op))
    with open(os.path.join(new_annot, 'events.jsonl'), 'w') as f:
        for ev in out: f.write(json.dumps(ev, separators=(',', ':')) + '\n')
        f.flush(); os.fsync(f.fileno())
    json.dump(dict(old_annot=os.path.abspath(old_annot), new_strip=os.path.abspath(new_strip), kept=len(kept), dropped=dropped,
                   turns_carried=len(shift), turns_old=len(old)), open(os.path.join(new_annot, 'migrated_from.json'), 'w'), indent=1)
    print('MIGRATE_OK', len(kept), len(dropped), flush=True)


if __name__ == '__main__':
    main()
