#!/usr/bin/env python3
"""serve_all.py [--viewers data/viewers.json] [--only PORT,...] [--restart] : start one annotator server per strip listed in the viewers file
(entries {scroll, label, desc, url, strip}); each strip folder's strip.json supplies its settings (CT planes, meshes, annotations, CT URL...).
Strips already answering on their port are left alone unless --restart. Logs: annotator_<port>.log."""
import argparse, json, os, signal, subprocess, sys, time, urllib.request, urllib.parse
HERE = os.path.dirname(os.path.abspath(__file__))

def running(port):
    try: urllib.request.urlopen(f'http://127.0.0.1:{port}/api/summary', timeout=3).read(); return True
    except Exception: return False

def pid_on(port):
    for line in subprocess.run(['ps', '-eo', 'pid,args'], capture_output=True, text=True).stdout.splitlines():
        f = line.split()
        if len(f) >= 3 and os.path.basename(f[1]).startswith('python') and f[2].endswith('server.py') and f[-1] == str(port) and f[-2] == '--port': return int(f[0])
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--viewers', default=os.path.join(HERE, 'data', 'viewers.json')); ap.add_argument('--only', default='')
    ap.add_argument('--restart', action='store_true'); a = ap.parse_args(); only = {int(p) for p in a.only.split(',') if p}
    for v in json.load(open(a.viewers)):
        port = urllib.parse.urlparse(v['url']).port; strip = v.get('strip')
        if only and port not in only: continue
        if not strip or not os.path.isdir(os.path.join(HERE, strip)): print(f':{port} {v.get("label")}: no strip folder yet ({strip})'); continue
        if running(port):
            if not a.restart: print(f':{port} {v.get("label")}: already running'); continue
            p = pid_on(port)
            if p:
                os.kill(p, signal.SIGTERM)
                for _ in range(40):                                  # wait until the port is free (the new server must bind it)
                    if not running(port): break
                    time.sleep(0.25)
        log = open(os.path.join(HERE, f'annotator_{port}.log'), 'a')
        subprocess.Popen([sys.executable, os.path.join(HERE, 'server.py'), os.path.join(HERE, strip), '--port', str(port)], cwd=HERE, stdout=log, stderr=log,
                         stdin=subprocess.DEVNULL, start_new_session=True)
        print(f':{port} {v.get("label")}: started ({strip})')

if __name__ == '__main__':
    main()
