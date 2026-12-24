#!/usr/bin/env python3
"""Shared render queue for the two forest films.
q.py start                                   start both runners (safe to repeat)
q.py submit FILM NAME -w N -- COMMAND        run N copies of COMMAND in /content/FILM, each with its own $SHARD (i/N)
q.py submit FILM NAME -w N -l LISTFILE       run every line of LISTFILE as a command, N at a time
q.py status | log FILM NAME [LINES] | stop FILM NAME | collect FILM NAME
FILM is gemini or claude. Jobs of one film run in order; the two films run side by side."""
import fcntl, glob, hashlib, json, os, signal, subprocess, sys, time, zipfile
Q = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get('Q_ROOT', '/content'); FILMS = ('gemini', 'claude')
sys.path.insert(0, Q)
def jp(f, n): return f'{Q}/{f}/{n}.json'
def load(p): return json.load(open(p))
def save(p, d): t = p + '.tmp'; json.dump(d, open(t, 'w')); os.replace(t, p)
def jobs(f): return sorted((load(p) for p in glob.glob(f'{Q}/{f}/*.json')), key=lambda d: d['t'])
def alive(pid):
    try: return open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[0] != 'Z'
    except OSError: return False
def room():
    # one new worker at a time across both films, 12 s apart, and only while 16 GB of system memory is free
    try: free = next(int(l.split()[1]) / 1e6 for l in open('/proc/meminfo') if l.startswith('MemAvailable'))
    except OSError: return True
    p = f'{Q}/last_start'
    with open(f'{Q}/start.lock', 'w') as k:
        fcntl.flock(k, fcntl.LOCK_EX)
        if free < float(os.environ.get('Q_FREE_GB', 16)) or (os.path.exists(p) and time.time() - os.path.getmtime(p) < 12): return False
        open(p, 'w').close(); return True
def runner(f):
    lk = open(f'{Q}/{f}/runner.lock', 'w')
    try: fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: return
    for d in jobs(f):
        if d['state'] == 'running':  # left over from an earlier runner
            while any(alive(p) for p in d['pids']): time.sleep(1)
            d.update(state='ended', end=time.time()); save(jp(f, d['name']), d)
    until = time.time() + float(os.environ.get('Q_LIFE', 1e9))
    while time.time() < until:
        d = next((d for d in jobs(f) if d['state'] == 'queued'), None)
        if not d: time.sleep(1); continue
        n, cwd, stopf = d['workers'], f'{ROOT}/{f}', f'{Q}/{f}/{d["name"]}.stop'; os.makedirs(f'{cwd}/logs', exist_ok=True)
        todo = list(enumerate(d['cmds'], 1)); live, codes = {}, {}; many = len(todo); d.update(state='running', start=time.time())
        while live or (todo and not os.path.exists(stopf)):
            while todo and len(live) < n and not os.path.exists(stopf) and room():
                i, c = todo.pop(0)
                env = dict(os.environ, FILM=f, BLENDER=f'{Q}/blender', SHARD=f'{i}/{many}', SHARD_I=str(i), SHARD_N=str(many))
                with open(f'{cwd}/logs/{d["name"]}.{i}.log', 'w') as out:
                    live[i] = subprocess.Popen(['bash', '-c', c], cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            for i, p in list(live.items()):
                if p.poll() is not None: codes[i] = p.returncode; del live[i]
            d.update(pids=[p.pid for p in live.values()], finished=len(codes), failed=[i for i in codes if codes[i]]); save(jp(f, d['name']), d); time.sleep(0.5)
        d.update(state='stopped' if os.path.exists(stopf) else 'FAILED' if d.get('failed') else 'done', pids=[], end=time.time()); save(jp(f, d['name']), d)
def start():
    for f in FILMS:
        os.makedirs(f'{Q}/{f}', exist_ok=True); os.makedirs(f'{ROOT}/{f}', exist_ok=True)
        subprocess.Popen([sys.executable, __file__, '_run', f], stdin=subprocess.DEVNULL, stdout=open(f'{Q}/{f}/runner.log', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(1); print('runners started')
def submit(a):
    f, n = a[0], a[1]; assert f in FILMS, 'FILM is gemini or claude'; assert n.replace('_', '').replace('-', '').isalnum(), 'plain NAME please'
    k = a.index('--') if '--' in a else len(a); o = a[:k]; w = int(o[o.index('-w') + 1]) if '-w' in o else 1; assert 1 <= w <= 6
    if '-l' in o: cmds = [l.strip() for l in open(o[o.index('-l') + 1]) if l.strip() and not l.startswith('#')]
    else: cmds = [' '.join(a[k + 1:])] * w
    assert cmds and cmds[0], 'nothing to run'; assert not os.path.exists(jp(f, n)), f'{n} was used already; pick a new name'
    save(jp(f, n), dict(name=n, cmds=cmds, workers=w, state='queued', t=time.time())); print('queued', f, n, f'{len(cmds)} commands, {w} at a time')
def status():
    import slots
    r, w, _ = slots.view(); print(f'slots {slots.total()} | rendering {r} | waiting {w}')
    try: print('GPU', subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip())
    except OSError: pass
    try: m = dict(l.split(':') for l in open('/proc/meminfo')); g = lambda k: int(m[k].split()[0]) / 1e6; print(f'RAM {g("MemTotal") - g("MemAvailable"):.0f} of {g("MemTotal"):.0f} GB used')
    except OSError: pass
    for f in FILMS:
        for d in jobs(f)[-6:]:
            t = (d.get('end') or time.time()) - d.get('start', time.time()); print(f'{f:7}{d["name"]:20}{d["state"]:9}{d.get("finished", 0)}/{len(d["cmds"])} finished {t:6.0f} s {"failed " + str(d["failed"]) if d.get("failed") else ""}')
def stop(f, n):
    d = load(jp(f, n)); open(f'{Q}/{f}/{n}.stop', 'w').close()
    if d['state'] == 'queued': d['state'] = 'stopped'; save(jp(f, n), d)
    for p in d.get('pids', []) if d['state'] == 'running' else []:
        try: os.killpg(p, signal.SIGTERM)
        except ProcessLookupError: pass
    print('stopped', f, n)
def collect(f, n):
    d = load(jp(f, n)); b = f'{ROOT}/{f}'; out = f'{ROOT}/out_{f}_{n}.zip'; c = 0
    with zipfile.ZipFile(out, 'w') as z:
        for r in ('renders', 'logs'):
            for p in sorted(glob.glob(f'{b}/{r}/**', recursive=True)):
                if not os.path.isfile(p) or os.path.getmtime(p) < d.get('start', 0): continue
                if p.endswith('.png'):
                    with open(p, 'rb') as h: h.seek(max(0, os.path.getsize(p) - 12)); tail = h.read()
                    if b'IEND' not in tail: continue  # still being written
                z.write(p, os.path.relpath(p, b)); c += 1
    print(c, 'files', out, hashlib.sha256(open(out, 'rb').read()).hexdigest())
if __name__ == '__main__':
    a = sys.argv[1:] or ['help']
    if a[0] == '_run': runner(a[1])
    elif a[0] == 'start': start()
    elif a[0] == 'submit': submit(a[1:])
    elif a[0] == 'status': status()
    elif a[0] == 'stop': stop(*a[1:3])
    elif a[0] == 'collect': collect(*a[1:3])
    elif a[0] == 'log':
        for p in sorted(glob.glob(f'{ROOT}/{a[1]}/logs/{a[2]}.*.log')): print('==', os.path.basename(p)); print(''.join(open(p, errors='replace').readlines()[-int(a[3]) if len(a) > 3 else -5:])[-3000:])
    else: print(__doc__)
