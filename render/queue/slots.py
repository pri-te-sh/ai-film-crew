# Shared render slots. A slot is a file lock held by the rendering process, so the kernel frees it if that process dies.
# Rule: each film may always use its half. It may go over its half only while the other film is not waiting.
import fcntl, os, time
Q = os.environ.get('SLOT_DIR', os.path.dirname(os.path.abspath(__file__))); D = os.path.join(Q, 'slots')
os.makedirs(D, exist_ok=True)
def total():
    try: return max(1, int(open(os.path.join(Q, 'SLOTS')).read()))
    except Exception: return 6
def _lock(path, wait=False):
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try: fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB)); return fd
    except BlockingIOError: os.close(fd); return None
def _view():  # call with the mutex held: running slots and waiting processes per film
    run, wait, free = {}, {}, []
    for i in range(64):
        p = os.path.join(D, f's{i}')
        if not os.path.exists(p):
            if i < total(): free.append(i)
            continue
        fd = _lock(p)
        if fd is None:
            f = open(p).read().strip() or 'other'; run[f] = run.get(f, 0) + 1
        else:
            os.close(fd)
            if i < total(): free.append(i)
    for n in os.listdir(D):
        if n.startswith('w.'):
            fd = _lock(os.path.join(D, n))
            if fd is None: f = n.split('.')[1]; wait[f] = wait.get(f, 0) + 1
            else: os.unlink(os.path.join(D, n)); os.close(fd)
    return run, wait, free
def view():
    m = _lock(os.path.join(D, 'mutex'), True)
    try: return _view()
    finally: os.close(m)
def acquire(film):
    wp = os.path.join(D, f'w.{film}.{os.getpid()}'); w = None
    while True:
        m = _lock(os.path.join(D, 'mutex'), True)
        try:
            if w is None: w = _lock(wp)
            run, wait, free = _view()
            mine = run.get(film, 0); others = sum(v for k, v in run.items() if k != film)
            other_waits = any(k != film for k in wait)
            if free and sum(run.values()) < total() and (mine < total() // 2 or not other_waits or mine <= others):
                fd = _lock(os.path.join(D, f's{free[0]}'))
                os.ftruncate(fd, 0); os.pwrite(fd, film.encode(), 0)
                os.unlink(wp); os.close(w)
                return fd
        finally: os.close(m)
        time.sleep(0.1)
def release(fd): os.close(fd)
