"""Estado atômico, exclusão mútua e heartbeat; sem escrita pela API HTTP."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import threading
import psutil
from .tracking import json_value

def now():
    return datetime.now(timezone.utc).isoformat()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as handle:
        json.dump(json_value(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)

@contextmanager
def exclusive_lock(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Pipeline já está executando: lock ativo') from None
        yield

class Progress:
    def __init__(self, root, jobs):
        self.root, self.path = Path(root), Path(root) / 'artifacts/experiments/status.json'
        self.guard = threading.RLock()
        prior = json.loads(self.path.read_text()) if self.path.exists() else {}
        known = {j['id']: j for j in prior.get('jobs', [])}
        self.state = {'started_at': prior.get('started_at', now()), 'status': 'running',
                      'pid': os.getpid(), 'process_created': psutil.Process().create_time(),
                      'jobs': [known.get(j, {'id': j, 'status': 'pending'}) for j in jobs],
                      'current': None, 'errors': prior.get('errors', [])}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)
        self.thread.start()

    def heartbeat(self):
        while not self.stop.is_set():
            self.flush()
            self.stop.wait(10)

    def flush(self):
        with self.guard:
            self.state['updated_at'] = now()
            self.state['rss_mb'] = psutil.Process().memory_info().rss / 2**20
            atomic_json(self.path, self.state)

    def update(self, job_id, **values):
        with self.guard:
            job = next(j for j in self.state['jobs'] if j['id'] == job_id)
            job.update(values, updated_at=now())
            if values.get('status') == 'running':
                job.setdefault('started_at', now())
                self.state['current'] = job_id
            self.flush()

    def close(self, error=None):
        self.stop.set()
        self.thread.join(timeout=15)
        with self.guard:
            self.state['status'] = 'failed' if error else 'completed'
            if error:
                self.state['errors'].append({'time': now(), 'error': str(error)})
                for job in self.state['jobs']:
                    if job['status'] == 'running':
                        job.update(status='failed', error=str(error))
            self.flush()
