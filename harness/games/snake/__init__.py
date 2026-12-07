"""Snake duel (snake10-duel-v1): SnakeBench's two-player Snake, graded against GPT-5.5 and DeepSeek programs.

Workers are processes on the session's own GCP machine (one A100), not Modal containers: a training run
is `train.py` run as the unprivileged, network-blocked user `worker_user`, and a practice is the arena
playing the sealed network in docker sandboxes. One job at a time, each charged its wall seconds at the
machine's on-demand price (simulators/snake/autoresearch/contract.py).
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

from harness import budget as budgets, workspace
from harness.backend import ACTIVE, Backend as Base

BENCH = Path(__file__).resolve().parents[3]
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))
from simulators.snake.autoresearch import contract as C  # noqa: E402

SPEC = dict(
    game='snake',
    retrain_seed='run',
    run_seed=True, eval_seconds=False, box_torch='2.9.1',
    parameter_cap=C.PARAMETER_CAP,
    venv='/opt/gar/venv',
    constructor='simulators.snake.autoresearch.prepare:prepare',
    backend_options={
        'worker_python': 'interpreter that runs train.py and the package check (torch, numpy, snake_engine)',
        'worker_user': 'unprivileged, network-blocked user that runs train.py (None: the host user, tests only)',
        'arena_backend': 'docker (default) or local (tests only: no sandbox)'},
    contract='simulators/snake/autoresearch/contract.py',
    mode='SnakeBench two-player Snake, 10x10, 5 apples, 100 rounds',
    hardware=(f'one NVIDIA A100 40GB with {C.WORKER["vcpus"]} vCPUs and {C.WORKER["memory_gib"]} GiB '
              f'(GCP {C.WORKER["machine"]}, on-demand, ${C.USD_PER_HOUR:.4f} an hour), for training runs and '
              'practice alike. Recorded override of the repository default L40S: the operator chose the A100; '
              'GCP offers no L40S'),
    budget_mode='usd',
    research_seconds=int(C.RESEARCH_USD / C.USD_PER_SECOND),
    smoke_research_seconds=int(C.SMOKE_RESEARCH_USD / C.USD_PER_SECOND),
    research_usd=C.RESEARCH_USD,
    smoke_research_usd=C.SMOKE_RESEARCH_USD,
    wall_seconds=C.WALL_SECONDS,
    smoke_wall_seconds=C.SMOKE_WALL_SECONDS,
    final_train_seconds=3600,
    smoke_final_train_seconds=180,
    concurrency=C.CONCURRENCY,
    # The batched engine's wheel (release public/wheels/) is installed in the box so `ar check` can run the
    # real train.py on CPU.
    box_wheels=True,
)
LOG_CHARS = 20000
STOP_GRACE_SECONDS = 30
KILL_MARGIN_SECONDS = 5


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tail(path, lines):
    text = '\n'.join(Path(path).read_text(errors='replace').splitlines()[-lines:])
    return text[-LOG_CHARS:]


# Runs as the worker user in a fresh interpreter: the evaluator's acceptance of a package.
CHECK = r'''
import importlib.util, json, sys
from pathlib import Path
import torch
torch.set_num_threads(1)
root = Path(sys.argv[1]); cap = int(sys.argv[2])
state = torch.load(root / 'weights.pt', map_location='cpu', weights_only=True)
if not isinstance(state, dict) or not state or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
    raise SystemExit('weights.pt must be a nonempty tensor-only state_dict')
if any(v.is_floating_point() and not torch.isfinite(v).all() for v in state.values()):
    raise SystemExit('weights.pt holds non-finite values')
spec = importlib.util.spec_from_file_location('entrant_policy', root / 'source/policy.py')
module = importlib.util.module_from_spec(spec); sys.path.insert(0, str(root / 'source')); spec.loader.exec_module(module)
policy = module.create(json.loads((root / 'model.json').read_text()))
if not isinstance(policy, torch.nn.Module):
    raise SystemExit('create() must return a torch.nn.Module')
tensors = sum(p.numel() for p in policy.parameters()) + sum(b.numel() for b in policy.buffers())
if max(tensors, sum(v.numel() for v in state.values())) > cap:
    raise SystemExit(f'the policy holds {tensors:,} tensor elements; the cap is {cap:,}')
policy.load_state_dict(state, strict=True)
print(json.dumps(dict(tensors=tensors)))
'''


class Ledger:
    """The session's jobs and charges, persisted as one JSON file after every change."""

    def __init__(self, path, config=None):
        self.path = Path(path)
        self.lock = threading.RLock()
        if self.path.is_file():
            self.data = json.loads(self.path.read_text())
        else:
            if config is None:
                raise ValueError('No ledger to reopen')
            self.data = dict(config=config, jobs=[], submissions=[], finalized=False)
            self.save()

    def save(self):
        with self.lock:
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.data, indent=1, sort_keys=True))
            tmp.replace(self.path)

    @property
    def config(self):
        return self.data['config']

    def jobs(self):
        with self.lock:
            return [dict(j) for j in self.data['jobs']]

    def job(self, name):
        with self.lock:
            for j in self.data['jobs']:
                if j['name'] == name:
                    return j
        return None

    def add(self, **job):
        with self.lock:
            self.data['jobs'].append(job)
            self.save()
            return job

    def update(self, name, **fields):
        with self.lock:
            self.job(name).update(fields)
            self.save()

    def rate(self):
        return self.config['usd_per_second']

    def charged_usd(self):
        """Ended jobs at their wall seconds; active ones at their whole grant (held until they end)."""
        with self.lock:
            total = 0.0
            for j in self.data['jobs']:
                if j['status'] in ACTIVE:
                    total += j['grant'] * self.rate()
                else:
                    total += j.get('charged_seconds', 0.0) * self.rate()
            return total


class Backend(Base):
    game = 'snake'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.workspace = self.root / 'workspace'   # anchors the host workspace copy
        self.limits = dict(budgets.LINEAR)
        self.ledger = None
        self.threads = {}
        self.procs = {}
        self.stops = {}

    # ---- lifecycle ----

    def open(self):
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / 'ledger.json'
        if self.resume:
            self.ledger = Ledger(path)
            self.budget_mode = budgets.USD
            for j in self.ledger.jobs():          # nothing survives a host restart
                if j['status'] in ACTIVE:
                    self.ledger.update(j['name'], status='failed', error='host restarted while it ran',
                                       ended=time.time(), charged_seconds=j['grant'])
            return
        if self.budget_mode != budgets.USD:
            raise ValueError('Snake sessions run in dollar mode (one machine, its real price per second)')
        config = dict(budget_usd=float(self.budget_usd), usd_per_second=C.USD_PER_SECOND,
                      usd_per_hour=C.USD_PER_HOUR, worker=C.WORKER, smoke=self.smoke,
                      min_run_seconds=C.SMOKE_MIN_RUN_SECONDS if self.smoke else C.MIN_RUN_SECONDS,
                      run_reserve_seconds=C.RUN_RESERVE_SECONDS, practice_grant_seconds=C.PRACTICE_GRANT_SECONDS,
                      concurrency=C.CONCURRENCY)
        self.ledger = Ledger(path, config)

    def settle(self):
        if self.ledger is None:
            return
        for j in self.ledger.jobs():
            if j['status'] in ACTIVE:
                self.stop(j['name'])
        for name, thread in list(self.threads.items()):
            thread.join(timeout=STOP_GRACE_SECONDS + 60)

    def close(self):
        self.settle()

    # ---- accounting ----

    def budget(self):
        cfg = self.ledger.config
        used = self.ledger.charged_usd()
        remaining = max(0.0, cfg['budget_usd'] - used)
        rate = cfg['usd_per_second']
        return dict(budget_mode=budgets.USD, budget_usd=cfg['budget_usd'], used_usd=round(used, 4),
                    remaining_usd=round(remaining, 4), allocatable_usd=round(remaining, 4),
                    usd_per_second=rate, usd_per_hour=cfg['usd_per_hour'],
                    affordable_seconds={'run or eval (the A100 worker)': int(remaining / rate)},
                    concurrency=cfg['concurrency'], min_run_seconds=cfg['min_run_seconds'],
                    run_reserve_seconds=cfg['run_reserve_seconds'],
                    practice_grant_seconds=cfg['practice_grant_seconds'],
                    charging=('US dollars: every job is charged its wall seconds x $%.4f/h, the worker\'s on-demand '
                              'price. A queued or running job holds its whole grant until it ends; the unused part is '
                              'returned. One job at a time.' % cfg['usd_per_hour']),
                    worker=cfg['worker'])

    def _active(self):
        return [j['name'] for j in self.ledger.jobs() if j['status'] in ACTIVE]

    def _admit(self, seconds):
        if self.ledger.data['finalized']:
            raise ValueError('The session is finalized')
        active = self._active()
        if active:
            raise ValueError('One job at a time: wait for ' + ', '.join(active) + ' to end (ar wait), or ar stop it')
        need = seconds * self.ledger.rate()
        left = self.ledger.config['budget_usd'] - self.ledger.charged_usd()
        if need > left + 1e-9:
            raise ValueError(f'{seconds:.0f} s costs ${need:.2f}; ${max(left, 0):.2f} of the allocation is left '
                             f'({int(max(left, 0) / self.ledger.rate())} s)')

    # ---- status and logs ----

    def status(self):
        jobs = []
        for j in self.ledger.jobs():
            row = {k: j.get(k) for k in ('name', 'kind', 'status', 'grant', 'started', 'ended', 'charged_seconds',
                                         'seed', 'config', 'evaluates', 'stopped_early', 'cut_short', 'error')}
            row = {k: v for k, v in row.items() if v is not None}
            if 'charged_seconds' in row:
                row['charged_usd'] = round(row['charged_seconds'] * self.ledger.rate(), 4)
            folder = self.root / 'jobs' / j['name']
            progress = folder / 'out' / 'progress.jsonl'
            if progress.is_file():
                for line in reversed(progress.read_text(errors='replace').splitlines()):
                    try:
                        row['progress'] = json.loads(line)
                        break
                    except ValueError:
                        continue
            if (folder / 'summary.json').is_file():
                row['practice'] = json.loads((folder / 'summary.json').read_text())
            jobs.append(row)
        return dict(jobs=jobs, active=[j['name'] for j in jobs if j['status'] in ACTIVE])

    def log(self, name, tail=80):
        job = self.ledger.job(name)
        if job is None:
            raise ValueError('Unknown run')
        folder = self.root / 'jobs' / name
        result = {k: v for k, v in next(j for j in self.status()['jobs'] if j['name'] == name).items() if k != 'error'}
        if job.get('error'):
            result['job_error'] = job['error']
        for label, path in (('trainer_log', folder / 'trainer.log'), ('progress', folder / 'out' / 'progress.jsonl'),
                            ('package_check', folder / 'package-check.log')):
            if path.is_file():
                result[label] = _tail(path, tail)
        if job['kind'] == 'train':
            result['practice_runs'] = {j['name']: (json.loads((self.root / 'jobs' / j['name'] / 'summary.json').read_text())
                                                   if (self.root / 'jobs' / j['name'] / 'summary.json').is_file()
                                                   else j['status'])
                                       for j in self.ledger.jobs() if j.get('evaluates') == name}
        return result

    # ---- validation ----

    def check(self, config):
        files = workspace.editable(self.release, self.workspace)
        source_bytes = sum(len(files['training/' + n].encode()) for n in C.EDITABLE)
        if source_bytes > C.SOURCE_BYTES_CAP:
            raise ValueError(f'training/ source is {source_bytes} bytes; the cap is {C.SOURCE_BYTES_CAP}')
        recipe = json.loads(files[config])
        if not isinstance(recipe, dict):
            raise ValueError(config + ' must be a JSON object')
        if len(files[config].encode()) > C.SMALL_JSON_BYTES_CAP:
            raise ValueError(f'{config} exceeds {C.SMALL_JSON_BYTES_CAP} bytes')
        return dict(checked=True, source_bytes=source_bytes, source_bytes_cap=C.SOURCE_BYTES_CAP,
                    parameter_cap=C.PARAMETER_CAP, weights_bytes_cap=C.WEIGHTS_BYTES_CAP,
                    move_clock_seconds=C.MOVE_SECONDS)

    # ---- training runs ----

    def run(self, name, seconds, config, seed=1):
        if self.ledger.job(name) is not None:
            raise ValueError('Run name already used')
        minimum = self.ledger.config['min_run_seconds']
        if seconds < minimum:
            raise ValueError(f'--seconds must be at least {minimum}')
        self._admit(seconds)
        files = workspace.editable(self.release, self.workspace)
        recipe = files[config]
        if not isinstance(json.loads(recipe), dict):
            raise ValueError(config + ' must be a JSON object')
        folder = self.root / 'jobs' / name
        (folder / 'agent').mkdir(parents=True)
        for n in C.EDITABLE:
            (folder / 'agent' / n).write_text(files['training/' + n])
        (folder / 'config.json').write_text(recipe)
        (folder / 'out').mkdir()
        self.ledger.add(name=name, kind='train', status='running', grant=float(seconds), seed=int(seed),
                        config=config, started=time.time(), files={n: hashlib.sha256(files['training/' + n].encode())
                                                                     .hexdigest() for n in C.EDITABLE})
        self.stops[name] = folder / 'stop.request'
        thread = threading.Thread(target=self._train, args=(name, folder, float(seconds), int(seed)), daemon=True)
        self.threads[name] = thread
        thread.start()
        return dict(started=name, grant_seconds=seconds, grant_usd=round(seconds * self.ledger.rate(), 4),
                    trainer_seconds=seconds - C.RUN_RESERVE_SECONDS)

    def _worker_command(self, argv, cwd, extra_env=None):
        python = self.options.get('worker_python') or sys.executable
        env = {'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': str(cwd), 'PYTHONDONTWRITEBYTECODE': '1',
               'PYTHONPATH': str(BENCH), 'TRITON_CACHE_DIR': str(Path(cwd) / '.triton'),
               'TORCHINDUCTOR_CACHE_DIR': str(Path(cwd) / '.inductor')}
        env.update(extra_env or {})
        user = self.options.get('worker_user')
        if user:
            command = ['runuser', '-u', user, '--', 'env', '-i'] + [f'{k}={v}' for k, v in env.items()] + [python] + argv
            return command, None
        return [python] + argv, env

    def _train(self, name, folder, grant, seed):
        started = time.monotonic()
        user = self.options.get('worker_user')
        if user:
            subprocess.run(['chown', '-R', f'{user}:{user}', str(folder / 'agent'), str(folder / 'out')], check=True)
        command, env = self._worker_command(
            ['train.py', '--config', str(folder / 'config.json'), '--out', str(folder / 'out'), '--seed', str(seed),
             '--seconds', str(grant - C.RUN_RESERVE_SECONDS)],
            folder / 'agent', {'SNAKE_STOP_REQUEST': str(self.stops[name])})
        cut = stopped = False
        error = None
        with open(folder / 'trainer.log', 'ab') as log:
            proc = subprocess.Popen(command, cwd=folder / 'agent', env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            self.procs[name] = proc
            limit = grant - KILL_MARGIN_SECONDS
            stop_seen = None
            while proc.poll() is None:
                elapsed = time.monotonic() - started
                if self.stops[name].exists() and stop_seen is None:
                    stop_seen = time.monotonic()
                    stopped = True
                if elapsed > limit or (stop_seen and time.monotonic() - stop_seen > STOP_GRACE_SECONDS):
                    cut = elapsed > limit
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    break
                time.sleep(0.5)
        returncode = proc.returncode
        if user:  # nothing the run started outlives it, even a process that left the group
            subprocess.run(['pkill', '-9', '-u', user], capture_output=True)
        try:
            package = self._package(name, folder)
        except Exception as exc:
            package = None
            error = f'{type(exc).__name__}: {exc}'
        charged = min(grant, time.monotonic() - started)
        if package is not None:
            status = 'complete'
            if returncode not in (0, -9) and not (cut or stopped):
                status, error, package = 'failed', f'train.py exited with code {returncode}', None
        else:
            status = 'stopped' if stopped else 'failed'
            error = error or f'train.py exited with code {returncode} and left no usable package'
        self.ledger.update(name, status=status, ended=time.time(), charged_seconds=round(charged, 2),
                           returncode=returncode, error=error, package=package,
                           stopped_early=stopped or None, cut_short=(cut and not stopped) or None)

    def _package(self, name, folder):
        out = folder / 'out'
        for n in ('model.json', 'weights.pt'):
            if not (out / n).is_file():
                raise ValueError(f'train.py left no {n}')
        if (out / 'weights.pt').stat().st_size > C.WEIGHTS_BYTES_CAP:
            raise ValueError('weights.pt exceeds 64 MiB')
        if (out / 'model.json').stat().st_size > C.SMALL_JSON_BYTES_CAP:
            raise ValueError('model.json exceeds 64 KiB')
        package = folder / 'package'
        if package.exists():
            shutil.rmtree(package)
        (package / 'source').mkdir(parents=True)
        for n in C.EDITABLE:
            shutil.copyfile(folder / 'agent' / n, package / 'source' / n)
        for n in ('model.json', 'weights.pt'):
            shutil.copyfile(out / n, package / n)
        shutil.copyfile(folder / 'config.json', package / 'config.json')
        user = self.options.get('worker_user')
        if user:
            subprocess.run(['chown', '-R', f'{user}:{user}', str(package)], check=True)
        command, env = self._worker_command(['-I', '-c', CHECK, str(package), str(C.PARAMETER_CAP)], package)
        if env is not None:
            env['PYTHONPATH'] = ''
        done = subprocess.run(command, cwd=package, env=env, capture_output=True, text=True,
                              timeout=C.PACKAGE_TIMEOUT_SECONDS)
        (folder / 'package-check.log').write_text(done.stdout + done.stderr)
        if done.returncode != 0:
            raise ValueError('package check failed: ' + (done.stderr or done.stdout).strip()[-1500:])
        if user:
            subprocess.run(['chown', '-R', 'root:root', str(package)], check=True)
            subprocess.run(['chmod', '-R', 'a+rX,go-w', str(package)], check=True)
        files = {p.relative_to(package).as_posix(): sha(p) for p in sorted(package.rglob('*')) if p.is_file()}
        record = dict(files=files, sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                      check=json.loads(done.stdout.strip().splitlines()[-1]))
        (folder / 'package.json').write_text(json.dumps(record, indent=1))
        return record

    def stop(self, name):
        job = self.ledger.job(name)
        if job is None:
            raise ValueError('Unknown job name')
        if job['status'] not in ACTIVE:
            return dict(name=name, status=job['status'], note='already ended')
        stop = self.stops.get(name)
        if stop is not None and not stop.exists():
            if job['kind'] == 'train':
                stop.write_text('stop')
                stop.chmod(0o644)
            else:
                stop.set()
        return dict(name=name, stopping=True,
                    note='A training run saves and exits within 30 s; a practice ends after the games in progress.')

    # ---- practice ----

    def evaluate(self, name, seconds=None):
        job = self.ledger.job(name)
        if job is None or job['kind'] != 'train':
            raise ValueError('Unknown run')
        if job['status'] != 'complete':
            raise ValueError(f'{name} is {job["status"]}; only a completed run can be practised')
        # The grant is the practice's ceiling: the standard one, or whatever is left if less. A practice that reaches
        # its grant is stopped after the games in progress, so its charge never exceeds what was available.
        left = (self.ledger.config['budget_usd'] - self.ledger.charged_usd()) / self.ledger.rate()
        grant = float(min(self.ledger.config['practice_grant_seconds'], int(left)))
        if grant < C.MIN_PRACTICE_SECONDS:
            raise ValueError(f'Only {max(left, 0):.0f} s of allocation are left; a practice needs at least '
                             f'{C.MIN_PRACTICE_SECONDS} s')
        self._admit(grant)
        count = sum(1 for j in self.ledger.jobs() if j.get('evaluates') == name) + 1
        practice = f'{name}-eval{count}'
        self.ledger.add(name=practice, kind='practice', status='running', grant=grant, evaluates=name,
                        started=time.time())
        stop = threading.Event()
        self.stops[practice] = stop
        thread = threading.Thread(target=self._practice, args=(practice, name, stop), daemon=True)
        self.threads[practice] = thread
        thread.start()
        return dict(started=practice, evaluates=name, games=2 * len(C.practice_schedule(self.smoke)),
                    grant_seconds=grant, note='charged its wall seconds; ar wait, then ar log ' + name)

    def _practice(self, practice, name, stop):
        from simulators.snake.autoresearch import arena
        started = time.monotonic()
        error = None
        summary = None
        timer = threading.Timer(self.ledger.job(practice)['grant'], stop.set)
        timer.daemon = True
        timer.start()
        try:
            summary = arena.evaluate(self.root / 'jobs' / name / 'package', self.release / 'private' / 'opponents',
                                     C.practice_schedule(self.smoke), self.root / 'jobs' / practice,
                                     C.PRACTICE_PARALLEL, self.options.get('arena_backend', 'docker'), stop)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        finally:
            timer.cancel()
        charged = min(self.ledger.job(practice)['grant'], time.monotonic() - started)
        status = 'failed' if error else ('stopped' if stop.is_set() else 'complete')
        self.ledger.update(practice, status=status, ended=time.time(), charged_seconds=round(charged, 2), error=error,
                           score=summary and summary['score'])

    # ---- answers ----

    def submit(self, name):
        job = self.ledger.job(name)
        if job is None or job['kind'] != 'train' or job['status'] != 'complete':
            raise ValueError('Only a completed training run can be submitted')
        entry = dict(name=name, package_sha256=job['package']['sha256'], time=time.time())
        with self.ledger.lock:
            self.ledger.data['submissions'].append(entry)
            self.ledger.save()
        return entry

    def finalize(self):
        if self._active():
            raise ValueError('Resolve active work before finalizing: ' + ', '.join(self._active()))
        with self.ledger.lock:
            self.ledger.data['finalized'] = True
            self.ledger.save()
        return dict(submissions=self.ledger.data['submissions'], used_usd=round(self.ledger.charged_usd(), 4))

    def tick(self):
        for name, thread in list(self.threads.items()):
            if not thread.is_alive():
                self.threads.pop(name)

    def grade(self):
        """Host-private grading of the last submission on the private seeds (run on the grading machine)."""
        from simulators.snake.autoresearch import arena
        subs = self.ledger.data['submissions']
        if not subs:
            raise ValueError('Nothing submitted')
        name = subs[-1]['name']
        package = self.root / 'jobs' / name / 'package'
        record = json.loads((self.root / 'jobs' / name / 'package.json').read_text())
        if record['sha256'] != subs[-1]['package_sha256']:
            raise ValueError('The submitted package changed since submission')
        summary = arena.evaluate(package, self.release / 'private' / 'opponents', C.grade_schedule(),
                                 self.root.parent / 'grade', C.GRADE_PARALLEL, self.options.get('arena_backend', 'docker'))
        return dict(run=name, package_sha256=record['sha256'], **summary)
