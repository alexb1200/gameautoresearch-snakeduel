"""The Snake duel through the Game Autoresearch harness, offline: release, task, broker and backend.

Runs the real broker and the real Snake backend on CPU with the stand-ins the harness's own tests use
for Modal: training runs as the current user (no `worker_user`), and the arena plays without docker
(`arena_backend=local`). Everything is written under gar/runs_local/tests/ (never a system temp folder).
The live isolation (worker user, iptables, docker sandboxes, Harbor's box) is checked by the smoke
session on the worker machine, not here.
"""
import json
import os
from pathlib import Path
import shutil
import sys
import time

import pytest

BENCH = Path(__file__).resolve().parents[3]
REPO = BENCH.parents[1]
LOCAL = BENCH.parent / 'runs_local' / 'tests'
WHEELS = sorted((BENCH.parent / 'dist').glob('snake_engine-*manylinux*.whl'))
sys.path.insert(0, str(BENCH))

pytestmark = pytest.mark.skipif(sys.platform == 'win32' or not WHEELS, reason='Linux with the built wheel only')


@pytest.fixture(scope='module')
def release():
    from harness import policy, registry
    if LOCAL.exists():
        shutil.rmtree(LOCAL)
    LOCAL.mkdir(parents=True)
    out = LOCAL / 'release'
    registry.constructor('snake')(out, repo=str(REPO), wheel=str(WHEELS[-1]))
    policy.bind_release('snake', out)
    return out


def test_release_keeps_opponents_private_and_stages_the_canonical_workspace(release):
    from harness import workspace
    from simulators.snake.autoresearch import contract
    meta = workspace.verify(release)
    assert meta['writable'] == ['configs/smoke.json', 'configs/train.json', 'training/learner.py',
                                'training/policy.py', 'training/train.py']
    files = set(meta['files'])
    assert 'simulator/simulators/snake/reference/engine.py' in files
    assert 'simulator/simulators/snake/engine-rs/src/core.rs' in files
    assert not any('opponents' in f or 'policies' in f for f in files)
    assert sorted(p.name for p in (release / 'private' / 'opponents').iterdir()) == sorted(contract.PROGRAMS)
    engine = (REPO / 'snakeduel' / 'engine.py').read_bytes()
    assert (workspace.public(release) / workspace.WORKSPACE / 'simulator/simulators/snake/reference/engine.py').read_bytes() == engine


def test_task_states_the_budget_clock_and_installs_the_engine(release):
    from harness import task
    from simulators.snake.autoresearch import contract
    out = LOCAL / 'task'
    task.build('snake', 'network', release, out, research_seconds=None, research_usd=contract.RESEARCH_USD,
               budget_mode='usd', final_train_seconds=0, wall_seconds=contract.WALL_SECONDS,
               hardware='A100 test', restarts=3, use_budget=True)
    text = (out / 'instruction.md').read_text()
    assert '$14.50 of allocated worker time' in text
    assert 'one at a time (the worker has one GPU)' in text
    assert '0.11 seconds' in text and '500,000' in text and '$4.0496 an hour' in text
    assert 'Wall-clock limit for this terminal session: 5 hours' in text
    dockerfile = (out / 'environment' / 'Dockerfile').read_text()
    assert 'ARG TORCH=2.9.1' in dockerfile and 'pip install --no-cache-dir --no-deps /wheels/*.whl' in dockerfile
    assert (out / 'environment' / 'ar' / 'dryrun.py').is_file()
    box = json.loads((out / 'environment' / 'ar' / 'box.json').read_text())
    assert box['run_seed'] and box['dry_run'] and not box['leases'] and not box['eval_seconds']
    assert 'network_mode = "no-network"' in (out / 'task.toml').read_text()


def test_dry_run_trains_the_starter_and_times_act(release):
    import subprocess
    from harness import workspace
    root = workspace.public(release) / workspace.WORKSPACE
    env = dict(os.environ, TMPDIR=str(LOCAL))
    done = subprocess.run([sys.executable, '-I', str(BENCH / 'simulators/snake/autoresearch/task/dryrun.py'),
                           '--workspace', str(root), '--config', 'configs/smoke.json'],
                          capture_output=True, text=True, env=env, timeout=400)
    result = json.loads(done.stdout)
    assert result['passed'], result
    assert result['policy_tensors'] <= 500_000 and result['calls'] > 0
    assert result['progress_rows'] >= 1


def wait(backend, broker, name, limit):
    deadline = time.time() + limit
    while name in backend.status()['active']:
        assert time.time() < deadline, backend.status()
        backend.tick()
        time.sleep(1)


def test_broker_runs_practices_submits_and_finalizes_a_network_session(release):
    from harness import workspace
    from harness.broker import Broker
    from harness.games.snake import Backend
    root = LOCAL / 'session'
    backend = Backend(release, root / 'research', smoke=True, budget_usd=0.6,
                      options=dict(arena_backend='local', worker_python=sys.executable))
    starter = workspace.public(release) / workspace.WORKSPACE
    files = {n: (starter / n).read_text() for n in workspace.manifest(release)['writable']}
    with backend:
        broker = Broker(backend, root, 'network', research_usd=0.6, deadline=time.time() + 3600)
        reply = broker.handle({'op': 'check', 'files': files, 'config': 'configs/smoke.json'})
        assert 'error' not in reply, reply
        budget = broker.handle({'op': 'budget'})
        assert budget['budget_usd'] == 0.6 and budget['concurrency'] == 1
        reply = broker.handle({'op': 'run', 'name': 'a1', 'seconds': 60, 'config': 'configs/smoke.json',
                               'seed': 3, 'files': files})
        assert 'error' not in reply, reply
        refused = broker.handle({'op': 'run', 'name': 'a2', 'seconds': 60, 'config': 'configs/smoke.json',
                                 'files': files})
        assert 'One job at a time' in refused['error']
        wait(backend, broker, 'a1', 200)
        job = next(j for j in backend.status()['jobs'] if j['name'] == 'a1')
        assert job['status'] == 'complete', backend.log('a1')
        # Charged its wall seconds: the starter ends itself 8 s before its --seconds (60 - 20), so well under the grant.
        assert backend.ledger.job('a1')['returncode'] == 0
        assert 25 <= job['charged_seconds'] <= 60
        assert json.loads((root / 'research/jobs/a1/package.json').read_text())['check']['tensors'] <= 500_000
        reply = broker.handle({'op': 'eval', 'name': 'a1'})
        assert 'error' not in reply, reply
        wait(backend, broker, 'a1-eval1', 1500)
        log = broker.handle({'op': 'log', 'name': 'a1'})
        practice = log['practice_runs']['a1-eval1']
        assert practice['complete'] and practice['games'] == 8, practice
        assert set(practice['opponents']) == {'random_safe', 'floodfill', 'gpt55_P2B', 'deepseek_P3A'}
        reply = broker.handle({'op': 'submit', 'name': 'a1', 'note': 'smoke'})
        assert reply['submitted']['native']['name'] == 'a1'
        spent = broker.handle({'op': 'budget'})
        assert abs(spent['used_usd'] - sum(j['charged_seconds'] for j in backend.status()['jobs'])
                   * spent['usd_per_second']) < 1e-3
        reply = broker.handle({'op': 'finalize'})
        assert reply['finalized'], reply
        assert 'error' in broker.handle({'op': 'run', 'name': 'a3', 'seconds': 60, 'files': files})
