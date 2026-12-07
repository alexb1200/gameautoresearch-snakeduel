#!/usr/bin/env python3
"""CPU dry run of the Snake training files inside the researcher's box. `ar check` runs it.

The box has the batched engine (`snake_engine`) and CPU torch, so nothing is stubbed: the researcher's
real `train.py` runs for a short time on CPU, the way a worker starts it. Then the files it left are
loaded through the evaluation API (`policy.create`, `load_state_dict`, `policy.act`) in a fresh
interpreter with one Torch thread, and asked for moves in real positions of the tournament engine, one
position per call, each call timed against the move clock.

A pass means the code imports, trains, saves a loadable package within the size limits and answers
moves. It says nothing about learning, GPU speed or memory, or playing strength. Nothing here is
charged or sent anywhere. Standard library and torch only; prints one JSON object.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

EDITABLE = ('policy.py', 'learner.py', 'train.py')
TRAINER_SECONDS = 45
GRACE_SECONDS = 60
TENSOR_CAP = 500_000
WEIGHTS_CAP = 64 * 1024 * 1024
CALL_SECONDS = 0.1
POSITION_SECONDS = 0.01
GAMES = 4

# Runs in a fresh interpreter beside the trained files: the evaluator's view of a package.
PROBE = r'''
import importlib.util, json, random, sys, time
from pathlib import Path
import torch
torch.set_num_threads(1); torch.manual_seed(0)
from simulators.snake.observe import MOVES, observe
from simulators.snake.reference import bots
from simulators.snake.reference.engine import Game, GameConfig
root = Path(sys.argv[1]); games = int(sys.argv[2]); clock = float(sys.argv[3]); out = {}
state = torch.load(root / 'out/weights.pt', map_location='cpu', weights_only=True)
if not isinstance(state, dict) or not state or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
    raise SystemExit(json.dumps({'error': 'weights.pt must be a nonempty tensor-only state_dict'}))
out['weights_tensors'] = sum(v.numel() for v in state.values())
if any(v.is_floating_point() and not torch.isfinite(v).all() for v in state.values()):
    raise SystemExit(json.dumps({'error': 'weights.pt holds non-finite values'}))
spec = importlib.util.spec_from_file_location('entrant_policy', root / 'source/policy.py')
module = importlib.util.module_from_spec(spec); sys.path.insert(0, str(root / 'source')); spec.loader.exec_module(module)
started = time.monotonic()
policy = module.create(json.loads((root / 'out/model.json').read_text()))
if not isinstance(policy, torch.nn.Module):
    raise SystemExit(json.dumps({'error': 'create() must return a torch.nn.Module'}))
out['policy_tensors'] = sum(p.numel() for p in policy.parameters()) + sum(b.numel() for b in policy.buffers())
policy.load_state_dict(state, strict=True); policy.eval()
out['load_seconds'] = round(time.monotonic() - started, 3)
slowest = 0.; calls = 0; late = 0; wins = 0; rng = random.Random(0)
for seed in range(games):
    g = Game(GameConfig(seed=seed))
    while not g.over:
        s = g.state_for(0)
        board, scalars, safe = observe(s)
        t = time.monotonic()
        with torch.inference_mode():
            answer = list(module.act(policy, board[None], scalars[None], safe[None]))
        elapsed = time.monotonic() - t
        calls += 1; late += elapsed > clock; slowest = max(slowest, elapsed)
        if len(answer) != 1:
            raise SystemExit(json.dumps({'error': f'act returned {len(answer)} moves for 1 position'}))
        m = answer[0]
        if isinstance(m, bool) or int(m) != m or not 0 <= int(m) < 4:
            raise SystemExit(json.dumps({'error': f'act returned {m!r}, not a move 0..3'}))
        moves = {0: MOVES[int(m)]}
        if g.snakes[1].alive:
            moves[1] = bots.random_safe(g.state_for(1), rng)
        g.step({k: v for k, v in moves.items() if g.snakes[k].alive})
    wins += g.winner == 0
out.update(calls=calls, late_calls=int(late), slowest_call_seconds=round(slowest, 4),
           games_against_random_safe=games, wins_against_random_safe=int(wins))
print(json.dumps(out))
'''


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', default='/workspace')
    p.add_argument('--config', default='configs/train.json')
    a = p.parse_args()
    workspace = Path(a.workspace)
    result = {'passed': False, 'config': a.config, 'stage': 'read', 'warnings': []}
    try:
        with tempfile.TemporaryDirectory(prefix='snake-dryrun-') as temp:
            root = Path(temp)
            (root / 'source').mkdir()
            for name in EDITABLE:
                (root / 'source' / name).write_text((workspace / 'training' / name).read_text())
            config = json.loads((workspace / a.config).read_text())
            (root / 'source/config.json').write_text(json.dumps(config))
            env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': temp, 'TMPDIR': temp,
                   'PYTHONPATH': str(workspace / 'simulator'), 'CUDA_VISIBLE_DEVICES': '',
                   'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS', '4')}
            result['stage'] = 'train'
            command = [sys.executable, 'train.py', '--config', 'config.json', '--out', str(root / 'out'),
                       '--seed', '1', '--seconds', str(TRAINER_SECONDS)]
            started = time.monotonic()
            try:
                done = subprocess.run(command, cwd=root / 'source', env=env, capture_output=True, text=True,
                                      timeout=TRAINER_SECONDS + GRACE_SECONDS)
                result['trainer_returncode'] = done.returncode
                log = done.stdout + done.stderr
            except subprocess.TimeoutExpired as exc:
                result['trainer_returncode'] = None
                result['warnings'].append(f'train.py was still running {GRACE_SECONDS} s after its --seconds limit '
                                          'and was killed; a worker kills it at the limit and packages what is saved')
                log = ((exc.stdout or b'').decode(errors='replace') if isinstance(exc.stdout, bytes) else exc.stdout or '') + \
                      ((exc.stderr or b'').decode(errors='replace') if isinstance(exc.stderr, bytes) else exc.stderr or '')
            result['trainer_seconds'] = round(time.monotonic() - started, 1)
            result['trainer_output_tail'] = log[-3000:]
            if result['trainer_returncode'] not in (0, None):
                result['error'] = f'train.py exited with code {result["trainer_returncode"]}'
                return result
            out = root / 'out'
            for name in ('model.json', 'weights.pt'):
                if not (out / name).is_file():
                    result['error'] = f'train.py left no {name} in --out'
                    return result
            if (out / 'progress.jsonl').is_file():
                lines = (out / 'progress.jsonl').read_text().splitlines()
                result['progress_rows'] = len(lines)
                result['last_progress'] = lines[-1][:1500] if lines else None
            else:
                result['warnings'].append('no progress.jsonl: `ar log` will show only the trainer output')
            if (out / 'weights.pt').stat().st_size > WEIGHTS_CAP:
                result['error'] = 'weights.pt exceeds 64 MiB'
                return result
            result['stage'] = 'evaluate'
            clock = CALL_SECONDS + POSITION_SECONDS
            done = subprocess.run([sys.executable, '-c', PROBE, str(root), str(GAMES), str(clock)], cwd=root, env=env,
                                  capture_output=True, text=True, timeout=600)
            if done.returncode != 0:
                try:
                    result['error'] = json.loads(done.stdout.strip().splitlines()[-1])['error']
                except (ValueError, IndexError, KeyError):
                    result['error'] = 'Loading or calling the policy failed: ' + (done.stderr or done.stdout)[-2000:]
                return result
            result.update(json.loads(done.stdout.strip().splitlines()[-1]))
            if max(result['weights_tensors'], result['policy_tensors']) > TENSOR_CAP:
                result['error'] = f'The policy holds more than {TENSOR_CAP:,} tensor elements'
                return result
            result['move_clock'] = f'{clock:g} s per call of one position'
            if result['late_calls']:
                result['warnings'].append(f'{result["late_calls"]} of {result["calls"]} act() calls were slower than '
                                          'the move clock on this CPU (one thread). In evaluation a late call plays a '
                                          'random safe move. The evaluation CPU is not this one: leave a margin')
            result['stage'] = 'done'
            result['passed'] = True
            return result
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        return result


if __name__ == '__main__':
    print(json.dumps(main()))
