"""Editable training loop: plain PPO self-play on one GPU over the batched Rust engine.

Run as `train.py --config FILE --out DIR --seed N --seconds S`. Writes `model.json` and the initial
`weights.pt` at once, then `weights.pt` after the first update and every `save_seconds` (each replaced whole), one `progress.jsonl` row about
every `progress_seconds`, and `result.json` at the end. A run cut off at its time limit is packaged from
the last `weights.pt`, so keep that working if you change the loop. The host asks a run to stop early by
creating the file named by $SNAKE_STOP_REQUEST; the loop then saves and ends.

Self-play: one network plays both seats of every game, and every decision is a training row. Reward is
the game result only, by the rule the evaluator scores with: +1 win, -1 loss, 0 draw.

Rollout mechanics (tuned for throughput; change them if you need to): the games are split into `sets`
engine batches stepped round robin. The engine steps one set in a worker thread (it releases the GIL)
while the GPU samples the next. Observations go engine -> pinned host buffer -> device without a sync.
"""
import time
START = time.monotonic()
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch

import learner
import policy as network
from snake_engine import SnakeGames

STOP_ENV = 'SNAKE_STOP_REQUEST'
END_MARGIN_S = 8


class EngineSet:
    """One engine batch with pinned staging buffers and the per-step outcome of the last step."""

    def __init__(self, n, seed, device):
        self.n, self.device = n, device
        self.games = SnakeGames(n, seed)
        pin = device.type == 'cuda'
        self.board = torch.empty((n, 2, 3, 10, 10), dtype=torch.uint8, pin_memory=pin)
        self.scalars = torch.empty((n, 2, 3), dtype=torch.int16, pin_memory=pin)
        self.safe = torch.empty((n, 2, 4), dtype=torch.bool, pin_memory=pin)
        self.actions = torch.empty((n, 2), dtype=torch.uint8, pin_memory=pin)
        self.reward = torch.zeros((n, 2), dtype=torch.float32, pin_memory=pin)
        self.done = torch.zeros((n, 2), dtype=torch.bool, pin_memory=pin)
        self.stats = np.zeros(8, np.int64)  # games, rounds, draws, apple_target, both_dead, opponent_dead, max_rounds, apples
        self.games.observe(self.board.numpy(), self.scalars.numpy(), self.safe.numpy())

    def advance(self):
        """Step with the staged actions, record outcomes, restart finished games, observe. Runs off the main thread."""
        self.games.step(self.actions.numpy())
        done = self.games.done()
        winner = self.games.winner()
        seat = np.array([0, 1], np.int8)
        r = np.where(winner[:, None] == seat, 1.0, np.where((winner[:, None] == 1 - seat), -1.0, 0.0))
        r[~done] = 0.0
        self.reward.numpy()[:] = r
        self.done.numpy()[:] = done[:, None]
        if done.any():
            end = self.games.end_reason()[done]
            s = self.stats
            s[0] += done.sum()
            s[1] += int(self.games.rounds()[done].sum())
            s[2] += int((winner[done] == 2).sum())
            for k in range(4):
                s[3 + k] += int((end == k + 1).sum())
            s[7] += int(self.games.scores()[done].sum())
        self.games.reset_done()
        self.games.observe(self.board.numpy(), self.scalars.numpy(), self.safe.numpy())

    def to_device(self):
        """The current observation as (2n, ...) device rows, row = 2 * game + seat."""
        d = self.device
        return (self.board.to(d, non_blocking=True).view(2 * self.n, 3, 10, 10),
                self.scalars.to(d, non_blocking=True).view(2 * self.n, 3),
                self.safe.to(d, non_blocking=True).view(2 * self.n, 4))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--seconds', type=float, required=True)
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = network.create(c['architecture']).to(device)
    optimizer = learner.make_optimizer(model, c)
    run = torch.compile(model) if c.get('compile') and device.type == 'cuda' else model  # shares model's weights
    tmp = out / 'model.json.tmp'
    tmp.write_text(json.dumps(c['architecture']))
    tmp.replace(out / 'model.json')

    def save():
        path = out / 'weights.pt.tmp'
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
        path.replace(out / 'weights.pt')

    save()  # a usable (untrained) package exists from the start, as the contract asks
    sets_n, T = c['sets'], c['rollout_steps']
    per = c['num_envs'] // sets_n
    sets = [EngineSet(per, a.seed * 1000 + i, device) for i in range(sets_n)]
    R = 2 * per
    shape = lambda *s: (T, sets_n, R) + s
    ring = dict(board=torch.empty(shape(3, 10, 10), dtype=torch.uint8, device=device),
                scalars=torch.empty(shape(3), dtype=torch.int16, device=device),
                safe=torch.empty(shape(4), dtype=torch.bool, device=device),
                action=torch.empty(shape(), dtype=torch.long, device=device),
                logp=torch.empty(shape(), device=device), value=torch.empty(shape(), device=device),
                reward=torch.empty(shape(), device=device), done=torch.empty(shape(), dtype=torch.bool, device=device))
    dtype = torch.bfloat16 if c.get('compute_dtype') == 'bfloat16' and device.type == 'cuda' else None
    pool = ThreadPoolExecutor(1)
    stop_file = os.environ.get(STOP_ENV)
    deadline = START + a.seconds - END_MARGIN_S
    save_every, pace = float(c.get('save_seconds', 30)), float(c.get('progress_seconds', 10))
    saved = logged = time.monotonic()
    u = samples = 0
    timing = np.zeros(2)  # rollout, learn seconds since the last row
    window = []

    def sample(s):
        board, scalars, safe = sets[s].to_device()
        with torch.no_grad(), torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits, value = run(board, scalars)
        logits = network.masked(logits.float(), safe)
        action = torch.distributions.Categorical(logits=logits).sample()
        logp = torch.log_softmax(logits, 1).gather(1, action[:, None]).squeeze(1)
        return board, scalars, safe, action, logp, value.float()

    while time.monotonic() < deadline and not (stop_file and Path(stop_file).exists()):
        t0 = time.monotonic()
        pending = [None] * sets_n
        for t in range(T):
            for s in range(sets_n):
                if pending[s] is not None:
                    pending[s].result()
                    ring['reward'][t - 1, s].copy_(sets[s].reward.view(R), non_blocking=True)
                    ring['done'][t - 1, s].copy_(sets[s].done.view(R), non_blocking=True)
                board, scalars, safe, action, logp, value = sample(s)
                ring['board'][t, s], ring['scalars'][t, s], ring['safe'][t, s] = board, scalars, safe
                ring['action'][t, s], ring['logp'][t, s], ring['value'][t, s] = action, logp, value
                sets[s].actions.copy_(action.view(per, 2).to(torch.uint8), non_blocking=False)
                pending[s] = pool.submit(sets[s].advance)
        boot = torch.empty((sets_n, R), device=device)
        for s in range(sets_n):
            pending[s].result()
            ring['reward'][T - 1, s].copy_(sets[s].reward.view(R), non_blocking=True)
            ring['done'][T - 1, s].copy_(sets[s].done.view(R), non_blocking=True)
            boot[s] = sample(s)[5]
        next_value = torch.cat([ring['value'][1:], boot[None]], 0)
        data = {k: v.view((T, sets_n * R) + v.shape[3:]) for k, v in ring.items()}
        data['next_value'] = next_value.view(T, sets_n * R)
        t1 = time.monotonic()
        metrics = learner.learn(run, optimizer, data, c)
        t2 = time.monotonic()
        timing += (t1 - t0, t2 - t1)
        u += 1
        samples += T * sets_n * R
        window.append(metrics)
        if not all(np.isfinite(v) for v in metrics.values()):
            raise RuntimeError(f'non-finite learner metrics at update {u}: {metrics}')
        now = time.monotonic()
        if u == 1 or now - saved >= save_every:
            save()
            saved = now
        if u == 1 or now - logged >= pace:
            st = sum(x.stats for x in sets)
            row = dict(update=u, samples=samples, elapsed_seconds=round(now - START, 1),
                       samples_per_second=round(T * sets_n * R * len(window) / max(timing.sum(), 1e-9)),
                       rollout_seconds=round(timing[0] / len(window), 4), learn_seconds=round(timing[1] / len(window), 4),
                       games=int(st[0]), mean_rounds=round(st[1] / max(st[0], 1), 2),
                       mean_apples=round(st[7] / max(2 * st[0], 1), 2), draw_rate=round(st[2] / max(st[0], 1), 3),
                       end_both_dead=int(st[4]), end_opponent_dead=int(st[5]), end_max_rounds=int(st[6]),
                       **{k: round(float(np.mean([w[k] for w in window])), 5) for k in window[0] if k != 'updates'})
            with (out / 'progress.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)
            window.clear()
            timing[:] = 0
            for x in sets:
                x.stats[:] = 0
            logged = now
    if u == 0:
        raise RuntimeError('no PPO update completed in the allocation')
    save()
    (out / 'result.json').write_text(json.dumps(dict(updates=u, samples=samples, seconds=time.monotonic() - START,
                                                     device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
                                                     seed=a.seed), indent=1))


if __name__ == '__main__':
    main()
