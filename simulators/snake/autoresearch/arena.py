"""Games between a sealed network and the panel, on the tournament engine. Used by practice and grading.

The network plays from its own sandbox (simulators/snake/autoresearch/netpolicy.py in the image
`NET_IMAGE`: torch on CPU, one core, `contract.POLICY_MEMORY`, no network) on a move clock of
`contract.MOVE_SECONDS`. A late, failed or malformed move plays a random move among those the frozen
`safe` mask allows and counts as a fault. A frozen program plays from the image its own tournaments
used, on `contract.PROGRAM_MOVE_SECONDS`, and repeats its previous move on a failure, as in those
tournaments. The baseline bots run in-process from reference/bots.py.

Command line (host only): arena.py --package DIR --opponents DIR --schedule practice|grade --out DIR
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import random
import shutil
import sys
import threading
import time

AUTORESEARCH = Path(__file__).resolve().parent
BENCH = AUTORESEARCH.parents[2]
REPO = BENCH.parents[1]                       # work/snakeduel: the tournament harness package lives here
for path in (str(BENCH), str(REPO)):
    if path not in sys.path:
        sys.path.insert(0, path)

from snakeduel import bots  # noqa: E402
from snakeduel.engine import DIRECTIONS, Game, GameConfig  # noqa: E402
from snakeduel.sandbox import Sandbox  # noqa: E402
from simulators.snake import observe as frozen_observe  # noqa: E402
from simulators.snake.autoresearch import contract  # noqa: E402

NET_IMAGE = 'snakeduel-net:1'
PROGRAM_IMAGE = 'python:3.12-slim'
NET = 'net'
log = logging.getLogger('arena')


@dataclass
class GameResult:
    opponent: str
    seed: int
    net_seat: int
    result: float                      # 1 win, 0.5 draw, 0 loss, for the network
    winner: str | None
    end_reason: str
    rounds: int
    scores: dict
    deaths: dict
    net_faults: dict = field(default_factory=dict)
    net_slowest_move_s: float = 0.0
    program_failed_turns: int = 0
    seconds: float = 0.0
    moves: list = field(default_factory=list)


def package_workspace(package: Path, dst: Path) -> Path:
    """The network's game folder: the harness entry, the frozen observation and the sealed package."""
    dst.mkdir(parents=True)
    shutil.copyfile(AUTORESEARCH / 'netpolicy.py', dst / 'policy.py')
    shutil.copyfile(BENCH / 'simulators/snake/observe.py', dst / 'observe.py')
    (dst / 'source').mkdir()
    shutil.copyfile(package / 'source' / 'policy.py', dst / 'source' / 'policy.py')
    for name in ('model.json', 'weights.pt'):
        shutil.copyfile(package / name, dst / name)
    return dst


def _safe_random(state: dict, rng: random.Random) -> str:
    _, _, safe = frozen_observe.observe(state)
    allowed = [frozen_observe.MOVES[i] for i in range(4) if safe[i]] or list(frozen_observe.MOVES)
    return rng.choice(allowed)


class LoadFailed(RuntimeError):
    """The network did not load within the load clock: it loses every game of the evaluation."""


class Stopped(RuntimeError):
    """The evaluation was stopped (`ar stop`, or its grant ran out): the game in progress does not count."""


def play(package: Path, opponent: str, opponents_dir: Path, seed: int, net_seat: int, folder: Path,
         backend: str = 'docker', stop: threading.Event | None = None) -> GameResult:
    """One game. `opponent` is a bot name or a program folder name under `opponents_dir`."""
    started = time.monotonic()
    if folder.exists():
        shutil.rmtree(folder)
    net = Sandbox(package_workspace(package, folder / 'net'), backend, image=NET_IMAGE, memory=contract.POLICY_MEMORY)
    program = None
    if opponent not in contract.BOTS:
        shutil.copytree(opponents_dir / opponent, folder / 'program', ignore=shutil.ignore_patterns('__pycache__'))
        program = Sandbox(folder / 'program', backend, image=PROGRAM_IMAGE)
    seats = {net_seat: NET, 1 - net_seat: opponent}
    game = Game(GameConfig(seed=seed))
    rng = random.Random(f'{seed}:{net_seat}:{opponent}')
    bot_rng = random.Random(f'bot:{seed}:{net_seat}')
    faults = dict(late=0, error=0, restart_failed=0)
    slowest = 0.0
    failed_program = 0
    last = {0: 'UP', 1: 'UP'}
    moves = []
    try:
        error = net.start()
        if error:
            raise LoadFailed(error[-1500:])
        if program is not None:
            error = program.start()
            if error:
                raise RuntimeError(f'opponent {opponent} failed to start: {error[-500:]}')
        while not game.over:
            if stop is not None and stop.is_set():
                raise Stopped()
            alive = [s for s in (0, 1) if game.snakes[s].alive]

            def turn(sid):
                nonlocal slowest, failed_program
                state = game.state_for(sid)
                if seats[sid] == NET:
                    if not net.alive() and net.start():
                        faults['restart_failed'] += 1
                        return _safe_random(state, rng)
                    r = net.turn(state, contract.MOVE_SECONDS, lambda p, m: ('', 'no model calls'))
                    slowest = max(slowest, r.compute_s)
                    if r.timed_out:
                        faults['late'] += 1
                    elif r.move not in DIRECTIONS:
                        faults['error'] += 1
                    else:
                        return r.move
                    return _safe_random(state, rng)
                if program is None:
                    return bots.BOTS[opponent](state, bot_rng) if opponent == 'random_safe' else bots.BOTS[opponent](state)
                if not program.alive() and program.start():
                    failed_program += 1
                    return last[sid]
                state['budget'] = {'you_tokens_left': 0, 'opponent_tokens_left': 0}
                r = program.turn(state, contract.PROGRAM_MOVE_SECONDS, lambda p, m: ('', 'ctx.llm() is disabled'))
                if r.move in DIRECTIONS:
                    return r.move
                failed_program += 1
                return last[sid]

            with ThreadPoolExecutor(2) as pool:
                got = dict(zip(alive, pool.map(turn, alive)))
            for sid in alive:
                last[sid] = got[sid]
            moves.append([got.get(0, '-'), got.get(1, '-')])
            game.step({sid: got[sid] for sid in alive})
    finally:
        net.kill()
        if program is not None:
            program.kill()
    winner = None if game.winner is None else seats[game.winner]
    result = 0.5 if winner is None else (1.0 if winner == NET else 0.0)
    return GameResult(opponent=opponent, seed=seed, net_seat=net_seat, result=result, winner=winner,
                      end_reason=game.end_reason, rounds=game.round,
                      scores={seats[s]: game.snakes[s].score for s in (0, 1)},
                      deaths={seats[s]: game.snakes[s].death_reason for s in (0, 1)},
                      net_faults=faults, net_slowest_move_s=round(slowest, 4), program_failed_turns=failed_program,
                      seconds=round(time.monotonic() - started, 2), moves=moves)


def evaluate(package: Path, opponents_dir: Path, schedule: list, out: Path, parallel: int,
             backend: str = 'docker', stop: threading.Event | None = None) -> dict:
    """Play every (opponent, seed) pair from both seats. Writes games.jsonl and summary.json into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(o, s, seat) for o, s in schedule for seat in (0, 1)]
    rows_path = out / 'games.jsonl'
    lock = threading.Lock()
    load_error = []

    def one(job):
        opponent, seed, seat = job
        if load_error or (stop is not None and stop.is_set()):
            return None
        try:
            row = play(package, opponent, opponents_dir, seed, seat, out / 'games' / f'{opponent}_{seed}_{seat}',
                       backend, stop)
        except LoadFailed as exc:
            load_error.append(str(exc))
            return None
        except Stopped:
            return None
        finally:
            shutil.rmtree(out / 'games' / f'{opponent}_{seed}_{seat}', ignore_errors=True)
        with lock, rows_path.open('a') as f:
            f.write(json.dumps(asdict(row)) + '\n')
        return row

    with ThreadPoolExecutor(parallel) as pool:
        rows = [r for r in pool.map(one, jobs) if r is not None]
    summary = summarize(rows, jobs, load_error[0] if load_error else None,
                        stopped=bool(stop is not None and stop.is_set()))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    return summary


def summarize(rows: list, jobs: list, load_error: str | None, stopped: bool = False) -> dict:
    opponents = list(dict.fromkeys(o for o, _, _ in jobs))
    results = {o: [] for o in opponents}
    if load_error is not None:
        results = {o: [0.0] * sum(1 for j in jobs if j[0] == o) for o in opponents}
    else:
        for r in rows:
            results[r.opponent].append(r.result)
    per = {}
    for o in opponents:
        mine = [r for r in rows if r.opponent == o]
        per[o] = dict(games=len(results[o]), wins=sum(1 for x in results[o] if x == 1.0),
                      draws=sum(1 for x in results[o] if x == 0.5), losses=sum(1 for x in results[o] if x == 0.0),
                      rate=round(sum(results[o]) / len(results[o]), 4) if results[o] else None,
                      faults_late=sum(r.net_faults['late'] for r in mine),
                      faults_error=sum(r.net_faults['error'] for r in mine),
                      slowest_move_s=max((r.net_slowest_move_s for r in mine), default=None),
                      mean_rounds=round(sum(r.rounds for r in mine) / len(mine), 1) if mine else None,
                      mean_apples=round(sum(r.scores[NET] for r in mine) / len(mine), 2) if mine else None,
                      program_failed_turns=sum(r.program_failed_turns for r in mine))
    complete = load_error is None and not stopped and all(len(results[o]) == sum(1 for j in jobs if j[0] == o)
                                                          for o in opponents)
    return dict(score=round(contract.score(results), 2), complete=complete, load_error=load_error,
                games=sum(len(v) for v in results.values()), opponents=per)


def merge_grades(parts: list, schedule: list) -> dict:
    """One summary from the games.jsonl of grading parts played on separate machines; every scheduled game
    must appear exactly once."""
    rows = [GameResult(**json.loads(line)) for part in parts
            for line in Path(part).read_text().splitlines() if line.strip()]
    jobs = [(o, s, seat) for o, s in schedule for seat in (0, 1)]
    played = sorted((r.opponent, r.seed, r.net_seat) for r in rows)
    if played != sorted(jobs):
        raise ValueError(f'grading parts hold {len(played)} games; the schedule has {len(jobs)}, or some repeat')
    return summarize(rows, jobs, None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--opponents', type=Path, required=True)
    p.add_argument('--schedule', choices=('practice', 'grade', 'smoke'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parallel', type=int)
    p.add_argument('--backend', choices=('docker', 'local'), default='docker')
    p.add_argument('--only', help='comma-separated opponents: play only their part of the schedule '
                                  '(grading split across identical machines; merge with merge_grades)')
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    schedule = (contract.grade_schedule() if a.schedule == 'grade'
                else contract.practice_schedule(smoke=a.schedule == 'smoke'))
    if a.only:
        keep = set(a.only.split(','))
        unknown = keep - {o for o, _ in schedule}
        if unknown:
            raise SystemExit(f'--only names opponents not in the schedule: {sorted(unknown)}')
        schedule = [(o, s) for o, s in schedule if o in keep]
    parallel = a.parallel or (contract.GRADE_PARALLEL if a.schedule == 'grade' else contract.PRACTICE_PARALLEL)
    summary = evaluate(a.package, a.opponents, schedule, a.out, parallel, a.backend)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
