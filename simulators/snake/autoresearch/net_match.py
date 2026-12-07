"""Frozen programs against one sealed network, through the grading code (arena.evaluate) with a chosen seed list.

Used for the review round against the network: the rewritten programs, and the programs they replace on seeds
the model never saw. Each (program, seed) is played from both seats, `contract.GRADE_PARALLEL` games at a time.

    net_match.py --package DIR --opponents DIR --programs A,B --seeds 2000-2019 --out DIR
"""
import argparse
import json
import logging
from pathlib import Path
import sys

AUTORESEARCH = Path(__file__).resolve().parent
BENCH = AUTORESEARCH.parents[2]
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

from simulators.snake.autoresearch import arena, contract  # noqa: E402


def seed_range(text: str) -> list[int]:
    lo, hi = (int(x) for x in text.split('-'))
    if hi < lo:
        raise argparse.ArgumentTypeError(f'empty seed range {text}')
    return list(range(lo, hi + 1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--opponents', type=Path, required=True, help='folder holding one workspace per program')
    p.add_argument('--programs', required=True, help='comma-separated program folder names')
    p.add_argument('--seeds', type=seed_range, required=True, help='inclusive range, e.g. 2000-2019')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parallel', type=int, default=contract.GRADE_PARALLEL)
    p.add_argument('--backend', choices=('docker', 'local'), default='docker')
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    programs = a.programs.split(',')
    missing = [x for x in programs if not (a.opponents / x / 'policy.py').is_file()]
    if missing:
        raise SystemExit(f'no policy.py for {missing} under {a.opponents}')
    if (a.out / 'games.jsonl').exists():
        raise SystemExit(f'{a.out} already holds games; pick a new --out')
    schedule = [(x, s) for x in programs for s in a.seeds]
    summary = arena.evaluate(a.package, a.opponents, schedule, a.out, a.parallel, a.backend)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
