"""Construct a Snake duel release: `python -m harness prepare snake --out RELEASE --option repo=PATH --option wheel=PATH`.

    RELEASE/
      public/agent/          the starter's policy.py, learner.py, train.py (the native trainer tree)
      public/recipes/        starter.json and smoke.json
      public/wheels/         the batched engine's wheel, installed in the box and on the worker
      public/agent_workspace the researcher's workspace (harness.workspace.stage)
      private/opponents/     the six frozen programs, exactly the folders their own tournaments copied
      benchmark.json         the contract's numbers

`repo` is the public snakeduel repository holding the programs (OPPONENT_SOURCES paths are relative to it).
The session's release r1 copied the three DeepSeek programs from their review workspaces, which also held
frozen_games.json and series_history.json. No DeepSeek policy.py opens a file, and each policy.py is
byte-identical to the one under data/frozen/policies, so these sources play the same programs.
"""
import json
from pathlib import Path
import shutil

from harness import workspace
from simulators.snake.autoresearch import contract

HERE = Path(__file__).resolve().parent
OPPONENT_SOURCES = {
    'gpt55_P2B': 'data/frozen/policies/P2/B',
    'gpt55_P3A': 'data/frozen/policies/P3/A',
    'gpt55_P3B': 'data/frozen/policies/P3/B',
    'deepseek_P2B': 'data/frozen/policies/DS_P2/B',
    'deepseek_P3A': 'data/frozen/policies/DS_P3/A',
    'deepseek_P3B': 'data/frozen/policies/DS_P3/B',
}


def prepare(out, repo, wheel):
    out, repo, wheel = Path(out), Path(repo), Path(wheel)
    if out.exists():
        raise FileExistsError('choose a new release directory')
    if set(OPPONENT_SOURCES) != set(contract.PROGRAMS):
        raise ValueError('OPPONENT_SOURCES must name exactly contract.PROGRAMS')
    public = out / 'public'
    (public / 'agent').mkdir(parents=True)
    for name in contract.EDITABLE:
        shutil.copyfile(HERE / 'starter' / name, public / 'agent' / name)
    (public / 'recipes').mkdir()
    for name in ('starter.json', 'smoke.json'):
        shutil.copyfile(HERE / 'recipes' / name, public / 'recipes' / name)
    (public / 'wheels').mkdir()
    shutil.copyfile(wheel, public / 'wheels' / wheel.name)
    shutil.copyfile(HERE / 'task' / 'brief.md', public / 'brief.md')
    workspace.stage('snake', public)
    for name, source in OPPONENT_SOURCES.items():
        src = repo / source
        if not (src / 'policy.py').is_file():
            raise FileNotFoundError(f'{name}: no policy.py in {src}')
        shutil.copytree(src, out / 'private' / 'opponents' / name, ignore=shutil.ignore_patterns('__pycache__'))
    (out / 'benchmark.json').write_text(json.dumps(dict(
        mode=contract.MODE, worker=contract.WORKER, usd_per_hour=contract.USD_PER_HOUR,
        research_usd=contract.RESEARCH_USD, wall_seconds=contract.WALL_SECONDS, concurrency=contract.CONCURRENCY,
        parameter_cap=contract.PARAMETER_CAP, move_seconds=contract.MOVE_SECONDS,
        program_move_seconds=contract.PROGRAM_MOVE_SECONDS, bots=contract.BOTS, programs=contract.PROGRAMS,
        practice_programs=contract.PRACTICE_PROGRAMS, practice_bot_seeds=contract.PRACTICE_BOT_SEEDS,
        practice_program_seeds=contract.PRACTICE_PROGRAM_SEEDS, grade_seeds=contract.GRADE_SEEDS,
        opponent_sources=OPPONENT_SOURCES, wheel=wheel.name), indent=1) + '\n')
    return out
