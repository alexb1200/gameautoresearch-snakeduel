# Snake duel fork

This branch adds a Snake duel game to Game Autoresearch Bench and holds the harness code that ran one
session of it: DeepSeek V4.1 Flash as the researcher, $14.50 of A100 time, a network graded against frozen
language-model programs. The results and the data are in the snakeduel repository (github.com/alexb1200/snakeduel),
which holds this repository as its `gar/` submodule.

Base: upstream commit 5c6eaac (2026-11-26). Every change is in the two commits on top of it.

## Harness changes (commit 1)

The session ran on one GCP machine with no Modal account, so the Modal paths are replaced, not switched.
This branch does not run the upstream games.

| file | change |
|---|---|
| harness/session.py | Harbor runs with `-e docker` on the host; the box is found with `transport.DockerBox`; `policy.require_modal()` calls removed |
| harness/__main__.py | `policy.require_modal()` calls removed for `final` and `retrain` |
| harness/transport.py | new `DockerBox`: finds the Harbor compose project's `main` container, exchanges requests with `docker exec` |
| harness/budget.py | `describe()` takes `concurrency`; with 1, dollar mode reads as one job at a time (the worker has one GPU) |
| harness/task.py | passes the game's `concurrency` to `describe()`; with `box_wheels`, installs the release's wheels in the box at build time so `ar check` can run the real `train.py` |
| harness/workspace.py | a `snake` source group; `GAMES` is limited to games in `simulators/catalog.json` |
| simulators/catalog.json | a `snake` entry |

The session ran with a catalog holding only `snake`. Here the entry is added next to the upstream games.

## Snake game (commit 2)

- `simulators/snake/reference/`: the tournament engine and bots, byte-identical to the snakeduel
  repository's `harness/snakeduel/engine.py` and `bots.py` (`tests/test_engine.py` checks this).
- `simulators/snake/engine-rs/`: the batched Rust engine (PyO3 wheel `snake_engine`), checked against the
  reference after every round of random and bot games in `tests/test_engine.py`.
- `simulators/snake/observe.py`: the network's observation.
- `simulators/snake/autoresearch/`: the contract (budget, worker, seeds, opponents), the PPO starter,
  recipes, the task brief and rules, `arena.py` (practice and grading against bots and frozen programs),
  `prepare.py` (builds a release), `net_match.py`, `submitted.py`, and the session and grading shell scripts.
- `harness/games/snake/`: the harness backend.

`prepare.py` reads the six frozen opponent programs from the snakeduel repository's `data/frozen/policies`.

## Tests

`simulators/snake/tests` (engine and session) run on Linux; the harness needs `fcntl`. Set
`SNAKEDUEL_ENGINE_DIR` to the snakeduel repository's `harness/snakeduel` if this repository is not its
`gar/` submodule.

On 2026-12-06, `simulators/snake/tests` plus upstream's `harness/tests/test_budget.py`, `test_core.py`,
`test_handoff.py`, `test_pause.py` and `test_cloud.py` gave 71 passed, 5 skipped, 3 failed. The upstream
tests were left unchanged. The 3 failures follow from this branch:

- `test_harbor_command_runs_terminus_in_the_project_environment` and
  `test_concurrent_sessions_get_distinct_box_tags` expect Modal's `--ek labels=...` in the Harbor command;
  the docker path does not pass it.
- `test_a_dollar_budget_is_stated_in_dollars_and_gates_a_full_session` expects every catalogued game's
  default budget mode to be seconds; Snake's is dollars.
