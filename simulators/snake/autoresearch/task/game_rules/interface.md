# Interface

## What a policy receives

The evaluator calls `act(policy, board, scalars, safe)` for one position at a time (n = 1), with NumPy
arrays from `simulator/simulators/snake/observe.py`, seen from the side of the snake to move:

| Argument | Shape and type | Meaning |
|---|---|---|
| `board` | (n, 3, 10, 10) uint8 | indexed `[channel, y, x]`; channel 0 your body, 1 the opponent's body, 2 apples |
| `scalars` | (n, 3) int16 | round (0 to 99), your points, the opponent's points |
| `safe` | (n, 4) bool | for UP, DOWN, LEFT, RIGHT: the move stays on the board and avoids every cell certainly occupied next round |

In the body channels each cell holds the number of rounds until that segment leaves the cell if the
snake does not eat: the tail holds 1, the next segment 2, and the head holds the snake's length. So the
head is the cell with the largest value, and a cell holding k is free after k rounds. Apples hold 1.

`safe` counts as occupied your own body except your tail, and the opponent's whole body while it is
alive. It does not consider head-on collisions or your own tail when you eat. It is a convenience: the
rules decide, and `safe` may be all False.

## What a policy returns

`act` returns a list (or 1-D array) of n integers, one move per position: 0 UP, 1 DOWN, 2 LEFT,
3 RIGHT. Any of the four is legal; a move into a wall or a body loses the game by the rules.
`create(model_config)` receives the parsed `model.json` and returns a `torch.nn.Module` whose
`state_dict` loads `weights.pt` strictly. The policy process has one CPU thread, no GPU and no network,
and is seeded once at start (`torch.manual_seed(0)`). A call must return within 0.1 + 0.01 x n seconds,
0.11 seconds for one position (see [Evaluation](evaluation.md)). The `snake_engine` module is importable
in the policy process.

## The engine for training

`from snake_engine import SnakeGames`. `SnakeGames(n, seed)` holds n independent games in Rust. Batched
calls run on all CPU cores and release the GIL, so another Python thread can work meanwhile.

| Member | Meaning |
|---|---|
| `step(actions, running=None)` | one round in every unfinished game; `actions` uint8 (n, 2), a move per seat; `running` bool (n,) limits which games step |
| `observe(board, scalars, safe)` | fills uint8 (n, 2, 3, 10, 10), int16 (n, 2, 3) and bool (n, 2, 4) in place, both seats of every game, exactly as `observe.py` would |
| `reset()`, `reset_done()` | new random starts for every game, or only the finished ones (returns how many) |
| `done()`, `winner()`, `end_reason()`, `rounds()` | (n,) arrays: finished; 0 or 1 for a winner, 2 for a draw, -1 while running; 0 running, 1 apple_target, 2 both_dead, 3 opponent_dead, 4 max_rounds; rounds played |
| `scores()`, `lengths()`, `alive()`, `death_reason()` | (n, 2) arrays per seat; death 0 none, 1 wall, 2 self, 3 head_on, 4 body |
| `bot_moves(kind, seat, out)` | the baseline bot's move for one seat of every game into uint8 (n,); `kind` is `random_safe` or `floodfill` |
| `state(i)`, `set_state(i, bodies, apples, round, scores)`, `step_one(i, m0, m1)`, `bot_move(i, kind, seat)` | one game at a time, for search and tests |

A finished game stays finished until reset. Seat 0 and seat 1 differ only in which start cell the game's
generator draws first. Module constants: `MOVES`, `OBS_CHANNELS` (3), `OBS_SCALARS` (3), `MAX_ROUNDS` (100).

## The training run

`ar run NAME --seconds S [--config configs/smoke.json] [--seed N]` runs, on the worker,

    python train.py --config CONFIG --out OUT --seed N --seconds T

in a folder holding your three training files, where `T` is the granted seconds less 20 for start and
packaging. It must leave in `OUT`:

| File | Content |
|---|---|
| `model.json` | the JSON value passed to `create` |
| `weights.pt` | `torch.save` of a tensor-only `state_dict`, at most 64 MiB |
| `progress.jsonl` (optional) | one JSON object per line; `ar log` shows its end |

The environment variable `SNAKE_STOP_REQUEST` names a file the host creates when you `ar stop` the run;
the starter then saves and exits. At the time limit the process is killed and whatever `model.json` and
`weights.pt` hold is packaged with your exact source. Write both early and atomically (write a
temporary file, then rename it).
