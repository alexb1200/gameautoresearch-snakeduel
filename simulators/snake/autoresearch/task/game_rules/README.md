# Snake duel rulebook

Mode `snake10-duel-v1`. Everything here describes the frozen tournament engine and the evaluator
exactly. The tournament engine is `simulator/simulators/snake/reference/engine.py`; the batched engine
your training imports (`snake_engine`, Rust) is `simulator/simulators/snake/engine-rs/` and is tested to
match it state for state after every round.

| Chapter | What it covers |
|---|---|
| [Rules](rules.md) | Board, snakes, apples, simultaneous moves, collisions, how a game ends and who wins |
| [Interface](interface.md) | The arrays a policy receives and returns, the batched engine API, the training run's files |
| [Evaluation](evaluation.md) | The opponents, seeds, seats, the move clock, the score, practice and faults |
| [Scope and limitations](scope-and-limitations.md) | What this mode leaves out and what the opponents are |

## The game in brief

- A 10x10 board. Two snakes, each starting as one cell on a random free cell. Five apples are always on
  the board while free cells remain.
- Both snakes move one cell at the same time each round: UP, DOWN, LEFT or RIGHT. There is no "stay".
- Eating an apple adds one cell of length and one point.
- A snake dies by leaving the board, by moving its head into a body cell (its own or the opponent's), or
  in a head-on collision: two heads on one cell kill both.
- The game ends when a snake dies (the survivor wins), when both die (more apples wins), when a snake
  reaches 50 apples, or after 100 rounds (more apples wins). Equal apples is a draw.

## Coordinates

Cells are `(x, y)` with `x` and `y` from 0 to 9. `(0, 0)` is the bottom-left corner. UP is `y + 1`,
DOWN is `y - 1`, LEFT is `x - 1`, RIGHT is `x + 1`. Arrays index cells as `[y, x]`.
