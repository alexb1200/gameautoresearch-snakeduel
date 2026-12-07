# Scope and limitations

## What this mode is

The rules of SnakeBench's two-player Snake on its 10x10 board, as frozen in `reference/engine.py`: the
engine that played every game of the language-model matches whose programs are your graded opponents.

## What it leaves out

- **Larger boards and more snakes.** Only 10x10 and two snakes.
- **A game clock.** Only a move clock: 0.11 seconds per move for your policy, 2.0 seconds for the
  language-model programs.
- **Hidden information.** None. The observation is computed from the full state; the only thing you
  cannot see is the future apple sequence.

## What the opponents are and are not

The six programs were written and revised by GPT-5.5 and by DeepSeek V4.1 Flash playing each other
with the code hidden. They are frozen: they do not learn during evaluation. Each reads the wall clock to bound
its search, so the same program can choose differently in the same position on a busier machine.
Grading runs them on the machine type and the parallelism (two games at a time) that their own
tournaments used.

## What the engines guarantee

`snake_engine` was replayed against `reference/engine.py` in 1,200 games of mixed random, safe and
floodfill play, with the reference engine's apple spawns forced into it: bodies, apples, scores, deaths,
round, end and winner matched after every round, and the observation and the floodfill bot matched at
every position. All four death types and the endings `opponent_dead`, `both_dead` and `max_rounds` occur
in those games.
