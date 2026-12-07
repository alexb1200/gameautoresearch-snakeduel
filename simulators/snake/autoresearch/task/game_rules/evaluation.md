# Evaluation

## The opponents

Eight opponents, weighted equally:

| Opponent | What it is |
|---|---|
| `random_safe` | a uniformly random move among the moves `safe` allows (UP if none) |
| `floodfill` | a one-step bot: among safe moves, heavily penalizes one that leaves less reachable space than its length plus one, penalizes a cell next to the head of an opponent at least as long, then takes the shortest path to an apple |
| six frozen programs | Snake programs written by language models in earlier matches: three by GPT-5.5 and three by DeepSeek V4.1 Flash, each a Python program of 450 to 1,000 lines that reads the wall clock to bound its own search |

The two bots are in `simulator/simulators/snake/reference/bots.py` and in the batched engine
(`bot_moves`). The six programs' code is hidden. Each runs in its own sandbox (Python standard library,
one CPU core, 512 MiB, no network) and searches until its own deadline inside a 2.0-second move clock.
A program that errors or runs late repeats its previous move.

## Games, seeds and seats

Every game is played on the tournament engine, `reference/engine.py`, from a numbered seed that fixes
the start cells and the apple sequence. Every seed is played twice, once from each seat. A game's
result counts 1 for a win, 0.5 for a draw and 0 for a loss.

| | Opponents | Seeds | Games |
|---|---|---|---|
| Public practice (`ar eval`) | `random_safe` and `floodfill`, 8 seeds each; one GPT-5.5 program and one DeepSeek program, 4 seeds each | 0 to 7 | 48 |
| Private grading (after the session) | all eight | 20 private seeds | 320 |

The two practice programs are two of the six graded ones. Practice is development feedback: its seeds
are public and its sample is small.

## The score

Your score is 100 x the mean over the eight opponents of your result rate against that opponent (wins
plus half the draws, over its 40 games). 50 means even.

## Your move clock and faults

Your policy runs in its own sandbox: CPU only, one Torch thread, 2 GiB, no network. Loading (`create`,
`load_state_dict`, any warm-up you do in `create`) has 60 seconds. Each move is one call with one
position and has 0.11 seconds, measured by the host from sending the position to receiving the move.
A late call, an exception or a malformed answer plays a uniformly random move among the moves the
`safe` mask allows (any of the four if none is) and counts as a fault; a late call also restarts your policy process, and
the reload is not on the move clock. Practice reports your faults per opponent. A policy that does not
load in 60 seconds loses every game of that evaluation.
