# Snake duel: 10x10, two snakes

Mode `snake10-duel-v1`: SnakeBench's two-player Snake on a 10x10 board with five apples and a 100-round
limit. `game_rules/` has the rules, the policy and engine interfaces and the evaluation in full. The
starter is a small residual convolutional network trained by PPO self-play on the batched Rust engine
(`snake_engine`), and it plays without search.

Limits every policy must respect:

- `training/policy.py` keeps `create` and `act`, and `training/train.py` keeps its command line and its
  outputs `weights.pt` and `model.json`, as `game_rules/interface.md` defines them. A run is cut off at
  its time limit and whatever is there is packaged, so write both early and atomically.
- At most 500,000 tensor elements, parameters and buffers together, all finite; `weights.pt` at most
  64 MiB. The three training files stay under 512 KiB together, `model.json` and a config under 64 KiB.
- Every network descends from random initialization inside this session: no external weights, no
  tables or opening books computed outside your allocation, and no engine changes. The starter's
  training command starts from random weights.
- Inference is CPU-only with one Torch thread, and it is capped per move. Loading the model has 60
  seconds. Then the evaluator sends one position per call, and a call has 0.1 + 0.01 x n = 0.11 seconds.
  That is enough for one forward pass of a network of this size and some small search, not a deep one.
  Do any warm-up in `create`, which is not on this clock. A late call plays a random safe move and
  restarts your policy process. Search at evaluation is allowed (`snake_engine` is importable there)
  but must fit inside that clock. `ar check` times your `act` against this clock on the box's CPU.

## Workers

`ar run NAME --seconds S [--config configs/smoke.json] [--seed N]` trains the current files on the
worker: one NVIDIA A100 40GB with 12 vCPUs and 85 GiB (a GCP a2-highgpu-1g in Seoul), running
`python train.py --config CONFIG --out OUT --seed N --seconds T` with `T` = S less 20 seconds. The
worker has no network. `ar eval NAME` plays a completed run's public practice on the same machine,
four games at a time.

- Every job is charged its wall seconds at the worker's on-demand list price, $4.0496 an hour
  ($0.00112489 a second), from start to end, including start-up, packaging and practice games. A run's
  whole grant is held while it is queued or running and the unused part is returned when it ends.
- One job at a time: the worker has one GPU. A new run or practice is refused until the current job has
  ended.
- A practice of 48 games usually takes 5 to 15 minutes; the language-model programs use up to 2 seconds
  a move.

## Evaluation

The score is 100 x your result rate (draws count half) over eight equally weighted opponents: two
baseline bots and six frozen Snake programs written by GPT-5.5 and DeepSeek V4.1 Flash, every seed
played from both seats. Public practice uses 8 public seeds against the bots and 4 against two of the
six programs; private grading uses 20 private seeds against all eight. See `game_rules/evaluation.md`.
