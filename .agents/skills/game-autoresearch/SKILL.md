---
name: game-autoresearch
description: >-
  General, model-agnostic workflow and toolkit for autonomous game AI research:
  locally decompile a game into a fast Rust simulator, assess and wrap an
  existing web or native/open-source game, or bring your own environment; spawn
  a parallel subagent to build a game-native local HTML visual replay verifier
  using 100% original in-game assets; optimize and benchmark training speed
  early on Modal (L40S and H100 defaults); bootstrap with PPO + scripted
  teachers / behavioral cloning (letting the agent adapt methods to the game);
  and iterate under a budget or target-performance contract using native model
  adapters. Use when asked to turn any game into an RL environment, build a
  fast simulator + visual replay verifier + training loop, optimize throughput,
  or run an autonomous game AI research campaign.
---

# Game Autoresearch

A general, model-agnostic framework for turning any game into a high-throughput
AI research environment, verifying it visually with real in-game assets,
optimizing training speed **before** spending real compute, and iterating
disciplinedly until a budget or performance target is met.

## Non-Negotiable Rules (Prevent Agent Thrashing & Wasted Compute)

1. **Contract first.** Lock the **environment path** (`decompile`, `wrap`
   web/native, or `byog`), **stopping rule** (fixed budget OR target
   performance), **outer loop mode** (`campaign` vs `git-ratchet`), **compute
   default** (Modal `L40S` / `H100` + local `$0` smoke), and **model adapter**
   upfront.
2. **Assess before rewriting.** For web games (JS/TS/WASM) and open-source
   native games, measure existing headless speed first. Only rewrite into Rust
   when the native/web code is coupled to rendering/DOM or too slow to feed
   training.
3. **Optimize and benchmark early, never late.** Never launch a long training
   run before comparing `pure_sim_sps`, `train_sps`, `sim_wait%`, `gpu_upd%`,
   and **`$/1M steps`** across Modal **`L40S` vs `H100`** on a 2-minute
   micro-benchmark. Early throughput optimization routinely buys **5×–25×**
   more experience per dollar.
4. **Build the real-asset visual replay verifier in parallel.** Right after
   decompilation (or env setup), spawn a parallel subagent to build a local
   HTML5 Canvas replay verifier using **100% original in-game assets** (zero
   hand-drawn placeholders) styled like the game's own UI, and verify it live
   in a browser.
5. **$0 local smoke + clean 3-tier evaluation.** Verify shapes, action masks,
   checkpoint export/reload, and a 1-step train pass locally before spending
   GPU dollars. Keep **Train / Validation / Locked Final Test** seeds strictly
   disjoint.
6. **Commit to coherent hypotheses; stop bouncing around.** Prompt-token bloat
   inversely correlates with final strength (`r ≈ -0.91`). Log every hypothesis
   and result in `NOTES.md` (or `results.tsv`) so context compaction or
   restarts never lose state.
7. **Clean-room IP hygiene.** Local decompilation and sprite extraction stay
   strictly local in gitignored `.game_data/`. Never commit vanilla source,
   game binaries, sprites/audio, credentials, or private evaluation seeds.

## End-to-End Pipeline

```text
Phase 0: Contract & Scaffold (env path, budget/target, loop mode, adapter, workspace)
   │
   ▼
Phase 1: Environment + Parallel Visual Replay Verifier
   ├── Path A: Local Decompile (.game_data/) ──┬─► Subagent A: Fast Rust Sim + Live Oracle
   │                                           └─► Subagent B: Local HTML Replay Verifier (100% real assets, game UI, browser check)
   ├── Path B: Bring Your Own Env (BYOG) ──────┬─► Subagent A: Fast Vectorized Bridge + Parity
   │                                           └─► Subagent B: Local HTML Replay Verifier
   └── Path C: Existing Web / Native Game ─────► Assess headless speed → Wrap natively OR port to Rust (+ Parallel Visual Verifier)
   │
   ▼
Phase 2: $0 Local Smoke, Live Browser Replay Check & 3-Tier Eval Setup
   │
   ▼
Phase 3: Training Stack & EARLY Modal L40S/H100 Throughput Benchmarking
   │
   ▼
Phase 4: Bootstrapping (Default: Scripted Teacher + BC + PPO; agent adapts to game)
   │
   ▼
Phase 5: Outer Autoresearch Loop (Git-Ratchet OR Multi-Phase Campaign → Locked Final Eval)
```

---

## Phase 0 — Define Contract, Loop Mode, Adapter, and Workspace

Confirm these inputs upfront:
- **Environment path:**
  - `decompile`: local game install → clean-room Rust simulator + live oracle.
  - `wrap`: existing web game (JS/TS) or open-source native engine → assess
    native headless speed first, then wrap or port.
  - `byog`: bring your own simulator/environment.
- **Stopping rule:**
  - *Budget-bounded:* exact wall hours, GPU seconds, or USD cap (code-enforced
    via [scripts/budget_ledger.py](scripts/budget_ledger.py)).
  - *Target-bounded:* composite unseen-seed performance goal plus a hard safety
    spend cap.
- **Outer loop mode:**
  - `campaign`: multi-phase hypothesis loop across sim, rewards, teachers, and
    models (`NOTES.md` + `budget_ledger.json`).
  - `git-ratchet`: fast single-file overnight loop (`train.py` + `results.tsv`,
    fixed short timeboxes, keep improvements/simplifications, `git reset`
    regressions) once simulator and eval are frozen.
- **Compute default:** **Modal (`L40S` and `H100`)** for cloud training and
  speed comparisons, plus local CPU/MPS for `$0` smoke checks. Do not add other
  cloud providers unless there is a strong reason.
- **Model adapter:** choose the native adapter (`terminus-2`, `claude-code`,
  `codex`, or `local-interactive`) via [assets/adapter_registry.py](assets/adapter_registry.py).

Scaffold a workspace with:

```sh
python3 .agents/skills/game-autoresearch/scripts/init_autoresearch_project.py \
  --dir path/to/project --name mygame --mode decompile \
  --loop-mode campaign --goal-type budget --max-usd 25 --max-wall-hours 4
```

---

## Phase 1 — Environment + Parallel Visual Replay Verifier

Read [references/decompile-and-rust-sim.md](references/decompile-and-rust-sim.md)
and [references/visual-replay-verifier.md](references/visual-replay-verifier.md).

### Choose the Environment Track (Subagent Track A)
- **Path A — Local Decompile → Clean-Room Rust Simulator:**
  1. Decompile locally into gitignored `.game_data/` (`ilspycmd` for Unity
     Mono / XNA `.NET`; direct parse for Lua/XML/JSON/VPK) and measure the
     real game's uncapped headless tick rate as your baseline.
  2. Build a 5-crate Rust workspace (`<game>-defs` baked dense `u16` tables,
     `<game>-sim` pure deterministic core, `<game>-env` CoW snapshots + GIL-free
     `FastPool`, `<game>-py` zero-JSON pinned C-ABI, `<game>-viewer`).
  3. Lock parity via active differential oracle probes against the real game
     and gate every optimization with `step_ticks(N) == N × step_single_tick()`,
     parallel == sequential determinism, and invariant fuzzing.
- **Path B — Bring Your Own Environment (BYOG):**
  1. Profile raw step throughput immediately. If the supplied env is slow
     (`< ~5,000 steps/s` or Python/IPC-bound), vectorize or port the hot loop
     with 0-mismatch parity **before** tuning training.
  2. Expose batched zero-copy buffers, explicit legal masks, and fast resets.
- **Path C — Existing Web Game or Open-Source Native Game (Assess First!):**
  1. **Always assess before rewriting:** Web games (JS/TS/WASM) and open-source
     native games (C++/Go/Rust/emulators) often already contain reusable game
     logic. Separate simulation from DOM/rendering and benchmark headless step
     speed first.
  2. **Wrap when native code is fast enough:** Drive the game headlessly (e.g.,
     Node batch runner or patched local process bridge) with deterministic
     seeding, state-version checking, clean resets, and an acceptance
     fingerprint test.
  3. **Port to Rust when native code bottlenecks training:** If headless speed
     cannot saturate training or cannot be decoupled from rendering/global
     state, extract its rules/data tables into a clean Rust sim and use the
     original game as the differential parity oracle.

### Parallel Subagent Track — Visual Replay Verifier ("Replay Built for All")
**Immediately after Phase 1A decompilation (or native/web asset discovery)**
and once the compact replay/frame schema is frozen, spawn a parallel subagent:
1. **Extract 100% original in-game assets locally** into gitignored
   `.game_data/Textures/` via a user-side script (`scripts/extract_textures.py`).
   Never commit extracted assets.
2. **Real assets only — zero hand-drawn substitutes:** Resolve every unit,
   building, tile, and item via an `AssetManifest` at exact 1:1 dimensions and
   footprints. Never draw bespoke placeholder shapes when original sprites
   exist.
3. **Build the local HTML5 Canvas verifier in the game's native style:**
   Zero-dependency local HTTP server (`<game>-viewer`, `<2 ms` keyframe
   scrubbing, replay loader/uploader, `/api/assets/manifest`, `/assets/*`) +
   vanilla `web/{index.html,style.css,app.js,renderer.js,assets.js}` matching
   the game's own UI / debug panels (minimal chrome, smooth zoom/pan, clickable
   event markers, RL obs/mask overlays).
4. **Verify live in a browser:** Launch `http://127.0.0.1:<port>`, load real
   replay files, scrub key frames, and confirm zero `/assets/*` 404s and 1:1
   visual fidelity.

---

## Phase 2 — $0 Local Smoke, Visual Check & Clean Eval Setup

Pass all gates locally before spending GPU budget:
1. **Clean 3-tier disjoint seed partitions:** Separate **Train** seeds,
   **Validation** seeds (for checkpoint selection & tuning), and **Locked Held-Out
   Final Test** seeds (never tuned on). Audit whether the game's built-in score
   is trustworthy; log candidate shaping metrics passively ("shadow rewards")
   before activating them.
2. **Difficulty & mask sanity:** Confirm random play fails, trivial cheese
   fails, legal masks block 0-tick infinite loops, and multi-tick cooldown
   checks use `cooldown < ticks_per_step` (never `== 0`).
3. **Full `$0` local dry run (`configs/smoke.json`):** Exercise **both** BC (if
   used) and at least 1–2 training updates + real checkpoint export/reload +
   100-episode hang/speed soak locally so trivial bugs never waste cloud GPU
   startup time.
4. **Live browser replay check:** Open the local HTML viewer, load a recorded
   baseline replay, and verify sprites, footprints, HUD, and playback accuracy.
5. **Zero-LLM cloud dry run (before long unattended campaigns):** When running
   an autonomous agent loop on paid cloud compute, run one cheap deterministic
   scripted check through train → early-stop checkpoint salvage → eval first.

---

## Phase 3 — Training Stack & Early Modal `L40S`/`H100` Optimization

Read [references/fast-rl-stack-and-hardware.md](references/fast-rl-stack-and-hardware.md)
and reuse [assets/fast_rl_primitives.py](assets/fast_rl_primitives.py).

1. **Default to Modal `L40S` and `H100`:** Do not introduce other cloud
   providers unless there is a strong reason. Use cheap Modal CPU `.map()`
   workers for parallel teacher/eval fan-out and Modal Volumes (`/vol`) for
   persistent mid-run checkpoints.
2. **Run a 2-minute speed & cost comparison FIRST (`L40S` vs `H100`):**
   Measure `pure_sim_sps`, `train_sps`, `sim_wait%`, `gpu_upd%`, `eval%`, and
   **`$/1M steps`** across `L40S` and `H100` (with matched CPU counts), then
   run our bottleneck analyzer:

```sh
python3 .agents/skills/game-autoresearch/scripts/profile_bottleneck.py \
  --pure-sim-sps 13000 --ppo-sps 1275 \
  --sim-wait-sec 10.9 --gpu-upd-sec 2.6 --eval-sec 15.0 \
  --steps 2400000 --hourly-usd 2.57
```

3. **Optimize early until `$/1M steps` plateaus:**
   - Enable `bf16` + TF32 + `cudnn.benchmark` + `channels_last` NHWC.
   - Replace `Categorical` with fused `log_softmax` + CUDA-Graph-safe Gumbel-Max.
   - Split `torch.compile` (`reduce-overhead` rollout / `default` update) +
     `Adam(..., fused=True)` + GPU-resident GAE/randperm.
   - Use zero-copy `pin_memory=True` C-ABI buffers + strict on-policy
     `AsyncDoubleBuffer` overlapping GIL-free native stepping with GPU inference.
   - Order Modal image layers so native Rust/C++ compilation finishes **before**
     copying frequently edited Python training scripts (instant rebuilds).
   - Always launch long Modal runs **detached** (`--detach` / `Function.spawn()`)
     so a sleeping laptop never kills paid runs.

---

## Phase 4 — Bootstrapping & Rewards (Pragmatic Defaults, Not Prescriptive)

Read [references/rl-training-rewards-and-teachers.md](references/rl-training-rewards-and-teachers.md).

- **Default starting point:** **PPO + Behavioral Cloning (BC) from strong
  scripted teachers** (works especially well for strategy, building, and
  long-horizon deterministic games; scratch PPO works directly on short/reactive
  tasks).
- **Let the agent adapt to the game:** Do not force one rigid RL recipe — if
  the game calls for recurrent memory, self-play/leagues, tree search,
  evolutionary search, or supervised sub-heads, let the agent evaluate and adopt
  what wins on validation seeds.
- **Universal guardrails:**
  - Keep scripted teachers deterministic given visible state (avoid hidden RNG
    multi-modality) and filter BC/self-improvement datasets to winning/elite
    trajectories.
  - Scale continuous rewards by elapsed sim time (`0` on 0-tick actions), pay
    milestones once on valid completed high-water marks, and never reward
    episode truncation.
  - Inspect unseen-seed replays in the local HTML verifier + `audit_replays.py`
    at every milestone (Teacher → Post-BC → Early Train → Final) to catch reward
    hacks early.

---

## Phase 5 — Disciplined Outer Autoresearch Loop

Read [references/research-loop-adapters-and-pitfalls.md](references/research-loop-adapters-and-pitfalls.md).

1. **Enforce the ledger before every paid run** (separating `spent`, `held`,
   and `allocatable`):
   ```sh
   python3 .agents/skills/game-autoresearch/scripts/budget_ledger.py \
     --ledger budget_ledger.json check --planned-usd 5.50 --planned-hours 0.8
   ```
2. **Run your chosen outer loop until budget or target stops it:**
   - *Multi-Phase Hypothesis Campaign (`NOTES.md`):* One clear hypothesis per
     round, check live logs at minute 5–15 (cancel early if broken, keep Volume
     checkpoints), audit unseen replays, re-profile Modal `L40S`/`H100`
     throughput whenever bottlenecks shift, and use separate git worktrees +
     Modal apps/volumes if running parallel tracks.
   - *Fast Single-File Git-Ratchet (`results.tsv`):* Once simulator and eval
     are frozen, iterate on one training file in short fixed timeboxes, keep
     improvements or neutral simplifications, `git reset` regressions.
3. **Final evaluation:** Grade the selected checkpoint(s) on the **locked
   held-out final test seeds** (reporting composite metrics, not a single
   hackable scalar). For competitive or multi-policy campaigns, end with a
   **paired-seat head-to-head round-robin tournament** with Elo and bootstrap
   confidence intervals.

## Reference Index

- [Decompile, Native/Web Wrapping & Fast Rust Sim](references/decompile-and-rust-sim.md)
- [Visual Replay Verifier ("Replay Built for All")](references/visual-replay-verifier.md)
- [Modal L40S/H100 Defaults, FastStack & Throughput Profiling](references/fast-rl-stack-and-hardware.md)
- [Bootstrapping (Teachers, BC, PPO), Rewards & Masking](references/rl-training-rewards-and-teachers.md)
- [Loop Modes, Clean Eval, Native Adapters & Agent Pitfalls](references/research-loop-adapters-and-pitfalls.md)
- Helper scripts: [init_autoresearch_project.py](scripts/init_autoresearch_project.py), [profile_bottleneck.py](scripts/profile_bottleneck.py), [budget_ledger.py](scripts/budget_ledger.py)
- Reusable code assets: [fast_rl_primitives.py](assets/fast_rl_primitives.py), [adapter_registry.py](assets/adapter_registry.py)
