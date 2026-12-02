# Bootstrapping (Teachers, BC, PPO), Rewards & Masking

Use this guide in **Phases 2, 4, and 5**. It provides **pragmatic defaults and
universal pitfalls** without locking the agent into one rigid algorithm.

---

## 1. Default Starting Point (Non-Prescriptive)

- **Default baseline:** **PPO**, paired with **Behavioral Cloning (BC) from
  strong scripted teachers** whenever the game is long-horizon, sparse-reward,
  or strategy/building-heavy (this bootstrap works especially well for
  deterministic and strategy games).
- **Short reactive / tactical tasks:** Start with scratch PPO (or recurrent
  PPO if partially observable) directly — no teacher required.
- **Let the agent adapt to the game:** Treat PPO + BC as the reliable baseline,
  not a rigid mandate. Based on validation results and the game's structure,
  the agent is free to introduce recurrent state, self-play with frozen rivals,
  tree search, evolutionary search, supervised sub-heads, or custom network
  heads whenever they beat the baseline on unseen validation seeds.

---

## 2. Environment Interface: Granularity, Observations & Masks

### Keep Mechanics Real; Control Horizon Cleanly
- Avoid fake macro shortcuts that turn the policy into a button-presser over a
  hardcoded bot. If the full game is too long at first, shrink the map or
  episode length while keeping real mechanics.
- For real-time strategy or colony sims with idle periods, use an **event-driven
  clock** (0-tick planning pauses + fast time-skip that auto-interrupts on
  crises/combat) to collapse millions of ticks into hundreds or low thousands
  of RL decisions.
- **Force desired behaviors via physics, not hackable bribes:** Make core skills
  physically necessary (scarce ammo, real hazards, sealed walls/obstacles)
  rather than paying small per-click bonuses.

### Observations & Action Masking Pitfalls
- **Preserve local spatial precision:** Strided convolutions + pooling can blur
  adjacent tiles into one cell, blinding mining/building/aiming policies. Pair
  an un-pooled local crop (or 1:1 U-Net with `(x, y)` coordinates) with wide
  context and entity vectors.
- **Separate Critic trunk (recommended when values spike):** Giving the Critic
  its own encoder stops volatile combat/crisis value targets from destabilizing
  actor representations.
- **Block 0-tick infinite loops:** Mask already-selected tiles in the current
  0-tick pause and mask idempotent state toggles (`SetPriority`, `SetTarget`)
  so deterministic evaluation cannot spin until episode truncation.
- **Step-boundary cooldown parity (`ticks_per_step > 1`):** Always check
  `cooldown < ticks_per_step`, never `cooldown == 0`, or conditional sub-head
  masks (`aim`, `target`) can evaluate false on every actual firing frame and
  zero out gradients.
- **Conditional sub-head gradient masking:** Only accumulate policy gradients
  for dependent sub-heads on steps where that sub-action actually fired.

---

## 3. Reward Shaping & Anti-Hacking Principles

Scalar returns routinely go up while actual play gets worse. Guard against
common exploits upfront:

1. **Audit the game's built-in score first:** Never blindly copy a native
   in-game score/rating as your reward — verify it is stationary and actually
   reflects winning play.
2. **Shadow-log candidate reward terms before activating them:** Compute new
   shaping terms in `info` / replay logs first to inspect their natural scale
   and side effects across baseline runs before adding them to the active reward.
3. **Scale continuous rewards strictly by `dt_sim_time`:** Pay `0` continuous
   reward on 0-tick planning actions so agents cannot farm dense rewards while
   paused.
4. **Pay milestones once on valid completed high-water marks (HWM):** Never pay
   for placing/destroying blueprints or un-enclosed spam; pay once when a valid
   milestone completes.
5. **Close the truncation loophole:** Pay `0` terminal bonus (and apply a
   penalty) when an episode hits `truncated` instead of finishing cleanly.
6. **Check for farming & turtling exploits in replays:** Classic hacks include
   spamming cheap clicks, farming infinite enemy spawners, avoiding a risky win
   objective to farm safe survival points, or exploiting collision/boundary
   quirks.

---

## 4. Scripted Teacher, BC & RL Stabilization Checklist

When bootstrapping with scripted teachers and BC before PPO:

1. **Make scripted teachers deterministic given visible state:** Hidden RNG
   coin flips inside a teacher create multi-modal targets for identical
   observations and blur spatial BC logits. Get diversity from procedural maps
   (or explicit observable style tokens) instead.
2. **Filter BC / self-improvement datasets to winning/elite episodes:**
   Training imitation on wipes drags the policy down; filtering to winning runs
   often doubles post-BC performance.
3. **Handle class imbalance & masked targets in BC:**
   - Upweight rare high-leverage planning/build actions against dominant
     wait/no-op/time-skip actions.
   - Pass `ignore_index=-100` for masked/illegal targets so `-1e9` logits never
     produce NaN/exploding cross-entropy.
4. **Avoid off-policy DAgger on stateful-queue teachers:** If a teacher tracks
   an internal multi-step build queue, student divergence desyncs the queue and
   corrupts imitation. Use clean BC + **Winning-Only Filtered Expert Iteration**
   (or only use DAgger with strictly stateless/Markovian experts).
5. **Stabilize the BC → PPO handoff:**
   - Run a short **Critic-only warmup** (frozen actor, Huber value loss) before
     unfreezing PPO so initial critic shock doesn't wipe out BC weights.
   - **Stagger initial env resets** across episode phases before warmup so all
     parallel envs don't hit a mid-game crisis in the same batch.
   - Use **tick-aware discounting** ($\gamma_t = \gamma_0^{\Delta t / \Delta t_{\text{ref}}}$)
     whenever actions span variable tick counts (0-tick clicks get $\gamma=1.0$).
   - Keep an optional **Forward-KL anchor** on fragile multi-step build plans
     (re-anchored per iteration) while letting tactical sub-heads explore freely.
   - Watch for **strategy collapse in self-play:** mix in diverse frozen past
     or scripted rivals so adversarial agents don't cycle or collapse.

---

## 5. Mandatory Replay Forensics Loop

Inspect unseen-seed replays in your local HTML visual verifier (see
[visual-replay-verifier.md](visual-replay-verifier.md)) alongside
`scripts/audit_replays.py` at **every milestone** (Teacher → Post-BC → Early
Train → Mid Train → Final):
- Action histograms (catches click-spam, 0-tick loops, unused actions)
- Truncation %, survival/win timing, and primary objective completion
- Spatial/aim error and resource/damage breakdowns
- Visual inspection of uncherry-picked unseen seeds (catches subtle exploits
  and simulator parity bugs masquerading as RL behavior)
