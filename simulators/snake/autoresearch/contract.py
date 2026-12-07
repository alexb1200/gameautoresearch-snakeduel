"""The Snake duel contract: every number the brief, the rulebook, the backend and the arena share.

tests/test_contract.py checks that the researcher-facing text states these values.
"""
MODE = 'snake10-duel-v1'
EDITABLE = ('policy.py', 'learner.py', 'train.py')

# The worker: one GCP a2-highgpu-1g in asia-northeast3 (Seoul), on-demand. Price from the Cloud Billing
# catalog on 2026-11-30: 12 x $0.040618 (A2 core) + 85 x $0.005419 (A2 RAM GiB) + $3.101559926 (A100) per hour.
WORKER = dict(machine='a2-highgpu-1g', gpu='NVIDIA A100-SXM4-40GB', vcpus=12, memory_gib=85, zone='asia-northeast3-b')
USD_PER_HOUR = round(12 * 0.040618 + 85 * 0.005419 + 3.101559926, 4)       # 4.0496
USD_PER_SECOND = 12 * 0.040618 / 3600 + 85 * 0.005419 / 3600 + 3.101559926 / 3600

# The session: dollar budget, the Game Autoresearch dollar-mode wall clock, one job at a time.
RESEARCH_USD = 14.50
SMOKE_RESEARCH_USD = 0.60
WALL_SECONDS = 18000
SMOKE_WALL_SECONDS = 2400
CONCURRENCY = 1

# Runs.
RUN_RESERVE_SECONDS = 20          # granted seconds less this is the trainer's --seconds
MIN_RUN_SECONDS = 60
SMOKE_MIN_RUN_SECONDS = 30
PACKAGE_TIMEOUT_SECONDS = 120

# Package limits.
PARAMETER_CAP = 500_000
WEIGHTS_BYTES_CAP = 64 * 1024 * 1024
SOURCE_BYTES_CAP = 512 * 1024
SMALL_JSON_BYTES_CAP = 64 * 1024

# Inference: one position per call.
LOAD_SECONDS = 60.0
CALL_SECONDS = 0.1
POSITION_SECONDS = 0.01
MOVE_SECONDS = CALL_SECONDS + POSITION_SECONDS   # 0.11
POLICY_MEMORY = '2g'
PROGRAM_MOVE_SECONDS = 2.0

# Opponents. Programs are frozen workspaces under the release's private/opponents/<name>/.
BOTS = ('random_safe', 'floodfill')
PROGRAMS = ('gpt55_P2B', 'gpt55_P3A', 'gpt55_P3B', 'deepseek_P2B', 'deepseek_P3A', 'deepseek_P3B')
PRACTICE_PROGRAMS = ('gpt55_P2B', 'deepseek_P3A')
PRACTICE_BOT_SEEDS = tuple(range(8))
PRACTICE_PROGRAM_SEEDS = tuple(range(4))
PRACTICE_PARALLEL = 4
PRACTICE_GRANT_SECONDS = 1500       # held while a practice runs; the charge is its wall seconds
MIN_PRACTICE_SECONDS = 120          # a practice is refused with less allocation left than this
GRADE_SEEDS = tuple(range(1000, 1020))
GRADE_PARALLEL = 2
SMOKE_PRACTICE_BOT_SEEDS = (0,)
SMOKE_PRACTICE_PROGRAM_SEEDS = (0,)


def practice_schedule(smoke=False):
    """[(opponent, seed)] for one public practice; each pair is played from both seats."""
    bots = SMOKE_PRACTICE_BOT_SEEDS if smoke else PRACTICE_BOT_SEEDS
    programs = SMOKE_PRACTICE_PROGRAM_SEEDS if smoke else PRACTICE_PROGRAM_SEEDS
    return [(b, s) for b in BOTS for s in bots] + [(p, s) for p in PRACTICE_PROGRAMS for s in programs]


def grade_schedule():
    return [(o, s) for o in BOTS + PROGRAMS for s in GRADE_SEEDS]


def score(results):
    """100 x mean over opponents of (wins + draws / 2) / games. results: {opponent: [1, 0.5, 0, ...]}."""
    rates = [sum(r) / len(r) for r in results.values() if r]
    return 100.0 * sum(rates) / len(rates) if rates else 0.0
