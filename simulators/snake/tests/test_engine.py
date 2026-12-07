"""The batched Rust engine against snakeduel/engine.py, the frozen reference.

engine.py plays each game; its apple spawns are recorded and forced into the Rust game, so every
other part of the state can be compared after every round: bodies, apples in list order, alive,
scores, death reasons, round, end, winner and the number of free cells. The observation and the
floodfill bot are compared at every position too.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[3]         # this repository's root
# The frozen engine the tournaments ran: the snakeduel repository's harness/snakeduel, which holds this
# repository as its gar/ submodule. SNAKEDUEL_ENGINE_DIR overrides.
SNAKEDUEL = Path(os.environ.get("SNAKEDUEL_ENGINE_DIR", BENCH.parent / "harness" / "snakeduel"))
sys.path.insert(0, str(BENCH))

from snake_engine import SnakeGames  # noqa: E402
from simulators.snake.reference import bots  # noqa: E402
from simulators.snake.reference.engine import Game, GameConfig  # noqa: E402
from simulators.snake.observe import MOVES, observe  # noqa: E402


@pytest.mark.skipif(not SNAKEDUEL.is_dir(), reason="outside the snakeduel repository")
def test_reference_is_the_tournament_engine():
    for name in ("engine.py", "bots.py"):
        assert (BENCH / "simulators/snake/reference" / name).read_bytes() == (SNAKEDUEL / name).read_bytes(), name


def py_state(g: Game) -> dict:
    return {"bodies": [[tuple(c) for c in s.body] for s in g.snakes], "apples": [tuple(a) for a in g.apples],
            "alive": [s.alive for s in g.snakes], "score": [s.score for s in g.snakes],
            "death": [s.death_reason for s in g.snakes], "round": g.round, "over": g.over,
            "winner": g.winner, "end": g.end_reason, "free": len(g._free_cells())}


def rs_state(rs: SnakeGames) -> dict:
    d = rs.state(0)
    d["bodies"] = [[tuple(c) for c in b] for b in d["bodies"]]
    d["apples"] = [tuple(a) for a in d["apples"]]
    d["alive"], d["score"], d["death"] = list(d["alive"]), list(d["score"]), list(d["death"])
    return d


def pick(state: dict, rng: random.Random, style: str) -> str:
    if style == "floodfill":
        return bots.floodfill(state)
    if style == "uniform" or rng.random() < 0.1:
        return rng.choice(MOVES)
    return bots.random_safe(state, rng)


def replay(seed: int, styles: tuple[str, str]) -> Game:
    rng = random.Random(seed)
    g = Game(GameConfig(seed=seed))
    spawned: list[tuple[int, int]] = []
    real_spawn = g._spawn_apple

    def spy() -> None:
        before = len(g.apples)
        real_spawn()
        if len(g.apples) > before:
            spawned.append(tuple(g.apples[-1]))

    g._spawn_apple = spy
    rs = SnakeGames(1, 0)
    rs.set_state(0, ([tuple(c) for c in g.snakes[0].body], [tuple(c) for c in g.snakes[1].body]),
                 [tuple(a) for a in g.apples], 0, (0, 0))
    board = np.zeros((1, 2, 3, 10, 10), np.uint8)
    scalars = np.zeros((1, 2, 3), np.int16)
    safe = np.zeros((1, 2, 4), bool)
    assert rs_state(rs) == py_state(g)
    while not g.over:
        rs.observe(board, scalars, safe)
        moves = []
        for seat in (0, 1):
            st = g.state_for(seat)
            b, s, f = observe(st)
            assert np.array_equal(board[0, seat], b), (seed, g.round, seat)
            assert np.array_equal(scalars[0, seat], s)
            assert np.array_equal(safe[0, seat], f)
            assert MOVES[rs.bot_move(0, "floodfill", seat)] == bots.floodfill(st), (seed, g.round, seat)
            moves.append(pick(st, rng, styles[seat]))
        spawned.clear()
        g.step({0: moves[0], 1: moves[1]})
        rs.step_one(0, MOVES.index(moves[0]), MOVES.index(moves[1]), list(spawned))
        assert rs_state(rs) == py_state(g), (seed, g.round)
    return g


STYLES = [("safe", "safe"), ("uniform", "safe"), ("floodfill", "safe"), ("floodfill", "floodfill"),
          ("uniform", "uniform"), ("safe", "floodfill")]


@pytest.mark.parametrize("styles", STYLES)
def test_games_match_engine_py(styles):
    games = [replay(seed, styles) for seed in range(100)]
    assert sum(g.round for g in games) > 100


def test_replays_cover_every_death_and_ending():
    games = [replay(1000 + seed, styles) for styles in STYLES for seed in range(100)]
    deaths = {s.death_reason for g in games for s in g.snakes} - {None}
    ends = {g.end_reason for g in games}
    assert deaths == {"wall", "self", "head_on", "body"}, deaths
    assert ends >= {"opponent_dead", "both_dead", "max_rounds"}, ends


def test_rust_rejects_a_spawn_engine_py_could_not_make():
    rs = SnakeGames(1, 0)
    rs.set_state(0, ([(0, 0)], [(9, 9)]), [(5, 5), (5, 6), (5, 7), (5, 8), (0, 1)], 0, (0, 0))
    with pytest.raises(ValueError, match="not on a free cell"):
        rs.step_one(0, 0, 1, [(9, 8)])          # snake 0 eats (0, 1); (9, 8) is snake 1's new head


def test_head_on_into_one_apple_kills_both_and_scores_nothing():
    rs = SnakeGames(1, 0)
    rs.set_state(0, ([(4, 5)], [(6, 5)]), [(5, 5), (0, 0), (0, 1), (0, 2), (0, 3)], 3, (2, 2))
    rs.step_one(0, 3, 2, [])                     # RIGHT and LEFT into (5, 5)
    d = rs.state(0)
    assert list(d["death"]) == ["head_on", "head_on"]
    assert list(d["alive"]) == [False, False] and list(d["score"]) == [2, 2]
    assert d["end"] == "both_dead" and d["winner"] is None and (5, 5) in [tuple(a) for a in d["apples"]]


def test_length_two_snake_may_reverse_into_its_neck():
    rs = SnakeGames(1, 0)
    rs.set_state(0, ([(4, 4), (4, 3)], [(8, 8)]), [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)], 0, (0, 0))
    rs.step_one(0, 1, 0, [])                     # DOWN onto (4, 3), whose tail leaves
    assert list(rs.state(0)["alive"]) == [True, True]


def test_batch_api_plays_to_the_end_and_is_deterministic():
    def play(seed: int) -> tuple:
        n = 512
        g = SnakeGames(n, seed)
        rng = np.random.default_rng(seed)
        board = np.zeros((n, 2, 3, 10, 10), np.uint8)
        scalars = np.zeros((n, 2, 3), np.int16)
        safe = np.zeros((n, 2, 4), bool)
        out = np.zeros(n, np.uint8)
        while not g.done().all():
            g.observe(board, scalars, safe)
            running = ~g.done()
            apples = board[running, 0, 2].reshape(running.sum(), -1).sum(1)
            assert (apples == 5).all()
            bodies = (board[running, 0, :2] > 0).sum(1)
            assert (bodies.reshape(running.sum(), -1)[board[running, 0, 2].reshape(running.sum(), -1) > 0] == 0).all()
            a = rng.integers(0, 4, size=(n, 2), dtype=np.uint8)
            g.bot_moves("floodfill", 1, out)
            a[:, 1] = out
            g.step(a, running)
        w, sc, al, end = g.winner(), g.scores(), g.alive(), g.end_reason()
        assert set(np.unique(end)) <= {1, 2, 3, 4} and (g.rounds() <= 100).all()
        by_score = np.where(sc[:, 0] == sc[:, 1], 2, np.where(sc[:, 0] > sc[:, 1], 0, 1))
        assert (w[end == 4] == by_score[end == 4]).all() and (w[end == 2] == by_score[end == 2]).all()
        assert (w[end == 3] == np.where(al[end == 3, 0], 0, 1)).all()
        return w.tolist(), sc.tolist(), g.rounds().tolist()

    assert play(7) == play(7)
    assert play(7) != play(8)
