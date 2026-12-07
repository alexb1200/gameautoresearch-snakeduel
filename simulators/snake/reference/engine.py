"""Two-snake game engine following the SnakeBench rules text.

Rules implemented (from SnakeBench's LLMPlayer prompt):
- All snakes move simultaneously, one cell per turn.
- Eating an apple grows the snake by 1 (old tail stays) and scores 1.
- Off-board moves kill.
- Body collisions are checked against the proposed bodies after movement,
  so a vacating tail cell is safe unless its owner just ate.
- Two heads entering the same cell kill both.
- Game ends when a snake reaches the apple target, when at most one snake is
  alive, or at max rounds. Ties on apples are draws.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

Coord = tuple[int, int]

DIRECTIONS: dict[str, Coord] = {
    "UP": (0, 1),
    "DOWN": (0, -1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


@dataclass
class Snake:
    """One snake. body[0] is the head, body[-1] is the tail."""

    sid: int
    body: list[Coord]
    alive: bool = True
    score: int = 0
    death_reason: str | None = None


@dataclass
class GameConfig:
    """Board and termination parameters."""

    width: int = 10
    height: int = 10
    num_apples: int = 5
    apple_target: int = 50
    max_rounds: int = 100
    seed: int = 0


@dataclass
class Game:
    """Mutable game state plus the step function."""

    cfg: GameConfig
    snakes: list[Snake] = field(default_factory=list)
    apples: list[Coord] = field(default_factory=list)
    round: int = 0
    over: bool = False
    winner: int | None = None  # None with over=True means draw
    end_reason: str | None = None
    history: list[dict[int, str]] = field(default_factory=list)
    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.cfg.seed)
        if not self.snakes:
            cells = self._free_cells()
            starts = self.rng.sample(cells, 2)
            self.snakes = [Snake(0, [starts[0]]), Snake(1, [starts[1]])]
        while len(self.apples) < self.cfg.num_apples:
            self._spawn_apple()

    def _occupied(self) -> set[Coord]:
        occ: set[Coord] = set()
        for s in self.snakes:
            if s.alive:
                occ.update(s.body)
        return occ

    def _free_cells(self) -> list[Coord]:
        occ = self._occupied() if self.snakes else set()
        apples = set(self.apples)
        return [
            (x, y)
            for x in range(self.cfg.width)
            for y in range(self.cfg.height)
            if (x, y) not in occ and (x, y) not in apples
        ]

    def _spawn_apple(self) -> None:
        cells = self._free_cells()
        if cells:
            self.apples.append(self.rng.choice(cells))

    def in_bounds(self, c: Coord) -> bool:
        return 0 <= c[0] < self.cfg.width and 0 <= c[1] < self.cfg.height

    def step(self, moves: dict[int, str]) -> None:
        """Apply one simultaneous round of moves. Unknown moves raise."""
        if self.over:
            raise RuntimeError("step called on finished game")
        alive = [s for s in self.snakes if s.alive]
        for s in alive:
            if moves.get(s.sid) not in DIRECTIONS:
                raise ValueError(f"snake {s.sid} gave invalid move {moves.get(s.sid)!r}")
        self.history.append({s.sid: moves[s.sid] for s in alive})

        apples = set(self.apples)
        new_bodies: dict[int, list[Coord]] = {}
        ate: dict[int, bool] = {}
        for s in alive:
            dx, dy = DIRECTIONS[moves[s.sid]]
            head = (s.body[0][0] + dx, s.body[0][1] + dy)
            ate[s.sid] = head in apples
            body = [head] + (s.body if ate[s.sid] else s.body[:-1])
            new_bodies[s.sid] = body

        dead: dict[int, str] = {}
        for s in alive:
            head = new_bodies[s.sid][0]
            if not self.in_bounds(head):
                dead[s.sid] = "wall"
                continue
            for o in alive:
                segs = new_bodies[o.sid]
                if o.sid == s.sid:
                    if head in segs[1:]:
                        dead[s.sid] = "self"
                elif head == segs[0]:
                    dead[s.sid] = "head_on"
                elif head in segs[1:]:
                    dead[s.sid] = "body"

        for s in alive:
            s.body = new_bodies[s.sid]
            if s.sid in dead:
                s.alive = False
                s.death_reason = dead[s.sid]
            elif ate[s.sid]:
                s.score += 1
                self.apples.remove(s.body[0])
        self.round += 1
        while len(self.apples) < self.cfg.num_apples and self._free_cells():
            self._spawn_apple()
        self._check_end()

    def _check_end(self) -> None:
        a, b = self.snakes
        if any(s.score >= self.cfg.apple_target for s in self.snakes):
            self._finish_by_score("apple_target")
        elif not a.alive and not b.alive:
            self._finish_by_score("both_dead")
        elif not a.alive or not b.alive:
            self.over = True
            self.winner = a.sid if a.alive else b.sid
            self.end_reason = "opponent_dead"
        elif self.round >= self.cfg.max_rounds:
            self._finish_by_score("max_rounds")

    def _finish_by_score(self, reason: str) -> None:
        a, b = self.snakes
        self.over = True
        self.end_reason = reason
        self.winner = None if a.score == b.score else (a.sid if a.score > b.score else b.sid)

    def state_for(self, sid: int) -> dict:
        """JSON-serializable view of the game from snake sid's side."""
        me = self.snakes[sid]
        op = self.snakes[1 - sid]
        return {
            "width": self.cfg.width,
            "height": self.cfg.height,
            "turn": self.round,
            "max_turns": self.cfg.max_rounds,
            "apple_target": self.cfg.apple_target,
            "apples": [list(c) for c in self.apples],
            "you": {"id": me.sid, "body": [list(c) for c in me.body], "alive": me.alive, "score": me.score},
            "opponent": {"id": op.sid, "body": [list(c) for c in op.body], "alive": op.alive, "score": op.score},
            "move_history": [{"you": h.get(sid), "opponent": h.get(1 - sid)} for h in self.history],
        }

    def render(self) -> str:
        """ASCII board, row y=height-1 at top."""
        grid = [["." for _ in range(self.cfg.width)] for _ in range(self.cfg.height)]
        for x, y in self.apples:
            grid[y][x] = "A"
        for s in self.snakes:
            if not s.alive:
                continue
            for i, (x, y) in enumerate(s.body):
                if self.in_bounds((x, y)):
                    grid[y][x] = str(s.sid) if i else ("H" if s.sid == 0 else "h")
        return "\n".join("".join(row) for row in reversed(grid))
