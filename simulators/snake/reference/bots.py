"""Hand-written baseline policies.

These serve two jobs: the $0 saturation test (does a simple search bot already
win every game on a given board size?) and the practice opponent the agents
test their code against during setup.

Each bot takes the same state dict that sandboxed policies receive.
"""

from __future__ import annotations

import random
from collections import deque

DIRS: dict[str, tuple[int, int]] = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}


def _blocked(state: dict, ate_risk: bool = True) -> set[tuple[int, int]]:
    """Cells unsafe to enter next turn.

    My own tail vacates unless I eat. The opponent's tail is treated as staying,
    since the opponent may eat (the SnakeBench prompt gives the same advice).
    """
    me = [tuple(c) for c in state["you"]["body"]]
    op = [tuple(c) for c in state["opponent"]["body"]] if state["opponent"]["alive"] else []
    blocked = set(me[:-1]) | set(op)
    if not ate_risk:
        blocked |= {me[-1]}
    return blocked


def _neighbors(c: tuple[int, int], w: int, h: int) -> list[tuple[str, tuple[int, int]]]:
    out = []
    for d, (dx, dy) in DIRS.items():
        n = (c[0] + dx, c[1] + dy)
        if 0 <= n[0] < w and 0 <= n[1] < h:
            out.append((d, n))
    return out


def _flood(start: tuple[int, int], blocked: set[tuple[int, int]], w: int, h: int, cap: int) -> int:
    seen = {start}
    q = deque([start])
    while q and len(seen) < cap:
        c = q.popleft()
        for _, n in _neighbors(c, w, h):
            if n not in seen and n not in blocked:
                seen.add(n)
                q.append(n)
    return len(seen)


def _bfs_dist(start: tuple[int, int], targets: set[tuple[int, int]], blocked: set[tuple[int, int]], w: int, h: int) -> int:
    if start in targets:
        return 0
    seen = {start}
    q = deque([(start, 0)])
    while q:
        c, d = q.popleft()
        for _, n in _neighbors(c, w, h):
            if n in seen or n in blocked:
                continue
            if n in targets:
                return d + 1
            seen.add(n)
            q.append((n, d + 1))
    return 10**6


def random_safe(state: dict, rng: random.Random | None = None) -> str:
    """Pick uniformly among moves that do not die immediately."""
    rng = rng or random.Random()
    w, h = state["width"], state["height"]
    head = tuple(state["you"]["body"][0])
    blocked = _blocked(state)
    safe = [d for d, n in _neighbors(head, w, h) if n not in blocked]
    return rng.choice(safe) if safe else "UP"


def floodfill(state: dict) -> str:
    """Greedy apple chaser with a flood-fill space check and head-on avoidance.

    Score per move: reachable area must be at least the snake's length
    (otherwise heavy penalty), then shortest path to an apple, with cells next
    to the opponent's head penalized when the opponent is not shorter.
    """
    w, h = state["width"], state["height"]
    me = [tuple(c) for c in state["you"]["body"]]
    head = me[0]
    blocked = _blocked(state)
    apples = {tuple(a) for a in state["apples"]}
    op_alive = state["opponent"]["alive"]
    op_body = [tuple(c) for c in state["opponent"]["body"]]
    op_next: set[tuple[int, int]] = set()
    if op_alive:
        op_next = {n for _, n in _neighbors(op_body[0], w, h)}

    best: tuple[float, str] | None = None
    for d, n in _neighbors(head, w, h):
        if n in blocked:
            continue
        nb = blocked | {head}
        area = _flood(n, nb, w, h, cap=len(me) + 2)
        score = 0.0
        if area < len(me) + 1:
            score -= 1000 - area
        if n in op_next and len(op_body) >= len(me):
            score -= 500
        dist = _bfs_dist(n, apples, nb, w, h)
        score -= dist
        if best is None or score > best[0]:
            best = (score, d)
    return best[1] if best else "UP"


BOTS = {"floodfill": floodfill, "random_safe": random_safe}
