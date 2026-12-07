"""The frozen observation, computed from one policy's state dict (the dict snakeduel's runner sends).

This is what a policy sees at evaluation. It equals `SnakeGames.observe` for the same position and seat
(tests/test_engine.py checks that), so a network trained on the batched engine sees the same arrays here.

board   uint8 (3, 10, 10), indexed [channel, y, x]:
        0 own body, 1 opponent body: each cell holds its turns to vacate counted from the tail
          (tail 1, ..., head = length), so the head is the cell holding the largest value;
        2 apples (1).
scalars int16 (3,): round, own score, opponent score.
safe    bool (4,), UP DOWN LEFT RIGHT: the move stays on the board and avoids every cell certainly occupied
        next round (own body but the tail; the whole opponent body while it is alive). Head-on collisions
        and the own tail when eating are not considered.
"""

from __future__ import annotations

import numpy as np

MOVES = ("UP", "DOWN", "LEFT", "RIGHT")
DELTA = ((0, 1), (0, -1), (-1, 0), (1, 0))
CHANNELS, SCALARS = 3, 3


def observe(state: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, h = state["width"], state["height"]
    if (w, h) != (10, 10):
        raise ValueError(f"board is {w}x{h}; this mode is 10x10")
    board = np.zeros((CHANNELS, h, w), dtype=np.uint8)
    me, op = state["you"]["body"], state["opponent"]["body"]
    for ch, body in ((0, me), (1, op)):
        n = len(body)
        for i in range(n):  # head first, so where segments overlap (only after a death) the tail side wins
            x, y = body[i]
            if 0 <= x < w and 0 <= y < h:
                board[ch, y, x] = n - i
    for x, y in state["apples"]:
        board[2, y, x] = 1
    scalars = np.array([state["turn"], state["you"]["score"], state["opponent"]["score"]], dtype=np.int16)
    blocked = {tuple(c) for c in me[:-1]}
    if state["opponent"]["alive"]:
        blocked |= {tuple(c) for c in op}
    hx, hy = me[0]
    safe = np.array([0 <= hx + dx < w and 0 <= hy + dy < h and (hx + dx, hy + dy) not in blocked
                     for dx, dy in DELTA], dtype=bool)
    return board, scalars, safe
