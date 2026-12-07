"""Editable policy. `create(config)` and `act(policy, board, scalars, safe)` are the evaluation API.

Inputs are the frozen observation (simulator/observe.py, the same arrays the batched engine writes):
board uint8 (n, 3, 10, 10) [own body, opponent body, apples], body cells holding their turns to vacate
(tail 1 ... head = length); scalars int16 (n, 3) [round, own score, opponent score]; safe bool (n, 4).
Moves are 0 UP, 1 DOWN, 2 LEFT, 3 RIGHT.
"""
import torch
from torch import nn
import torch.nn.functional as F

PLANES = 9
VACATE_SCALE = 16.0


def encode(board, scalars):
    """Float planes (n, 9, 10, 10) from the frozen observation."""
    board = board.float()
    own, opp, apples = board[:, 0], board[:, 1], board[:, 2]
    own_len = own.amax((1, 2), keepdim=True)
    opp_len = opp.amax((1, 2), keepdim=True)
    ones = torch.ones_like(own)
    planes = [own > 0, (own == own_len) & (own > 0), own / VACATE_SCALE,
              opp > 0, (opp == opp_len) & (opp > 0), opp / VACATE_SCALE,
              apples,
              ones * (scalars[:, 0].float() / 100.0)[:, None, None],
              ones * ((own_len - opp_len) / 10.0)]
    return torch.stack([p.float() for p in planes], 1)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = nn.Conv2d(width, width, 3, padding=1)
        self.b = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x):
        return F.relu(x + self.b(F.relu(self.a(x))))


class Net(nn.Module):
    def __init__(self, width=32, depth=2, hidden=128):
        super().__init__()
        self.stem = nn.Conv2d(PLANES, width, 3, padding=1)
        self.blocks = nn.Sequential(*[Block(width) for _ in range(depth)])
        self.fc = nn.Linear(width * 100, hidden)
        self.policy = nn.Linear(hidden, 4)
        self.value = nn.Linear(hidden, 1)

    def forward(self, board, scalars):
        """(move logits (n, 4), value in [-1, 1] (n,)) from the mover's side."""
        h = self.blocks(F.relu(self.stem(encode(board, scalars))))
        h = F.relu(self.fc(h.flatten(1)))
        return self.policy(h), torch.tanh(self.value(h)).squeeze(1)


def create(config):
    """The network for `model.json`. Runs two forward passes so the first timed move is not a cold start."""
    net = Net(config.get('width', 32), config.get('depth', 2), config.get('hidden', 128))
    with torch.no_grad():
        for _ in range(2):
            net(torch.zeros((1, 3, 10, 10), dtype=torch.uint8), torch.zeros((1, 3), dtype=torch.int16))
    return net


def masked(logits, safe):
    """Unsafe moves get -inf while the position has at least one safe move."""
    keep = safe | ~safe.any(1, keepdim=True)
    return logits.masked_fill(~keep, float('-inf'))


def act(policy, board, scalars, safe):
    """One move (0..3) per position. Greedy: the most likely move."""
    board, scalars, safe = torch.as_tensor(board), torch.as_tensor(scalars), torch.as_tensor(safe)
    with torch.no_grad():
        logits, _ = policy(board, scalars)
    return masked(logits, safe).argmax(1).tolist()
