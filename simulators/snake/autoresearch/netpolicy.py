"""Harness-owned `policy.py` for a trained Snake network in the tournament sandbox.

The arena copies this file to `policy.py` in a game folder beside the sealed package:

    policy.py          this file
    observe.py         the frozen observation (simulators/snake/observe.py)
    source/policy.py   the researcher's training/policy.py as sealed with the run
    model.json, weights.pt

The sandbox runner imports it (that import is the 60-second load), then calls `move(state)` once per
round. One Torch thread, seeded once. Any failure inside `move` is an exception the arena turns into a
fault; the researcher's code never sees the tournament state dict, only the frozen observation arrays.
"""
import importlib.util
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.manual_seed(0)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'source'))

from observe import MOVES, observe  # noqa: E402

_spec = importlib.util.spec_from_file_location('entrant_policy', HERE / 'source' / 'policy.py')
entrant = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(entrant)

model = entrant.create(json.loads((HERE / 'model.json').read_text()))
if not isinstance(model, torch.nn.Module):
    raise TypeError('create() must return a torch.nn.Module')
weights = torch.load(HERE / 'weights.pt', map_location='cpu', weights_only=True)
model.load_state_dict(weights, strict=True)
model.eval()


def move(state, ctx=None):
    board, scalars, safe = observe(state)
    with torch.inference_mode():
        answer = list(entrant.act(model, board[None], scalars[None], safe[None]))
    if len(answer) != 1:
        raise ValueError(f'act returned {len(answer)} moves for 1 position')
    choice = answer[0]
    if isinstance(choice, bool) or int(choice) != choice or not 0 <= int(choice) < 4:
        raise ValueError(f'act returned {choice!r}, not a move 0..3')
    return MOVES[int(choice)]
