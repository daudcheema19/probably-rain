"""Radar chances at the three stations, for every moment of the held-back learning days and the 2025 test days.

CUDA_VISIBLE_DEVICES= .venv-gpu/bin/python -m probably_rain.replay 0 3   # part 0 of 3; run the parts side by side
"""

import json
import sys

import numpy as np
import torch

from .download import DATA
from .learn import N_CHECK, UNKNOWN, WET, Net, city_chances, ready
from .nowcast import CITY, PAST
from .places import PLACES
from .radar import DAYS_FILE, square

POINTS = DATA / "points"

if __name__ == "__main__":
    part, of = int(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(3)
    saved = torch.load(DATA / "nowcast.pt", map_location="cpu")
    net = Net()
    net.load_state_dict(saved["net"])
    days = json.loads(DAYS_FILE.read_text())
    at = [square(p.lat, p.lon) for p in PLACES]
    POINTS.mkdir(exist_ok=True)
    for day in (days["train"][::N_CHECK] + days["test"])[part::of]:
        pics, flow = ready(day)
        p, _ = city_chances(net, pics, flow, saved["usual"].float())
        f = pics.numpy()
        then = np.stack([[f[t + PAST - 1:t + PAST + 12, r, c] for r, c in at] for t in range(len(p))])  # now, then every ten minutes
        np.savez(POINTS / f"{day}.npz", p=np.stack([p[:, :, r - CITY[0].start, c - CITY[1].start] for r, c in at], 1),
                 then=np.where(then == UNKNOWN, 2, then >= WET).astype(np.uint8))
