"""A small network that predicts rain over Vancouver, tested against the simple methods in nowcast.py.

It sees the last four radar images, the clouds slid forward to each time, and how often it rained at each square on the
learning days, and gives the chance of rain at every square 10 to 120 minutes ahead.

gpu train 25 rain -- .venv-gpu/bin/python -m probably_rain.learn 12     # minutes of training; runs on a CPU too, slowly
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .download import DATA
from .nowcast import CITY, LEADS, PAST, RAINING, as_picture, load_day, motion, nearby, slide
from .radar import DAYS_FILE, STEP

N_CHECK = 3  # learning days held back to decide when to stop
CROP = 192
BATCH = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PAD = 64  # surroundings shown around the city when testing


READY = DATA / "prepared"  # on disk, so a training job only ever holds one day in memory


def ready(day):
    return tuple(np.load(READY / f"{day}-{k}.npy", mmap_mode="r") for k in "xy")


def prepare(day):
    """Every usable moment of a day: inputs as bytes, and whether it rained at each lead (2 = unknown)."""
    if (READY / f"{day}-y.npy").exists():
        return
    cv2.setNumThreads(1)
    rain = load_day(day)
    pics = np.stack([as_picture(r) for r in rain])
    x, y = [], []
    for t in range(PAST - 1, len(rain) - max(LEADS) // STEP):
        flow = motion(rain[t - PAST + 1:t + 1])
        x.append(np.concatenate([pics[t - PAST + 1:t + 1], np.stack([as_picture(slide(rain[t], flow, k // STEP)) for k in LEADS])]))
        then = np.stack([rain[t + k // STEP] for k in LEADS])
        y.append(np.where(np.isnan(then), 2, then >= RAINING).astype(np.uint8))
    READY.mkdir(parents=True, exist_ok=True)
    for k, v in (("x", x), ("y", y)):  # y last: its presence means the day is done
        tmp = READY / f"{day}-{k}.{os.getpid()}.npy"
        np.save(tmp, np.stack(v))
        tmp.rename(READY / f"{day}-{k}.npy")


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.GELU(), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.GELU())

    def forward(self, x):
        return self.net(x)


class Net(nn.Module):
    """A small U-Net: looks at the picture at four scales, up to about 100 km across."""

    def __init__(self, c=32, inputs=PAST + len(LEADS) + 1):
        super().__init__()
        self.down = nn.ModuleList([Block(inputs, c), Block(c, 2 * c), Block(2 * c, 3 * c), Block(3 * c, 4 * c)])
        self.up = nn.ModuleList([Block(7 * c, 3 * c), Block(5 * c, 2 * c), Block(3 * c, c)])
        self.out = nn.Conv2d(c, len(LEADS), 1)

    def forward(self, x):
        skips = []
        for i, b in enumerate(self.down):
            x = b(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        for b, s in zip(self.up, reversed(skips[:-1])):
            x = b(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear"), s], 1))
        return self.out(x)


def loss_of(logits, y):
    return (F.binary_cross_entropy_with_logits(logits, (y == 1).float(), reduction="none") * (y < 2)).sum() / (y < 2).sum().clamp(min=1)


def city_box():
    """The city with its surroundings, sized for three halvings."""
    r0, c0 = CITY[0].start - PAD, CITY[1].start - PAD
    h, w = (-(-(s.stop - s.start + 2 * PAD) // 8) * 8 for s in CITY)
    return slice(r0, r0 + h), slice(c0, c0 + w), (slice(PAD, PAD + CITY[0].stop - CITY[0].start), slice(PAD, PAD + CITY[1].stop - CITY[1].start))


@torch.no_grad()
def city_chances(net, x, usual):
    rows, cols, inner = city_box()
    net.eval()
    out = []
    for i in range(0, len(x), 16):
        b = torch.from_numpy(np.array(x[i:i + 16, :, rows, cols])).to(DEVICE).float() / 255
        b = torch.cat([b, usual[None, None, rows, cols].expand(len(b), 1, -1, -1)], 1)
        out.append(torch.sigmoid(net(b))[:, :, inner[0], inner[1]].float().cpu().numpy())
    net.train()
    return np.concatenate(out)


def tally(p, y):
    """Brier score per lead, over squares that have a measurement."""
    ok = y < 2
    return (((p - (y == 1)) ** 2) * ok).sum((0, 2, 3)) / ok.sum((0, 2, 3))


def main(minutes=12.0):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    torch.backends.cudnn.benchmark = True
    days = json.loads(DAYS_FILE.read_text())
    learn, check = days["train"][:-N_CHECK], days["train"][-N_CHECK:]
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(prepare, days["train"] + days["test"]))
        base = dict(zip(days["test"], pool.map(simple, days["test"])))
    # How often it rained at each square, smoothed: mountains wring out more rain. From the learning days only.
    often = np.mean([(ready(d)[1][:, 0] == 1).mean(0) for d in learn], axis=0).astype(np.float32)
    usual = torch.from_numpy(cv2.GaussianBlur(often, (0, 0), 6) / often.mean()).to(DEVICE) / 4
    shapes = [[a.shape for a in ready(d)] for d in learn]
    xs, ys = (torch.empty((sum(a[k][0] for a in shapes), *shapes[0][k][1:]), dtype=torch.uint8, device=DEVICE) for k in (0, 1))
    at = 0
    for d in learn:
        x, y = ready(d)
        xs[at:at + len(x)], ys[at:at + len(y)] = torch.from_numpy(np.array(x)).to(DEVICE), torch.from_numpy(np.array(y)).to(DEVICE)
        at += len(x)
    held = {d: tuple(np.array(a[::4]) for a in ready(d)) for d in check}
    net = Net().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    print("moments", len(xs), "weights", sum(p.numel() for p in net.parameters()), flush=True)
    t0, step, best, state, seen = time.time(), 0, 9.0, None, []
    while (gone := (time.time() - t0) / 60) < minutes:
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1, step / 100) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, gone / minutes))))
        bx, by = [], []
        for i in rng.integers(0, len(xs), BATCH):
            if rng.random() < 0.6:  # around the city
                r, c = CITY[0].start - rng.integers(0, CROP - 60), CITY[1].start - rng.integers(0, CROP - 90)
            else:
                r, c = rng.integers(0, xs.shape[2] - CROP), rng.integers(0, xs.shape[3] - CROP)
            box = (slice(r, r + CROP), slice(c, c + CROP))
            bx.append(torch.cat([xs[int(i)][:, *box].float() / 255, usual[None, *box]]))
            by.append(ys[int(i)][:, *box])
        with torch.autocast(DEVICE, torch.bfloat16):
            logits = net(torch.stack(bx))
        loss = loss_of(logits.float(), torch.stack(by))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 150 == 0:
            score = float(np.mean([tally(city_chances(net, x, usual), y[:, :, *CITY]) for x, y in held.values()]))
            seen.append([step, round(score, 5)])
            print(f"{gone:.1f} min, step {step}, loss {loss.item():.3f}, held-back days {score:.5f}", flush=True)
            if score < best:
                best, state = score, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    torch.save({"net": {k: v.cpu() for k, v in state.items()}, "usual": usual.cpu()}, "data/nowcast.pt")
    evaluate(net, usual, days, seen, base)


def simple(day):
    """Brier score per lead of the simple methods, with the blur chosen on the learning days."""
    cv2.setNumThreads(1)
    fit = json.loads(Path("results/nowcast_simple.json").read_text())["spread"]
    rain, y = load_day(day), ready(day)[1][:, :, *CITY]
    p = {m: np.zeros(y.shape, np.float32) for m in fit}
    for i, t in enumerate(range(PAST - 1, len(rain) - max(LEADS) // STEP)):
        flow = motion(rain[t - PAST + 1:t + 1])
        for j, k in enumerate(LEADS):
            p["stay"][i, j] = nearby(np.nan_to_num(rain[t]), fit["stay"][j])[CITY]
            p["slide"][i, j] = nearby(slide(rain[t], flow, k // STEP), fit["slide"][j])[CITY]
    return {m: tally(q, y) for m, q in p.items()}


def evaluate(net, usual, days, seen, base):
    per_day = {}
    for d in days["test"]:
        x, y = ready(d)
        y = y[:, :, *CITY]
        row = {"ours": tally(city_chances(net, x, usual), y), **base[d]}
        per_day[d] = {k: v.round(5).tolist() for k, v in row.items()} | {"rained": round(float((y == 1).mean()), 3)}
    mean = {k: np.mean([v[k] for v in per_day.values()], 0).round(5).tolist() for k in ("ours", "stay", "slide")}
    out = {"leads": LEADS, "brier": mean, "days": per_day, "held_back": seen}
    Path("results/nowcast_learned.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"leads": LEADS, "brier": mean}))
    for d, v in per_day.items():
        print(d, "rained", v["rained"], "average over leads", {k: round(float(np.mean(v[k])), 4) for k in ("ours", "stay", "slide")})


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 12.0)
