"""A small network that predicts rain over Vancouver, tested against the simple methods in nowcast.py.

It sees the last four radar images, the clouds slid forward to each time, and how often it rained at each square on the
learning days, and gives the chance of rain at every square 10 to 120 minutes ahead.

gpu train 60 rain -- scripts/train_rain.sh     # or: python -m probably_rain.learn 30, the minutes of training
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

N_CHECK = 20  # every 20th learning day is held back to decide when to stop
CHECK_EVERY = 300
SIMPLE = DATA / "simple_by_day.json"
CROP = 192
BATCH = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PAD = 64  # surroundings shown around the city when testing


READY = DATA / "ready"  # one byte per square, so 300 days fit on the GPU
UNKNOWN = 255
WET = int(as_picture(np.float32(RAINING)))  # squares at this level or above count as raining
FUTURE = max(LEADS) // STEP


def pack(rain):
    """as_picture, but exact about raining or not, and with squares that have no measurement marked."""
    level = np.minimum(as_picture(rain), UNKNOWN - 1)
    level = np.where(np.nan_to_num(rain) >= RAINING, np.maximum(level, WET), np.minimum(level, WET - 1))
    return np.where(np.isnan(rain), UNKNOWN, level).astype(np.uint8)


def prepare(day):
    """Packed images, how the rain moves at each usable moment, and (test days) the scores of the simple methods."""
    if (READY / f"{day}.npz").exists():
        return
    cv2.setNumThreads(1)
    rain = load_day(day)
    flow = np.stack([motion(rain[t - PAST + 1:t + 1])[::8, ::8] for t in range(PAST - 1, len(rain) - FUTURE)])
    READY.mkdir(parents=True, exist_ok=True)
    tmp = READY / f"{day}.{os.getpid()}.npz"
    np.savez(tmp, pics=np.stack([pack(r) for r in rain]), flow=flow.astype(np.float32))
    tmp.rename(READY / f"{day}.npz")


def ready(day):
    with np.load(READY / f"{day}.npz") as z:
        return torch.from_numpy(z["pics"]), torch.from_numpy(z["flow"])


def slid(now, flow, rows, cols):
    """nowcast.slide on the GPU, for a batch: every lead, only for the wanted squares. now is a packed image."""
    h, w = now.shape[-2:]
    known = torch.where(now == UNKNOWN, 0, now).float() / 255
    mm = torch.expm1(known * np.log1p(100)) / 5
    y, x = torch.meshgrid(rows.float(), cols.float(), indexing="ij") if rows.dim() == 1 else (None, None)
    if y is None:  # a different box for each item
        y, x = rows.float()[:, :, None].expand(-1, -1, cols.shape[1]), cols.float()[:, None].expand(-1, rows.shape[1], -1)
    else:
        y, x = y.expand(len(now), -1, -1), x.expand(len(now), -1, -1)
    fh, fw = flow.shape[1:3]
    flow = flow.permute(0, 3, 1, 2)
    at = lambda f, px, py, sx, sy: F.grid_sample(f, torch.stack([px / sx * 2 - 1, py / sy * 2 - 1], -1), padding_mode="border", align_corners=True)  # noqa: E731
    out = []
    for step in range(1, FUTURE + 1):
        d = at(flow, x, y, 8 * (fw - 1), 8 * (fh - 1))
        x, y = x - d[:, 0], y - d[:, 1]
        if step * STEP in LEADS:
            rain = at(mm[:, None], x, y, w - 1, h - 1)[:, 0]
            out.append((torch.log1p(rain * 5) / np.log1p(100)).clamp(0, 1))
    return torch.stack(out, 1)


def view(pics, flow, rows, cols, usual):
    """What the network sees and what happened next. pics: past and future images, whole; rows and cols: the squares wanted."""
    pics, flow = pics.to(DEVICE), flow.to(DEVICE)
    each = torch.arange(len(pics), device=DEVICE)[:, None, None]
    r, c = (rows, cols) if rows.dim() == 2 else (rows.expand(len(pics), -1), cols.expand(len(pics), -1))
    box = pics.permute(0, 2, 3, 1)[each, r[:, :, None], c[:, None]].permute(0, 3, 1, 2)
    past = torch.where(box[:, :PAST] == UNKNOWN, 0, box[:, :PAST]).float() / 255
    # Unknown squares were previously turned into 0, the same as dry. The mask channel keeps
    # "no measurement" distinct from "dry" so the network can learn to distrust those squares.
    missing = (box[:, :PAST] == UNKNOWN).float()
    then = box[:, [PAST - 1 + k // STEP for k in LEADS]]
    y = torch.where(then == UNKNOWN, 2, (then >= WET).to(torch.uint8))
    return torch.cat([past, missing, slid(pics[:, PAST - 1], flow, rows, cols), usual[r[:, :, None], c[:, None]][:, None]], 1), y


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.GELU(), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.GELU())

    def forward(self, x):
        return self.net(x)


class Net(nn.Module):
    """A small U-Net: looks at the picture at four scales, up to about 100 km across."""

    def __init__(self, c=32, inputs=2 * PAST + len(LEADS) + 1):  # past images, their missingness mask, slid leads, usual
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


POS_WEIGHT = 2.0  # raining squares are a minority; unweighted BCE is dominated by dry squares


def loss_of(logits, y, pos_weight=POS_WEIGHT):
    target = (y == 1).float()
    weight = torch.where(target == 1, torch.full_like(target, pos_weight), torch.ones_like(target))
    valid = (y < 2).float()
    return (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight * valid).sum() / (weight * valid).sum().clamp(min=1)


def city_box():
    """The city with its surroundings, sized for three halvings."""
    r0, c0 = CITY[0].start - PAD, CITY[1].start - PAD
    h, w = (-(-(s.stop - s.start + 2 * PAD) // 8) * 8 for s in CITY)
    return slice(r0, r0 + h), slice(c0, c0 + w), (slice(PAD, PAD + CITY[0].stop - CITY[0].start), slice(PAD, PAD + CITY[1].stop - CITY[1].start))


@torch.no_grad()
def city_chances(net, pics, flow, usual, every=1):
    """Chances and what happened, for the city, at each moment of a day."""
    rows, cols, inner = city_box()
    rows, cols = (torch.arange(q.start, q.stop, device=DEVICE) for q in (rows, cols))
    net.eval()
    p, y = [], []
    ts = range(0, len(flow), every)
    for i in range(0, len(ts), 16):
        some = ts[i:i + 16]
        a, b = view(torch.stack([pics[t:t + PAST + FUTURE] for t in some]), flow[list(some)], rows, cols, usual)
        p.append(torch.sigmoid(net(a))[:, :, inner[0], inner[1]].float().cpu().numpy())
        y.append(b[:, :, inner[0], inner[1]].cpu().numpy())
    net.train()
    return np.concatenate(p), np.concatenate(y)


def tally(p, y):
    """Brier score per lead, over squares that have a measurement."""
    ok = y < 2
    return (((p - (y == 1)) ** 2) * ok).sum((0, 2, 3)) / ok.sum((0, 2, 3))


def get_ready():
    """The slow part that needs no GPU. Days that failed to download are left out."""
    days = {k: [d for d in v if (DATA / "radar" / f"{d}.npz").exists()] for k, v in json.loads(DAYS_FILE.read_text()).items()}
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(prepare, days["train"] + days["test"]))
        old = json.loads(SIMPLE.read_text()) if SIMPLE.exists() else {}
        new = [d for d in days["test"] if d not in old]
        SIMPLE.write_text(json.dumps(old | dict(zip(new, pool.map(simple, new)))))
    print("ready:", len(days["train"]), "learning days,", len(days["test"]), "test days", flush=True)
    return days


def main(minutes=12.0):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    torch.backends.cudnn.benchmark = True
    days = get_ready()
    learn, check = days["train"][::N_CHECK], []
    check, learn = learn, [d for d in days["train"] if d not in learn]
    parts = [ready(d) for d in learn[:1]]
    size = len(learn) * parts[0][0].numel()
    room = torch.cuda.mem_get_info()[0] if DEVICE == "cuda" else 0
    home = DEVICE if room > size + 4.5e9 else "cpu"  # otherwise the images stay on disk
    shape = (len(learn), *parts[0][0].shape)
    pics = torch.empty(shape, dtype=torch.uint8, device=home) if home != "cpu" else torch.from_numpy(np.memmap(READY / "all.bin", np.uint8, "w+", shape=shape))
    flows = torch.empty((len(learn), *parts[0][1].shape), device=DEVICE)
    often = 0
    for i, d in enumerate(learn):
        a, b = ready(d)
        pics[i], flows[i] = a, b
        often = often + ((a >= WET) & (a < UNKNOWN)).float().mean(0) / len(learn)
    # How often it rained at each square, smoothed: mountains wring out more rain. From the learning days only.
    often = often.numpy()
    usual = torch.from_numpy(cv2.GaussianBlur(often, (0, 0), 6) / often.mean()).to(DEVICE) / 4
    held = [ready(d) for d in check]
    print(f"{len(learn)} days to learn, {len(check)} held back, {size / 1e9:.1f} GB on {home}", flush=True)
    net = Net().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    print("moments", flows.shape[0] * flows.shape[1], "weights", sum(p.numel() for p in net.parameters()), flush=True)
    t0, step, best, state, seen = time.time(), 0, 9.0, None, []
    while (gone := (time.time() - t0) / 60) < minutes:
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1, step / 100) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, gone / minutes))))
        day, t = rng.integers(0, len(learn), BATCH), rng.integers(0, flows.shape[1], BATCH)
        city = rng.random(BATCH) < 0.6  # mostly around the city
        h, w = usual.shape
        rows = np.where(city, CITY[0].start - rng.integers(0, CROP - 60, BATCH), rng.integers(0, h - CROP, BATCH))
        cols = np.where(city, CITY[1].start - rng.integers(0, CROP - 90, BATCH), rng.integers(0, w - CROP, BATCH))
        rows, cols = (torch.from_numpy(v[:, None] + np.arange(CROP)).to(DEVICE) for v in (rows, cols))
        x, y = view(torch.stack([pics[d, k:k + PAST + FUTURE] for d, k in zip(day, t)]), flows[day, t], rows, cols, usual)
        with torch.autocast(DEVICE, torch.bfloat16):
            logits = net(x)
        loss = loss_of(logits.float(), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        if step % CHECK_EVERY == 0:
            score = float(np.mean([tally(*city_chances(net, *day, usual, every=12)) for day in held]))
            seen.append([step, round(score, 5)])
            print(f"{gone:.1f} min, step {step}, loss {loss.item():.3f}, held-back days {score:.5f}", flush=True)
            if score < best:
                best, state = score, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    trial = "-practice" if minutes < 2 else ""
    torch.save({"net": {k: v.cpu() for k, v in state.items()}, "usual": usual.cpu()}, DATA / f"nowcast{trial}.pt")
    evaluate(net, usual, days, seen, DATA / "practice.json" if trial else Path("results/nowcast_learned.json"))


def simple(day):
    """Brier score per lead of the simple methods, with the blur chosen on the learning days."""
    cv2.setNumThreads(1)
    fit = json.loads(Path("results/nowcast_simple.json").read_text())["spread"]
    rain = load_day(day)
    then = np.stack([[rain[t + k // STEP][CITY] for k in LEADS] for t in range(PAST - 1, len(rain) - FUTURE)])
    y = np.where(np.isnan(then), 2, then >= RAINING).astype(np.uint8)
    p = {m: np.zeros(y.shape, np.float32) for m in fit}
    for i, t in enumerate(range(PAST - 1, len(rain) - max(LEADS) // STEP)):
        flow = motion(rain[t - PAST + 1:t + 1])
        for j, k in enumerate(LEADS):
            p["stay"][i, j] = nearby(np.nan_to_num(rain[t]), fit["stay"][j])[CITY]
            p["slide"][i, j] = nearby(slide(rain[t], flow, k // STEP), fit["slide"][j])[CITY]
    return {m: tally(q, y).round(5).tolist() for m, q in p.items()}


def evaluate(net, usual, days, seen, path):
    per_day, base = {}, json.loads(SIMPLE.read_text())
    for d in days["test"]:
        p, y = city_chances(net, *ready(d), usual)
        per_day[d] = {"ours": tally(p, y).round(5).tolist(), **base[d], "rained": round(float((y == 1).mean()), 3)}
    mean = {k: np.mean([v[k] for v in per_day.values()], 0).round(5).tolist() for k in ("ours", "stay", "slide")}
    out = {"leads": LEADS, "brier": mean, "days": per_day, "held_back": seen}
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({"leads": LEADS, "brier": mean}))
    for d, v in per_day.items():
        print(d, "rained", v["rained"], "average over leads", {k: round(float(np.mean(v[k])), 4) for k in ("ours", "stay", "slide")})


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 12.0)
