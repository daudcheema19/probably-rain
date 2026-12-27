"""Rain over Vancouver in the next hour or two, from the last radar images: the simple methods a model has to beat.

python -m probably_rain.nowcast
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .download import DATA
from .radar import DAYS_FILE, MISSING, STEP, square

RAINING = 0.5  # mm/h: enough to notice
LEADS = (10, 20, 30, 40, 50, 60, 90, 120)  # minutes ahead
PAST = 4  # images used: now and the 30 minutes before
TOP, LEFT = square(49.45, -123.35)
BOTTOM, RIGHT = square(49.00, -122.50)
CITY = (slice(TOP, BOTTOM), slice(LEFT, RIGHT))  # Metro Vancouver, from Bowen Island to Pitt Meadows


def load_day(day):
    """One day's images in mm/h; blanks are NaN."""
    a = np.load(DATA / "radar" / f"{day}.npz")["rain"]
    return np.where(a == MISSING, np.nan, a / 10).astype(np.float32)


def as_picture(mm):
    """Rain on a log scale as 0 to 255, so drizzle shows and downpours don't swamp it."""
    return np.clip(np.log1p(np.nan_to_num(mm) * 5) / np.log1p(100) * 255, 0, 255).astype(np.uint8)


def motion(past, reach=30):
    """How far the rain moves per step, from the last few images. Dry squares take the movement of the rain around them.

    Matches tiles between images half the size, then blends the matches: each tile's say depends on how clear its match is.
    """
    h, w = past.shape[1:]
    small = [cv2.GaussianBlur(cv2.resize(as_picture(p), (w // 2, h // 2), interpolation=cv2.INTER_AREA), (0, 0), 1.5).astype(np.float32) for p in past]
    tile, far, stride = 32, 12, 16  # half-size squares; rain moving up to 24 km in 10 minutes is found
    total, weight = np.zeros((h // 2 // stride, w // 2 // stride, 2), np.float32), np.zeros((h // 2 // stride, w // 2 // stride), np.float32)
    for a, b in zip(small[:-1], small[1:]):
        for r in range(total.shape[0]):
            for c in range(total.shape[1]):
                y, x = min(r * stride, h // 2 - tile), min(c * stride, w // 2 - tile)
                patch = a[y:y + tile, x:x + tile]
                if patch.std() < 6:
                    continue  # dry or flat: says nothing about movement
                y0, x0 = max(y - far, 0), max(x - far, 0)
                m = cv2.matchTemplate(b[y0:y + tile + far, x0:x + tile + far], patch, cv2.TM_CCOEFF_NORMED)
                _, best, _, (mx, my) = cv2.minMaxLoc(m)
                if best < 0.6:
                    continue
                dx, dy = mx - (x - x0), my - (y - y0)
                if 0 < mx < m.shape[1] - 1 and 0 < my < m.shape[0] - 1:  # between-square precision
                    l, u, rt, d = m[my, mx - 1], m[my - 1, mx], m[my, mx + 1], m[my + 1, mx]
                    dx += (rt - l) / (2 * (2 * best - l - rt) + 1e-6)
                    dy += (d - u) / (2 * (2 * best - u - d) + 1e-6)
                trust = (best - 0.6) * min(patch.std(), 40) * (0.1 if abs(dx) + abs(dy) < 0.2 else 1)  # mountains echo without moving
                total[r, c] += trust * np.array([dx * 2, dy * 2])
                weight[r, c] += trust
    s = reach / 2 / stride
    blur = lambda f, k: cv2.GaussianBlur(f, (0, 0), k, borderType=cv2.BORDER_CONSTANT)  # noqa: E731
    flow = (blur(total, s) + 0.05 * blur(total, 4 * s)) / (blur(weight, s) + 0.05 * blur(weight, 4 * s) + 1e-6)[..., None]
    return cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)


def slide(now, flow, steps):
    """The current image moved along the flow: what is overhead then is upwind now."""
    h, w = now.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    px, py = x.copy(), y.copy()
    for _ in range(steps):  # follow the flow backwards one step at a time
        px -= cv2.remap(flow[..., 0], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        py -= cv2.remap(flow[..., 1], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.remap(np.nan_to_num(now), px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def nearby(field, spread):
    """Share of the surroundings where it is raining: a simple chance of rain."""
    return cv2.GaussianBlur((field >= RAINING).astype(np.float32), (0, 0), spread) if spread else (field >= RAINING).astype(np.float32)


SPREADS = (0, 2, 4, 8, 12, 18, 26, 36)  # squares, about km


def replay(days, every=1):
    """Totals per method, lead and spread: for the Brier score and for hits, misses and false alarms."""
    brier = {m: np.zeros((len(LEADS), len(SPREADS))) for m in ("stay", "slide")}
    table = {m: np.zeros((len(LEADS), 3)) for m in ("stay", "slide")}
    n, rained, frames = np.zeros(len(LEADS)), np.zeros(len(LEADS)), 0
    for day in days:
        rain = load_day(day)
        for t in range(PAST - 1, len(rain) - max(LEADS) // STEP, every):
            past = rain[t - PAST + 1:t + 1]
            if np.isnan(past[:, CITY[0], CITY[1]]).mean() > 0.05:
                continue
            flow = motion(past)
            frames += 1
            for i, lead in enumerate(LEADS):
                then = rain[t + lead // STEP][CITY]
                ok = ~np.isnan(then)
                y = (then >= RAINING)[ok]
                n[i] += ok.sum()
                rained[i] += y.sum()
                for m, field in (("stay", np.nan_to_num(rain[t])), ("slide", slide(rain[t], flow, lead // STEP))):
                    for j, s in enumerate(SPREADS):
                        p = nearby(field, s)[CITY][ok]
                        brier[m][i, j] += ((p - y) ** 2).sum()
                        if s == 0:
                            table[m][i] += [(p * y).sum(), ((1 - p) * y).sum(), (p * (1 - y)).sum()]
    return {"frames": frames, "rained": (rained / n).round(4).tolist(), "brier": {m: (b / n[:, None]).round(5).tolist() for m, b in brier.items()},
            "overlap": {m: (t[:, 0] / t.sum(1)).round(4).tolist() for m, t in table.items()}}


def average(parts):
    """Each day counts the same."""
    mean = lambda pick: np.mean([pick(p) for p in parts], axis=0).round(5).tolist()  # noqa: E731
    return {"frames": sum(p["frames"] for p in parts), "rained": mean(lambda p: p["rained"]),
            **{k: {m: mean(lambda p: p[k][m]) for m in ("stay", "slide")} for k in ("brier", "overlap")}}


def main():
    days = json.loads(DAYS_FILE.read_text())
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(6) as pool:
        learn, test = (pool.map(replay, [[d] for d in days[k]], [every] * len(days[k])) for k, every in (("train", 3), ("test", 1)))
        learn, test = average(list(learn)), average(list(test))
    out = {"leads": LEADS, "test_images": test["frames"], "rained": test["rained"], "overlap": test["overlap"], "brier": {}}
    for m in ("stay", "slide"):
        best = np.argmin(learn["brier"][m], axis=1)  # how much to blur is chosen on the learning days
        out["brier"][m] = [test["brier"][m][i][j] for i, j in enumerate(best)]
        out.setdefault("spread", {})[m] = [SPREADS[j] for j in best]
    Path("results/nowcast_simple.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
