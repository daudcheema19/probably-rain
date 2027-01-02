"""Radar and forecast together for short outings, and "wait 20 minutes". Tuned on held-back learning days, tested on 2025.

python -m probably_rain.advice     # after probably_rain.replay
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .dataset import ASK_AHEAD, load
from .decide import actual_cost, decide
from .evaluate import brier, learn_from
from .download import DATA
from .model import Corrector
from .radar import DAYS_FILE

LEADS = [10, 20, 30, 40, 50, 60, 90, 120]
MARKS = np.arange(10, 121, 10)
OUT = 60          # minutes out that the waiting advice looks at
WAIT_COST = 0.4   # a minute of waiting is as bad as this many minutes of rain; a judgement
WORTH = 10        # and it has to save at least this many minutes of rain


POINTS = DATA / "points"


def check_days():
    """Learning days the network was not trained on; they only decided when to stop."""
    return json.loads(DAYS_FILE.read_text())["train"][::20]


def new_test_days():
    """2025 days no earlier version was tested on."""
    trial = {"2025-01-05", "2025-02-02", "2025-02-25", "2025-11-06", "2025-11-13", "2025-12-02"}
    return [d for d in json.loads(DAYS_FILE.read_text())["test"] if d not in trial]


def logit(p):
    p = np.clip(p, 0.003, 0.997)
    return np.log(p / (1 - p))


def radar_features(window, n):
    """Per-lead radar summary for an outing of n hours, from a 12-mark window (10..120 min, every 10).

    main() still blends with only the maximum over the outing, for parity with demo/advice.js.
    These features keep the shape of the radar signal instead: max, mean, first mark, 30 min,
    60 min and the last mark in the outing. Fit a blend on them with blend_x / fit_blend.
    """
    w = np.asarray(window, dtype=float)[: 6 * n]
    return np.array([w.max(), w.mean(), w[0], w[min(2, len(w) - 1)], w[min(5, len(w) - 1)], w[-1]])


def blend_x(p, radar_feat, t):
    """Logistic-regression inputs for the richer blend: forecast rain, six radar summaries, POP, amount, recent rain."""
    return np.column_stack([
        logit(1 - p[:, 0]),
        logit(radar_feat[:, 0]), logit(radar_feat[:, 1]), logit(radar_feat[:, 2]),
        logit(radar_feat[:, 3]), logit(radar_feat[:, 4]), logit(radar_feat[:, 5]),
        t.pop_max.to_numpy() / 100.0, np.nan_to_num(t.amount_max.to_numpy()),
        np.nan_to_num(t.fell_last.to_numpy()),
    ])


def fit_blend(x, y):
    return LogisticRegression().fit(x, y)


def moments(days):
    out = {}
    for d in days:
        with np.load(POINTS / f"{d}.npz") as z:
            p = z["p"]
            out[d] = np.stack([[np.interp(MARKS, LEADS, q) for q in m] for m in p]), z["then"]
    return out


def wait(chances):
    """Minutes to wait before an hour out, or 0. chances: (n, 12), every ten minutes from now. Also the rain minutes saved, as expected."""
    k = OUT // 10
    rain = np.stack([chances[:, d:d + k].sum(1) * 10 for d in range(13 - k)], 1)
    best = (rain + WAIT_COST * MARKS[0] * np.arange(rain.shape[1])).argmin(1)
    saved = rain[:, 0] - rain[np.arange(len(rain)), best]
    return np.where(saved >= WORTH, best * 10, 0), saved


def judge_waiting(days):
    m = moments(days).values()
    p, then = np.concatenate([a.reshape(-1, 12) for a, _ in m]), np.concatenate([b.reshape(-1, 13) for _, b in m])
    ok = (then < 2).all(1)
    p, then = p[ok], then[ok]
    w, _ = wait(p)
    k, i = OUT // 10, np.arange(len(p))
    rain = np.stack([then[:, d + 1:d + 1 + k].sum(1) * 10 for d in range(13 - k)], 1)
    yes = w > 0
    go, later = rain[yes, 0], rain[i, w // 10][yes]
    r = lambda x: round(float(np.mean(x)), 3)  # noqa: E731
    return {"moments": len(p), "advised": r(yes), "times": int(yes.sum()), "days_with_advice": len({d for d, (a, _) in moments(days).items() if wait(a.reshape(-1, 12))[0].any()}),
            "minutes_waited": r(w[yes]), "rain_minutes_going_now": r(go), "rain_minutes_after_waiting": r(later),
            "less_rain": r(later < go), "same": r(later == go), "more_rain": r(later > go)}


def outings(days, hours=(1, 2)):
    """Short outings on the radar days, answered by a forecast model that saw neither those days nor 2025 on."""
    t = load(asked=(0, *ASK_AHEAD))
    utc = pd.Timestamp("2020-01-01") + pd.to_timedelta(t.leave, unit="h")
    t["day"], t["hour"] = utc.dt.strftime("%Y-%m-%d"), utc.dt.hour
    near = {str((pd.Timestamp(d) + pd.Timedelta(days=k)).date()) for d in check_days() for k in (-1, 0, 1)}
    model = Corrector().fit(learn_from(t[(t.day < "2025-01-01") & ~t.day.isin(near)]))
    t = t[(t.asked == 0) & t.hours.isin(hours) & t.day.isin(days)].reset_index(drop=True)
    p, w = model.predict(t)
    m, radar = moments(days), np.full(len(t), np.nan)
    for i, (d, h, n, place) in enumerate(zip(t.day, t.hour, t.hours, t.place)):
        k = h * 6 - 4  # the image from ten minutes before leaving, as a visitor might get
        if 0 <= k < len(m[d][0]):
            radar[i] = m[d][0][k, place, 1:1 + 6 * n].max()
    ok = ~np.isnan(radar)
    return t[ok].reset_index(drop=True), p[ok], w[ok], radar[ok]


def rescale(p, rain):
    """The same mix of light, steady and heavy, with a new chance of any rain."""
    return np.column_stack([1 - rain, p[:, 1:] * (rain / np.maximum(1 - p[:, 0], 1e-9))[:, None]])


def by_day(t, better, rounds=1000):
    g = pd.Series(better).groupby(t.day.to_numpy()).mean().to_numpy()
    r = np.random.default_rng(0).integers(0, len(g), (rounds, len(g)))
    return [round(float(x), 4) for x in (g.mean(), *np.percentile(g[r].mean(1), [2.5, 97.5]))]


def main():
    test = new_test_days()
    out = {"learned_from": len(check_days()), "test_days": len(test), "waiting_tuning_days": judge_waiting(check_days()), "waiting": judge_waiting(test), "mix": {}, "hours": {}}
    t, p, w, radar = outings(check_days() + test)
    for n in (1, 2):
        a, b = (t.hours == n) & (t.day < "2025"), (t.hours == n) & (t.day >= "2025")
        x = np.column_stack([logit(1 - p[:, 0]), logit(radar)])
        y = (t.level >= 1).to_numpy()
        fit = LogisticRegression().fit(x[a], y[a])
        out["mix"][n] = [round(float(v), 3) for v in (fit.intercept_[0], *fit.coef_[0])]
        q = fit.predict_proba(x[b])[:, 1]
        s, old = t[b].reset_index(drop=True), p[b]
        res = {"outings": int(b.sum()), "rained": round(float(y[b].mean()), 3), "brier": {"forecast": brier(s.pop_max / 100, y[b]), "before": brier(1 - old[:, 0], y[b]), "with radar": brier(q, y[b])},
               "gain": by_day(s, (1 - old[:, 0] - y[b]) ** 2 - (q - y[b]) ** 2)}
        for name, r in (("before", old), ("with radar", rescale(old, q))):
            c = decide(r, w[b], 0.5)
            wet = actual_cost(c, s.level.to_numpy(), (s.windy == 1).to_numpy())[1]
            res[name] = {"caught_out": round(float((wet >= 0.5).mean()), 4), "carried_for_nothing": round(float(((c >= 2) & (s.level == 0)).mean()), 4)}
        # A neighbourhood without a gauge: another station's forecast answer, with the radar overhead.
        both = t[b].assign(i=np.flatnonzero(b)).merge(t[b].assign(j=np.flatnonzero(b))[["leave", "place", "j"]], on="leave", suffixes=("", "_other"))
        both = both[both.place != both.place_other]
        i, j = both.i.to_numpy(), both.j.to_numpy()
        q2 = fit.predict_proba(np.column_stack([logit(1 - p[j, 0]), logit(radar[i])]))[:, 1]
        res["no gauge"] = {"brier": {"borrowed forecast only": brier(1 - p[j, 0], y[i]), "borrowed forecast with radar": brier(q2, y[i])},
                           "gain": by_day(both, (1 - p[j, 0] - y[i]) ** 2 - (q2 - y[i]) ** 2)}
        out["hours"][n] = res
    Path("results/advice.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
