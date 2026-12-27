"""Train on 2020 to 2025, then replay every 2026 outing and count wet outings and things carried for nothing.

python -m probably_rain.evaluate
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import ASK_AHEAD, FORECAST_FEATURES, load
from .decide import CHOICES, WINDY, actual_cost, decide, rain_level
from .model import Corrector

TEST_FROM = pd.Timestamp("2026-01-01").date()
UMBRELLA, JACKET = CHOICES.index("umbrella"), CHOICES.index("jacket")


def as_published(t):
    """The forecast taken at its word: its chance of rain, at the amount and wind it names. The amount is for 6 hours; we allow it to fall in one."""
    pop = t.pop_max.to_numpy() / 100
    level = np.maximum(rain_level(t.amount_max.to_numpy()), 1)
    p = np.zeros((len(t), 4))
    p[:, 0] = 1 - pop
    p[np.arange(len(t)), level] = pop
    return p, (t.wind_max.to_numpy() >= WINDY).astype(float)


def strategies(t, model, hate):
    n = len(t)
    fixed = lambda c: np.full(n, c)  # noqa: E731
    pop = t.pop_max.to_numpy()
    p, w = model.predict(t)
    truth = np.eye(4)[t.level.to_numpy()]
    return {
        "Never carry anything": fixed(0),
        "Always take an umbrella": fixed(UMBRELLA),
        "Always wear a jacket": fixed(JACKET),
        "Umbrella if the forecast says 30% or more": np.where(pop >= 30, UMBRELLA, 0),
        "Umbrella if the forecast says 50% or more": np.where(pop >= 50, UMBRELLA, 0),
        "Forecast as published + our decision rule": decide(*as_published(t), hate),
        "Probably Rain": decide(p, w, hate),
        "Perfect hindsight": decide(truth, (t.windy == 1).to_numpy().astype(float), hate),
    }


def score(t, choice, hate):
    level, windy = t.level.to_numpy(), (t.windy == 1).to_numpy()
    cost, wet = actual_cost(choice, level, windy, hate)
    w = 1 / t.groupby("hours")["hours"].transform("size").to_numpy()  # each outing length counts the same
    w = w / w.sum()
    share = lambda x: round(float((w * x).sum()), 4)  # noqa: E731
    return {"cost": share(cost), "caught_out": share(wet >= 0.5), "carried_for_nothing": share((choice >= 2) & (level == 0)),
            "carried": share(choice >= 2)}


def brier(p, y):
    return round(float(np.mean((np.asarray(p) - np.asarray(y)) ** 2)), 4)


def paired_gain(t, a, b, hate, rounds=1000):
    """How much cheaper a is than b, with a 95% range from resampling whole weeks (rain comes in spells)."""
    level, windy = t.level.to_numpy(), (t.windy == 1).to_numpy()
    d = actual_cost(b, level, windy, hate)[0] - actual_cost(a, level, windy, hate)[0]
    w = 1 / t.groupby("hours")["hours"].transform("size").to_numpy()
    week = pd.to_datetime(t.date).dt.strftime("%G-%V")
    g = pd.DataFrame({"n": d * w, "w": w}).groupby(week.to_numpy()).sum().to_numpy()
    r = np.random.default_rng(0).integers(0, len(g), (rounds, len(g)))
    s = g[r].sum(axis=1)
    return [round(float(x), 4) for x in (g[:, 0].sum() / g[:, 1].sum(), *np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5]))]


def reliability(p, y, edges=(0, .05, .15, .25, .35, .45, .55, .65, .75, .85, .95, 1.001)):
    k = np.digitize(p, edges) - 1
    return [{"said": round(float(p[k == i].mean()), 3), "happened": round(float(y[k == i].mean()), 3), "outings": int((k == i).sum())}
            for i in range(len(edges) - 1) if (k == i).sum() >= 50]


def learn_from(t):
    """Everything asked at the door, and a third of each set asked ahead."""
    return t[(t.asked == 0) | (np.random.default_rng(0).random(len(t)) < 1 / 3)]


def main():
    everything = load(asked=(0, *ASK_AHEAD))
    t = everything[everything.asked == 0]
    train, test = learn_from(everything[everything.date < TEST_FROM]), t[t.date >= TEST_FROM].reset_index(drop=True)
    later = everything[(everything.asked > 0) & (everything.date >= TEST_FROM)]
    model = Corrector().fit(train)
    p, w = model.predict(test)
    p_blind = Corrector(FORECAST_FEATURES).fit(train).predict(test)[0]
    rained = (test.level >= 1).to_numpy()
    pop = test.pop_max.to_numpy() / 100
    out = {
        "train_outings": int((train.asked == 0).sum()), "test_outings": len(test), "train_days": int(train.date.nunique()), "test_days": int(test.date.nunique()),
        "test_first": str(test.date.min()), "test_last": str(test.date.max()),
        "rained_share": round(float(rained.mean()), 4),
        "brier_rain": {"forecast": brier(pop, rained), "ours": brier(1 - p[:, 0], rained), "ours without the last hours' rain": brier(1 - p_blind[:, 0], rained), "always the average": brier(np.full(len(test), (train.level >= 1).mean()), rained)},
        "brier_steady": {"ours": brier(p[:, 2] + p[:, 3], test.level >= 2), "always the average": brier(np.full(len(test), (train.level >= 2).mean()), test.level >= 2)},
        "reliability": {"forecast": reliability(pop, rained), "ours": reliability(1 - p[:, 0], rained)},
        "hate_carrying": {},
    }
    out["asked_ahead"] = {
        int(a): {"brier_rain": {"forecast": brier(g.pop_max / 100, g.level >= 1), "ours": brier(1 - model.predict(g)[0][:, 0], g.level >= 1)}} for a, g in later.groupby("asked")}
    out["by_hours_out"] = {}
    for n, g in test.groupby("hours"):
        q = model.predict(g)
        picks = {"Umbrella if the forecast says 50% or more": np.where(g.pop_max >= 50, UMBRELLA, 0), "cautious": decide(*q, 0.5), "normal": decide(*q, 1.0)}
        out["by_hours_out"][int(n)] = {k: score(g, c, 1.0) for k, c in picks.items()}
    has_wind = test.windy.notna().to_numpy()
    out["brier_wind"] = {"forecast": brier(test.wind_max[has_wind] >= WINDY, test.windy[has_wind]), "ours": brier(w[has_wind], test.windy[has_wind])}
    for hate in (0.5, 1.0, 2.0):
        s = strategies(test, model, hate)
        out["hate_carrying"][hate] = {name: score(test, c, hate) for name, c in s.items()}
        ours = s["Probably Rain"]
        out["hate_carrying"][hate]["gain_over"] = {n: paired_gain(test, ours, s[n], hate) for n in s if n not in ("Probably Rain", "Perfect hindsight")}
        out["hate_carrying"][hate]["answers"] = {c: round(float((ours == i).mean()), 3) for i, c in enumerate(CHOICES)}
    Path("results").mkdir(exist_ok=True)
    Path("results/evaluation.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
