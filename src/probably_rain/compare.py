"""A/B the forecast improvements on a held-out year the models never train on.

Trains on 2020-2024 and scores 2025 (asked at the door), so tuning decisions do not touch
the published 2026 test. Variants:

  baseline        old features, one global model set (the published approach)
  features        new per-block + observed-rain features, one global model set
  per_duration    new features, separate models per outing length

python -m probably_rain.compare            # validation year only
python -m probably_rain.compare --test2026  # also train on 2020-2025 and score 2026, like evaluate
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import OLD_FEATURES, load
from .decide import actual_cost, decide
from .evaluate import brier, reliability
from .model import Corrector

VALID_FROM = pd.Timestamp("2025-01-01").date()
TEST_FROM = pd.Timestamp("2026-01-01").date()


def score_variant(name, model, t):
    p, w = model.predict(t)
    rained = (t.level >= 1).to_numpy()
    has_wind = t.windy.notna().to_numpy()
    out = {
        "brier_rain": brier(1 - p[:, 0], rained),
        "brier_steady": brier(p[:, 2] + p[:, 3], t.level >= 2),
        "brier_wind": brier(w[has_wind], t.windy[has_wind]),
        "reliability": reliability(1 - p[:, 0], rained),
        "by_hours": {},
    }
    for n, g in t.groupby("hours"):
        q, wg = model.predict(g)
        c = decide(q, wg, 1.0)
        wet = actual_cost(c, g.level.to_numpy(), (g.windy == 1).to_numpy())[1]
        out["by_hours"][int(n)] = {
            "brier_rain": brier(1 - q[:, 0], g.level >= 1),
            "caught_out": round(float((wet >= 0.5).mean()), 4),
            "carried_for_nothing": round(float(((c >= 2) & (g.level == 0)).mean()), 4),
        }
    return out


def run(train, test, label):
    variants = {
        "baseline": Corrector(OLD_FEATURES, per_duration=False),
        "features": Corrector(per_duration=False),
        "per_duration": Corrector(per_duration=True),
    }
    out = {"split": label, "train_outings": len(train), "test_outings": len(test), "variants": {}}
    for name, model in variants.items():
        model.fit(train)
        out["variants"][name] = score_variant(name, model, test)
        print(label, name, "brier_rain", out["variants"][name]["brier_rain"],
              "steady", out["variants"][name]["brier_steady"], "wind", out["variants"][name]["brier_wind"], flush=True)
    return out


def main():
    everything = load(asked=(0,))
    t = everything[everything.asked == 0].reset_index(drop=True)
    validation = run(t[t.date < VALID_FROM], t[(t.date >= VALID_FROM) & (t.date < TEST_FROM)], "train<2025->2025")
    result = {"validation_2025": validation}
    if "--test2026" in sys.argv:
        result["test_2026"] = run(t[t.date < TEST_FROM], t[t.date >= TEST_FROM], "train<2026->2026")
    Path("results").mkdir(exist_ok=True)
    Path("results/compare.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
