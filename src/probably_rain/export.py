"""Train on every year and write the model the web page runs.

python -m probably_rain.export
"""

import json
from pathlib import Path

import numpy as np

from .dataset import ASK_AHEAD, DEMO_FEATURES, load
from .decide import CARRY, CHOICES, WET_CALM, WET_WINDY
from .evaluate import learn_from
from .model import Corrector
from .places import PLACES


def trees(m):
    """A boosted model as plain lists. A split is [feature, threshold, blank goes left, left, right]; a leaf is its value.

    A split that only sets blanks apart has an infinite threshold, which JSON can't hold; 1e9 does the same.
    """
    out = []
    for (tree,) in m._predictors:
        assert not tree.nodes["is_categorical"].any()
        out.append([float(f"{n['value']:.6g}") if n["is_leaf"] else
                    [int(n["feature_idx"]), min(float(n["num_threshold"]), 1e9), int(n["missing_go_to_left"]), int(n["left"]), int(n["right"])] for n in tree.nodes])
    return {"base": float(np.ravel(m._baseline_prediction)[0]), "trees": out}


def main(demo=Path("demo")):
    t = learn_from(load(asked=(0, *ASK_AHEAD)))
    # The page has one set of trees and only fetches three hours of station rain, so it uses the
    # demo feature set and a global model; the per-duration Python model is for evaluate/compare.
    model = Corrector(DEMO_FEATURES, per_duration=False).fit(t)
    out = {"features": DEMO_FEATURES, "places": [vars(p) for p in PLACES], "choices": CHOICES, "wet_calm": WET_CALM.tolist(), "wet_windy": WET_WINDY.tolist(),
           "carry": CARRY.tolist(), "learned_until": str(t.date.max()), "rain": [trees(m) for m in model.rain], "wind": trees(model.wind)}
    demo.mkdir(exist_ok=True)
    (demo / "model.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    s = t.sample(300, random_state=1)
    p, w = model.predict(s)
    rows = [[None if np.isnan(x) else float(x) for x in r] for r in s[DEMO_FEATURES].to_numpy(dtype=float)]
    Path("tests/model_cases.json").write_text(json.dumps({"rows": rows, "levels": np.round(p, 6).tolist(), "windy": np.round(w, 6).tolist()}, separators=(",", ":")))
    print("outings", len(t), "until", t.date.max(), "model", (demo / "model.json").stat().st_size // 1000, "kB")


if __name__ == "__main__":
    main()
