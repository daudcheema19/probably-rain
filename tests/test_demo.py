"""The web page must give the same answers as the Python code. Needs Playwright and CHROMIUM=<path to a browser>."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from probably_rain import dataset as D
from probably_rain.decide import decide

sync_api = pytest.importorskip("playwright.sync_api")
if "CHROMIUM" not in os.environ:
    pytest.skip("CHROMIUM is not set", allow_module_level=True)
ROOT = Path(__file__).parent.parent
CASES = json.loads((ROOT / "tests/model_cases.json").read_text())


@pytest.fixture(scope="module")
def page():
    with sync_api.sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=os.environ["CHROMIUM"])
        p = b.new_page()
        p.add_script_tag(path=ROOT / "demo/model.js")
        p.evaluate("t => { window.model = JSON.parse(t); }", (ROOT / "demo/model.json").read_text())  # as the page reads it
        yield p
        b.close()


def test_chances_and_choices_match(page):
    got = page.evaluate("rows => rows.map(r => { const p = predict(model, r); return [p.levels, p.windy, [0.2, 0.5, 1, 2].map(h => decide(model, p, h))]; })", CASES["rows"])
    np.testing.assert_allclose([g[0] for g in got], CASES["levels"], atol=2e-4)
    np.testing.assert_allclose([g[1] for g in got], CASES["windy"], atol=2e-4)
    for i, hate in enumerate((0.2, 0.5, 1, 2)):
        want = decide(np.array(CASES["levels"]), np.array(CASES["windy"]), hate)
        assert np.mean([g[2][i] for g in got] == want) > 0.99  # rounding can flip a near tie


@pytest.mark.skipif(not (ROOT / "data/forecasts/harbour-2026Q4.csv").exists(), reason="needs the downloaded forecasts")
def test_features_match(page):
    path = ROOT / "data/forecasts/harbour-2026Q4.csv"
    raw = pd.read_csv(path)
    raw = raw[(raw.runtime >= "2026-10-28") & (raw.runtime < "2026-11-06")]  # clocks change on some of these dates
    f = D.read_forecasts([path])
    f = f[f.run.isin(D.hours_since_2020(raw.runtime.unique()))]
    known = D.newest_known(f)
    leave = np.arange(D.hours_since_2020(["2026-10-30"])[0], D.hours_since_2020(["2026-11-05"])[0])
    page.evaluate("t => { window.runs = readForecast(t); }", raw.to_csv(index=False))
    for n in D.HOURS_OUT:
        for asked in (0, 12):
            want = pd.concat([D.calendar(leave).drop(columns="date"), D.features(leave, n, *known, asked)], axis=1)
            got = pd.DataFrame(page.evaluate("([L, n, a]) => L.map(h => features(runs, h, n, h - a - 2, null) || {})", [leave.tolist(), n, asked]))
            assert want.pop_max.notna().mean() > 0.7  # the archive missed five runs on 3 and 4 November
            for c in want.columns:
                ok = want.pop_max.notna()
                np.testing.assert_allclose(got.loc[ok, c].astype(float), want.loc[ok, c].astype(float), atol=1e-6, err_msg=f"{c} {n} {asked}")
