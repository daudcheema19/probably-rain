"""The page's radar steps must match the Python code. Needs Playwright, CHROMIUM=<path to a browser>, OpenCV and eccodes."""

import base64
import functools
import http.server
import json
import os
import threading
from pathlib import Path

import numpy as np
import pytest

sync_api = pytest.importorskip("playwright.sync_api")
pytest.importorskip("cv2")
pytest.importorskip("eccodes")
if "CHROMIUM" not in os.environ:
    pytest.skip("CHROMIUM is not set", allow_module_level=True)
from probably_rain import advice, nowcast, radar  # noqa: E402

ROOT = Path(__file__).parent.parent
RAW = (ROOT / "tests/radar_sample.grib2.gz").read_bytes()


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def site():
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=ROOT / "demo"))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/"
    s.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=os.environ["CHROMIUM"])
        yield b
        b.close()


@pytest.fixture(scope="module")
def page(browser, site):
    p = browser.new_page()
    p.goto(site + "style.css")
    for f in ("radar.js", "advice.js"):
        p.add_script_tag(path=ROOT / "demo" / f)
    return p


def test_radar_file_is_read_the_same(page):
    got = page.evaluate("async b => [...await cut(Uint8Array.from(atob(b), c => c.charCodeAt(0)).buffer)]", base64.b64encode(RAW).decode())
    np.testing.assert_array_equal(np.array(got).reshape(400, 600), radar.cut(RAW))


def test_motion_matches(page):
    a = radar.cut(RAW)
    cuts = np.stack([np.roll(a, (2 * k, 5 * k), (0, 1)) for k in range(4)])
    want = nowcast.motion(np.where(cuts == radar.MISSING, np.nan, cuts / 10).astype(np.float32))[::8, ::8]
    got = np.array(page.evaluate("c => [...motion(c.map(x => Int16Array.from(x)))]", cuts.reshape(4, -1).tolist())).reshape(50, 75, 2)
    assert np.abs(want).mean() > 1
    assert np.abs(got - want).mean() < 0.1


def test_waiting_matches(page):
    p = np.random.default_rng(0).random((500, 12)) ** 2
    p[:200, 4:] *= 0.1  # rain that stops
    want = advice.wait(p)[0]
    assert (want > 0).sum() > 50 and (want == 0).sum() > 50
    np.testing.assert_array_equal(page.evaluate("a => a.map(waitFor)", p.tolist()), want)


def test_mixing_matches(page):
    p, r = np.random.default_rng(1).dirichlet([2, 1, 1, .3], 100), np.random.default_rng(2).random((100, 12))
    for n, (a, b, c) in json.loads((ROOT / "results/advice.json").read_text())["mix"].items():
        rain = 1 / (1 + np.exp(-(a + b * advice.logit(1 - p[:, 0]) + c * advice.logit(r[:, :6 * int(n)].max(1)))))
        got = page.evaluate("([p, r, n]) => p.map((x, i) => mixIn(x, r[i], n))", [p.tolist(), r.tolist(), int(n)])
        np.testing.assert_allclose(got, advice.rescale(p, rain), atol=1e-6)


def test_places_read_the_right_square(page):
    top, left = nowcast.TOP, nowcast.LEFT
    radar_ = {"size": [8, 46, 85], "ms": 0, "chances": np.arange(8 * 46 * 85).tolist()}
    for _, spots in page.evaluate("SPOTS"):
        for name, lat, lon, _station in spots:
            r, c = radar.square(lat, lon)
            assert 0 <= r - top < 46 and 0 <= c - left < 85, name
            assert page.evaluate("([r, a, o]) => radarChance(r, a, o, 10, 0)", [radar_, lat, lon]) == (r - top) * 85 + c - left, name


FORECAST = "station,model,runtime,ftime,p06,q06,wsp,gst,tmp,dpt,sky,vis\n"


def open_page(browser, site, chances):
    """The whole page with made-up weather: a wet forecast, and these radar chances everywhere (None: no radar)."""
    p = browser.new_page(viewport={"width": 390, "height": 844})
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.clock.install(time="2026-12-20T20:30:00Z")  # 12:30 in Vancouver
    rows = "".join(f"CWHC,NBS,2026-12-20 12:00:00+00,2026-12-{20 + h // 24} {h % 24:02d}:00:00+00,{95 if h % 6 == 0 else ''},{20 if h % 6 == 0 else ''},5,9,45,44,95,5\n" for h in range(12, 45, 3))
    p.route("**/mos.py*", lambda r: r.fulfill(body=FORECAST + rows, headers={"Access-Control-Allow-Origin": "*"}))
    p.route("**/swob-realtime/**", lambda r: r.fulfill(status=404))
    reply = "error: 'none'" if chances is None else f"ms: at - 120000, size: [8, 46, 85], chances: {json.dumps(chances)}.flatMap(v => Array(46 * 85).fill(v))"
    p.add_init_script("window.asks = 0; window.Worker = class { postMessage(at) { window.asks++; setTimeout(() => this.onmessage({ data: { " + reply + " } }), 50); } };")
    p.goto(site)
    p.clock.run_for(9000)
    return p, errors


def test_page_says_wait_when_rain_is_about_to_stop(browser, site):
    p, errors = open_page(browser, site, [.95, .9, .5, .05, .03, .02, .02, .02])
    p.get_by_role("button", name="1 h", exact=True).click()
    p.wait_for_function("document.getElementById('answer').textContent.startsWith('Wait')")
    assert p.locator("#soon").is_visible() and p.locator("#strip i").count() == 12
    p.select_option("#place", "Kitsilano")
    p.wait_for_function("document.getElementById('soon-title').textContent.includes('Kitsilano')")
    p.get_by_role("button", name="4 h").click()
    p.wait_for_function("!document.getElementById('answer').textContent.startsWith('Wait')")
    assert not errors


def test_page_works_without_radar(browser, site):
    p, errors = open_page(browser, site, None)
    p.wait_for_function("!document.getElementById('answer').textContent.includes('sky')")
    p.clock.run_for(5000)
    assert p.evaluate("asks") == 1 and p.locator("#soon").is_hidden() and p.locator("#bars .bar").count() == 4 and not errors
    assert p.locator("a.home").get_attribute("href") == "https://daudcheema.com/"
