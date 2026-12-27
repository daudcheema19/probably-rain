import numpy as np
import pytest

torch = pytest.importorskip("torch")
from probably_rain import learn  # noqa: E402
from probably_rain.nowcast import LEADS, RAINING, as_picture, slide  # noqa: E402
from probably_rain.radar import STEP  # noqa: E402


def field():
    r = np.random.default_rng(0)
    y, x = np.mgrid[0:400, 0:600]
    return sum(6 * np.exp(-((y - r.uniform(50, 350)) ** 2 + (x - r.uniform(50, 550)) ** 2) / 900) for _ in range(12)).astype(np.float32)


def test_packing_keeps_raining_exact():
    rain = np.array([[0, RAINING * 0.999, RAINING, 5, 400, np.nan]], np.float32)
    p = learn.pack(rain)
    assert ((p >= learn.WET) & (p < learn.UNKNOWN)).tolist() == [[False, False, True, True, True, False]] and p[0, -1] == learn.UNKNOWN


def test_gpu_slide_matches_the_tested_one():
    rain, y, x = field(), *np.mgrid[0:400, 0:600].astype(np.float32)
    flow = np.stack([6 + x / 200, -3 + y / 150], -1)
    rows, cols = torch.arange(100, 260), torch.arange(150, 400)
    got = learn.slid(torch.from_numpy(learn.pack(rain))[None], torch.from_numpy(flow[::8, ::8].copy())[None], rows, cols)[0].numpy() * 255
    for j, k in enumerate(LEADS):
        want = as_picture(slide(rain, flow, k // STEP))[100:260, 150:400].astype(float)
        assert np.abs(got[j] - want).mean() < 2, k
