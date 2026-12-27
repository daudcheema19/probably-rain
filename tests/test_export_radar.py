from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
from probably_rain import export_radar, learn  # noqa: E402


@pytest.mark.skipif(not Path("data/nowcast.pt").exists(), reason="needs the trained network")
def test_page_network_matches_the_tested_one():
    r = np.random.default_rng(0)
    pics = np.kron(r.integers(0, 200, (4, 50, 75)), np.ones((8, 8), int)).astype(np.uint8)
    flow = r.normal(0, 4, (1, 50, 75, 2)).astype(np.float32)
    saved = torch.load("data/nowcast.pt", map_location="cpu")
    net = learn.Net()
    net.load_state_dict(saved["net"])
    day = torch.from_numpy(np.concatenate([pics, np.repeat(pics[-1:], learn.FUTURE, 0)]))
    want = learn.city_chances(net.to(learn.DEVICE), day, torch.from_numpy(flow), saved["usual"].to(learn.DEVICE))[0][0]
    got = ort.InferenceSession(str(export_radar.OUT)).run(None, {"pics": pics[None].astype(np.int32), "flow": flow})[0]
    assert np.abs(got - want).max() < 2e-3
