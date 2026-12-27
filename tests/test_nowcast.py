import numpy as np
import pytest

pytest.importorskip("cv2")
from probably_rain.nowcast import motion, nearby, slide  # noqa: E402


def blobs(shift):
    y, x = np.mgrid[0:200, 0:300]
    f = np.zeros((200, 300), np.float32)
    for cy, cx, r in ((60, 80, 14), (110, 150, 20), (140, 60, 10), (70, 200, 16)):
        f += 6 * np.exp(-((y - cy - shift[0]) ** 2 + (x - cx - shift[1]) ** 2) / (2 * r**2))
    return np.where(f < 0.1, 0, f)


def test_moving_rain_is_followed():
    past = np.stack([blobs((2 * k, 5 * k)) for k in range(4)])  # 2 down and 5 right each step
    ahead = slide(past[-1], motion(past), 3)
    want = blobs((12, 30))
    assert np.abs(ahead - want).mean() < 0.35 * np.abs(past[-1] - want).mean()


def test_still_rain_stays():
    past = np.stack([blobs((0, 0))] * 4)
    assert np.abs(slide(past[-1], motion(past), 6) - past[-1]).max() < 0.2


def test_nearby_is_a_chance():
    p = nearby(blobs((0, 0)), 8)
    assert p.min() >= 0 and p.max() <= 1.0001
