import numpy as np
import pandas as pd

from probably_rain import dataset as D
from probably_rain.model import levels

H = lambda s: int(D.hours_since_2020([s])[0])  # noqa: E731


def forecasts(runs, pop):
    """Runs at the given times; pop(run, block_end) gives the chance for each 6-hour block."""
    rows = []
    for run in runs:
        for at in range(run // 3 * 3 + 6, run + 45, 3):
            block = at % 6 == 0 and at - 6 >= run
            rows.append({"run": run, "at": at, "p06": pop(run, at) if block else np.nan, "q06": 0.0 if block else np.nan,
                         "wsp": 10.0, "gst": 15.0, "tmp": 45, "dpt": 44, "sky": 50, "vis": 100})
    return D.newest_known(pd.DataFrame(rows))


def station(start="2025-01-10 00:00", n=96):
    return pd.DataFrame({"fell": 0.0, "blew": 5.0}, index=np.arange(H(start), H(start) + n))


RUNS = [H("2025-01-09 01:00") + 6 * i for i in range(16)]


def test_an_outing_sees_only_the_hours_you_are_out():
    s = station()
    s.loc[H("2025-01-10 20:00"), "fell"] = 2.0  # fell between 19:00 and 20:00 UTC, 11 am to noon in Vancouver
    t = D.outings(0, *forecasts(RUNS, lambda r, a: 20.0), s).set_index(["hours", "leave"])
    level = lambda n, at: t.loc[(n, H(at)), "level"]  # noqa: E731
    assert (level(1, "2025-01-10 18:00"), level(1, "2025-01-10 19:00"), level(1, "2025-01-10 20:00")) == (0, 2, 0)
    assert (level(4, "2025-01-10 15:00"), level(4, "2025-01-10 16:00")) == (0, 2)
    assert t.loc[(1, H("2025-01-10 19:00")), "start"] == 11


def test_no_forecast_from_after_you_left_is_ever_used():
    # Each run's chance names its own run number, so we can see which run was used.
    grid = forecasts(RUNS, lambda r, a: float(RUNS.index(r)))
    for leave in range(H("2025-01-10 14:00"), H("2025-01-11 14:00")):
        got = D.features(np.array([leave]), 1, *grid).pop_max[0]
        assert RUNS[int(got)] + D.PUBLISH_DELAY <= leave


def test_a_block_missing_from_the_newest_run_comes_from_the_one_before():
    grid = forecasts(RUNS, lambda r, a: float(RUNS.index(r)))
    # The 13:00 run has no chance for the block ending 18:00; the 07:00 run does.
    got = D.features(np.array([H("2025-01-10 15:00")]), 1, *grid).pop_max[0]
    assert RUNS[int(got)] == H("2025-01-10 07:00")


def test_long_outings_take_every_block_they_touch():
    wet = H("2025-01-11 00:00")
    grid = forecasts(RUNS, lambda r, a: 90.0 if a == wet else 10.0)
    f = lambda at, n: D.features(np.array([H(at)]), n, *grid).pop_max[0]  # noqa: E731
    assert f("2025-01-10 15:00", 2) == 10
    assert f("2025-01-10 15:00", 4) == 90
    assert f("2025-01-10 16:00", 2) == 10  # home at 18:00, as the wet block starts
    assert f("2025-01-10 16:00", 12) == 90


def test_missing_hours_drop_the_outing_instead_of_counting_as_dry():
    s = station()
    s.loc[H("2025-01-10 20:00"), "fell"] = np.nan
    t = D.outings(0, *forecasts(RUNS, lambda r, a: 20.0), s)
    assert not ((t.hours == 1) & (t.leave == H("2025-01-10 19:00"))).any()
    assert ((t.hours == 1) & (t.leave == H("2025-01-10 20:00"))).any()


def test_a_long_gap_in_the_forecasts_means_no_answer():
    grid = forecasts(RUNS[:5], lambda r, a: 20.0)
    assert np.isnan(D.features(np.array([RUNS[4] + 13]), 1, *grid).pop_max[0])


def test_levels_add_up_and_stay_positive():
    p = levels(np.random.default_rng(0).uniform(0, 1, (100, 3)))
    assert (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)
