"""One row per outing: what the newest forecast said as you left, and what then fell at the station.

Forecasts come from National Blend of Models runs at 01, 07, 13 and 19 UTC. Wind, temperature and sky are
given every 3 hours; the chance and amount of rain cover 6-hour blocks ending at 00, 06, 12 and 18 UTC.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .decide import WINDY, rain_level
from .download import DATA
from .places import PLACES

HOURS_OUT = (1, 2, 4, 8, 12)
FIRST_START, LAST_START = 0, 23  # local hours to learn and answer for: all of them
PUBLISH_DELAY = 2  # a run is only used from 2 hours after its start; it takes about that long to come out
FIELDS = ["p06", "q06", "wsp", "gst", "tmp", "dpt", "sky", "vis"]
STEPS = 16  # 3-hour steps kept per run: two days
FORECAST_FEATURES = ["place", "hours", "start", "month_sin", "month_cos", "pop_max", "pop_mean", "pop_before", "pop_after",
                 "pop_first", "pop_last", "amount_max", "amount_sum", "amount_first", "amount_last",
                 "wind_max", "gust_max", "wind_first", "gust_first", "temp_mean", "dew_gap", "sky_max", "sky_min", "vis_min", "lead"]
# What the station measured just before you left. The demo only fetches the last three hours, so it uses
# fell_last/fell_last3 (DEMO_FEATURES); the rest are for the Python model only.
OBSERVED_FEATURES = ["fell_last", "fell_last3", "fell_last6", "fell_last12", "fell_trend", "hours_since_rain", "blew_last"]
FEATURES = FORECAST_FEATURES + OBSERVED_FEATURES
DEMO_FEATURES = FORECAST_FEATURES + ["fell_last", "fell_last3"]
# The original feature set, kept so the old model can be re-run as a baseline on the new code.
OLD_FORECAST_FEATURES = ["place", "hours", "start", "month_sin", "month_cos", "pop_max", "pop_mean", "pop_before", "pop_after",
                 "amount_max", "amount_sum", "wind_max", "gust_max", "temp_mean", "dew_gap", "sky_max", "sky_min", "vis_min", "lead"]
OLD_FEATURES = OLD_FORECAST_FEATURES + ["fell_last", "fell_last3"]


def hours_since_2020(t):
    return ((pd.DatetimeIndex(t) - pd.Timestamp("2020-01-01")) / pd.Timedelta("1h")).to_numpy().round().astype(int)


def read_forecasts(paths):
    f = pd.concat(pd.read_csv(p, usecols=["runtime", "ftime", *FIELDS]) for p in paths)
    f = f.assign(run=hours_since_2020(f.runtime), at=hours_since_2020(f.ftime)).drop_duplicates(["run", "at"], keep="last")
    f["q06"] *= 0.254  # hundredths of an inch to mm
    f["wsp"] *= 1.852  # knots to km/h
    f["gst"] *= 1.852
    return f


def newest_known(f):
    """For every run, each field at the next STEPS 3-hour marks; blanks are filled from the run before."""
    runs = np.sort(f.run.unique())
    first = runs // 3  # the 3-hour mark at or before the run
    grid = np.full((len(runs), STEPS, len(FIELDS)), np.nan)
    r = np.searchsorted(runs, f.run)
    k = f["at"].to_numpy() // 3 - first[r]
    ok = (f["at"] % 3 == 0).to_numpy() & (k >= 0) & (k < STEPS)
    grid[r[ok], k[ok]] = f[FIELDS].to_numpy(dtype=float)[ok]
    for i in range(1, len(runs)):
        gap = first[i] - first[i - 1]
        if gap < STEPS:
            old = np.full((STEPS, len(FIELDS)), np.nan)
            old[: STEPS - gap] = grid[i - 1, gap:]
            grid[i] = np.where(np.isnan(grid[i]), old, grid[i])
    return runs, first, grid


def read_station(paths):
    o = pd.concat(pd.DataFrame(json.loads(Path(p).read_text())) for p in paths)
    o = o.assign(at=hours_since_2020(o.UTC_DATE)).drop_duplicates("at").set_index("at")
    o = o[["PRECIP_AMOUNT", "WIND_SPEED"]].astype(float).set_axis(["fell", "blew"], axis=1)
    return o.reindex(np.arange(o.index.min(), o.index.max() + 1))  # gaps stay visible as missing hours


def features(leave, n, runs, first, grid, asked=0):
    """Forecast features for leaving at each hour in `leave` (hours since 2020, UTC) and staying out n hours.

    `asked` is how many hours before leaving you ask; only runs out by then are used.
    """
    i = np.searchsorted(runs, leave - asked - PUBLISH_DELAY, side="right") - 1
    seen = i >= 0
    i = np.maximum(i, 0)
    seen &= leave - asked - runs[i] <= 12  # nothing recent enough: no forecast
    get = lambda mark, field: np.where((mark - first[i] >= 0) & (mark - first[i] < STEPS), grid[i, np.clip(mark - first[i], 0, STEPS - 1), FIELDS.index(field)], np.nan)  # noqa: E731

    b0 = leave // 6 + 1  # the block you leave in ends at 6 * b0
    b1 = (leave + n - 1) // 6 + 1
    blocks = [np.where(b0 + j <= b1, b0 + j, -10**6) for j in range(n // 6 + 2)]
    pop = np.stack([get(b * 2, "p06") for b in blocks])
    amount = np.stack([get(b * 2, "q06") for b in blocks])
    m0, m1 = leave // 3, -(-(leave + n) // 3)
    marks = [np.where(m0 + j <= m1, m0 + j, -10**6) for j in range(n // 3 + 3)]
    three = {f: np.stack([get(m, f) for m in marks]) for f in ("wsp", "gst", "tmp", "dpt", "sky", "vis")}
    last_block = (b1 - b0).astype(int)  # index of the last 6-hour block touched, in pop/amount
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-missing rows stay missing
        out = {"pop_max": np.nanmax(pop, 0), "pop_mean": np.nanmean(pop, 0), "pop_before": get((b0 - 1) * 2, "p06"), "pop_after": get((b1 + 1) * 2, "p06"),
               "pop_first": pop[0], "pop_last": pop[last_block, np.arange(len(leave))],
               "amount_max": np.nanmax(amount, 0), "amount_sum": np.nansum(amount, 0),
               "amount_first": amount[0], "amount_last": amount[last_block, np.arange(len(leave))],
               "wind_max": np.nanmax(three["wsp"], 0), "gust_max": np.nanmax(three["gst"], 0),
               "wind_first": three["wsp"][0], "gust_first": three["gst"][0],
               "temp_mean": np.nanmean(three["tmp"], 0),
               "dew_gap": np.nanmean(three["tmp"] - three["dpt"], 0), "sky_max": np.nanmax(three["sky"], 0), "sky_min": np.nanmin(three["sky"], 0),
               "vis_min": np.nanmin(three["vis"], 0), "lead": (leave - runs[i]).astype(float)}
    out = pd.DataFrame(out)
    # Every block you'd be out in must have a forecast.
    whole = ~(np.isnan(pop) & np.stack([b > 0 for b in blocks])).any(0)
    out[~(seen & whole)] = np.nan
    return out


def calendar(leave):
    local = (pd.Timestamp("2020-01-01") + pd.to_timedelta(leave, unit="h")).tz_localize("UTC").tz_convert("America/Vancouver")
    year = 2 * np.pi * local.day_of_year / 365.25
    return pd.DataFrame({"start": local.hour, "month_sin": np.sin(year), "month_cos": np.cos(year), "date": local.date})


def hours_since_rain(fell):
    """Hours since the last hour with at least 0.2 mm (the 'dry' edge), counting back from each hour. Missing or never-wet: NaN."""
    vals = fell.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    last = -1
    for i, v in enumerate(vals):
        if np.isnan(v):
            continue
        if v >= 0.2:
            last = i
        if last >= 0:
            out[i] = i - last
    return out


def outings(place, runs, first, grid, station, asked=0):
    """Every outing of each length at one station. Rain stamped at an hour fell in the hour before it."""
    leave = station.index.to_numpy()
    cal = calendar(leave)
    day = ((cal.start >= FIRST_START) & (cal.start <= LAST_START)).to_numpy()
    fell, blew = station.fell, station.blew
    observed = {"fell_last": fell.to_numpy(), "fell_last3": fell.rolling(3, min_periods=1).sum().to_numpy(),
                "fell_last6": fell.rolling(6, min_periods=1).sum().to_numpy(),
                "fell_last12": fell.rolling(12, min_periods=1).sum().to_numpy(),
                "fell_trend": (fell.rolling(3, min_periods=1).sum() - fell.shift(3).rolling(3, min_periods=1).sum()).to_numpy(),
                "hours_since_rain": hours_since_rain(fell), "blew_last": blew.to_numpy()}
    rows = []
    for n in HOURS_OUT:
        ahead = lambda s, n=n: s.rolling(n, min_periods=n).max().shift(-n).to_numpy()  # hours t+1 .. t+n  # noqa: E731
        r = pd.concat([cal, features(leave, n, runs, first, grid, asked)], axis=1)
        r = r.assign(place=place, hours=n, leave=leave, **observed,
                 fell_max=ahead(fell), blew_max=ahead(blew))
        if asked:
            r[OBSERVED_FEATURES] = np.nan  # not measured yet when you ask
        rows.append(r[day])
    t = pd.concat(rows, ignore_index=True).dropna(subset=["fell_max", "pop_max"])
    t["level"] = rain_level(t.fell_max.round(2))
    t["windy"] = np.where(t.blew_max.isna(), np.nan, t.blew_max >= WINDY)
    return t.reset_index(drop=True)


ASK_AHEAD = (6, 12, 18)  # hours ahead, to learn answers for leaving later


def load(data=DATA, asked=(0,)):
    """Outings at every station, asking at the door and, if wanted, some hours before."""
    out = []
    for i, p in enumerate(PLACES):
        f = read_forecasts(sorted(Path(data, "forecasts").glob(f"{p.key}-*.csv")))
        known, station = newest_known(f), read_station(sorted(Path(data, "stations").glob(f"{p.key}-*.json")))
        out += [outings(i, *known, station, a).assign(asked=a) for a in asked]
    return pd.concat(out, ignore_index=True)
