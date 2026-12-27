"""Radar images around Vancouver, cut out of the US MRMS archive.

python -m probably_rain.radar days       # choose the rainy days: the first 20 were the trial
python -m probably_rain.radar download   # one image every 10 minutes; the full US image is never saved
"""

import gzip
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import read_station
from .download import DATA

BUCKET = "https://noaa-mrms-pds.s3.amazonaws.com/"
PRODUCT = "CONUS/PrecipRate_00.00"
NORTH, SOUTH, WEST, EAST = 51.0, 47.0, -126.0, -120.0  # 400 x 600 squares of 0.01 degrees, about 1 km
STEP = 10  # minutes
DAYS_FILE = Path("radar_days.json")
MISSING = -1


def choose_days(train=299, test=61, seed=0, trial=(14, 6)):
    """Random days from those with at least 3 wet hours downtown: 2021 to 2024 to learn from, 2025 to test on. 2026 stays untouched."""
    s = read_station(sorted((DATA / "stations").glob("harbour-*.json")))
    utc = pd.Timestamp("2020-01-01") + pd.to_timedelta(s.index - 1, unit="h")  # the hour the rain fell in
    wet = (s.fell >= 0.2).groupby(utc.date).sum()
    wet = wet[wet >= 3]
    year = np.array([d.year for d in wet.index])
    r = np.random.default_rng(seed)
    pick = lambda days, n: sorted(str(d) for d in r.choice(sorted(days), n, replace=False))  # noqa: E731
    pool = {"train": wet.index[(year >= 2021) & (year <= 2024)], "test": wet.index[year == 2025]}
    first = {k: pick(pool[k], n) for k, n in zip(pool, trial)}
    return {k: sorted(first[k] + pick({d for d in pool[k] if str(d) not in first[k]}, n - len(first[k]))) for k, n in zip(pool, (train, test))}


def fetch(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=40) as r:
                return r.read()
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(2 * 2**k)


def cut(raw):
    """One full image to the Vancouver area in tenths of mm/h, north at the top. Blank squares are MISSING."""
    import eccodes as e
    g = e.codes_new_from_message(gzip.decompress(raw))
    try:
        ni, nj = e.codes_get(g, "Ni"), e.codes_get(g, "Nj")
        top = e.codes_get(g, "latitudeOfFirstGridPointInDegrees") + 0.005  # outer edges of the image
        left = e.codes_get(g, "longitudeOfFirstGridPointInDegrees") - 360 - 0.005
        v = e.codes_get_values(g).reshape(nj, ni)
    finally:
        e.codes_release(g)
    r, c = round((top - NORTH) * 100), round((WEST - left) * 100)
    v = v[r:r + round((NORTH - SOUTH) * 100), c:c + round((EAST - WEST) * 100)]
    return np.where(v < 0, MISSING, np.minimum(np.round(v * 10), 30000)).astype(np.int16)


def square(lat, lon):
    """Row and column of a place in a cut image."""
    return int((NORTH - lat) * 100), int((lon - WEST) * 100)


def download_day(day):
    path = DATA / "radar" / f"{day}.npz"
    if path.exists():
        return
    t0, d = time.time(), day.replace("-", "")
    keys = re.findall("<Key>([^<]+)", fetch(f"{BUCKET}?list-type=2&prefix={PRODUCT}/{d}/&max-keys=1000").decode())
    at = {}
    for k in keys:
        h, m, s = (int(x) for x in re.search(r"-(\d\d)(\d\d)(\d\d)\.grib2", k).groups())
        at[round(h * 60 + m + s / 60)] = k
    frames, size = np.full((1440 // STEP, 400, 600), MISSING, np.int16), 0

    def one(i):
        k = next((at[i * STEP + j] for j in (0, 1, -1, 2, -2) if i * STEP + j in at), None)
        if k is None:
            return 0
        raw = fetch(BUCKET + k)
        frames[i] = cut(raw)
        return len(raw)

    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(one, range(len(frames))))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, rain=frames)
    tmp.rename(path)
    print(day, "images", sum(x > 0 for x in got), f"downloaded {sum(got) / 1e6:.0f} MB, kept {path.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "days":
        DAYS_FILE.write_text(json.dumps(choose_days(), indent=1))
        print(DAYS_FILE.read_text())
    else:
        days = json.loads(DAYS_FILE.read_text())
        failed = []
        with ProcessPoolExecutor(2) as pool:
            jobs = {pool.submit(download_day, d): d for d in days["train"] + days["test"]}
            for job in as_completed(jobs):
                if job.exception():
                    failed.append(jobs[job])
                    print(jobs[job], "failed:", repr(job.exception())[:150], flush=True)
        print("done;", len(failed), "failed, run again to retry them", flush=True)
