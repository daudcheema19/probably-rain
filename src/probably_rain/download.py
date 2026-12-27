"""Download station records and saved forecasts. Resumable: files that exist are skipped.

python -m probably_rain.download stations
python -m probably_rain.download forecasts   # one request at a time: the archive limits busy visitors
"""

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .places import PLACES, YEARS

DATA = Path("data")
STATIONS_URL = "https://api.weather.gc.ca/collections/climate-hourly/items?"
FORECASTS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?"


def get_json(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.rename(path)


def stations():
    for place in PLACES:
        for year in YEARS:
            path = DATA / "stations" / f"{place.key}-{year}.json"
            if path.exists():
                continue
            q = {"CLIMATE_IDENTIFIER": place.climate_id, "datetime": f"{year}-01-01 00:00:00/{year}-12-31 23:00:00",
                 "limit": 10000, "f": "json", "skipGeometry": "true",
                 "properties": "UTC_DATE,PRECIP_AMOUNT,PRECIP_AMOUNT_FLAG,WIND_SPEED,TEMP"}
            d = get_json(STATIONS_URL + urllib.parse.urlencode(q), 110)
            assert d["numberMatched"] == len(d["features"]), (path, d["numberMatched"], len(d["features"]))
            write(path, json.dumps([f["properties"] for f in d["features"]]))
            print(path, len(d["features"]), flush=True)


def forecasts():
    """National Blend of Models station forecasts, a quarter at a time, one request at a time."""
    today = datetime.now(timezone.utc).date()
    for quarter in pd.period_range(f"{YEARS[0]}Q1", pd.Timestamp(today).to_period("Q"), freq="Q"):
        for place in PLACES:
            path = DATA / "forecasts" / f"{place.key}-{quarter}.csv"
            if path.exists():
                continue
            q = {"station": place.nbm_id, "model": "NBS", "sts": f"{quarter.start_time.date()}T00:00Z",
                 "ets": f"{min(quarter.end_time.date() + timedelta(days=1), today)}T00:00Z", "format": "csv"}
            for wait in (15, 60, 180, None):
                t = time.time()
                try:
                    with urllib.request.urlopen(FORECASTS_URL + urllib.parse.urlencode(q), timeout=170) as r:
                        text = r.read().decode()
                    assert text.startswith("runtime,"), text[:100]
                    break
                except (urllib.error.URLError, TimeoutError, AssertionError) as e:
                    print(path.name, repr(e)[:150], "waiting", wait, flush=True)
                    if wait is None:
                        raise SystemExit("The archive keeps refusing; run again later to continue.")
                    time.sleep(wait)
            write(path, text)
            print(path.name, f"{time.time() - t:.0f}s", text.count("\n") - 1, flush=True)
            time.sleep(4)


if __name__ == "__main__":
    {"stations": stations, "forecasts": forecasts}[sys.argv[1]]()
