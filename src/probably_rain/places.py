"""The Vancouver weather stations with near-complete hourly rain records."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Place:
    key: str
    name: str
    climate_id: str
    nbm_id: str  # the same station in the US National Blend of Models
    lat: float
    lon: float


PLACES = [
    Place("harbour", "Vancouver Harbour", "1108446", "CWHC", 49.2954, -123.1219),  # rain, no wind
    Place("sea-island", "Sea Island", "1108380", "CYVR", 49.1825, -123.1872),
    Place("west-van", "West Vancouver", "1108824", "CWWA", 49.3471, -123.1934),
]
YEARS = (2020, 2021, 2022, 2023, 2024, 2025, 2026)
