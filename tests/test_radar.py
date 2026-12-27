from probably_rain.places import PLACES
from probably_rain.radar import EAST, NORTH, SOUTH, WEST, square


def test_square_finds_corners_and_places():
    assert square(NORTH - 0.001, WEST + 0.001) == (0, 0)
    assert square(SOUTH + 0.001, EAST - 0.001) == (399, 599)
    for p in PLACES:
        r, c = square(p.lat, p.lon)
        assert abs(NORTH - (r + 0.5) / 100 - p.lat) <= 0.0051 and abs(WEST + (c + 0.5) / 100 - p.lon) <= 0.0051
