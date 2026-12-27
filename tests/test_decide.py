import numpy as np

from probably_rain.decide import CHOICES, actual_cost, decide, rain_level


def pick(rain, windy=0.0, hate=1.0):
    return CHOICES[decide(np.array([rain]), np.array([windy]), hate)[0]]


def test_certain_weather_gives_the_obvious_answer():
    assert pick([1, 0, 0, 0]) == "nothing"
    assert pick([0, 1, 0, 0]) == "hood"
    assert pick([0, 0, 1, 0]) == "umbrella"
    assert pick([0, 0, 1, 0], windy=1) == "jacket"
    assert pick([0, 0, 0, 1], windy=1) == "jacket"


def test_small_chance_is_not_worth_carrying_for():
    assert pick([0.97, 0.02, 0.01, 0]) == "nothing"


def test_hating_umbrellas_only_ever_makes_you_carry_less():
    rain = np.random.default_rng(0).dirichlet([3, 1, 1, 0.3], 500)
    windy = np.random.default_rng(1).uniform(0, 1, 500)
    order = np.array([0, 1, 2, 3])
    before = order[decide(rain, windy, 0.5)]
    after = order[decide(rain, windy, 3.0)]
    assert (after <= before).all()


def test_rain_level_edges():
    assert rain_level(np.array([0, 0.1, 0.2, 0.9, 1.0, 3.9, 4.0])).tolist() == [0, 0, 1, 1, 2, 2, 3]


def test_deciding_with_hindsight_is_never_beaten():
    level = np.repeat(np.arange(4), 2)
    windy = np.tile([False, True], 4)
    best = actual_cost(decide(np.eye(4)[level], windy.astype(float)), level, windy)[0]
    for c in range(4):
        assert (best <= actual_cost(np.full(8, c), level, windy)[0] + 1e-9).all()
