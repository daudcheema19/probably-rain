"""Turn chances of rain and wind into one answer: nothing, hood, umbrella or jacket.

The numbers below are judgement calls, written down here on purpose; the model does not learn them.
Every cost is measured against 1.0 = caught in steady rain (1 to 4 mm in an hour) with nothing.
"""

import numpy as np

CHOICES = ["nothing", "hood", "umbrella", "jacket"]

# The wettest hour while you're out, in mm.
RAIN_LEVELS = ["dry", "light", "steady", "heavy"]
RAIN_EDGES = [0.2, 1.0, 4.0]
# Average wind over an hour. Stations report no gusts; at 30 km/h average, gusts usually flip umbrellas.
WINDY = 30.0

# How wet you get: rows are choices, columns are rain levels.
WET_CALM = np.array([
    [0.0, 0.25, 1.00, 1.60],
    [0.0, 0.05, 0.50, 1.10],
    [0.0, 0.00, 0.10, 0.35],
    [0.0, 0.00, 0.10, 0.25],
])
WET_WINDY = np.array([
    [0.0, 0.25, 1.00, 1.60],
    [0.0, 0.08, 0.60, 1.20],
    [0.0, 0.20, 0.80, 1.40],  # it flips
    [0.0, 0.02, 0.15, 0.35],
])
# How annoying it is to have it with you, whatever the weather. The slider scales this.
CARRY = np.array([0.0, 0.03, 0.10, 0.14])


def rain_level(mm):
    """0 dry, 1 light, 2 steady, 3 heavy."""
    return np.digitize(mm, RAIN_EDGES)


def expected_costs(p_rain, p_windy, hate_carrying=1.0):
    """p_rain: (n, 4) chance of each rain level; p_windy: (n,). Returns (n, 4 choices)."""
    p_rain, p_windy = np.atleast_2d(p_rain), np.atleast_1d(p_windy)[:, None]
    wet = (1 - p_windy) * (p_rain @ WET_CALM.T) + p_windy * (p_rain @ WET_WINDY.T)
    return wet + hate_carrying * CARRY


def decide(p_rain, p_windy, hate_carrying=1.0):
    """The choice with the lowest expected cost, as an index into CHOICES."""
    return expected_costs(p_rain, p_windy, hate_carrying).argmin(axis=1)


def actual_cost(choice, level, windy, hate_carrying=1.0):
    """What a choice cost once the weather is known. Returns (total, wetness only)."""
    wet = np.where(windy, WET_WINDY[choice, level], WET_CALM[choice, level])
    return wet + hate_carrying * CARRY[choice], wet
