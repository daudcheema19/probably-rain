"""The correction: forecast in, honest chances of each rain level and of strong wind out."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .dataset import FEATURES

PARAMS = dict(max_iter=250, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=400, l2_regularization=5.0,
              max_features=0.7, early_stopping=False, random_state=0)


def _fit_rain_and_wind(t, features, params=PARAMS):
    """Three yes/no models for rain at least light, steady and heavy, plus one for strong wind."""
    rain = [HistGradientBoostingClassifier(**params).fit(t[features], t.level >= k) for k in (1, 2, 3)]
    w = t[t.windy.notna()]
    wind = HistGradientBoostingClassifier(**params).fit(w[features], w.windy == 1)
    return rain, wind


class Corrector:
    """Rain and wind models, one set per outing length when per_duration is on.

    A 1-hour outing and a 12-hour one have very different base rates, so a single model had to
    learn that split from the `hours` feature alone. Fitting each length separately costs about
    the same in total (each row is used once either way) and lets every length use its own
    splits. Unseen lengths fall back to the nearest fitted length.
    """

    def __init__(self, features=FEATURES, per_duration=True, params=PARAMS):
        self.features = list(features)
        self.per_duration = per_duration
        self.params = params

    def fit(self, t):
        if not self.per_duration:
            self.rain, self.wind = _fit_rain_and_wind(t, self.features, self.params)
            return self
        self.by_hours = {}
        for h, g in t.groupby("hours", sort=True):
            self.by_hours[int(h)] = _fit_rain_and_wind(g, self.features, self.params)
        return self

    def _models_for(self, hours):
        if hours in self.by_hours:
            return self.by_hours[hours]
        nearest = min(self.by_hours, key=lambda h: (abs(h - hours), h))
        return self.by_hours[nearest]

    def predict(self, t):
        if not self.per_duration:
            at_least = np.column_stack([m.predict_proba(t[self.features])[:, 1] for m in self.rain])
            return levels(at_least), self.wind.predict_proba(t[self.features])[:, 1]
        at_least = np.empty((len(t), 3))
        windy = np.empty(len(t))
        groups = {}
        for pos, h in enumerate(t["hours"]):
            groups.setdefault(int(h), []).append(pos)
        for h, pos in groups.items():
            rain, wind = self._models_for(h)
            sub = t.iloc[pos]
            at_least[pos] = np.column_stack([m.predict_proba(sub[self.features])[:, 1] for m in rain])
            windy[pos] = wind.predict_proba(sub[self.features])[:, 1]
        return levels(at_least), windy


def levels(at_least):
    """Chances of 'at least light/steady/heavy' to chances of each level, never negative."""
    a = np.minimum.accumulate(np.clip(at_least, 0, 1), axis=1)
    return np.column_stack([1 - a[:, 0], a[:, 0] - a[:, 1], a[:, 1] - a[:, 2], a[:, 2]])
