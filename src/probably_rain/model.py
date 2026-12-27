"""The correction: forecast in, honest chances of each rain level and of strong wind out."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .dataset import FEATURES

PARAMS = dict(max_iter=250, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=400, l2_regularization=5.0,
              max_features=0.7, early_stopping=False, random_state=0)


class Corrector:
    """Three yes/no models for rain at least light, steady and heavy, plus one for strong wind."""

    def __init__(self, features=FEATURES):
        self.features = list(features)

    def fit(self, t):
        self.rain = [HistGradientBoostingClassifier(**PARAMS).fit(t[self.features], t.level >= k) for k in (1, 2, 3)]
        w = t[t.windy.notna()]
        self.wind = HistGradientBoostingClassifier(**PARAMS).fit(w[self.features], w.windy == 1)
        return self

    def predict(self, t):
        at_least = np.column_stack([m.predict_proba(t[self.features])[:, 1] for m in self.rain])
        return levels(at_least), self.wind.predict_proba(t[self.features])[:, 1]


def levels(at_least):
    """Chances of 'at least light/steady/heavy' to chances of each level, never negative."""
    a = np.minimum.accumulate(np.clip(at_least, 0, 1), axis=1)
    return np.column_stack([1 - a[:, 0], a[:, 0] - a[:, 1], a[:, 1] - a[:, 2], a[:, 2]])
