# Radar ideas tried and dropped

Tested on January 1, 2027. None of them helped, so the radar network and how it is mixed with the forecast stay as they were. Errors are Brier scores: lower is better.

## Counting rainy squares double when training

Worse. Both versions had the same starting seed, learning days and 8,000 training steps, and were scored on the 15 held-back learning days.

| | Plain | Double weight |
|---|---|---|
| Error, averaged over 10 to 120 minutes ahead | 0.0637 | 0.0692 |
| Average chance of rain given | 22.3% | 26.9% |
| How often it rained | 22.5% | 22.5% |

Double weight was worse on 14 of the 15 days, because it overstates the chance of rain. With that undone by formula it scores 0.0640, so it learned nothing extra. This was one training run of each; the 2025 test days were not used.

## Telling "no measurement" apart from "dry"

Not worth having. In a third of the learning days, 0.001% of squares had no measurement, and almost none of those were near the city. The 2025 test days had none. It would also stop the published network's weights from loading. It was ruled out on those counts, not by training with and without it.

## Mixing in more than the radar's peak

No clear gain. Fitted on the 15 held-back learning days and tested on 55 days from 2025. The richer mix used ten inputs: the forecast's chance of rain, six summaries of the radar over the outing, the published chance and amount, and recent rain.

| Outing | Peak only (used now) | Richer mix | Gain, with 95% range over days |
|---|---|---|---|
| 1 hour | 0.0953 | 0.0951 | 0.0003 (-0.0022 to 0.0026) |
| 2 hours | 0.1017 | 0.1011 | 0.0006 (-0.0019 to 0.0031) |
