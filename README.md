# Probably Rain

Do you need an umbrella in Vancouver right now? It answers with one of four things: leave it at home, wear a hood, take the
umbrella, or wear a rain jacket because the wind would flip the umbrella. For the next hour it can also
tell you to wait. Everything runs in the browser on live weather.

**[Try it](https://daudcheema.com/demos/probably-rain/)** · [How it works](https://daudcheema.com/projects/probably-rain/) · [Roadmap](ROADMAP.md)

## Results

Trained on 2020 to 2025, tested on 128,556 possible outings from 2026 (1 to 12 hours long, at any time of day, at three stations):

| Habit | Caught in the rain | Umbrella or jacket for nothing |
|---|---|---|
| Always take an umbrella | 0.1% | 79.1% |
| Umbrella if the forecast says 50% or more | 0.7% | 9.3% |
| **Probably Rain** | 0.7% | 6.3% |

- **It helps on short outings.** On a one-hour errand it carries something for nothing 4.2% of the time, against 12.3%. At 12 hours the advantage is gone.
- **The percentages hold up better.** When the forecast says about 50% it rained 29% of the time; when this says about 50%, 50%.
- **The outings overlap**, so there are far fewer independent tests than 128,556. Ranges in `results/evaluation.json` come from resampling whole weeks.

## How it works

1. National Blend of Models forecasts are matched with what Environment Canada's stations measured, using only runs that were out before you left.
2. Gradient-boosted trees learn the chance of light, steady and heavy rain in the wettest hour, and of strong wind.
3. A table of how bad each choice is in each kind of weather, plus a carrying cost set by the slider, picks the lowest expected cost. Those numbers are a judgement, not learned.

## Radar

A small U-Net predicts rain up to two hours ahead from four radar images. Trained on 299 days and tested on 55 from 2025 that no
earlier version was tested on, its Brier score at 30 minutes is 0.072, against 0.097 for sliding the clouds forward and 0.107 for assuming
nothing moves. At 60 minutes it is 0.097, against 0.122 and 0.132.

- **Short outings from now** mix it with the corrected forecast. On those days the Brier score for one hour out went from 0.127 to 0.095, and being caught in the rain from 1.2% to 0.4%.
- **Neighbourhoods without a gauge** use the closest match's forecast and the radar overhead. Tested by borrowing between the three stations, that scores 0.113, against 0.158 without radar.
- **"Wait 20 minutes"** appears when waiting should save at least 10 minutes of rain in the next hour out. Rain in that hour fell from 40 minutes to 22, for an average wait of 35. It rained more after 5% of the waits.

`results/nowcast_learned.json` lists every test day, including six from an earlier trial that are left out of these averages. The rest is in `results/advice.json`.

## Run it

```sh
uv sync
uv run python -m probably_rain.download   # forecasts and station records, one request at a time
uv run python -m probably_rain.evaluate   # the 2026 test
uv run python -m probably_rain.export     # the browser model
uv run pytest
CUDA_VISIBLE_DEVICES= python -m probably_rain.replay 0 1   # needs PyTorch and the prepared radar days
uv run python -m probably_rain.advice                      # radar and forecast together, and waiting
python -m probably_rain.export_radar                       # the browser's radar network
python3 -m http.server -d demo
```

## Data

Forecasts are from the US National Weather Service, archived by [Iowa State University](https://mesonet.agron.iastate.edu/mos/). Station records contain
information licensed under the [Environment and Climate Change Canada Data Servers End-use Licence](https://eccc-msc.github.io/open-data/en/licence/). Radar is NOAA MRMS.
