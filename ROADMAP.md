# Roadmap

Ideas, not built yet. The next big one is answering anywhere, not only in Metro Vancouver.

## What ties it to Vancouver

- **The model** learned from three stations (Vancouver Harbour, Sea Island, West Vancouver), and which station it is counts as one of its inputs.
- **The forecasts and rain reports** are fetched for those same stations.
- **Times** are Vancouver's.
- **The radar network** was trained on a box around Vancouver, and its images only cover the US and southern Canada.

## Options

| | Covers | Work | Catch |
|---|---|---|---|
| 1. More local stations | More of BC | Small | Still a fixed list |
| 2. A standard forecast with the same decision rule | Nearly anywhere | Medium | Less accurate than the trained model |
| 3. One model trained on many cities | Nearly anywhere | Large | Might not beat option 2 in a new city |

Option 2 should be a fair start. On the 2026 Vancouver test, with the same carrying cost for both:

| | Caught in the rain | Umbrella or jacket for nothing |
|---|---|---|
| Forecast as published + our decision rule | 1.0% | 7.2% |
| Probably Rain | 0.7% | 6.3% |

That is the National Blend of Models in one city. Another forecast, or another climate, could do better or worse.

## Plan

1. **Any location, standard forecast.** Keep the trained model in Metro Vancouver. Elsewhere, use a forecast for the exact spot, such as
   [Open-Meteo](https://open-meteo.com/) (its free tier is for non-commercial use), with the same decision rule. Say on screen which of the two is
   answering. Use the local time zone.
   *Done when* it has been scored against station records in a few cities with different climates.
2. **One model for many cities.** Replace the station input with things any place has, such as its usual rainfall and its height, and train on stations in many climates.
   *Done when* it beats step 1 in cities it never saw in training, in a later year. If it doesn't, keep step 1.
3. **Radar elsewhere.** Test the radar network in other cities its images cover before using it there. Everywhere else, go without.

For the iPhone app, the widget would also need permission to use the phone's location, and a saved place to fall back on.
