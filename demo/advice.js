// The same steps as src/probably_rain/advice.py. The network's image covers Metro Vancouver, one square per 0.01 degree.
const LEADS = [10, 20, 30, 40, 50, 60, 90, 120], TOP = 154, LEFT = 265; // where the city starts in the whole picture (nowcast.CITY)
const MIX = { 1: [0.436, 0.778, 0.543], 2: [0.762, 0.723, 0.627] }; // hours out -> how much the forecast and the radar each count
const OUT = 60, WAIT_COST = 0.4, WORTH = 10;

const SPOTS = [ // name, latitude, longitude, the station whose forecast it uses
  ['Vancouver', [
    ['Downtown', 49.2954, -123.1219, 0], ['Commercial Drive', 49.2695, -123.0697, 0], ['Hastings-Sunrise', 49.2810, -123.0400, 0], ['Kerrisdale', 49.2340, -123.1560, 1], ['Killarney', 49.2180, -123.0370, 1], ['Kitsilano', 49.2680, -123.1650, 0],
    ['Main Street', 49.2480, -123.1010, 0], ['Marpole', 49.2110, -123.1300, 1], ['Mount Pleasant', 49.2630, -123.1000, 0], ['UBC', 49.2606, -123.2460, 0], ['West End', 49.2870, -123.1340, 0]]],
  ['Nearby', [
    ['Airport', 49.1825, -123.1872, 1], ['Burnaby Mountain', 49.2780, -122.9200, 0], ['Coquitlam', 49.2780, -122.7950, 0], ['Metrotown', 49.2270, -123.0030, 0], ['New Westminster', 49.2050, -122.9110, 1], ['North Vancouver', 49.3200, -123.0720, 2],
    ['Port Moody', 49.2790, -122.8310, 0], ['Richmond', 49.1670, -123.1370, 1], ['Surrey', 49.1890, -122.8480, 1], ['West Vancouver', 49.3471, -123.1934, 2]]],
];

// Chance of rain at a place, `minutes` after now. The image is a few minutes old, so it is read a little further ahead.
function radarChance(radar, lat, lon, minutes, nowMs) {
  const [, h, w] = radar.size, r = Math.floor((51 - lat) * 100) - TOP, c = Math.floor((lon + 126) * 100) - LEFT;
  const at = (k) => radar.chances[(k * h + r) * w + c], m = Math.min(Math.max(minutes + (nowMs - radar.ms) / 60e3, LEADS[0]), LEADS.at(-1));
  const k = Math.min(LEADS.findIndex((l) => l >= m), LEADS.length - 1) || 1, p = (m - LEADS[k - 1]) / (LEADS[k] - LEADS[k - 1]);
  return at(k - 1) * (1 - p) + at(k) * p;
}
const nextTwoHours = (radar, lat, lon, nowMs) => Array.from({ length: 12 }, (_, i) => radarChance(radar, lat, lon, (i + 1) * 10, nowMs));

// Forecast levels with the radar mixed in, for one or two hours out from now.
function mixIn(levels, ahead, hours) {
  const logit = (p) => { const q = Math.min(Math.max(p, 0.003), 0.997); return Math.log(q / (1 - q)); };
  const [a, b, c] = MIX[hours], wet = 1 - levels[0], rain = 1 / (1 + Math.exp(-(a + b * logit(wet) + c * logit(Math.max(...ahead.slice(0, hours * 6))))));
  return [1 - rain, ...levels.slice(1).map((p) => p * rain / Math.max(wet, 1e-9))];
}

// Minutes to wait before an hour out, or 0.
function waitFor(ahead) {
  const k = OUT / 10, rain = Array.from({ length: 13 - k }, (_, d) => ahead.slice(d, d + k).reduce((a, b) => a + b, 0) * 10);
  const cost = rain.map((r, d) => r + WAIT_COST * 10 * d), best = cost.indexOf(Math.min(...cost));
  return rain[0] - rain[best] >= WORTH ? best * 10 : 0;
}
