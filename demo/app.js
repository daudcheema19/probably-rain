const $ = (id) => document.getElementById(id);
const FORECAST = 'https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py';
const STATIONS = 'https://api.weather.gc.ca/collections/swob-realtime/items/';
const LIVE_ID = { harbour: 'CWHC', 'sea-island': 'CVVR', 'west-van': 'CWWA' };
const SAY = { nothing: 'Leave it at home.', hood: 'A hood will do.', umbrella: 'Take the umbrella.', jacket: 'Wear the rain jacket.' };
const LEVELS = ['Dry', 'Light rain', 'Steady rain', 'Heavy rain'];
const FIRST = 6, LAST = 20, AHEAD = 18;
const state = { place: 0, leave: null, hours: 2 };
let model, now;
const weather = {};

const pct = (p) => (p < 0.005 ? 'under 1%' : p > 0.995 ? 'over 99%' : `${Math.round(p * 100)}%`);
const iso = (h) => new Date(msOf(h)).toISOString().slice(0, 16) + 'Z';

// Rain in the last three full hours, newest first; blanks where the station hasn't reported.
async function rainJustNow(place) {
  const one = async (h) => {
    const [d, t] = iso(h).slice(0, 16).split('T');
    const r = await fetch(`${STATIONS}${d}-${t.replace(':', '')}-${LIVE_ID[place.key]}-AUTO-swob.xml?f=json`);
    if (!r.ok) return null;
    const v = (await r.json()).properties['pcpn_amt_pst1hr'];
    return known(v) && v !== 'MSNG' ? Math.max(0, Number(v)) : null;
  };
  const v = await Promise.all([0, 1, 2, 3].map((k) => one(now - k).catch(() => null)));
  return v[0] === null ? v.slice(1) : v.slice(0, 3); // this hour's report comes a few minutes late
}

function load(i) {
  const place = model.places[i];
  weather[i] ??= (async () => {
    const q = new URLSearchParams({ station: place.nbm_id, model: 'NBS', sts: iso(now - 26), ets: iso(now + 1), format: 'csv' });
    const [csv, fell] = await Promise.all([fetch(`${FORECAST}?${q}`).then((r) => { if (!r.ok) throw new Error(r.status); return r.text(); }), rainJustNow(place)]);
    return { runs: readForecast(csv), fell };
  })().catch((e) => { delete weather[i]; throw e; });
  return weather[i];
}

function chips(id, options, key) {
  for (const [value, label] of options) {
    const b = Object.assign(document.createElement('button'), { type: 'button', textContent: label });
    b.setAttribute('aria-pressed', String(state[key] === value));
    b.onclick = () => {
      state[key] = value;
      for (const o of $(id).children) o.setAttribute('aria-pressed', String(o === b));
      show();
    };
    $(id).append(b);
  }
}

function leaving() {
  const label = (h) => new Date(msOf(h)).toLocaleTimeString('en-CA', { timeZone: 'America/Vancouver', hour: 'numeric' });
  const today = localParts(now).day;
  for (let h = now; h <= now + AHEAD; h++) {
    const l = localParts(h);
    if (l.hour < FIRST || l.hour > LAST) continue;
    $('leave').add(new Option(h === now ? 'Now' : `${label(h)}${l.day === today ? '' : ' tomorrow'}`, h));
  }
  state.leave = Number($('leave').value);
  $('leave').onchange = () => { state.leave = Number($('leave').value); show(); };
}

let turn = 0;
async function show() {
  const mine = ++turn;
  let w;
  try { w = await load(state.place); } catch { if (mine === turn) fail("Couldn't get the forecast."); return; }
  if (mine !== turn) return;
  const f = features(w.runs, state.leave, state.hours, now, state.leave === now ? w.fell : null);
  if (!f) return fail('No forecast for that yet.');
  const p = predict(model, model.features.map((n) => (n === 'place' ? state.place : f[n])));
  const hate = 0.2 * 10 ** ($('hate').value / 100); // 0.2 to 2; the page opens at 0.5
  const choice = model.choices[decide(model, p, hate)];
  const wet = 1 - p.levels[0], likely = p.levels.indexOf(Math.max(...p.levels.slice(1)));
  document.body.dataset.choice = choice;
  $('guy').innerHTML = drawGuy(choice);
  $('answer').textContent = SAY[choice];
  $('why').textContent = `${pct(wet)} chance of rain`.replace(/^u/, 'U').replace(/^o/, 'O') + (wet >= 0.15 ? `, most likely ${['', 'light', 'steady', 'heavy'][likely]}` : '') + `. Wind up to ${Math.round(f.wind_max)} km/h.`;
  $('bars').innerHTML = LEVELS.map((n, i) => `<div class="bar"><span>${n}</span><span class="track"><i style="width:${(p.levels[i] * 100).toFixed(1)}%"></i></span><b>${pct(p.levels[i])}</b></div>`).join('');
  $('compare').textContent = `Forecast says ${Math.round(f.pop_max)}% · Probably Rain says ${pct(wet)}`;
}

function fail(text) {
  $('answer').textContent = text;
  $('why').textContent = 'Try again in a minute.';
  $('bars').innerHTML = $('compare').textContent = '';
}

(async () => {
  now = hourOf(Date.now());
  $('guy').innerHTML = drawGuy('umbrella');
  try { model = await (await fetch('model.json')).json(); } catch { return fail("The model didn't load."); }
  chips('place', [[0, 'Downtown'], [1, 'Airport'], [2, 'West Van']], 'place');
  chips('hours', [[1, '1 h'], [2, '2 h'], [4, '4 h'], [8, '8 h'], [12, '12 h']], 'hours');
  leaving();
  $('hate').oninput = show;
  show();
})();
