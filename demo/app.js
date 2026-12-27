const $ = (id) => document.getElementById(id);
const FORECAST = 'https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py';
const STATIONS = 'https://api.weather.gc.ca/collections/swob-realtime/items/';
const LIVE_ID = { harbour: 'CWHC', 'sea-island': 'CVVR', 'west-van': 'CWWA' };
const SAY = { nothing: 'Leave it at home.', hood: 'A hood will do.', umbrella: 'Take the umbrella.', jacket: 'Wear the rain jacket.' };
const LEVELS = ['Dry', 'Light rain', 'Steady rain', 'Heavy rain'];
const FIRST = 6, LAST = 20, AHEAD = 18;
const PATIENCE = 8e3, STALE = 10 * 60e3; // how long the first answer waits for the radar, and how old a reading may get
const state = { spot: SPOTS[0][1][0], leave: null, hours: 2 };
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

let radar = null, asked = 0, reading = null, worker = null;

// The latest radar reading, or null. A new one is fetched when the last is stale.
function readRadar() {
  if (reading && Date.now() - asked < STALE) return reading;
  asked = Date.now();
  reading = new Promise((done) => {
    try { worker ??= new Worker('radar-worker.js'); } catch { return done(null); }
    worker.onmessage = ({ data }) => done(data.error ? null : data);
    worker.onerror = () => done(null);
    worker.postMessage(asked);
  }).then((r) => (radar = r));
  return reading;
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

function spots() {
  for (const [group, list] of SPOTS) {
    const g = Object.assign(document.createElement('optgroup'), { label: group });
    for (const s of list) g.append(new Option(s[0], s[0]));
    $('place').append(g);
  }
  $('place').onchange = () => { state.spot = SPOTS.flatMap((s) => s[1]).find((s) => s[0] === $('place').value); show(); };
}

function drawSoon(ahead) {
  $('soon').hidden = !ahead;
  if (!ahead) return;
  $('soon-title').textContent = `Chance of rain, next two hours in ${state.spot[0]}`;
  $('strip').innerHTML = ahead.map((p, i) => `<i style="height:${(p * 100).toFixed(0)}%" title="In ${(i + 1) * 10} minutes: ${pct(p)}"></i>`).join('');
  $('strip').setAttribute('aria-label', [2, 5, 8, 11].map((i) => `in ${(i + 1) * 10} minutes ${pct(ahead[i])}`).join(', '));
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
  const [, lat, lon, station] = state.spot, soon = state.leave === now;
  let w;
  try { w = await load(station); } catch { if (mine === turn) fail("Couldn't get the forecast."); return; }
  if (soon) {
    const r = readRadar();
    const inTime = await Promise.race([r.then(() => true), new Promise((go) => setTimeout(go, PATIENCE, false))]);
    if (!inTime) r.then((late) => { if (late && mine === turn) show(); });
  }
  if (mine !== turn) return;
  const used = soon && radar && Date.now() - radar.ms < 30 * 60e3, ahead = used ? nextTwoHours(radar, lat, lon, Date.now()) : null;
  const f = features(w.runs, state.leave, state.hours, now, state.leave === now ? w.fell : null);
  if (!f) return fail('No forecast for that yet.');
  const p = predict(model, model.features.map((n) => (n === 'place' ? station : f[n])));
  if (ahead && MIX[state.hours]) p.levels = mixIn(p.levels, ahead, state.hours);
  const wait = ahead && state.hours === 1 ? waitFor(ahead) : 0;
  const hate = 0.2 * 10 ** ($('hate').value / 100); // 0.2 to 2; the page opens at 0.5
  const choice = model.choices[decide(model, p, hate)];
  const wet = 1 - p.levels[0], likely = p.levels.indexOf(Math.max(...p.levels.slice(1)));
  document.body.dataset.choice = choice;
  $('guy').innerHTML = drawGuy(choice);
  $('answer').textContent = wait ? `Wait ${wait} minutes.` : SAY[choice];
  drawSoon(ahead);
  $('why').textContent = (wait ? `It should rain less then. Going now? ${SAY[choice]} ` : '') + `${pct(wet)} chance of rain`.replace(/^u/, 'U').replace(/^o/, 'O') + (wet >= 0.15 ? `, most likely ${['', 'light', 'steady', 'heavy'][likely]}` : '') + `. Wind up to ${Math.round(f.wind_max)} km/h.`;
  $('bars').innerHTML = LEVELS.map((n, i) => `<div class="bar"><span>${n}</span><span class="track"><i style="width:${(p.levels[i] * 100).toFixed(1)}%"></i></span><b>${pct(p.levels[i])}</b></div>`).join('');
  $('compare').textContent = `Forecast says ${Math.round(f.pop_max)}% · Probably Rain says ${pct(wet)}`;
}

function fail(text) {
  $('answer').textContent = text;
  $('why').textContent = 'Try again in a minute.';
  $('bars').innerHTML = $('compare').textContent = '';
  drawSoon(null);
}

(async () => {
  now = hourOf(Date.now());
  $('guy').innerHTML = drawGuy('umbrella');
  try { model = await (await fetch('model.json')).json(); } catch { return fail("The model didn't load."); }
  spots();
  chips('hours', [[1, '1 h'], [2, '2 h'], [4, '4 h'], [8, '8 h'], [12, '12 h']], 'hours');
  leaving();
  $('hate').oninput = show;
  show();
})();
