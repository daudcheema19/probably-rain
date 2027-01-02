// The same steps as src/probably_rain (dataset.features, model.predict, decide), in plain JavaScript. Times are hours since 2020 UTC.
const T0 = Date.UTC(2020, 0, 1), HOUR = 3600e3, STEPS = 16;
const hourOf = (ms) => Math.floor((ms - T0) / HOUR);
const msOf = (h) => T0 + h * HOUR;
const known = (v) => v !== null && v !== undefined && !Number.isNaN(v);

// CSV from the forecast archive -> [{run, at: Map(hour -> fields)}], oldest first.
function readForecast(csv) {
  const lines = csv.trim().split('\n'), head = lines[0].split(','), col = (n) => head.indexOf(n);
  const time = (s) => Math.round((Date.parse(s.trim().replace(' ', 'T').slice(0, 16) + 'Z') - T0) / HOUR);
  const scale = { p06: 1, q06: 0.254, wsp: 1.852, gst: 1.852, tmp: 1, dpt: 1, sky: 1, vis: 1 }, runs = new Map();
  for (const line of lines.slice(1)) {
    const c = line.split(','), run = time(c[col('runtime')]), at = time(c[col('ftime')]), row = {};
    for (const f in scale) { const v = c[col(f)]; row[f] = v === '' || v === undefined ? null : Number(v) * scale[f]; }
    if (!runs.has(run)) runs.set(run, new Map());
    runs.get(run).set(at, row);
  }
  return [...runs].map(([run, at]) => ({ run, at })).sort((a, b) => a.run - b.run);
}

// One field at a 3-hour mark, from run i or, where that is blank, the runs before it.
function valueAt(runs, i, mark, field) {
  const k = mark - Math.floor(runs[i].run / 3);
  if (k < 0 || k >= STEPS) return null;
  for (let j = i; j >= 0; j--) {
    if (mark - Math.floor(runs[j].run / 3) >= STEPS) return null;
    const row = runs[j].at.get(mark * 3);
    if (row && known(row[field])) return row[field];
  }
  return null;
}

// Features for one outing, or null without a forecast for all of it. `newest` is the last run hour that may be used.
function features(runs, leave, n, newest, fell) {
  let i = -1;
  runs.forEach((r, j) => { if (r.run <= newest) i = j; });
  if (i < 0) return null;
  const all = (from, to, field) => { const v = []; for (let m = from; m <= to; m++) { const x = valueAt(runs, i, m, field); if (x !== null) v.push(x); } return v; };
  const max = (v) => (v.length ? Math.max(...v) : null), min = (v) => (v.length ? Math.min(...v) : null);
  const sum = (v) => v.reduce((a, b) => a + b, 0), mean = (v) => (v.length ? sum(v) / v.length : null);
  const b0 = Math.floor(leave / 6) + 1, b1 = Math.floor((leave + n - 1) / 6) + 1, pop = [], amount = [], amountAll = [];
  for (let b = b0; b <= b1; b++) {
    const p = valueAt(runs, i, b * 2, 'p06'), q = valueAt(runs, i, b * 2, 'q06');
    if (p === null) return null;
    pop.push(p); amountAll.push(q); if (q !== null) amount.push(q);
  }
  const m0 = Math.floor(leave / 3), m1 = Math.ceil((leave + n) / 3), gaps = [];
  for (let m = m0; m <= m1; m++) { const t = valueAt(runs, i, m, 'tmp'), d = valueAt(runs, i, m, 'dpt'); if (t !== null && d !== null) gaps.push(t - d); }
  const local = localParts(leave), year = (2 * Math.PI * local.dayOfYear) / 365.25;
  return {
    hours: n, start: local.hour, month_sin: Math.sin(year), month_cos: Math.cos(year),
    pop_max: max(pop), pop_mean: mean(pop), pop_before: valueAt(runs, i, (b0 - 1) * 2, 'p06'), pop_after: valueAt(runs, i, (b1 + 1) * 2, 'p06'),
    pop_first: pop[0], pop_last: pop[pop.length - 1],
    amount_max: max(amount), amount_sum: sum(amount), amount_first: amountAll[0], amount_last: amountAll[amountAll.length - 1],
    wind_max: max(all(m0, m1, 'wsp')), gust_max: max(all(m0, m1, 'gst')),
    wind_first: valueAt(runs, i, m0, 'wsp'), gust_first: valueAt(runs, i, m0, 'gst'),
    temp_mean: mean(all(m0, m1, 'tmp')), dew_gap: mean(gaps), sky_max: max(all(m0, m1, 'sky')), sky_min: min(all(m0, m1, 'sky')),
    vis_min: min(all(m0, m1, 'vis')), lead: leave - runs[i].run,
    fell_last: fell ? fell[0] : null, fell_last3: fell && known(fell[0]) ? sum(fell.filter(known)) : null,
  };
}

const clock = new Intl.DateTimeFormat('en-CA', { timeZone: 'America/Vancouver', year: 'numeric', month: 'numeric', day: 'numeric', hour: 'numeric', hourCycle: 'h23' });
function localParts(h) {
  const p = Object.fromEntries(clock.formatToParts(new Date(msOf(h))).map((x) => [x.type, Number(x.value)]));
  return { ...p, dayOfYear: Math.round((Date.UTC(p.year, p.month - 1, p.day) - Date.UTC(p.year, 0, 1)) / 864e5) + 1 };
}

function chance(m, row) {
  let s = m.base;
  for (const t of m.trees) {
    let i = 0;
    while (typeof t[i] !== 'number') { const [f, th, blankLeft, l, r] = t[i], x = row[f]; i = (known(x) ? x <= th : blankLeft) ? l : r; }
    s += t[i];
  }
  return 1 / (1 + Math.exp(-s));
}

// Chances of dry, light, steady and heavy rain, and of strong wind.
function predict(model, row) {
  const a = model.rain.map((m) => chance(m, row));
  a[1] = Math.min(a[0], a[1]); a[2] = Math.min(a[1], a[2]);
  return { levels: [1 - a[0], a[0] - a[1], a[1] - a[2], a[2]], windy: chance(model.wind, row) };
}

function decide(model, { levels, windy }, hate) {
  const dot = (r) => r.reduce((s, x, i) => s + x * levels[i], 0);
  const cost = model.carry.map((c, i) => (1 - windy) * dot(model.wet_calm[i]) + windy * dot(model.wet_windy[i]) + hate * c);
  return cost.indexOf(Math.min(...cost));
}
