// The same steps as src/probably_rain (radar.cut, learn.pack, nowcast.motion), in plain JavaScript.
const BUCKET = 'https://noaa-mrms-pds.s3.amazonaws.com/', PRODUCT = 'CONUS/PrecipRate_00.00/';
const H = 400, W = 600, MISSING = -1, UNKNOWN = 255, WET = 69, PAST = 4, STEP_MS = 600e3;

const inflate = (bytes, kind) => new Blob(Array.isArray(bytes) ? bytes : [bytes]).stream().pipeThrough(new DecompressionStream(kind));

// One US-wide GRIB2 file -> the Vancouver area in tenths of mm/h. The picture inside is a 16-bit PNG; reading stops at the last row needed.
async function cut(gz) {
  const g = new Uint8Array(await new Response(inflate(gz, 'gzip')).arrayBuffer()), v = new DataView(g.buffer);
  let p = 16, grid, pack, png;
  while (p < g.length - 4) {
    const n = v.getUint32(p), s = g[p + 4];
    if (s === 3) grid = { ni: v.getUint32(p + 30), nj: v.getUint32(p + 34), lat: v.getUint32(p + 46) / 1e6, lon: v.getUint32(p + 50) / 1e6 };
    if (s === 5) { const e = (q) => { const x = v.getUint16(q); return x & 0x8000 ? -(x & 0x7fff) : x; }; pack = { kind: v.getUint16(p + 9), base: v.getFloat32(p + 11), two: e(p + 15), ten: e(p + 17), bits: g[p + 19] }; }
    if (s === 7) { png = p + 5; break; }
    p += n;
  }
  if (!pack || pack.kind !== 41 || pack.bits !== 16 || g[png + 28] !== 0) throw new Error('unexpected radar file');
  const top = Math.round((grid.lat + 0.005 - 51) * 100), left = Math.round((-126 - (grid.lon - 360 - 0.005)) * 100);
  const idat = [];
  for (let q = png + 8; q < g.length;) {
    const n = v.getUint32(q), type = String.fromCharCode(...g.subarray(q + 4, q + 8));
    if (type === 'IDAT') idat.push(g.subarray(q + 8, q + 8 + n));
    if (type === 'IEND') break;
    q += 12 + n;
  }
  const size = grid.ni * 2 + 1, need = (left + W) * 2, out = new Int16Array(H * W);
  const scale = (2 ** pack.two / 10 ** pack.ten) * 10, base = (pack.base / 10 ** pack.ten) * 10;
  let row = new Uint8Array(size), have = 0, y = 0, prev = new Uint8Array(need), cur = new Uint8Array(need);
  const line = () => {
    const f = row[0];
    for (let i = 0; i < need; i++) {
      const a = i > 1 ? cur[i - 2] : 0, b = prev[i];
      let add = 0;
      if (f === 1) add = a;
      else if (f === 2) add = b;
      else if (f === 3) add = (a + b) >> 1;
      else if (f === 4) { const c = i > 1 ? prev[i - 2] : 0, t = a + b - c, pa = Math.abs(t - a), pb = Math.abs(t - b), pc = Math.abs(t - c); add = pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      cur[i] = row[i + 1] + add;
    }
    if (y >= top) for (let x = 0; x < W; x++) {
      const k = (left + x) * 2, mm = base + ((cur[k] << 8) | cur[k + 1]) * scale;
      out[(y - top) * W + x] = mm < 0 ? MISSING : Math.min(Math.round(mm), 30000);
    }
    [prev, cur] = [cur, prev];
    y++;
  };
  const reader = inflate(idat, 'deflate').getReader();
  while (y < top + H) {
    const { value, done } = await reader.read();
    if (done) throw new Error('radar file cut short');
    for (let i = 0; i < value.length && y < top + H;) {
      const n = Math.min(size - have, value.length - i);
      row.set(value.subarray(i, i + n), have);
      have += n; i += n;
      if (have === size) { line(); have = 0; }
    }
  }
  reader.cancel().catch(() => {});
  return out;
}

const PICTURE = Uint8Array.from({ length: 30001 }, (_, v) => Math.min(255, Math.fround(Math.log1p(v / 2) / Math.log1p(100) * 255)));
const picture = (a) => Uint8Array.from(a, (v) => (v === MISSING ? 0 : PICTURE[v]));
const packed = (a) => Uint8Array.from(a, (v) => (v === MISSING ? UNKNOWN : v >= 5 ? Math.max(WET, Math.min(PICTURE[v], 254)) : Math.min(PICTURE[v], WET - 1)));

function kernel(sigma, size) {
  const k = Array.from({ length: size }, (_, i) => Math.exp(-((i - (size - 1) / 2) ** 2) / (2 * sigma * sigma))), s = k.reduce((a, b) => a + b);
  return k.map((x) => x / s);
}

// Blur both ways. Edges: mirrored, or nothing beyond them.
function blur(a, h, w, k, mirror) {
  const r = (k.length - 1) / 2, mid = new Float64Array(h * w), out = new Float64Array(h * w);
  const at = (i, n) => (i >= 0 && i < n ? i : !mirror ? -1 : i < 0 ? -i : 2 * n - 2 - i);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let s = 0; for (let j = -r; j <= r; j++) { const i = at(x + j, w); if (i >= 0) s += k[j + r] * a[y * w + i]; } mid[y * w + x] = s; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let s = 0; for (let j = -r; j <= r; j++) { const i = at(y + j, h); if (i >= 0) s += k[j + r] * mid[i * w + x]; } out[y * w + x] = s; }
  return out;
}

// How far the rain moves in ten minutes, at every eighth square: Float32Array of 50 x 75 x [right, down].
function motion(cuts) {
  const h = H / 2, w = W / 2, tile = 32, far = 12, stride = 16, rows = Math.floor(h / stride), cols = Math.floor(w / stride);
  const soft = kernel(1.5, 11);
  const small = cuts.map((c) => {
    const p = picture(c), s = new Float32Array(h * w);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = (y * W + x) * 2; s[y * w + x] = (p[i] + p[i + 1] + p[i + W] + p[i + W + 1] + 2) >> 2; }
    return Float32Array.from(blur(s, h, w, soft, true), Math.round);
  });
  const tx = new Float64Array(rows * cols), ty = new Float64Array(rows * cols), weight = new Float64Array(rows * cols), T = new Float32Array(tile * tile);
  for (let n = 0; n + 1 < small.length; n++) {
    const a = small[n], b = small[n + 1];
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const y = Math.min(r * stride, h - tile), x = Math.min(c * stride, w - tile), N = tile * tile;
      let mean = 0, varT = 0;
      for (let i = 0; i < tile; i++) for (let j = 0; j < tile; j++) mean += T[i * tile + j] = a[(y + i) * w + x + j];
      mean /= N;
      for (let i = 0; i < N; i++) { T[i] -= mean; varT += T[i] * T[i]; }
      const std = Math.sqrt(varT / N);
      if (std < 6) continue;
      const y0 = Math.max(y - far, 0), x0 = Math.max(x - far, 0), mh = Math.min(y + tile + far, h) - y0 - tile + 1, mw = Math.min(x + tile + far, w) - x0 - tile + 1;
      const m = new Float64Array(mh * mw);
      let best = -2, my = 0, mx = 0;
      for (let u = 0; u < mh; u++) for (let v = 0; v < mw; v++) {
        let dot = 0, s = 0, ss = 0;
        for (let i = 0; i < tile; i++) for (let j = 0, q = (y0 + u + i) * w + x0 + v, t = i * tile; j < tile; j++) { const z = b[q + j]; dot += z * T[t + j]; s += z; ss += z * z; }
        const spread = ss - (s * s) / N, score = spread > 1e-3 ? dot / Math.sqrt(spread * varT) : 0;
        m[u * mw + v] = score;
        if (score > best) { best = score; my = u; mx = v; }
      }
      if (best < 0.6) continue;
      let dx = mx - (x - x0), dy = my - (y - y0);
      if (mx > 0 && mx < mw - 1 && my > 0 && my < mh - 1) {
        const i = my * mw + mx, l = m[i - 1], u = m[i - mw], rt = m[i + 1], d = m[i + mw];
        dx += (rt - l) / (2 * (2 * best - l - rt) + 1e-6);
        dy += (d - u) / (2 * (2 * best - u - d) + 1e-6);
      }
      const trust = (best - 0.6) * Math.min(std, 40) * (Math.abs(dx) + Math.abs(dy) < 0.2 ? 0.1 : 1), i = r * cols + c;
      tx[i] += trust * dx * 2; ty[i] += trust * dy * 2; weight[i] += trust;
    }
  }
  const near = kernel(0.9375, 9), wide = kernel(3.75, 31), both = (f) => { const a = blur(f, rows, cols, near), b = blur(f, rows, cols, wide); return a.map((v, i) => v + 0.05 * b[i]); };
  const sw = both(weight), fx = both(tx).map((v, i) => v / (sw[i] + 1e-6)), fy = both(ty).map((v, i) => v / (sw[i] + 1e-6));
  const out = new Float32Array(50 * 75 * 2);
  for (let i = 0; i < 50; i++) for (let j = 0; j < 75; j++) {
    const y = Math.min(Math.max((i * 8 + 0.5) * rows / H - 0.5, 0), rows - 1), x = Math.min(Math.max((j * 8 + 0.5) * cols / W - 0.5, 0), cols - 1);
    const a = Math.min(Math.floor(y), rows - 2), b = Math.min(Math.floor(x), cols - 2), p = y - a, q = x - b;
    const mix = (f) => (1 - p) * ((1 - q) * f[a * cols + b] + q * f[a * cols + b + 1]) + p * ((1 - q) * f[(a + 1) * cols + b] + q * f[(a + 1) * cols + b + 1]);
    out[(i * 75 + j) * 2] = mix(fx); out[(i * 75 + j) * 2 + 1] = mix(fy);
  }
  return out;
}

// The newest image and the ones 10, 20 and 30 minutes before it, oldest first. A new one comes every two minutes.
async function newest(nowMs) {
  const name = (ms) => { const s = new Date(ms).toISOString().replace(/[-:]/g, ''); return `${PRODUCT}${s.slice(0, 8)}/MRMS_PrecipRate_00.00_${s.slice(0, 8)}-${s.slice(9, 15)}.grib2.gz`; };
  const r = await fetch(`${BUCKET}?list-type=2&prefix=${PRODUCT}&start-after=${name(nowMs - 60 * 60e3)}`);
  if (!r.ok) throw new Error(`radar list ${r.status}`);
  const files = [...(await r.text()).matchAll(/<Key>([^<]+_(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d)\.grib2\.gz)<\/Key>/g)].map((m) => ({ key: m[1], ms: Date.UTC(m[2], m[3] - 1, m[4], m[5], m[6], m[7]) }));
  const last = files.at(-1);
  if (!last || nowMs - last.ms > 20 * 60e3) throw new Error('radar is late');
  const wanted = [3, 2, 1, 0].map((k) => files.reduce((a, b) => (Math.abs(b.ms - last.ms + k * STEP_MS) < Math.abs(a.ms - last.ms + k * STEP_MS) ? b : a)));
  if (wanted.some((f, i) => Math.abs(f.ms - last.ms + (3 - i) * STEP_MS) > 150e3)) throw new Error('radar has a gap');
  const cuts = await Promise.all(wanted.map(async (f) => { const q = await fetch(BUCKET + f.key); if (!q.ok) throw new Error(`radar ${q.status}`); return cut(await q.arrayBuffer()); }));
  return { ms: last.ms, cuts };
}
