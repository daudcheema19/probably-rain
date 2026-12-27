// Fetches the radar and runs the network away from the page, so nothing freezes.
importScripts('radar.js', 'ort/ort.wasm.min.js');
ort.env.wasm.wasmPaths = new URL('ort/', self.location.href).href;
ort.env.wasm.numThreads = 1;
let session;

onmessage = async ({ data }) => {
  try {
    session ??= ort.InferenceSession.create('radar.onnx', { executionProviders: ['wasm'] });
    const [run, { ms, cuts }] = await Promise.all([session, newest(data)]);
    const pics = new Int32Array(PAST * H * W);
    cuts.forEach((c, i) => pics.set(packed(c), i * H * W));
    const o = await run.run({ pics: new ort.Tensor('int32', pics, [1, PAST, H, W]), flow: new ort.Tensor('float32', motion(cuts), [1, H / 8, W / 8, 2]) });
    postMessage({ ms, chances: o.chances.data, size: o.chances.dims });
  } catch (e) { postMessage({ error: String(e) }); }
};
