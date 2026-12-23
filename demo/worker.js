// Runs BHOLE off the main thread, so the page never freezes.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1;

const REPO = "https://huggingface.co/N0t-Harshil/BHOLE/resolve/main/";
const NETS = ["g2p_encoder", "g2p_decoder", "tts_encoder", "tts_decoder"], CODE = ["__init__", "g2p", "onnx_tts", "text", "verbalize"];
let done = 0;
const step = (p) => p.then((v) => { postMessage({ type: "progress", value: ++done / 13 }); return v; });
const get = async (url) => { const r = await fetch(url); if (!r.ok) throw new Error(`${r.status} while loading ${url.split("/").pop()}`); return r; };

const ready = (async () => {
  const [py, nets, code, lexicon, meta, engine] = await Promise.all([
    step(loadPyodide({ packages: ["numpy"] })),
    Promise.all(NETS.map((n) => step(get(`${REPO}tts_onnx/${n}.onnx`).then((r) => r.arrayBuffer()).then((b) => ort.InferenceSession.create(b))))),
    Promise.all(CODE.map((n) => step(get(`${REPO}bhole/${n}.py`).then((r) => r.text())))),
    step(get(`${REPO}tts_onnx/lexicon.gz`).then((r) => r.arrayBuffer())),
    step(get(`${REPO}tts_onnx/tts.json`).then((r) => r.json())),
    step(get("engine.py").then((r) => r.text())),
  ]);
  const session = Object.fromEntries(NETS.map((n, i) => [n, nets[i]])), Typed = { int64: BigInt64Array, float32: Float32Array };
  // feeds: [[name, dtype, dims, bytes], ...] -> [[dims, bytes], ...]
  self.runNet = async (name, feeds) => {
    const input = {};
    for (const [key, type, dims, bytes] of feeds) input[key] = new ort.Tensor(type, new Typed[type](bytes.slice().buffer), dims);
    const s = session[name], out = await s.run(input);
    return s.outputNames.map((k) => [Array.from(out[k].dims), new Uint8Array(out[k].data.buffer, out[k].data.byteOffset, out[k].data.byteLength)]);
  };
  py.FS.mkdir("bhole");
  CODE.forEach((n, i) => py.FS.writeFile(`bhole/${n}.py`, code[i]));
  py.FS.writeFile("engine.py", engine);
  py.FS.writeFile("lexicon.gz", new Uint8Array(lexicon));
  py.globals.set("max_len", meta.g2p_max_len);
  await py.runPythonAsync(`
import sys; sys.path.insert(0, ".")
import numpy as np, js
from pyodide.ffi import to_js
import engine
async def run(name, feeds):
    out = await js.runNet(name, to_js([[k, str(v.dtype), list(v.shape), v.tobytes()] for k, v in feeds.items()]))
    return [np.frombuffer(b.to_bytes(), np.float32).reshape(d.to_py()) for d, b in out]
tts = engine.BrowserTTS(open("lexicon.gz", "rb").read(), max_len, run)
async def say(text, spk, speed):
    return to_js(await tts.say(text, spk, speed))
`);
  return { say: py.globals.get("say"), pieces: (t) => { const p = py.globals.get("engine").pieces(t), a = p.toJs(); p.destroy(); return a; } };
})();
ready.then(() => postMessage({ type: "ready" }), (e) => postMessage({ type: "failed", message: String(e.message || e) }));

self.onmessage = async ({ data: { text, spk, speed } }) => {
  try {
    const bhole = await ready, start = performance.now(), parts = [], list = bhole.pieces(text);
    for (let i = 0; i < list.length; i++) {
      postMessage({ type: "speaking", part: i + 1, of: list.length });
      const wav = await bhole.say(list[i], spk, speed);
      if (wav.length) parts.push(wav);
    }
    const audio = new Float32Array(parts.reduce((n, p) => n + p.length, 0)); let at = 0;
    for (const p of parts) { audio.set(p, at); at += p.length; }
    postMessage({ type: "audio", audio, seconds: (performance.now() - start) / 1000 }, [audio.buffer]);
  } catch (e) { console.error(e); postMessage({ type: "error" }); }
};
