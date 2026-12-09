/*
 * SNN гласова лампа – мрежата и обработката на звука на чист JavaScript.
 *
 * Същото като model.py + audio_features.py в Python:
 *   звук 16 kHz, 1 s -> log-mel (98 кадъра x 40) -> нормализация
 *   -> 49 времеви стъпки x 80 входа
 *   -> слой 1: Linear(+BN) -> Parametric LIF неврони (спайкове)
 *   -> слой 2: Linear(+BN) + рекурентна връзка -> Parametric LIF
 *   -> изход: Linear, средно по времето -> softmax за 4 класа
 *
 * PLIF (SpikingJelly, decay_input=True, v_reset=0, hard reset):
 *   v <- v + (x - v) * sigmoid(w);  спайк = v >= v_threshold;  при спайк v <- 0
 */
(function (root) {
  "use strict";

  // ---------------------------------------------------------------- модел
  function loadModel(meta, buffer) {
    const all = new Float32Array(buffer);
    const t = {};
    for (const [name, info] of Object.entries(meta.tensors)) {
      const size = info.shape.reduce((a, b) => a * b, 1);
      t[name] = all.subarray(info.offset, info.offset + size);
      t[name].shape = info.shape;
    }
    return { meta, t };
  }

  // ---------------------------------------------------------------- FFT
  function makeFFT(n) {
    const levels = Math.log2(n);
    const rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < levels; b++) r |= ((i >> b) & 1) << (levels - 1 - b);
      rev[i] = r;
    }
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) {
      cos[i] = Math.cos((2 * Math.PI * i) / n);
      sin[i] = Math.sin((2 * Math.PI * i) / n);
    }
    // реален вход -> мощностен спектър |X[k]|^2 за k = 0..n/2
    return function power(input, out) {
      const re = new Float64Array(n), im = new Float64Array(n);
      for (let i = 0; i < n; i++) re[rev[i]] = i < input.length ? input[i] : 0;
      for (let size = 2; size <= n; size *= 2) {
        const half = size / 2, step = n / size;
        for (let s = 0; s < n; s += size) {
          for (let j = 0; j < half; j++) {
            const k = j * step;
            const tr = re[s + j + half] * cos[k] + im[s + j + half] * sin[k];
            const ti = -re[s + j + half] * sin[k] + im[s + j + half] * cos[k];
            re[s + j + half] = re[s + j] - tr; im[s + j + half] = im[s + j] - ti;
            re[s + j] += tr; im[s + j] += ti;
          }
        }
      }
      for (let k = 0; k <= n / 2; k++) out[k] = re[k] * re[k] + im[k] * im[k];
      return out;
    };
  }

  // ---------------------------------------------------------- log-mel
  function makeFeatures(model) {
    const m = model.meta, fb = model.t.mel_fb, win = model.t.window;
    const nBins = m.n_fft / 2 + 1, power = makeFFT(m.n_fft);
    const spec = new Float64Array(nBins), frame = new Float64Array(m.win_length);
    return function logMel(x) {           // x: Float32Array(sample_rate) -> Float32Array(n_frames*n_mels)
      const out = new Float32Array(m.n_frames * m.n_mels);
      for (let f = 0; f < m.n_frames; f++) {
        const off = f * m.hop_length;
        for (let i = 0; i < m.win_length; i++) frame[i] = x[off + i] * win[i];
        power(frame, spec);
        for (let j = 0; j < m.n_mels; j++) {
          let s = 0;
          for (let k = 0; k < nBins; k++) s += spec[k] * fb[j * nBins + k];
          out[f * m.n_mels + j] = Math.log(s + 1e-6);
        }
      }
      return out;
    };
  }

  // ------------------------------------------------------------- SNN
  function linear(W, b, x, nOut, nIn, out) {      // out = W x + b,  W: [nOut, nIn]
    for (let o = 0; o < nOut; o++) {
      let s = b ? b[o] : 0;
      const row = o * nIn;
      for (let i = 0; i < nIn; i++) s += W[row + i] * x[i];
      out[o] = s;
    }
    return out;
  }

  function forward(model, feats) {
    const m = model.meta, t = model.t;
    const M = m.n_mels, F = m.frames_per_step, T = Math.floor(m.n_frames / F);
    const nIn = M * F, H = t.w1.shape[0], C = t.wo.shape[0], th = m.v_threshold;

    const v1 = new Float64Array(H), v2 = new Float64Array(H);
    const x = new Float64Array(nIn), h1 = new Float64Array(H), s1 = new Float64Array(H);
    const h2 = new Float64Array(H), r2 = new Float64Array(H), s2 = new Float64Array(H);
    const s2sum = new Float64Array(H);
    let spikes1 = 0, spikes2 = 0;

    for (let step = 0; step < T; step++) {
      for (let i = 0; i < nIn; i++) {             // нормализиран вход на стъпката (2 кадъра)
        const mel = i % M, frameIdx = step * F + Math.floor(i / M);
        x[i] = (feats[frameIdx * M + mel] - t.feat_mean[mel]) / t.feat_std[mel];
      }
      // слой 1: PLIF
      linear(t.w1, t.b1, x, H, nIn, h1);
      for (let j = 0; j < H; j++) {
        v1[j] += (h1[j] - v1[j]) * m.decay1;
        s1[j] = v1[j] >= th ? 1 : 0;
        if (s1[j]) { v1[j] = 0; spikes1++; }
      }
      // слой 2: PLIF с рекурентна връзка от спайковете на предишната стъпка
      linear(t.w2, t.b2, s1, H, H, h2);
      linear(t.rec2, null, s2, H, H, r2);
      for (let j = 0; j < H; j++) {
        v2[j] += (h2[j] + r2[j] - v2[j]) * m.decay2;
        s2[j] = v2[j] >= th ? 1 : 0;
        if (s2[j]) { v2[j] = 0; spikes2++; }
        s2sum[j] += s2[j];
      }
    }
    // изход: средно по времето на Linear(s2) = Linear(средна спайкова активност)
    for (let j = 0; j < H; j++) s2sum[j] /= T;
    const logits = linear(t.wo, t.bo, s2sum, C, H, new Float64Array(C));
    const mx = Math.max(...logits);
    const e = logits.map((v) => Math.exp(v - mx));
    const sum = e.reduce((a, b) => a + b, 0);
    return {
      logits: Array.from(logits),
      probs: Array.from(e, (v) => v / sum),
      spikeRate1: spikes1 / (T * H),
      spikeRate2: spikes2 / (T * H),
    };
  }

  // ---------------------------------------------------- помощни функции
  function resampleLinear(x, srIn, srOut) {          // като np.interp в audio_features.resample
    if (srIn === srOut) return Float32Array.from(x);
    const nOut = Math.round((x.length * srOut) / srIn);
    const out = new Float32Array(nOut);
    for (let i = 0; i < nOut; i++) {
      const pos = (i / srOut) * srIn, i0 = Math.floor(pos);
      if (i0 >= x.length - 1) { out[i] = x[x.length - 1]; continue; }
      const frac = pos - i0;
      out[i] = x[i0] * (1 - frac) + x[i0 + 1] * frac;
    }
    return out;
  }

  function rmsDb(x) {
    let s = 0;
    for (let i = 0; i < x.length; i++) s += x[i] * x[i];
    return 20 * Math.log10(Math.sqrt(s / x.length) + 1e-10);
  }

  const api = { loadModel, makeFeatures, forward, resampleLinear, rmsDb };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SNN = api;
})(typeof self !== "undefined" ? self : this);
