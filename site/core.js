// Exact-score diffusion core. No DOM. Used by index.html and tested in Node.
// Path: x_t = a * x0 + s * eps. Data: Gaussian mixture sum_k w_k N(mu_k, s0^2 I).
// Everything comes from the exact denoiser E[x0 | x_t]; the score is (a*x0hat - x)/s^2.
(function (root) {
  'use strict';

  function rng(seed) {
    let t = seed >>> 0;
    const u = () => {
      t = (t + 0x6D2B79F5) >>> 0;
      let r = Math.imul(t ^ (t >>> 15), 1 | t);
      r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
    let spare = null;
    u.gauss = () => {
      if (spare !== null) { const v = spare; spare = null; return v; }
      let a = 0; while (a === 0) a = u();
      const b = u(), m = Math.sqrt(-2 * Math.log(a));
      spare = m * Math.sin(2 * Math.PI * b);
      return m * Math.cos(2 * Math.PI * b);
    };
    return u;
  }

  // Variance-preserving schedule written in log-SNR time lambda = log(a/s).
  const sig = (z) => 1 / (1 + Math.exp(-z));
  function vp(lam) { return { a: Math.sqrt(sig(2 * lam)), s: Math.sqrt(sig(-2 * lam)) }; }

  // DDPM linear-beta schedule (beta 0.1 -> 20), for "uniform in t" grids.
  function vpLinearT(t) {
    const la = -0.25 * t * t * (20 - 0.1) - 0.5 * t * 0.1;
    const a = Math.exp(la), s = Math.sqrt(Math.max(1e-300, -Math.expm1(2 * la)));
    return { a, s, lam: Math.log(a / s) };
  }

  // 2D mixture. comps: [{x,y,w}], s0 shared.
  function mix2(comps, s0) {
    const n = comps.length, W = comps.reduce((p, c) => p + (c.w ?? 1), 0);
    const m = { n, s0, mx: new Float64Array(n), my: new Float64Array(n), lw: new Float64Array(n) };
    comps.forEach((c, k) => { m.mx[k] = c.x; m.my[k] = c.y; m.lw[k] = Math.log((c.w ?? 1) / W); });
    m.r = new Float64Array(n);
    return m;
  }

  // Exact denoiser for a 2D mixture. Writes [x0x, x0y, rmax, argmax] into out.
  function den2(m, x, y, a, s, out) {
    const v = a * a * m.s0 * m.s0 + s * s, k0 = a * m.s0 * m.s0 / v;
    let best = -Infinity, arg = 0;
    for (let k = 0; k < m.n; k++) {
      const dx = x - a * m.mx[k], dy = y - a * m.my[k];
      const l = m.lw[k] - (dx * dx + dy * dy) / (2 * v);
      m.r[k] = l; if (l > best) { best = l; arg = k; }
    }
    let Z = 0, ex = 0, ey = 0;
    for (let k = 0; k < m.n; k++) {
      const p = Math.exp(m.r[k] - best); Z += p;
      ex += p * (m.mx[k] + k0 * (x - a * m.mx[k]));
      ey += p * (m.my[k] + k0 * (y - a * m.my[k]));
    }
    out[0] = ex / Z; out[1] = ey / Z; out[2] = 1 / Z; out[3] = arg;
    return out;
  }

  // 1D mixture: mu[], w[], s0.
  function mix1(mu, w, s0) {
    const W = w.reduce((p, c) => p + c, 0);
    return { n: mu.length, mu: Float64Array.from(mu), lw: Float64Array.from(w.map((v) => Math.log(v / W))), s0, r: new Float64Array(mu.length) };
  }
  function den1(m, x, a, s) {
    const v = a * a * m.s0 * m.s0 + s * s, k0 = a * m.s0 * m.s0 / v;
    let best = -Infinity;
    for (let k = 0; k < m.n; k++) { const d = x - a * m.mu[k]; const l = m.lw[k] - d * d / (2 * v); m.r[k] = l; if (l > best) best = l; }
    let Z = 0, e = 0;
    for (let k = 0; k < m.n; k++) { const p = Math.exp(m.r[k] - best); Z += p; e += p * (m.mu[k] + k0 * (x - a * m.mu[k])); }
    return e / Z;
  }
  function pdf1(m, x, a, s) {
    const v = a * a * m.s0 * m.s0 + s * s; let p = 0;
    for (let k = 0; k < m.n; k++) { const d = x - a * m.mu[k]; p += Math.exp(m.lw[k] - d * d / (2 * v)); }
    return p / Math.sqrt(2 * Math.PI * v);
  }

  // One step of the DDIM-eta family from (as,ss) to (at,st), at < noise of (as,ss).
  // eta = 0: DDIM (probability flow ODE, exponential Euler). eta = 1: DDPM ancestral.
  function ddimCoef(as, ss, at, st, eta) {
    const q = (as * st) / (at * ss);
    const c = eta * st * Math.sqrt(Math.max(0, 1 - q * q));
    return { c, d: Math.sqrt(Math.max(0, st * st - c * c)) };
  }
  // x_t = at*x0 + d*eps + c*z, eps = (x_s - as*x0)/ss
  function ddim(xs, x0, as, ss, at, st, co, z) { return at * x0 + co.d * (xs - as * x0) / ss + co.c * z; }

  // Inverse CDF of a 1D mixture at the data level (a=1, s=0), by bisection.
  function quantiles1(m, n) {
    const cdf = (x) => { let p = 0; for (let k = 0; k < m.n; k++) p += Math.exp(m.lw[k]) * 0.5 * (1 + erf((x - m.mu[k]) / (m.s0 * Math.SQRT2))); return p; };
    const lo0 = Math.min(...m.mu) - 8 * m.s0, hi0 = Math.max(...m.mu) + 8 * m.s0, q = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const u = (i + 0.5) / n; let lo = lo0, hi = hi0;
      for (let j = 0; j < 60; j++) { const mid = (lo + hi) / 2; if (cdf(mid) < u) lo = mid; else hi = mid; }
      q[i] = (lo + hi) / 2;
    }
    return q;
  }
  function erf(x) { // Abramowitz-Stegun 7.1.26, |err| < 1.5e-7
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  // 1-Wasserstein distance between samples and exact quantiles (same n).
  function w1(samples, q) { const a = Float64Array.from(samples).sort(); let e = 0; for (let i = 0; i < a.length; i++) e += Math.abs(a[i] - q[i]); return e / a.length; }

  const api = { rng, vp, vpLinearT, mix2, den2, mix1, den1, pdf1, ddimCoef, ddim, quantiles1, w1, erf };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.DM = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
