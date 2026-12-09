// The toy process X(t, omega) drawn on the page. No DOM; tested in Node.
// Data: 0.6 N(-1, 0.25^2) + 0.4 N(+1, 0.25^2). VP path x_t = a x0 + s eps, log-SNR grid.
// An outcome omega_i = (start quantile u_i, kicks z_i1..z_iK). The sampler is the
// DDIM eta-family (eta 0 = probability-flow ODE, eta 1 = DDPM) with the exact denoiser.
(function (root) {
  'use strict';
  const DM = root.DM || require('./core.js');
  const MU0 = [-1, 1], W0 = [0.6, 0.4], S00 = 0.25, LMIN = -5, LMAX = 6;
  let MU = MU0, W = W0, S0 = S00, data = DM.mix1(MU, W, S0);

  function grid(K) {
    const g = [];
    for (let k = 0; k <= K; k++) { const lam = LMIN + (LMAX - LMIN) * k / K; g.push(Object.assign({ lam }, DM.vp(lam))); }
    return g;
  }
  // Exact quantiles of p_t at level (a, s): u_i = (i + 0.5) / n.
  function quant(a, s, n) { return DM.quantiles1(DM.mix1(MU.map((v) => a * v), W, Math.sqrt(a * a * S0 * S0 + s * s)), n); }
  function pdf(x, a, s) { return DM.pdf1(data, x, a, s); }

  // Kicks z[k*n + i]; outcome i draws its own sequence from its own seed.
  function kicks(n, K, seed) {
    const z = new Float32Array(n * K);
    for (let i = 0; i < n; i++) { const r = DM.rng(seed * 7919 + i + 1); for (let k = 0; k < K; k++) z[k * n + i] = r.gauss(); }
    return z;
  }

  // eta: a number, or an array with one value per step. Returns states X and guesses G (E[x0|x_t]),
  // both (K+1)*n with index k*n + i, k = 0 at the noise end.
  function run(n, K, eta, z, g) {
    g = g || grid(K);
    const X = new Float32Array((K + 1) * n), G = new Float32Array((K + 1) * n);
    const x = quant(g[0].a, g[0].s, n);
    for (let k = 0; k <= K; k++) {
      const { a, s } = g[k], e = typeof eta === 'number' ? eta : eta[k];
      const nx = k < K ? g[k + 1] : null, co = nx ? DM.ddimCoef(a, s, nx.a, nx.s, e) : null;
      for (let i = 0; i < n; i++) {
        const x0 = DM.den1(data, x[i], a, s);
        X[k * n + i] = x[i]; G[k * n + i] = x0;
        if (nx) x[i] = DM.ddim(x[i], x0, a, s, nx.a, nx.s, co, z[k * n + i]);
      }
    }
    return { X, G, n, K, g };
  }

  const slice = (A, n, k) => A.subarray(k * n, (k + 1) * n);
  function rankOf(v) {
    const idx = Array.from(v.keys()).sort((p, q) => v[p] - v[q]), r = new Int32Array(v.length);
    idx.forEach((i, j) => { r[i] = j; });
    return r;
  }
  function inversions(v) { let c = 0; for (let i = 1; i < v.length; i++) if (v[i] < v[i - 1]) c++; return c; }
  function gapToQuantile(v, q, sorted) {
    const a = sorted ? Float64Array.from(v).sort() : v; let e = 0;
    for (let i = 0; i < a.length; i++) e += Math.abs(a[i] - q[i]);
    return e / a.length;
  }
  function spearman(v) { // rank correlation between the outcome order (u) and v
    const r = rankOf(v), n = v.length, m = (n - 1) / 2; let sxy = 0, sxx = 0;
    for (let i = 0; i < n; i++) { sxy += (i - m) * (r[i] - m); sxx += (i - m) * (i - m); }
    return sxy / sxx;
  }
  // Memory of the start: 1 - E|f(w) - f0(w)|^2 / E|f(w) - f0(w')|^2, w' an independent outcome
  // (the denominator averages over all pairs, so it does not depend on how outcomes are ordered).
  function memory(f, f0) {
    const n = f.length; let same = 0, m1 = 0, m0 = 0, q1 = 0, q0 = 0;
    for (let i = 0; i < n; i++) { same += (f[i] - f0[i]) ** 2; m1 += f[i]; m0 += f0[i]; q1 += f[i] * f[i]; q0 += f0[i] * f0[i]; }
    return 1 - (same / n) / (q1 / n - 2 * (m1 / n) * (m0 / n) + q0 / n);
  }

  // Replace the data by another 1D mixture, for example a training set of n points, each a narrow Gaussian.
  function setData(mu, w, s0) { MU = mu; W = w; S0 = s0; data = DM.mix1(MU, W, S0); Object.assign(api, { MU, W, S0, data }); }
  function resetData() { setData(MU0, W0, S00); }
  // n independent draws from the default density: the toy's "training set".
  function trainingSet(n, seed) {
    const r = DM.rng(seed), x = [];
    for (let i = 0; i < n; i++) x.push((r() < W0[0] ? MU0[0] : MU0[1]) + S00 * r.gauss());
    return x.sort((p, q) => p - q);
  }
  const api = { MU, W, S0, LMIN, LMAX, data, grid, quant, pdf, kicks, run, slice, rankOf, inversions, gapToQuantile, spearman, memory, setData, resetData, trainingSet };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.OM = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
