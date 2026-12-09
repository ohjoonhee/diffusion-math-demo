// Computes every toy number the page quotes and writes assets/toy.json.
// usage: node tools/toy_numbers.js   (from the site folder)
const path = require('path'), fs = require('fs');
const OM = require(path.join(__dirname, '..', 'omega.js'));
const n = 2000, K = 240, g = OM.grid(K), z = OM.kicks(n, K, 1);
const ode = OM.run(n, K, 0, z, g), sde = OM.run(n, K, 1, z, g);
const f0 = Array.from(OM.slice(ode.X, n, K));
const slices = [];
for (let k = 0; k <= K; k++) {
  const q = OM.quant(g[k].a, g[k].s, n), vo = OM.slice(ode.X, n, k), vs = OM.slice(sde.X, n, k);
  slices.push({ k, lam: +g[k].lam.toFixed(3), ode_inversions: OM.inversions(vo), ode_gap: +OM.gapToQuantile(vo, q).toFixed(4),
    sde_inversions: OM.inversions(vs), sde_gap_unsorted: +OM.gapToQuantile(vs, q).toFixed(4), sde_gap_sorted: +OM.gapToQuantile(vs, q, true).toFixed(4) });
}
const cliff = f0.findIndex((v, i) => i > 0 && Math.sign(v) !== Math.sign(f0[i - 1]));
const eta = [];
for (let j = 0; j <= 20; j++) { const e = j / 20, f = OM.slice(OM.run(n, K, e, z, g).X, n, K); eta.push({ eta: e, memory: +OM.memory(f, f0).toFixed(4), spearman: +OM.spearman(f).toFixed(4) }); }
const windows = [];
for (let w = 0; w < 5; w++) {
  const lo = Math.round(K * w / 5), hi = Math.round(K * (w + 1) / 5), s = new Float64Array(K); for (let k = lo; k < hi; k++) s[k] = 1;
  const f = OM.slice(OM.run(n, K, s, z, g).X, n, K);
  windows.push({ steps: [lo, hi], lam: [+g[lo].lam.toFixed(2), +g[hi].lam.toFixed(2)], memory: +OM.memory(f, f0).toFixed(4) });
}
const after = slices.filter((s) => s.k >= 40);
const out = { n, K, data: { mu: OM.MU, w: OM.W, s0: OM.S0 }, lam: [OM.LMIN, OM.LMAX], cliff_u: +(cliff / n).toFixed(4), slices, eta, windows,
  summary: { ode_max_inversions: Math.max(...slices.map((s) => s.ode_inversions)), ode_max_gap: Math.max(...slices.map((s) => s.ode_gap)),
    sde_inversions_after_k40: [Math.min(...after.map((s) => s.sde_inversions)), Math.max(...after.map((s) => s.sde_inversions))],
    sde_gap_unsorted_after_k40: [Math.min(...after.map((s) => s.sde_gap_unsorted)), Math.max(...after.map((s) => s.sde_gap_unsorted))],
    sde_gap_sorted_after_k40: [Math.min(...after.map((s) => s.sde_gap_sorted)), Math.max(...after.map((s) => s.sde_gap_sorted))] } };
fs.writeFileSync(path.join(__dirname, '..', 'assets', 'toy.json'), JSON.stringify(out));
console.log(JSON.stringify({ cliff_u: out.cliff_u, summary: out.summary, windows, eta: eta.filter((_, j) => j % 2 === 0).map((e) => [e.eta, e.memory, e.spearman]) }, null, 0));
