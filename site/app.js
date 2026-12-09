{
  const $ = (s) => document.querySelector(s), $$ = (s) => Array.from(document.querySelectorAll(s));
  const f2 = (v) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(2), f3 = (v) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(3);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const range = (a) => `${f3(Math.min(...a))} to ${f3(Math.max(...a))}`;
  if (window.renderMathInElement) renderMathInElement(document.body, { delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\(', right: '\\)', display: false }] });
  const probe = document.createElement('span'); document.body.appendChild(probe);
  const cssColor = (v) => { probe.style.color = `var(${v})`; return getComputedStyle(probe).color; };
  const press = (btns, on) => btns.forEach((b) => b.setAttribute('aria-pressed', String(b === on)));

  // ---------------- hero: the exact toy ----------------
  const N = 160, K = 200, GR = OM.grid(K), Z = OM.kicks(N, K, 7);
  const TT = Float32Array.from({ length: K + 1 }, (_, k) => k / K);
  const QC = new Map();
  const quantAt = (k) => { if (!QC.has(k)) QC.set(k, OM.quant(GR[k].a, GR[k].s, N)); return QC.get(k); };
  const dens = (k) => { const { a, s } = GR[k], p = []; for (let j = 0; j <= 140; j++) { const x = -2.8 + 5.6 * j / 140; p.push([x, OM.pdf(x, a, s)]); } return p; };
  const hero = new Sheet3D($('#hero3d'), { labels: { omega: 'Ω: outcomes, ordered by their start' } });
  let eta = 0, hk = 'X', run = null, sorted = false, cur = 140;
  function heroData() {
    run = OM.run(N, K, eta, Z, GR);
    const X = hk === 'X';
    hero.setData({ n: N, K, X: X ? run.X : run.G, t: TT, yr: X ? [-2.8, 2.8] : [-1.9, 1.9], density: X ? dens : null,
      yticks: [[-1, '−1'], [0, '0'], [1, '+1']] });
    hero.setCursor(cur); reads();
  }
  function reads() {
    const v = OM.slice(run.X, N, cur), q = quantAt(cur);
    $('#rOrder').textContent = `${N - 1 - OM.inversions(v)} of ${N - 1}`;
    $('#rGap').textContent = OM.gapToQuantile(v, q).toFixed(3);
    $('#rGapS').textContent = OM.gapToQuantile(v, q, true).toFixed(3);
    $('#rMem').textContent = OM.spearman(OM.slice(run.X, N, K)).toFixed(2);
    $('#tcurV').textContent = `log-SNR ${f2(GR[cur].lam)}`;
  }
  const setEta = (v) => {
    eta = v; $('#eta').value = v; $('#etaV').textContent = v.toFixed(2);
    press($$('[data-eta]'), $$('[data-eta]').find((b) => +b.dataset.eta === v)); heroData();
  };
  $('#eta').addEventListener('input', (e) => setEta(+e.target.value));
  $$('[data-eta]').forEach((b) => b.addEventListener('click', () => setEta(+b.dataset.eta)));
  const setSorted = (v) => { sorted = v; $('#sortBtn').setAttribute('aria-pressed', String(v)); hero.setSort(v ? 1 : 0); };
  $('#sortBtn').addEventListener('click', () => setSorted(!sorted));
  const heroView = (v) => { hero.view(v); press($$('[data-view]'), $$('[data-view]').find((b) => b.dataset.view === v)); };
  $$('[data-view]').forEach((b) => b.addEventListener('click', () => heroView(b.dataset.view)));
  $$('[data-goview]').forEach((b) => b.addEventListener('click', () => { $('#hero3d').scrollIntoView({ behavior: 'smooth', block: 'center' }); setTimeout(() => heroView(b.dataset.goview), 350); }));
  $$('[data-h]').forEach((b) => b.addEventListener('click', () => { hk = b.dataset.h; press($$('[data-h]'), b); heroData(); }));
  $('#tcur').addEventListener('input', (e) => { cur = +e.target.value; hero.setCursor(cur); reads(); });
  $('#demoSort').addEventListener('click', () => {
    $('#hero3d').scrollIntoView({ behavior: 'smooth', block: 'center' });
    setSorted(false); setEta(1); heroView('oblique'); setTimeout(() => setSorted(true), 1500);
  });
  const tip = $('#tip');
  hero.onhover = (i, k, mx, my) => {
    if (i < 0) { tip.style.display = 'none'; return; }
    const q = k * N + i;
    tip.innerHTML = `<b>outcome ${i + 1} of ${N}</b> · start quantile u = ${((i + 0.5) / N).toFixed(3)}<br>log-SNR ${f2(GR[k].lam)} · state x<sub>t</sub> = ${f2(run.X[q])} · guess x̂<sub>0</sub> = ${f2(run.G[q])}`;
    tip.style.display = 'block';
    const W = $('#hero3d').clientWidth, w = tip.offsetWidth;
    tip.style.left = `${Math.min(W - w - 8, mx + 16)}px`; tip.style.top = `${my + 16}px`;
  };
  // the data behind the toy: the smooth density, or a training set of n points drawn from it
  const setToyData = (n) => {
    const w = +$('#ptW').value;
    if (n > 0) { const x = OM.trainingSet(n, 11); OM.setData(x, x.map(() => 1), w); } else OM.resetData();
    QC.clear(); press($$('[data-pts]'), $$('[data-pts]').find((b) => +b.dataset.pts === n));
    $('#ptW').disabled = n === 0; $('#ptWrap').classList.toggle('locked', n === 0); $('#ptWV').textContent = w.toFixed(2);
    heroData();
  };
  $$('[data-pts]').forEach((b) => b.addEventListener('click', () => setToyData(+b.dataset.pts)));
  $('#ptW').addEventListener('input', () => setToyData(+$$('[data-pts]').find((b) => b.getAttribute('aria-pressed') === 'true').dataset.pts));
  $$('[data-gopts]').forEach((b) => b.addEventListener('click', () => {
    $('#hero3d').scrollIntoView({ behavior: 'smooth', block: 'center' });
    $('#ptW').value = b.dataset.w || 0.02; setSorted(false); setEta(+(b.dataset.geta || 0)); heroView('oblique'); setToyData(+b.dataset.gopts);
  }));
  heroData();
  window.OMEGA_PAGE = { hero, setEta, setSorted, heroView };

  // ---------------- small SVG chart helper ----------------
  function chart(el, draw) {
    const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); el.appendChild(s);
    const go = () => { const W = el.clientWidth, H = el.clientHeight; if (W && H) s.innerHTML = draw(W, H); };
    const ro = new ResizeObserver(go); ro.observe(el); return go;
  }
  const axisY = (H, m, ticks, y) => ticks.map((v) => `<line x1="${m.l}" x2="${m.W - m.r}" y1="${y(v)}" y2="${y(v)}" style="stroke:var(--line)"/><text x="${m.l - 6}" y="${y(v) + 4}" text-anchor="end" style="fill:var(--mute);font-size:12px">${v}</text>`).join('');

  // toy numbers: written by tools/toy_numbers.js (2,000 outcomes, 240 steps), the same file the text quotes
  let TOY = null;
  let R = null;
  const memDraw = chart($('#memFig'), (W, H) => {
    const m = { l: 40, r: 14, t: 10, b: 34, W }, x = (v) => m.l + (W - m.l - m.r) * v, y = (v) => H - m.b - (H - m.t - m.b) * v;
    let o = axisY(H, m, [0, 0.25, 0.5, 0.75, 1], y);
    o += [0, 0.25, 0.5, 0.75, 1].map((v) => `<text x="${x(v)}" y="${H - m.b + 18}" text-anchor="middle" style="fill:var(--mute);font-size:12px">${v}</text>`).join('');
    o += `<text x="${W - m.r}" y="${H - 4}" text-anchor="end" style="fill:var(--mute);font-size:12px">η</text>`;
    if (TOY) o += `<polyline fill="none" style="stroke:var(--ink);stroke-width:2" points="${TOY.eta.map((p) => `${x(p.eta)},${y(p.memory)}`).join(' ')}"/>`;
    if (R && R.memory) {
      const c = R.memory.eta_curve;
      o += `<polyline fill="none" style="stroke:var(--acc);stroke-width:2" points="${c.map((p) => `${x(p.eta)},${y(p.memory)}`).join(' ')}"/>`;
      o += c.map((p) => `<circle cx="${x(p.eta)}" cy="${y(p.memory)}" r="4" style="fill:var(--acc)"><title>η ${p.eta}: memory ${p.memory.toFixed(3)}</title></circle>`).join('');
    }
    return o;
  });
  const winDraw = chart($('#winFig'), (W, H) => {
    const m = { l: 40, r: 10, t: 10, b: 40, W }, n = 5, bw = (W - m.l - m.r) / n, y = (v) => H - m.b - (H - m.t - m.b) * Math.max(0, v);
    let o = axisY(H, m, [0, 0.5, 1], y);
    const rw = R && R.memory ? R.memory.windows : null;
    for (let w = 0; w < n; w++) {
      const x0 = m.l + bw * w + bw * 0.14, b = bw * 0.34, tw = TOY ? TOY.windows[w] : null;
      if (tw) o += `<rect x="${x0}" y="${y(tw.memory)}" width="${b}" height="${y(0) - y(tw.memory)}" style="fill:var(--ink)"><title>toy, log-SNR ${f2(tw.lam[0])} to ${f2(tw.lam[1])}: ${tw.memory.toFixed(3)}</title></rect>`;
      if (rw) o += `<rect x="${x0 + b + 3}" y="${y(rw[w].memory)}" width="${b}" height="${y(0) - y(rw[w].memory)}" style="fill:var(--acc)"><title>faces, t ${rw[w].t_from} to ${rw[w].t_to}: ${rw[w].memory.toFixed(3)}</title></rect>`;
      o += `<text x="${m.l + bw * (w + 0.5)}" y="${H - m.b + 16}" text-anchor="middle" style="fill:var(--mute);font-size:12px">${w + 1}</text>`;
    }
    o += `<text x="${m.l}" y="${H - 6}" style="fill:var(--mute);font-size:12px">noise</text><text x="${W - m.r}" y="${H - 6}" text-anchor="end" style="fill:var(--mute);font-size:12px">data</text>`;
    return o;
  });

  // ---------------- sprites ----------------
  const IMG = new Map();
  const img = (src, cb) => {
    if (!IMG.has(src)) { const im = new Image(); im.onload = () => { im.ok = true; (im.cbs || []).forEach((f) => f()); }; im.cbs = []; im.src = src; IMG.set(src, im); }
    const im = IMG.get(src); if (im.ok) cb(im); else im.cbs.push(() => cb(im)); return im;
  };
  const tileTo = (cv, src, col, row, T, dx = 0, dy = 0, dw, dh) => img(src, (im) => { const g = cv.getContext('2d'); g.drawImage(im, col * T, row * T, T, T, dx, dy, dw || cv.width, dh || cv.height); });
  function spriteGrid(el, src, rows, cols, heads, rowCount) {
    const r = rowCount || rows;
    el.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
    let h = heads.map((s) => `<div class="hd">${s}</div>`).join('');
    for (let i = 0; i < r; i++) for (let j = 0; j < cols; j++) {
      h += `<div class="sprite" style="background-image:url('${src}');background-size:${cols * 100}% ${rows * 100}%;background-position:${cols > 1 ? (j / (cols - 1)) * 100 : 0}% ${rows > 1 ? (i / (rows - 1)) * 100 : 0}%"></div>`;
    }
    el.innerHTML = h;
  }

  // ---------------- real model ----------------
  let realSheet = null, re = 0, rSorted = false, last = null;
  function realSetup() {
    const S = R.sheet, n = S.n, K1 = S.c_ab[0][0].length - 1;
    const all = S.c_ab.flat(2), lo = Math.min(...all), hi = Math.max(...all), pad = 0.08 * (hi - lo);
    const tR = Float32Array.from({ length: K1 + 1 }, (_, k) => k / K1);
    realSheet = new Sheet3D($('#real3d'), { labels: { noise: 'noise', data: 'face', omega: 'Ω: θ from 0° to 90°' } });
    const setE = (e) => {
      re = e; const X = new Float32Array((K1 + 1) * n);
      for (let i = 0; i < n; i++) for (let k = 0; k <= K1; k++) X[k * n + i] = S.c_ab[e][i][k];
      realSheet.setData({ n, K: K1, X, t: tR, yr: [lo - pad, hi + pad], yticks: [[0, 'A'], [1, 'B']] });
      press($$('#realEta button'), $$('#realEta button')[e]);
      if (last) show(last[0], last[1]);
    };
    $('#realEta').innerHTML = S.etas.map((e, j) => `<button data-re="${j}" aria-pressed="${j === 0}">η ${e}</button>`).join('');
    $$('#realEta button').forEach((b) => b.addEventListener('click', () => setE(+b.dataset.re)));
    $('#realSort').addEventListener('click', () => { rSorted = !rSorted; $('#realSort').setAttribute('aria-pressed', String(rSorted)); realSheet.setSort(rSorted ? 1 : 0); });
    $$('[data-rview]').forEach((b) => b.addEventListener('click', () => { realSheet.view(b.dataset.rview); press($$('[data-rview]'), b); }));
    const ts = R.config.ts.concat([0]);
    function show(i, k) {
      last = [i, k];
      const ck = S.ckpts; let j = 0; ck.forEach((c, q) => { if (Math.abs(c - k) < Math.abs(ck[j] - k)) j = q; });
      $('#sideHead').innerHTML = `Outcome ${i + 1} of ${n}, θ = ${(90 * i / (n - 1)).toFixed(1)}°, η = ${S.etas[re]}<br>step ${ck[j]} of ${K1}: t = ${ts[ck[j]]}${ck[j] !== k ? ` (nearest saved step to ${k})` : ''}`;
      tileTo($('#cXt'), `assets/sheet_xt_eta${re}.jpg`, i, j, S.tile);
      tileTo($('#cX0'), `assets/sheet_x0_eta${re}.jpg`, i, j, S.tile);
      for (const [cv, e] of [[$('#cNb'), re], [$('#cNb0'), 0]]) {
        const g = cv.getContext('2d'), w = cv.width / 11; g.clearRect(0, 0, cv.width, cv.height);
        for (let q = -5; q <= 5; q++) {
          const c = i + q, x = (q + 5) * w;
          if (c < 0 || c >= n) continue;
          tileTo(cv, `assets/sheet_x0_eta${e}.jpg`, c, j, S.tile, x + 2, 2, w - 4, w - 4);
        }
        img(`assets/sheet_x0_eta${e}.jpg`, () => { g.strokeStyle = '#ece7dd'; g.lineWidth = 3; g.strokeRect(5 * w + 1.5, 1.5, w - 3, w - 3); });
      }
    }
    realSheet.onhover = (i, k) => { if (i >= 0) show(i, k); };
    setE(0); show(Math.round(n * 0.3), K1);
    $('#realLoad').remove();
  }

  function lawSetup() {
    const L = R.law, ode = cssColor('--ode'), sde = cssColor('--sde'), ink = cssColor('--mute');
    let join = false, hov = -1;
    const el = $('#pcaFig'), cv = document.createElement('canvas'); el.appendChild(cv);
    const pts = L.P0.concat(L.P1), xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const bx = [Math.min(...xs), Math.max(...xs)], by = [Math.min(...ys), Math.max(...ys)];
    let W = 0, H = 0;
    const X = (v) => 16 + (W - 32) * (v - bx[0]) / (bx[1] - bx[0]), Y = (v) => H - 16 - (H - 32) * (v - by[0]) / (by[1] - by[0]);
    function draw() {
      const dpr = Math.min(2, devicePixelRatio || 1); W = el.clientWidth; H = el.clientHeight; if (!W) return;
      cv.width = W * dpr; cv.height = H * dpr; const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (join) { g.strokeStyle = ink; g.globalAlpha = 0.25; g.lineWidth = 0.7; g.beginPath(); L.P0.forEach((p, i) => { g.moveTo(X(p[0]), Y(p[1])); g.lineTo(X(L.P1[i][0]), Y(L.P1[i][1])); }); g.stroke(); g.globalAlpha = 1; }
      for (const [P, c] of [[L.P0, ode], [L.P1, sde]]) { g.fillStyle = c; g.globalAlpha = 0.75; P.forEach((p) => { g.beginPath(); g.arc(X(p[0]), Y(p[1]), 2.6, 0, 7); g.fill(); }); }
      g.globalAlpha = 1;
      if (hov >= 0) { g.strokeStyle = cssColor('--ink'); g.lineWidth = 2; g.beginPath(); g.moveTo(X(L.P0[hov][0]), Y(L.P0[hov][1])); g.lineTo(X(L.P1[hov][0]), Y(L.P1[hov][1])); g.stroke();
        for (const [P, c] of [[L.P0, ode], [L.P1, sde]]) { g.fillStyle = c; g.beginPath(); g.arc(X(P[hov][0]), Y(P[hov][1]), 6, 0, 7); g.fill(); g.stroke(); } }
      g.fillStyle = ink; g.font = '12px "Schibsted Grotesk", sans-serif'; g.fillText('PC1 →', W - 52, H - 4); g.save(); g.translate(10, 52); g.rotate(-Math.PI / 2); g.fillText('PC2 →', 0, 0); g.restore();
    }
    const ro = new ResizeObserver(draw); ro.observe(el);
    const pick = (i) => { hov = i; draw(); tileTo($('#pOde'), 'assets/law_eta0.jpg', i % 16, Math.floor(i / 16), 64); tileTo($('#pSde'), 'assets/law_eta1.jpg', i % 16, Math.floor(i / 16), 64); };
    cv.addEventListener('pointermove', (e) => {
      const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top; let best = 400, bi = -1;
      for (let i = 0; i < L.shown; i++) for (const P of [L.P0, L.P1]) { const d = (X(P[i][0]) - mx) ** 2 + (Y(P[i][1]) - my) ** 2; if (d < best) { best = d; bi = i; } }
      if (bi >= 0 && bi !== hov) pick(bi);
    });
    $('#joinBtn').addEventListener('click', () => { join = !join; $('#joinBtn').setAttribute('aria-pressed', String(join)); draw(); });
    pick(0);
    const rows = [['Same ω: its ODE face and its SDE face', L.rmse_same_omega], ['Different ω: an ODE face and an SDE face', L.rmse_other_omega], ['Two ODE faces from different ω', L.rmse_ode_ode_other], ['Two SDE faces from different ω', L.rmse_sde_sde_other]];
    $('#lawTable tbody').innerHTML = rows.map(([a, v]) => `<tr><td>${esc(a)}</td><td class="n">${v.toFixed(3)}</td></tr>`).join('');
    $('#pcTable tbody').innerHTML = L.pc.map((p) => `<tr><td>PC${p.k} (${(100 * p.var_frac).toFixed(1)}% of variance), in units of its spread</td><td class="n">${(p.w1_ode_vs_sde / p.sd).toFixed(3)}</td><td class="n">${(p.w1_ode_vs_ode / p.sd).toFixed(3)}</td></tr>`).join('');
  }

  function barSetup() {
    const B = R.bar, heads = ['face X<sub>0</sub>', 'noised forward to x<sub>T</sub>', 'reverse SDE, the path’s own kicks', 'reverse SDE, fresh kicks', 'ODE from the same x<sub>T</sub>', 'ODE encoding of X<sub>0</sub>', 'ODE back from the encoding'];
    spriteGrid($('#barGrid'), 'assets/bar.jpg', B.n, 7, heads, Math.min(4, B.n));
    const r = B.rmse_vs_x0, v = B.kick_var, t = B.kick_t, late = v.filter((_, i) => t[i] >= 100);
    const lag = B.kick_lag1.reduce((a, b) => a + b, 0) / B.kick_lag1.length, mm = B.kick_mean.reduce((a, b) => a + Math.abs(b), 0) / B.kick_mean.length;
    $('#barText').innerHTML = `<p>The recovered kicks pass for fresh noise. Their mean is ${mm.toFixed(4)} on average, their lag-1 correlation between steps is ${(lag < 0 ? '−' : '') + Math.abs(lag).toFixed(4)}, and their variance is ${range(late)} at every step with t ≥ 100. Only in the last steps does the variance climb, to ${v[v.length - 1].toFixed(3)} at t = ${t[t.length - 1]}: there one Gaussian step is no longer a good model of the reverse kernel.</p>
      <p>Feed these kicks to the reverse SDE and it walks back to the same face, to an RMSE of ${range(r.sde_same_kicks)} (pixels in [−1, 1]). Feed it fresh kicks and it ends at a stranger: ${range(r.sde_fresh_kicks)}, against ${range(r.unrelated_face)} for two unrelated faces.</p>
      <p>The ODE from the same \\(x_T\\) also ends at a stranger (${range(r.ode_from_forward_noise)}): "forward noising and the PF-ODE share marginals, not sample paths" (Lecture 9, p. 12). To come home with the ODE, start from the ODE's own encoding of the face: the round trip ends ${range(r.ode_inversion_round_trip)} away.</p>`;
    if (window.renderMathInElement) renderMathInElement($('#barText'), { delimiters: [{ left: '\\(', right: '\\)', display: false }] });
    chart($('#kickFig'), (W, H) => {
      const m = { l: 44, r: 12, t: 10, b: 30, W }, lo = Math.min(0.99, ...v), hi = Math.max(...v) + 0.01;
      const x = (i) => m.l + (W - m.l - m.r) * i / (v.length - 1), y = (u) => H - m.b - (H - m.t - m.b) * (u - lo) / (hi - lo);
      let o = axisY(H, m, [1, +(lo + (hi - lo) * 0.5).toFixed(2), +hi.toFixed(2)].filter((q, i, a) => a.indexOf(q) === i), y);
      o += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(1)}" y2="${y(1)}" style="stroke:var(--mute);stroke-dasharray:4 4"/>`;
      o += `<polyline fill="none" style="stroke:var(--acc);stroke-width:2" points="${v.map((u, i) => `${x(i)},${y(u)}`).join(' ')}"/>`;
      o += [0, 0.5, 1].map((q) => { const i = Math.round(q * (v.length - 1)); return `<text x="${x(i)}" y="${H - 8}" text-anchor="${q === 0 ? 'start' : q === 1 ? 'end' : 'middle'}" style="fill:var(--mute);font-size:12px">t = ${t[i]}</text>`; }).join('');
      return o;
    });
  }

  function memSetup() {
    const M = R.memory, etas = M.eta_curve.map((p) => p.eta);
    spriteGrid($('#memGrid'), 'assets/memory.jpg', 6, etas.length, etas.map((e) => `η = ${e}`));
    const ts = R.config.ts, w = M.windows;
    spriteGrid($('#winGrid'), 'assets/windows.jpg', 6, w.length + 1, ['ODE, no kicks'].concat(w.map((q) => `kicks at t ${q.t_from}–${q.t_to}`)));
    $('#winCap').textContent = 'Toy windows in log-SNR: −5 to −2.8, −2.8 to −0.6, −0.6 to 1.6, 1.6 to 3.8, 3.8 to 6. Face windows in DDPM steps: ' +
      w.map((q) => `t ${q.t_from}–${q.t_to}` + (q.lam ? ` (log-SNR ${f2(q.lam[0])} to ${q.lam[1] === null ? 'the data' : f2(q.lam[1])})` : '')).join(', ') + '.';
    const best = w.reduce((a, b) => (b.memory < a.memory ? b : a)), lastW = w[w.length - 1];
    $('#winText').textContent = `In the faces, kicks at t ${best.t_from}–${best.t_to} change the most (memory ${best.memory.toFixed(2)}), and kicks at t ${lastW.t_from}–${lastW.t_to}, close to the data, leave a memory of ${lastW.memory.toFixed(2)}.`;
    memDraw(); winDraw();
  }

  fetch('assets/toy.json').then((r) => r.json()).then((t) => { TOY = t; memDraw(); winDraw(); }).catch((e) => console.error(e));
  fetch('assets/real.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).then((data) => {
    R = data;
    if (R.sheet) realSetup();
    if (R.law) lawSetup();
    if (R.bar) barSetup();
    if (R.memory) memSetup();
    if (R.elapsed_s > 0) $('#runInfo').textContent = `The real runs took ${(R.elapsed_s / 60).toFixed(0)} minutes on one ${R.config.gpu} (torch ${R.config.torch}, diffusers ${R.config.diffusers}).`;
  }).catch((e) => { const l = $('#realLoad'); if (l) l.textContent = 'The real-model runs could not be loaded here.'; console.error(e); });
}
