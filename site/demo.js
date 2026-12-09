// The demo page: the vote (scene 1), copy against create (2), other readers (3), the sheet (4).
// Data: assets/copier.json, wall.json and readers.json, written by realmodel/*.py from the real runs.
(() => {
  const $ = (s) => document.querySelector(s), $$ = (s) => Array.from(document.querySelectorAll(s));
  const pad2 = (i) => String(i).padStart(2, '0');
  const int = (v) => Math.round(v).toLocaleString('en-US');
  const f2 = (v) => { const r = Math.abs(v).toFixed(2); return (v < 0 && +r !== 0 ? '−' : '') + r; };
  const lerp = (a, b, f) => a + (b - a) * f;
  const smooth = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
  const load = (src) => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error(src)); im.src = src; });
  const json = (u) => fetch(u).then((r) => { if (!r.ok) throw new Error(`${u}: ${r.status}`); return r.json(); });
  const bg = (el, src, cols, rows, col, row) => {
    el.style.backgroundImage = `url('${src}')`;
    el.style.backgroundSize = `${cols * 100}% ${rows * 100}%`;
    el.style.backgroundPosition = `${cols > 1 ? (col / (cols - 1)) * 100 : 0}% ${rows > 1 ? (row / (rows - 1)) * 100 : 0}%`;
  };
  const tileHTML = (layers) => `<div class="t">${layers.map(([src, cols, rows, col, row, cls]) => `<i class="${cls || ''}" style="background-image:url('${src}');background-size:${cols * 100}% ${rows * 100}%;background-position:${cols > 1 ? (col / (cols - 1)) * 100 : 0}% ${rows > 1 ? (row / (rows - 1)) * 100 : 0}%"></i>`).join('')}</div>`;
  const press = (btns, on) => btns.forEach((b) => b.setAttribute('aria-pressed', String(b === on)));
  if (window.renderMathInElement) renderMathInElement(document.body, { delimiters: [{ left: '\\(', right: '\\)', display: false }] });

  // which scenes are on screen
  const seen = {};
  const io = new IntersectionObserver((es) => es.forEach((e) => { seen[e.target.id] = e.isIntersecting; if (e.isIntersecting) e.target.classList.add('in'); }), { threshold: 0.12 });
  $$('.scene').forEach((s) => io.observe(s));
  $('#s1').classList.add('in');
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ------------------------------------------------------------------ 1: the vote
  function vote(C, WALL) {
    const n = C.stops.length, NS = C.n_show, gsrc = (i) => `assets/copier_guess_${pad2(i)}.jpg`, xsrc = (i) => `assets/copier_xt_${pad2(i)}.jpg`;
    const cache = {};                                              // outcome -> { img, cells }
    let om = 0, pos = 0, playing = !still, dirty = true, hold = 0, last = 0;
    const cv = $('#wall'), ctx = cv.getContext('2d'), time = $('#time');
    time.max = n - 1;
    const pic = (el, src, cols, rows, row, k0, k1, f) => {
      const [A, B] = el.children;
      if (el._k !== k0 || el._s !== src) { bg(A, src, cols, rows, k0, row); bg(B, src, cols, rows, k1, row); el._k = k0; el._s = src; }
      B.style.opacity = f.toFixed(3);
    };
    function draw() {
      const c = cache[om]; if (!c) return;
      const k0 = Math.min(n - 2, Math.floor(pos)), k1 = k0 + 1, f = pos - k0, O = WALL.outcomes[om];
      pic($('#gE'), gsrc(om), n, 2, 1, k0, k1, f); pic($('#gN'), gsrc(om), n, 2, 0, k0, k1, f); pic($('#gX'), xsrc(om), n, 1, 0, k0, k1, f);
      const ne = Math.exp(lerp(Math.log(O.neff[k0]), Math.log(O.neff[k1]), f)), tw = lerp(O.top_w[k0], O.top_w[k1], f);
      const t = Math.round(lerp(WALL.ts[k0], WALL.ts[k1], f)), one = ne < 1.06;
      $('#nBig').textContent = one ? '1' : ne >= 100 ? int(ne) : ne >= 10 ? ne.toFixed(0) : ne.toFixed(1);
      $('#nUnit').textContent = one ? 'training photo left in the vote' : 'training photos still in the vote';
      $('#nNote').textContent = ne < 2 && t >= 450 ? 'and the image is still noise to the eye' : `of ${int(WALL.n_candidates)}`;
      $('#tLab').textContent = `t = ${t} of 1,000`;
      time.style.setProperty('--p', `${(100 * pos / (n - 1)).toFixed(2)}%`);
      // the wall
      const W = cv.clientWidth; if (!W) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1), cols = WALL.cols, rows = WALL.rows, T = WALL.tile;
      const narrow = W < 700, nc = narrow ? cols / 2 : cols, c0 = narrow ? cols / 4 : 0, s = W / nc;
      const nr = narrow ? rows : Math.max(9, Math.min(rows, Math.floor(window.innerHeight * 0.62 / s))), r0 = Math.floor((rows - nr) / 2), H = Math.round(s * nr);
      if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.height = `${H}px`; }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.globalAlpha = 1; ctx.fillStyle = '#060505'; ctx.fillRect(0, 0, W, H);
      const A = c.cells[k0], B = c.cells[k1], gap = s > 14 ? 1 : 0.5;
      for (let r = 0; r < nr; r++) for (let q = 0; q < nc; q++) {
        const i = (r + r0) * cols + q + c0, b = lerp(A[i], B[i], f) / 255;
        ctx.globalAlpha = 0.045 + 0.955 * Math.pow(b, 1.15);
        ctx.drawImage(c.img, (q + c0) * T, (r + r0) * T, T, T, q * s, r * s, s - gap, s - gap);
      }
      const z = smooth(0.3, 0.97, tw);                            // the photo that wins steps forward
      if (z > 0.01) {
        const wr = Math.floor(O.winner_cell / cols), wc = O.winner_cell % cols, S = s * (1 + z * Math.min(4.2, nr / 3));
        const x = Math.min(W - S - 4, Math.max(4, (wc - c0 + 0.5) * s - S / 2)), y = Math.min(H - S - 4, Math.max(4, (wr - r0 + 0.5) * s - S / 2));
        ctx.globalAlpha = 0.55 * z; ctx.fillStyle = '#000'; ctx.fillRect(x - 10, y - 10, S + 20, S + 20);
        const g = c.gimg.naturalWidth / n;                          // the last exact answer is this photo, at full tile size
        ctx.globalAlpha = 1; ctx.drawImage(c.img, wc * T, wr * T, T, T, x, y, S, S);
        ctx.globalAlpha = smooth(0.6, 0.97, tw); ctx.drawImage(c.gimg, (n - 1) * g, g, g, g, x, y, S, S); ctx.globalAlpha = 1;
        ctx.lineWidth = 2; ctx.strokeStyle = '#ff6b47'; ctx.strokeRect(x, y, S, S);
      }
    }
    function setOmega(i) {
      om = i; press($$('#omegas button'), $$('#omegas button')[i]);
      const O = WALL.outcomes[i];
      Promise.all([load(`assets/${O.sprite}`), load(gsrc(i)), load(xsrc(i))]).then(([img, gimg]) => {
        cache[i] = cache[i] || { img, gimg, cells: O.cells.map((s) => Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0))) };
        if (om === i) { pos = 0; hold = 0; time.value = 0; dirty = true; }
      }).catch(() => { $('#wallTag').textContent = 'The pictures for this start could not be loaded.'; });
    }
    $('#omegas').insertAdjacentHTML('beforeend', WALL.outcomes.map((_, i) => `<button aria-pressed="false" aria-label="start ${i + 1}" title="start ${i + 1}" style="background-image:url('assets/copier_finals.jpg');background-size:${NS * 100}% 500%;background-position:${(i / (NS - 1)) * 100}% 0%"></button>`).join(''));
    $$('#omegas button').forEach((b, i) => b.addEventListener('click', () => { setOmega(i); setPlay(true); }));
    const setPlay = (v) => { playing = v; $('#play').textContent = v ? '❚❚' : '▶'; $('#play').setAttribute('aria-label', v ? 'Pause' : 'Play'); };
    $('#play').addEventListener('click', () => { if (!playing && pos >= n - 1.001) pos = 0; setPlay(!playing); hold = 0; });
    time.addEventListener('input', () => { pos = +time.value; setPlay(false); dirty = true; });
    new ResizeObserver(() => { dirty = true; }).observe(cv); window.addEventListener('resize', () => { dirty = true; });
    function frame(ts) {
      const dt = last ? Math.min(0.1, (ts - last) / 1000) : 0; last = ts;
      if (playing && seen.s1 !== false && cache[om]) {
        if (pos >= n - 1) { hold += dt; if (hold > 2.6) { pos = 0; hold = -0.9; } }
        else if (hold < 0) hold += dt;
        else pos = Math.min(n - 1, pos + dt * 2.5);
        time.value = pos; dirty = true;
      }
      if (dirty) { dirty = false; draw(); }
      requestAnimationFrame(frame);
    }
    setPlay(playing); setOmega(0); requestAnimationFrame(frame);
    if (still) { pos = Math.max(0, C.stops.findIndex((k) => C.show.neff[0][k] < 1.5)); time.value = pos; }
  }

  // ------------------------------------------------------------------ 2: one copies, one creates
  function blink(C) {
    const F = 'assets/copier_finals.jpg', NS = C.n_show, P = Array.from({ length: Math.min(12, NS) }, (_, i) => i), R = C.final;
    $('#stripN').innerHTML = P.map((i) => tileHTML([[F, NS, 5, i, 0], [F, NS, 5, i, 1, 'b']])).join('');
    $('#stripE').innerHTML = P.map((i) => tileHTML([[F, NS, 5, i, 2], [F, NS, 5, i, 3, 'b']])).join('');
    const d = R.unet_rmse64_to_nearest_photo;
    $('#nNew').textContent = `${d.filter((v) => v > 0.1).length} of ${C.n}`;
    $('#nCopy').textContent = `${R.copy_is_a_photo} of ${C.n}`;
    $('#cap2').textContent = `Distance to the nearest of ${int(C.n_with_mirrors)} training photos and mirror images, as pixel RMSE on a 64×64 grid: ${f2(R.unet_rmse64_to_nearest_photo_median)} for the network's faces (never below ${f2(Math.min(...d))}), at most ${Math.max(...R.copy_rmse64_to_its_photo).toFixed(3)} for the exact answer's. Training photos are ${f2(R.photo_rmse64_to_nearest_other_photo_median)} from each other. ${C.n} starts were run; 12 are shown.`;
    let alt = false, paused = still;
    const set = (v) => { alt = v; $('#pairs').classList.toggle('alt', v); $('#now').classList.toggle('alt-on', v); $('#pill').textContent = v ? 'nearest training photo' : 'sampler output'; };
    setInterval(() => { if (!paused && seen.s2) set(!alt); }, 1100);
    const btn = $('#blinkBtn');
    const pause = (v) => { paused = v; btn.textContent = v ? 'Swap' : 'Pause'; };
    btn.addEventListener('click', () => { if (paused && !still) { pause(false); } else if (paused) set(!alt); else pause(true); });
    if (still) pause(true);
    $('#pairs').addEventListener('pointerdown', () => { pause(true); set(true); });
    window.addEventListener('pointerup', () => { if (paused && alt && !still) set(false); });
  }

  // ------------------------------------------------------------------ 3: other readers
  function readers(R) {
    const NS = R.n_show, P = Array.from({ length: Math.min(12, NS) }, (_, i) => i), row = (k) => R.rows.find((r) => r.key === k);
    const info = {
      ve: ['Another network', 'A different architecture and a different SDE. Same photos.'],
      ve_ffhq: ['Other photos', 'That network again, trained on a different set of faces.'],
      ghost: ['No network', 'A linear filter: the mean and covariance of the photos.'],
      church: ['No faces', 'A model trained on churches. It has never seen a face.'],
      copy: ['The loss itself', 'The exact minimizer of the DDPM\'s own loss: a training photo.'],
    };
    const keys = Object.keys(info).filter((k) => row(k)), u = row('unet');
    const agree = (k) => R.pairs.find((p) => p.ka === 'unet' && p.kb === k);
    $('#readRef').innerHTML = P.map((i) => tileHTML([[`assets/${u.sprite}`, NS, u.rows, i, u.row]])).join('');
    $('#readRow').innerHTML = P.map((i) => tileHTML(keys.map((k) => [`assets/${row(k).sprite}`, NS, row(k).rows, i, row(k).row, `r r-${k}`]))).join('');
    $('#dial').innerHTML = keys.map((k) => { const a = agree(k); return `<button data-k="${k}" aria-pressed="false" class="${k === 'copy' ? 'is-loss' : ''}" style="--v:${Math.max(0, a.cos_same).toFixed(3)}"><b class="v">${f2(a.cos_same)}</b><span class="nm">${info[k][0]}</span><span class="ds">${info[k][1]}</span><em></em></button>`; }).join('');
    let cur = -1, touched = still;
    const pick = (j) => {
      cur = j; const k = keys[j];
      press($$('#dial button'), $$('#dial button')[j]);
      $$('#readRow i.r').forEach((el) => el.classList.toggle('on', el.classList.contains(`r-${k}`)));
      const a = agree(k), nm = $('#readName');
      nm.textContent = `${info[k][0]}: the same start is its closest match in ${a.top1} of ${a.n}`; nm.className = k === 'copy' ? 'loss' : '';
    };
    $$('#dial button').forEach((b, j) => b.addEventListener('click', () => { touched = true; pick(j); }));
    pick(0);
    setInterval(() => { if (!touched && seen.s3) pick((cur + 1) % keys.length); }, 2600);
  }

  // ------------------------------------------------------------------ 4: the sheet, an exact toy in the browser
  function sheet() {
    const N = 160, K = 200, GR = OM.grid(K), Z = OM.kicks(N, K, 7), cur = 140;
    const TT = Float32Array.from({ length: K + 1 }, (_, k) => k / K);
    const dens = (k) => { const { a, s } = GR[k], p = []; for (let j = 0; j <= 140; j++) { const x = -2.8 + 5.6 * j / 140; p.push([x, OM.pdf(x, a, s)]); } return p; };
    const S = new Sheet3D($('#hero3d'), { labels: { omega: 'Ω: outcomes, ordered by their start' } });
    let eta = 0, run = null, sorted = false, story = 0;
    const data = () => {
      run = OM.run(N, K, eta, Z, GR);
      S.setData({ n: N, K, X: run.X, t: TT, yr: [-2.8, 2.8], density: dens, yticks: [[-1, '−1'], [0, '0'], [1, '+1']] });
      S.setCursor(cur);
      $('#rMem').textContent = f2(OM.spearman(OM.slice(run.X, N, K)));
      $('#rGapS').textContent = OM.gapToQuantile(OM.slice(run.X, N, cur), OM.quant(GR[cur].a, GR[cur].s, N), true).toFixed(3);
    };
    const setEta = (v) => { eta = v; $('#eta').value = v; $('#etaV').textContent = v.toFixed(2); $('#eta').style.setProperty('--p', `${100 * v}%`); press($$('[data-eta]'), $$('[data-eta]').find((b) => +b.dataset.eta === v)); data(); };
    const setSort = (v) => { sorted = v; $('#sortBtn').setAttribute('aria-pressed', String(v)); S.setSort(v ? 1 : 0); };
    const setPts = (m) => {
      if (m > 0) { const x = OM.trainingSet(m, 11); OM.setData(x, x.map(() => 1), 0.02); } else OM.resetData();
      press($$('[data-pts]'), $$('[data-pts]').find((b) => +b.dataset.pts === m)); data();
    };
    const say = (t) => { $('#story').textContent = t; $('#story').hidden = !t; };
    const stop = () => { story += 1; say(''); $('#storyBtn').textContent = '▶ Play the story'; };
    $('#eta').addEventListener('input', (e) => { stop(); setEta(+e.target.value); });
    $$('[data-eta]').forEach((b) => b.addEventListener('click', () => { stop(); setEta(+b.dataset.eta); }));
    $('#sortBtn').addEventListener('click', () => { stop(); setSort(!sorted); });
    $$('[data-view]').forEach((b) => b.addEventListener('click', () => { S.view(b.dataset.view); press($$('[data-view]'), b); }));
    $$('[data-pts]').forEach((b) => b.addEventListener('click', () => { stop(); setPts(+b.dataset.pts); }));
    const tip = $('#tip');
    S.onhover = (i, k, mx, my) => {
      if (i < 0) { tip.style.display = 'none'; return; }
      tip.innerHTML = `<b>outcome ${i + 1} of ${N}</b> · x<sub>t</sub> = ${f2(run.X[k * N + i])}`;
      tip.style.display = 'block';
      tip.style.left = `${Math.min($('#hero3d').clientWidth - tip.offsetWidth - 8, mx + 16)}px`; tip.style.top = `${my + 16}px`;
    };
    // the story: the same controls, moved for the reader
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    async function tell() {
      const id = ++story, live = () => id === story;
      $('#storyBtn').textContent = '■ Stop';
      const ramp = async (a, b, ms) => { const t0 = performance.now(); while (live()) { const u = Math.min(1, (performance.now() - t0) / ms); setEta(Math.round(lerp(a, b, u) * 20) / 20); if (u >= 1) break; await wait(110); } };
      const steps = [
        [() => { setPts(0); setSort(false); setEta(0); say('No noise (the ODE): every outcome keeps its place. The sheet is smooth.'); }, 2600],
        [() => { say('Turn up the noise: the same outcomes, shredded.'); return ramp(0, 1, 2400); }, 1800],
        [() => { setSort(true); say('Sort each time slice: the shreds lie on the smooth sheet again. Same law, different outcomes.'); }, 3400],
        [() => { setSort(false); setEta(0); setPts(8); say('Now train on 8 points instead of the true density. The exact sheet is a staircase: every outcome lands on a training point.'); }, 4200],
        [() => { say('Full noise does not help. It still lands on the 8 points.'); return ramp(0, 1, 2000); }, 3000],
        [() => { setPts(0); setEta(0); }, 0],
      ];
      for (const [go, ms] of steps) { if (!live()) return; await go(); if (!live()) return; await wait(ms); }
      if (live()) stop();
    }
    $('#storyBtn').addEventListener('click', () => { if ($('#storyBtn').textContent.startsWith('■')) stop(); else tell(); });
    data();
    if (!still) { const once = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { once.disconnect(); tell(); } }, { threshold: 0.55 }); once.observe($('#hero3d')); }
  }

  const fail = (el, e) => { console.error(e); $(el).insertAdjacentHTML('beforeend', ' <b style="color:#ffb4a3">The real-model data could not be loaded here.</b>'); };
  const pC = json('assets/copier.json');
  Promise.all([pC, json('assets/wall.json')]).then(([C, W]) => vote(C, W)).catch((e) => fail('#s1 .lead', e));
  pC.then(blink).catch((e) => fail('#s2 .lead', e));
  json('assets/readers.json').then(readers).catch((e) => fail('#s3 .lead', e));
  try { sheet(); } catch (e) { console.error(e); }
})();
