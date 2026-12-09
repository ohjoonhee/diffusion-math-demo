// The demo page: the weighted average on a map of the training photos, laid out by SigLIP2 + UMAP (scene 1), smaller training sets (2),
// copy against create (3), the average made local (4).
// Data: assets/copier.json, wall.json and local.json, written by realmodel/*.py from the real runs.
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

  const picx = (el, src, cols, rows, row, k0, k1, f) => {
    const [A, B] = el.children;
    if (el._k !== k0 || el._s !== src + row) { bg(A, src, cols, rows, k0, row); bg(B, src, cols, rows, k1, row); el._k = k0; el._s = src + row; }
    B.style.opacity = f.toFixed(3);
  };
  const med = (a) => { const v = a.slice().sort((x, y) => x - y); return (v[Math.floor((v.length - 1) / 2)] + v[Math.ceil((v.length - 1) / 2)]) / 2; };
  const count = (ne) => ne < 1.06 ? '1' : ne >= 100 ? int(ne) : ne >= 10 ? ne.toFixed(0) : ne.toFixed(1);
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
    let om = 0, pos = 0, playing = !still, dirty = true, hold = 0, last = 0, view = 'map';
    const cv = $('#wall'), ctx = cv.getContext('2d'), time = $('#time');
    time.max = n - 1;
    const pic = (el, src, cols, rows, row, k0, k1, f) => {
      const [A, B] = el.children;
      if (el._k !== k0 || el._s !== src) { bg(A, src, cols, rows, k0, row); bg(B, src, cols, rows, k1, row); el._k = k0; el._s = src; }
      B.style.opacity = f.toFixed(3);
    };
    // the map: every training photo where a separate image encoder puts it (SigLIP2 embeddings laid out by UMAP).
    // The floor is the data and height is time. Brightness and the orange pin use the exact pixel-space weights;
    // the encoder only arranges the photos and places the network's guesses.
    let FLOOR = null, VM = 1; const dots = document.createElement('canvas');   // VM: the floor's half-height in map units
    if (WALL.floor) fetch(`assets/${WALL.floor.file}`).then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error('floor')))).then((buf) => { FLOOR = new Uint16Array(buf); let m = 0; for (let i = 1; i < FLOOR.length; i += 2) m = Math.max(m, Math.abs(FLOOR[i] / 32767.5 - 1)); VM = Math.min(1, m * 1.04 || 1); dots.key = ''; dirty = true; }).catch(() => {});
    // the network's path is drawn from the first stop where its guess is as close to a training photo, by the encoder's cosine,
    // as the least close of the network's final faces; earlier guesses are blurs the encoder places less reliably
    const SHARP = Math.min(...WALL.outcomes.map((o) => (o.map && o.map.netfinal_cos) || 0));
    function drawMap(c, O, k0, k1, f, W, dpr) {
      const M = O.map, narrow = W < 700, H = Math.round(narrow ? W * 0.98 : Math.max(440, Math.min(window.innerHeight * 0.7, W * 0.54)));
      if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.height = `${H}px`; }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.globalAlpha = 1; ctx.fillStyle = '#060505'; ctx.fillRect(0, 0, W, H);
      const ms = narrow ? 52 : Math.max(66, Math.min(96, H * 0.17)), s = narrow ? 15 : Math.max(20, Math.min(30, W / 52));
      const left = narrow || !$('.hero .title') ? 6 : W * 0.37, ax0 = left + s / 2, ax1 = W - 8 - s / 2, top = ms + 28, fb = H - (narrow ? 14 : $('.walltag').offsetHeight + 26) - s / 2;
      const rise = (fb - top) * 0.36, ft = top + rise, SH = 0.16;       // t = 999 stands this high above the floor; the floor is sheared to read as a plane
      const sx = (ax1 - ax0) / 2 / (1 + SH), sy = (fb - ft) / 2, mx = (ax0 + ax1) / 2, my = (ft + fb) / 2;
      const cl = (v) => Math.max(-1, Math.min(1, v));
      const FX = (u, v) => { u = cl(u); v = cl(v / VM); return [mx + (u + SH * v) * sx, my - v * sy]; };
      // the floor: its outline, then all the training photos as dots
      const q4 = [FX(-1, -VM), FX(1, -VM), FX(1, VM), FX(-1, VM)];
      ctx.beginPath(); q4.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
      ctx.fillStyle = 'rgba(255,255,255,0.018)'; ctx.fill(); ctx.strokeStyle = 'rgba(255,255,255,0.09)'; ctx.lineWidth = 1; ctx.stroke();
      const key = `${W}|${H}|${dpr}|${VM}`;
      if (FLOOR && dots.key !== key) {
        dots.width = cv.width; dots.height = cv.height; dots.key = key;
        const d = dots.getContext('2d'), r = narrow ? 1 : 1.35; d.setTransform(dpr, 0, 0, dpr, 0, 0); d.clearRect(0, 0, W, H); d.fillStyle = 'rgba(232,220,206,0.24)';
        for (let i = 0; i < FLOOR.length; i += 2) { const [x, y] = FX(FLOOR[i] / 32767.5 - 1, FLOOR[i + 1] / 32767.5 - 1); d.fillRect(x - r / 2, y - r / 2, r, r); }
      }
      if (FLOOR && dots.key === key) ctx.drawImage(dots, 0, 0, W, H);
      // the time axis, at the back right corner
      const font = getComputedStyle(document.body).fontFamily, [cx, cy] = q4[2];
      ctx.strokeStyle = 'rgba(255,255,255,0.22)'; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx, cy - rise); ctx.stroke();
      ctx.font = `11.5px ${font}`; ctx.fillStyle = 'rgba(255,255,255,0.5)'; ctx.textAlign = 'right';
      ctx.fillText('t = 999', cx - 6, cy - rise + 10); ctx.fillText('t = 0', cx - 6, cy - 4);
      // the wall's photos, each as bright as its weight
      const cols = WALL.cols, T = WALL.tile, A = c.cells[k0], Bc = c.cells[k1];
      if (!c.br) { c.br = new Float32Array(A.length); c.ord = Array.from(A, (_, i) => i); }
      for (let i = 0; i < A.length; i++) c.br[i] = lerp(A[i], Bc[i], f) / 255;
      c.ord.sort((u, v) => c.br[u] - c.br[v]);
      for (const i of c.ord) {
        const [x, y] = FX(M.xy[i][0], M.xy[i][1]);
        ctx.globalAlpha = 0.07 + 0.93 * Math.pow(c.br[i], 1.15);
        ctx.drawImage(c.img, (i % cols) * T, Math.floor(i / cols) * T, T, T, x - s / 2, y - s / 2, s, s);
      }
      // the two paths: a thin shadow on the floor, and the path itself at the height of its time
      if (c.kb == null) { const j = M.net_cos ? M.net_cos.findIndex((v) => v >= SHARP) : 0; c.kb = j < 0 ? n - 1 : j; }
      const hOf = (k) => rise * WALL.ts[k] / 999, hNow = rise * lerp(WALL.ts[k0], WALL.ts[k1], f) / 999;
      const trail = (path, col, from) => {
        const cu = lerp(path[k0][0], path[k1][0], f), cw = lerp(path[k0][1], path[k1][1], f), e = FX(cu, cw), on = k0 >= from;
        if (on) for (const [lift, al, lw] of [[0, 0.45, 1.3], [1, 0.95, 2.5]]) {
          ctx.beginPath();
          for (let k = from; k <= k0; k++) { const [x, y] = FX(path[k][0], path[k][1]); if (k > from) ctx.lineTo(x, y - lift * hOf(k)); else ctx.moveTo(x, y - lift * hOf(k)); }
          ctx.lineTo(e[0], e[1] - lift * hNow); ctx.globalAlpha = al; ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.lineJoin = 'round'; ctx.stroke();
        }
        const al = on ? 1 : 0.4;
        ctx.globalAlpha = 0.7 * al; ctx.strokeStyle = col; ctx.lineWidth = 1.2; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(e[0], e[1] - hNow); ctx.lineTo(e[0], e[1]); ctx.stroke(); ctx.setLineDash([]);
        ctx.globalAlpha = al; ctx.fillStyle = col; ctx.beginPath(); ctx.arc(e[0], e[1], narrow ? 3.5 : 4.5, 0, 6.2832); ctx.fill();
        ctx.strokeStyle = '#060505'; ctx.lineWidth = 1.5; ctx.stroke();
        return [e[0], e[1] - hNow, al, cu, cw, e[1]];
      };
      const g = c.gimg.naturalWidth / n;
      const face = ([x, y, al], row, col, label, side) => {
        const bx = Math.min(W - ms - 6, Math.max(left, side < 0 ? x - ms - 5 : x + 5)), by = Math.max(20, y - ms - 6);
        ctx.globalAlpha = al; ctx.drawImage(c.gimg, k0 * g, row * g, g, g, bx, by, ms, ms);
        ctx.globalAlpha = al * f; ctx.drawImage(c.gimg, k1 * g, row * g, g, g, bx, by, ms, ms);
        ctx.globalAlpha = al; ctx.lineWidth = 2.5; ctx.strokeStyle = col; ctx.strokeRect(bx, by, ms, ms);
        ctx.font = `600 ${narrow ? 11 : 12.5}px ${font}`; ctx.shadowColor = '#000'; ctx.shadowBlur = 6; ctx.fillStyle = col;
        const tw = ctx.measureText(label).width;
        if (side < 0) { ctx.textAlign = 'right'; ctx.fillText(label, Math.max(left + tw, bx + ms), by - 7); } else { ctx.textAlign = 'left'; ctx.fillText(label, Math.min(W - 6 - tw, bx), by - 7); }
        ctx.shadowBlur = 0; ctx.globalAlpha = 1;
      };
      const pn = trail(M.net, '#62c7e3', c.kb), pe = trail(M.exact, '#ff6b47', 0);
      const sd = pe[0] <= pn[0] ? -1 : 1;                           // the pin further left gets its picture on the left
      face(pn, 0, '#62c7e3', 'the trained network', -sd); face(pe, 1, '#ff6b47', 'the weighted average', sd);
      // two lenses, once the paths have settled: the place where each one ends, seen from above and magnified
      const za = smooth(n - 8, n - 4, pos);
      if (za > 0.01 && FLOOR) {
        const R = 5 * WALL.floor.train_nn_gap_median, z = Math.round(Math.min(narrow ? 86 : 132, top + rise - 44)), k = z / (2 * R), y0 = 30, tz = narrow ? 16 : 22;
        const lens = (x0, P, col, label) => {
          const mxz = x0 + z / 2, myz = y0 + z / 2;
          ctx.globalAlpha = za; ctx.fillStyle = '#100d0c'; ctx.fillRect(x0, y0, z, z);
          ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, z, z); ctx.clip();
          ctx.fillStyle = 'rgba(232,220,206,0.8)';
          for (let i = 0; i < FLOOR.length; i += 2) {
            const du = FLOOR[i] / 32767.5 - 1 - P[3], dv = FLOOR[i + 1] / 32767.5 - 1 - P[4];
            if (Math.abs(du) < R * 1.1 && Math.abs(dv) < R * 1.1) { ctx.beginPath(); ctx.arc(mxz + du * k, myz - dv * k, narrow ? 2.2 : 3, 0, 6.2832); ctx.fill(); }
          }
          for (const i of c.ord) {
            const du = M.xy[i][0] - P[3], dv = M.xy[i][1] - P[4];
            if (c.br[i] > 0.5 && Math.abs(du) < R * 1.3 && Math.abs(dv) < R * 1.3) { ctx.globalAlpha = za * c.br[i]; ctx.drawImage(c.img, (i % cols) * T, Math.floor(i / cols) * T, T, T, mxz + du * k - tz / 2, myz - dv * k - tz / 2, tz, tz); }
          }
          ctx.globalAlpha = za; ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(mxz, myz, tz * 0.78, 0, 6.2832); ctx.stroke();
          ctx.restore();
          ctx.globalAlpha = za; ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.strokeRect(x0, y0, z, z);
          ctx.globalAlpha = 0.35 * za; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(mxz, y0 + z); ctx.lineTo(P[0], P[5]); ctx.stroke();
          ctx.globalAlpha = za; ctx.font = `600 ${narrow ? 10.5 : 12}px ${font}`; ctx.textAlign = 'left'; ctx.fillStyle = col; ctx.fillText(label, x0, y0 - 7);
        };
        const zx = Math.round(1 / (2 * R / z) / sx);
        lens(left + 4, pe, '#ff6b47', narrow ? 'average, zoom' : `the average ends here (×${zx})`);
        lens(left + 4 + z + (narrow ? 10 : 46), pn, '#62c7e3', narrow ? 'network, zoom' : `the network ends here (×${zx})`);
        ctx.globalAlpha = 1;
      }
    }
    function draw() {
      const c = cache[om]; if (!c) return;
      const k0 = Math.min(n - 2, Math.floor(pos)), k1 = k0 + 1, f = pos - k0, O = WALL.outcomes[om];
      pic($('#gE'), gsrc(om), n, 2, 1, k0, k1, f); pic($('#gN'), gsrc(om), n, 2, 0, k0, k1, f); pic($('#gX'), xsrc(om), n, 1, 0, k0, k1, f);
      const ne = Math.exp(lerp(Math.log(O.neff[k0]), Math.log(O.neff[k1]), f)), tw = lerp(O.top_w[k0], O.top_w[k1], f);
      const t = Math.round(lerp(WALL.ts[k0], WALL.ts[k1], f)), one = ne < 1.06;
      $('#nBig').textContent = count(ne);
      $('#nUnit').textContent = one ? 'training photo carries the average' : 'training photos carry the average';
      $('#nNote').textContent = ne < 2 && t >= 450 ? 'and the image is still noise to the eye' : `of ${int(WALL.n_candidates)}`;
      $('#tLab').textContent = `t = ${t} of 1,000`;
      time.style.setProperty('--p', `${(100 * pos / (n - 1)).toFixed(2)}%`);
      // the wall
      const W = cv.clientWidth; if (!W) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1), cols = WALL.cols, rows = WALL.rows, T = WALL.tile;
      if (view === 'map' && O.map) { drawMap(c, O, k0, k1, f, W, dpr); return; }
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
    $$('[data-wv]').forEach((b) => b.addEventListener('click', () => { view = b.dataset.wv; press($$('[data-wv]'), b); $('#wallTag').hidden = view !== 'map'; $('#wallTag2').hidden = view === 'map'; dirty = true; }));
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

  // ------------------------------------------------------------------ smaller training sets
  function sizes(C, WALL) {
    const n = C.stops.length, OS = WALL.outcomes, S = WALL.sizes, NT = WALL.n_candidates, ts = WALL.ts, N3 = [S[0], S[1], NT];
    const curves = (O) => [O.sub.neff[0], O.sub.neff[1], O.neff];
    const src = (i, j) => j < 2 ? [`assets/${OS[i].sub_sprite}`, j] : [`assets/copier_guess_${pad2(i)}.jpg`, 1];
    const end = (a) => { const k = a.findIndex((v) => v < 2); return k < 0 ? ts[ts.length - 1] : ts[k]; };
    const ends = OS.map((O) => curves(O).map(end)), em = [0, 1, 2].map((j) => med(ends.map((e) => e[j])));
    const sooner = ends.filter((e) => e[2] > e[0]).length;
    $('#sizes').innerHTML = N3.map((N, j) => `<figure class="sz"><div class="pic" id="sz${j}"><i></i><i></i></div><figcaption><b class="nn" id="szn${j}">–</b><span><b>of ${int(N)} photos</b> carry the average</span></figcaption></figure>`).join('');
    $('#nSay').innerHTML = `Median of ${OS.length} starts: fewer than two photos carry the average from <b>t = ${Math.round(em[0])}</b> with ${int(N3[0])} photos, <b>t = ${Math.round(em[1])}</b> with ${int(N3[1])}, and <b>t = ${Math.round(em[2])}</b> with ${int(N3[2])}.`;
    $('#capN').textContent = `A hundred times more photos moved the ending by ${Math.abs(Math.round(em[0] - em[2]))} of the 1,000 time steps at the median. In ${sooner} of ${OS.length} starts the largest set ended sooner than the smallest: more photos also means a closer photo, and a closer photo wins faster. The smaller sets are random parts of the ${int(NT)} (photos with their mirror images), read against the same noisy images. Early in the run the count does scale with the size of the set; the ending does not.`;
    const w = 560, h = 300, L = 60, Rm = 12, Tp = 14, Bm = 30, tA = 999, tB = 599, yM = 5;
    const X = (t) => L + (tA - t) / (tA - tB) * (w - L - Rm), Y = (v) => Tp + (1 - Math.log10(Math.max(1, v)) / yM) * (h - Tp - Bm), col = ['#8f6a5e', '#d27a5f', '#ff6b47'];
    function chart(O) {
      let g = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Photos that carry the average against time, for three sizes of training set">`;
      for (let e = 0; e <= yM; e++) g += `<line x1="${L}" x2="${w - Rm}" y1="${Y(10 ** e)}" y2="${Y(10 ** e)}" stroke="#36322d" stroke-width="${e ? 0.6 : 1}"/><text x="${L - 6}" y="${Y(10 ** e) + 4}" text-anchor="end">${int(10 ** e)}</text>`;
      for (let t = 900; t >= 600; t -= 100) g += `<text x="${X(t)}" y="${h - 10}" text-anchor="middle">t = ${t}</text>`;
      curves(O).forEach((a, j) => {
        g += `<polyline fill="none" stroke="${col[j]}" stroke-width="${j === 2 ? 3 : 2}" points="${a.map((v, k) => ts[k] >= tB ? `${X(ts[k]).toFixed(1)},${Y(v).toFixed(1)}` : '').join(' ')}"/><text x="${X(ts[1]) + 4}" y="${Y(a[1]) - 6}" style="fill:${col[j]};font-weight:600">${int(N3[j])} photos</text>`;
      });
      return g + `<line id="nCur" x1="0" x2="0" y1="${Tp}" y2="${h - Bm}" stroke="#f1ece2" stroke-width="1.5"/></svg>`;
    }
    let o = -1, pos = 0, playing = !still, hold = 0, last = 0, dirty = true, busy = false;
    const time = $('#timeN'); time.max = n - 1;
    function show(i) {
      busy = true;
      Promise.all([load(src(i, 0)[0]), load(src(i, 2)[0])]).then(() => { o = i; pos = 0; hold = 0; time.value = 0; $('#nChart').innerHTML = chart(OS[i]); busy = false; dirty = true; }).catch(() => { busy = false; });
    }
    function draw() {
      if (o < 0) return;
      const k0 = Math.min(n - 2, Math.floor(pos)), k1 = k0 + 1, f = pos - k0, cs = curves(OS[o]);
      for (let j = 0; j < 3; j++) {
        const [u, row] = src(o, j); picx($(`#sz${j}`), u, n, 2, row, k0, k1, f);
        $(`#szn${j}`).textContent = count(Math.exp(lerp(Math.log(cs[j][k0]), Math.log(cs[j][k1]), f)));
      }
      const t = lerp(ts[k0], ts[k1], f), cur = $('#nCur');
      if (cur) { const x = Math.min(w - Rm, X(t)); cur.setAttribute('x1', x); cur.setAttribute('x2', x); }
      $('#tN').textContent = `t = ${Math.round(t)}`;
      time.style.setProperty('--p', `${(100 * pos / (n - 1)).toFixed(2)}%`);
    }
    const setPlay = (v) => { playing = v; $('#playN').textContent = v ? '❚❚' : '▶'; $('#playN').setAttribute('aria-label', v ? 'Pause' : 'Play'); };
    $('#playN').addEventListener('click', () => { if (!playing && pos >= n - 1.001) pos = 0; setPlay(!playing); hold = 0; });
    time.addEventListener('input', () => { pos = +time.value; setPlay(false); dirty = true; });
    function frame(now) {
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0; last = now;
      if (playing && seen.sN && o >= 0 && !busy) {
        if (pos >= n - 1) { hold += dt; if (hold > 2.4) show((o + 1) % OS.length); }
        else pos = Math.min(n - 1, pos + dt * 2.2);
        time.value = pos; dirty = true;
      }
      if (dirty) { dirty = false; draw(); }
      requestAnimationFrame(frame);
    }
    setPlay(playing); show(0); requestAnimationFrame(frame);
    if (still) { pos = 16; time.value = 16; }
  }

  // ------------------------------------------------------------------ the average made local
  function local(Lc) {
    const n = Lc.n, P = Lc.patches, order = P.map((_, j) => j).sort((a, b) => P[b] - P[a]), idx = Array.from({ length: n }, (_, i) => i);
    const name = (q) => q >= Lc.res ? 'The whole image' : `A window of ${q} pixels`;
    const copies = (j) => Lc.runs[j].rmse_to_nearest_photo.filter((v) => v < 0.02).length;
    $('#locOut').innerHTML = idx.map((i) => tileHTML(order.map((j) => ['assets/local.jpg', n, 2 * P.length, i, 2 * j, `r r-p${j}`]))).join('');
    $('#locSrc').innerHTML = idx.map((i) => tileHTML(order.map((j) => ['assets/local_src.png', n, P.length, i, j, `r px r-p${j}`]))).join('');
    $('#locNear').innerHTML = idx.map((i) => tileHTML(order.map((j) => ['assets/local.jpg', n, 2 * P.length, i, 2 * j + 1, `r r-p${j}`]))).join('');
    $('#pdial').innerHTML = order.map((j) => `<button data-j="${j}" aria-pressed="false" class="${P[j] >= Lc.res ? 'is-loss' : ''}" style="--v:${(copies(j) / n).toFixed(3)}"><b class="v">${copies(j)} of ${n}</b><span class="nm">${name(P[j])}</span><span class="ds">${P[j] >= Lc.res ? 'The loss\'s exact answer. ' : ''}outputs are copies of a training photo</span><em></em></button>`).join('');
    let cur = -1, touched = still;
    const pick = (q) => {
      cur = q; const j = order[q], R = Lc.runs[j];
      press($$('#pdial button'), $$('#pdial button')[q]);
      $$('#sL i.r').forEach((el) => el.classList.toggle('on', el.classList.contains(`r-p${j}`)));
      $('#locName').textContent = `${name(P[j])}: each face draws on ${int(med(R.n_source_photos))} ${med(R.n_source_photos) === 1 ? 'photo' : 'photos'} at the median, and its nearest training photo is ${f2(med(R.rmse_to_nearest_photo))} away. Two training photos are ${f2(Lc.photo_rmse_to_nearest_other_photo_median)} apart.`;
    };
    $$('#pdial button').forEach((b, q) => b.addEventListener('click', () => { touched = true; pick(q); }));
    pick(0);
    setInterval(() => { if (!touched && seen.sL) pick((cur + 1) % order.length); }, 3200);
  }

  const fail = (el, e) => { console.error(e); $(el).insertAdjacentHTML('beforeend', ' <b style="color:#ffb4a3">The real-model data could not be loaded here.</b>'); };
  const pC = json('assets/copier.json');
  if ($('#wall')) Promise.all([pC, json('assets/wall.json?v=3')]).then(([C, W]) => vote(C, W)).catch((e) => fail('#s1 .lead', e));
  pC.then(blink).catch((e) => fail('#s2 .lead', e));
  Promise.all([pC, json('assets/wall.json?v=3')]).then(([C, W]) => sizes(C, W)).catch((e) => fail('#sN .lead', e));
  json('assets/local.json').then(local).catch((e) => fail('#sL .lead', e));
})();
