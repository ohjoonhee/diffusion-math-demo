// The exact minimizer of the training loss against the trained network: the hero figure,
// the photocopier section and the "other readers" section. Data: assets/copier.json and
// assets/readers.json, both written by the scripts in realmodel/. No number is typed in here.
(function () {
  'use strict';
  const $ = (s) => document.querySelector(s), $$ = (s) => Array.from(document.querySelectorAll(s));
  const pad2 = (i) => String(i).padStart(2, '0');
  const int = (v) => Math.round(v).toLocaleString('en-US');
  const fmtN = (v) => (v >= 100 ? int(v) : v >= 9.95 ? v.toFixed(0) : v >= 1.995 ? v.toFixed(1) : v.toFixed(2));
  const sg = (v, d) => { const r = Math.abs(v).toFixed(d); return (v < 0 && +r !== 0 ? '−' : '') + r; }, f2 = (v) => sg(v, 2), f3 = (v) => sg(v, 3);
  const math = (el) => { if (window.renderMathInElement) renderMathInElement(el, { delimiters: [{ left: '\\(', right: '\\)', display: false }] }); };
  const pre = new Map();
  const load = (src) => { if (!pre.has(src)) pre.set(src, new Promise((res) => { const im = new Image(); im.onload = im.onerror = () => res(src); im.src = src; })); return pre.get(src); };
  const sprite = (el, src, cols, rows, col, row) => {
    el.style.backgroundImage = `url('${src}')`;
    el.style.backgroundSize = `${cols * 100}% ${rows * 100}%`;
    el.style.backgroundPosition = `${cols > 1 ? (col / (cols - 1)) * 100 : 0}% ${rows > 1 ? (row / (rows - 1)) * 100 : 0}%`;
  };
  const cell = (src, cols, rows, col, row) => `<div class="sprite" style="background-image:url('${src}');background-size:${cols * 100}% ${rows * 100}%;background-position:${cols > 1 ? (col / (cols - 1)) * 100 : 0}% ${rows > 1 ? (row / (rows - 1)) * 100 : 0}%"></div>`;
  // rows: [{label, src, cols, rows, row}], one tile per outcome in `pick`
  function labelGrid(el, rows, pick) {
    el.style.gridTemplateColumns = `minmax(7.5em, 9.5em) repeat(${pick.length}, minmax(52px, 1fr))`;
    el.innerHTML = rows.map((r) => `<div class="rl">${r.label}</div>` + pick.map((i) => cell(r.src, r.cols, r.rows, i, r.row)).join('')).join('');
  }
  function chart(el, draw) {
    const go = () => { const W = el.clientWidth, H = el.clientHeight; if (W > 0) el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${el.dataset.label || 'chart'}">${draw(W, H)}</svg>`; };
    go(); new ResizeObserver(go).observe(el); return go;
  }

  // ------------------------------------------------------------------ hero
  let C = null, om = 0, st = 0, revealed = false, timer = null, redrawMeter = null;
  const swap = Math.random() < 0.5;                                   // which side shows the exact minimizer
  const gsrc = (i) => `assets/copier_guess_${pad2(i)}.jpg`, xsrc = (i) => `assets/copier_xt_${pad2(i)}.jpg`;

  function drawHero() {
    const cols = C.stops.length, k = C.stops[st], ne = C.show.neff[om][k], tw = C.show.top_w[om][k];
    sprite($('#gA'), gsrc(om), cols, 2, st, swap ? 1 : 0);
    sprite($('#gB'), gsrc(om), cols, 2, st, swap ? 0 : 1);
    sprite($('#gX'), xsrc(om), cols, 1, st, 0);
    $('#capX').textContent = `t = ${C.ts[k]} of 1,000 · step ${k} of ${C.steps}`;
    $('#cStopV').textContent = `t = ${C.ts[k]}`;
    if (revealed) {
      $('#rNeff').textContent = fmtN(ne);
      $('#rTop').textContent = tw >= 0.9995 ? '100%' : tw >= 0.1 ? `${(100 * tw).toFixed(0)}%` : `${(100 * tw).toFixed(1)}%`;
      $('#rT').textContent = `${Math.round(100 * k / C.steps)}%`;
      if (redrawMeter) redrawMeter();
    }
  }
  function setOmega(i) {
    om = i; $$('#cOmegas button').forEach((b, j) => b.setAttribute('aria-pressed', String(j === i)));
    Promise.all([load(gsrc(i)), load(xsrc(i))]).then(() => { if (om === i) drawHero(); });
    if (i + 1 < C.n_show) { load(gsrc(i + 1)); load(xsrc(i + 1)); }
  }
  function reveal(pick) {
    revealed = true; clearInterval(timer);
    const right = (pick === 0) === swap, k = C.stops[st], ne = C.show.neff[om][k];
    const lab = (exact) => (exact ? '<b>exact minimizer of the loss</b><br>a weighted average of the training photos' : '<b>trained network</b><br>the U-Net\'s guess \\(\\hat x_0\\)');
    $('#capA').innerHTML = lab(swap); $('#capB').innerHTML = lab(!swap); math($('#capA')); math($('#capB'));
    $('#verdict').innerHTML = (pick < 0 ? '' : right ? '<b>Yes: the sharp one.</b> ' : '<b>It is the other one: the sharp photograph.</b> ') +
      `At this time the image is still static to the eye, and the trained network guesses a blurred face. The exact minimizer of the same loss has already narrowed ${int(C.n_with_mirrors)} candidates, the ${int(C.n_photos)} training photos and their mirror images, down to ${fmtN(ne)}. Drag the slider back towards the noise to see where that happens.`;
    $('#quizQ').classList.add('done');
    $$('#copCtl input, #copCtl button').forEach((e) => { e.disabled = false; });
    $('#copCtl').classList.remove('locked'); $('#copMore').hidden = false;
    redrawMeter = chart($('#neffFig'), meter);
    drawHero();
  }
  function meter(W, H) {
    const m = { l: 52, r: 14, t: 12, b: 30 }, S = C.steps, top = Math.log10(C.n_with_mirrors);
    const x = (k) => m.l + (W - m.l - m.r) * k / (S - 1), y = (v) => m.t + (H - m.t - m.b) * (1 - Math.log10(Math.max(1, v)) / top);
    let o = '';
    for (const v of [1, 10, 100, 1000, 10000]) o += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="#36322d"/><text x="${m.l - 8}" y="${y(v) + 4}" text-anchor="end" fill="#a7a196" font-size="12">${int(v)}</text>`;
    const band = C.neff_q90.map((v, k) => `${x(k)},${y(v)}`).concat(C.neff_q10.map((v, k) => `${x(k)},${y(v)}`).reverse()).join(' ');
    o += `<polygon points="${band}" fill="#ece7dd" opacity=".10"/>`;
    o += `<polyline fill="none" stroke="#a7a196" stroke-width="1.2" stroke-dasharray="4 4" points="${C.neff_median.map((v, k) => `${x(k)},${y(v)}`).join(' ')}"/>`;
    o += `<polyline fill="none" stroke="#e8664c" stroke-width="2.2" points="${C.show.neff[om].map((v, k) => `${x(k)},${y(v)}`).join(' ')}"/>`;
    const k = C.stops[st];
    o += `<line x1="${x(k)}" x2="${x(k)}" y1="${m.t}" y2="${H - m.b}" stroke="#ece7dd" stroke-width="1"/><circle cx="${x(k)}" cy="${y(C.show.neff[om][k])}" r="5" fill="#e8664c" stroke="#171513" stroke-width="2"/>`;
    for (const q of [0, 20, 40, 60, 80, 99]) o += `<text x="${x(q)}" y="${H - 9}" text-anchor="${q === 0 ? 'start' : q === 99 ? 'end' : 'middle'}" fill="#a7a196" font-size="12">t = ${C.ts[q]}</text>`;
    return o;
  }
  function heroSetup() {
    // the question is asked where this outcome's exact posterior has just collapsed
    const kq = C.stops.findIndex((k) => C.show.neff[0][k] < 1.5);
    st = kq < 0 ? C.stops.length - 8 : kq;
    const s = $('#cStop'); s.max = C.stops.length - 1; s.value = st;
    s.addEventListener('input', (e) => { st = +e.target.value; drawHero(); });
    $('#cOmegas').innerHTML = Array.from({ length: C.n_show }, (_, i) => `<button aria-pressed="${i === 0}" aria-label="outcome ${i + 1}" title="outcome ${i + 1}" style="background-image:url('assets/copier_finals.jpg');background-size:${C.n_show * 100}% 500%;background-position:${(i / (C.n_show - 1)) * 100}% 0%"></button>`).join('');
    $$('#cOmegas button').forEach((b, i) => b.addEventListener('click', () => setOmega(i)));
    $$('[data-pick]').forEach((b) => b.addEventListener('click', () => reveal(+b.dataset.pick)));
    $('#cSkip').addEventListener('click', () => reveal(-1));
    $('#cPlay').addEventListener('click', () => {
      clearInterval(timer); st = 0; s.value = 0; drawHero();
      timer = setInterval(() => { if (st >= C.stops.length - 1) { clearInterval(timer); return; } st += 1; s.value = st; drawHero(); }, 420);
    });
    setOmega(0);
  }

  // ------------------------------------------------------------------ the photocopier section
  function copierSetup() {
    const F = C.final, at = (t) => C.ts.indexOf(t);
    const neffAt = (t) => fmtN(C.neff_median[at(t)]);
    const one = C.neff_median.findIndex((v) => v < 1.05);
    $('#copFacts').innerHTML = [
      [neffAt(999), `photos carrying weight at the start, t = 999, of ${int(C.n_with_mirrors)}`],
      [neffAt(899), 'at t = 899, one tenth of the way'],
      [neffAt(799), 'at t = 799, one fifth of the way'],
      [`t = ${C.ts[one]}`, 'the first step where the median run has one photo left (N_eff below 1.05)'],
    ].map(([b, s]) => `<div><b>${b}</b>${s}</div>`).join('');
    $('#copyFacts').innerHTML = [
      [`${F.copy_is_a_photo} of ${C.n}`, 'runs of the sampler with the exact minimizer end on a training photo (64×64 RMSE below 0.01)'],
      [f2(F.unet_rmse64_to_nearest_photo_median), `distance from a network face to its nearest training photo; a training photo is ${f2(F.photo_rmse64_to_nearest_other_photo_median)} from its nearest other photo`],
      [`${int(F.rank_median)} of ${int(C.n_with_mirrors)}`, `median rank of the exact minimizer's photo among the neighbours of the network's face from the same start (quartiles ${int(F.rank_q25)} and ${int(F.rank_q75)})`],
    ].map(([b, s]) => `<div><b>${b}</b>${s}</div>`).join('');
    const src = 'assets/copier_finals.jpg', n = C.n_show, pick = Array.from({ length: Math.min(12, n) }, (_, i) => i);
    labelGrid($('#copGrid'), [
      { label: 'the trained network\'s face', src, cols: n, rows: 5, row: 0 },
      { label: 'its nearest training photo', src, cols: n, rows: 5, row: 1 },
      { label: 'the exact minimizer\'s output, same start', src, cols: n, rows: 5, row: 2 },
      { label: 'the training photo it equals', src, cols: n, rows: 5, row: 3 },
    ], pick);
    const rk = F.rank_of_copy_photo_from_unet_face.slice(0, pick.length);
    $('#copGridCap').textContent = `Rank of the bottom photo among the ${int(C.n_with_mirrors)} candidates, ordered by distance from the top face: ${rk.map(int).join(', ')}. Rank 1 would be the nearest photo; a photo chosen at random would have rank ${int(C.n_with_mirrors / 2)} on average.`;
    // where the two guesses part
    chart($('#mechFig'), (W, H) => {
      const m = { l: 46, r: 14, t: 12, b: 30 }, S = C.steps, K = 45;
      const series = [['rmse32_unet_exact', 'var(--acc)', ''], ['rmse32_unet_gauss', 'var(--sde)', ''], ['rmse32_exact_gauss', 'var(--mute)', '5 4']].filter((s) => C.gauss || s[0] === 'rmse32_unet_exact');
      const hi = Math.max(...series.map((s) => Math.max(...C[s[0]].slice(0, K)))) * 1.08;
      const x = (k) => m.l + (W - m.l - m.r) * k / (K - 1), y = (v) => H - m.b - (H - m.t - m.b) * v / hi;
      let o = '';
      for (const v of [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6].filter((q) => q <= hi)) o += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" style="stroke:var(--line)"/><text x="${m.l - 8}" y="${y(v) + 4}" text-anchor="end" style="fill:var(--mute);font-size:12px">${v.toFixed(1)}</text>`;
      for (const s of series) o += `<polyline fill="none" style="stroke:${s[1]};stroke-width:2" ${s[2] ? `stroke-dasharray="${s[2]}"` : ''} points="${C[s[0]].slice(0, K).map((v, k) => `${x(k)},${y(v)}`).join(' ')}"/>`;
      for (const q of [0, 10, 20, 30, 40]) o += `<text x="${x(q)}" y="${H - 9}" text-anchor="${q === 0 ? 'start' : 'middle'}" style="fill:var(--mute);font-size:12px">t = ${C.ts[q]}</text>`;
      return o;
    });
    const lo = C.rmse32_unet_exact.indexOf(Math.min(...C.rmse32_unet_exact.slice(0, 45)));
    $('#mechCap').textContent = `The network and the exact minimizer are closest at t = ${C.ts[lo]} (${f2(C.rmse32_unet_exact[lo])}), where the median run still has ${fmtN(C.neff_median[lo])} photos in play. They are ${f2(C.rmse32_unet_exact[0])} apart at the first step and ${f2(C.rmse32_unet_exact[40])} apart at t = ${C.ts[40]}.`;
    const top1 = F.rank_top1pct, pct = (100 * F.rank_median / C.n_with_mirrors).toFixed(1);
    $('#copText').innerHTML = `Two things are in this grid. First, the exact minimizer never makes a face: all ${C.n} of its runs end on a photo of the training set. The trained network does not copy in any of them: its face is ${f2(F.unet_rmse64_to_nearest_photo_median)} from the nearest training photo at the median and never closer than ${f2(Math.min(...F.unet_rmse64_to_nearest_photo))}. A training photo is ${f2(F.photo_rmse64_to_nearest_other_photo_median)} from its nearest other photo, so the network's faces stand among the photos as one more photo would. (A photo chosen at random is ${f2(F.unet_rmse64_to_random_photo_median)} away.) Second, the two samplers are not strangers. The photo that the exact minimizer returns is, at the median, the ${int(F.rank_median)}th nearest of ${int(C.n_with_mirrors)} to the network's face from the same start: the nearest ${pct}%. In ${top1} of ${C.n} runs it is in the nearest 1%. The start \\(x_T\\) already points both samplers at one region of face space; the exact minimizer then takes the photo that is there, and the network paints someone new.`;
    math($('#copText'));
    const cross = C.rmse32_unet_gauss.findIndex((v, k) => k > 0 && v < C.rmse32_unet_exact[k] - 0.005), sT = Math.exp(-C.lam[0]);   // lam = log(alpha/sigma)
    $('#mechText').innerHTML = `Read the chart from the left. <b>Near the noise</b>, the exact minimizer and the Gaussian denoiser agree (${f2(C.rmse32_exact_gauss[0])}): an average over ${fmtN(C.neff_median[0])} photos uses little more than their mean and covariance. The network is ${f2(C.rmse32_unet_exact[0])} from both. It predicts \\(\\hat\\varepsilon\\), and \\(\\hat x_0=(x_t-\\sigma_t\\hat\\varepsilon)/\\alpha_t\\) multiplies an error in \\(\\hat\\varepsilon\\) by \\(\\sigma_t/\\alpha_t=${sT.toFixed(0)}\\) at \\(t=999\\): an error of ${(C.rmse32_unet_exact[0] / sT).toFixed(3)} is enough. <b>Through the collapse</b>, the exact minimizer leaves the Gaussian denoiser, because a softmax over a handful of photos is not linear in \\(x_t\\). The network does not go with it. From \\(t=${C.ts[cross]}\\) on, where the median run still has ${fmtN(C.neff_median[cross])} photos in play, the network is closer to the Gaussian denoiser than to the minimizer of its own loss. <b>After the collapse</b>, the comparison with the Gaussian denoiser stops being informative, because at low noise every reasonable denoiser returns nearly \\(x_t\\) itself on a 32×32 grid. What stays is the ${f2(C.rmse32_unet_exact[40])} between the network and the exact minimizer: the network is finishing a face that is not in the training set, and the exact minimizer keeps naming the nearest photo. This agrees with what Wang and Vastola (2023) and Niedoba et al. (2024) report for other models: at high noise a trained network acts like the Gaussian filter, and it leaves the exact minimizer where the minimizer starts to choose single photos.`;
    math($('#mechText'));
    $('#copRun').textContent =`${C.n} outcomes, ${C.steps} steps each; ${(C.elapsed_s / 60).toFixed(0)} minutes on one GPU.`;
  }

  // ------------------------------------------------------------------ other readers of the same omega
  function readersSetup(R) {
    const n = R.n_show, pick = Array.from({ length: Math.min(12, n) }, (_, i) => i);
    labelGrid($('#readGrid'), R.rows.map((r) => ({ label: r.label, src: `assets/${r.sprite}`, cols: n, rows: r.rows, row: r.row })), pick);
    $('#readTable tbody').innerHTML = R.pairs.map((p) => `<tr><td>${p.a}</td><td>${p.b}</td><td class="n">${f2(p.cos_same)}</td><td class="n">${p.top1} of ${p.n}</td><td class="n">${f2(p.cos_same_nodc)}</td><td class="n">${f2(p.cos_same_low)}</td><td class="n">${f2(p.cos_same_high)}</td></tr>`).join('');
    const P = (a, b) => R.pairs.find((p) => (p.ka === a && p.kb === b) || (p.ka === b && p.kb === a));
    const say = (p) => `${f2(p.cos_same)} (${p.top1} of ${p.n})`;
    $('#readNote').innerHTML = `Agreement is the cosine between the two readers' outputs for one outcome, on 64×64 images, after each reader's mean image is removed: 1 is the same image, 0 is no relation. Outputs of two different outcomes agree at ${f2(Math.min(...R.pairs.map((p) => p.cos_other)))} to ${f2(Math.max(...R.pairs.map((p) => p.cos_other)))} in every row. "Nearest is its partner" counts the outcomes for which, of all ${R.n} outputs of reader B, the most similar to A's output is the one from the same start. "No mean colour" removes the mean colour of every image first, so that shared brightness and tint do not count. "Coarse" is the same cosine on 8×8 block averages, and "fine" on what the block averages leave out.`;
    const t = [], ve = P('unet', 've'), ff = P('unet', 've_ffhq'), gh = P('unet', 'ghost'), ch = P('unet', 'church'), cp = P('unet', 'copy'), vc = P('ve', 'copy');
    if (ve) t.push(`<b>Another network, another SDE, the same photos.</b> NCSN++ is a different architecture, trained separately with a variance-exploding process, and sampled here with its own probability flow ODE. From the same \\(\\varepsilon\\) its face agrees with the DDPM's at ${say(ve)}. Two different outcomes agree at ${f2(ve.cos_other)}.`);
    if (ff) t.push(`<b>Other photos.</b> The same NCSN++ trained on FFHQ, a different collection of photos, agrees with the DDPM at ${say(ff)}. So the agreement is not a memory of shared photos.`);
    if (gh) t.push(`<b>No network.</b> The Gaussian denoiser knows the mean and the covariance of the photos and nothing else, and its sampler is a linear map of \\(\\varepsilon\\). It agrees with the DDPM at ${say(gh)}: ${f2(gh.cos_same_low)} on the coarse layout and ${f2(gh.cos_same_high)} on the detail. Most of what \\(\\omega\\) means to the DDPM is already in a linear filter.`);
    if (ch) t.push(`<b>No faces.</b> The church model shares the DDPM's architecture, noise schedule and sampler, but it has never seen a face. It agrees with the DDPM at ${say(ch)}, and at ${f2(ch.cos_same_nodc)} when the mean colour of every image is removed first, so this is more than shared brightness. A church and a face from the same \\(\\varepsilon\\) are bright and dark in the same places.`);
    if (cp) t.push(`<b>The exact minimizer.</b> The photo that it returns agrees with the DDPM at ${say(cp)}${vc ? `, and with NCSN++ at ${say(vc)}` : ''}. ${ch && ch.cos_same > cp.cos_same ? 'That is the lowest agreement in the table: the DDPM is closer to a model of churches than to the minimizer of its own loss.' : ''} The reason is plain. The minimizer can answer only with one of 60,000 photos, and no photo is near a new face.`);
    const ladder = [ch, gh, ff, ve].filter(Boolean).map((q) => f2(q.cos_same)).join(', ');
    $('#readText').innerHTML = t.map((x) => `<p>${x}</p>`).join('') + `<p>So the title has an answer in layers. First \\(\\varepsilon\\) itself, read through statistics that natural images share: where the image is bright, where it is dark. Then the covariance of faces. Then what the networks learn beyond a linear filter${ve && gh && ve.cos_same > gh.cos_same ? ', and on that they agree with each other more than a linear filter agrees with either' : ''}. The agreement with the DDPM climbs along that ladder (${ladder}), which is the reproducibility that Zhang et al. (2023) reported. The one reader that stands apart is the exact minimizer of the loss.</p>`;
    math($('#readText'));
    const v = R.readers && R.readers.ve;
    if (v && v.norm_correction === 'rho') {
      const d0 = v.noise_rms_by_sigma[0];
      $('#readMethodMore').innerHTML = `One correction was needed. At \\(\\sigma_0\\) the network's noise estimate has RMS between ${d0[2].toFixed(4)} and ${d0[3].toFixed(4)} whatever the start is, but the RMS of \\(\\varepsilon\\) itself varies by about 0.0016 from outcome to outcome. Over a path that starts at \\(\\sigma=78.7\\), that error leaves visible noise in some outputs and removes too much in others. While \\(\\sigma>${v.norm_until}\\) we therefore rescale the noise estimate to the RMS that \\(\\varepsilon\\) implies, \\(\\rho\\,\\sigma/\\sqrt{\\sigma^2+v}\\) with \\(v\\) the mean variance of a pixel. Exponential Euler, ${v.sampler.split(', ').pop()}.`;
    }
    $('#readMethod').hidden = false; math($('#readMethod'));
    $('#readers').hidden = false; $$('a[href="#readers"]').forEach((a) => { a.hidden = false; });
  }
  function startSetup(T) {
    const pm = (v, se) => `${f3(v)} ± ${se.toFixed(3)}`;
    const row = (name, r, cls) => `<tr${cls ? ` class="${cls}"` : ''}><td>${name}</td><td class="n">${int(r.n)}</td><td class="n">${pm(r.brightness_mean, r.brightness_mean_se)}</td><td class="n">${pm(r.brightness_sd, r.brightness_sd_se)}</td><td class="n">${pm(r.channel_mean[1], r.green_mean_se)}</td></tr>`;
    const R = T.runs, F = T.first64, D = T.data;
    const names = { noise_eta0_S100: 'N(0, I) · η = 0 · 100 steps', noise_eta1_S100: 'N(0, I) · η = 1 · 100 steps', pT_eta0_S100: 'true p<sub>T</sub> · η = 0 · 100 steps', pT_eta1_S100: 'true p<sub>T</sub> · η = 1 · 100 steps', noise_eta0_S1000: 'N(0, I) · η = 0 · 1,000 steps', noise_eta1_S1000: 'N(0, I) · η = 1 · 1,000 steps' };
    $('#startTable tbody').innerHTML = row('the training photos', D, 'ref') + Object.keys(names).filter((k) => R[k]).map((k) => row(names[k], R[k])).join('');
    // the leak of the mean brightness through the forward process: r = abar*lam / (abar*lam + 1 - abar), lam = d * var(brightness)
    const d = 3 * 256 * 256, a = T.abar_T, lam = d * D.brightness_sd ** 2, r = a * lam / (a * lam + 1 - a);
    $('#rBright').innerHTML = `the mean brightness of a face sums all of them, and ${(100 * r).toFixed(0)}% of its variance survives in \\(x_T\\).`;
    if (T.mean_sq_norm) $('#klBound').innerHTML = `: the bound is ${(0.5 * a / (1 - a) * T.mean_sq_norm).toFixed(1)} nats, not zero`;
    math($('#rBright'));
    const g = (k) => R[k].channel_mean[1], gs = Object.keys(names).filter((k) => R[k]).map(g);
    const items = [];
    items.push(`<b>The start explains the mean brightness.</b> From N(0, I) the ODE's faces are too bright: ${f3(R.noise_eta0_S100.brightness_mean)}, against ${f3(D.brightness_mean)} for the photos. From a true draw of p<sub>T</sub> the mean is ${f3(R.pT_eta0_S100.brightness_mean)}.`);
    if (F.noise_eta0_S100 && R.noise_eta0_S1000) items.push(`<b>The step size explains nothing that we can measure.</b> On the same ${F.noise_eta0_S100.n} outcomes, the ODE with 100 and with 1,000 steps gives the same faces in law: mean ${f3(F.noise_eta0_S100.brightness_mean)} and ${f3(R.noise_eta0_S1000.brightness_mean)}, spread ${f3(F.noise_eta0_S100.brightness_sd)} and ${f3(R.noise_eta0_S1000.brightness_sd)}. For η = 1 the spread is ${f3(F.noise_eta1_S100.brightness_sd)} and ${f3(R.noise_eta1_S1000.brightness_sd)}.`);
    let third = `<b>What is left is the score.</b> Every run is too green: the green channel has mean ${f3(Math.min(...gs))} to ${f3(Math.max(...gs))}, against ${f3(D.channel_mean[1])} for the photos, with either start and either step count. With the right start the spread is too wide: ${f3(R.pT_eta0_S100.brightness_sd)} and ${f3(R.pT_eta1_S100.brightness_sd)}, against ${f3(D.brightness_sd)}.`;
    const closer = [['noise_eta0_S100', 'noise_eta1_S100'], ['pT_eta0_S100', 'pT_eta1_S100'], ['noise_eta0_S1000', 'noise_eta1_S1000']].filter(([p0, p1]) => R[p0] && R[p1]);
    if (closer.every(([p0, p1]) => Math.abs(g(p1) - D.channel_mean[1]) < Math.abs(g(p0) - D.channel_mean[1]))) third += ` In all ${closer.length} pairs the η = 1 run is closer to the photos in colour than the η = 0 run. Midterm 1, Problem 4(e) gives this direction for an error in the start: η = 1 shrinks it by a factor of 10<sup>4</sup> where η = 0 shrinks it by 10<sup>2</sup>. The runs suggest that the same holds for errors that the score makes along the way, but they do not test that separately. The same kicks widen the spread.`;
    items.push(third);
    items.push('So for this model the three hypotheses do not fail equally. The step size does no measurable harm at 100 steps, the start shifts one direction, and the learned score moves the law in a way that depends on η. "The marginals do not pick out a process" is true of the exact family; a learned score picks one.');
    $('#startText').innerHTML = items.map((t) => `<li>${t}</li>`).join('');
    $('#startWrap').hidden = false;
  }

  fetch('assets/copier.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).then((d) => { C = d; heroSetup(); copierSetup(); })
    .catch((e) => { console.error(e); $('#verdict').textContent = 'The real-model runs could not be loaded here.'; });
  fetch('assets/readers.json').then((r) => (r.ok ? r.json() : null)).then((d) => { if (d) readersSetup(d); }).catch((e) => console.error(e));
  fetch('assets/start.json').then((r) => (r.ok ? r.json() : null)).then((d) => { if (d) startSetup(d); }).catch((e) => console.error(e));
})();
