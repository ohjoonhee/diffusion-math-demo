// Two ways down from noise: twelve sampling runs in 3D, time against the map of the training photos.
// Data: assets/exact.json (realmodel/exact_runs.py: the exact minimizer's own runs), assets/wall.json
// (wall_runs.py + map_runs.py: the network's runs placed on the map), assets/floor.bin (the map),
// assets/copier.json (copier_runs.py: pixel distances of the final faces).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const $ = (s) => document.querySelector(s), $$ = (s) => Array.from(document.querySelectorAll(s));
const pad2 = (i) => String(i).padStart(2, '0');
const lerp = (a, b, f) => a + (b - a) * f;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const ease = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const load = (src) => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error(src)); im.src = src; });
const json = (u) => fetch(u).then((r) => { if (!r.ok) throw new Error(`${u}: ${r.status}`); return r.json(); });
const press = (btns, on) => btns.forEach((b) => b.setAttribute('aria-pressed', String(b === on)));
const count = (ne) => (ne < 1.06 ? '1' : ne >= 100 ? Math.round(ne).toLocaleString('en-US') : ne >= 10 ? ne.toFixed(0) : ne.toFixed(1));
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const LIGHT = document.body.classList.contains('light');            // the light version embedded in the project page
const ORANGE = new THREE.Color(LIGHT ? 0xd2452a : 0xff6b47), BLUE = new THREE.Color(LIGHT ? 0x1b7d9c : 0x62c7e3);
const LC = LIGHT ? '#d2452a' : '#ff6b47', NC = LIGHT ? '#1b7d9c' : '#62c7e3', BLEND = LIGHT ? THREE.NormalBlending : THREE.AdditiveBlending;
if (window.renderMathInElement) renderMathInElement(document.body, { delimiters: [{ left: '\\(', right: '\\)', display: false }, { left: '\\[', right: '\\]', display: true }] });

function fail(e) { const el = $('#err'); el.hidden = false; el.textContent = `The data could not be loaded (${e.message}).`; console.error(e); }

let W, E, C, F;
try {
  [W, E, C, F] = await Promise.all([json('assets/wall.json?v=3'), json('assets/exact.json?v=1'), json('assets/copier.json'),
    fetch('assets/floor.bin').then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error('floor.bin')))).then((b) => new Uint16Array(b))]);
} catch (e) { fail(e); throw e; }

const NP = F.length / 2, TS = W.ts, NS = TS.length, NO = Math.min(W.outcomes.length, E.outcomes.length);
const fx = (i) => F[2 * i] / 32767.5 - 1, fy = (i) => F[2 * i + 1] / 32767.5 - 1;
let ymax = 0; for (let i = 0; i < NP; i++) ymax = Math.max(ymax, Math.abs(fy(i)));
// the network's guess is drawn solid from the first stop where the encoder finds it as close to a training photo
// as the least close of the network's final faces; before that it is a blur and the line is dotted
const SHARP = Math.min(...W.outcomes.slice(0, NO).map((o) => o.map.netfinal_cos));
const sharpAt = W.outcomes.slice(0, NO).map((o) => Math.max(1, o.map.net_cos.findIndex((c) => c >= SHARP)));
const collapseAt = E.outcomes.slice(0, NO).map((o) => o.neff.findIndex((v) => v < 1.06));
const cells = E.outcomes.slice(0, NO).map((o) => o.cells.map((s) => Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0))));

// ---------------------------------------------------------------- geometry of the plot
// x: time, t = 999 (noise) on the right, t = 0 (the photos) on the left. The axis is stretched where the
// stops are dense (t = 900..700), as a blend of stop index and t. y: the map's second axis, z: minus its first,
// so that looking down the time axis from the noise shows the map the right way round.
const LEN = 7.2, R = 1.75;
const tAt = (p) => { const k = Math.min(NS - 2, Math.floor(p)), f = p - k; return lerp(TS[k], TS[k + 1], f); };
const axis = (p) => 0.62 * (p / (NS - 1)) + 0.38 * ((999 - tAt(p)) / 999);
const XP = (p) => LEN / 2 - axis(clamp(p, 0, NS - 1)) * LEN;
const pOf = (t) => { for (let k = 0; k < NS - 1; k++) if (t <= TS[k] && t >= TS[k + 1]) return k + (TS[k] - t) / (TS[k] - TS[k + 1]); return t > TS[0] ? 0 : NS - 1; };
const XW = XP(NS - 1) - 0.02;                                       // the plane of the photos
const V3 = (x, m) => new THREE.Vector3(x, m[1] * R, -m[0] * R);

class PCurve extends THREE.Curve {                                   // a Catmull-Rom through the stops, parametrised by stop index
  constructor(pts) { super(); this.c = new THREE.CatmullRomCurve3(pts, false, 'centripetal', 0.5); }
  getPoint(u, t = new THREE.Vector3()) { return this.c.getPoint(clamp(u, 0, 1), t); }
  getPointAt(u, t) { return this.getPoint(u, t); }
  getTangentAt(u, t) { return this.getTangent(u, t); }
}
const pathPts = (m, s0 = 0, s1 = NS - 1) => { const out = []; for (let s = s0; s <= s1; s++) out.push(V3(XP(s), m[s])); return out; };

// ---------------------------------------------------------------- renderer, scene, camera
const host = $('#stage3'), cv = $('#gl');
const renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
renderer.setClearColor(LIGHT ? 0xffffff : 0x070606, 1);
renderer.toneMapping = THREE.NoToneMapping;
const scene = new THREE.Scene(), overlay = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.05, 200);
const labels = new CSS2DRenderer({ element: $('#labels') });
const controls = new OrbitControls(camera, cv);
controls.enableDamping = true; if (LIGHT) controls.enableZoom = false; controls.dampingFactor = 0.07; controls.enablePan = false; controls.minDistance = 3; controls.maxDistance = 22; controls.rotateSpeed = 0.6;
const CAM = { side: { pos: new THREE.Vector3(7.4, 3.9, 10.4), tgt: new THREE.Vector3(0.1, -0.45, 0) },
  down: { pos: new THREE.Vector3(LEN / 2 + 3.4, 0.0001, 0), tgt: new THREE.Vector3(XW, 0, 0) } };
camera.position.copy(CAM.side.pos); controls.target.copy(CAM.side.tgt); controls.update();

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(512, 512), 0.75, 0.45, 0.62);
composer.addPass(bloom); bloom.enabled = !LIGHT;
const ov = new RenderPass(overlay, camera); ov.clear = false; ov.clearDepth = true; composer.addPass(ov);
composer.addPass(new OutputPass());

// soft round points with a size in world units
const dotMat = (alpha = 1) => new THREE.ShaderMaterial({
  uniforms: { uScale: { value: 400 }, uAlpha: { value: alpha } },
  vertexShader: `attribute float aSize; attribute vec3 aColor; varying vec3 vC; uniform float uScale;
    void main(){ vC = aColor; vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_PointSize = clamp(aSize * uScale / -mv.z, 1.0, 96.0); gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `varying vec3 vC; uniform float uAlpha;
    void main(){ vec2 d = gl_PointCoord - 0.5; float r = dot(d, d) * 4.0; if (r > 1.0) discard; float a = exp(-r * 3.2) * uAlpha; gl_FragColor = vec4(vC, a); }`,
  transparent: true, depthWrite: false, blending: BLEND });
const dotMats = [];
function dots(n, alpha) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  g.setAttribute('aSize', new THREE.BufferAttribute(new Float32Array(n), 1));
  g.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  const m = dotMat(alpha); dotMats.push(m);
  const p = new THREE.Points(g, m); p.frustumCulled = false; return p;
}
const label = (html, cls, parent, x, y, z) => { const d = document.createElement('div'); d.className = `lab ${cls || ''}`; d.innerHTML = html; const o = new CSS2DObject(d); o.position.set(x, y, z); parent.add(o); return o; };
const lineMat = (color, opacity) => new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
const seg = (a, b, mat) => new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), mat);

// ---------------------------------------------------------------- the photos: 30,000 dots at t = 0
const Y0 = -(ymax * R) - 0.22, Y1 = ymax * R + 0.22, Z0 = -R - 0.16, Z1 = R + 0.16;
const floor = dots(NP, 1);
{
  const P = floor.geometry.attributes.position.array, S = floor.geometry.attributes.aSize.array, Cc = floor.geometry.attributes.aColor.array;
  for (let i = 0; i < NP; i++) {
    P[3 * i] = 0; P[3 * i + 1] = fy(i) * R; P[3 * i + 2] = -fx(i) * R; S[i] = 0.02;
    const h = 0.5 + 0.5 * fx(i);                                     // a faint warm-to-cool drift across the map, for depth only
    if (LIGHT) { Cc[3 * i] = Cc[3 * i + 1] = Cc[3 * i + 2] = 0.2; } else { Cc[3 * i] = 0.62 - 0.12 * h; Cc[3 * i + 1] = 0.55; Cc[3 * i + 2] = 0.46 + 0.14 * h; }
  }
  floor.position.x = XW; floor.material.uniforms.uAlpha.value = LIGHT ? 0.3 : 0.16; scene.add(floor);
}
const box = (x, mat) => { const pts = [[Y0, Z0], [Y1, Z0], [Y1, Z1], [Y0, Z1], [Y0, Z0]].map(([y, z]) => new THREE.Vector3(x, y, z)); return new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat); };
scene.add(box(XW, lineMat(0x8a8276, 0.35)));
label('the 30,000 training photos &nbsp;<i>p̂</i><sub>data</sub>', 'big', scene, XW, Y1 + 0.2, 0);
label('<i>x</i><sub>1</sub>', '', scene, XW, Y1 + 0.08, Z0 - 0.08);
label('<i>x</i><sub>2</sub>', '', scene, XW, Y0 - 0.02, Z0 - 0.25);

// ---------------------------------------------------------------- time axis
const axisGroup = new THREE.Group(); scene.add(axisGroup);
{
  const ya = Y0 - 0.05, za = Z1 + 0.25, scene = axisGroup;
  scene.add(seg(new THREE.Vector3(XW, ya, za), new THREE.Vector3(XP(0) + 0.5, ya, za), lineMat(0x8a8276, 0.6)));
  const head = new THREE.Mesh(new THREE.ConeGeometry(0.035, 0.14, 12), new THREE.MeshBasicMaterial({ color: 0x8a8276 }));
  head.rotation.z = -Math.PI / 2; head.position.set(XP(0) + 0.55, ya, za); scene.add(head);
  label('<i>t</i>', 'big', scene, XP(0) + 0.78, ya, za);
  for (const t of [999, 900, 850, 800, 750, 700, 600, 400, 0]) {
    const x = XP(pOf(t));
    scene.add(seg(new THREE.Vector3(x, ya, za), new THREE.Vector3(x, ya - 0.06, za), lineMat(0x8a8276, 0.6)));
    label(String(t), 'tick', scene, x, ya - 0.17, za);
  }
}

// ---------------------------------------------------------------- the paths
const SEG = 300, RAD = 8;
const tubeMesh = (curve, r, color, opacity, mult = 1) => {
  const g = new THREE.TubeGeometry(curve, SEG, r, RAD, false);
  const m = new THREE.MeshBasicMaterial({ color: color.clone().multiplyScalar(LIGHT ? 1 : mult), transparent: true, opacity, depthWrite: false, blending: BLEND });
  return new THREE.Mesh(g, m);
};
const runs = [];
for (let o = 0; o < NO; o++) {
  const ex = E.outcomes[o].path, nt = W.outcomes[o].map.net, sh = sharpAt[o];
  const cE = new PCurve(pathPts(ex)), cN = new PCurve(pathPts(nt)), cNs = new PCurve(pathPts(nt, sh)), cNe = new PCurve(pathPts(nt, 0, sh));
  const r = { o, cE, cN, cNs, sh,
    fE: tubeMesh(cE, 0.0065, ORANGE, 0.34), fN: tubeMesh(cNs, 0.0065, BLUE, 0.34),
    bE: tubeMesh(cE, 0.02, ORANGE, 1, 1.6), bN: tubeMesh(cNs, 0.02, BLUE, 1, 1.6) };
  const dashed = (mat) => { const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(cNe.getPoints(60)), mat); l.computeLineDistances(); return l; };
  r.dN = dashed(new THREE.LineDashedMaterial({ color: BLUE, transparent: true, opacity: 0.22, dashSize: 0.05, gapSize: 0.06, depthWrite: false }));
  r.dNb = dashed(new THREE.LineDashedMaterial({ color: BLUE.clone().multiplyScalar(1.4), transparent: true, opacity: 0.9, dashSize: 0.05, gapSize: 0.05, depthWrite: false }));
  r.bE.visible = r.bN.visible = r.dNb.visible = false;
  scene.add(r.fE, r.fN, r.dN, r.bE, r.bN, r.dNb);
  runs.push(r);
}
// comets: a few bright points that flow down every path, from noise to the photos
const PER = 4, comets = dots(NO * 2 * PER, 1); scene.add(comets);
const cometPhase = Array.from({ length: NO * 2 * PER }, (_, j) => (j % PER) / PER + Math.random() * 0.08);

// ---------------------------------------------------------------- the slice at the chosen time
const slice = new THREE.Group(); scene.add(slice);
const ghost = new THREE.Points(floor.geometry, dotMat(0.035)); ghost.frustumCulled = false; dotMats.push(ghost.material); slice.add(ghost);
const KEEP = E.keep, lit = dots(KEEP, 1); slice.add(lit);
slice.add(box(0, lineMat(LIGHT ? 0x363636 : 0xf3eee4, 0.5)));
{
  const pl = new THREE.Mesh(new THREE.PlaneGeometry(Z1 - Z0, Y1 - Y0), new THREE.MeshBasicMaterial({ color: 0xf3eee4, transparent: true, opacity: 0.028, side: THREE.DoubleSide, depthWrite: false }));
  pl.rotation.y = Math.PI / 2; slice.add(pl);
}
const tLabel = label('t = 999', 'now', slice, 0, Y1 + 0.13, Z0 + 0.1);
const marker = (color) => { const m = new THREE.Mesh(new THREE.SphereGeometry(0.038, 20, 14), new THREE.MeshBasicMaterial({ color: color.clone().multiplyScalar(2.2) })); scene.add(m); return m; };
const mE = marker(ORANGE), mN = marker(BLUE);

// image billboards that ride with the slice: the loss's weighted average and the network's guess
function board(color) {
  const c = document.createElement('canvas'); c.width = c.height = 136;
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, depthWrite: false, transparent: true }));
  s.scale.set(0.5, 0.5, 1); overlay.add(s);
  const lead = seg(new THREE.Vector3(), new THREE.Vector3(), lineMat(color, 0.7)); scene.add(lead);
  return { c, ctx: c.getContext('2d'), tex, s, lead, color: `#${color.getHexString()}` };
}
const bE = board(ORANGE), bN = board(BLUE);
function paintBoard(b, img, row, tile, k0, k1, f) {
  const x = b.ctx; x.clearRect(0, 0, 136, 136); x.fillStyle = b.color; x.fillRect(0, 0, 136, 136);
  if (!img) return void (b.tex.needsUpdate = true);
  x.globalAlpha = 1; x.drawImage(img, k0 * tile, row * tile, tile, tile, 4, 4, 128, 128);
  if (f > 0.01) { x.globalAlpha = f; x.drawImage(img, k1 * tile, row * tile, tile, tile, 4, 4, 128, 128); x.globalAlpha = 1; }
  b.tex.needsUpdate = true;
}

// end marks on the photos for the selected start
const ringTex = (() => { const c = document.createElement('canvas'); c.width = c.height = 128; const x = c.getContext('2d'); x.strokeStyle = '#fff'; x.lineWidth = 9; x.beginPath(); x.arc(64, 64, 50, 0, 7); x.stroke(); const t = new THREE.CanvasTexture(c); return t; })();
const ring = (color) => { const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: ringTex, color: color.clone().multiplyScalar(1.8), transparent: true, depthWrite: false, blending: BLEND })); s.scale.set(0.2, 0.2, 1); scene.add(s); return s; };
const rE = ring(ORANGE), rN = ring(BLUE);
const endE = label('', 'end loss', scene, 0, 0, 0), endN = label('', 'end net', scene, 0, 0, 0), colLab = label('', 'end loss', scene, 0, 0, 0);

// ---------------------------------------------------------------- the noises: click one to follow it
const noise = [], xts = [], guessN = [], guessE = [], walls = [];
const NZ = XP(0) + 1.05;
for (let o = 0; o < NO; o++) {
  const z = lerp(R * 0.98, -R * 0.98, o / (NO - 1)), y = 0.18 * Math.sin((o / (NO - 1)) * Math.PI) - 0.05;
  const tex = new THREE.TextureLoader().load(`assets/copier_xt_${pad2(o)}.jpg`); tex.colorSpace = THREE.SRGBColorSpace;
  tex.repeat.set(1 / NS, 1); tex.offset.set(0, 0); tex.magFilter = THREE.NearestFilter;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthWrite: false, transparent: true }));
  s.position.set(NZ, y, z); s.scale.set(0.27, 0.27, 1); s.userData.o = o; overlay.add(s);
  const st = runs[o].cE.getPoint(0), sn = runs[o].cN.getPoint(0);
  const lm = lineMat(LIGHT ? 0x363636 : 0xf3eee4, 0.12);
  const l1 = seg(s.position, st, lm), l2 = seg(s.position, sn, lm); scene.add(l1, l2);
  noise.push({ s, lm, l1, l2, base: 0.27 });
}
label('noise &nbsp;<i>x</i><sub><i>T</i></sub>', 'big', scene, NZ, 0.62, R * 0.98);

// ---------------------------------------------------------------- state
let dv = 0, sel = 0, pos = 0, playing = !still, hold = 0, last = 0, userPicked = false, camMode = 'side', tween = null, idle = 0, swayDir = 1, swayBase = null;
const time = $('#time'); time.max = NS - 1;
$('#starts').insertAdjacentHTML('afterbegin', '');
const chips = [];
for (let o = 0; o < NO; o++) {
  const b = document.createElement('button');
  b.setAttribute('aria-label', `start ${o + 1}`); b.title = `start ${o + 1}`; b.setAttribute('aria-pressed', 'false');
  b.style.backgroundImage = `url('assets/copier_xt_${pad2(o)}.jpg')`; b.style.backgroundSize = `${NS * 100}% 100%`; b.style.backgroundPosition = '0 0';
  b.addEventListener('click', () => { userPicked = true; select(o); });
  $('#starts').insertBefore(b, $('#starts .hint')); chips.push(b);
}
function ensure(o) {
  if (!xts[o]) {
    xts[o] = load(`assets/copier_xt_${pad2(o)}.jpg`); guessN[o] = load(`assets/copier_guess_${pad2(o)}.jpg`);
    guessE[o] = load(`assets/${E.outcomes[o].guess}`); walls[o] = load(`assets/${E.outcomes[o].sprite}`);
    for (const pr of [xts[o], guessN[o], guessE[o], walls[o]]) pr.then((im) => { pr.img = im; dirty = true; topKey = ''; }).catch(() => {});
  }
}
let dirty = true, topKey = '';
function select(o) {
  sel = o; press(chips, chips[o]); ensure(o); ensure((o + 1) % NO);
  runs.forEach((r) => {
    const on = r.o === o;
    r.bE.visible = r.bN.visible = r.dNb.visible = on;
    r.fE.material.opacity = on ? 0.5 : 0.26; r.fN.material.opacity = on ? 0.5 : 0.26; r.dN.visible = false;
  });
  noise.forEach((n, j) => { n.lm.opacity = j === o ? 0.55 : 0.1; });
  const O = E.outcomes[o], M = W.outcomes[o].map;
  const pe = V3(XW, O.photo_xy), pn = V3(XW, M.netfinal);
  rE.position.copy(pe); rN.position.copy(pn);
  endE.position.copy(pe).add(new THREE.Vector3(0, 0.36, 0.1));
  endN.position.copy(pn).add(new THREE.Vector3(0, -0.42, -0.1));
  endE.element.textContent = `training photo #${O.photo}${O.mirrored ? ' (mirrored)' : ''}`;
  endN.element.textContent = 'the network\'s face';
  const ca = collapseAt[o];
  if (ca > 0) { colLab.position.copy(runs[o].cE.getPoint(ca / (NS - 1))).add(new THREE.Vector3(0, -0.14, 0.25)); colLab.element.textContent = `one photo from t = ${TS[ca]}`; }
  colLab.visible = ca > 0;
  topKey = ''; dirty = true;
}

// ---------------------------------------------------------------- camera moves
function fly(mode) {
  camMode = mode; press($$('[data-cam]'), $(`[data-cam="${mode}"]`));
  const to = CAM[mode];
  tween = { t: 0, p0: camera.position.clone(), q0: controls.target.clone(), p1: to.pos.clone(), q1: to.tgt.clone() };
  controls.enabled = false; swayBase = null;
}
$$('[data-cam]').forEach((b) => b.addEventListener('click', () => fly(b.dataset.cam)));
controls.addEventListener('start', () => { idle = -1e9; swayBase = null; });
controls.addEventListener('end', () => { idle = 0; });

// picking a noise in the view
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
let hover = -1, downAt = null;
function pick(ev) {
  const r = cv.getBoundingClientRect();
  mouse.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const hit = ray.intersectObjects(noise.filter((n) => n.s.visible).map((n) => n.s), false)[0];
  return hit ? hit.object.userData.o : -1;
}
cv.addEventListener('pointermove', (ev) => { const h = pick(ev); if (h !== hover) { hover = h; cv.style.cursor = h >= 0 ? 'pointer' : ''; } });
cv.addEventListener('pointerdown', (ev) => { downAt = [ev.clientX, ev.clientY]; });
cv.addEventListener('pointerup', (ev) => {
  if (!downAt || Math.hypot(ev.clientX - downAt[0], ev.clientY - downAt[1]) > 5) return;
  const h = pick(ev); if (h >= 0) { userPicked = true; select(h); pos = 0; time.value = 0; setPlay(true); }
});

const setPlay = (v) => { playing = v; $('#play').textContent = v ? '❚❚' : '▶'; $('#play').setAttribute('aria-label', v ? 'Pause' : 'Play'); };
$('#play').addEventListener('click', () => { if (!playing && pos >= NS - 1.001) pos = 0; setPlay(!playing); hold = 0; });
time.addEventListener('input', () => { pos = +time.value; setPlay(false); dirty = true; });
let seen = true;
new IntersectionObserver((es) => es.forEach((e) => { seen = e.isIntersecting; }), { threshold: 0.05 }).observe($('#view'));

// ---------------------------------------------------------------- sizes
let mapW = 0;
function resize() {
  const w = host.clientWidth, h = host.clientHeight; if (!w || !h) return;
  renderer.setSize(w, h, false); composer.setSize(w, h); labels.setSize(w, h);
  bloom.resolution.set(w, h);
  camera.aspect = w / h;
  if (w > 900 && !LIGHT) camera.setViewOffset(w, h, -w * 0.14, -h * 0.03, w, h); else camera.clearViewOffset();
  camera.updateProjectionMatrix();
  const sc = renderer.getDrawingBufferSize(new THREE.Vector2()).y / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
  dotMats.forEach((m) => { m.uniforms.uScale.value = sc; });
  dirty = true; mapW = 0;
}
new ResizeObserver(resize).observe(host); resize();

// ---------------------------------------------------------------- the 2D slice panel
const mc = $('#map'), mx = mc.getContext('2d'), base = document.createElement('canvas');
const cE = $('#cE') && $('#cE').getContext('2d'), cN = $('#cN') && $('#cN').getContext('2d'), cX = $('#cX') && $('#cX').getContext('2d');
const topEl = $('#top');
topEl.innerHTML = Array.from({ length: 8 }, () => '<div class="c"><div class="im"></div><div class="bar"><i></i></div><span class="pc"></span></div>').join('');
function drawPanel(k0, k1, f) {
  const O = E.outcomes[sel], M = W.outcomes[sel].map, dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = mc.clientWidth; if (!w) return;
  const h = Math.round(w * 0.6);
  if (mapW !== w) {
    mc.width = Math.round(w * dpr); mc.height = Math.round(h * dpr); mc.style.height = `${h}px`; mapW = w;
    base.width = mc.width; base.height = mc.height;
    const b = base.getContext('2d'); b.setTransform(dpr, 0, 0, dpr, 0, 0); b.fillStyle = LIGHT ? 'rgba(54,54,54,0.2)' : 'rgba(214,200,180,0.22)';
    const { X, Y } = proj(w, h);
    for (let i = 0; i < NP; i++) b.fillRect(X(fx(i)) - 0.6, Y(fy(i)) - 0.6, 1.2, 1.2);
  }
  const { X, Y, s } = proj(w, h);
  mx.setTransform(1, 0, 0, 1, 0, 0); mx.clearRect(0, 0, mc.width, mc.height); mx.drawImage(base, 0, 0);
  mx.setTransform(dpr, 0, 0, dpr, 0, 0);
  // axes, as in the sketch
  mx.strokeStyle = 'rgba(154,147,136,.6)'; mx.lineWidth = 1; mx.fillStyle = '#9a9388'; mx.font = '12px "Schibsted Grotesk",sans-serif';
  mx.beginPath(); mx.moveTo(18, h - 16); mx.lineTo(w - 14, h - 16); mx.moveTo(18, h - 16); mx.lineTo(18, 46); mx.stroke();
  mx.fillText('x₂', w - 26, h - 22); mx.fillText('x₁', 24, 54);
  // the photos of the weighted average, each as bright as its weight
  const A = cells[sel][k0], B = cells[sel][k1], wimg = walls[sel] && walls[sel].img, T = E.tile, cols = E.cols;
  const order = [];
  for (let r = 0; r < KEEP; r++) { const b = lerp(A[r], B[r], f) / 255; if (b > 0.03) order.push([b, r]); }
  order.sort((a, b) => a[0] - b[0]);
  for (const [b, r] of order) {
    const [u, v] = O.xy[r], x = X(u), y = Y(v), z = 5 + 26 * Math.pow(b, 1.3);
    mx.globalAlpha = 0.25 + 0.75 * b;
    if (wimg && z > 7) mx.drawImage(wimg, (r % cols) * T, Math.floor(r / cols) * T, T, T, x - z / 2, y - z / 2, z, z);
    else { mx.fillStyle = `rgba(255,${Math.round(150 + 80 * b)},${Math.round(100 + 120 * b)},1)`; mx.beginPath(); mx.arc(x, y, 1.5 + 2 * b, 0, 7); mx.fill(); }
  }
  mx.globalAlpha = 1;
  const p = k0 + f;
  // the network's path: dotted while its guess is a blur
  const trail = (pts, color, from, dotted) => {
    mx.strokeStyle = color; mx.lineWidth = 2.2; mx.setLineDash(dotted ? [3, 4] : []); mx.beginPath();
    const n = Math.min(Math.floor(p), pts.length - 1);
    for (let s2 = from; s2 <= n; s2++) { const [u, v] = pts[s2]; s2 === from ? mx.moveTo(X(u), Y(v)) : mx.lineTo(X(u), Y(v)); }
    if (n < pts.length - 1 && p > from) { const a = pts[n], c = pts[n + 1], g = p - n; mx.lineTo(X(lerp(a[0], c[0], g)), Y(lerp(a[1], c[1], g))); }
    mx.stroke(); mx.setLineDash([]);
  };
  const sh = sharpAt[sel];
  trail(M.net.slice(0, sh + 1), LIGHT ? 'rgba(27,125,156,.55)' : 'rgba(98,199,227,.55)', 0, true);
  if (p >= sh) trail(M.net, NC, sh, false);
  trail(O.path, LC, 0, false);
  const at = (pts) => { const n = Math.min(NS - 2, Math.floor(p)), g = p - n; return [lerp(pts[n][0], pts[n + 1][0], g), lerp(pts[n][1], pts[n + 1][1], g)]; };
  const [eu, ev] = at(O.path), [nu, nv] = at(M.net);
  // blue dot: the network's guess; orange cross: the weighted centre
  mx.fillStyle = NC; mx.strokeStyle = LIGHT ? '#fff' : '#070606'; mx.lineWidth = 2; mx.beginPath(); mx.arc(X(nu), Y(nv), 6, 0, 7); mx.fill(); mx.stroke();
  mx.strokeStyle = LC; mx.lineWidth = 3; const q = 7, xe = X(eu), ye = Y(ev);
  mx.beginPath(); mx.moveTo(xe - q, ye - q); mx.lineTo(xe + q, ye + q); mx.moveTo(xe + q, ye - q); mx.lineTo(xe - q, ye + q); mx.stroke();
  if (O.neff[Math.min(NS - 1, Math.round(p))] < 1.06) { mx.lineWidth = 2; mx.beginPath(); mx.arc(X(O.photo_xy[0]), Y(O.photo_xy[1]), 20, 0, 7); mx.stroke(); }
  mx.font = '600 12.5px "Schibsted Grotesk",sans-serif';
  mx.fillStyle = LC; mx.fillText('× weighted average', w - 150, 26);
  mx.fillStyle = NC; mx.fillText('● network\'s guess', w - 150, 44);
}
function proj(w, h) {
  const m = 30, s = Math.min((w - 2 * m) / 2, (h - 2 * m - 30) / (2 * ymax));
  return { X: (u) => w / 2 + u * s, Y: (v) => h / 2 + 10 - v * s, s };
}

function drawSide(k0, k1, f) {
  const O = E.outcomes[sel], M = W.outcomes[sel].map, p = k0 + f;
  const ne = Math.exp(lerp(Math.log(O.neff[k0]), Math.log(O.neff[k1]), f));
  $('#nBig').textContent = count(ne); $('#nWord').textContent = count(ne) === '1' ? 'photo carries' : 'photos carry';
  const kk = Math.min(NS - 1, Math.round(p)), wimg = walls[sel] && walls[sel].img;
  const key = `${sel}:${kk}:${!!wimg}`;
  if (key !== topKey) {
    topKey = key;
    const top = O.top[kk], mxw = top[0][1];
    Array.from(topEl.children).forEach((c, j) => {
      const [r, wt] = top[j], im = c.querySelector('.im');
      im.style.backgroundImage = wimg ? `url('${wimg.src}')` : 'none';
      im.style.backgroundSize = `${E.cols * 100}% ${E.rows * 100}%`;
      im.style.backgroundPosition = `${((r % E.cols) / (E.cols - 1)) * 100}% ${(Math.floor(r / E.cols) / (E.rows - 1)) * 100}%`;
      im.style.opacity = (0.35 + 0.65 * Math.sqrt(wt / mxw)).toFixed(2);
      c.querySelector('.bar i').style.width = `${Math.max(1, 100 * wt / mxw)}%`;
      c.querySelector('.pc').textContent = wt >= 0.995 ? '100%' : wt >= 0.1 ? `${(wt * 100).toFixed(0)}%` : wt >= 0.001 ? `${(wt * 100).toFixed(1)}%` : '<0.1%';
    });
  }
  const pic = (ctx, pr, row, tile, n) => {
    const im = pr && pr.img; if (!ctx) return; ctx.clearRect(0, 0, n, n); if (!im) return;
    ctx.globalAlpha = 1; ctx.drawImage(im, k0 * tile, row * tile, tile, tile, 0, 0, n, n);
    if (f > 0.01) { ctx.globalAlpha = f; ctx.drawImage(im, k1 * tile, row * tile, tile, tile, 0, 0, n, n); ctx.globalAlpha = 1; }
  };
  pic(cE, guessE[sel], 0, 128, 128); pic(cN, guessN[sel], 0, 128, 128); pic(cX, xts[sel], 0, 64, 64);
  const t = Math.round(tAt(p));
  if ($('#xLab')) $('#xLab').textContent = `t = ${t}`;
  const ca = collapseAt[sel], fin = C.final, d = fin.unet_rmse64_to_nearest_photo[sel], dn = fin.photo_rmse64_to_nearest_other_photo_median;
  let v;
  if (p >= NS - 1.02) v = `<b>The end.</b> <span class="loss">Orange</span> is training photo #${O.photo}${O.mirrored ? ', mirrored' : ''}: pixel distance 0. <span class="net">Blue</span> is a face whose nearest training photo is ${d.toFixed(2)} away (RMSE, 64×64), about as far as two different training photos are from each other (median ${dn.toFixed(2)}).`;
  else if (ca > 0 && p >= ca) v = `<b>Collapsed at t = ${TS[ca]}.</b> One photo holds the weight, so the loss's answer is that photo from here on. The network keeps changing its face.`;
  else if (ne > 200) v = `<b>t = ${t}.</b> Both answers are the blur of thousands of faces; every noise starts from almost the same average.`;
  else v = `<b>t = ${t}.</b> The weight drains onto fewer photos with every step: ${count(ne)} left. The orange cross is pulled toward them.`;
  $('#verdict').innerHTML = v;
  $('#mapHead').textContent = `The slice at t = ${t}, seen down the time axis`;
  $('#tNow').textContent = `t = ${t}`;
}

// ---------------------------------------------------------------- per frame
const tmp = new THREE.Vector3();
function update3D(k0, k1, f, now) {
  const p = k0 + f, O = E.outcomes[sel], r = runs[sel];
  const x = XP(p); slice.position.x = x;
  tLabel.element.textContent = `t = ${Math.round(tAt(p))}`;
  // the lit photos on the slice: the weights of the loss's answer at this time
  const A = cells[sel][k0], B = cells[sel][k1];
  const P = lit.geometry.attributes.position.array, S = lit.geometry.attributes.aSize.array, Cc = lit.geometry.attributes.aColor.array;
  // cells hold sqrt(min(1, w N_eff)); w relative to the heaviest photo sets size and heat
  let wmax = 0; const rel = new Float32Array(KEEP);
  for (let i = 0; i < KEEP; i++) { const b = lerp(A[i], B[i], f) / 255; rel[i] = b * b; if (rel[i] > wmax) wmax = rel[i]; }
  const crowd = Math.min(1, Math.pow(12 / Math.max(1, O.neff[k0]), 0.35));
  for (let i = 0; i < KEEP; i++) {
    const q = wmax > 0 ? rel[i] / wmax : 0, [u, v] = O.xy[i];
    P[3 * i] = 0.004; P[3 * i + 1] = v * R; P[3 * i + 2] = -u * R;
    S[i] = q > 0.004 ? 0.022 + 0.13 * Math.sqrt(q) * (0.45 + 0.55 * crowd) : 0;
    const g = (0.18 + 0.9 * q) * (0.35 + 0.65 * crowd) * 1.5;
    if (LIGHT) { Cc[3 * i] = ORANGE.r; Cc[3 * i + 1] = ORANGE.g; Cc[3 * i + 2] = ORANGE.b; } else { Cc[3 * i] = g; Cc[3 * i + 1] = g * (0.42 + 0.5 * q); Cc[3 * i + 2] = g * (0.28 + 0.45 * q * q); }
  }
  lit.geometry.attributes.position.needsUpdate = lit.geometry.attributes.aSize.needsUpdate = lit.geometry.attributes.aColor.needsUpdate = true;
  // bright paths up to now
  const u = p / (NS - 1), us = clamp((p - r.sh) / (NS - 1 - r.sh), 0, 1);
  r.bE.geometry.setDrawRange(0, Math.max(0, Math.round(u * SEG)) * RAD * 6);
  r.bN.geometry.setDrawRange(0, Math.max(0, Math.round(us * SEG)) * RAD * 6);
  r.dNb.geometry.setDrawRange(0, Math.round(clamp(p / r.sh, 0, 1) * 61));
  r.cE.getPoint(u, mE.position);
  if (p >= r.sh) r.cNs.getPoint(us, mN.position); else r.cN.getPoint(u, mN.position);
  // boards: the loss's answer above its point, the network's below
  const lift = 0.5;
  bE.s.center.set(0.5, 0); bE.s.position.copy(mE.position).add(tmp.set(0, lift * 0.25, 0));
  bN.s.center.set(0.5, 1); bN.s.position.copy(mN.position).add(tmp.set(0, -lift * 0.25, 0));
  bE.lead.geometry.setFromPoints([mE.position, bE.s.position]); bN.lead.geometry.setFromPoints([mN.position, bN.s.position]);
  const ge = guessE[sel] && guessE[sel].img, gn = guessN[sel] && guessN[sel].img;
  paintBoard(bE, ge, 0, 128, k0, k1, f); paintBoard(bN, gn, 0, 128, k0, k1, f);
  const end = smooth01((p - (NS - 2)) / 1);
  rE.material.opacity = end; rN.material.opacity = end; endE.element.style.opacity = end; endN.element.style.opacity = end;
  colLab.element.style.opacity = collapseAt[sel] > 0 && p >= collapseAt[sel] ? 1 : 0;
}
const smooth01 = (x) => { const v = clamp(x, 0, 1); return v * v * (3 - 2 * v); };

function animate(now) {
  const dt = last ? Math.min(0.1, (now - last) / 1000) : 0; last = now;
  // time
  if (playing && seen) {
    if (pos >= NS - 1) {
      hold += dt;
      if (hold > 3.2) { hold = 0; pos = 0; if (!userPicked) select((sel + 1) % NO); }
    } else pos = Math.min(NS - 1, pos + dt * (pos < 4 ? 2.4 : pos < 24 ? 1.7 : 3.2));
    time.value = pos; dirty = true;
  }
  // camera
  if (tween) {
    tween.t = Math.min(1, tween.t + dt / 1.6); const e = ease(tween.t);
    camera.position.lerpVectors(tween.p0, tween.p1, e); controls.target.lerpVectors(tween.q0, tween.q1, e);
    if (tween.t >= 1) { tween = null; controls.enabled = true; idle = 0; }
  } else if (camMode === 'side' && !still) {
    idle += dt;
    if (idle > 4) {                                                   // a slow sway while nobody is turning the view
      const az = controls.getAzimuthalAngle(); if (swayBase === null) swayBase = az;
      if (az > swayBase + 0.3) swayDir = -1; else if (az < swayBase - 0.05) swayDir = 1;
      controls.autoRotate = true; controls.autoRotateSpeed = 0.28 * swayDir;
    } else controls.autoRotate = false;
  } else controls.autoRotate = false;
  controls.update();
  // comets
  const P = comets.geometry.attributes.position.array, S = comets.geometry.attributes.aSize.array, Cc = comets.geometry.attributes.aColor.array;
  for (let o = 0; o < NO; o++) for (let k = 0; k < 2; k++) for (let j = 0; j < PER; j++) {
    const i = (o * 2 + k) * PER + j, ph = (cometPhase[i] + now / 1000 * 0.075) % 1, on = o === sel;
    (k === 0 ? runs[o].cE : runs[o].cNs).getPoint(ph, tmp);
    P[3 * i] = tmp.x; P[3 * i + 1] = tmp.y; P[3 * i + 2] = tmp.z;
    const fade = Math.sin(ph * Math.PI);
    S[i] = (on ? 0.085 : 0.05) * (0.5 + 0.5 * fade);
    const c = k === 0 ? ORANGE : BLUE, g = (on ? 1.5 : 0.7) * fade;
    Cc[3 * i] = c.r * g; Cc[3 * i + 1] = c.g * g; Cc[3 * i + 2] = c.b * g;
  }
  comets.geometry.attributes.position.needsUpdate = comets.geometry.attributes.aSize.needsUpdate = comets.geometry.attributes.aColor.needsUpdate = true;
  // noise tiles: the hovered and the selected one grow
  dv += ((camMode === 'down' ? 1 : 0) - dv) * Math.min(1, dt * 3.5);        // looking down the axis: the noises would block the view
  noise.forEach((n, j) => { const want = j === sel ? 0.36 : j === hover ? 0.33 : 0.25; const sc = lerp(n.s.scale.x, want, Math.min(1, dt * 10)); n.s.scale.set(sc, sc, 1); n.s.material.opacity = (j === sel || j === hover ? 1 : 0.75) * (1 - dv); n.s.visible = n.l1.visible = n.l2.visible = dv < 0.6; });
  axisGroup.visible = dv < 0.6;
  const k0 = Math.min(NS - 2, Math.floor(pos)), k1 = k0 + 1, f = pos - k0;
  update3D(k0, k1, f, now);
  if (dirty) { dirty = false; drawPanel(k0, k1, f); drawSide(k0, k1, f); }
  composer.render(); labels.render(scene, camera);
  requestAnimationFrame(animate);
}
if (LIGHT && window.parent !== window) new ResizeObserver(() => window.parent.postMessage({ demo1h: document.documentElement.scrollHeight }, '*')).observe(document.body);
setPlay(playing); select(0);
if (still) { pos = Math.max(0, collapseAt[0]); time.value = pos; }
requestAnimationFrame(animate);
