// Sheet3D: a process X(t, omega) drawn over the (t, Omega) plane with three.js r128.
// One line per outcome omega_i; "sort" moves every point along the Omega axis to its rank
// within its time slice, so a sorted sheet shows only the laws p_t, not the paths.
(function (root) {
  'use strict';
  const STOPS = [[0.25, 0.36, 0.85], [0.16, 0.66, 0.80], [0.58, 0.80, 0.34], [0.98, 0.72, 0.22], [0.90, 0.27, 0.20]];
  function pal(u) {
    const x = Math.min(0.9999, Math.max(0, u)) * (STOPS.length - 1), i = Math.floor(x), f = x - i, a = STOPS[i], b = STOPS[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }
  const css = (c, al = 1) => `rgba(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)},${al})`;
  const ease = (p) => (p < 0.5 ? 2 * p * p : 1 - ((-2 * p + 2) ** 2) / 2);
  const reduced = () => window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const TW = 3.2, HZ = 1.0, HY = 1.0; // half extents: t across 3.2, Omega depth 2, height 1.6
  // Time runs along -x (noise at +x), so the default camera looks down the sheet from above the data end.
  const VIEWS = { oblique: { az: -2.3, el: 0.32, dist: 5.7 }, paths: { az: -Math.PI, el: 0.0, dist: 6.6 }, laws: { az: -Math.PI / 2, el: 0.0, dist: 5.8 } };

  class Sheet3D {
    constructor(host, o = {}) {
      this.host = host; this.o = Object.assign({ labels: {} }, o);
      const R = this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      R.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
      host.appendChild(R.domElement);
      this.ov = document.createElement('canvas'); this.ov.className = 'ov'; host.appendChild(this.ov);
      this.ctx = this.ov.getContext('2d');
      this.scene = new THREE.Scene();
      this.cam = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
      Object.assign(this, VIEWS.oblique);
      this.sort = 0; this.cursor = -1; this.hi = -1; this.hk = -1; this.tw = []; this.dirty = true;
      this.lines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.62, depthWrite: false }));
      this.env = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color: 0xf3efe6, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false }));
      this.dots = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ size: 5, sizeAttenuation: false, vertexColors: true }));
      this.plane = new THREE.Mesh(new THREE.PlaneGeometry(2 * HZ + 0.6, 2 * HY + 0.3), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.07, side: THREE.DoubleSide, depthWrite: false }));
      this.plane.rotation.y = Math.PI / 2;
      this.dens = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9 }));
      this.scene.add(this.env, this.lines, this.plane, this.dots, this.dens, this.frame());
      this.bind();
      this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(host);
      this.loop = this.loop.bind(this); requestAnimationFrame(this.loop);
    }
    frame() {
      const y = -HY - 0.12, p = [];
      const seg = (a, b) => p.push(...a, ...b);
      seg([-TW / 2, y, -HZ], [TW / 2, y, -HZ]); seg([-TW / 2, y, HZ], [TW / 2, y, HZ]);
      seg([-TW / 2, y, -HZ], [-TW / 2, y, HZ]); seg([TW / 2, y, -HZ], [TW / 2, y, HZ]);
      seg([TW / 2, y, -HZ], [TW / 2, HY + 0.1, -HZ]); seg([TW / 2, y, HZ], [TW / 2, HY + 0.1, HZ]);
      for (let q = 1; q < 4; q++) { const x = -TW / 2 + TW * q / 4; seg([x, y, -HZ], [x, y, HZ]); }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
      return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x8c877c, transparent: true, opacity: 0.55 }));
    }
    // d: {n, K, X (K+1)*n, t (K+1) in [0,1], yr: [lo, hi], u (n) optional, density(k) -> [[x, p], ...] optional}
    setData(d) {
      const { n, K } = d, N = n * (K + 1);
      this.d = d; this.u = d.u || Float32Array.from({ length: n }, (_, i) => (i + 0.5) / n);
      this.rank = new Float32Array(N); this.srt = new Float32Array(N);
      const idx = new Int32Array(n);
      for (let k = 0; k <= K; k++) {
        for (let i = 0; i < n; i++) idx[i] = i;
        const off = k * n; idx.sort((a, b) => d.X[off + a] - d.X[off + b]);
        for (let j = 0; j < n; j++) { this.rank[off + idx[j]] = (j + 0.5) / n; this.srt[off + j] = d.X[off + idx[j]]; }
      }
      this.col = Array.from({ length: n }, (_, i) => (d.color ? d.color(i) : pal(this.u[i])));
      this.P = new Float32Array(N * 3);
      const lg = this.lines.geometry;
      if (!this.seg || this.seg.length !== n * K * 6) {
        this.seg = new Float32Array(n * K * 6); const c = new Float32Array(n * K * 6);
        lg.setAttribute('position', new THREE.BufferAttribute(this.seg, 3)); lg.setAttribute('color', new THREE.BufferAttribute(c, 3));
        const eg = this.env.geometry, ix = [];
        eg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N * 3), 3));
        for (let k = 0; k < K; k++) for (let j = 0; j < n - 1; j++) { const a = k * n + j, b = a + 1, e = a + n, f = e + 1; ix.push(a, b, e, b, f, e); }
        eg.setIndex(ix);
        this.dots.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
        this.dots.geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
      }
      const c = lg.attributes.color.array;
      for (let i = 0; i < n; i++) for (let k = 0; k < K; k++) { const o = (i * K + k) * 6, q = this.col[i]; c.set(q, o); c.set(q, o + 3); }
      lg.attributes.color.needsUpdate = true;
      this.place(); this.dirty = true;
    }
    wx(k) { return TW / 2 - TW * this.d.t[k]; }
    wy(v) { const [lo, hi] = this.d.yr; return -HY + 2 * HY * (v - lo) / (hi - lo); }
    place() {
      const { n, K, X } = this.d, s = ease(this.sort), P = this.P, S = this.seg;
      for (let k = 0; k <= K; k++) {
        const x = this.wx(k);
        for (let i = 0; i < n; i++) {
          const q = k * n + i, z = -HZ + 2 * HZ * (this.u[i] + (this.rank[q] - this.u[i]) * s);
          P[q * 3] = x; P[q * 3 + 1] = this.wy(X[q]); P[q * 3 + 2] = z;
        }
      }
      for (let i = 0; i < n; i++) for (let k = 0; k < K; k++) {
        const o = (i * K + k) * 6, a = (k * n + i) * 3, b = ((k + 1) * n + i) * 3;
        S[o] = P[a]; S[o + 1] = P[a + 1]; S[o + 2] = P[a + 2]; S[o + 3] = P[b]; S[o + 4] = P[b + 1]; S[o + 5] = P[b + 2];
      }
      this.lines.geometry.attributes.position.needsUpdate = true;
      this.lines.geometry.computeBoundingSphere();
      const E = this.env.geometry.attributes.position.array;
      for (let k = 0; k <= K; k++) for (let j = 0; j < n; j++) {
        const q = k * n + j; E[q * 3] = this.wx(k); E[q * 3 + 1] = this.wy(this.srt[q]); E[q * 3 + 2] = -HZ + 2 * HZ * (j + 0.5) / n;
      }
      this.env.geometry.attributes.position.needsUpdate = true;
      this.env.geometry.computeBoundingSphere();
      this.env.material.opacity = 0.2 * s; this.env.visible = s > 0.01;
      this.lines.material.opacity = 0.62 - 0.22 * s;
      this.placeCursor();
    }
    placeCursor() {
      const k = this.cursor, on = k >= 0 && this.d;
      this.plane.visible = this.dots.visible = this.dens.visible = !!on;
      if (!on) return;
      const { n } = this.d, x = this.wx(k), pa = this.dots.geometry.attributes.position.array, ca = this.dots.geometry.attributes.color.array;
      this.plane.position.set(x, 0, 0);
      for (let i = 0; i < n; i++) { const q = (k * n + i) * 3; pa[i * 3] = x + 0.003; pa[i * 3 + 1] = this.P[q + 1]; pa[i * 3 + 2] = this.P[q + 2]; ca.set(this.col[i], i * 3); }
      this.dots.geometry.attributes.position.needsUpdate = this.dots.geometry.attributes.color.needsUpdate = true;
      this.dots.geometry.computeBoundingSphere();
      if (this.d.density) {
        const pts = this.d.density(k), pm = Math.max(...pts.map((p) => p[1])) || 1, v = [];
        for (const [xv, p] of pts) v.push(x, this.wy(xv), HZ + 0.08 + 0.55 * p / pm);
        this.dens.geometry.setAttribute('position', new THREE.Float32BufferAttribute(v, 3));
        this.dens.geometry.computeBoundingSphere();
      } else this.dens.visible = false;
    }
    setCursor(k) { this.cursor = k; if (this.d) this.placeCursor(); this.dirty = true; }
    setSort(v, ms = 1300) { this.tween('sort', v, reduced() ? 0 : ms, () => this.place()); }
    view(name, ms = 1000) { const v = VIEWS[name]; for (const k of ['az', 'el', 'dist']) this.tween(k, v[k], reduced() ? 0 : ms); }
    tween(key, to, ms, step) {
      this.tw = this.tw.filter((t) => t.key !== key);
      if (!ms) { this[key] = to; if (step) step(); this.dirty = true; return; }
      this.tw.push({ key, from: this[key], to, t0: performance.now(), ms, step });
    }
    resize() {
      const W = this.host.clientWidth, H = this.host.clientHeight, dpr = Math.min(2, window.devicePixelRatio || 1);
      if (!W || !H) return;
      this.renderer.setSize(W, H, false); this.cam.aspect = W / H; this.cam.updateProjectionMatrix();
      this.ov.width = W * dpr; this.ov.height = H * dpr; this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.W = W; this.H = H; this.dirty = true;
    }
    loop(now) {
      if (this.tw.length) {
        this.tw = this.tw.filter((t) => {
          const p = Math.min(1, (now - t.t0) / t.ms); this[t.key] = t.from + (t.to - t.from) * (t.key === 'sort' ? p : ease(p));
          if (t.step) t.step(); this.dirty = true; return p < 1;
        });
      }
      if (this.dirty && this.W) { this.render(); this.dirty = false; }
      requestAnimationFrame(this.loop);
    }
    render() {
      const c = this.cam, ce = Math.cos(this.el);
      c.position.set(this.dist * Math.sin(this.az) * ce, this.dist * Math.sin(this.el), this.dist * Math.cos(this.az) * ce);
      c.lookAt(0, -0.05, 0); c.updateMatrixWorld();
      this.renderer.render(this.scene, c);
      this.m = new THREE.Matrix4().multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse).elements;
      this.overlay();
    }
    proj(x, y, z) {
      const e = this.m, w = e[3] * x + e[7] * y + e[11] * z + e[15];
      return [((e[0] * x + e[4] * y + e[8] * z + e[12]) / w + 1) / 2 * this.W, (1 - (e[1] * x + e[5] * y + e[9] * z + e[13]) / w) / 2 * this.H, w];
    }
    overlay() {
      const g = this.ctx, L = this.o.labels, y = -HY - 0.12;
      g.clearRect(0, 0, this.W, this.H);
      g.font = '500 12px "Schibsted Grotesk", system-ui, sans-serif'; g.fillStyle = 'rgba(236,231,221,.78)'; g.textAlign = 'center';
      g.lineWidth = 4; g.strokeStyle = 'rgba(23,21,19,.85)'; g.lineJoin = 'round';
      const txt = (s, p, dx = 0, dy = 0) => { if (p[2] > 0) { g.strokeText(s, p[0] + dx, p[1] + dy); g.fillText(s, p[0] + dx, p[1] + dy); } };
      const sideZ = Math.cos(this.az) >= 0 ? HZ : -HZ, sideX = Math.sin(this.az) >= 0 ? -TW / 2 : TW / 2; // near edge in z, far edge in x
      txt(L.noise || 'noise', this.proj(TW / 2, y, sideZ), 0, 18);
      txt(L.data || 'data', this.proj(-TW / 2, y, sideZ), 0, 18);
      if (Math.abs(Math.sin(this.az)) > 0.25 || this.el > 0.3) txt(L.omega || 'Ω  (outcomes)', this.proj(sideX, y, 0), 0, -10);
      if (Math.abs(Math.cos(this.az)) > 0.25 || this.el > 0.3) txt(L.time || 'reverse time →', this.proj(0, y, sideZ), 0, 18);
      if (this.d && this.d.yticks) {
        g.textAlign = 'right';
        for (const [v, s] of this.d.yticks) txt(s, this.proj(TW / 2, this.wy(v), -sideZ), -8, 4);
      }
      if (this.hi >= 0 && this.d) {
        const { n, K } = this.d, i = this.hi; g.lineJoin = 'round';
        for (const [w, col] of [[5, 'rgba(10,9,8,.85)'], [2.2, css(this.col[i])]]) {
          g.beginPath(); g.lineWidth = w; g.strokeStyle = col;
          for (let k = 0; k <= K; k++) { const q = (k * n + i) * 3, p = this.proj(this.P[q], this.P[q + 1], this.P[q + 2]); k ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]); }
          g.stroke();
        }
        if (this.hk >= 0) { const q = (this.hk * n + i) * 3, p = this.proj(this.P[q], this.P[q + 1], this.P[q + 2]); g.beginPath(); g.arc(p[0], p[1], 5, 0, 7); g.fillStyle = '#fff'; g.fill(); g.lineWidth = 2; g.strokeStyle = 'rgba(10,9,8,.9)'; g.stroke(); }
      }
    }
    pick(mx, my) {
      if (!this.d || !this.m) return [-1, -1];
      const { n, K } = this.d; let best = 196, bi = -1, bk = -1;
      for (let k = 0; k <= K; k++) for (let i = 0; i < n; i++) {
        const q = (k * n + i) * 3, p = this.proj(this.P[q], this.P[q + 1], this.P[q + 2]), dd = (p[0] - mx) ** 2 + (p[1] - my) ** 2;
        if (dd < best) { best = dd; bi = i; bk = k; }
      }
      return [bi, bk];
    }
    setHover(i, k) { if (i !== this.hi || k !== this.hk) { this.hi = i; this.hk = k; this.dirty = true; } }
    bind() {
      const el = this.renderer.domElement; let drag = null, raf = 0;
      el.style.touchAction = 'pan-y';
      el.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY, az: this.az, el: this.el, moved: false }; el.setPointerCapture(e.pointerId); });
      el.addEventListener('pointermove', (e) => {
        const r = el.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
        if (drag) {
          const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
          if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
          this.tw = this.tw.filter((t) => !['az', 'el', 'dist'].includes(t.key));
          this.az = drag.az - dx * 0.008; if (e.pointerType === 'mouse') this.el = Math.max(-0.2, Math.min(1.5, drag.el + dy * 0.006));
          this.dirty = true; return;
        }
        if (raf) return;
        raf = requestAnimationFrame(() => { raf = 0; const [i, k] = this.pick(mx, my); this.setHover(i, k); if (this.onhover) this.onhover(i, k, mx, my); });
      });
      const end = (e) => {
        if (drag && !drag.moved && e.type === 'pointerup') {
          this.engaged = true; this.host.classList.add('engaged');
          const r = el.getBoundingClientRect(), [i, k] = this.pick(e.clientX - r.left, e.clientY - r.top);
          this.setHover(i, k); if (this.onhover) this.onhover(i, k, e.clientX - r.left, e.clientY - r.top);
        }
        drag = null;
      };
      el.addEventListener('pointerup', end); el.addEventListener('pointercancel', end);
      el.addEventListener('pointerleave', () => { this.engaged = false; this.host.classList.remove('engaged'); });
      el.addEventListener('wheel', (e) => {
        if (!this.engaged) return; e.preventDefault();
        this.dist = Math.max(3.5, Math.min(16, this.dist * Math.exp(e.deltaY * 0.0012))); this.dirty = true;
      }, { passive: false });
      el.addEventListener('dblclick', () => this.view('oblique'));
    }
  }
  root.Sheet3D = Sheet3D; root.Sheet3D.pal = pal; root.Sheet3D.css = css;
})(globalThis);
