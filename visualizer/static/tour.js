const $ = (id) => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg';
const params = new URLSearchParams(location.search);
const INSTANT = params.get('reveal') === 'all';

const COL = { accent: '#7c9cff', accent2: '#42e0c3', warm: '#ffb547', hot: '#ff6b6b', b: '#3fd1b5', m: '#ff8a5c',
  neg: '#5b9dff', pos: '#ff6b6b', ink: '#eef1fb', muted: '#9aa6c4', line: 'rgba(255,255,255,.14)' };

/* ---------- number and math helpers ---------- */

function fmt(x, d) {
  if (!Number.isFinite(x)) return String(x);
  const a = Math.abs(x);
  let s;
  if (d !== undefined) s = a.toFixed(d);
  else if (a >= 100) s = a.toFixed(1);
  else if (a >= 1) s = a.toFixed(3);
  else if (a === 0) s = '0';
  else if (a < 0.001) s = a.toExponential(2).replace('e-', '·10<sup>−') + '</sup>';
  else s = a.toFixed(4);
  return (x < 0 ? '−' : '') + s;
}
const v = (name, sub, sup) => `<i>${name}</i>${sub !== undefined ? `<sub>${sub}</sub>` : ''}${sup !== undefined ? `<sup>${sup}</sup>` : ''}`;
const frac = (a, b) => `<span class="frac"><span>${a}</span><span>${b}</span></span>`;
const sqrt = (x) => `<span class="sqrt"><svg class="rad-sign" viewBox="0 0 12 40" preserveAspectRatio="none"><path d="M0,24 L3,21 L7,38 L12,0.75"/></svg><span class="rad">${x}</span></span>`;
const sum = (lo, hi) => `<span class="big-op">Σ</span>${lo ? `<sub>${lo}</sub>` : ''}${hi ? `<sup>${hi}</sup>` : ''}`;

function subst(build) {
  let i = 0;
  const n = (x, d, paren = true) => {
    const s = fmt(x, d);
    const txt = paren && x < 0 ? `(${s})` : s;
    return `<span class="n" style="--i:${i++}">${txt}</span>`;
  };
  return build(n);
}

/* ---------- svg helpers ---------- */

function svg(w, h) {
  const s = document.createElementNS(NS, 'svg');
  s.setAttribute('viewBox', `0 0 ${w} ${h}`);
  return s;
}
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, val] of Object.entries(attrs || {})) {
    if (k === 'style') e.setAttribute('style', val); else e.setAttribute(k, val);
  }
  if (parent) parent.appendChild(e);
  return e;
}
function txt(parent, x, y, s, attrs = {}) {
  const t = el('text', { x, y, ...attrs }, parent);
  t.innerHTML = String(s).replace(/·10<sup>(.*?)<\/sup>/g, 'e$1');
  return t;
}
function drawn(path, delay = 0) {
  path.classList.add('draw');
  requestAnimationFrame(() => {
    const len = Math.ceil(path.getTotalLength ? path.getTotalLength() : 1000) + 2;
    path.style.setProperty('--len', len);
    path.style.setProperty('--d', `${delay}s`);
  });
  return path;
}
const delay = (node, d) => { node.style.setProperty('--d', `${d}s`); return node; };
const lerp = (a, b, t) => a + (b - a) * t;

/* ---------- visuals ---------- */

const V = {
  network(box, d) {
    const sizes = d.config.layer_sizes;
    const s = svg(560, 300);
    const xs = sizes.map((_, i) => 50 + (i * 460) / (sizes.length - 1));
    const shown = sizes.map((n) => Math.min(n, 9));
    const ys = (l, k) => 150 + (k - (shown[l] - 1) / 2) * 27;
    let t = 0;
    for (let l = 0; l < sizes.length - 1; l++) {
      for (let i = 0; i < shown[l]; i++) for (let j = 0; j < shown[l + 1]; j++) {
        const p = el('path', { d: `M${xs[l]},${ys(l, i)} L${xs[l + 1]},${ys(l + 1, j)}`, stroke: COL.line, 'stroke-width': 1, fill: 'none' }, s);
        drawn(p, 0.2 + l * 0.5 + (i + j) * 0.01);
      }
    }
    sizes.forEach((n, l) => {
      for (let k = 0; k < shown[l]; k++) {
        const fill = l === 0 ? '#8a96b8' : l === sizes.length - 1 ? (k === 0 ? COL.b : COL.m) : COL.accent;
        delay(el('circle', { cx: xs[l], cy: ys(l, k), r: 8, fill, class: 'fadein' }, s), l * 0.45 + k * 0.03);
      }
      const name = l === 0 ? `input · ${n}` : l === sizes.length - 1 ? 'softmax · 2' : `hidden · ${n}`;
      delay(txt(s, xs[l], 285, name, { 'text-anchor': 'middle', class: 'lbl fadein' }), l * 0.45);
      t = l;
    });
    txt(s, xs[t] + 16, ys(t, 0) + 4, 'P(B)'); txt(s, xs[t] + 16, ys(t, 1) + 4, 'P(M)');
    box.appendChild(s);
  },

  classes(box, d) {
    const s = svg(560, 260);
    const max = Math.max(d.dataset.B, d.dataset.M);
    [['B · benign', d.dataset.B, COL.b], ['M · malignant', d.dataset.M, COL.m]].forEach(([name, n, c], i) => {
      const h = (180 * n) / max, x = 120 + i * 200;
      delay(el('rect', { x, y: 210 - h, width: 120, height: h, rx: 8, fill: c, class: 'grow' }, s), 0.2 + i * 0.25);
      delay(txt(s, x + 60, 200 - h, n, { 'text-anchor': 'middle', class: 'lbl fadein', style: 'font-size:20px' }), 0.8 + i * 0.25);
      txt(s, x + 60, 236, name, { 'text-anchor': 'middle', class: 'lbl' });
    });
    txt(s, 280, 256, `${d.dataset.rows} rows · ${d.dataset.features} features`, { 'text-anchor': 'middle' });
    box.appendChild(s);
  },

  split(box, d) {
    const s = svg(560, 250);
    const sp = d.split, total = sp.train.rows + sp.valid.rows;
    [['training', sp.train], ['validation', sp.valid]].forEach(([name, part], i) => {
      const y = 50 + i * 90, w = (440 * part.rows) / total;
      const wb = (w * part.B) / part.rows;
      delay(el('rect', { x: 90, y, width: wb, height: 46, rx: 6, fill: COL.b, class: 'growx' }, s), 0.2 + i * 0.4);
      delay(el('rect', { x: 90 + wb, y, width: w - wb, height: 46, rx: 6, fill: COL.m, class: 'growx' }, s), 0.5 + i * 0.4);
      txt(s, 80, y + 28, name, { 'text-anchor': 'end', class: 'lbl' });
      delay(txt(s, 96 + w, y + 28, `${part.rows} = ${part.B} B + ${part.M} M`, { class: 'fadein' }), 0.9 + i * 0.4);
      delay(txt(s, 90, y + 64, `${((100 * part.M) / part.rows).toFixed(1)}% malignant`, { class: 'fadein' }), 1.1 + i * 0.4);
    });
    txt(s, 280, 240, `stratified · ratio ${sp.ratio} · seed ${sp.seed}`, { 'text-anchor': 'middle' });
    box.appendChild(s);
  },

  normalize(box, d) {
    const f = d.normalize[0];
    const s = svg(560, 250);
    const axis = (y, lo, hi, label) => {
      el('line', { x1: 40, x2: 520, y1: y, y2: y, stroke: COL.line, 'stroke-width': 2 }, s);
      txt(s, 40, y + 22, fmt(lo, 0), { 'text-anchor': 'middle' });
      txt(s, 520, y + 22, fmt(hi, 0), { 'text-anchor': 'middle' });
      txt(s, 280, y - 34, label, { 'text-anchor': 'middle', class: 'lbl' });
      return (val) => 40 + ((val - lo) / (hi - lo)) * 480;
    };
    const lo = Math.max(0, f.mean - 3 * f.std), hi = f.mean + 3 * f.std;
    const X1 = axis(70, lo, hi, `raw ${f.name}`);
    const X2 = axis(190, -3, 3, 'after normalisation (z-score)');
    el('line', { x1: X1(f.mean), x2: X1(f.mean), y1: 58, y2: 82, stroke: COL.muted, 'stroke-width': 2 }, s);
    txt(s, X1(f.mean), 100, 'μ', { 'text-anchor': 'middle', class: 'mathlbl' });
    el('line', { x1: X2(0), x2: X2(0), y1: 178, y2: 202, stroke: COL.muted, 'stroke-width': 2 }, s);
    txt(s, X2(0), 220, '0', { 'text-anchor': 'middle', class: 'mathlbl' });
    const xr = Math.min(Math.max(f.x, lo), hi), zr = Math.min(Math.max(f.z, -3), 3);
    delay(el('circle', { cx: X1(xr), cy: 70, r: 9, fill: COL.warm, class: 'fadein' }, s), 0.3);
    delay(txt(s, X1(xr), 52, `x = ${fmt(f.x)}`, { 'text-anchor': 'middle', class: 'lbl fadein' }), 0.3);
    drawn(el('path', { d: `M${X1(xr)},80 C${X1(xr)},130 ${X2(zr)},130 ${X2(zr)},180`, stroke: COL.warm, 'stroke-width': 2, fill: 'none', 'stroke-dasharray': '4 4' }, s), 0.7);
    delay(el('circle', { cx: X2(zr), cy: 190, r: 9, fill: COL.accent2, class: 'fadein' }, s), 1.6);
    delay(txt(s, X2(zr), 172, `x′ = ${fmt(f.z)}`, { 'text-anchor': 'middle', class: 'lbl fadein' }), 1.6);
    box.appendChild(s);
  },

  init(box, d) {
    const s = svg(560, 240);
    const b = d.init.bound;
    const X = (w) => 280 + (w / (b * 1.6)) * 230;
    el('line', { x1: 40, x2: 520, y1: 180, y2: 180, stroke: COL.line, 'stroke-width': 2 }, s);
    delay(el('rect', { x: X(-b), y: 80, width: X(b) - X(-b), height: 100, fill: 'rgba(124,156,255,.25)', stroke: COL.accent, class: 'grow' }, s), 0.2);
    txt(s, X(-b), 200, fmt(-b), { 'text-anchor': 'middle', class: 'lbl' });
    txt(s, X(b), 200, `+${fmt(b)}`, { 'text-anchor': 'middle', class: 'lbl' });
    txt(s, 280, 200, '0', { 'text-anchor': 'middle' });
    let seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < 40; i++) {
      const w = (rnd() * 2 - 1) * b;
      delay(el('circle', { cx: X(w), cy: 95 + rnd() * 70, r: 3.5, fill: w < 0 ? COL.neg : COL.pos, class: 'fadein' }, s), 0.8 + i * 0.03);
    }
    txt(s, 280, 60, `${d.init.name}: every weight drawn uniformly in this band`, { 'text-anchor': 'middle', class: 'lbl' });
    txt(s, 280, 228, 'biases start at 0 · different weights break the symmetry', { 'text-anchor': 'middle' });
    box.appendChild(s);
  },

  neuron(box, d) {
    const L = d.forward.layers[0];
    const s = svg(560, 280);
    L.terms.forEach((t, i) => {
      const y = 50 + i * 70;
      delay(el('circle', { cx: 60, cy: y, r: 16, fill: '#8a96b8', class: 'fadein' }, s), i * 0.2);
      txt(s, 60, y + 4, `a${t.k}`, { 'text-anchor': 'middle', style: 'fill:#0b1020;font-size:11px;font-weight:700' });
      txt(s, 60, y + 32, fmt(t.a), { 'text-anchor': 'middle' });
      const c = t.w < 0 ? COL.neg : COL.pos;
      drawn(el('path', { d: `M78,${y} L262,140`, stroke: c, 'stroke-width': 1 + Math.min(4, Math.abs(t.w) * 6), fill: 'none' }, s), 0.3 + i * 0.2);
      delay(txt(s, 160, lerp(y, 140, 0.45) - 6, `w = ${fmt(t.w)}`, { 'text-anchor': 'middle', class: 'fadein', style: `fill:${c}` }), 0.6 + i * 0.2);
    });
    txt(s, 60, 262, `+ ${L.rest_count} more inputs`, { 'text-anchor': 'middle' });
    delay(el('circle', { cx: 290, cy: 140, r: 30, fill: 'rgba(124,156,255,.2)', stroke: COL.accent, 'stroke-width': 2, class: 'fadein' }, s), 0.9);
    txt(s, 290, 148, 'Σ', { 'text-anchor': 'middle', class: 'mathlbl', style: 'font-size:26px' });
    txt(s, 290, 192, `z = ${fmt(L.z)}`, { 'text-anchor': 'middle', class: 'lbl' });
    drawn(el('path', { d: 'M320,140 L380,140', stroke: COL.accent, 'stroke-width': 2, fill: 'none' }, s), 1.2);
    delay(el('rect', { x: 380, y: 118, width: 50, height: 44, rx: 8, fill: 'rgba(66,224,195,.18)', stroke: COL.accent2, class: 'fadein' }, s), 1.3);
    txt(s, 405, 147, 'f', { 'text-anchor': 'middle', class: 'mathlbl', style: 'font-size:22px;font-style:italic' });
    drawn(el('path', { d: 'M430,140 L500,140', stroke: COL.accent2, 'stroke-width': 2, fill: 'none' }, s), 1.6);
    delay(txt(s, 505, 145, `a = ${fmt(L.a)}`, { class: 'lbl fadein' }), 1.9);
    txt(s, 290, 40, `bias b = ${fmt(L.bias)}`, { 'text-anchor': 'middle' });
    box.appendChild(s);
  },

  activation(box, d) {
    const L = d.forward.layers[0], act = d.forward.activation;
    const f = { sigmoid: (z) => 1 / (1 + Math.exp(-z)), tanh: Math.tanh, relu: (z) => Math.max(0, z) }[act];
    const s = svg(560, 270);
    const lo = -6, hi = 6, yLo = act === 'sigmoid' ? 0 : act === 'tanh' ? -1 : 0, yHi = act === 'relu' ? 6 : 1;
    const X = (z) => 40 + ((z - lo) / (hi - lo)) * 480, Y = (a) => 230 - ((a - yLo) / (yHi - yLo)) * 190;
    el('line', { x1: 40, x2: 520, y1: Y(Math.max(yLo, 0)), y2: Y(Math.max(yLo, 0)), stroke: COL.line }, s);
    el('line', { x1: X(0), x2: X(0), y1: 30, y2: 235, stroke: COL.line }, s);
    let path = '';
    for (let i = 0; i <= 120; i++) { const z = lo + (i / 120) * (hi - lo); path += `${i ? 'L' : 'M'}${X(z).toFixed(1)},${Y(f(z)).toFixed(1)}`; }
    drawn(el('path', { d: path, stroke: COL.accent, 'stroke-width': 3, fill: 'none' }, s), 0.1);
    const z = Math.max(lo, Math.min(hi, L.z));
    drawn(el('path', { d: `M${X(z)},${Y(Math.max(yLo, 0))} L${X(z)},${Y(f(z))} L${X(0)},${Y(f(z))}`, stroke: COL.warm, 'stroke-width': 1.5, fill: 'none', 'stroke-dasharray': '4 4' }, s), 1.2);
    delay(el('circle', { cx: X(z), cy: Y(f(z)), r: 7, fill: COL.warm, class: 'fadein pulse' }, s), 1.6);
    delay(txt(s, X(z) + 12, Y(f(z)) - 10, `(${fmt(L.z)}, ${fmt(L.a)})`, { class: 'lbl fadein' }), 1.7);
    txt(s, 520, Y(Math.max(yLo, 0)) + 18, 'z', { 'text-anchor': 'end', class: 'mathlbl' });
    txt(s, X(0) + 8, 40, `${act}(z)`, { class: 'mathlbl' });
    box.appendChild(s);
  },

  matrix(box, d) {
    const sizes = d.config.layer_sizes;
    const s = svg(560, 60 + (sizes.length - 1) * 70);
    const box2 = (x, y, w, h, label, c, dl) => {
      delay(el('rect', { x, y, width: w, height: h, rx: 4, fill: 'rgba(255,255,255,.04)', stroke: c, 'stroke-width': 1.5, class: 'fadein' }, s), dl);
      delay(txt(s, x + w / 2, y + h / 2 + 4, label, { 'text-anchor': 'middle', class: 'fadein', style: 'font-size:11px' }), dl);
    };
    for (let l = 1; l < sizes.length; l++) {
      const y = 20 + (l - 1) * 70, dl = (l - 1) * 0.6;
      const a = sizes[l - 1], b = sizes[l];
      txt(s, 10, y + 26, l === sizes.length - 1 ? 'Z' + l : 'Z' + l, { class: 'mathlbl' });
      box2(40, y + 12, 90, 22, `A${l - 1}: 1×${a}`, '#8a96b8', dl);
      txt(s, 140, y + 28, '·', { class: 'mathlbl' });
      box2(155, y, 80, 46, `W${l}: ${a}×${b}`, COL.accent, dl + 0.15);
      txt(s, 245, y + 28, '+', { class: 'mathlbl' });
      box2(262, y + 12, 70, 22, `b${l}: 1×${b}`, COL.accent2, dl + 0.3);
      txt(s, 345, y + 28, '→', { class: 'mathlbl' });
      box2(370, y + 12, 80, 22, `1×${b}`, COL.warm, dl + 0.45);
      txt(s, 462, y + 28, l === sizes.length - 1 ? 'softmax' : d.forward.activation, { class: 'lbl' });
    }
    box.appendChild(s);
  },

  softmax(box, d) {
    const sm = d.forward.softmax;
    const s = svg(560, 270);
    ['B', 'M'].forEach((c, i) => {
      const x = 70 + i * 120;
      const z = sm.z[i], h = Math.min(160, Math.abs(z) * 40);
      delay(el('rect', { x, y: z >= 0 ? 140 - h : 140, width: 70, height: h, rx: 6, fill: z >= 0 ? COL.pos : COL.neg, class: 'grow', opacity: 0.8 }, s), 0.2 + i * 0.2);
      txt(s, x + 35, 260, `z${i} (${c}) = ${fmt(z)}`, { 'text-anchor': 'middle', class: 'lbl' });
    });
    el('line', { x1: 50, x2: 280, y1: 140, y2: 140, stroke: COL.line }, s);
    drawn(el('path', { d: 'M290,140 L330,140', stroke: COL.ink, 'stroke-width': 2, fill: 'none' }, s), 0.8);
    txt(s, 310, 128, 'softmax', { 'text-anchor': 'middle' });
    ['B', 'M'].forEach((c, i) => {
      const x = 350 + i * 100, p = sm.p[i], h = 200 * p;
      delay(el('rect', { x, y: 230 - h, width: 70, height: h, rx: 6, fill: i ? COL.m : COL.b, class: 'grow' }, s), 1.1 + i * 0.25);
      delay(txt(s, x + 35, 222 - h, fmt(p, 3), { 'text-anchor': 'middle', class: 'lbl fadein', style: 'font-size:16px' }), 1.6 + i * 0.25);
      txt(s, x + 35, 260, `P(${c})`, { 'text-anchor': 'middle', class: 'lbl' });
    });
    el('line', { x1: 340, x2: 540, y1: 230, y2: 230, stroke: COL.line }, s);
    box.appendChild(s);
  },

  logloss(box, d) {
    const s = svg(560, 270);
    const X = (p) => 50 + p * 460, Y = (l) => 230 - Math.min(l, 5) * 40;
    el('line', { x1: 50, x2: 510, y1: 230, y2: 230, stroke: COL.line }, s);
    el('line', { x1: 50, x2: 50, y1: 20, y2: 230, stroke: COL.line }, s);
    let path = '';
    for (let i = 1; i <= 200; i++) { const p = i / 200; path += `${i > 1 ? 'L' : 'M'}${X(p).toFixed(1)},${Y(-Math.log(p)).toFixed(1)}`; }
    drawn(el('path', { d: path, stroke: COL.hot, 'stroke-width': 3, fill: 'none' }, s), 0.1);
    const p = d.loss.p[d.loss.y];
    delay(el('circle', { cx: X(p), cy: Y(-Math.log(p)), r: 8, fill: COL.accent2, class: 'fadein pulse' }, s), 1.3);
    delay(txt(s, X(p) - 10, Y(-Math.log(p)) - 46, `our example: p = ${fmt(p, 3)}, loss = ${fmt(d.loss.cce)}`, { 'text-anchor': 'end', class: 'lbl fadein' }), 1.4);
    delay(el('circle', { cx: X(0.02), cy: Y(-Math.log(0.02)), r: 6, fill: COL.hot, class: 'fadein' }, s), 1.8);
    delay(txt(s, X(0.02) + 12, Y(-Math.log(0.02)) + 4, 'confident and wrong: huge loss', { class: 'fadein' }), 1.8);
    txt(s, 510, 250, 'probability given to the true class', { 'text-anchor': 'end' });
    txt(s, 58, 30, '−log p', { class: 'mathlbl' });
    box.appendChild(s);
  },

  backflow(box, d) {
    const sizes = d.config.layer_sizes;
    const s = svg(560, 270);
    const xs = sizes.map((_, i) => 50 + (i * 460) / (sizes.length - 1));
    const shown = sizes.map((n) => Math.min(n, 6));
    const ys = (l, k) => 130 + (k - (shown[l] - 1) / 2) * 32;
    for (let l = 0; l < sizes.length - 1; l++) {
      for (let i = 0; i < shown[l]; i++) for (let j = 0; j < shown[l + 1]; j++) {
        el('path', { d: `M${xs[l]},${ys(l, i)} L${xs[l + 1]},${ys(l + 1, j)}`, stroke: COL.line, fill: 'none' }, s);
        const p = el('path', { d: `M${xs[l + 1]},${ys(l + 1, j)} L${xs[l]},${ys(l, i)}`, stroke: COL.hot, 'stroke-width': 1.3, fill: 'none', class: 'flow fadein', opacity: 0.7 }, s);
        delay(p, 0.3 + (sizes.length - 2 - l) * 0.6);
      }
    }
    sizes.forEach((n, l) => {
      for (let k = 0; k < shown[l]; k++) el('circle', { cx: xs[l], cy: ys(l, k), r: 8, fill: l === sizes.length - 1 ? COL.hot : '#3a4670' }, s);
      txt(s, xs[l], 255, l === 0 ? 'input' : l === sizes.length - 1 ? 'P − Y' : `δ layer ${l}`, { 'text-anchor': 'middle', class: 'lbl' });
    });
    txt(s, 280, 22, 'the error flows backwards: output → hidden layers', { 'text-anchor': 'middle' });
    box.appendChild(s);
  },

  descent(box, d) {
    const g = d.descent;
    const s = svg(560, 270);
    const lr = g.lr, w0 = g.w, w1 = g.w_new;
    const center = w0 + (w1 - w0) * 3;
    const span = Math.abs(w0 - center) * 1.6 || 1;
    const X = (w) => 280 + ((w - center) / span) * 220;
    const curv = 1 / (2 * 3);
    const Lf = (w) => g.loss_before + g.grad * (w - w0) + curv * (w - w0) * (w - w0) * 0;
    const Lq = (w) => curv * (w - center) ** 2;
    const Y = (l) => 220 - (l / (curv * span * span)) * 170;
    let path = '';
    for (let i = 0; i <= 100; i++) { const w = center - span + (2 * span * i) / 100; path += `${i ? 'L' : 'M'}${X(w).toFixed(1)},${Y(Lq(w)).toFixed(1)}`; }
    drawn(el('path', { d: path, stroke: COL.accent, 'stroke-width': 3, fill: 'none' }, s), 0.1);
    const ty = Y(Lq(w0)), slope = 2 * curv * (w0 - center);
    const dx = 60, k = (Y(Lq(w0) + slope * (span / 220) * dx) - ty);
    drawn(el('path', { d: `M${X(w0) - dx},${ty - k} L${X(w0) + dx},${ty + k}`, stroke: COL.warm, 'stroke-width': 2, fill: 'none' }, s), 1.0);
    delay(txt(s, X(w0) + 8, ty - 22, `slope ∂L/∂w = ${fmt(g.grad)}`, { class: 'fadein', style: `fill:${COL.warm}` }), 1.0);
    const ball = el('circle', { cx: X(w0), cy: ty - 9, r: 9, fill: COL.hot }, s);
    const target = { x: X(w1), y: Y(Lq(w1)) - 9 };
    if (!INSTANT) {
      ball.animate([{ transform: 'translate(0,0)' }, { transform: `translate(${target.x - X(w0)}px, ${target.y - ty + 9}px)` }],
        { duration: 1300, delay: 1800, fill: 'forwards', easing: 'cubic-bezier(.3,.7,.3,1)' });
    } else { ball.setAttribute('cx', target.x); ball.setAttribute('cy', target.y); }
    delay(txt(s, X(w0), 245, `w = ${fmt(w0)}`, { 'text-anchor': 'middle', class: 'lbl' }), 0);
    delay(txt(s, X(w1), 262, `w′ = ${fmt(w1)}`, { 'text-anchor': 'middle', class: 'lbl fadein', style: `fill:${COL.accent2}` }), 2.6);
    txt(s, 20, 30, `step = −η · ∂L/∂w = −${lr} × ${fmt(g.grad)}`, { class: 'mathlbl' });
    box.appendChild(s);
    void Lf;
  },

  batches(box, d) {
    const t = d.training;
    const s = svg(560, 250);
    const cols = 19, size = 24;
    for (let i = 0; i < t.per_epoch; i++) {
      const x = 30 + (i % cols) * (size + 4), y = 40 + Math.floor(i / cols) * (size + 4);
      delay(el('rect', { x, y, width: size, height: size, rx: 4, fill: COL.accent, class: 'fadein', opacity: 0.85 }, s), 0.2 + i * 0.035);
    }
    txt(s, 30, 26, `one epoch = ${t.per_epoch} mini-batches of ${t.batch} examples (shuffled every epoch)`, { class: 'lbl' });
    const rows = Math.ceil(t.per_epoch / cols);
    txt(s, 30, 60 + rows * (size + 4), `each square: feedforward → loss → backprop → update`, {});
    txt(s, 30, 84 + rows * (size + 4), `× ${t.epochs} epochs = ${t.updates} weight updates`, { class: 'lbl', style: `fill:${COL.accent2};font-size:15px` });
    box.appendChild(s);
  },

  curves(box, d) {
    const t = d.training;
    const s = svg(560, 280);
    const n = t.loss.length;
    const max = Math.max(...t.loss, ...t.val_loss);
    const X = (i) => 50 + (i / Math.max(1, n - 1)) * 470, Y = (v2) => 240 - (v2 / max) * 200;
    el('line', { x1: 50, x2: 520, y1: 240, y2: 240, stroke: COL.line }, s);
    el('line', { x1: 50, x2: 50, y1: 30, y2: 240, stroke: COL.line }, s);
    const line = (vals, c, dash, dl) => {
      const p = el('path', { d: vals.map((v2, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(v2).toFixed(1)}`).join(''), stroke: c, 'stroke-width': 2.5, fill: 'none' }, s);
      drawn(p, dl);
      if (dash) setTimeout(() => p.setAttribute('stroke-dasharray', '6 5'), INSTANT ? 0 : (dl + 1.7) * 1000);
    };
    line(t.loss, COL.accent, false, 0.1);
    line(t.val_loss, COL.warm, true, 0.4);
    if (t.best_epoch) {
      const bx = X(t.best_epoch - 1);
      delay(el('line', { x1: bx, x2: bx, y1: 30, y2: 240, stroke: COL.accent2, 'stroke-dasharray': '3 4', class: 'fadein' }, s), 2.0);
      delay(txt(s, bx + 6, 46, `lowest val_loss ${fmt(t.best_val_loss)} · epoch ${t.best_epoch}`, { class: 'fadein', style: `fill:${COL.accent2}` }), 2.0);
    }
    txt(s, 520, 262, 'epochs', { 'text-anchor': 'end' });
    txt(s, 60, 266, '— training loss', { style: `fill:${COL.accent}` });
    txt(s, 200, 266, '- - validation loss', { style: `fill:${COL.warm}` });
    txt(s, 46, 44, fmt(max, 2), { 'text-anchor': 'end' });
    box.appendChild(s);
  },

  adam(box, d) {
    const a = d.descent.adam, g = d.descent;
    const s = svg(560, 230);
    const sgdStep = Math.abs(g.lr * g.grad), adamStep = Math.abs(a.step);
    const max = Math.max(sgdStep, adamStep);
    [['SGD  η·g', sgdStep, COL.accent], ['Adam  η·m̂/√v̂', adamStep, COL.accent2]].forEach(([name, val, c], i) => {
      const y = 50 + i * 70;
      delay(el('rect', { x: 170, y, width: (330 * val) / max, height: 36, rx: 6, fill: c, class: 'growx' }, s), 0.3 + i * 0.3);
      txt(s, 160, y + 23, name, { 'text-anchor': 'end', class: 'lbl' });
      delay(txt(s, 176 + (330 * val) / max, y + 23, fmt(val), { class: 'fadein' }), 0.9 + i * 0.3);
    });
    txt(s, 280, 200, 'size of the first update of the same weight', { 'text-anchor': 'middle' });
    txt(s, 280, 220, 'Adam rescales each weight by its own gradient history', { 'text-anchor': 'middle' });
    box.appendChild(s);
  },

  save(box, d) {
    const s = svg(560, 60 + d.save.arrays.length * 26);
    delay(el('rect', { x: 30, y: 14, width: 500, height: 32 + d.save.arrays.length * 26, rx: 10, fill: 'rgba(255,255,255,.04)', stroke: COL.line, class: 'fadein' }, s), 0);
    txt(s, 50, 38, 'saved_model.npz', { class: 'lbl', style: 'font-size:15px' });
    d.save.arrays.forEach((arr, i) => {
      const y = 64 + i * 26;
      delay(txt(s, 70, y, arr.name, { class: 'fadein', style: `fill:${COL.accent2};font-family:monospace` }), 0.2 + i * 0.12);
      delay(txt(s, 160, y, `shape (${arr.shape.join(', ')})`, { class: 'fadein' }), 0.2 + i * 0.12);
      const w = Math.min(220, arr.shape.reduce((p, q) => p * q, 1) / 4);
      delay(el('rect', { x: 290, y: y - 12, width: Math.max(w, 4), height: 14, rx: 3, fill: COL.accent, opacity: 0.6, class: 'growx' }, s), 0.3 + i * 0.12);
    });
    box.appendChild(s);
  },

  confusion(box, d) {
    const m = d.predict.metrics;
    const s = svg(560, 270);
    const cells = [[m.tn, m.fp, 'true negative', 'false positive'], [m.fn, m.tp, 'false negative', 'true positive']];
    const max = Math.max(m.tn, m.fp, m.fn, m.tp, 1);
    txt(s, 330, 22, 'predicted', { 'text-anchor': 'middle', class: 'lbl' });
    ['B', 'M'].forEach((c, j) => txt(s, 260 + j * 140, 44, c, { 'text-anchor': 'middle', class: 'lbl' }));
    ['B', 'M'].forEach((c, i) => txt(s, 170, 108 + i * 100, `true ${c}`, { 'text-anchor': 'end', class: 'lbl' }));
    cells.forEach((row, i) => [0, 1].forEach((j) => {
      const val = row[j], good = i === j;
      const r = el('rect', { x: 192 + j * 140, y: 56 + i * 100, width: 134, height: 94, rx: 10,
        fill: good ? `rgba(63,209,181,${0.15 + 0.6 * val / max})` : `rgba(255,107,107,${0.12 + 0.6 * val / max})`, class: 'fadein' }, s);
      delay(r, 0.2 + (i * 2 + j) * 0.15);
      delay(txt(s, 259 + j * 140, 108 + i * 100, val, { 'text-anchor': 'middle', class: 'lbl fadein', style: 'font-size:28px' }), 0.4 + (i * 2 + j) * 0.15);
      txt(s, 259 + j * 140, 132 + i * 100, row[j + 2], { 'text-anchor': 'middle' });
    }));
    txt(s, 30, 260, `accuracy ${(100 * d.predict.accuracy).toFixed(2)}% · precision ${fmt(m.precision, 3)} · recall ${fmt(m.recall, 3)} · F1 ${fmt(m.f1, 3)}`, {});
    box.appendChild(s);
  },

  pipeline(box) {
    const steps = ['X', 'Z = X·W + b', 'A = f(Z)', 'P = softmax(Z)', 'L = −Σ Y log P', 'δ = P − Y', 'dW = Aᵀ·δ', 'W ← W − η·dW'];
    const s = svg(560, 330);
    steps.forEach((t, i) => {
      const col = i % 2, row = Math.floor(i / 2);
      const x = 30 + col * 270, y = 20 + row * 76;
      const back = i >= 5;
      delay(el('rect', { x, y, width: 230, height: 50, rx: 12, fill: back ? 'rgba(255,107,107,.14)' : 'rgba(124,156,255,.14)',
        stroke: back ? COL.hot : COL.accent, class: 'fadein' }, s), i * 0.3);
      delay(txt(s, x + 115, y + 31, t, { 'text-anchor': 'middle', class: 'mathlbl fadein' }), i * 0.3);
      if (i < steps.length - 1) {
        const nx = 30 + ((i + 1) % 2) * 270, ny = 20 + Math.floor((i + 1) / 2) * 76;
        const p = col === 0 ? `M${x + 230},${y + 25} L${nx},${ny + 25}` : `M${x},${y + 50} C${x - 40},${y + 70} ${nx + 270},${ny - 20} ${nx + 230},${ny + 10}`;
        drawn(el('path', { d: p, stroke: COL.muted, 'stroke-width': 1.5, fill: 'none' }, s), i * 0.3 + 0.2);
      }
    });
    box.appendChild(s);
  },
};

/* ---------- slides ---------- */

const CH = ['Overview', 'Data', 'Preprocessing', 'Network', 'Feedforward', 'Loss', 'Backpropagation', 'Gradient descent', 'Training', 'Prediction'];

const code = (ref, ...pats) => ({ ref, pats });

function buildSlides(d) {
  const c = d.config, F = d.forward, Ls = F.layers, L1 = Ls[0], LO = Ls[Ls.length - 1], sm = F.softmax;
  const ex = d.example, bk = d.backward, g = d.descent, t = d.training, pr = d.predict, nm = d.normalize;
  const actRef = { sigmoid: 'mlp/activations/sigmoid.py', tanh: 'mlp/activations/tanh.py', relu: 'mlp/activations/relu.py' }[F.activation];
  const actClass = { sigmoid: 'Sigmoid', tanh: 'Tanh', relu: 'ReLU' }[F.activation];
  const actSym = { sigmoid: 'σ', tanh: 'tanh', relu: 'ReLU' }[F.activation];
  const initFile = { heUniform: 'he_uniform', heNormal: 'he_normal', xavierUniform: 'xavier_uniform' }[c.weights_init];
  const initClass = { heUniform: 'HeUniform', heNormal: 'HeNormal', xavierUniform: 'XavierUniform' }[c.weights_init];
  const initRef = `mlp/initializers/${initFile}.py:${initClass}.__call__`;
  const zsum = (L, n) => L.terms.map((tm) => `${n(tm.a)}·${n(tm.w)}`).join(' + ');
  const nL = Ls.length;
  const S = (k) => `<sub>${k}</sub>`;
  const m = pr.metrics;

  let net = 'x';
  for (let l = 1; l <= nL; l++) net = `${net}·W${S(l)} + b${S(l)}`, net = l < nL ? `${actSym}(${net})` : `softmax(${net})`;

  const actFormula = {
    sigmoid: { gen: `σ(${v('z')}) = ${frac('1', `1 + ${v('e', undefined, '−z')}`)}`,
      sub: (n) => `σ(${n(L1.z)}) = ${frac('1', `1 + e<sup>${fmt(-L1.z)}</sup>`)}`, note: 'squashes any z into (0, 1)' },
    tanh: { gen: `tanh(${v('z')}) = ${frac(`${v('e', undefined, 'z')} − ${v('e', undefined, '−z')}`, `${v('e', undefined, 'z')} + ${v('e', undefined, '−z')}`)}`,
      sub: (n) => `tanh(${n(L1.z)})`, note: 'squashes any z into (−1, 1)' },
    relu: { gen: `ReLU(${v('z')}) = max(0, ${v('z')})`, sub: (n) => `max(0, ${n(L1.z)})`, note: 'keeps positive sums, cuts negative ones to 0' },
  }[F.activation];
  const derivFormula = {
    sigmoid: { gen: `σ′(${v('z')}) = σ(${v('z')}) · (1 − σ(${v('z')}))`, sub: (n) => `${n(bk.a_k)} × (1 − ${n(bk.a_k)})` },
    tanh: { gen: `tanh′(${v('z')}) = 1 − tanh<sup>2</sup>(${v('z')})`, sub: (n) => `1 − ${n(bk.a_k)}<sup>2</sup>` },
    relu: { gen: `ReLU′(${v('z')}) = 1 if ${v('z')} > 0 else 0`, sub: (n) => `z = ${n(bk.z_k)}` },
  }[F.activation];
  const initGen = c.weights_init === 'xavierUniform'
    ? `W ~ U(−${sqrt(frac('6', `${v('n', 'in')} + ${v('n', 'out')}`))}, +${sqrt(frac('6', `${v('n', 'in')} + ${v('n', 'out')}`))})`
    : c.weights_init === 'heNormal' ? `W ~ N(0, ${sqrt(frac('2', v('n', 'in')))})` : `W ~ U(−${sqrt(frac('6', v('n', 'in')))}, +${sqrt(frac('6', v('n', 'in')))})`;
  const initSub = (n) => (c.weights_init === 'heNormal' ? `std = ${sqrt(frac('2', n(d.init.n_in, 0)))}`
    : c.weights_init === 'xavierUniform' ? `bound = ${sqrt(frac('6', `${n(d.init.n_in, 0)} + ${n(d.init.n_out, 0)}`))}` : `bound = ${sqrt(frac('6', n(d.init.n_in, 0)))}`);

  const exRow = d.dataset.sample.map((f) => `${f.name} = ${fmt(f.value)}`);
  const pct = (x) => `${(100 * x).toFixed(1)}%`;

  return [
    { ch: 0, title: 'A multilayer perceptron, built from scratch',
      lead: `It reads 30 measurements of breast cell nuclei and predicts <b>malignant (M)</b> or <b>benign (B)</b>. Every number on the next slides comes from the network that was just trained, live, with the project's own numpy code.`,
      visual: 'network', refs: ['mlp/network.py:MLP.forward', 'mlp/network.py:MLP.__init__'],
      frags: [
        { t: 'chips', items: [`${c.layer_sizes.join(' → ')}`, `${c.activation} hidden layers`, 'softmax output', `${c.optimizer.toUpperCase()} · η = ${c.learning_rate}`, `batch ${c.batch_size}`, `${t.epochs} epochs`, `seed ${c.seed}`] },
        { t: 'formula', id: 'net', label: 'the whole network is one function', gen: `P = ${net}`,
          sub: (n) => `x = example #${ex.index} → P = [${n(sm.p[0])}, ${n(sm.p[1])}]`, res: `prediction ${sm.p[1] > sm.p[0] ? 'M' : 'B'} · truth ${ex.label}`,
          code: code('mlp/network.py:MLP.forward', 'for layer in self.layers', 'A = layer.forward(A)') },
        { t: 'formula', id: 'learn', label: 'and learning means', gen: `W ← W − η · ${frac('∂L', '∂W')}`, sub: (n) => `η = ${n(c.learning_rate)}, repeated ${n(t.updates, 0)} times`, res: 'the loss L goes down',
          code: code('mlp/optimizers/sgd.py:SGD.step', 'layer.W -= learning_rate * grad_w', 'layer.b -= learning_rate * grad_b') },
      ] },

    { ch: 1, title: 'The dataset',
      lead: `Wisconsin Diagnostic Breast Cancer: <b>${d.dataset.rows}</b> rows, <b>${d.dataset.columns}</b> columns — an id, the diagnosis (the label) and <b>${d.dataset.features}</b> numeric features (radius, texture, area, smoothness, … as mean, standard error and worst value).`,
      visual: 'classes', refs: ['mlp/data/dataset.py:Dataset.read', 'mlp/data/dataset.py:Dataset.y', 'mlp/data/dataset.py:Dataset.encode'],
      frags: [
        { t: 'chips', items: [`example #${ex.index} · id ${ex.id} · <b>${ex.label}</b>`, ...exRow] },
        { t: 'formula', id: 'shape', label: 'the feature matrix', gen: `X ∈ ℝ<sup>rows × features</sup>`, sub: (n) => `${n(d.dataset.rows, 0)} × ${n(d.dataset.features, 0)}`, res: `${d.dataset.B} B + ${d.dataset.M} M`,
          code: code('mlp/data/dataset.py:Dataset.read', 'pd.read_csv', "frame['diagnosis'].isin") },
        { t: 'formula', id: 'label', label: 'label encoding', gen: `${v('y')} = 1 if diagnosis = M, 0 if B`, sub: () => `diagnosis = ${ex.label}`, res: `${v('y')} = ${ex.label === 'M' ? 1 : 0}`,
          code: code('mlp/data/dataset.py:Dataset.y', "== 'M'") },
        { t: 'formula', id: 'onehot', label: 'one-hot target for the 2 output neurons', gen: `Y = one_hot(${v('y')})`, sub: (n) => `y = ${n(ex.label === 'M' ? 1 : 0, 0)}`, res: `Y = [${ex.label === 'M' ? '0, 1' : '1, 0'}]`,
          note: 'B → [1, 0], M → [0, 1]', code: code('mlp/data/dataset.py:Dataset.encode', 'np.zeros', 'out[np.arange(len(y)), y] = 1.0') },
      ] },

    { ch: 1, title: 'Stratified train / validation split',
      lead: 'The weights learn only from the training part. The validation part measures the model on examples it has never seen. Each class is shuffled and cut separately so that both parts keep the same M/B ratio.',
      visual: 'split', refs: ['mlp/data/dataset.py:Dataset.stratified_split', 'app/data/data_splitter.py:DataSplitter.run'],
      frags: [
        { t: 'formula', id: 'splitB', label: 'benign examples kept for validation', gen: `${v('n', 'valid')} = round(${v('n', 'B')} × ratio)`, sub: (n) => `round(${n(d.split.total.B, 0)} × ${n(d.split.ratio, 2)})`, res: `${d.split.valid.B}`,
          code: code('mlp/data/dataset.py:Dataset.stratified_split', 'rng.shuffle(idx)', 'n_valid = int(round', 'valid_idx.append') },
        { t: 'formula', id: 'splitM', label: 'malignant examples kept for validation', gen: `${v('n', 'valid')} = round(${v('n', 'M')} × ratio)`, sub: (n) => `round(${n(d.split.total.M, 0)} × ${n(d.split.ratio, 2)})`, res: `${d.split.valid.M}`,
          code: code('mlp/data/dataset.py:Dataset.stratified_split', 'for cls in np.unique', 'n_valid = int(round', 'valid_idx.append') },
        { t: 'formula', id: 'splitTrain', label: 'what is left for training', gen: `${v('n', 'train')} = ${v('n')} − ${v('n', 'valid')}`, sub: (n) => `(${n(d.split.total.B, 0)} − ${n(d.split.valid.B, 0)}) + (${n(d.split.total.M, 0)} − ${n(d.split.valid.M, 0)})`, res: `${d.split.train.rows}`,
          note: `x_train (${d.split.train.rows}, 30) · x_valid (${d.split.valid.rows}, 30) · ${pct(d.split.train.M / d.split.train.rows)} vs ${pct(d.split.valid.M / d.split.valid.rows)} malignant`,
          code: code('mlp/data/dataset.py:Dataset.stratified_split', 'train_idx.append', 'return Dataset(') },
      ] },

    { ch: 2, title: 'Normalisation: the z-score',
      lead: 'Raw features live on wildly different scales (area in the hundreds, smoothness around 0.1). Every feature is shifted and rescaled to mean 0 and standard deviation 1, using statistics of the <b>training set only</b>.',
      visual: 'normalize', refs: ['mlp/data/normalizer.py:Normalizer.fit', 'mlp/data/normalizer.py:Normalizer.transform'],
      frags: [
        { t: 'formula', id: 'mean', label: `mean of ${nm[0].name} over the training set`, gen: `μ = ${frac('1', v('m'))} ${sum('i=1', 'm')} ${v('x', 'i')}`, sub: (n) => `${frac(`${sum('', '')} ${v('x', 'i')}`, n(d.split.train.rows, 0))}`, res: `μ = ${fmt(nm[0].mean)}`,
          code: code('mlp/data/normalizer.py:Normalizer.fit', 'self.mean = X.mean(axis=0)') },
        { t: 'formula', id: 'std', label: 'standard deviation', gen: `σ = ${sqrt(`${frac('1', v('m'))} ${sum('i', '')} (${v('x', 'i')} − μ)<sup>2</sup>`)}`,
          sub: (n) => sqrt(frac(`${sum('i', '')} (${v('x', 'i')} − ${n(nm[0].mean)})<sup>2</sup>`, n(d.split.train.rows, 0))), res: `σ = ${fmt(nm[0].std)}`,
          code: code('mlp/data/normalizer.py:Normalizer.fit', 'std = X.std(axis=0)', 'self.std = np.where') },
        { t: 'formula', id: 'z1', label: `example #${ex.index}, ${nm[0].name}`, gen: `${v('x′')} = ${frac(`${v('x')} − μ`, 'σ')}`, sub: (n) => frac(`${n(nm[0].x)} − ${n(nm[0].mean)}`, n(nm[0].std)), res: fmt(nm[0].z),
          code: code('mlp/data/normalizer.py:Normalizer.transform', 'return (X - self.mean) / self.std') },
        { t: 'formula', id: 'z2', label: `same example, ${nm[1].name}`, gen: `${v('x′')} = ${frac(`${v('x')} − μ`, 'σ')}`, sub: (n) => frac(`${n(nm[1].x)} − ${n(nm[1].mean)}`, n(nm[1].std)), res: fmt(nm[1].z),
          note: 'both features now live on the same scale: a few units around 0', code: code('mlp/network.py:MLP.normalize', 'return self.normalizer.transform(X)') },
      ] },

    { ch: 3, title: 'Building the network',
      lead: `Dense layers ${c.layer_sizes.join(' → ')}: every neuron is connected to every neuron of the previous layer. A layer with n<sub>in</sub> inputs and n<sub>out</sub> neurons owns a weight matrix W (n<sub>in</sub> × n<sub>out</sub>) and a bias vector b (n<sub>out</sub>).`,
      visual: 'init', refs: ['mlp/network.py:MLP.__init__', initRef, 'mlp/layers/dense_layer.py:DenseLayer.__init__'],
      frags: [
        { t: 'formula', id: 'params', label: 'number of trainable parameters', gen: `${sum('layers', '')} (${v('n', 'in')} · ${v('n', 'out')} + ${v('n', 'out')})`, sub: (n) => d.init.layers.map((p) => `(${n(p.n_in, 0)}·${n(p.n_out, 0)} + ${n(p.n_out, 0)})`).join(' + '), res: d.init.total.toLocaleString('en'),
          code: code('mlp/network.py:MLP.__init__', 'pairs = list(zip', 'DenseLayer(n_in, n_out') },
        { t: 'formula', id: 'bound', label: `${d.init.name} initialisation of the first layer`, gen: initGen, sub: initSub, res: `±${fmt(d.init.bound)}`,
          note: 'random, so that neurons differ; scaled so that the signal keeps its size through the layers', code: code(initRef, 'limit = np.sqrt', 'np.sqrt', 'rng.uniform', 'rng.normal') },
        { t: 'formula', id: 'bias0', label: 'biases', gen: `${v('b')} = 0`, sub: (n) => `zeros((1, ${n(c.layer_sizes[1], 0)}))`, res: 'b = [0, 0, …, 0]',
          note: 'with equal weights every neuron would compute the same thing forever — randomness breaks the symmetry',
          code: code('mlp/layers/dense_layer.py:DenseLayer.__init__', 'self.W = initializer', 'self.b = np.zeros') },
      ] },

    { ch: 4, title: 'Feedforward · one neuron, the weighted sum',
      lead: `Example #${ex.index} (true class <b>${ex.label}</b>) enters the network. Neuron ${L1.neuron} of the first hidden layer multiplies each of its ${L1.n_in} inputs by a weight, adds them and adds its bias.`,
      visual: 'neuron', refs: ['mlp/layers/dense_layer.py:DenseLayer.forward'],
      frags: [
        { t: 'formula', id: 'sum', label: `layer 1, neuron ${L1.neuron}`, gen: `${v('z', 'j')} = ${sum('k', '')} ${v('a', 'k')} ${v('w', 'kj')} + ${v('b', 'j')}`,
          sub: (n) => `${zsum(L1, n)} + ${n(L1.rest)}<span style="font-size:.6em;color:#9aa6c4"> (${L1.rest_count} more)</span> + ${n(L1.bias)}`, res: fmt(L1.z),
          note: 'the three biggest products are written out; red weights push the sum up, blue ones pull it down',
          code: code('mlp/layers/dense_layer.py:DenseLayer.forward', 'self.Z = A_prev @ self.W + self.b') },
        { t: 'formula', id: 'zmat', label: 'all neurons of the layer at once', gen: `${v('Z')} = ${v('A', 'prev')} · ${v('W')} + ${v('b')}`,
          sub: (n) => `(1×${n(L1.n_in, 0)}) · (${n(L1.n_in, 0)}×${n(L1.n_out, 0)}) + (1×${n(L1.n_out, 0)})`, res: `1×${L1.n_out}: ${L1.n_out} sums in one matrix product`,
          code: code('mlp/layers/dense_layer.py:DenseLayer.forward', 'self.A_prev = A_prev', 'self.Z = A_prev @ self.W + self.b') },
      ] },

    { ch: 4, title: 'Feedforward · the activation function',
      lead: `The weighted sum goes through a non-linear activation (<b>${F.activation}</b>). Without it, stacking layers would still be one big linear function.`,
      visual: 'activation', refs: [`${actRef}:${actClass}.__call__`, 'mlp/layers/dense_layer.py:DenseLayer.forward'],
      frags: [
        { t: 'formula', id: 'act', label: `${F.activation} of neuron ${L1.neuron}`, gen: actFormula.gen, sub: actFormula.sub, res: fmt(L1.a), note: actFormula.note,
          code: code(`${actRef}:${actClass}.__call__`, 'return') },
        { t: 'formula', id: 'actLayer', label: 'the whole layer', gen: `${v('A', 1)} = ${actSym}(${v('Z', 1)})`, sub: (n) => `${actSym} applied to each of the ${n(L1.n_out, 0)} sums`, res: `${L1.n_out} activations → layer 2`,
          code: code('mlp/layers/dense_layer.py:DenseLayer.forward', 'self.A = self.softmax(self.Z) if self.output else self.activation(self.Z)', 'return self.A') },
      ] },

    { ch: 4, title: 'Feedforward · layer by layer, as matrices',
      lead: 'The same two operations repeat in every layer. Data flows forward only, from the input to the output.',
      visual: 'matrix', refs: ['mlp/network.py:MLP.forward', 'mlp/layers/dense_layer.py:DenseLayer.forward'],
      frags: [
        { t: 'formula', id: 'loop', label: 'the loop over the layers', gen: `${v('A', 0)} = x, &nbsp; ${v('A', 'l')} = f(${v('A', 'l−1')} · ${v('W', 'l')} + ${v('b', 'l')})`, sub: (n) => `l = 1 … ${n(nL, 0)}`, res: `${v('A', nL)} = P`,
          code: code('mlp/network.py:MLP.forward', 'A = X', 'for layer in self.layers', 'A = layer.forward(A)') },
        ...Ls.slice(0, -1).map((L) => ({ t: 'formula', id: `layer${L.index}`, label: `layer ${L.index + 1}: ${L.n_in} → ${L.n_out}`,
          gen: `${v('A', L.index + 1)} = ${actSym}(${v('A', L.index)} · ${v('W', L.index + 1)} + ${v('b', L.index + 1)})`,
          sub: (n) => `neuron ${L.neuron}: ${zsum(L, n)} + … + ${n(L.bias)} = ${n(L.z)}`, res: `${v('a')} = ${fmt(L.a)}`,
          code: code('mlp/layers/dense_layer.py:DenseLayer.forward', 'self.Z = A_prev @ self.W + self.b', 'self.activation(self.Z)') })),
        { t: 'formula', id: `layer${nL - 1}`, label: `output layer: ${LO.n_in} → 2`, gen: `${v('Z', nL)} = ${v('A', nL - 1)} · ${v('W', nL)} + ${v('b', nL)}`,
          sub: (n) => `z<sub>B</sub> = ${n(sm.z[0])}, &nbsp; z<sub>M</sub> = ${n(sm.z[1])}`, res: 'two raw scores → softmax',
          code: code('mlp/layers/dense_layer.py:DenseLayer.forward', 'self.Z = A_prev @ self.W + self.b', 'self.softmax(self.Z) if self.output') },
      ] },

    { ch: 4, title: 'Softmax · scores become probabilities',
      lead: 'The output layer has one neuron per class. Softmax exponentiates the scores and divides by their sum: the outputs are positive and add up to 1.',
      visual: 'softmax', refs: ['mlp/activations/softmax.py:Softmax.__call__'],
      frags: [
        { t: 'formula', id: 'smMax', label: 'softmax, numerically safe', gen: `${v('P', 'k')} = ${frac(`${v('e', undefined, `z<sub>k</sub> − max z`)}`, `${sum('j', '')} ${v('e', undefined, `z<sub>j</sub> − max z`)}`)}`, sub: (n) => `max z = max(${n(sm.z[0])}, ${n(sm.z[1])})`, res: `max z = ${fmt(sm.max)}`,
          note: 'subtracting the max avoids overflow in exp; the result is unchanged', code: code('mlp/activations/softmax.py:Softmax.__call__', 'z.max(axis=1, keepdims=True)') },
        { t: 'formula', id: 'smExp', label: 'exponentials', gen: `${v('e', undefined, 'z<sub>B</sub> − max')}, &nbsp; ${v('e', undefined, 'z<sub>M</sub> − max')}`, sub: (n) => `e<sup>${fmt(sm.z[0] - sm.max)}</sup> = ${n(sm.exp[0])}, &nbsp; e<sup>${fmt(sm.z[1] - sm.max)}</sup> = ${n(sm.exp[1])}`, res: `sum = ${fmt(sm.sum)}`,
          code: code('mlp/activations/softmax.py:Softmax.__call__', 'e = np.exp(z - z.max') },
        { t: 'formula', id: 'smP', label: 'probabilities', gen: `P(B) = ${frac(v('e', undefined, 'z<sub>B</sub>'), 'sum')}, &nbsp; P(M) = ${frac(v('e', undefined, 'z<sub>M</sub>'), 'sum')}`, sub: (n) => `${frac(n(sm.exp[0]), n(sm.sum))}, &nbsp; ${frac(n(sm.exp[1]), n(sm.sum))}`, res: `P(B) = ${fmt(sm.p[0])}, &nbsp; P(M) = ${fmt(sm.p[1])}`,
          note: `prediction: ${sm.p[1] > sm.p[0] ? 'M' : 'B'} · truth: ${ex.label}`, code: code('mlp/activations/softmax.py:Softmax.__call__', 'return e / e.sum(axis=1, keepdims=True)') },
      ] },

    { ch: 5, title: 'Loss · categorical cross-entropy',
      lead: 'The loss turns "how wrong is the network" into one number. It only looks at the probability given to the true class, and it punishes confident mistakes very hard.',
      visual: 'logloss', refs: ['mlp/losses/categorical_crossentropy.py:CategoricalCrossentropy.__call__', 'mlp/losses/binary_crossentropy.py:BinaryCrossentropy.__call__'],
      frags: [
        { t: 'formula', id: 'cce', label: `example #${ex.index}, true class ${ex.label} → Y = [${bk.Y.join(', ')}]`, gen: `${v('L')} = − ${sum('k', '')} ${v('Y', 'k')} log ${v('P', 'k')}`,
          sub: (n) => `−( ${n(bk.Y[0], 0)} · log ${n(d.loss.p[0])} + ${n(bk.Y[1], 0)} · log ${n(d.loss.p[1])} )`, res: fmt(d.loss.cce),
          code: code('mlp/losses/categorical_crossentropy.py:CategoricalCrossentropy.__call__', 'np.clip(P', 'np.sum(Y * np.log(P), axis=1)') },
        { t: 'formula', id: 'bce1', label: 'the subject\'s binary cross-entropy gives the same value', gen: `${v('E')} = −[ ${v('y')} log ${v('p')} + (1 − ${v('y')}) log(1 − ${v('p')}) ]`,
          sub: (n) => `−[ ${n(d.loss.y, 0)} · log ${n(d.loss.p_m)} + ${n(1 - d.loss.y, 0)} · log ${n(1 - d.loss.p_m)} ]`, res: fmt(d.loss.bce), note: 'p = P(M), y = 1 for malignant',
          code: code('mlp/losses/binary_crossentropy.py:BinaryCrossentropy.__call__', 'y * np.log(p) + (1 - y) * np.log(1 - p)') },
        { t: 'formula', id: 'lossMean', label: 'over a mini-batch: the average', gen: `${v('L')} = −${frac('1', v('m'))} ${sum('i', '')} ${sum('k', '')} ${v('Y', 'ik')} log ${v('P', 'ik')}`, sub: (n) => `m = ${n(c.batch_size, 0)} examples`, res: 'training = making this number small',
          code: code('mlp/losses/categorical_crossentropy.py:CategoricalCrossentropy.__call__', 'np.mean') },
      ] },

    { ch: 6, title: 'Backpropagation · the error at the output',
      lead: 'To improve, every weight must know how the loss changes when it moves: ∂L/∂w. Backpropagation computes all of them in one backward pass, starting from the output.',
      visual: 'backflow', refs: ['mlp/network.py:MLP.backward'],
      frags: [
        { t: 'formula', id: 'dOut', label: 'softmax + cross-entropy: the derivative collapses', gen: `${v('δ', 'out')} = ${frac('∂L', `∂${v('Z')}`)} = ${v('P')} − ${v('Y')}`,
          sub: (n) => `[${n(bk.P[0])} − ${n(bk.Y[0], 0)}, &nbsp; ${n(bk.P[1])} − ${n(bk.Y[1], 0)}]`, res: `[${fmt(bk.dZ[0])}, ${fmt(bk.dZ[1])}]`,
          note: `positive → the score was too high, negative → too low: the M score must go ${bk.dZ[1] < 0 ? 'up' : 'down'}`, code: code('mlp/network.py:MLP.backward', 'dZ = (self.layers[-1].A - Y) / m') },
        { t: 'formula', id: 'dAvg', label: 'for a mini-batch', gen: `${v('δ', 'out')} = ${frac(`${v('P')} − ${v('Y')}`, v('m'))}`, sub: (n) => `m = ${n(c.batch_size, 0)} while training (1 for this single example)`, res: 'the gradient is an average',
          code: code('mlp/network.py:MLP.backward', 'm = Y.shape[0]', 'dZ = (self.layers[-1].A - Y) / m') },
      ] },

    { ch: 6, title: 'Backpropagation · gradient of one weight',
      lead: `Weight w<sub>${bk.k},M</sub> connects neuron ${bk.k} of the last hidden layer to the M output. Its gradient is "how active was the input" × "how wrong was the output".`,
      visual: 'backflow', refs: ['mlp/layers/dense_layer.py:DenseLayer.backward'],
      frags: [
        { t: 'formula', id: 'dW1', label: 'chain rule for one weight', gen: `${frac('∂L', `∂${v('w', `${bk.k},M`)}`)} = ${frac(`∂${v('z', 'M')}`, `∂${v('w', `${bk.k},M`)}`)} · ${frac('∂L', `∂${v('z', 'M')}`)} = ${v('a', bk.k)} · ${v('δ', 'M')}`,
          sub: (n) => `${n(bk.a_k)} × ${n(bk.dZ[1])}`, res: fmt(bk.dW_k1), code: code('mlp/layers/dense_layer.py:DenseLayer.backward', 'dW = self.A_prev.T @ dZ') },
        { t: 'formula', id: 'dWall', label: 'whole layer at once', gen: `${v('dW')} = ${v('A', 'prev')}<sup>T</sup> · ${v('δ')}, &nbsp; ${v('db')} = ${sum('batch', '')} ${v('δ')}`, sub: (n) => `(${n(LO.n_in, 0)} × 1) · (1 × 2) → ${n(LO.n_in, 0)} × 2`, res: 'same shape as W',
          code: code('mlp/layers/dense_layer.py:DenseLayer.backward', 'dW = self.A_prev.T @ dZ', 'db = dZ.sum(axis=0, keepdims=True)') },
      ] },

    { ch: 6, title: 'Backpropagation · into the hidden layer',
      lead: `Hidden neuron ${bk.k} did not see the label. Its error is the output errors sent back through its outgoing weights, times the slope of its activation.`,
      visual: 'backflow', refs: ['mlp/layers/dense_layer.py:DenseLayer.backward', `${actRef}:${actClass}.derivative`, 'mlp/network.py:MLP.backward'],
      frags: [
        { t: 'formula', id: 'dA', label: 'error sent back through the weights', gen: `${v('dA', bk.k)} = ${sum('j', '')} ${v('δ', 'j')} ${v('w', `${bk.k},j`)}`,
          sub: (n) => `${n(bk.dZ[0])} × ${n(bk.w_k[0])} + ${n(bk.dZ[1])} × ${n(bk.w_k[1])}`, res: fmt(bk.dA_k), code: code('mlp/layers/dense_layer.py:DenseLayer.backward', 'dA_prev = dZ @ self.W.T') },
        { t: 'formula', id: 'deriv', label: `slope of ${F.activation} at z = ${fmt(bk.z_k)}`, gen: derivFormula.gen, sub: derivFormula.sub, res: fmt(bk.deriv),
          code: code(`${actRef}:${actClass}.derivative`, 's = self(z)', 'return') },
        { t: 'formula', id: 'dZk', label: 'error of the hidden neuron', gen: `${v('δ', bk.k)} = ${v('dA', bk.k)} · f′(${v('z', bk.k)})`, sub: (n) => `${n(bk.dA_k)} × ${n(bk.deriv)}`, res: fmt(bk.dZ_k),
          note: 'then the same rule repeats, layer after layer, down to the input', code: code('mlp/network.py:MLP.backward', 'for i in range(len(self.layers) - 1, -1, -1)', 'dZ = dA_prev * prev.activation.derivative(prev.Z)') },
      ] },

    { ch: 7, title: 'Gradient descent · one step',
      lead: 'The gradient points towards a bigger loss, so every weight takes a small step in the opposite direction. The learning rate η sets the size of the step.',
      visual: 'descent', refs: ['mlp/optimizers/sgd.py:SGD.step', 'mlp/network.py:MLP.step'],
      frags: [
        { t: 'formula', id: 'wStep', label: `update of w<sub>${g.k},M</sub>`, gen: `${v('w')} ← ${v('w')} − η · ${frac('∂L', `∂${v('w')}`)}`, sub: (n) => `${n(g.w)} − ${n(g.lr)} × ${n(g.grad)}`, res: fmt(g.w_new),
          code: code('mlp/optimizers/sgd.py:SGD.step', 'layer.W -= learning_rate * grad_w') },
        { t: 'formula', id: 'bStep', label: 'biases follow the same rule', gen: `${v('b')} ← ${v('b')} − η · ${frac('∂L', `∂${v('b')}`)}`, sub: (n) => `η = ${n(g.lr)}, &nbsp; ∂L/∂b = Σ δ`, res: 'every weight and bias of every layer',
          code: code('mlp/optimizers/sgd.py:SGD.step', 'for layer, grad_w, grad_b in zip', 'layer.b -= learning_rate * grad_b') },
        { t: 'formula', id: 'lossDrop', label: 'one step on this example: the loss drops', gen: `${v('L')}<sub>before</sub> → ${v('L')}<sub>after</sub>`, sub: (n) => `${n(g.loss_before)} → ${n(g.loss_after)}`, res: `${(100 * (g.loss_before - g.loss_after) / g.loss_before).toFixed(1)}% smaller`,
          note: 'η too large: the steps overshoot · η too small: training takes forever', code: code('mlp/network.py:MLP.step', 'self.optimizer.step(self.layers, dW, db, learning_rate)') },
      ] },

    { ch: 8, title: 'The training loop · mini-batches and epochs',
      lead: 'One step on one example is noisy; one step on the whole set is slow. Mini-batch gradient descent averages the gradient over a few examples and updates after each batch.',
      visual: 'batches', refs: ['mlp/training/trainer.py:Trainer.fit'],
      frags: [
        { t: 'formula', id: 'shuffle', label: 'every epoch starts with a shuffle', gen: `order = permutation(${v('n', 'train')})`, sub: (n) => `permutation(${n(t.rows, 0)})`, res: 'different batches every epoch',
          code: code('mlp/training/trainer.py:Trainer.fit', 'order = rng.permutation(len(Xn_train))') },
        { t: 'formula', id: 'perEpoch', label: 'batches per epoch', gen: `⌈ ${frac(v('n', 'train'), 'batch size')} ⌉`, sub: (n) => `⌈ ${frac(n(t.rows, 0), n(t.batch, 0))} ⌉`, res: `${t.per_epoch}`,
          code: code('mlp/training/trainer.py:Trainer.fit', 'for start in range(0, len(order), self.batch_size)', 'batch = order[start:start + self.batch_size]') },
        { t: 'formula', id: 'updates', label: 'for each batch: forward → backward → step', gen: 'updates = batches × epochs', sub: (n) => `${n(t.per_epoch, 0)} × ${n(t.epochs, 0)}`, res: t.updates.toLocaleString('en'),
          code: code('mlp/training/trainer.py:Trainer.fit', 'for epoch in range', 'self.model.forward(Xn_train[batch])', 'dW, db = self.model.backward', 'self.model.step(dW, db') },
      ] },

    { ch: 8, title: 'Learning curves',
      lead: 'After every epoch the loss is measured on both sets. Training loss going down means the network learns; validation loss going down too means it generalises.',
      visual: 'curves', refs: ['mlp/training/trainer.py:Trainer.fit', 'mlp/training/history.py:History.add', 'mlp/training/learning_curves.py:LearningCurves.save'],
      frags: [
        { t: 'formula', id: 'trainLoss', label: 'training loss after each epoch', gen: 'epoch 1 → last epoch', sub: (n) => `${n(t.loss[0])} → ${n(t.loss[t.loss.length - 1])}`, res: `× ${(t.loss[0] / t.loss[t.loss.length - 1]).toFixed(1)} smaller`,
          code: code('mlp/training/trainer.py:Trainer.fit', 'loss, acc, train_m = self.evaluate(X_train, Y_train)', 'self.history.add') },
        { t: 'formula', id: 'valLoss', label: 'validation loss after each epoch', gen: 'epoch 1 → last epoch', sub: (n) => `${n(t.val_loss[0])} → ${n(t.val_loss[t.val_loss.length - 1])}`, res: `best ${fmt(t.best_val_loss)} at epoch ${t.best_epoch}`,
          note: 'overfitting = training loss keeps falling while validation loss rises', code: code('mlp/training/trainer.py:Trainer.fit', 'val_loss, val_acc, valid_m = self.evaluate(X_valid, Y_valid)', 'print(f\'epoch') },
      ] },

    { ch: 8, title: 'Bonus · Adam and early stopping',
      lead: 'Adam keeps a running average of each weight\'s gradient (m) and of its square (v), so every weight gets its own step size. Early stopping keeps the weights of the best validation epoch.',
      visual: 'adam', refs: ['mlp/optimizers/adam.py:Adam.step', 'mlp/training/early_stopping.py:EarlyStopping.update'],
      frags: [
        { t: 'formula', id: 'adamM', label: 'first moment (t = 1)', gen: `${v('m')} ← β<sub>1</sub>${v('m')} + (1 − β<sub>1</sub>) ${v('g')}`, sub: (n) => `${n(0.9, 1)} × 0 + ${n(0.1, 1)} × ${n(g.adam.g)}`, res: fmt(g.adam.m),
          code: code('mlp/optimizers/adam.py:Adam.step', 'self.mW[i] = b1 * self.mW[i]') },
        { t: 'formula', id: 'adamV', label: 'second moment', gen: `${v('v')} ← β<sub>2</sub>${v('v')} + (1 − β<sub>2</sub>) ${v('g')}<sup>2</sup>`, sub: (n) => `${n(0.999, 3)} × 0 + ${n(0.001, 3)} × ${n(g.adam.g)}<sup>2</sup>`, res: fmt(g.adam.v),
          code: code('mlp/optimizers/adam.py:Adam.step', 'self.vW[i] = b2 * self.vW[i]') },
        { t: 'formula', id: 'adamStep', label: 'bias correction and step', gen: `Δ${v('w')} = η · ${frac(`${v('m')} / (1 − β<sub>1</sub><sup>t</sup>)`, `${sqrt(`${v('v')} / (1 − β<sub>2</sub><sup>t</sup>)`)} + ε`)}`, sub: (n) => `${n(g.adam.lr)} × ${frac(n(g.adam.m_hat), `${sqrt(n(g.adam.v_hat))}`)}`, res: fmt(g.adam.step),
          code: code('mlp/optimizers/adam.py:Adam.step', 'mW = self.mW[i] / (1.0 - b1 ** t)', 'vW = self.vW[i] / (1.0 - b2 ** t)', 'layer.W -= learning_rate * mW') },
        { t: 'formula', id: 'early', label: 'early stopping (--early_stopping P)', gen: 'stop if wait ≥ patience', sub: (n) => `patience = ${n(t.patience, 0)}${t.patience ? '' : ' (off by default)'}`, res: `best epoch ${t.best_epoch} · val_loss ${fmt(t.best_val_loss)}`,
          note: 'when it stops, the weights of the best epoch are restored', code: code('mlp/training/early_stopping.py:EarlyStopping.update', 'if val_loss < self.best', 'self.wait += 1', 'return bool(self.patience)') },
      ] },

    { ch: 9, title: 'Saving the model',
      lead: 'Everything needed to predict later is written to one file — nothing is hard-coded in the prediction program.',
      visual: 'save', refs: ['mlp/network.py:MLP.save', 'mlp/network.py:MLP.load'],
      frags: [
        { t: 'formula', id: 'save', label: 'what goes into the file', gen: `file = { topology, ${v('W', `1…${nL}`)}, ${v('b', `1…${nL}`)}, μ, σ }`, sub: (n) => `${n(d.save.arrays.length, 0)} arrays + topology (${d.save.topology.length} keys)`, res: 'saved_model.npz',
          note: d.save.arrays.filter((a) => a.name.startsWith('W')).map((a) => `${a.name} ${a.shape.join('×')}`).join(' · '),
          code: code('mlp/network.py:MLP.save', 'topology = {', "arrays[f'W{i}'] = layer.W", 'np.savez(path, **arrays)') },
        { t: 'formula', id: 'load', label: 'and back', gen: 'MLP.load(file)', sub: () => `layer_sizes = [${c.layer_sizes.join(', ')}], activation = ${c.activation}`, res: 'the same network, ready to predict',
          code: code('mlp/network.py:MLP.load', 'model = cls(topology', 'model.W =', 'model.mean =') },
      ] },

    { ch: 9, title: 'Prediction and binary cross-entropy',
      lead: `The prediction program loads the model and a dataset, predicts P(M) for every row and evaluates it with the binary cross-entropy of the subject. Here: the ${pr.rows} validation examples.`,
      visual: 'confusion', refs: ['app/prediction/predictor.py:Predictor.run', 'mlp/losses/binary_crossentropy.py:BinaryCrossentropy.__call__', 'mlp/metrics.py:Metrics.__init__'],
      frags: [
        { t: 'formula', id: 'bceTerms', label: 'binary cross-entropy, term by term', gen: `${v('E')} = −${frac('1', v('N'))} ${sum('n=1', 'N')} [ ${v('y', 'n')} log ${v('p', 'n')} + (1 − ${v('y', 'n')}) log(1 − ${v('p', 'n')}) ]`,
          sub: (n) => pr.terms.map((tm) => `${tm.y ? `−log ${n(tm.p)}` : `−log(1 − ${n(tm.p)})`}`).join(' &nbsp;·&nbsp; ') + ' &nbsp;…', res: pr.terms.map((tm) => fmt(tm.term)).join(', ') + ' …',
          note: 'a sure benign, a sure malignant, and the worst prediction', code: code('app/prediction/predictor.py:Predictor.run', 'proba = self.model.predict_proba', 'p_malignant = proba[:, 1]', 'bce = self.loss(y, p_malignant)') },
        { t: 'formula', id: 'bceMean', label: `average over the ${pr.rows} examples`, gen: `${v('E')} = ${frac(`${sum('', '')} terms`, v('N'))}`, sub: (n) => frac(n(pr.sum_terms), n(pr.rows, 0)), res: fmt(pr.bce),
          note: `evaluation scale: ${pr.grade}/5 (below 0.08 → 5, 0.08–0.13 → 4)`, code: code('mlp/losses/binary_crossentropy.py:BinaryCrossentropy.__call__', 'np.clip(p', 'return float(-np.mean') },
        { t: 'formula', id: 'metrics', label: 'precision and recall', gen: `${frac('TP', 'TP + FP')}, &nbsp; ${frac('TP', 'TP + FN')}`, sub: (n) => `${frac(n(m.tp, 0), `${n(m.tp, 0)} + ${n(m.fp, 0)}`)}, &nbsp; ${frac(n(m.tp, 0), `${n(m.tp, 0)} + ${n(m.fn, 0)}`)}`,
          res: `${fmt(m.precision, 3)}, ${fmt(m.recall, 3)}`, note: `F1 ${fmt(m.f1, 3)} · accuracy ${pct(pr.accuracy)}`, code: code('mlp/metrics.py:Metrics.__init__', 'tp = int', 'precision = tp', 'recall = tp', 'f1 = 2') },
      ] },

    { ch: 9, title: 'One training step, end to end',
      lead: `Everything together. This loop runs once per mini-batch — here ${t.updates.toLocaleString('en')} times — and that is the whole learning algorithm. Result on unseen data: binary cross-entropy <b>${fmt(pr.bce)}</b>, accuracy <b>${pct(pr.accuracy)}</b>.`,
      visual: 'pipeline', refs: ['mlp/training/trainer.py:Trainer.fit', 'mlp/network.py:MLP.forward', 'mlp/network.py:MLP.backward', 'mlp/optimizers/sgd.py:SGD.step'],
      frags: [
        { t: 'formula', id: 'pFwd', label: '1 · feedforward', gen: `Z = A·W + b, &nbsp; A = f(Z), &nbsp; P = softmax(Z)`, sub: () => `${c.layer_sizes.join(' → ')}`, res: 'P', code: code('mlp/training/trainer.py:Trainer.fit', 'self.model.forward(Xn_train[batch])') },
        { t: 'formula', id: 'pLoss', label: '2 · loss', gen: `L = −${frac('1', 'm')} Σ Y log P`, sub: (n) => `m = ${n(c.batch_size, 0)}`, res: 'one number', code: code('mlp/losses/categorical_crossentropy.py:CategoricalCrossentropy.__call__', 'np.sum(Y * np.log(P), axis=1)') },
        { t: 'formula', id: 'pBack', label: '3 · backpropagation', gen: `δ = P − Y, &nbsp; dW = A<sup>T</sup>·δ, &nbsp; δ<sub>prev</sub> = (δ·W<sup>T</sup>) ⊙ f′(Z)`, sub: () => 'output → hidden → input', res: 'every ∂L/∂W', code: code('mlp/training/trainer.py:Trainer.fit', 'dW, db = self.model.backward(Y_train[batch])') },
        { t: 'formula', id: 'pStep', label: '4 · gradient descent', gen: 'W ← W − η·dW, &nbsp; b ← b − η·db', sub: (n) => `η = ${n(c.learning_rate)}`, res: 'a slightly better network', code: code('mlp/training/trainer.py:Trainer.fit', 'self.model.step(dW, db, self.learning_rate)') },
      ] },
  ];
}

/* ---------- fragments ---------- */

function renderFrag(f) {
  const div = document.createElement('div');
  div.className = 'frag';
  if (f.t === 'text') div.innerHTML = `<p class="text">${f.html}</p>`;
  else if (f.t === 'callout') div.innerHTML = `<div class="callout">${f.html}</div>`;
  else if (f.t === 'bullets') div.innerHTML = `<ul class="bullets">${f.items.map((it, i) => `<li style="--i:${i}">${it}</li>`).join('')}</ul>`;
  else if (f.t === 'chips') div.innerHTML = `<div class="chips">${f.items.map((it, i) => `<span class="chip" style="--i:${i}">${it}</span>`).join('')}</div>`;
  else if (f.t === 'formula') {
    const link = f.code ? `<span class="f-link" title="hover: highlight the code · click: replay">⟷ ${f.code.ref.split('/').pop().replace(':', ' · ')}</span>` : '';
    div.innerHTML = `<div class="formula"><div class="f-label">${f.label}${link}</div><div class="f-gen">${f.gen}</div>
      <div class="f-sub">= ${subst(f.sub)}</div><div class="f-res">= <span class="val">${f.res}</span></div>
      ${f.note ? `<div class="f-note">${f.note}</div>` : ''}</div>`;
    if (f.code) div.classList.add('linked');
  }
  return div;
}

function play(div, f) {
  div.classList.add('on');
  if (f.t !== 'formula') return 900;
  const card = div.querySelector('.formula');
  const nums = card.querySelectorAll('.n').length;
  if (INSTANT) { card.classList.add('subst', 'result'); return 0; }
  const t1 = 850, t2 = t1 + 500 + nums * 130;
  setTimeout(() => card.classList.add('subst'), t1);
  setTimeout(() => card.classList.add('result'), t2);
  return t2 + 900;
}

/* ---------- code card ---------- */

const codeCache = {};
const KW = new Set(['def', 'class', 'return', 'if', 'else', 'elif', 'for', 'in', 'while', 'import', 'from', 'as', 'not', 'and', 'or',
  'None', 'True', 'False', 'raise', 'try', 'except', 'with', 'lambda', 'yield', 'break', 'continue', 'pass', 'is', 'global']);

function esc(s) { return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }

function highlight(line) {
  const re = /(#.*$)|('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)|(\b[A-Za-z_]\w*\b)/g;
  let out = '', last = 0, m, prev = '';
  while ((m = re.exec(line))) {
    out += esc(line.slice(last, m.index));
    const [tok] = m;
    if (m[1]) out += `<span class="tok-c">${esc(tok)}</span>`;
    else if (m[2]) out += `<span class="tok-s">${esc(tok)}</span>`;
    else if (m[3]) out += `<span class="tok-n">${tok}</span>`;
    else if (KW.has(tok)) out += `<span class="tok-k">${tok}</span>`;
    else if (tok === 'self') out += `<span class="tok-self">${tok}</span>`;
    else if (prev === 'def' || prev === 'class') out += `<span class="tok-f">${tok}</span>`;
    else out += tok;
    if (m[4]) prev = tok;
    last = m.index + tok.length;
  }
  return out + esc(line.slice(last));
}

async function fetchCode(ref) {
  if (!codeCache[ref]) {
    const r = await fetch(`/api/code?ref=${encodeURIComponent(ref)}`);
    codeCache[ref] = await r.json();
  }
  return codeCache[ref];
}

const refLabel = (r) => { const [p, q] = r.split(':'); return q || p.split('/').pop(); };

function refButton(card, ref) {
  let b = [...card.querySelectorAll('.ref')].find((x) => x.dataset.ref === ref);
  if (!b) {
    b = document.createElement('button');
    b.className = 'ref';
    b.dataset.ref = ref;
    b.title = ref;
    b.textContent = refLabel(ref);
    b.addEventListener('click', () => showCode(card, ref));
    card.querySelector('.code-head').appendChild(b);
  }
  return b;
}

async function showCode(card, ref, pats = []) {
  const token = (card.dataset.token = String(Math.random()));
  refButton(card, ref);
  card.querySelectorAll('.ref').forEach((b) => b.classList.toggle('on', b.dataset.ref === ref));
  const body = card.querySelector('.code-body');
  const c = await fetchCode(ref);
  if (card.dataset.token !== token) return;
  if (c.error) { body.innerHTML = `<p class="text" style="padding:12px">${esc(c.error)}</p>`; return; }
  const inFn = (n) => n >= c.start && n <= c.end;
  const hit = (l, n) => inFn(n) && pats.some((p) => l.includes(p));
  body.innerHTML = `<div class="code-path"><span>${c.path}:${c.start}–${c.end}</span>
    <a href="code.html?ref=${encodeURIComponent(ref)}" target="_blank">open the module ↗</a></div>
    <pre class="code">${c.lines.map((l, i) => `<span class="ln${inFn(i + 1) ? ' fn' : ' out'}${hit(l, i + 1) ? ' hl' : ''}"><i>${i + 1}</i>${highlight(l)}</span>`).join('')}</pre>`;
  const pre = body.querySelector('pre');
  const anchor = pre.querySelector('.hl') || pre.querySelector('.fn');
  if (anchor) pre.scrollTop = Math.max(0, anchor.offsetTop - pre.clientHeight / 3);
}

function codeCard(refs) {
  const card = document.createElement('div');
  card.className = 'card code-card frag';
  card.innerHTML = '<div class="code-head"><h3>In the code</h3></div><div class="code-body"></div>';
  refs.forEach((r) => refButton(card, r));
  showCode(card, refs[0]);
  return card;
}

/* ---------- player ---------- */

const hooks = () => window.TOUR_HOOKS || {};
const state = { data: null, slides: [], i: 0, step: 0, frags: [], playing: false, timer: null, card: null, active: null };

function chapters() {
  const nav = $('chapters');
  nav.innerHTML = CH.map((c, i) => `<button data-ch="${i}">${c}</button>`).join('');
  nav.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    const idx = state.slides.findIndex((s) => s.ch === +b.dataset.ch);
    if (idx >= 0) go(idx);
  }));
}

function updateChrome() {
  const s = state.slides[state.i];
  $('chapters').querySelectorAll('button').forEach((b) => {
    const ch = +b.dataset.ch;
    b.classList.toggle('on', ch === s.ch);
    b.classList.toggle('past', ch < s.ch);
  });
  const total = state.slides.length;
  const within = state.frags.length ? state.step / state.frags.length : 1;
  $('progress').style.width = `${(100 * (state.i + within)) / total}%`;
  $('count').textContent = `${state.i + 1} / ${total}`;
  history.replaceState(null, '', `#${state.i + 1}`);
}

function go(i, revealAll = INSTANT) {
  clearTimeout(state.timer);
  state.i = Math.max(0, Math.min(state.slides.length - 1, i));
  state.step = 0;
  const s = state.slides[state.i];
  const stage = $('stage');
  stage.innerHTML = '';
  stage.scrollTop = 0;
  const slide = document.createElement('section');
  slide.className = 'slide enter';
  slide.innerHTML = `<div class="story"><div><div class="kicker">${CH[s.ch]} · step ${state.i + 1}</div><h1>${s.title}</h1><p class="lead">${s.lead}</p></div></div><div class="side"></div>`;
  stage.appendChild(slide);
  const story = slide.querySelector('.story'), side = slide.querySelector('.side');
  if (!hooks().noVisual) {
    const vis = document.createElement('div');
    vis.className = 'card visual';
    side.appendChild(vis);
    V[s.visual](vis, state.data);
  }
  const card = codeCard(s.refs);
  const dock = hooks().codeDock ? hooks().codeDock() : null;
  if (dock) { dock.innerHTML = ''; dock.appendChild(card); } else side.appendChild(card);
  card.classList.add('on');
  state.card = card;
  state.active = null;
  state.frags = s.frags.map((f, k) => {
    const div = renderFrag(f);
    story.appendChild(div);
    if (f.code) {
      div.addEventListener('mouseenter', () => { div.classList.add('hover'); showCode(card, f.code.ref, f.code.pats); });
      div.addEventListener('mouseleave', () => {
        div.classList.remove('hover');
        if (state.active) showCode(card, state.active.ref, state.active.pats);
      });
      div.addEventListener('click', () => {
        if (!div.classList.contains('on')) return;
        if (hooks().step) hooks().step(state.i, k, f, true);
      });
    }
    return { div, f };
  });
  if (hooks().slide) hooks().slide(state.i, s, state.data);
  if (revealAll) while (state.step < state.frags.length) next(true);
  updateChrome();
  if (state.playing) schedule(1400);
}

function next(silent) {
  if (state.step < state.frags.length) {
    const { div, f } = state.frags[state.step++];
    const wait = play(div, f);
    state.frags.forEach((x) => x.div.classList.toggle('current', x.div === div));
    if (f.code) { state.active = f.code; showCode(state.card, f.code.ref, f.code.pats); }
    if (hooks().step) hooks().step(state.i, state.step - 1, f);
    if (!silent) { div.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); updateChrome(); }
    return wait;
  }
  if (state.i < state.slides.length - 1) { go(state.i + 1); return 1400; }
  setPlaying(false);
  return 0;
}

function schedule(ms) {
  clearTimeout(state.timer);
  state.timer = setTimeout(() => {
    if (!state.playing) return;
    const wait = next();
    schedule(Math.max(wait, 900) + 1100);
  }, ms);
}

function setPlaying(on) {
  state.playing = on;
  $('play').textContent = on ? '❚❚ Pause' : '▶ Play';
  if (on) schedule(300); else clearTimeout(state.timer);
}

async function init() {
  chapters();
  const q = params.get('index');
  const r = await fetch(`/api/tour${q ? `?index=${q}` : ''}`);
  const data = await r.json();
  if (data.error) { $('loading').textContent = data.error; return; }
  state.data = data;
  state.slides = buildSlides(data);
  if (hooks().load) await hooks().load(data);
  $('topo').textContent = `${data.config.layer_sizes.join(' → ')} · example #${data.example.index} (${data.example.label})`;
  $('loading').classList.add('off');
  if (INSTANT) document.body.classList.add('instant');
  $('prev').addEventListener('click', () => go(state.i - 1, true));
  $('next').addEventListener('click', () => next());
  $('play').addEventListener('click', () => setPlaying(!state.playing));
  $('full').addEventListener('click', () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'Enter') { e.preventDefault(); next(); }
    else if (e.key === 'ArrowLeft') go(state.i - 1, true);
    else if (e.key.toLowerCase() === 'p') setPlaying(!state.playing);
    else if (e.key.toLowerCase() === 'f') $('full').click();
    else if (e.key === 'Home') go(0);
  });
  const start = +(params.get('slide') || location.hash.slice(1) || 1) - 1;
  go(start);
  if (params.has('autoplay')) setPlaying(true);
  document.body.dataset.ready = '1';
}

init();
