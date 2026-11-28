const $ = (id) => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg';
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const C = { b: css('--b'), m: css('--m'), train: css('--train'), valid: css('--valid'), neg: css('--neg'), pos: css('--pos'), accent: css('--accent') };
const LAYER_COLORS = ['#3b5bdb', '#e8a317', '#2f9e8f', '#c2255c', '#7048e8', '#1098ad'];
const STEPS = ['Dataset', 'Split', 'Normalise', 'Network', 'Training', 'Feedforward', 'Backprop', 'Prediction'];
const state = { dataset: null, history: [], weights: null, layerSizes: null, walk: null, predict: null };

const fmt = (v, d = 4) => (Math.abs(v) >= 1000 ? v.toFixed(1) : Number(v).toFixed(d));

async function api(path) {
  const r = await fetch(path);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

function el(tag, attrs = {}, parent) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function text(parent, x, y, s, attrs = {}) {
  const t = el('text', { x, y, ...attrs }, parent);
  t.textContent = s;
  return t;
}

function diverging(v, scale) {
  const t = Math.max(-1, Math.min(1, v / (scale || 1)));
  const base = t < 0 ? [61, 123, 224] : [224, 80, 59];
  const a = Math.abs(t);
  const mix = (c) => Math.round(255 + (c - 255) * a);
  return `rgb(${mix(base[0])},${mix(base[1])},${mix(base[2])})`;
}

function niceMax(v) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

function frame(container, w, h, pad, yMin, yMax, xLabel, yLabel) {
  container.innerHTML = '';
  const svg = el('svg', { viewBox: `0 0 ${w} ${h}`, width: w }, container);
  const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
  const y = (v) => pad.t + ih - ((v - yMin) / (yMax - yMin || 1)) * ih;
  for (let i = 0; i <= 4; i++) {
    const v = yMin + ((yMax - yMin) * i) / 4;
    el('line', { x1: pad.l, x2: pad.l + iw, y1: y(v), y2: y(v), class: 'grid' }, svg);
    text(svg, pad.l - 6, y(v) + 4, Math.abs(v) < 10 ? v.toFixed(2) : Math.round(v), { 'text-anchor': 'end' });
  }
  el('line', { x1: pad.l, x2: pad.l + iw, y1: pad.t + ih, y2: pad.t + ih, class: 'axis' }, svg);
  if (xLabel) text(svg, pad.l + iw / 2, h - 4, xLabel, { 'text-anchor': 'middle' });
  if (yLabel) text(svg, 12, pad.t + ih / 2, yLabel, { transform: `rotate(-90 12 ${pad.t + ih / 2})`, 'text-anchor': 'middle' });
  return { svg, iw, ih, y };
}

function legend(container, items) {
  const div = document.createElement('div');
  div.className = 'legend';
  div.innerHTML = items.map(([name, color, dash]) =>
    `<span><i style="background:${color};${dash ? 'opacity:.6' : ''}"></i>${name}</span>`).join('');
  container.appendChild(div);
}

function lineChart(container, series, opts = {}) {
  const w = opts.width || 540, h = opts.height || 260, pad = { l: 46, r: 12, t: 12, b: 34 };
  const n = Math.max(1, ...series.map((s) => s.values.length));
  const all = series.flatMap((s) => s.values).filter(Number.isFinite);
  const yMin = opts.yMin ?? Math.min(0, ...all);
  const yMax = opts.yMax ?? niceMax(Math.max(...all, 0.01));
  const { svg, iw, y } = frame(container, w, h, pad, yMin, yMax, opts.xLabel || 'epoch', opts.yLabel);
  const x = (i) => pad.l + (n <= 1 ? 0 : (i / (n - 1)) * iw);
  for (const tick of [0, Math.floor((n - 1) / 2), n - 1]) text(svg, x(tick), h - 18, tick + 1, { 'text-anchor': 'middle' });
  for (const s of series) {
    if (!s.values.length) continue;
    const d = s.values.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join('');
    el('path', { d, fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-dasharray': s.dash ? '5 4' : '' }, svg);
  }
  if (opts.marker) {
    const xm = x(opts.marker.index);
    el('line', { x1: xm, x2: xm, y1: pad.t, y2: h - pad.b, stroke: '#888', 'stroke-dasharray': '2 3' }, svg);
    text(svg, xm + 4, pad.t + 12, opts.marker.label);
  }
  legend(container, series.map((s) => [s.name, s.color, s.dash]));
}

function histogram(container, edges, series, opts = {}) {
  const w = opts.width || 540, h = opts.height || 230, pad = { l: 40, r: 10, t: 12, b: 34 };
  const bins = edges.length - 1;
  const yMax = niceMax(Math.max(...series.flatMap((s) => s.counts), 1));
  const { svg, iw, y } = frame(container, w, h, pad, 0, yMax, opts.xLabel, opts.yLabel || 'count');
  const bw = iw / bins;
  series.forEach((s, k) => {
    s.counts.forEach((c, i) => {
      const sub = bw / series.length;
      el('rect', { x: pad.l + i * bw + k * sub + 0.5, y: y(c), width: Math.max(sub - 1, 1), height: y(0) - y(c),
        fill: s.color, opacity: 0.85 }, svg);
    });
  });
  for (const i of [0, Math.floor(bins / 2), bins]) text(svg, pad.l + i * bw, h - 18, fmt(edges[i], 2), { 'text-anchor': 'middle' });
  legend(container, series.map((s) => [s.name, s.color]));
}

function hbars(container, rows, opts = {}) {
  const w = opts.width || 540, rowH = opts.rowH || 15, pad = { l: opts.labelW || 170, r: 50 };
  const h = rows.length * rowH + 10;
  container.innerHTML = '';
  const svg = el('svg', { viewBox: `0 0 ${w} ${h}`, width: w }, container);
  const max = opts.max || Math.max(...rows.map((r) => r.value), 1e-9);
  rows.forEach((r, i) => {
    const yy = 5 + i * rowH;
    text(svg, pad.l - 6, yy + rowH - 4, r.label, { 'text-anchor': 'end' });
    const bw = ((w - pad.l - pad.r) * r.value) / max;
    el('rect', { x: pad.l, y: yy + 2, width: Math.max(bw, 1), height: rowH - 4, rx: 2, fill: r.color || C.accent }, svg);
    text(svg, pad.l + bw + 4, yy + rowH - 4, fmt(r.value, opts.digits ?? 3));
  });
}

function groupedBars(container, groups, seriesNames, colors, opts = {}) {
  const w = opts.width || 540, h = opts.height || 240, pad = { l: 40, r: 10, t: 12, b: 34 };
  const yMax = niceMax(Math.max(...groups.flatMap((g) => g.values), 1));
  const { svg, iw, y } = frame(container, w, h, pad, 0, yMax, '', opts.yLabel);
  const gw = iw / groups.length;
  groups.forEach((g, i) => {
    const bw = (gw * 0.7) / g.values.length;
    g.values.forEach((v, k) => {
      const x = pad.l + i * gw + gw * 0.15 + k * bw;
      el('rect', { x, y: y(v), width: bw - 2, height: y(0) - y(v), fill: colors[k], rx: 2 }, svg);
      text(svg, x + (bw - 2) / 2, y(v) - 4, opts.digits ? v.toFixed(opts.digits) : v, { 'text-anchor': 'middle' });
    });
    text(svg, pad.l + i * gw + gw / 2, h - 16, g.label, { 'text-anchor': 'middle', class: 'title' });
  });
  legend(container, seriesNames.map((n, k) => [n, colors[k]]));
}

function cells(values, scale) {
  const max = scale || Math.max(...values.map(Math.abs), 1e-9);
  return `<div class="cells">${values.map((v, i) =>
    `<span title="#${i}: ${fmt(v)}" style="background:${diverging(v, max)}"></span>`).join('')}</div>`;
}

function markDone(i) {
  const link = $('nav').children[i];
  if (link) link.classList.add('done');
}

/* ---------- step 1: dataset ---------- */

async function loadDataset() {
  const d = await api('/api/dataset');
  state.dataset = d;
  $('ds-stats').innerHTML = [
    [d.rows, 'examples (rows)'], [d.columns, 'columns: id, diagnosis, 30 features'],
    [`${d.counts.B} / ${d.counts.M}`, 'benign / malignant'], [d.missing, 'missing values'],
  ].map(([v, k]) => `<div class="stat"><div class="v">${v}</div><div class="k">${k}</div></div>`).join('');

  const head = d.head;
  $('ds-head').innerHTML = `<table><tr>${['id', 'diagnosis', ...head.columns.slice(2)].map((c) => `<th>${c}</th>`).join('')}</tr>${
    head.rows.map((r) => `<tr>${r.map((v, i) => `<td>${i === 1 ? `<span class="tag ${v.toLowerCase()}">${v}</span>` : v}</td>`).join('')}</tr>`).join('')}</table>`;

  groupedBars($('ds-balance'), [{ label: 'whole dataset', values: [d.counts.B, d.counts.M] }], ['B (benign)', 'M (malignant)'], [C.b, C.m], { width: 420 });

  const sorted = [...d.features].sort((a, b) => Math.abs(b.corr) - Math.abs(a.corr));
  hbars($('ds-corr'), sorted.map((f) => ({ label: f.name, value: Math.abs(f.corr), color: f.corr > 0 ? C.m : C.b })), { max: 1, rowH: 13, width: 520 });

  for (const id of ['ds-feature', 'nm-feature']) {
    $(id).innerHTML = d.features.map((f, i) => `<option value="${i}">${f.name}</option>`).join('');
    $(id).value = String(d.features.indexOf(sorted[0]));
  }
  drawFeature();
  markDone(0);
}

function drawFeature() {
  const f = state.dataset.features[+$('ds-feature').value];
  histogram($('ds-hist'), f.edges, [{ name: 'B (benign)', counts: f.hist_B, color: C.b }, { name: 'M (malignant)', counts: f.hist_M, color: C.m }],
    { xLabel: f.name, width: 1100, height: 240 });
  $('ds-hist-note').textContent = `${f.name}: range ${fmt(f.min, 3)} … ${fmt(f.max, 3)}, mean ${fmt(f.mean, 3)}. ` +
    `Mean for B = ${fmt(f.mean_B, 3)}, for M = ${fmt(f.mean_M, 3)}. Correlation with the label: ${f.corr.toFixed(3)}.`;
}

/* ---------- step 2: split ---------- */

async function runSplit() {
  const s = await api(`/api/split?ratio=${$('sp-ratio').value}&seed=${$('sp-seed').value}`);
  groupedBars($('sp-chart'), [
    { label: `training (${s.train.rows})`, values: [s.train.B, s.train.M] },
    { label: `validation (${s.valid.rows})`, values: [s.valid.B, s.valid.M] },
  ], ['B', 'M'], [C.b, C.m], { width: 480 });
  const pct = (p) => ((100 * p.M) / p.rows).toFixed(1);
  $('sp-text').innerHTML = `<h3>Result</h3>
    <p><b>${s.train.rows}</b> training examples (x_train shape: (${s.train.rows}, 30))<br>
    <b>${s.valid.rows}</b> validation examples (x_valid shape: (${s.valid.rows}, 30))</p>
    <p>Malignant share: ${pct(s.train)}% in training, ${pct(s.valid)}% in validation, which is the same ratio, thanks to stratification.</p>
    <p class="note">Same as <code>python3 app/split_data.py --valid_ratio ${s.ratio} --seed ${s.seed}</code>.
    Changing the split resets the trained model.</p>`;
  await drawNormalization();
  resetTrained();
  markDone(1);
}

/* ---------- step 3: normalisation ---------- */

async function drawNormalization() {
  const n = await api(`/api/normalize?feature=${$('nm-feature').value}`);
  const rows = n.names.map((name, i) => ({ name, before: n.scales_before[i], after: n.scales_after[i] }));
  const w = 1100, rowH = 14, h = rows.length * rowH + 30, mid = 560;
  const box = $('nm-scales');
  box.innerHTML = '';
  const svg = el('svg', { viewBox: `0 0 ${w} ${h}`, width: w }, box);
  const maxB = Math.max(...rows.map((r) => r.before));
  text(svg, 200, 14, 'std before (log scale)', { class: 'title' });
  text(svg, mid + 200, 14, 'std after normalisation', { class: 'title' });
  rows.forEach((r, i) => {
    const y = 24 + i * rowH;
    text(svg, 186, y + 10, r.name, { 'text-anchor': 'end' });
    const lb = (Math.log10(r.before) + 4) / (Math.log10(maxB) + 4);
    el('rect', { x: 190, y: y + 2, width: Math.max(300 * lb, 1), height: rowH - 4, fill: '#9aa5b8' }, svg);
    text(svg, 194 + 300 * lb, y + 10, fmt(r.before, 4));
    el('rect', { x: mid + 190, y: y + 2, width: 150 * r.after, height: rowH - 4, fill: C.accent }, svg);
    text(svg, mid + 194 + 150 * r.after, y + 10, r.after.toFixed(2));
  });
  histogram($('nm-raw'), n.raw.edges, [{ name: `raw ${n.feature}`, counts: n.raw.counts, color: '#9aa5b8' }], { xLabel: 'raw value' });
  histogram($('nm-norm'), n.norm.edges, [{ name: `normalised ${n.feature}`, counts: n.norm.counts, color: C.accent }], { xLabel: 'z-score' });
  $('nm-note').innerHTML = `Training-set statistics for <b>${n.feature}</b>: mean = ${fmt(n.mean)}, std = ${fmt(n.std)}. ` +
    `The shape of the distribution does not change, only its position and scale: it is now centred on 0 with std 1.`;
  markDone(2);
}

/* ---------- step 4: network ---------- */

function hiddenLayers() {
  return $('nn-layers').value.split(',').map((s) => parseInt(s, 10)).filter((n) => n > 0);
}

function drawNetwork() {
  const hidden = hiddenLayers();
  const sizes = state.layerSizes && !state.dirtyNet ? state.layerSizes : [30, ...hidden, 2];
  const box = $('nn-diagram');
  box.innerHTML = '';
  const w = 1100, h = 420, maxShown = 14;
  const svg = el('svg', { viewBox: `0 0 ${w} ${h}`, width: w }, box);
  const xs = sizes.map((_, i) => 90 + (i * (w - 180)) / (sizes.length - 1));
  const shown = sizes.map((n) => (n > maxShown ? [...Array(maxShown - 2).keys(), -1, n - 1] : [...Array(n).keys()]));
  const yOf = (layer, k) => {
    const list = shown[layer];
    const pos = list.indexOf(k);
    const step = Math.min(24, (h - 90) / list.length);
    return 40 + (h - 90) / 2 - ((list.length - 1) * step) / 2 + pos * step;
  };
  const weights = state.dirtyNet ? null : state.weights;
  for (let l = 0; l < sizes.length - 1; l++) {
    let scale = 1;
    if (weights) scale = Math.max(...weights[l].W.flat().map(Math.abs)) || 1;
    for (const i of shown[l]) for (const j of shown[l + 1]) {
      if (i < 0 || j < 0) continue;
      const wv = weights ? weights[l].W[i][j] : 0;
      el('line', { x1: xs[l], y1: yOf(l, i), x2: xs[l + 1], y2: yOf(l + 1, j),
        stroke: weights ? diverging(wv, scale) : '#d5dae2',
        'stroke-width': weights ? 0.3 + 2.2 * Math.abs(wv) / scale : 0.6, opacity: weights ? 0.75 : 0.8 }, svg);
    }
  }
  sizes.forEach((n, l) => {
    for (const k of shown[l]) {
      const y = yOf(l, k);
      if (k < 0) { text(svg, xs[l], y + 4, '⋮', { 'text-anchor': 'middle', class: 'title' }); continue; }
      const fill = l === 0 ? '#9aa5b8' : l === sizes.length - 1 ? (k === 0 ? C.b : C.m) : C.accent;
      el('circle', { cx: xs[l], cy: y, r: 7, fill, stroke: '#fff', 'stroke-width': 1.5 }, svg);
    }
    const label = l === 0 ? `input (${n} features)` : l === sizes.length - 1 ? 'output: softmax' : `hidden ${l} (${n})`;
    text(svg, xs[l], h - 30, label, { 'text-anchor': 'middle', class: 'title' });
    if (l === sizes.length - 1) {
      text(svg, xs[l] + 14, yOf(l, 0) + 4, 'P(B)');
      text(svg, xs[l] + 14, yOf(l, 1) + 4, 'P(M)');
    }
    if (l > 0) text(svg, (xs[l] + xs[l - 1]) / 2, h - 12, `W: (${sizes[l - 1]}, ${n})  b: ${n}`, { 'text-anchor': 'middle' });
  });
  const params = sizes.slice(1).reduce((acc, n, i) => acc + n * sizes[i] + n, 0);
  $('nn-note').innerHTML = `Topology <b>${sizes.join(' → ')}</b>, ${params.toLocaleString()} trainable parameters. ` +
    (weights ? 'Edges show the <b>trained</b> weights: red = positive, blue = negative, thicker = larger |w|.'
      : 'Edges are grey until the network is trained (step 5); then they show the learned weights.') +
    (sizes.some((n) => n > maxShown) ? ` Large layers are drawn with ${maxShown - 1} neurons and "⋮".` : '');
  markDone(3);
}

/* ---------- step 5: training ---------- */

function resetTrained() {
  state.history = [];
  state.weights = null;
  state.layerSizes = null;
  state.walk = null;
  state.dirtyNet = true;
  drawNetwork();
  for (const id of ['ff-body', 'bp-body', 'pr-body']) $(id).innerHTML = '<p class="muted">Train the network first (step 5).</p>';
}

function drawTraining(earlyMarker) {
  const h = state.history;
  const marker = earlyMarker ? { index: earlyMarker - 1, label: `best epoch ${earlyMarker}` } : null;
  lineChart($('tr-loss'), [
    { name: 'training loss', values: h.map((r) => r.loss), color: C.train },
    { name: 'validation loss', values: h.map((r) => r.val_loss), color: C.valid, dash: true },
  ], { marker });
  lineChart($('tr-acc'), [
    { name: 'training accuracy', values: h.map((r) => r.acc), color: C.train },
    { name: 'validation accuracy', values: h.map((r) => r.val_acc), color: C.valid },
  ], { yMax: 1, yMin: Math.min(0.5, ...h.map((r) => Math.min(r.acc, r.val_acc))), marker });
  const layers = h.length ? h[0].grad_norm.length : 0;
  lineChart($('tr-grad'), [...Array(layers).keys()].map((l) => ({
    name: l === layers - 1 ? `layer ${l + 1} (output)` : `layer ${l + 1}`,
    values: h.map((r) => r.grad_norm[l]), color: LAYER_COLORS[l % LAYER_COLORS.length],
  })), { yLabel: '‖dW‖' });
}

function train() {
  return new Promise((resolve) => {
    const params = new URLSearchParams({
      layers: hiddenLayers().join(','), activation: $('nn-act').value, weights_init: $('nn-init').value,
      optimizer: $('tr-opt').value, learning_rate: $('tr-lr').value, batch_size: $('tr-batch').value,
      epochs: $('tr-epochs').value, early_stopping: $('tr-early').value, seed: $('tr-seed').value,
    });
    if (hiddenLayers().length < 2) { alert('The network needs at least two hidden layers.'); return resolve(); }
    $('tr-run').disabled = true;
    state.history = [];
    const log = $('tr-log');
    const epochs = +$('tr-epochs').value;
    const width = String(epochs).length;
    let best = null;
    log.textContent = '';
    const src = new EventSource(`/api/train?${params}`);
    src.addEventListener('start', (e) => {
      const d = JSON.parse(e.data);
      state.layerSizes = d.layer_sizes;
      state.weights = d.weights;
      state.dirtyNet = false;
      log.textContent += `x_train shape : (${d.train_rows}, 30)\nnetwork       : ${d.layer_sizes.join(' -> ')}\n` +
        `${d.batches} mini-batches per epoch\n`;
      drawNetwork();
    });
    src.addEventListener('epoch', (e) => {
      const r = JSON.parse(e.data);
      state.history.push(r);
      if (r.weights) { state.weights = r.weights; drawNetwork(); }
      log.textContent += `epoch ${String(r.epoch).padStart(width, '0')}/${epochs} - loss: ${r.loss.toFixed(4)} - val_loss: ${r.val_loss.toFixed(4)}` +
        ` - acc: ${r.acc.toFixed(4)} - val_acc: ${r.val_acc.toFixed(4)}\n`;
      log.scrollTop = log.scrollHeight;
      $('tr-bar').style.width = `${(100 * r.epoch) / epochs}%`;
      drawTraining();
    });
    src.addEventListener('early_stop', (e) => {
      const d = JSON.parse(e.data);
      best = d.best_epoch;
      log.textContent += `> early stopping at epoch ${d.epoch}, restoring weights from epoch ${d.best_epoch} (val_loss ${d.best.toFixed(4)})\n`;
    });
    src.addEventListener('done', async (e) => {
      src.close();
      const d = JSON.parse(e.data);
      state.weights = d.weights;
      $('tr-bar').style.width = '100%';
      drawTraining(best);
      drawNetwork();
      describeFit();
      log.textContent += '> training finished\n';
      $('tr-run').disabled = false;
      markDone(4);
      await walkthrough(+$('ff-index').value || 0);
      await predict();
      resolve();
    });
    src.onerror = () => { src.close(); $('tr-run').disabled = false; resolve(); };
  });
}

function describeFit() {
  const h = state.history;
  if (!h.length) return;
  const last = h[h.length - 1];
  const minVal = Math.min(...h.map((r) => r.val_loss));
  const bestEpoch = h.findIndex((r) => r.val_loss === minVal) + 1;
  const gap = last.val_loss - last.loss;
  const rising = last.val_loss > minVal * 1.15;
  $('tr-overfit').innerHTML = `<b>Reading the curves.</b> Final training loss ${last.loss.toFixed(4)}, validation loss ${last.val_loss.toFixed(4)} ` +
    `(lowest ${minVal.toFixed(4)} at epoch ${bestEpoch}). ` +
    (rising ? 'The validation loss has started to climb while the training loss keeps falling: this is <b>overfitting</b>. The network is memorising the training set. Fewer epochs or early stopping would help.'
      : gap > 0.1 ? 'There is a noticeable gap between the two curves: watch for overfitting.'
        : 'Both curves went down together and stay close: the model generalises, no sign of overfitting.');
}

/* ---------- step 6 + 7: one example forward and backward ---------- */

async function walkthrough(index) {
  try { state.walk = await api(`/api/walkthrough?index=${index}`); } catch (e) { return; }
  const w = state.walk;
  $('ff-index').value = w.index;
  $('ff-index').max = w.valid_rows - 1;
  const pred = w.P[1] > w.P[0] ? 'M' : 'B';
  const correct = pred === w.label;

  let html = `<div class="card"><h3>Example #${w.index} (id ${w.id}): true diagnosis <span class="tag ${w.label.toLowerCase()}">${w.label}</span></h3>
    <div class="layer-row"><div class="name">Input x <small>30 raw features</small></div><div>${cells(w.raw.map((v, i) => w.norm[i]), 3)}
    <div class="calc">raw    ${w.raw.slice(0, 4).map((v) => fmt(v, 3).padStart(9)).join(' ')}  … (${w.names.slice(0, 4).join(', ')}, …)
normed ${w.norm.slice(0, 4).map((v) => fmt(v, 3).padStart(9)).join(' ')}  …   x' = (x − mean) / std</div></div></div>`;
  for (const L of w.layers) {
    const ex = L.example;
    const terms = ex.terms.map((t) => `${fmt(t.a, 3)}×${fmt(t.w, 3)}`).join(' + ');
    const act = L.index === w.layers.length - 1 ? 'softmax over the 2 outputs' : `${state.walk && $('nn-act').value}(z)`;
    html += `<div class="layer-row"><div class="name">Layer ${L.index + 1}<small>${L.kind}, ${L.A.length} neurons</small></div><div>
      <div class="muted" style="font-size:12px">Z (weighted sums)</div>${cells(L.Z)}
      <div class="muted" style="font-size:12px;margin-top:6px">A = f(Z) (outputs passed on)</div>${cells(L.A, L.index === w.layers.length - 1 ? 1 : undefined)}
      <div class="calc">neuron ${ex.neuron}: z = Σ a·w + b = ${terms} + … (${ex.n_terms} terms) + ${fmt(ex.bias, 3)} = ${fmt(ex.z, 4)}
           a = ${act} = ${fmt(ex.a, 4)}</div></div></div>`;
  }
  const zs = w.layers[w.layers.length - 1].Z;
  html += `<div class="layer-row"><div class="name">Softmax output<small>probabilities</small></div><div>
    <div class="calc">P(B) = e^${fmt(zs[0], 3)} / (e^${fmt(zs[0], 3)} + e^${fmt(zs[1], 3)}) = ${fmt(w.P[0])}
P(M) = 1 − P(B) = ${fmt(w.P[1])}</div><div id="ff-softmax"></div>
    <p>Prediction: <span class="tag ${pred.toLowerCase()}">${pred}</span>
    <b class="${correct ? 'ok' : 'bad'}">${correct ? 'correct' : 'wrong'}</b>.
    Loss for this example: −log P(${w.label}) = <b>${w.loss.toFixed(4)}</b></p></div></div></div>`;
  $('ff-body').innerHTML = html;
  groupedBars($('ff-softmax'), [{ label: 'P(B)', values: [w.P[0]] }, { label: 'P(M)', values: [w.P[1]] }], ['probability'], [C.accent],
    { width: 360, height: 180, digits: 3 });
  drawBackward();
  markDone(5);
}

function drawBackward() {
  const w = state.walk;
  const Y = w.label === 'M' ? [0, 1] : [1, 0];
  let html = `<div class="card"><h3>1. Error at the output</h3>
    <div class="calc">Y (one-hot of ${w.label}) = [${Y.join(', ')}]      P = [${w.P.map((p) => fmt(p)).join(', ')}]
dZ = P − Y = [${w.P.map((p, i) => fmt(p - Y[i])).join(', ')}]</div>
    <p class="note">If the network is confident and right, dZ is close to 0 and almost nothing changes. A confident mistake gives a large dZ.</p></div>
    <div class="card"><h3>2. Propagating the error backwards (chain rule)</h3>`;
  for (const b of w.backward) {
    const isOut = b.index === w.layers.length - 1;
    html += `<div class="layer-row"><div class="name">Layer ${b.index + 1}<small>${isOut ? 'dZ = P − Y' : 'dZ = (dZ_next · Wᵀ) ⊙ f′(Z)'}</small></div><div>
      ${cells(b.dZ)}<div class="calc">‖dW‖ = ${b.dW_norm.toExponential(3)}    ‖db‖ = ${b.db_norm.toExponential(3)}    dW = A_prevᵀ · dZ,  db = Σ dZ</div></div></div>`;
  }
  const u = w.update;
  html += `<div id="bp-norms"></div></div>
    <div class="card"><h3>3. Gradient descent step on one weight</h3>
    <div class="calc">layer ${u.layer + 1}, weight W[${u.row}][${u.col}] (hidden neuron ${u.row} → output B)
w      = ${fmt(u.w, 6)}
∂L/∂w  = ${fmt(u.grad, 6)}
w_new  = w − lr · ∂L/∂w = ${fmt(u.w, 6)} − ${u.lr} × ${fmt(u.grad, 6)} = ${fmt(u.w_new, 6)}</div>
    <p class="note">The gradient points towards a larger loss, so the weight moves the other way. During training this happens
    for every weight after every mini-batch, with dW averaged over the batch.</p></div>`;
  $('bp-body').innerHTML = html;
  hbars($('bp-norms'), [...w.backward].reverse().map((b) => ({ label: `‖dW‖ layer ${b.index + 1}`, value: b.dW_norm,
    color: LAYER_COLORS[b.index % LAYER_COLORS.length] })), { width: 620, rowH: 20, digits: 5 });
  markDone(6);
}

/* ---------- step 8: prediction ---------- */

async function predict() {
  try { state.predict = await api('/api/predict'); } catch (e) { return; }
  const p = state.predict, m = p.metrics;
  const grade = p.bce < 0.08 ? 5 : p.bce < 0.13 ? 4 : p.bce < 0.18 ? 3 : p.bce < 0.25 ? 2 : p.bce < 0.35 ? 1 : 0;
  $('pr-body').innerHTML = `<div class="grid3">
      <div class="stat"><div class="v">${p.bce.toFixed(4)}</div><div class="k">binary cross-entropy (scale: ${grade}/5)</div></div>
      <div class="stat"><div class="v">${(100 * p.accuracy).toFixed(2)}%</div><div class="k">accuracy on ${p.rows} validation examples</div></div>
      <div class="stat"><div class="v">${m.precision.toFixed(3)} / ${m.recall.toFixed(3)}</div><div class="k">precision / recall for M</div></div>
      <div class="stat"><div class="v">${m.f1.toFixed(3)}</div><div class="k">F1-score for M</div></div></div>
    <div class="grid2">
      <div class="card"><h3>Confusion matrix</h3><div id="pr-cm"></div>
        <p class="note">False negatives (malignant predicted benign) are the costly mistakes in medicine: recall measures them.</p></div>
      <div class="card"><h3>Predicted P(M), split by the true class</h3><div id="pr-hist"></div>
        <p class="note">A good model pushes benign cases to 0 and malignant ones to 1; the threshold is 0.5.</p></div></div>
    <div class="grid2">
      <div class="card"><h3>Biggest contributions to the BCE</h3><table><tr><th>id</th><th>true</th><th>P(M)</th><th>−log term</th></tr>${
        p.worst.map((r) => `<tr><td>${r.id}</td><td><span class="tag ${r.true.toLowerCase()}">${r.true}</span></td><td>${r.p.toFixed(4)}</td><td>${r.term.toFixed(4)}</td></tr>`).join('')}</table></div>
      <div class="card"><h3>Misclassified (${p.wrong.length})</h3><table><tr><th>#</th><th>id</th><th>true</th><th>pred</th><th>P(M)</th></tr>${
        p.wrong.map((r) => `<tr><td><a href="#s6" data-i="${r.index}">${r.index}</a></td><td>${r.id}</td><td>${r.true}</td><td>${r.pred}</td><td>${r.p.toFixed(4)}</td></tr>`).join('') || '<tr><td colspan="5">none</td></tr>'}</table></div></div>`;
  drawConfusion(m);
  histogram($('pr-hist'), p.edges, [{ name: 'true B', counts: p.hist_B, color: C.b }, { name: 'true M', counts: p.hist_M, color: C.m }], { xLabel: 'P(M)' });
  $('pr-body').querySelectorAll('a[data-i]').forEach((a) => a.addEventListener('click', () => walkthrough(+a.dataset.i)));
  markDone(7);
}

function drawConfusion(m) {
  const box = $('pr-cm');
  box.innerHTML = '';
  const svg = el('svg', { viewBox: '0 0 420 240', width: 420 }, box);
  const cellsData = [[m.tn, m.fp], [m.fn, m.tp]];
  const max = Math.max(m.tn, m.fp, m.fn, m.tp, 1);
  text(svg, 250, 16, 'predicted', { 'text-anchor': 'middle', class: 'title' });
  ['B', 'M'].forEach((c, j) => text(svg, 190 + j * 120, 36, c, { 'text-anchor': 'middle', class: 'title' }));
  ['B', 'M'].forEach((c, i) => text(svg, 110, 92 + i * 90, `true ${c}`, { 'text-anchor': 'end', class: 'title' }));
  const names = [['true negative', 'false positive'], ['false negative', 'true positive']];
  cellsData.forEach((row, i) => row.forEach((v, j) => {
    const good = i === j;
    el('rect', { x: 130 + j * 120, y: 45 + i * 90, width: 116, height: 86, rx: 6,
      fill: good ? `rgba(47,158,143,${0.15 + 0.7 * v / max})` : `rgba(224,102,59,${0.12 + 0.7 * v / max})` }, svg);
    text(svg, 188 + j * 120, 92 + i * 90, v, { 'text-anchor': 'middle', style: 'font-size:24px;font-weight:700;fill:#1d2330' });
    text(svg, 188 + j * 120, 114 + i * 90, names[i][j], { 'text-anchor': 'middle' });
  }));
}

/* ---------- wiring ---------- */

function buildNav() {
  $('nav').innerHTML = STEPS.map((s, i) => `<a href="#s${i + 1}"><b>${i + 1}</b>${s}</a>`).join('');
}

async function init() {
  buildNav();
  $('ds-feature').addEventListener('change', drawFeature);
  $('nm-feature').addEventListener('change', drawNormalization);
  $('sp-run').addEventListener('click', runSplit);
  for (const id of ['nn-layers', 'nn-act', 'nn-init']) $(id).addEventListener('input', () => { state.dirtyNet = true; drawNetwork(); });
  $('tr-run').addEventListener('click', train);
  $('ff-index').addEventListener('change', () => walkthrough(+$('ff-index').value));
  $('ff-prev').addEventListener('click', () => walkthrough(Math.max(0, +$('ff-index').value - 1)));
  $('ff-next').addEventListener('click', () => walkthrough(+$('ff-index').value + 1));
  $('ff-wrong').addEventListener('click', () => {
    const wrong = state.predict && state.predict.wrong;
    if (wrong && wrong.length) walkthrough(wrong[(wrong.findIndex((r) => r.index > +$('ff-index').value) + wrong.length) % wrong.length].index);
  });

  await loadDataset();
  await runSplit();
  drawTraining();
  if (new URLSearchParams(location.search).has('autorun')) {
    await train();
    document.body.dataset.ready = '1';
  }
}

init();
