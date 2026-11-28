const GAP = 3.3;
const LAYER_GAP = 18;
const $ = (id) => document.getElementById(id);

const state = {
  data: null,
  keys: {},
  inside: null,
  saved: null,
  busy: false,
  loading: false,
  lookMesh: null,
  neuronMeshes: [],
  termMeshes: [],
  pickables: [],
  pos: [],
  activeKey: null,
  activeLines: null,
};

const canvas = $('view');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0c1018);
scene.fog = new THREE.FogExp2(0x0c1018, 0.011);
const camera = new THREE.PerspectiveCamera(68, 1, 0.08, 220);
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
if (THREE.SRGBColorSpace) renderer.outputColorSpace = THREE.SRGBColorSpace;

const hall = new THREE.Group();
const room = new THREE.Group();
room.visible = false;
scene.add(hall, room);
scene.add(new THREE.HemisphereLight(0xdde7ff, 0x141820, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 1.15);
sun.position.set(-10, 20, 8);
scene.add(sun);
const grid = new THREE.GridHelper(140, 40, 0x2c384c, 0x1a2230);
grid.position.y = -8.6;
scene.add(grid);

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const view = { target: new THREE.Vector3(0, 0, 27), theta: Math.PI, phi: 1.25, radius: 46 };
let nav = null;
let leftDrag = null;
let gestureMoved = false;
let lastMiddle = 0;

function fmt(v, d) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '—';
  return Math.abs(n) >= 100 ? n.toFixed(1) : n.toFixed(d === undefined ? 4 : d);
}

function esc(s) {
  return String(s).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function gridOf(n) {
  const cols = Math.ceil(Math.sqrt(n));
  return { cols, rows: Math.ceil(n / cols) };
}

function neuronPosition(layer, index, count) {
  const { cols, rows } = gridOf(count);
  const c = index % cols;
  const r = Math.floor(index / cols);
  return new THREE.Vector3(
    (c - (cols - 1) / 2) * GAP,
    ((rows - 1) / 2 - r) * GAP,
    layer * LAYER_GAP,
  );
}

function neuronColor(layer, index, value) {
  const last = state.data.layers.length - 1;
  const color = new THREE.Color();
  if (layer === last) return color.set(index === 0 ? 0x2f9e8f : 0xe0663b);
  if (layer === 0) {
    const t = Math.max(-1, Math.min(1, value / 2.5));
    return t >= 0 ? color.setRGB(0.55 + 0.4 * t, 0.34, 0.30) : color.setRGB(0.30, 0.40, 0.55 + 0.4 * -t);
  }
  const t = Math.max(0, Math.min(1, value));
  return color.setHSL(0.62 - 0.58 * t, 0.7, 0.32 + 0.28 * t);
}

function makeSprite(text, height) {
  const canvas2d = document.createElement('canvas');
  canvas2d.width = 1024;
  canvas2d.height = 128;
  const g = canvas2d.getContext('2d');
  g.font = '600 52px -apple-system, BlinkMacSystemFont, sans-serif';
  g.fillStyle = '#e6edf7';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText(text, 512, 66);
  const map = new THREE.CanvasTexture(canvas2d);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map, transparent: true, depthWrite: false }));
  const h = height || 0.7;
  sprite.scale.set(h * 8, h, 1);
  return sprite;
}

function disposeObject(obj) {
  obj.traverse((node) => {
    if (node.geometry) node.geometry.dispose();
    const materials = node.material ? [].concat(node.material) : [];
    materials.forEach((m) => {
      if (m.map) m.map.dispose();
      m.dispose();
    });
  });
}

function clearGroup(group) {
  for (const child of [...group.children]) {
    group.remove(child);
    disposeObject(child);
  }
}

function sphere(radius, color, intensity) {
  return new THREE.Mesh(
    new THREE.SphereGeometry(radius, 28, 20),
    new THREE.MeshStandardMaterial({
      color, emissive: color, emissiveIntensity: intensity, roughness: 0.42, metalness: 0.06,
    }),
  );
}

function lineMesh(pairs, opacity) {
  const positions = [];
  const colors = [];
  pairs.forEach(([a, b, rgb]) => {
    positions.push(a.x, a.y, a.z, b.x, b.y, b.z);
    colors.push(...rgb, ...rgb);
  });
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  return new THREE.LineSegments(geo, new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity, depthWrite: false,
  }));
}

function weightRgb(w, max, bright) {
  const t = Math.min(1, Math.abs(w) / max);
  const fade = bright ? 0.45 + 0.55 * t : 0.12 + 0.7 * t;
  return w >= 0 ? [0.92 * fade, 0.32 * fade, 0.24 * fade] : [0.25 * fade, 0.46 * fade, 0.95 * fade];
}

function layerMax(W) {
  let max = 1e-8;
  for (const row of W) for (const w of row) max = Math.max(max, Math.abs(w));
  return max;
}

function buildHall() {
  clearGroup(hall);
  state.activeLines = null;
  state.activeKey = null;
  state.neuronMeshes = [];
  state.pos = [];
  const layers = state.data.layers;
  layers.forEach((layer, L) => {
    const count = layer.A.length;
    const { cols, rows } = gridOf(count);
    state.pos[L] = [];
    for (let i = 0; i < count; i++) {
      const pos = neuronPosition(L, i, count);
      state.pos[L][i] = pos;
      const radius = L === layers.length - 1 ? 0.95 : 0.62;
      const color = neuronColor(L, i, layer.A[i]);
      const mesh = sphere(radius, color, L === 0 ? 0.35 : 0.55);
      mesh.position.copy(pos);
      mesh.userData = { kind: 'neuron', layer: L, index: i };
      hall.add(mesh);
      state.neuronMeshes.push(mesh);
    }
    const title = L === 0 ? `input · ${count} features` : `${layer.name} · ${layer.kind} · ${count}`;
    const sprite = makeSprite(title, 0.85);
    sprite.position.set(-((cols - 1) / 2) * GAP - 1.2, ((rows - 1) / 2) * GAP + 1.5, L * LAYER_GAP);
    hall.add(sprite);
  });
  const pairs = [];
  for (let L = 0; L < layers.length - 1; L++) {
    const W = layers[L + 1].W;
    const max = layerMax(W);
    for (let i = 0; i < W.length; i++) {
      for (let j = 0; j < W[i].length; j++) {
        pairs.push([state.pos[L][i], state.pos[L + 1][j], weightRgb(W[i][j], max, false)]);
      }
    }
  }
  hall.add(lineMesh(pairs, 0.18));
  if (!state.inside) state.pickables = state.neuronMeshes;
  hall.visible = !state.inside;
}

function showActive(layer, index) {
  const key = layer == null ? '' : `${layer}:${index}`;
  if (key === state.activeKey) return;
  state.activeKey = key;
  if (state.activeLines) {
    hall.remove(state.activeLines);
    disposeObject(state.activeLines);
    state.activeLines = null;
  }
  if (layer == null) return;
  const layers = state.data.layers;
  const pairs = [];
  if (layer > 0) {
    const W = layers[layer].W;
    const max = layerMax(W);
    for (let i = 0; i < W.length; i++) {
      pairs.push([state.pos[layer - 1][i], state.pos[layer][index], weightRgb(W[i][index], max, true)]);
    }
  }
  if (layer < layers.length - 1) {
    const W = layers[layer + 1].W;
    const max = layerMax(W);
    for (let j = 0; j < W[index].length; j++) {
      pairs.push([state.pos[layer][index], state.pos[layer + 1][j], weightRgb(W[index][j], max, true)]);
    }
  }
  state.activeLines = lineMesh(pairs, 0.95);
  hall.add(state.activeLines);
}

function termsFor(layer, index) {
  const layers = state.data.layers;
  if (layer === 0) {
    const a = layers[0].A[index];
    const W = layers[1].W;
    return layers[1].labels.map((label, j) => ({
      label: `hidden 1 · ${label}`, a, w: W[index][j], product: a * W[index][j],
    })).sort((p, q) => Math.abs(q.product) - Math.abs(p.product));
  }
  const prev = layers[layer - 1];
  const W = layers[layer].W;
  return prev.A.map((a, i) => ({
    label: layer - 1 === 0 ? prev.labels[i] : `${prev.name} · ${prev.labels[i]}`,
    a, w: W[i][index], product: a * W[i][index],
  })).sort((p, q) => Math.abs(q.product) - Math.abs(p.product));
}

function activationLine(kind, a) {
  if (kind === 'sigmoid') return `σ(Z) = 1 / (1 + e^(−Z)) = ${fmt(a)}`;
  if (kind === 'relu') return `ReLU(Z) = max(0, Z) = ${fmt(a)}`;
  if (kind === 'tanh') return `tanh(Z) = ${fmt(a)}`;
  if (kind === 'softmax') return `softmax(Z) = e^Z / Σ e^Z = ${fmt(a)}`;
  return `a = ${fmt(a)}`;
}

function buildRoom(layer, index) {
  clearGroup(room);
  state.termMeshes = [];
  const L = state.data.layers[layer];
  const terms = termsFor(layer, index);
  const peak = Math.max(1e-6, ...terms.map((t) => Math.abs(t.product)));
  const color = neuronColor(layer, index, L.A[index]);
  const core = sphere(0.72, color, 0.9);
  core.userData = { kind: 'core' };
  room.add(core);
  const coreText = layer === 0 ? fmt(L.A[index]) : (layer === state.data.layers.length - 1 ? `${L.labels[index]} ${fmt(L.A[index])}` : `a = ${fmt(L.A[index])}`);
  const coreLabel = makeSprite(coreText, 0.62);
  coreLabel.position.set(0, 1.25, 0);
  room.add(coreLabel);

  const rings = terms.length > 16 ? 3 : (terms.length > 8 ? 2 : 1);
  const per = Math.ceil(terms.length / rings);
  terms.forEach((term, i) => {
    const ring = Math.floor(i / per);
    const idx = i % per;
    const count = Math.min(per, terms.length - ring * per);
    const ang = (idx / count) * Math.PI * 2 - Math.PI / 2;
    const y = (ring - (rings - 1) / 2) * 2.2;
    const pos = new THREE.Vector3(Math.cos(ang) * 6, y, Math.sin(ang) * 6);
    const mag = Math.min(1, Math.abs(term.product) / peak);
    const c = new THREE.Color(term.product >= 0 ? 0xe0663b : 0x3d7be0);
    const mesh = sphere(0.2 + 0.16 * mag, c, 0.35 + 0.6 * mag);
    mesh.position.copy(pos);
    mesh.userData = { kind: 'term', label: term.label, a: term.a, w: term.w, product: term.product };
    room.add(mesh);
    state.termMeshes.push(mesh);
    const geo = new THREE.BufferGeometry().setFromPoints([pos.clone(), new THREE.Vector3()]);
    room.add(new THREE.Line(geo, new THREE.LineBasicMaterial({ color: c, transparent: true, opacity: 0.28 + 0.6 * mag })));
    const tag = makeSprite(`${term.label}  ${fmt(term.product, 3)}`, 0.42);
    tag.position.copy(pos).add(new THREE.Vector3(0, 0.58, 0));
    room.add(tag);
  });

  const shell = new THREE.Mesh(
    new THREE.SphereGeometry(9.6, 48, 32),
    new THREE.MeshBasicMaterial({ color: 0x10151f, side: THREE.BackSide }),
  );
  room.add(shell);
  const floor = new THREE.Mesh(
    new THREE.CircleGeometry(5.4, 48),
    new THREE.MeshStandardMaterial({ color: 0x171d2a, roughness: 1, metalness: 0 }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -1.7;
  room.add(floor);
  room.add(new THREE.PointLight(0xfff4e8, 6, 18));
  state.pickables = state.termMeshes;
  room.visible = true;
}

function renderTop() {
  const d = state.data;
  $('topo').textContent = d.layers.map((L) => L.A.length).join(' → ');
  $('ex-meta').textContent = `validation example ${d.index + 1} / ${d.valid_rows} · id ${d.id}`;
  $('ex-class').innerHTML = `true <span class="tag ${d.label === 'M' ? 'm' : 'b'}">${esc(d.label)}</span>`
    + ` · predicted <span class="tag ${d.pred === 'M' ? 'm' : 'b'}">${esc(d.pred)}</span>`
    + ` · P(M) ${fmt(d.P[1])}`;
}

function renderPanel() {
  const panel = $('panel');
  if (!state.inside) { panel.hidden = true; return; }
  panel.hidden = false;
  const { layer, index } = state.inside;
  const L = state.data.layers[layer];
  const title = layer === 0 ? L.labels[index] : `${L.name} · ${L.labels[index]}`;
  const terms = termsFor(layer, index);
  const looked = state.lookMesh && state.lookMesh.userData.kind === 'term' ? state.lookMesh.userData : null;
  let body;
  if (layer === 0) {
    body = `<p class="kind">input feature</p>
      <p class="big">${fmt(L.A[index])}</p>
      <p class="eq">raw ${fmt(L.raw[index])} → (x − mean) / std = ${fmt(L.A[index])}</p>
      <p>Hidden layer 1 receives this number on every one of its neurons, each time multiplied by a different weight.</p>
      <h3>Outgoing weights, strongest first</h3>`;
  } else {
    const dot = terms.reduce((s, t) => s + t.product, 0);
    const b = L.b[index];
    const sum = dot + b;
    const stored = L.Z[index];
    const zLine = Math.abs(sum - stored) > 0.002
      ? `Z = Σ a·w + b = ${fmt(dot)} + ${fmt(b)} = ${fmt(sum)} (network Z = ${fmt(stored)})`
      : `Z = Σ a·w + b = ${fmt(dot)} + ${fmt(b)} = ${fmt(sum)}`;
    const probs = L.kind === 'softmax'
      ? `<p class="eq">P(B) = ${fmt(L.A[0])} &nbsp;&nbsp; P(M) = ${fmt(L.A[1])}</p>` : '';
    body = `<p class="kind">${esc(L.kind)}</p>
      <p class="big">${layer === state.data.layers.length - 1 ? `${esc(L.labels[index])} = ` : 'a = '}${fmt(L.A[index])}</p>
      <p class="eq">${zLine}</p>
      <p class="eq">${esc(activationLine(L.kind, L.A[index]))}</p>
      ${probs}
      <h3>Incoming signals, strongest first</h3>`;
  }
  const rows = terms.slice(0, 8).map((t) => {
    const hot = looked && looked.label === t.label ? ' class="hot"' : '';
    return `<li${hot}><b>${esc(t.label)}</b><span>${fmt(t.a)} × ${fmt(t.w)} = ${fmt(t.product)}</span></li>`;
  }).join('');
  const more = terms.length > 8
    ? `<p class="note">${terms.length - 8} weaker connections are around you. Look at one to read it.</p>` : '';
  panel.innerHTML = `<h2>${esc(title)}</h2>${body}<ol>${rows}</ol>${more}
    <button type="button" id="leave">Leave this neuron</button>`;
  $('leave').onclick = () => leave();
}

function renderLook() {
  const el = $('look');
  const mesh = state.lookMesh;
  if (!mesh) {
    el.innerHTML = state.inside ? 'Double-click a signal to focus it' : 'Double-click a neuron to step inside';
    return;
  }
  const u = mesh.userData;
  if (u.kind === 'neuron') {
    const L = state.data.layers[u.layer];
    const name = u.layer === 0 ? L.labels[u.index] : `${L.name} · ${L.labels[u.index]}`;
    el.innerHTML = `<b>${esc(name)}</b><br>activation ${fmt(L.A[u.index])}<br>
      <button type="button" id="enter-btn">Enter</button> <span>or double-click · E</span>`;
    $('enter-btn').onclick = () => enter(u.layer, u.index);
  } else if (u.kind === 'term') {
    el.innerHTML = `<b>${esc(u.label)}</b><br>${fmt(u.a)} × ${fmt(u.w)} = ${fmt(u.product)}`;
  }
}

function raycast(ndc) {
  raycaster.setFromCamera(ndc, camera);
  const hits = raycaster.intersectObjects(state.pickables, false);
  return hits.length ? hits[0].object : null;
}

function pickAt(e) {
  const rect = canvas.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  const mesh = raycast(pointer);
  pointer.set(0, 0);
  return mesh;
}

function updateLook() {
  const mesh = raycast(pointer.set(0, 0));
  if (mesh === state.lookMesh) return;
  state.lookMesh = mesh;
  if (!state.inside) {
    if (mesh && mesh.userData.kind === 'neuron') showActive(mesh.userData.layer, mesh.userData.index);
    else showActive(null, null);
  }
  renderLook();
  if (state.inside) renderPanel();
}

const _offset = new THREE.Vector3();
const _spherical = new THREE.Spherical();
const _right = new THREE.Vector3();
const _up = new THREE.Vector3();
const _pan = new THREE.Vector3();

function radiusLimits() {
  return state.inside ? [1.7, 8.8] : [6, 150];
}

function placeCamera() {
  _spherical.radius = view.radius;
  _spherical.phi = view.phi;
  _spherical.theta = view.theta;
  _offset.setFromSpherical(_spherical);
  camera.position.copy(view.target).add(_offset);
  camera.up.set(0, 1, 0);
  camera.lookAt(view.target);
}

function homeView() {
  view.target.set(0, 0, 27);
  view.radius = 46;
  view.phi = 1.25;
  view.theta = Math.PI;
  placeCamera();
}

function interiorView() {
  view.target.set(0, 0, 0);
  view.radius = 5.4;
  view.phi = 1.15;
  view.theta = 0.4;
  placeCamera();
}

function copyView() {
  return { target: view.target.clone(), theta: view.theta, phi: view.phi, radius: view.radius };
}

function applySaved(saved) {
  view.target.copy(saved.target);
  view.theta = saved.theta;
  view.phi = saved.phi;
  view.radius = saved.radius;
  placeCamera();
}

function setPivot(point) {
  const offset = camera.position.clone().sub(point);
  if (offset.lengthSq() < 1e-6) offset.set(0, 0.2, 1);
  const sph = new THREE.Spherical().setFromVector3(offset);
  view.target.copy(point);
  view.radius = sph.radius;
  view.phi = THREE.MathUtils.clamp(sph.phi, 0.06, Math.PI - 0.06);
  view.theta = sph.theta;
}

function orbitBy(dTheta, dPhi) {
  view.theta -= dTheta;
  view.phi = THREE.MathUtils.clamp(view.phi + dPhi, 0.06, Math.PI - 0.06);
  placeCamera();
}

function panBy(dx, dy) {
  placeCamera();
  _right.set(1, 0, 0).applyQuaternion(camera.quaternion);
  _up.set(0, 1, 0).applyQuaternion(camera.quaternion);
  const scale = view.radius * 0.00115;
  _pan.set(0, 0, 0).addScaledVector(_right, -dx * scale).addScaledVector(_up, -dy * scale);
  view.target.add(_pan);
  placeCamera();
}

function zoomBy(notches, ndc) {
  const [minR, maxR] = radiusLimits();
  const next = THREE.MathUtils.clamp(view.radius * Math.exp(-notches * 0.12), minR, maxR);
  const applied = next / view.radius;
  if (ndc && state.pickables.length) {
    pointer.copy(ndc);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(state.pickables, false);
    if (hits.length) view.target.lerp(hits[0].point, THREE.MathUtils.clamp(1 - applied, -0.4, 0.4));
  }
  view.radius = next;
  placeCamera();
}

function zoomToFit() {
  if (state.inside) {
    interiorView();
    return;
  }
  if (!state.neuronMeshes.length) {
    homeView();
    return;
  }
  const box = new THREE.Box3();
  state.neuronMeshes.forEach((mesh) => box.expandByPoint(mesh.position));
  box.getCenter(view.target);
  const size = box.getSize(new THREE.Vector3());
  const extent = Math.max(size.x, size.y, size.z) * 0.62;
  const [minR, maxR] = radiusLimits();
  view.radius = THREE.MathUtils.clamp(
    extent / Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5) * 1.2, minR, maxR,
  );
  view.phi = 1.05;
  view.theta = Math.PI * 0.82;
  placeCamera();
}

function fade(fn) {
  const veil = $('veil');
  veil.classList.add('on');
  return wait(200).then(() => {
    fn();
    veil.classList.remove('on');
    return wait(180);
  });
}

function enter(layer, index) {
  if (state.busy || state.inside) return;
  state.busy = true;
  const saved = copyView();
  fade(() => {
    state.saved = saved;
    state.inside = { layer, index };
    hall.visible = false;
    grid.visible = false;
    buildRoom(layer, index);
    interiorView();
    state.lookMesh = null;
    renderPanel();
    renderLook();
  }).then(() => { state.busy = false; });
}

function leave() {
  if (state.busy || !state.inside) return;
  state.busy = true;
  fade(() => {
    clearGroup(room);
    room.visible = false;
    state.termMeshes = [];
    state.inside = null;
    state.lookMesh = null;
    hall.visible = true;
    grid.visible = true;
    state.pickables = state.neuronMeshes;
    applySaved(state.saved);
    renderPanel();
    renderLook();
  }).then(() => { state.busy = false; });
}

function resetView() {
  if (state.inside) { leave(); return; }
  homeView();
}

async function setExample(index) {
  if (state.loading) return;
  state.loading = true;
  try {
    const res = await fetch(`/api/world?index=${index}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'could not load this example');
    const inside = state.inside ? { layer: state.inside.layer, index: state.inside.index } : null;
    state.data = data;
    buildHall();
    if (inside) buildRoom(inside.layer, inside.index);
    state.lookMesh = null;
    renderTop();
    renderPanel();
    renderLook();
  } finally {
    state.loading = false;
  }
}

function shiftExample(step) {
  const n = state.data.valid_rows;
  setExample((state.data.index + step + n) % n);
}

function trainDefault() {
  return new Promise((resolve, reject) => {
    const src = new EventSource('/api/train');
    let settled = false;
    const finish = (ok, err) => {
      if (settled) return;
      settled = true;
      src.close();
      if (ok) resolve();
      else reject(err);
    };
    src.addEventListener('epoch', (e) => {
      const r = JSON.parse(e.data);
      $('boot-text').textContent = `Training the network… epoch ${r.epoch} · loss ${r.loss.toFixed(4)} · val ${r.val_loss.toFixed(4)}`;
    });
    src.addEventListener('done', () => finish(true));
    src.addEventListener('failed', (e) => finish(false, new Error(JSON.parse(e.data).error)));
    src.onerror = () => {
      if (settled) return;
      fetch('/api/world?index=0').then((r) => finish(r.ok, new Error('Training stopped before the network was ready')));
    };
  });
}

function resize() {
  camera.aspect = window.innerWidth / Math.max(1, window.innerHeight);
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}

function navMode(e) {
  if (e.shiftKey) return 'zoom';
  if (e.ctrlKey || e.metaKey) return 'pan';
  return 'orbit';
}

function animate() {
  requestAnimationFrame(animate);
  placeCamera();
  if (!nav) updateLook();
  for (const mesh of state.neuronMeshes) mesh.scale.setScalar(mesh === state.lookMesh ? 1.16 : 1);
  for (const mesh of state.termMeshes) mesh.scale.setScalar(mesh === state.lookMesh ? 1.28 : 1);
  renderer.render(scene, camera);
}

window.addEventListener('resize', resize);
window.addEventListener('mousedown', (e) => { if (e.button === 1) e.preventDefault(); });
window.addEventListener('keydown', (e) => {
  state.keys[e.code] = true;
  if (e.code.startsWith('Arrow') || e.code === 'Space') e.preventDefault();
  if (!state.data || state.busy) return;
  const turn = e.shiftKey ? Math.PI / 2 : 0.1;
  if ((e.ctrlKey || e.metaKey) && e.code.startsWith('Arrow')) {
    const step = e.shiftKey ? 90 : 36;
    if (e.code === 'ArrowLeft') panBy(-step, 0);
    if (e.code === 'ArrowRight') panBy(step, 0);
    if (e.code === 'ArrowUp') panBy(0, -step);
    if (e.code === 'ArrowDown') panBy(0, step);
    return;
  }
  if (e.code === 'ArrowLeft') orbitBy(turn, 0);
  if (e.code === 'ArrowRight') orbitBy(-turn, 0);
  if (e.code === 'ArrowUp') orbitBy(0, -turn);
  if (e.code === 'ArrowDown') orbitBy(0, turn);
  if (e.repeat) return;
  if (e.code === 'KeyF') zoomToFit();
  if (e.code === 'KeyE' && state.lookMesh && state.lookMesh.userData.kind === 'neuron') {
    enter(state.lookMesh.userData.layer, state.lookMesh.userData.index);
  }
  if (e.code === 'KeyQ' || (e.code === 'Escape' && state.inside)) leave();
  if (e.code === 'BracketRight') shiftExample(1);
  if (e.code === 'BracketLeft') shiftExample(-1);
  if (e.code === 'KeyR') resetView();
});
window.addEventListener('keyup', (e) => { state.keys[e.code] = false; });
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('auxclick', (e) => { if (e.button === 1) e.preventDefault(); });
function beginNav(e, mode) {
  if (mode === 'orbit') {
    const mesh = pickAt(e);
    setPivot(mesh ? mesh.position.clone() : view.target.clone());
  }
  nav = { mode, x: e.clientX, y: e.clientY, moved: false, id: e.pointerId, button: e.button };
  canvas.setPointerCapture(e.pointerId);
}

canvas.addEventListener('dblclick', (e) => {
  const dragged = gestureMoved;
  gestureMoved = false;
  if (dragged || e.button !== 0 || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || state.busy) return;
  const mesh = pickAt(e);
  if (mesh && mesh.userData.kind === 'neuron') enter(mesh.userData.layer, mesh.userData.index);
});
canvas.addEventListener('pointerdown', (e) => {
  canvas.focus();
  const middle = e.button === 1;
  const plainLeft = e.button === 0 && !e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey;
  if (plainLeft) {
    leftDrag = { x: e.clientX, y: e.clientY, moved: false };
    return;
  }
  if (!middle && e.button !== 0) return;
  if (middle) e.preventDefault();
  beginNav(e, navMode(e));
});
window.addEventListener('pointerup', (e) => {
  if (leftDrag && e.button === 0) {
    gestureMoved = gestureMoved || leftDrag.moved;
    leftDrag = null;
  }
  if (!nav || e.pointerId !== nav.id) return;
  if (nav.button === 1 && !nav.moved) {
    const now = Date.now();
    if (now - lastMiddle < 350) zoomToFit();
    lastMiddle = now;
  }
  nav = null;
});
window.addEventListener('pointermove', (e) => {
  if (leftDrag && !nav) {
    const dx = e.clientX - leftDrag.x;
    const dy = e.clientY - leftDrag.y;
    if (dx * dx + dy * dy > 16) {
      leftDrag.moved = true;
      gestureMoved = true;
      beginNav(e, 'orbit');
    }
  }
  if (!nav || e.pointerId !== nav.id) return;
  const dx = e.clientX - nav.x;
  const dy = e.clientY - nav.y;
  if (dx * dx + dy * dy > 4) nav.moved = true;
  if (nav.mode === 'orbit') orbitBy(dx * 0.006, dy * 0.006);
  else if (nav.mode === 'pan') panBy(dx, dy);
  else zoomBy(-dy * 0.012);
  nav.x = e.clientX;
  nav.y = e.clientY;
});
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const ndc = new THREE.Vector2(
    ((e.clientX - rect.left) / rect.width) * 2 - 1,
    -((e.clientY - rect.top) / rect.height) * 2 + 1,
  );
  if (e.ctrlKey) zoomBy(-e.deltaY / 100, ndc);
  else if (e.shiftKey) panBy(e.deltaX, e.deltaY);
  else orbitBy(e.deltaX * 0.005, e.deltaY * 0.005);
}, { passive: false });
$('prev').onclick = () => shiftExample(-1);
$('next').onclick = () => shiftExample(1);
$('reset').onclick = resetView;

async function boot() {
  if (typeof THREE === 'undefined') {
    $('boot-text').textContent = 'Three.js did not load.';
    return;
  }
  resize();
  homeView();
  try {
    let res = await fetch('/api/world?index=0');
    if (!res.ok) {
      const err = await res.json();
      if (!/train/i.test(err.error || '')) throw new Error(err.error || 'the network is not available');
      $('boot-text').textContent = 'Training the network…';
      await trainDefault();
      res = await fetch('/api/world?index=0');
    }
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'could not read the network');
    state.data = data;
    buildHall();
    homeView();
    renderTop();
    renderLook();
    $('boot').hidden = true;
    animate();
  } catch (err) {
    $('boot-text').textContent = err.message;
  }
}

window.__world = {
  enter: (layer, index) => enter(layer, index),
  leave: () => leave(),
  inside: () => state.inside,
  ready: () => $('boot').hidden,
  pose: () => ({
    x: +camera.position.x.toFixed(2), y: +camera.position.y.toFixed(2), z: +camera.position.z.toFixed(2),
    radius: +view.radius.toFixed(2),
  }),
  orbit: (dTheta, dPhi) => orbitBy(dTheta, dPhi),
  zoom: (notches) => zoomBy(notches),
  fit: () => zoomToFit(),
};

boot();
