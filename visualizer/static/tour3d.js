(() => {
  const byId = (id) => document.getElementById(id);
  const fail = (msg) => {
    const loading = byId('loading');
    if (loading) {
      loading.hidden = false;
      loading.textContent = msg;
    }
    const canvas = byId('scene');
    if (canvas) canvas.style.display = 'none';
  };
  if (typeof THREE === 'undefined') {
    fail('Three.js failed to load (vendor/three.min.js). Rebuild the Docker image or check the network tab.');
    return;
  }
  const V3 = THREE.Vector3;
  const canvas = byId('scene');

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  } catch (e) {
    fail('WebGL is unavailable in this browser. Try Chrome/Firefox, or open /tour.html for the 2D presentation.');
    return;
  }
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  if (THREE.SRGBColorSpace) renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x070b16);
  scene.fog = new THREE.FogExp2(0x070b16, 0.0035);
  const camera = new THREE.PerspectiveCamera(48, 1, 0.1, 600);
  scene.add(new THREE.HemisphereLight(0xeef3ff, 0x2a3350, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 1.8);
  sun.position.set(-20, 30, 25);
  scene.add(sun);

  const net = new THREE.Group();
  const fx = new THREE.Group();
  scene.add(net, fx);

  const C = {
    b: 0x3fd1b5, m: 0xff8a5c, fwd: 0x8fb3ff, back: 0xff5a5a, warm: 0xffc04d, white: 0xffffff, accent2: 0x42e0c3,
  };

  /* ---------- small helpers ---------- */

  const fmt = (x, d = 4) => {
    const a = Math.abs(x);
    if (!Number.isFinite(x)) return String(x);
    if (a !== 0 && a < 0.001) return (x < 0 ? '−' : '') + a.toExponential(2);
    const s = a >= 100 ? a.toFixed(1) : a >= 1 ? a.toFixed(3) : a.toFixed(d);
    return (x < 0 ? '−' : '') + s;
  };
  let seed = 11;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
  const now = () => performance.now() / 1000;

  function glowTexture() {
    const c = document.createElement('canvas');
    c.width = c.height = 64;
    const g = c.getContext('2d');
    const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    gr.addColorStop(0, 'rgba(255,255,255,1)');
    gr.addColorStop(0.22, 'rgba(255,255,255,.85)');
    gr.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = gr;
    g.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  }
  const GLOW = glowTexture();

  function label(text, opts = {}) {
    const size = opts.size || 1.1;
    const color = opts.color || '#eef1fb';
    const c = document.createElement('canvas');
    const g = c.getContext('2d');
    const font = `${opts.weight || 600} 44px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    g.font = font;
    const w = Math.ceil(g.measureText(text).width) + 44;
    c.width = w;
    c.height = 72;
    g.font = font;
    if (opts.bg !== false) {
      g.fillStyle = 'rgba(10,14,28,.78)';
      g.strokeStyle = 'rgba(255,255,255,.16)';
      g.lineWidth = 2;
      g.beginPath();
      g.roundRect(2, 2, w - 4, 68, 16);
      g.fill();
      g.stroke();
    }
    g.fillStyle = color;
    g.textBaseline = 'middle';
    g.fillText(text, 22, 38);
    const tex = new THREE.CanvasTexture(c);
    if (THREE.SRGBColorSpace) tex.colorSpace = THREE.SRGBColorSpace;
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false }));
    sprite.scale.set((size * w) / 72, size, 1);
    sprite.renderOrder = 20;
    sprite.userData.born = now();
    sprite.material.opacity = 0;
    return sprite;
  }

  function addLabel(group, text, pos, opts) {
    const s = label(text, opts);
    s.position.copy(pos);
    group.add(s);
    return s;
  }

  function dispose(obj) {
    obj.traverse((n) => {
      if (n.geometry) n.geometry.dispose();
      if (n.material) [].concat(n.material).forEach((m) => { if (m.map && m.map !== GLOW) m.map.dispose(); m.dispose(); });
    });
  }

  function tube(a, b, r, color) {
    const dir = b.clone().sub(a);
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(r, r, dir.length(), 12),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.95 }));
    mesh.position.copy(a).add(b).multiplyScalar(0.5);
    mesh.quaternion.setFromUnitVectors(new V3(0, 1, 0), dir.normalize());
    return mesh;
  }

  function halo(pos, color, size) {
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
    s.position.copy(pos);
    s.scale.setScalar(size);
    return s;
  }

  /* ---------- the network ---------- */

  const W = { world: null, tour: null, sizes: [], pos: [], neurons: [], edges: [], strongest: [], edgeMesh: null,
    edgeFinal: null, edgeInit: null, edgeMix: 1, edgeMixGoal: 1, edgeOpacity: 0.38, edgeOpacityGoal: 0.38 };
  const LX = 17, GAP = 2.4;

  const layerX = (L) => (L - (W.sizes.length - 1) / 2) * LX;
  function posOf(L, i) {
    const n = W.sizes[L];
    if (n <= 2) return new V3(layerX(L), (i - (n - 1) / 2) * 6, 0);
    const cols = Math.ceil(Math.sqrt(n)), rows = Math.ceil(n / cols);
    const c = i % cols, r = Math.floor(i / cols);
    return new V3(layerX(L), ((rows - 1) / 2 - r) * GAP, (c - (cols - 1) / 2) * GAP);
  }

  function neuronColor(L, i, a) {
    const last = W.sizes.length - 1;
    const col = new THREE.Color();
    if (L === last) return col.set(i === 0 ? C.b : C.m);
    if (L === 0) {
      const t = Math.max(-1, Math.min(1, a / 2.5));
      return t >= 0 ? col.setRGB(0.5 + 0.45 * t, 0.32, 0.3) : col.setRGB(0.3, 0.4, 0.5 + 0.45 * -t);
    }
    const t = Math.max(0, Math.min(1, a));
    return col.setHSL(0.64 - 0.5 * t, 0.75, 0.36 + 0.24 * t);
  }

  function weightRgb(w, max) {
    const t = Math.min(1, Math.abs(w) / max);
    const f = 0.35 + 0.65 * t;
    return w >= 0 ? [0.95 * f, 0.36 * f, 0.3 * f] : [0.3 * f, 0.5 * f, 1.0 * f];
  }

  function build(world) {
    W.world = world;
    W.sizes = world.layers.map((l) => l.A.length);
    const sphereGeo = new THREE.SphereGeometry(1, 28, 20);
    world.layers.forEach((layer, L) => {
      W.pos[L] = [];
      W.neurons[L] = [];
      layer.A.forEach((a, i) => {
        const p = posOf(L, i);
        W.pos[L][i] = p;
        const base = neuronColor(L, i, a);
        const mesh = new THREE.Mesh(sphereGeo, new THREE.MeshStandardMaterial({
          color: base, emissive: base, emissiveIntensity: 0.3, roughness: 0.4, metalness: 0.05 }));
        const r = L === W.sizes.length - 1 ? 1.05 : 0.55;
        mesh.position.copy(p);
        mesh.scale.setScalar(r);
        mesh.userData = { L, i, r, base, glow: 0, hold: 0, scaleGoal: 1, scale: 1, tint: null };
        net.add(mesh);
        W.neurons[L][i] = mesh;
      });
      const n = W.sizes[L];
      const name = L === 0 ? `input · ${n}` : L === W.sizes.length - 1 ? 'softmax · 2' : `hidden ${L} · ${layer.kind} · ${n}`;
      const top = Math.max(...W.pos[L].map((p) => p.y));
      const lab = addLabel(net, name, new V3(layerX(L), top + 2.6, 0), { size: 1.15, color: '#c9d4f5' });
    });
    const positions = [];
    W.edges = [];
    for (let L = 0; L < W.sizes.length - 1; L++) {
      const Wm = world.layers[L + 1].W;
      const A = world.layers[L].A;
      let max = 1e-8;
      Wm.forEach((row) => row.forEach((w) => { max = Math.max(max, Math.abs(w)); }));
      const list = [];
      Wm.forEach((row, i) => row.forEach((w, j) => {
        const e = { L, i, j, w, max, contrib: Math.abs(A[i] * w), idx: W.edges.length };
        W.edges.push(e);
        list.push(e);
        const a = W.pos[L][i], b = W.pos[L + 1][j];
        positions.push(a.x, a.y, a.z, b.x, b.y, b.z);
      }));
      W.strongest[L] = list.sort((p, q) => q.contrib - p.contrib);
    }
    W.edgeFinal = new Float32Array(W.edges.length * 6);
    W.edges.forEach((e, k) => { const c = weightRgb(e.w, e.max); W.edgeFinal.set([...c, ...c], k * 6); });
    randomizeInit();
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(W.edgeFinal.slice(), 3));
    W.edgeMesh = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.38, depthWrite: false }));
    net.add(W.edgeMesh);
    W.edgeDirty = true;

    const stars = [];
    for (let i = 0; i < 900; i++) {
      const v = new V3(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1).normalize().multiplyScalar(140 + rnd() * 160);
      stars.push(v.x, v.y, v.z);
    }
    const sg = new THREE.BufferGeometry();
    sg.setAttribute('position', new THREE.Float32BufferAttribute(stars, 3));
    scene.add(new THREE.Points(sg, new THREE.PointsMaterial({ color: 0x5c6a96, size: 0.9, sizeAttenuation: true, fog: false })));
    buildCloud();
  }

  function randomizeInit() {
    W.edgeInit = new Float32Array(W.edges.length * 6);
    W.edges.forEach((e, k) => {
      const w = (rnd() * 2 - 1) * e.max;
      const c = weightRgb(w, e.max);
      W.edgeInit.set([...c, ...c], k * 6);
    });
    W.edgeDirty = true;
  }

  function updateEdges(dt) {
    const k = Math.min(1, dt * 2.2);
    const before = W.edgeMix;
    if (W.edgeMixGoal !== W.edgeMix) {
      const speed = W.edgeMixSpeed || 0.6;
      const step = speed * dt;
      W.edgeMix = Math.abs(W.edgeMixGoal - W.edgeMix) <= step ? W.edgeMixGoal : W.edgeMix + Math.sign(W.edgeMixGoal - W.edgeMix) * step;
    }
    if (W.edgeDirty || before !== W.edgeMix) {
      const arr = W.edgeMesh.geometry.attributes.color.array;
      const m = W.edgeMix;
      for (let i = 0; i < arr.length; i++) arr[i] = W.edgeInit[i] + (W.edgeFinal[i] - W.edgeInit[i]) * m;
      W.edgeMesh.geometry.attributes.color.needsUpdate = true;
      W.edgeDirty = false;
    }
    W.edgeOpacity += (W.edgeOpacityGoal - W.edgeOpacity) * k;
    W.edgeMesh.material.opacity = W.edgeOpacity;
  }

  const flash = (L, i, amount = 1) => {
    const u = W.neurons[L][i].userData;
    u.glow = Math.max(u.glow, amount);
  };

  function updateNeurons(dt) {
    const k = Math.min(1, dt * 3);
    W.neurons.forEach((layer) => layer.forEach((m) => {
      const u = m.userData;
      u.glow += (u.hold - u.glow) * k;
      u.scale += (u.scaleGoal - u.scale) * Math.min(1, dt * 4);
      const s = u.r * u.scale * (1 + 0.35 * u.glow);
      m.scale.setScalar(s);
      const col = u.tint || u.base;
      m.material.emissive.copy(col);
      m.material.color.copy(col);
      m.material.emissiveIntensity = 0.6 + 1.8 * u.glow;
    }));
  }

  /* ---------- pulses ---------- */

  const pulses = [];
  const pool = [];

  function spawn(a, b, { delay = 0, dur = 0.8, color = C.fwd, size = 0.9, arrive = null, curve = 0 } = {}) {
    const s = pool.pop() || new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
    s.material.color.set(color);
    s.scale.setScalar(size);
    s.visible = false;
    scene.add(s);
    pulses.push({ s, a: a.clone(), b: b.clone(), t0: now() + delay, dur, arrive, curve });
  }

  function updatePulses() {
    const t = now();
    for (let k = pulses.length - 1; k >= 0; k--) {
      const p = pulses[k];
      const u = (t - p.t0) / p.dur;
      if (u < 0) continue;
      if (u >= 1) {
        scene.remove(p.s);
        pool.push(p.s);
        pulses.splice(k, 1);
        if (p.arrive) p.arrive();
        continue;
      }
      p.s.visible = true;
      const e = ease(u);
      p.s.position.lerpVectors(p.a, p.b, e);
      if (p.curve) p.s.position.y += Math.sin(Math.PI * e) * p.curve;
      p.s.material.opacity = Math.min(1, 4 * Math.min(u, 1 - u) + 0.2);
    }
  }

  function clearPulses() {
    pulses.forEach((p) => { scene.remove(p.s); pool.push(p.s); });
    pulses.length = 0;
  }

  function forwardWave({ delay = 0, color = C.fwd, per = 34, step = 0.75 } = {}) {
    W.sizes[0] && W.neurons[0].forEach((_, i) => setTimeout(() => flash(0, i, 0.7), delay * 1000));
    for (let L = 0; L < W.sizes.length - 1; L++) {
      const list = W.strongest[L].slice(0, L === W.sizes.length - 2 ? 48 : per);
      list.forEach((e) => spawn(W.pos[L][e.i], W.pos[L + 1][e.j], {
        delay: delay + L * step + rnd() * 0.15, dur: step, color, size: 0.55 + 0.6 * Math.min(1, e.contrib / (list[0].contrib || 1)),
        arrive: () => flash(L + 1, e.j, 0.9),
      }));
    }
  }

  function backwardWave({ delay = 0, color = C.back, per = 34, step = 0.75 } = {}) {
    const last = W.sizes.length - 1;
    W.neurons[last].forEach((_, i) => setTimeout(() => flash(last, i, 1), delay * 1000));
    for (let L = last - 1; L >= 0; L--) {
      const list = W.strongest[L].slice(0, L === last - 1 ? 48 : per);
      list.forEach((e) => spawn(W.pos[L + 1][e.j], W.pos[L][e.i], {
        delay: delay + (last - 1 - L) * step + rnd() * 0.15, dur: step, color, size: 0.7,
        arrive: () => flash(L, e.i, 0.8),
      }));
    }
  }

  /* ---------- the data cloud ---------- */

  const cloud = { points: null, cur: null, goal: null, cls: null, opacity: 0, opacityGoal: 0 };
  const CLOUD = () => new V3(layerX(0) - 18, 0, 0);

  function buildCloud() {
    const n = 569;
    cloud.cur = new Float32Array(n * 3);
    cloud.goal = new Float32Array(n * 3);
    cloud.cls = new Uint8Array(n);
    const colors = new Float32Array(n * 3);
    const cb = new THREE.Color(C.b), cm = new THREE.Color(C.m);
    for (let i = 0; i < n; i++) {
      cloud.cls[i] = i < 357 ? 0 : 1;
      const c = cloud.cls[i] ? cm : cb;
      colors.set([c.r, c.g, c.b], i * 3);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(cloud.cur, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    cloud.points = new THREE.Points(geo, new THREE.PointsMaterial({ size: 0.55, vertexColors: true, map: GLOW, transparent: true,
      opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
    scene.add(cloud.points);
    cloudLayout('blob', [], true);
  }

  function inBall(r) {
    for (;;) {
      const v = new V3(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1);
      if (v.lengthSq() <= 1) return v.multiplyScalar(r);
    }
  }

  const unit = [];
  function cloudLayout(kind, split = ['B', 'M'], instant = false) {
    const c = CLOUD(), t = W.tour, n = cloud.cls.length;
    if (!unit.length) for (let i = 0; i < n; i++) unit.push(inBall(1));
    const counts = { B: 0, M: 0 };
    for (let i = 0; i < n; i++) {
      const cls = cloud.cls[i] ? 'M' : 'B';
      const rank = counts[cls]++;
      const u = unit[i];
      let p;
      if (kind === 'blob' || !split.includes(cls)) {
        p = u.clone().multiplyScalar(6.5);
        p.x += cloud.cls[i] ? 2.2 : -2.2;
      } else {
        const train = rank < t.split.train[cls];
        p = u.clone().multiplyScalar(train ? 5 : 2.6);
        if (kind === 'raw' && train) { p.x = p.x * 2.6 + 5; p.y *= 1.1; p.z *= 0.45; }
        p.add(train ? new V3(0, 4.5, 0) : new V3(0, -8.5, 0));
        p.x += cloud.cls[i] ? 1.1 : -1.1;
      }
      p.add(c);
      cloud.goal.set([p.x, p.y, p.z], i * 3);
    }
    if (instant) cloud.cur.set(cloud.goal);
  }

  function updateCloud(dt) {
    const k = Math.min(1, dt * 2.4);
    for (let i = 0; i < cloud.cur.length; i++) cloud.cur[i] += (cloud.goal[i] - cloud.cur[i]) * k;
    cloud.points.geometry.attributes.position.needsUpdate = true;
    cloud.opacity += (cloud.opacityGoal - cloud.opacity) * Math.min(1, dt * 3);
    cloud.points.material.opacity = cloud.opacity;
    cloud.points.material.size += (0.55 - cloud.points.material.size) * Math.min(1, dt * 2);
    cloud.points.visible = cloud.opacity > 0.01;
  }

  /* ---------- camera ---------- */

  const rig = { target: new V3(), dist: 60, theta: 0.4, phi: 1.2 };
  const tween = { from: null, to: null, t0: 0, dur: 1.6 };
  const user = { theta: 0, phi: 0, zoom: 1, drag: null };
  let orbit = 0, orbitSpeed = 0.03, fitK = 1;

  function shot(target, dist, theta = 0.35, phi = 1.2, speed = 0.03) {
    tween.from = { target: rig.target.clone(), dist: rig.dist, theta: rig.theta, phi: rig.phi };
    tween.to = { target: target.clone(), dist, theta, phi };
    tween.t0 = now();
    orbitSpeed = speed;
    user.theta *= 0.3;
    user.phi *= 0.3;
  }

  function updateCamera(dt) {
    if (tween.to) {
      const u = Math.min(1, (now() - tween.t0) / tween.dur), e = ease(u);
      rig.target.lerpVectors(tween.from.target, tween.to.target, e);
      rig.dist = tween.from.dist + (tween.to.dist - tween.from.dist) * e;
      rig.theta = tween.from.theta + (tween.to.theta - tween.from.theta) * e;
      rig.phi = tween.from.phi + (tween.to.phi - tween.from.phi) * e;
      if (u >= 1) tween.to = null;
      orbit *= 1 - e * 0.1;
    }
    if (!user.drag) orbit += orbitSpeed * dt * Math.cos(now() * 0.25);
    const th = rig.theta + orbit + user.theta;
    const ph = Math.max(0.25, Math.min(Math.PI - 0.25, rig.phi + user.phi));
    const d = rig.dist * user.zoom * fitK;
    camera.position.set(
      rig.target.x + d * Math.sin(ph) * Math.sin(th),
      rig.target.y + d * Math.cos(ph),
      rig.target.z + d * Math.sin(ph) * Math.cos(th),
    );
    camera.lookAt(rig.target);
  }

  canvas.addEventListener('pointerdown', (e) => {
    user.drag = { x: e.clientX, y: e.clientY, theta: user.theta, phi: user.phi };
    canvas.classList.add('drag');
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!user.drag) return;
    user.theta = user.drag.theta - (e.clientX - user.drag.x) * 0.006;
    user.phi = user.drag.phi - (e.clientY - user.drag.y) * 0.005;
  });
  const endDrag = () => { user.drag = null; canvas.classList.remove('drag'); };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    user.zoom = Math.max(0.35, Math.min(2.5, user.zoom * Math.exp(e.deltaY * 0.001)));
  }, { passive: false });

  function resize() {
    const W0 = window.innerWidth, h = window.innerHeight;
    const stage = byId('stage');
    const panel = W0 > 900 && stage ? Math.round(stage.getBoundingClientRect().right) : 0;
    const w = Math.max(200, W0 - panel);
    canvas.style.left = `${panel}px`;
    canvas.style.width = `${w}px`;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    fitK = Math.max(1, 1.2 / camera.aspect);
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);

  /* ---------- loop ---------- */

  let last = now();
  function frame() {
    const t = now(), dt = Math.min(0.05, t - last);
    last = t;
    if (W.world) {
      updateEdges(dt);
      updateNeurons(dt);
      updatePulses();
      updateCloud(dt);
      [...fx.children, ...stepFx.children].forEach((o) => {
        if (o.isSprite && o.material.map !== GLOW) o.material.opacity = Math.min(1, (t - o.userData.born) * 2.5);
        if (o.userData.spin) o.rotation.y += dt * o.userData.spin;
        if (o.userData.breathe) o.scale.setScalar(o.userData.breathe * (1 + 0.15 * Math.sin(t * 3)));
      });
      net.children.forEach((o) => { if (o.isSprite) o.material.opacity = Math.min(0.95, (t - o.userData.born) * 2); });
      updateCamera(dt);
    }
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }

  /* ---------- per-slide scenes and per-formula animations ---------- */

  const timers = [];
  const stepTimers = [];
  const later = (ms, fn, list = timers) => list.push(setTimeout(fn, ms));
  const every = (ms, fn, list = timers) => { fn(); list.push(setInterval(fn, ms)); };
  const clearList = (list) => { list.forEach((id) => { clearTimeout(id); clearInterval(id); }); list.length = 0; };
  const stepFx = new THREE.Group();
  scene.add(stepFx);

  function wipe(group) { [...group.children].forEach((o) => { group.remove(o); dispose(o); }); }

  function reset() {
    clearList(timers);
    clearList(stepTimers);
    clearPulses();
    wipe(fx);
    wipe(stepFx);
    W.neurons.forEach((layer) => layer.forEach((m) => { Object.assign(m.userData, { hold: 0, scaleGoal: 1, tint: null }); }));
    W.edgeMixGoal = 1;
    W.edgeMixSpeed = 0.6;
    W.edgeOpacityGoal = 0.38;
    cloud.opacityGoal = 0;
  }

  function caption(html) {
    const el = byId('caption');
    el.classList.remove('on');
    el.innerHTML = html;
    if (html) requestAnimationFrame(() => el.classList.add('on'));
  }

  const lastL = () => W.sizes.length - 1;
  const wide = (speed = 0.05) => shot(new V3(2.5, 0, 0), 58, 0.3, 1.2, speed);
  const outShot = () => shot(new V3(layerX(lastL()) - 6, 0, 0), 30, -0.3, 1.25, 0.02);
  const all = (fn) => W.neurons.forEach((layer, L) => layer.forEach((_, i) => fn(L, i)));
  const sparkEdges = () => { W.edgeOpacity = 0.75; };
  const lbl = (text, pos, opts) => addLabel(stepFx, text, pos, opts);

  function fan(fromL, toL, i, opts) {
    W.pos[toL].forEach((p, j) => spawn(W.pos[fromL][i], p, { ...opts, arrive: () => flash(toL, j, 0.7) }));
  }

  function transitionWave(L, { color = C.fwd, count = 60, dur = 1, back = false } = {}) {
    W.strongest[L].slice(0, count).forEach((e) => {
      const a = W.pos[L][e.i], b = W.pos[L + 1][e.j];
      spawn(back ? b : a, back ? a : b, { delay: rnd() * 0.35, dur, color, size: 0.75,
        arrive: () => (back ? flash(L, e.i, 0.8) : flash(L + 1, e.j, 0.9)) });
    });
  }

  function runPath(out, color, { delay = 0, size = 0.8, hop = 0.45, onEnd } = {}) {
    const path = [W.pos[0][Math.floor(rnd() * W.sizes[0])]];
    for (let l = 1; l < lastL(); l++) path.push(W.pos[l][Math.floor(rnd() * W.sizes[l])]);
    path.push(W.pos[lastL()][out]);
    const go = (h) => spawn(path[h], path[h + 1], { dur: hop, color, size,
      arrive: () => (h + 2 < path.length ? go(h + 1) : (flash(lastL(), out, 0.8), onEnd && onEnd())) });
    later(delay * 1000, () => go(0), stepTimers);
  }

  function tubeOf(L, i, j, color, r = 0.12) {
    return tube(W.pos[L][i], W.pos[L + 1][j], r, color);
  }

  const SCENES = {
    network: (d) => { wide(0.06); caption(`The trained network <b>${d.config.layer_sizes.join(' → ')}</b>. Each sphere is a neuron coloured by its activation on example #${d.example.index}; each line is a weight (<b style="color:#ff8a7a">red</b> positive, <b style="color:#7fa6ff">blue</b> negative).`); },
    classes: (d) => {
      shot(CLOUD(), 30, 0.2, 1.25, 0.04);
      cloudLayout('blob', []);
      cloud.opacityGoal = 1;
      const c = CLOUD();
      addLabel(fx, `${d.dataset.B} benign`, c.clone().add(new V3(-4, 8.5, 0)), { color: '#3fd1b5' });
      addLabel(fx, `${d.dataset.M} malignant`, c.clone().add(new V3(5, 8.5, 0)), { color: '#ff8a5c' });
      caption('<b>data.csv</b>: every point is one patient. Teal: benign, orange: malignant.');
    },
    split: () => {
      shot(CLOUD().add(new V3(0, -2, 0)), 34, 0.25, 1.3, 0.04);
      cloudLayout('blob', []);
      cloud.opacityGoal = 1;
      caption('Stratified split: each class is cut separately, so both parts keep ≈ 37% malignant.');
    },
    normalize: (d) => {
      shot(CLOUD().add(new V3(9, -1, 0)), 36, 0.3, 1.25, 0.03);
      cloudLayout('raw', ['B', 'M'], true);
      cloud.opacityGoal = 1;
      caption(`Example #${d.example.index} is normalised with the training mean and std, then fed to the 30 input neurons.`);
    },
    init: (d) => { wide(0.05); caption(`Before training: ${d.init.name} draws every weight at random.`); },
    neuron: (d) => {
      const j = d.forward.layers[0].neuron;
      shot(W.pos[1][j].clone().add(new V3(-8, 0, 0)), 34, 0.18, 1.25, 0.02);
      W.edgeOpacityGoal = 0.05;
      W.neurons[1][j].userData.hold = 0.5;
      caption(`Inside neuron ${j} of hidden layer 1.`);
    },
    activation: (d) => {
      const j = d.forward.layers[0].neuron;
      shot(W.pos[1][j].clone().add(new V3(5, 0, 0)), 30, 0.22, 1.25, 0.02);
      W.edgeOpacityGoal = 0.08;
      caption(`The sum goes through ${d.forward.activation}.`);
    },
    matrix: (d) => {
      wide(0.04);
      d.config.layer_sizes.slice(1).forEach((n, l) => {
        const L = l + 1;
        addLabel(fx, L === lastL() ? `Z${L} = A${L - 1}·W${L} + b${L}` : `A${L} = ${d.forward.activation}(A${L - 1}·W${L} + b${L})`,
          new V3((layerX(L - 1) + layerX(L)) / 2, -9.5, 0), { size: 0.95, color: '#c9d4f5' });
      });
      caption('Feedforward: the whole layer at once, as a matrix product.');
    },
    softmax: () => { outShot(); caption('Softmax turns the two raw scores into probabilities. Sphere size = probability.'); },
    logloss: (d) => {
      outShot();
      W.neurons[lastL()].forEach((m, i) => { m.userData.scaleGoal = 0.45 + 1.6 * d.loss.p[i]; });
      caption('The loss measures the gap between the prediction and the target.');
    },
    'bf-out': () => { shot(new V3(layerX(lastL()) - 9, 0, 0), 34, -0.3, 1.25, 0.02); caption('Backpropagation starts at the output and flows back along the same weights.'); },
    'bf-weight': (d) => {
      const L = lastL(), a = W.pos[L - 1][d.backward.k], b = W.pos[L][1];
      shot(a.clone().add(b).multiplyScalar(0.5), 26, 0.22, 1.25, 0.02);
      W.edgeOpacityGoal = 0.07;
      fx.add(tubeOf(L - 1, d.backward.k, 1, C.warm));
      caption(`The yellow line is weight w<sub>${d.backward.k},M</sub>.`);
    },
    'bf-hidden': (d) => {
      const h = W.pos[lastL() - 1][d.backward.k];
      shot(h.clone().add(new V3(-5, 0, 0)), 32, -0.22, 1.25, 0.02);
      W.edgeOpacityGoal = 0.08;
      caption(`Hidden neuron ${d.backward.k} of the last hidden layer.`);
    },
    descent: (d) => {
      const L = lastL(), g = d.descent, a = W.pos[L - 1][g.k], b = W.pos[L][1];
      shot(a.clone().add(b).multiplyScalar(0.5), 26, 0.2, 1.2, 0.02);
      W.edgeOpacityGoal = 0.08;
      caption('Gradient descent on the weight we just differentiated.');
    },
    batches: (d) => { wide(0.04); caption(`${d.training.per_epoch} batches of ${d.training.batch} per epoch, ${d.training.epochs} epochs.`); },
    curves: () => { wide(0.06); caption('Training replayed epoch by epoch.'); },
    adam: () => { wide(0.04); caption('Adam and early stopping (bonuses).'); },
    save: () => { shot(new V3(0, 0, 0), 82, 0.6, 1.1, 0.03); caption('One file holds the whole network.'); },
    confusion: (d) => { wide(0.03); caption(`The ${d.predict.rows} validation examples run through the network.`); },
    pipeline: () => { wide(0.08); caption('Forward, loss, backward, update — thousands of times.'); },
  };

  const STEPS = {
    net: () => { every(3400, () => forwardWave(), stepTimers); caption('<b>P = f(x)</b>: the example flows from the 30 inputs to the 2 outputs.'); },
    learn: () => {
      every(3600, () => { forwardWave({ step: 0.55 }); later(1700, () => { backwardWave({ step: 0.45 }); later(1500, sparkEdges, stepTimers); }, stepTimers); }, stepTimers);
      caption('Learning: forward (blue), error back (red), then every weight moves a little (the lines flash).');
    },

    shape: (d) => {
      every(1400, () => { cloud.points.material.size = 0.95; }, stepTimers);
      lbl(`X: ${d.dataset.rows} × ${d.dataset.features}`, CLOUD().add(new V3(0, -8.5, 0)), { color: '#ffc04d' });
    },
    label: () => {
      const c = CLOUD();
      lbl('y = 0', c.clone().add(new V3(-4, -8.5, 0)), { color: '#3fd1b5', size: 1.3 });
      lbl('y = 1', c.clone().add(new V3(5, -8.5, 0)), { color: '#ff8a5c', size: 1.3 });
    },
    onehot: (d) => {
      const out = d.example.label === 'M' ? 1 : 0;
      every(2600, () => spawn(CLOUD(), W.pos[lastL()][out], { dur: 2, size: 2.2, color: out ? C.m : C.b, curve: 6, arrive: () => flash(lastL(), out, 1) }), stepTimers);
      lbl(`Y = [${out ? '0, 1' : '1, 0'}]`, W.pos[lastL()][out].clone().add(new V3(0, 3, 0)), { color: '#ffc04d' });
      W.neurons[lastL()][out].userData.hold = 0.6;
    },

    splitB: (d) => { cloudLayout('split', ['B']); lbl(`B: ${d.split.valid.B} → validation`, CLOUD().add(new V3(-6, -13, 0)), { color: '#3fd1b5', size: 0.95 }); },
    splitM: (d) => { cloudLayout('split', ['B', 'M']); lbl(`M: ${d.split.valid.M} → validation`, CLOUD().add(new V3(6, -13, 0)), { color: '#ff8a5c', size: 0.95 }); },
    splitTrain: (d) => {
      cloudLayout('split', ['B', 'M']);
      lbl(`training · ${d.split.train.rows}`, CLOUD().add(new V3(0, 11, 0)), { color: '#8fb3ff' });
      lbl(`validation · ${d.split.valid.rows}`, CLOUD().add(new V3(0, -16, 0)), { color: '#ffc04d' });
    },

    mean: () => {
      const ctr = CLOUD().add(new V3(5, 4.5, 0));
      const h = halo(ctr, C.warm, 3);
      h.userData.breathe = 3;
      stepFx.add(h);
      lbl('μ', ctr.clone().add(new V3(0, 2, 0)), { color: '#ffc04d', size: 1.6 });
    },
    std: () => {
      const ctr = CLOUD().add(new V3(5, 4.5, 0));
      const ring = new THREE.Mesh(new THREE.TorusGeometry(1, 0.04, 8, 64), new THREE.MeshBasicMaterial({ color: C.warm, transparent: true, opacity: 0.8 }));
      ring.position.copy(ctr);
      ring.scale.set(13, 5.5, 1);
      stepFx.add(ring);
      lbl('± σ', ctr.clone().add(new V3(13.5, 0, 0)), { color: '#ffc04d', size: 1.3 });
    },
    z1: () => {
      wipe(stepFx);
      cloudLayout('split', ['B', 'M']);
      lbl('x′ = (x − μ) / σ', CLOUD().add(new V3(0, 11.5, 0)), { color: '#42e0c3' });
    },
    z2: (d) => {
      const f = d.normalize[0];
      every(3200, () => spawn(CLOUD().add(new V3(0, -8.5, 0)), new V3(layerX(0), 0, 0), { dur: 1.4, size: 2.4, color: C.warm, curve: 4,
        arrive: () => W.neurons[0].forEach((_, i) => later(i * 35, () => flash(0, i, 1), stepTimers)) }), stepTimers);
      lbl(`${f.name}: ${fmt(f.x)} → ${fmt(f.z)}`, new V3(layerX(0), -9, 0), { color: '#ffc04d', size: 1 });
    },

    params: (d) => {
      every(2400, () => W.sizes.forEach((n, L) => later(L * 450, () => W.neurons[L].forEach((_, i) => flash(L, i, 1)), stepTimers)), stepTimers);
      d.init.layers.forEach((p, l) => lbl(`${p.n_in}×${p.n_out} + ${p.n_out} = ${p.params}`, new V3((layerX(l) + layerX(l + 1)) / 2, -9.5, 0), { size: 0.95, color: '#ffc04d' }));
      lbl(`${d.init.total.toLocaleString('en')} parameters`, new V3(0, 13, 0), { color: '#ffc04d' });
    },
    bound: (d) => {
      W.edgeMix = 0;
      W.edgeMixGoal = 0;
      W.edgeOpacityGoal = 0.4;
      every(420, randomizeInit, stepTimers);
      lbl(`W ~ U(−${fmt(d.init.bound, 3)}, +${fmt(d.init.bound, 3)})`, new V3(0, -11, 0), { color: '#ffc04d' });
    },
    bias0: () => {
      clearList(stepTimers);
      W.edgeMixGoal = 0;
      all((L, i) => { if (L > 0) W.neurons[L][i].userData.tint = new THREE.Color(0x5a6380); });
      lbl('b = 0 everywhere', new V3(0, -13.5, 0), { color: '#c9d4f5' });
    },

    sum: (d) => {
      const Lf = d.forward.layers[0], j = Lf.neuron, target = W.pos[1][j];
      const A = W.world.layers[0].A, Wm = W.world.layers[1].W;
      let max = 1e-8;
      A.forEach((a, i) => { max = Math.max(max, Math.abs(a * Wm[i][j])); });
      const pos = [], cols = [];
      A.forEach((a, i) => {
        const p = W.pos[0][i];
        pos.push(p.x, p.y, p.z, target.x, target.y, target.z);
        const col = weightRgb(a * Wm[i][j], max);
        cols.push(...col, ...col);
      });
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      geo.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
      stepFx.add(new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.95 })));
      Lf.terms.forEach((t, n) => {
        W.neurons[0][t.k].userData.hold = 0.8;
        lbl(`a${t.k}·w = ${fmt(t.a, 2)}×${fmt(t.w, 2)} = ${fmt(t.p, 3)}`, W.pos[0][t.k].clone().add(new V3(-1, 1.3 + n * 0.2, 0)), { size: 0.8, color: t.p >= 0 ? '#ff9c8c' : '#8fb3ff' });
      });
      lbl(`z = Σ a·w + b = ${fmt(Lf.z)}`, target.clone().add(new V3(0, 2, 0)), { color: '#ffc04d' });
      every(2400, () => A.forEach((a, i) => spawn(W.pos[0][i], target, {
        delay: rnd() * 0.3, dur: 1.1, size: 0.35 + 1.2 * Math.abs(a * Wm[i][j]) / max,
        color: a * Wm[i][j] >= 0 ? 0xff8a7a : 0x7fa6ff, arrive: () => flash(1, j, 1) })), stepTimers);
      caption('Every input travels along its weight to the neuron; bigger dots = bigger a·w. They add up to z.');
    },
    zmat: (d) => {
      wipe(stepFx);
      W.edgeOpacityGoal = 0.38;
      every(2000, () => transitionWave(0, { count: 200, dur: 1.1 }), stepTimers);
      lbl(`Z = A·W + b : all ${d.forward.layers[0].n_out} neurons at once`, new V3(layerX(0) + LX / 2, 11, 0), { color: '#ffc04d' });
      caption('The same sum for all neurons of the layer at once: one matrix product.');
    },

    act: (d) => {
      const Lf = d.forward.layers[0], j = Lf.neuron, p = W.pos[1][j];
      W.neurons[1][j].userData.hold = 1;
      const h = halo(p, C.accent2, 4);
      h.userData.breathe = 4;
      stepFx.add(h);
      lbl(`${d.forward.activation}(${fmt(Lf.z)}) = ${fmt(Lf.a)}`, p.clone().add(new V3(0, 2.2, 0)), { color: '#42e0c3' });
      every(2000, () => fan(1, 2, j, { dur: 1, size: 0.5 + Lf.a, color: C.accent2, delay: 0.2 }), stepTimers);
      caption(`a = ${fmt(Lf.a)} leaves the neuron towards every neuron of the next layer.`);
    },
    actLayer: () => {
      wipe(stepFx);
      every(2600, () => W.neurons[1].forEach((_, i) => later(i * 50, () => { flash(1, i, 1); fan(1, 2, i, { dur: 0.9, size: 0.4, color: C.accent2 }); }, stepTimers)), stepTimers);
      caption('Every neuron of the layer applies the activation and passes its value on.');
    },

    loop: () => { every(3000, () => forwardWave({ per: 60 }), stepTimers); },
    smMax: (d) => {
      const sm = d.forward.softmax, k = sm.z[1] >= sm.z[0] ? 1 : 0;
      W.neurons[lastL()][k].userData.hold = 0.8;
      lbl(`max z = ${fmt(sm.max)}`, W.pos[lastL()][k].clone().add(new V3(0, k ? 3 : -3, 0)), { color: '#ffc04d' });
    },
    smExp: (d) => {
      const sm = d.forward.softmax, L = lastL();
      every(2400, () => transitionWave(L - 1, { count: 48, dur: 1 }), stepTimers);
      lbl(`e^(z−max) = ${fmt(sm.exp[0])}`, W.pos[L][0].clone().add(new V3(5, 0, 0)), { size: 0.9, color: '#c9d4f5' });
      lbl(`e^(z−max) = ${fmt(sm.exp[1])}`, W.pos[L][1].clone().add(new V3(5, 0, 0)), { size: 0.9, color: '#c9d4f5' });
    },
    smP: (d) => {
      const sm = d.forward.softmax, L = lastL();
      W.neurons[L][0].userData.scaleGoal = 0.45 + 1.6 * sm.p[0];
      W.neurons[L][1].userData.scaleGoal = 0.45 + 1.6 * sm.p[1];
      lbl(`P(B) = ${fmt(sm.p[0], 3)}`, W.pos[L][0].clone().add(new V3(0, -3.2, 0)), { color: '#3fd1b5', size: 1.2 });
      lbl(`P(M) = ${fmt(sm.p[1], 3)}`, W.pos[L][1].clone().add(new V3(0, 3.8, 0)), { color: '#ff8a5c', size: 1.2 });
      caption('The size of each output sphere is now its probability.');
    },

    cce: (d) => {
      const L = lastL(), y = d.loss.y;
      const ghost = new THREE.Mesh(new THREE.SphereGeometry(1.05 * 2.05, 24, 16), new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true, transparent: true, opacity: 0.25 }));
      ghost.position.copy(W.pos[L][y]);
      ghost.userData.spin = 0.4;
      stepFx.add(ghost);
      lbl(`target: P(${d.example.label}) = 1`, W.pos[L][y].clone().add(new V3(0, 4.2, 0)), { size: 0.95 });
      lbl(`L = −log ${fmt(d.loss.p[y], 3)} = ${fmt(d.loss.cce)}`, W.pos[L][y].clone().add(new V3(0, y ? -3.6 : 3.6, 0)), { color: '#ff7b7b' });
      caption('The wireframe is the target (probability 1). The gap to the real sphere is the loss.');
    },
    bce1: (d) => {
      every(1600, () => flash(lastL(), 1, 1), stepTimers);
      lbl(`E = ${fmt(d.loss.bce)} (same)`, W.pos[lastL()][1].clone().add(new V3(6, 0, 0)), { color: '#ffc04d' });
    },
    lossMean: (d) => {
      every(3200, () => { for (let k = 0; k < d.config.batch_size; k++) runPath(rnd() < 0.37 ? 1 : 0, C.fwd, { delay: k * 0.12 }); }, stepTimers);
      caption(`A batch of ${d.config.batch_size} examples: the loss is the average of their losses.`);
    },

    dOut: (d) => {
      const L = lastL(), bk = d.backward;
      W.neurons[L].forEach((m) => { m.userData.tint = new THREE.Color(C.back); m.userData.hold = 0.6; });
      lbl(`δB = ${fmt(bk.P[0], 3)} − ${bk.Y[0]} = ${fmt(bk.dZ[0])}`, W.pos[L][0].clone().add(new V3(0, -2.8, 0)), { color: '#ff7b7b' });
      lbl(`δM = ${fmt(bk.P[1], 3)} − ${bk.Y[1]} = ${fmt(bk.dZ[1])}`, W.pos[L][1].clone().add(new V3(0, 2.8, 0)), { color: '#ff7b7b' });
      every(1500, () => W.neurons[L].forEach((_, i) => flash(L, i, 1)), stepTimers);
      caption('The error at the output: P − Y.');
    },
    dAvg: () => {
      every(2200, () => transitionWave(lastL() - 1, { color: C.back, count: 48, dur: 1.1, back: true }), stepTimers);
      caption('The error flows back along the same weights, in the opposite direction.');
    },

    dW1: (d) => {
      const L = lastL(), bk = d.backward, a = W.pos[L - 1][bk.k], b = W.pos[L][1];
      W.neurons[L - 1][bk.k].userData.hold = 0.8;
      W.neurons[L][1].userData.tint = new THREE.Color(C.back);
      lbl(`∂L/∂w = ${fmt(bk.a_k, 3)} × ${fmt(bk.dZ[1])} = ${fmt(bk.dW_k1)}`, a.clone().add(b).multiplyScalar(0.5).add(new V3(0, 2, 0)), { color: '#ffc04d' });
      every(1800, () => { spawn(a, b, { dur: 1.2, color: C.fwd, size: 1.2 }); spawn(b, a, { dur: 1.2, color: C.back, size: 1.2, delay: 0.2 }); }, stepTimers);
      caption(`What came in (a, blue) × the error that came back (δ, red) = the gradient of the yellow weight.`);
    },
    dWall: () => {
      W.edgeOpacityGoal = 0.25;
      every(2200, () => { transitionWave(lastL() - 1, { color: C.warm, count: 48, dur: 0.9, back: true }); later(900, sparkEdges, stepTimers); }, stepTimers);
      caption('dW = Aᵀ·δ: all 48 weights of the output layer get their gradient at once.');
    },

    dA: (d) => {
      const L = lastL(), bk = d.backward, h = W.pos[L - 1][bk.k];
      W.neurons[L - 1][bk.k].userData.tint = new THREE.Color(C.back);
      W.neurons[L - 1][bk.k].userData.hold = 0.9;
      every(2000, () => W.pos[L].forEach((p) => spawn(p, h, { dur: 1, color: C.back, size: 1.2 })), stepTimers);
      lbl(`dA = Σ δ·w = ${fmt(bk.dA_k)}`, h.clone().add(new V3(0, 2.4, 0)), { size: 0.95, color: '#ff9c8c' });
    },
    deriv: (d) => {
      const bk = d.backward, h = W.pos[lastL() - 1][bk.k];
      const g = halo(h, C.warm, 4);
      g.userData.breathe = 4;
      stepFx.add(g);
      lbl(`f′(z) = ${fmt(bk.deriv)}`, h.clone().add(new V3(4.5, 0, 0)), { size: 0.95, color: '#ffc04d' });
    },
    dZk: (d) => {
      const L = lastL(), bk = d.backward, h = W.pos[L - 1][bk.k];
      lbl(`δ = ${fmt(bk.dA_k)} × ${fmt(bk.deriv)} = ${fmt(bk.dZ_k)}`, h.clone().add(new V3(0, -2.4, 0)), { size: 0.95, color: '#ff7b7b' });
      every(2200, () => fan(L - 1, L - 2, bk.k, { dur: 1.1, color: C.back, size: 0.6 }), stepTimers);
      caption('The hidden neuron passes its error further back: the same rule, layer after layer.');
    },

    wStep: (d) => {
      const L = lastL(), g = d.descent, a = W.pos[L - 1][g.k], b = W.pos[L][1], mid = a.clone().add(b).multiplyScalar(0.5);
      const run = () => {
        wipe(stepFx);
        const t = tubeOf(L - 1, g.k, 1, g.w < 0 ? 0x5b9dff : 0xff6b6b, 0.13);
        stepFx.add(t);
        lbl(`w = ${fmt(g.w)}`, mid.clone().add(new V3(0, 2, 0)), { color: '#8fb3ff' });
        later(1100, () => {
          spawn(b, a, { dur: 1, color: C.warm, size: 1.6 });
          lbl(`− ${g.lr} × ${fmt(g.grad)}`, mid.clone().add(new V3(0, -1.8, 0)), { size: 0.9, color: '#ffc04d' });
        }, stepTimers);
        later(2300, () => {
          t.material.color.set(g.w_new < 0 ? 0x5b9dff : 0xff6b6b);
          stepFx.add(halo(mid, C.warm, 5));
          lbl(`w′ = ${fmt(g.w_new)}`, mid.clone().add(new V3(0, 3.6, 0)), { color: '#42e0c3' });
        }, stepTimers);
      };
      every(5200, run, stepTimers);
      caption('The weight steps against its gradient — here its sign flips from blue (negative) to red (positive).');
    },
    bStep: () => {
      every(1800, () => { all((L, i) => { if (L > 0) later(rnd() * 600, () => flash(L, i, 0.7), stepTimers); }); sparkEdges(); }, stepTimers);
      caption('All weights and biases of all layers take their step at the same time.');
    },
    lossDrop: (d) => {
      const g = d.descent;
      every(3000, () => forwardWave({ step: 0.5 }), stepTimers);
      W.neurons[lastL()][1].userData.scaleGoal = 1.25;
      lbl(`loss ${fmt(g.loss_before)} → ${fmt(g.loss_after)}`, W.pos[lastL()][1].clone().add(new V3(0, 3.6, 0)), { color: '#42e0c3' });
      caption('After the step the same example gives a higher P(M): the loss is smaller.');
    },

    shuffle: () => {
      every(300, () => { for (let k = 0; k < 8; k++) flash(0, Math.floor(rnd() * W.sizes[0]), 1); }, stepTimers);
      caption('Shuffling: each batch takes different examples every epoch.');
    },
    perEpoch: (d) => {
      const t = d.training;
      let k = 0, tag = null;
      every(1400, () => {
        k++;
        forwardWave({ step: 0.35, per: 20 });
        if (tag) { stepFx.remove(tag); dispose(tag); }
        tag = lbl(`batch ${((k - 1) % t.per_epoch) + 1} / ${t.per_epoch}`, new V3(0, 13, 0), { color: '#c9d4f5' });
      }, stepTimers);
    },
    updates: (d) => {
      const t = d.training;
      wipe(stepFx);
      let k = 0, tag = null;
      every(2900, () => {
        k++;
        forwardWave({ step: 0.55 });
        backwardWave({ delay: 1.55, step: 0.4 });
        later(2700, sparkEdges, stepTimers);
        if (tag) { stepFx.remove(tag); dispose(tag); }
        tag = lbl(`update ${k} of ${t.updates.toLocaleString('en')}`, new V3(0, 13, 0), { color: '#c9d4f5' });
      }, stepTimers);
      caption('One update = forward (blue) → loss → backward (red) → step (lines flash).');
    },

    trainLoss: (d) => {
      const t = d.training;
      const run = () => {
        W.edgeMix = 0;
        W.edgeMixGoal = 1;
        W.edgeMixSpeed = 0.13;
        W.edgeOpacityGoal = 0.3;
        randomizeInit();
        let tag = null;
        for (let s = 0; s <= 30; s++) {
          later(s * 260, () => {
            const e = Math.max(1, Math.round((s / 30) * t.epochs));
            if (tag) { stepFx.remove(tag); dispose(tag); }
            tag = lbl(`epoch ${e} / ${t.epochs} · loss ${fmt(t.loss[e - 1])}`, new V3(0, 13, 0), { color: '#8fb3ff' });
          }, stepTimers);
        }
      };
      every(10000, run, stepTimers);
      every(1500, () => forwardWave({ step: 0.45, per: 20 }), stepTimers);
      caption('The weights morph from their random start to their learned values while the loss falls.');
    },
    valLoss: (d) => {
      const t = d.training;
      clearList(stepTimers);
      wipe(stepFx);
      W.edgeMixGoal = 1;
      every(2000, () => forwardWave({ step: 0.45, per: 30, color: C.warm }), stepTimers);
      lbl(`val_loss ${fmt(t.val_loss[0])} → ${fmt(t.val_loss[t.val_loss.length - 1])} · best epoch ${t.best_epoch}`, new V3(0, 13, 0), { color: '#ffc04d' });
      caption('After every epoch the validation examples (orange) are only measured, never learned from.');
    },

    adamM: () => { every(1600, () => transitionWave(Math.floor(rnd() * lastL()), { color: C.accent2, count: 40, dur: 0.8, back: true }), stepTimers); },
    adamV: () => { every(1200, () => { randomizeInit(); W.edgeMix = 0.85; }, stepTimers); },
    adamStep: () => {
      clearList(stepTimers);
      W.edgeMixGoal = 1;
      every(2600, () => { forwardWave({ step: 0.5 }); backwardWave({ delay: 1.4, step: 0.4, color: C.accent2 }); later(2600, sparkEdges, stepTimers); }, stepTimers);
      lbl('step = η · m̂ / (√v̂ + ε) — one step size per weight', new V3(0, 13, 0), { color: '#42e0c3' });
    },
    early: (d) => {
      every(2400, () => all((L, i) => later(L * 250, () => flash(L, i, 1), stepTimers)), stepTimers);
      lbl(`restore the weights of epoch ${d.training.best_epoch}`, new V3(0, -11, 0), { color: '#ffc04d' });
    },

    save: (d) => {
      const box = new THREE.Box3().setFromObject(W.edgeMesh).expandByScalar(3);
      stepFx.add(new THREE.Box3Helper(box, 0x42e0c3));
      lbl('saved_model.npz', new V3(0, box.max.y + 2.5, 0), { color: '#42e0c3', size: 1.5 });
      d.save.arrays.filter((a) => a.name.startsWith('W')).forEach((a, l) => lbl(`${a.name}: ${a.shape.join('×')}`, new V3((layerX(l) + layerX(l + 1)) / 2, box.min.y - 2, 0), { size: 0.95 }));
      every(3000, () => all((L, i) => later(L * 350 + i * 12, () => flash(L, i, 1), stepTimers)), stepTimers);
    },
    load: () => {
      clearList(stepTimers);
      const run = () => {
        all((L, i) => { W.neurons[L][i].userData.scaleGoal = 0.05; });
        W.edgeOpacityGoal = 0;
        all((L, i) => later(600 + L * 400 + i * 15, () => { W.neurons[L][i].userData.scaleGoal = 1; flash(L, i, 1); }, stepTimers));
        later(2200, () => { W.edgeOpacityGoal = 0.38; }, stepTimers);
      };
      every(4500, run, stepTimers);
      caption('MLP.load rebuilds the same layers, then puts the weights back.');
    },

    bceTerms: (d) => {
      const L = lastL();
      d.predict.terms.forEach((tm, k) => {
        const out = tm.p >= 0.5 ? 1 : 0;
        every(3600, () => runPath(out, tm.y ? C.m : C.b, { delay: k * 0.9, size: 1.6, hop: 0.6 }), stepTimers);
        lbl(`${tm.y ? 'M' : 'B'} · p = ${fmt(tm.p, 3)} → ${fmt(tm.term, 3)}`, W.pos[L][out].clone().add(new V3(6, (out ? 2 : -2) + (k - 1) * 1.3, 0)), { size: 0.85, color: tm.y ? '#ff8a5c' : '#3fd1b5' });
      });
      caption('Three examples: two sure and correct (tiny loss), and the worst one (big loss).');
    },
    bceMean: (d) => {
      const m = d.predict.metrics;
      clearList(stepTimers);
      wipe(stepFx);
      const groups = [[m.tn, C.b, 0], [m.fp, C.b, 1], [m.fn, C.m, 0], [m.tp, C.m, 1]];
      every(8000, () => {
        let n = 0;
        groups.forEach(([count, color, out]) => { for (let k = 0; k < count; k++) runPath(out, color, { delay: (n++ / d.predict.rows) * 5.5 + rnd() * 0.4 }); });
      }, stepTimers);
      lbl(`binary cross-entropy ${fmt(d.predict.bce)}`, new V3(0, 13, 0), { color: '#ffc04d' });
      caption(`All ${d.predict.rows} validation examples. Colour = true class, destination = prediction.`);
    },
    metrics: (d) => {
      const m = d.predict.metrics, L = lastL();
      lbl(`predicted B: ${m.tn} ✓ · ${m.fn} ✗`, W.pos[L][0].clone().add(new V3(3, -3.2, 0)), { color: '#3fd1b5' });
      lbl(`predicted M: ${m.tp} ✓ · ${m.fp} ✗`, W.pos[L][1].clone().add(new V3(3, 5.2, 0)), { color: '#ff8a5c' });
    },

    pFwd: () => { every(2600, () => forwardWave(), stepTimers); },
    pLoss: () => { clearList(stepTimers); every(1500, () => W.neurons[lastL()].forEach((_, i) => flash(lastL(), i, 1)), stepTimers); },
    pBack: () => { clearList(stepTimers); every(2600, () => backwardWave(), stepTimers); },
    pStep: () => { clearList(stepTimers); every(3000, () => { forwardWave(); backwardWave({ delay: 1.6, step: 0.45 }); later(3000, sparkEdges, stepTimers); }, stepTimers); },
  };
  STEPS.layer0 = () => { every(2000, () => transitionWave(0, { count: 80 }), stepTimers); };
  for (let L = 1; L < 8; L++) STEPS[`layer${L}`] = () => { clearList(stepTimers); every(2000, () => transitionWave(L, { count: L === 2 ? 48 : 80 }), stepTimers); };

  function effectKey(s) {
    if (s.visual !== 'backflow') return s.visual;
    if (/output/i.test(s.title)) return 'bf-out';
    if (/one weight/i.test(s.title)) return 'bf-weight';
    return 'bf-hidden';
  }

  let current = -1;
  window.TOUR_HOOKS = {
    noVisual: true,
    codeDock: () => byId('codeDock'),
    async load(tour) {
      W.tour = tour;
      const r = await fetch(`/api/world?index=${tour.example.index}`);
      build(await r.json());
      resize();
      rig.target.set(0, 0, 0);
      rig.dist = 90;
      requestAnimationFrame(frame);
      const toggle = () => { document.body.classList.toggle('nocode'); resize(); };
      document.addEventListener('keydown', (e) => { if (e.key.toLowerCase() === 'c') toggle(); });
      byId('codeToggle').addEventListener('click', toggle);
    },
    slide(i, s, d) {
      current = i;
      reset();
      resize();
      const fn = SCENES[effectKey(s)];
      if (fn) fn(d);
    },
    step(i, k, f, replay) {
      if (i !== current || !f || !f.id) return;
      const fn = STEPS[f.id];
      if (!fn) return;
      clearList(stepTimers);
      if (replay) wipe(stepFx);
      fn(W.tour);
    },
  };
})();
