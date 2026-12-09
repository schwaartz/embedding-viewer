// Fishstick · Persona Sea — swim through an embedding space of personas.
import * as THREE from 'three';

const $ = (s) => document.querySelector(s);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const api = async (path, body) => {
  const res = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
  return res.json();
};

// ---------------------------------------------------------------------------
// Scene
// ---------------------------------------------------------------------------
const FOG = new THREE.Color('#05293a');
const canvas = $('#sea');
let renderer;
try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true }); } catch (err) {
  $('#loading-text').textContent = 'This browser cannot create a WebGL context, so the sea cannot be drawn. Try Chrome/Firefox with hardware acceleration on.';
  throw err;
}
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, 1, 0.1, 2000);
const clock = new THREE.Clock();

// Backdrop: a big inverted sphere with a vertical gradient (light from the surface).
scene.add(new THREE.Mesh(
  new THREE.SphereGeometry(900, 32, 16),
  new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false,
    uniforms: { uTime: { value: 0 } },
    vertexShader: 'varying vec3 vDir; void main(){ vDir = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }',
    fragmentShader: `varying vec3 vDir; uniform float uTime;
      void main(){
        float h = vDir.y;
        vec3 deep = vec3(0.004,0.03,0.05), mid = vec3(0.02,0.16,0.23), top = vec3(0.25,0.62,0.7);
        vec3 c = mix(deep, mid, smoothstep(-0.6, 0.15, h));
        c = mix(c, top, smoothstep(0.35, 1.0, h));
        float rays = pow(max(0., sin(vDir.x*23. + uTime*0.15) * sin(vDir.z*17. - uTime*0.1)), 6.) * smoothstep(0.2, 0.9, h);
        gl_FragColor = vec4(c + rays*0.07, 1.);
      }`,
  }),
));

// Marine snow: drifting particles that give a sense of motion when swimming.
const snow = (() => {
  const n = 5000, pos = new Float32Array(n * 3), seed = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    pos[i * 3] = (Math.random() - 0.5) * 320; pos[i * 3 + 1] = (Math.random() - 0.5) * 220; pos[i * 3 + 2] = (Math.random() - 0.5) * 320;
    seed[i] = Math.random();
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
  const m = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { uTime: { value: 0 }, uPx: { value: renderer.getPixelRatio() } },
    vertexShader: `attribute float aSeed; uniform float uTime; uniform float uPx; varying float vA;
      void main(){
        vec3 p = position;
        p.y = mod(p.y + uTime*(0.4+aSeed*0.8) + 110., 220.) - 110.;
        p.x += sin(uTime*0.2 + aSeed*40.)*2.;
        vec4 mv = modelViewMatrix*vec4(p,1.);
        gl_PointSize = (1.0 + aSeed*2.0) * uPx * 60. / -mv.z;
        vA = (0.25 + 0.5*aSeed) * smoothstep(260., 20., -mv.z);
        gl_Position = projectionMatrix*mv;
      }`,
    fragmentShader: `varying float vA; void main(){ float d = length(gl_PointCoord-.5); gl_FragColor = vec4(vec3(0.7,0.95,1.), vA*smoothstep(.5,.0,d)); }`,
  });
  const pts = new THREE.Points(g, m);
  pts.frustumCulled = false;
  scene.add(pts);
  return m;
})();

// A fish: ellipsoid body + forked tail + dorsal fin, nose along +z.
function fishGeometry() {
  const parts = [];
  const body = new THREE.SphereGeometry(1, 14, 10);
  body.scale(0.2, 0.34, 0.72);
  parts.push(body);
  const tail = new THREE.BufferGeometry();
  const tv = new Float32Array([0, 0, -0.6, 0, 0.38, -1.15, 0, 0.05, -0.95, 0, 0, -0.6, 0, -0.05, -0.95, 0, -0.38, -1.15]);
  tail.setAttribute('position', new THREE.BufferAttribute(tv, 3));
  tail.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(18).map((_, i) => (i % 3 === 0 ? 1 : 0)), 3));
  parts.push(tail);
  const fin = new THREE.BufferGeometry();
  fin.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0.3, 0.2, 0, 0.55, -0.25, 0, 0.28, -0.35]), 3));
  fin.setAttribute('normal', new THREE.BufferAttribute(new Float32Array([1, 0, 0, 1, 0, 0, 1, 0, 0]), 3));
  parts.push(fin);
  const flat = parts.map((p) => (p.index ? p.toNonIndexed() : p));
  const count = flat.reduce((s, p) => s + p.attributes.position.count, 0);
  const pos = new Float32Array(count * 3), nor = new Float32Array(count * 3);
  let o = 0;
  for (const p of flat) { pos.set(p.attributes.position.array, o); nor.set(p.attributes.normal.array, o); o += p.attributes.position.array.length; }
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  return g;
}

// Shared swim path, mirrored in JS (swimPos) for picking, labels and lines.
const SWIM_GLSL = `
  vec3 swimOffset(float t, float ph) {
    float a = t * 0.22 * (0.7 + 0.6 * fract(ph * 7.13)) + ph * 6.2831;
    return vec3(cos(a) * 0.9, sin(a * 1.7 + ph * 3.0) * 0.3, sin(a) * 0.9);
  }`;
const fract = (x) => x - Math.floor(x);
function swimOffset(t, ph, out) {
  const a = t * 0.22 * (0.7 + 0.6 * fract(ph * 7.13)) + ph * 6.2831;
  return out.set(Math.cos(a) * 0.9, Math.sin(a * 1.7 + ph * 3.0) * 0.3, Math.sin(a) * 0.9);
}

const fishMaterial = new THREE.ShaderMaterial({
  // The tail and dorsal fin are single flat triangles: draw both sides, or they vanish when seen
  // from the other side. The fragment shader flips the normal of back faces.
  side: THREE.DoubleSide,
  uniforms: { uTime: { value: 0 }, uMorph: { value: 0 }, uFocus: { value: 0 }, uFog: { value: FOG }, uFogDensity: { value: 0.0075 } },
  vertexShader: `
    attribute vec3 aFrom; attribute vec3 aTo; attribute vec3 aColor; attribute vec3 aColorTo;
    attribute float aPhase; attribute float aState;
    uniform float uTime, uMorph;
    varying vec3 vColor; varying vec3 vN; varying float vState; varying float vDepth; varying float vY; varying vec3 vView;
    ${SWIM_GLSL}
    void main() {
      vec3 anchor = mix(aFrom, aTo, uMorph);
      vec3 off = swimOffset(uTime, aPhase);
      vec3 fwd = normalize(swimOffset(uTime + 0.05, aPhase) - off);
      vec3 right = normalize(cross(vec3(0., 1., 0.), fwd));
      vec3 up = cross(fwd, right);
      float scale = 1.0 + 0.35 * step(0.5, aState) + 0.6 * step(1.5, aState);
      vec3 p = position * scale;
      float tailW = smoothstep(0.0, -1.1, position.z);
      p.x += sin(uTime * 7.0 + aPhase * 30.0 + position.z * 3.0) * 0.18 * tailW * scale;
      vec3 world = anchor + off + right * p.x + up * p.y + fwd * p.z;
      vN = normalize(right * normal.x + up * normal.y + fwd * normal.z);
      vColor = mix(aColor, aColorTo, uMorph);
      vState = aState; vY = world.y;
      vec4 mv = viewMatrix * vec4(world, 1.0);
      vDepth = -mv.z; vView = normalize(cameraPosition - world);
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `
    uniform float uFocus, uFogDensity, uTime; uniform vec3 uFog;
    varying vec3 vColor; varying vec3 vN; varying float vState; varying float vDepth; varying float vY; varying vec3 vView;
    void main() {
      if (vDepth < 2.5) discard;  // don't let fish block the lens
      vec3 n = normalize(vN);
      if (!gl_FrontFacing) n = -n;
      float diff = max(dot(n, normalize(vec3(0.3, 1.0, 0.25))), 0.0);
      float rim = pow(1.0 - abs(dot(n, vView)), 2.5);
      vec3 c = vColor * (0.38 + 0.72 * diff) + vColor * rim * 0.55;
      c *= 0.72 + 0.35 * smoothstep(-70.0, 70.0, vY);
      float lit = step(0.5, vState);
      c += lit * (vColor * 0.5 + vec3(0.25, 0.2, 0.1) * (0.6 + 0.4 * sin(uTime * 4.0)));
      float fog = 1.0 - exp(-uFogDensity * uFogDensity * vDepth * vDepth);
      fog = max(fog, uFocus * (1.0 - lit) * 0.86);
      gl_FragColor = vec4(mix(c, uFog, fog), 1.0);
    }`,
});

// Lure: where a search query "lives" in the sea.
const lure = new THREE.Group();
{
  const core = new THREE.Mesh(new THREE.SphereGeometry(0.7, 20, 14), new THREE.MeshBasicMaterial({ color: '#ffd27a' }));
  const halo = new THREE.Mesh(new THREE.SphereGeometry(2.2, 20, 14), new THREE.MeshBasicMaterial({ color: '#ffb84a', transparent: true, opacity: 0.18, blending: THREE.AdditiveBlending, depthWrite: false }));
  lure.add(core, halo);
  lure.userData.halo = halo;
  lure.visible = false;
  scene.add(lure);
}
const MAX_LINKS = 256;
const linkGeom = new THREE.BufferGeometry();
linkGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAX_LINKS * 6), 3).setUsage(THREE.DynamicDrawUsage));
const linkLines = new THREE.LineSegments(linkGeom, new THREE.LineBasicMaterial({ color: '#ffd27a', transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false }));
linkLines.frustumCulled = false;
scene.add(linkLines);
const MAX_COUPLES = 2000;
const coupleGeom = new THREE.BufferGeometry();
coupleGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAX_COUPLES * 6), 3).setUsage(THREE.DynamicDrawUsage));
const coupleLines = new THREE.LineSegments(coupleGeom, new THREE.LineBasicMaterial({ color: '#ff7eb6', transparent: true, opacity: 0.6, blending: THREE.AdditiveBlending, depthWrite: false }));
coupleLines.frustumCulled = false;
scene.add(coupleLines);

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
const S = {
  seaName: null, fish: [], manifest: null, mesh: null,
  attrs: {}, colorBy: 'school', currentScores: null,
  selected: null, partner: null, hits: [], neighbors: [], lurePos: null,
  showSchoolLabels: true, schoolCenters: [], morph: null, tour: null,
};

// ---------------------------------------------------------------------------
// Colours
// ---------------------------------------------------------------------------
const PALETTE = ['#5ee0e6', '#ffb347', '#ff6f91', '#9b8cff', '#7bd389', '#f9f871', '#4ea3e8', '#ff8a5c', '#c77dff', '#3ddbb0', '#e8c1a0', '#ff5d73', '#a3e635', '#60a5fa', '#f472b6', '#fbbf24', '#34d399', '#a78bfa'];
const FIXED = {
  region: { Flanders: '#f4c542', Wallonia: '#ef5a52', Brussels: '#58a8f0' },
  sex: { Female: '#ff8fb1', Male: '#6fb7ff' },
};
const OTHER = '#56707a';
const AGE_RAMP = ['#47e6d4', '#6aa8ff', '#b07cff', '#ff6fae', '#ffb347'];
const CUR_RAMP = ['#3d6bff', '#5d7590', '#ffb13b'];

function ramp(stops, t) {
  t = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(t));
  return new THREE.Color(stops[i]).lerp(new THREE.Color(stops[i + 1]), t - i);
}

function colorScheme(key) {
  const fish = S.fish;
  if (key === 'school') {
    return { colors: fish.map((f) => new THREE.Color(PALETTE[f.school % PALETTE.length])),
      legend: S.manifest.schools.map((s) => ({ label: s.name, sub: s.size, title: (s.traits || []).join(' · '), color: PALETTE[s.id % PALETTE.length], filter: (f) => f.school === s.id })) };
  }
  if (key === 'age') {
    const ages = fish.map((f) => f.age), lo = Math.min(...ages), hi = Math.max(...ages);
    return { colors: fish.map((f) => ramp(AGE_RAMP, (f.age - lo) / (hi - lo))), ramp: { stops: AGE_RAMP, lo, hi } };
  }
  if (key === 'current') {
    return { colors: S.currentScores.map((z) => ramp(CUR_RAMP, (z + 1) / 2)), ramp: { stops: CUR_RAMP, lo: S.currentLabels[1] || 'less', hi: S.currentLabels[0] } };
  }
  const counts = new Map();
  for (const f of fish) counts.set(f[key], (counts.get(f[key]) || 0) + 1);
  const ranked = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  const map = new Map(ranked.map(([v], i) => [v, FIXED[key]?.[v] || (i < 12 ? PALETTE[i] : OTHER)]));
  return { colors: fish.map((f) => new THREE.Color(map.get(f[key]))),
    legend: ranked.slice(0, 14).map(([v, n]) => ({ label: v ?? 'unknown', sub: n, color: map.get(v), filter: (f) => f[key] === v })) };
}

function applyColors(key, { animate = false } = {}) {
  S.colorBy = key;
  $('#color-by').value = key;
  const { colors, legend, ramp: r } = colorScheme(key);
  const target = animate ? S.attrs.aColorTo : S.attrs.aColor;
  colors.forEach((c, i) => target.setXYZ(i, c.r, c.g, c.b));
  target.needsUpdate = true;
  if (!animate) { S.attrs.aColorTo.copy(S.attrs.aColor); S.attrs.aColorTo.needsUpdate = true; }
  const box = $('#legend');
  box.innerHTML = '';
  if (r) {
    box.append(el('div', 'ramp')); box.lastChild.style.background = `linear-gradient(90deg, ${r.stops.join(',')})`;
    box.append(el('div', 'ends', `<span>${esc(r.lo)}</span><span>${esc(r.hi)}</span>`));
  }
  for (const item of legend || []) {
    const row = el('div', 'item', `<span class="sw" style="background:${item.color}"></span><span>${esc(item.label)}</span><span class="muted" style="margin-left:auto">${item.sub}</span>`);
    row.title = (item.title ? item.title + '\n' : '') + 'Click to highlight';
    row.onclick = () => highlightGroup(item.label, item.filter);
    box.append(row);
  }
}

// ---------------------------------------------------------------------------
// Building the sea
// ---------------------------------------------------------------------------
function buildMesh() {
  if (S.mesh) { scene.remove(S.mesh); S.mesh.geometry.dispose(); }
  const n = S.fish.length;
  const g = fishGeometry();
  g.instanceCount = n;
  const make = (size) => new THREE.InstancedBufferAttribute(new Float32Array(n * size), size);
  const A = { aFrom: make(3), aTo: make(3), aColor: make(3), aColorTo: make(3), aPhase: make(1), aState: make(1) };
  S.fish.forEach((f, i) => {
    A.aFrom.setXYZ(i, ...f.p); A.aTo.setXYZ(i, ...f.p);
    A.aPhase.setX(i, fract(Math.sin(i * 12.9898) * 43758.5453));
  });
  for (const [k, v] of Object.entries(A)) { g.setAttribute(k, v); if (k === 'aState') v.setUsage(THREE.DynamicDrawUsage); }
  S.attrs = A;
  S.mesh = new THREE.Mesh(g, fishMaterial);
  S.mesh.frustumCulled = false;
  scene.add(S.mesh);
}

function computeSchoolCenters() {
  S.schoolCenters = S.manifest.schools.map((s) => {
    const members = S.fish.filter((f) => f.school === s.id);
    const c = new THREE.Vector3();
    for (const f of members) c.add(new THREE.Vector3(...f.p));
    return { ...s, center: c.divideScalar(Math.max(1, members.length)) };
  });
}

async function loadSea(name) {
  const data = await api(`/api/sea/${encodeURIComponent(name)}`);
  const sameFish = S.fish.length === data.fish.length && S.fish.every((f, i) => f.uuid === data.fish[i].uuid);
  clearAll();
  S.seaName = name; S.manifest = data.manifest;
  const m = data.manifest;
  const model = m.model.label || m.model.name.split('/').pop();
  const first = !S.radius;
  fitSea(m.radius || 60);
  if (first) { camera.position.copy(HOME.pos); Object.assign(ctl, anglesTo(HOME.pos, HOME.look)); }
  $('#sea-info').innerHTML = `${m.count} personas · ${esc(m.split)} · <span title="${esc(m.model.name)}${m.model.subfolder ? '/' + esc(m.model.subfolder) : ''}">${esc(model)}</span> · ${esc(m.layout)}`;
  history.replaceState(null, '', `?sea=${encodeURIComponent(name)}`);
  if (sameFish) {
    // Same personas, different model: let the fish swim to their new places.
    S.fish = data.fish;
    S.fish.forEach((f, i) => S.attrs.aTo.setXYZ(i, ...f.p));
    S.attrs.aTo.needsUpdate = true;
    computeSchoolCenters();
    applyColors(S.colorBy === 'current' ? 'school' : S.colorBy, { animate: true });
    S.morph = { start: clock.elapsedTime, duration: 4 };
    caption('The sea reorganises…', `same ${m.count} personas · ${esc(model)} · ${esc(m.layout)} layout`, 4500);
  } else {
    S.fish = data.fish;
    buildMesh();
    computeSchoolCenters();
    applyColors(S.colorBy === 'current' ? 'school' : S.colorBy);
  }
  $('#color-by option[value=current]').disabled = true;
  loadCuriosities();
}

// ---------------------------------------------------------------------------
// Swim controls
// ---------------------------------------------------------------------------
const ctl = { yaw: Math.PI, pitch: -0.12, vel: new THREE.Vector3(), keys: new Set(), fly: null, drag: null };
const HOME = { pos: new THREE.Vector3(0, 18, 118), look: new THREE.Vector3(0, 0, 0) };
function fitSea(radius) {
  S.radius = radius;
  HOME.pos.set(0, radius * 0.3, radius * 1.55);
  // Far fish fade into the deep, but the whole sea stays faintly visible from home.
  fishMaterial.uniforms.uFogDensity.value = 1.1 / (radius * 2.2);
}

function lookDir(yaw, pitch) { return new THREE.Vector3(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)); }
function anglesTo(from, to) {
  const d = to.clone().sub(from).normalize();
  return { yaw: Math.atan2(d.x, d.z), pitch: Math.asin(THREE.MathUtils.clamp(d.y, -1, 1)) };
}
function flyTo(pos, look, duration = 2.2) {
  const a = anglesTo(pos, look);
  let dyaw = a.yaw - ctl.yaw;
  dyaw = Math.atan2(Math.sin(dyaw), Math.cos(dyaw));
  ctl.fly = { t0: clock.elapsedTime, duration, p0: camera.position.clone(), p1: pos.clone(), y0: ctl.yaw, y1: ctl.yaw + dyaw, q0: ctl.pitch, q1: a.pitch };
  ctl.vel.set(0, 0, 0);
}
function flyToward(target, distance = 16, lift = 0) {
  const dir = camera.position.clone().sub(target);
  if (dir.length() < 1e-3) dir.set(0, 0, 1);
  dir.normalize();
  dir.y = Math.max(dir.y, 0.12);
  // `lift` aims above the target so it sits lower on screen, clear of the top panels.
  flyTo(target.clone().add(dir.normalize().multiplyScalar(distance)), target.clone().setY(target.y + lift));
}
function focusPoint() {
  if (S.selected != null) return fishPos(S.selected);
  if (S.lurePos) return S.lurePos.clone();
  return camera.position.clone().add(lookDir(ctl.yaw, ctl.pitch).multiplyScalar(30));
}

canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  ctl.drag = { x: e.clientX, y: e.clientY, moved: 0, button: e.button, pivot: e.button === 2 ? focusPoint() : null };
});
canvas.addEventListener('pointermove', (e) => {
  if (!ctl.drag) { hover(e); return; }
  const dx = e.clientX - ctl.drag.x, dy = e.clientY - ctl.drag.y;
  ctl.drag.x = e.clientX; ctl.drag.y = e.clientY; ctl.drag.moved += Math.abs(dx) + Math.abs(dy);
  if (ctl.drag.moved > 4) canvas.classList.add('dragging');
  ctl.fly = null; stopTour();
  if (ctl.drag.button === 2) {
    // Orbit around the focus point.
    const p = ctl.drag.pivot, off = camera.position.clone().sub(p);
    const sph = new THREE.Spherical().setFromVector3(off);
    sph.theta -= dx * 0.006; sph.phi = THREE.MathUtils.clamp(sph.phi - dy * 0.006, 0.1, Math.PI - 0.1);
    camera.position.copy(p).add(new THREE.Vector3().setFromSpherical(sph));
    Object.assign(ctl, anglesTo(camera.position, p));
  } else {
    ctl.yaw -= dx * 0.004; ctl.pitch = THREE.MathUtils.clamp(ctl.pitch - dy * 0.004, -1.5, 1.5);
  }
});
canvas.addEventListener('pointerup', (e) => {
  const d = ctl.drag; ctl.drag = null; canvas.classList.remove('dragging');
  if (d && d.moved < 5 && d.button === 0) click(e);
});
canvas.addEventListener('wheel', (e) => {
  e.preventDefault(); ctl.fly = null; stopTour();
  ctl.vel.addScaledVector(lookDir(ctl.yaw, ctl.pitch), -Math.sign(e.deltaY) * 9);
}, { passive: false });
addEventListener('keydown', (e) => {
  if (e.target.matches('input, select, textarea')) { if (e.key === 'Escape') e.target.blur(); return; }
  const k = e.key.toLowerCase();
  if (k === '/') { e.preventDefault(); $('#search-input').focus(); return; }
  if (k === 'escape') { clearAll(); return; }
  if (k === 'l') { S.showSchoolLabels = !S.showSchoolLabels; return; }
  if (k === 't') { S.tour ? stopTour() : startTour(); return; }
  if (k === 'h') { stopTour(); flyTo(HOME.pos, HOME.look); return; }
  ctl.keys.add(k);
});
addEventListener('keyup', (e) => ctl.keys.delete(e.key.toLowerCase()));
addEventListener('blur', () => ctl.keys.clear());

function updateControls(dt, t) {
  if (ctl.fly) {
    const f = ctl.fly, u = Math.min(1, (t - f.t0) / f.duration), s = u * u * (3 - 2 * u);
    camera.position.lerpVectors(f.p0, f.p1, s);
    ctl.yaw = f.y0 + (f.y1 - f.y0) * s; ctl.pitch = f.q0 + (f.q1 - f.q0) * s;
    if (u >= 1) ctl.fly = null;
  } else {
    const fwd = lookDir(ctl.yaw, 0), right = new THREE.Vector3(-fwd.z, 0, fwd.x), acc = new THREE.Vector3();
    const K = ctl.keys;
    if (K.has('w') || K.has('arrowup')) acc.add(lookDir(ctl.yaw, ctl.pitch));
    if (K.has('s') || K.has('arrowdown')) acc.sub(lookDir(ctl.yaw, ctl.pitch));
    if (K.has('d') || K.has('arrowright')) acc.add(right);
    if (K.has('a') || K.has('arrowleft')) acc.sub(right);
    if (K.has(' ') || K.has('e')) acc.y += 1;
    if (K.has('c') || K.has('q')) acc.y -= 1;
    if (acc.lengthSq()) { stopTour(); ctl.vel.addScaledVector(acc.normalize(), dt * (K.has('shift') ? 160 : 60)); }
    camera.position.addScaledVector(ctl.vel, dt);
    ctl.vel.multiplyScalar(Math.exp(-dt * 2.6));
  }
  camera.lookAt(camera.position.clone().add(lookDir(ctl.yaw, ctl.pitch)));
}

// ---------------------------------------------------------------------------
// Picking & hovering
// ---------------------------------------------------------------------------
const _tmp = new THREE.Vector3();
function fishPos(i, t = fishMaterial.uniforms.uTime.value, out = new THREE.Vector3()) {
  const m = fishMaterial.uniforms.uMorph.value, A = S.attrs;
  out.set(A.aFrom.getX(i), A.aFrom.getY(i), A.aFrom.getZ(i));
  if (m > 0) out.lerp(_tmp.set(A.aTo.getX(i), A.aTo.getY(i), A.aTo.getZ(i)), m);
  return out.add(swimOffset(t, A.aPhase.getX(i), _tmp));
}
function pick(clientX, clientY) {
  if (!S.fish.length) return null;
  const w = innerWidth, h = innerHeight, v = new THREE.Vector3();
  let best = null, bestScore = Infinity;
  for (let i = 0; i < S.fish.length; i++) {
    fishPos(i, undefined, v);
    const depth = v.distanceTo(camera.position);
    v.project(camera);
    if (v.z > 1 || v.z < -1) continue;
    const sx = (v.x + 1) / 2 * w, sy = (1 - v.y) / 2 * h;
    const r = Math.max(7, 900 / depth);
    const d = Math.hypot(sx - clientX, sy - clientY);
    if (d < r && depth < 260) {
      const score = depth + d * 0.5;
      if (score < bestScore) { bestScore = score; best = i; }
    }
  }
  return best;
}
const tip = $('#tooltip');
function hover(e) {
  const i = pick(e.clientX, e.clientY);
  canvas.classList.toggle('over', i != null);
  if (i == null) { tip.classList.add('hidden'); return; }
  const f = S.fish[i];
  tip.innerHTML = `<b>${esc(f.name)}</b>, ${f.age} · ${esc(f.municipality)}<br><span class="muted">${esc(f.occupation)} · ${esc(f.industry)}</span><br>${esc(f.tagline)}`;
  tip.style.left = Math.min(e.clientX + 16, innerWidth - 340) + 'px';
  tip.style.top = Math.min(e.clientY + 16, innerHeight - 120) + 'px';
  tip.classList.remove('hidden');
}
function click(e) {
  const i = pick(e.clientX, e.clientY);
  if (i == null) return;
  stopTour();
  if (e.shiftKey && S.selected != null && i !== S.selected) between(S.selected, i);
  else select(i);
}

// ---------------------------------------------------------------------------
// Highlighting
// ---------------------------------------------------------------------------
function setStates() {
  const st = S.attrs.aState;
  st.array.fill(0);
  for (const h of S.hits) st.setX(h.id, 1);
  for (const h of S.neighbors) st.setX(h.id, 1);
  if (S.partner != null) st.setX(S.partner, 2);
  if (S.selected != null) st.setX(S.selected, 2);
  for (const i of S.group || []) st.setX(i, 1);
  for (const c of S.couples || []) { if (st.getX(c.a) < 1) st.setX(c.a, 1); if (st.getX(c.b) < 1) st.setX(c.b, 1); }
  st.needsUpdate = true;
  fishMaterial.uniforms.uFocus.value = (S.hits.length || S.neighbors.length || S.group?.length || S.couples?.length || S.selected != null) ? 1 : 0;
}
function highlightGroup(label, filter) {
  clearAll({ keepPanels: false });
  S.group = S.fish.filter(filter).map((f) => f.id);
  setStates();
  const c = new THREE.Vector3();
  for (const i of S.group) c.add(new THREE.Vector3(...S.fish[i].p));
  c.divideScalar(Math.max(1, S.group.length));
  flyToward(c, (S.radius || 60) * 0.7);
  caption(label, `${S.group.length} fish`, 2500);
}
function clearAll({ keepPanels = false } = {}) {
  S.selected = null; S.partner = null; S.hits = []; S.neighbors = []; S.group = []; S.lurePos = null; S.couples = [];
  lure.visible = false;
  if (S.attrs.aState) setStates();
  if (!keepPanels) { $('#detail').classList.add('hidden'); $('#results').classList.add('hidden'); }
}

// ---------------------------------------------------------------------------
// Interactions with the backend
// ---------------------------------------------------------------------------
const seaApi = (path, body) => api(`/api/sea/${encodeURIComponent(S.seaName)}/${path}`, body);

function showHits(title, sub, hits, position) {
  S.hits = hits; S.couples = [];
  S.lurePos = position ? new THREE.Vector3(...position) : null;
  lure.visible = !!S.lurePos;
  if (S.lurePos) lure.position.copy(S.lurePos);
  setStates();
  $('#results-title').textContent = title;
  $('#results-sub').innerHTML = sub;
  const list = $('#results-list');
  list.innerHTML = '';
  for (const h of hits) list.append(hitRow(h));
  $('#results').classList.remove('hidden');
  if (S.lurePos) flyToward(S.lurePos, 34, 9);
}
function hitRow(h) {
  const f = S.fish[h.id];
  const score = h.compat != null
    ? `<span class="score" title="similarity ${h.sim.toFixed(3)} · score ${h.score.toFixed(2)}">💘 ${Math.round(h.compat)}%</span>`
    : `<span class="score">${h.score.toFixed(3)}</span>`;
  const extra = h.compat != null ? `<span class="line match">Δ ${h.age_gap} y · ${Math.round(h.km)} km · ${esc(f.occupation)}</span>` : '';
  const li = el('li', 'hit', `<span class="who"><b>${esc(f.name)}</b>, ${f.age} · ${esc(f.municipality)}</span>${score}${extra}<span class="line">${esc(f.tagline)}</span>`);
  li.onclick = () => select(h.id, { keepHits: true });
  li.onmouseenter = () => { S.attrs.aState.setX(h.id, 2); S.attrs.aState.needsUpdate = true; };
  li.onmouseleave = () => setStates();
  return li;
}

$('#search').addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = $('#search-input').value.trim();
  if (!text) return;
  $('#search-input').blur();
  stopTour();
  try {
    S.selected = null; S.partner = null; S.neighbors = [];
    $('#detail').classList.add('hidden');
    const r = await seaApi('search', { text, k: 15 });
    showHits('Catch', `Personas closest to <em>“${esc(text)}”</em>`, r.hits, r.position);
  } catch (err) { caption('Search failed', err.message, 4000); }
});

async function select(i, { keepHits = false } = {}) {
  if (!keepHits) { S.hits = []; S.lurePos = null; lure.visible = false; $('#results').classList.add('hidden'); }
  S.selected = i; S.partner = null; S.group = [];
  const f = S.fish[i];
  $('#d-name').textContent = f.name;
  $('.d-first').textContent = f.name.split(' ')[0];
  $('#d-facts').innerHTML = [
    `${f.age} · ${esc(f.sex)} · ${esc(f.marital_status)}`,
    `${esc(f.municipality)}, ${esc(f.region)}`,
    `${esc(f.occupation)} · ${esc(f.industry)}`,
    `${esc(f.education_level)} · ${esc(f.household_type)}`,
    `<span style="color:${PALETTE[f.school % PALETTE.length]}">● school: ${esc(S.manifest.schools[f.school]?.name)}</span>`
      + `<br><span class="muted">${esc((S.manifest.schools[f.school]?.traits || []).join(' · '))}</span>`,
  ].join('<br>');
  $('#d-tagline').textContent = f.tagline;
  $('#d-chips').innerHTML = ''; $('#d-narratives').innerHTML = ''; $('#d-neighbors').innerHTML = '<li class="muted small">listening to the water…</li>';
  $('#detail').classList.remove('hidden');
  flyToward(new THREE.Vector3(...f.p), 14);
  try {
    const d = await seaApi(`persona/${i}`);
    if (S.selected !== i) return;
    S.neighbors = d.neighbors;
    setStates();
    for (const h of d.lists.hobbies_and_interests_list || []) $('#d-chips').append(el('span', 'chip', esc(h)));
    for (const s of d.lists.skills_and_expertise_list || []) { const c = el('span', 'chip', esc(s)); c.style.opacity = 0.7; $('#d-chips').append(c); }
    for (const [k, v] of Object.entries(d.narratives)) $('#d-narratives').append(el('p', null, `<b>${esc(k.replaceAll('_', ' '))}</b><br>${esc(v)}`));
    const nl = $('#d-neighbors'); nl.innerHTML = '';
    for (const h of d.neighbors) nl.append(hitRow(h));
  } catch (err) { caption('Could not load persona', err.message, 4000); }
}

$('#nudge').addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = $('#nudge-input').value.trim();
  if (!text || S.selected == null) return;
  const base = S.selected, f = S.fish[base];
  try {
    const r = await seaApi('nudge', { id: base, text, weight: 0.8, k: 12 });
    S.neighbors = []; S.selected = base;
    showHits('Nudged', `Like <b>${esc(f.name)}</b>, but <em>${esc(text)}</em>`, r.hits, r.position);
  } catch (err) { caption('Nudge failed', err.message, 4000); }
});

// ---- Matchmaking -------------------------------------------------------------
function matchPrefs() {
  return {
    looking_for: $('#mm-looking').value,
    age_weight: +$('#mm-age').value,
    distance_weight: +$('#mm-dist').value,
    singles_only: $('#mm-singles').checked,
  };
}
const weightWord = (w) => (w === 0 ? 'ignored' : w <= 0.5 ? 'a little' : w <= 1.5 ? 'matters' : w <= 3 ? 'a lot' : 'crucial');
for (const id of ['mm-age', 'mm-dist']) {
  const update = () => { $(`#${id}-val`).textContent = weightWord(+$('#' + id).value); };
  $('#' + id).addEventListener('input', update); update();
}
async function findPartners(i = S.selected) {
  if (i == null) return;
  const f = S.fish[i];
  try {
    const r = await seaApi('partners', { id: i, k: 12, ...matchPrefs() });
    S.neighbors = []; S.partner = null; S.selected = i;
    const p = matchPrefs();
    const note = r.single ? '' : ` <span class="muted">(${esc(f.name.split(' ')[0])} is not single, but a fish can dream)</span>`;
    showHits('💘 Partners', `Best matches for <b>${esc(f.name)}</b>, ${f.age}, ${esc(f.municipality)} · age ${weightWord(p.age_weight)}, distance ${weightWord(p.distance_weight)}${note}`, r.hits, null);
    if (!r.hits.length) $('#results-sub').innerHTML += '<br>Nobody fits these settings.';
  } catch (err) { caption('Partner search failed', err.message, 4000); }
}
$('#find-partner').onclick = () => findPartners();

async function matchmakingNight() {
  stopTour();
  const btn = $('#mm-night');
  btn.disabled = true; btn.textContent = 'Pairing everyone…';
  try {
    const r = await seaApi('matchmaking', matchPrefs());
    clearAll();
    S.couples = r.couples;
    setStates();
    const st = r.stats;
    $('#results-title').textContent = '💘 Couples';
    $('#results-sub').innerHTML = st.couples
      ? `${st.couples} couples from ${st.men} men and ${st.women} women.<br>`
        + `Average age gap <b>${st.matched.age_gap} y</b> (random pairs ${st.random.age_gap} y), `
        + `distance <b>${Math.round(st.matched.km)} km</b> (random ${Math.round(st.random.km)} km).`
      : 'Nobody to pair with these settings.';
    const list = $('#results-list');
    list.innerHTML = '';
    for (const c of r.couples.slice(0, 40)) {
      const a = S.fish[c.a], b = S.fish[c.b];
      const li = el('li', 'hit', `<span class="who"><b>${esc(a.name)}</b> ${a.age} &amp; <b>${esc(b.name)}</b> ${b.age}</span>`
        + `<span class="score">💘 ${Math.round(c.compat)}%</span><span class="line match">${esc(a.municipality)} ↔ ${esc(b.municipality)} · ${Math.round(c.km)} km · Δ ${c.age_gap} y</span>`);
      li.onclick = () => showCouple(c);
      list.append(li);
    }
    $('#results').classList.remove('hidden');
    flyTo(HOME.pos, HOME.look);
    caption('💘 Matchmaking night', `${st.couples || 0} couples found`, 3500);
  } catch (err) { caption('Matchmaking failed', err.message, 4000); }
  btn.disabled = false; btn.textContent = '💘 Matchmaking night: pair everyone';
}
async function showCouple(c) {
  const keep = S.couples;
  await select(c.a, { keepHits: true });
  S.couples = keep; S.partner = c.b; S.neighbors = [];
  setStates();
  const mid = new THREE.Vector3(...S.fish[c.a].p).add(new THREE.Vector3(...S.fish[c.b].p)).multiplyScalar(0.5);
  const span = new THREE.Vector3(...S.fish[c.a].p).distanceTo(new THREE.Vector3(...S.fish[c.b].p));
  flyToward(mid, Math.max(14, span * 0.9));
}
$('#mm-night').onclick = matchmakingNight;

async function between(a, b) {
  S.partner = b;
  const fa = S.fish[a], fb = S.fish[b];
  try {
    const r = await seaApi('blend', { a, b, k: 12 });
    S.neighbors = [];
    showHits('In between', `Who lives between <b>${esc(fa.name)}</b> and <b>${esc(fb.name)}</b>?`, r.hits, r.position);
  } catch (err) { caption('In-between search failed', err.message, 4000); }
}

// Currents: colour the sea along a semantic axis.
const PRESETS = [
  ['sporty ↔ bookish', 'loves sports and the outdoors', 'prefers books and quiet evenings at home'],
  ['career ↔ leisure', 'ambitious, career-driven professional', 'relaxed person who values free time over work'],
  ['globetrotter ↔ homebody', 'adventurous traveller who explores the world', 'homebody who rarely leaves their town'],
  ['foodie ↔ fast food', 'passionate cook and foodie', 'eats whatever is quick and simple'],
  ['artist ↔ engineer', 'artist, musician or creative soul', 'practical, technical problem solver'],
  ['social ↔ solitary', 'outgoing person who loves crowds, parties and team activities', 'solitary person who prefers to be alone'],
  ['devout ↔ secular', 'deeply religious', 'secular and sceptical'],
];
for (const [label, p, n] of PRESETS) {
  const c = el('span', 'chip', esc(label));
  c.title = `${p}  ↔  ${n}`;
  c.onclick = () => { $('#cur-pos').value = p; $('#cur-neg').value = n; runCurrent(p, n); };
  $('#current-presets').append(c);
}
$('#current').addEventListener('submit', (e) => { e.preventDefault(); runCurrent($('#cur-pos').value.trim(), $('#cur-neg').value.trim()); });
async function runCurrent(positive, negative) {
  if (!positive) return;
  try {
    const r = await seaApi('current', { positive, negative: negative || null });
    S.currentScores = r.scores;
    S.currentLabels = [positive, negative || 'less so'];
    $('#color-by option[value=current]').disabled = false;
    applyColors('current');
    caption('A current flows through the sea', `${esc(negative || '…')}  ⟵  ⟶  ${esc(positive)}`, 3500);
  } catch (err) { caption('Current failed', err.message, 4000); }
}

async function loadCuriosities() {
  const name = S.seaName;
  const r = await seaApi('curiosities');
  if (name !== S.seaName) return;
  const lonely = $('#lonely'); lonely.innerHTML = '';
  for (const h of r.lonely) lonely.append(hitRow(h));
  const twins = $('#twins'); twins.innerHTML = '';
  for (const t of r.twins) {
    const a = S.fish[t.a], b = S.fish[t.b];
    const li = el('li', 'hit', `<span class="who"><b>${esc(a.name)}</b> &amp; <b>${esc(b.name)}</b></span><span class="score">${t.score.toFixed(3)}</span><span class="line">${esc(a.tagline)}</span>`);
    li.onclick = async () => { await select(t.a); S.partner = t.b; setStates(); };
    twins.append(li);
  }
}

// Guided tour: swim from school to school. Handy as a presentation demo.
function startTour() {
  const order = [...S.schoolCenters].sort((a, b) => Math.atan2(a.center.z, a.center.x) - Math.atan2(b.center.z, b.center.x));
  S.tour = { order, i: -1, next: 0 };
  clearAll();
}
function stopTour() { if (S.tour) { S.tour = null; S.group = []; setStates(); } }
function updateTour(t) {
  const T = S.tour;
  if (!T || t < T.next) return;
  T.i = (T.i + 1) % T.order.length;
  const s = T.order[T.i];
  S.group = S.fish.filter((f) => f.school === s.id).map((f) => f.id);
  setStates();
  flyToward(s.center, 48);
  const traits = (s.traits || []).length ? ` · ${s.traits.map(esc).join(' · ')}` : '';
  caption(s.name, `school ${T.i + 1} of ${T.order.length} · ${s.size} fish · median age ${Math.round(s.median_age)}${traits}`, 5200);
  T.next = t + 6.5;
}

// ---------------------------------------------------------------------------
// Overlay labels, captions, link lines
// ---------------------------------------------------------------------------
const labelBox = $('#labels');
const labelPool = [];
function drawLabels() {
  let used = 0;
  const w = innerWidth, h = innerHeight, v = new THREE.Vector3();
  const boxes = [];
  const put = (pos, text, cls, opacity = 1, avoid = false) => {
    v.copy(pos).project(camera);
    if (v.z > 1 || Math.abs(v.x) > 1.1 || Math.abs(v.y) > 1.1) return;
    const x = (v.x + 1) / 2 * w, y = (1 - v.y) / 2 * h, hw = text.length * 3.6 + 8;
    if (avoid && boxes.some((b) => Math.abs(b.x - x) < b.hw + hw && Math.abs(b.y - y) < 18)) return;
    boxes.push({ x, y, hw });
    let node = labelPool[used];
    if (!node) { node = el('div'); labelPool.push(node); labelBox.append(node); }
    node.className = 'label ' + cls;
    if (node.textContent !== text) node.textContent = text;
    node.style.left = ((v.x + 1) / 2 * w) + 'px';
    node.style.top = ((1 - v.y) / 2 * h) + 'px';
    node.style.opacity = opacity;
    node.style.display = '';
    used++;
  };
  const focus = fishMaterial.uniforms.uFocus.value;
  if (S.showSchoolLabels && !focus) {
    const R = S.radius || 60;
    const near = [...S.schoolCenters].map((s) => [s, s.center.distanceTo(camera.position)]).sort((a, b) => a[1] - b[1]);
    for (const [s, d] of near) {
      const o = THREE.MathUtils.clamp((R * 2.2 - d) / (R * 0.8), 0, 1) * THREE.MathUtils.clamp((d - 6) / 15, 0, 1);
      if (o > 0.02) {
        const before = used;
        put(s.center, s.name, 'school', o, true);
        if (used === before) continue;
        labelPool[used - 1] && (labelPool[used - 1].style.color = PALETTE[s.id % PALETTE.length]);
      }
    }
  }
  const named = new Set();
  const nameFish = (i, cls) => {
    if (named.has(i)) return; named.add(i);
    const p = fishPos(i);
    if (p.distanceTo(camera.position) < 90) put(p, S.fish[i].name, cls, 1, cls !== 'selected');
  };
  if (S.selected != null) nameFish(S.selected, 'selected');
  if (S.partner != null) nameFish(S.partner, 'selected');
  for (const hh of S.hits.slice(0, 10)) nameFish(hh.id, '');
  for (const hh of S.neighbors.slice(0, 8)) nameFish(hh.id, '');
  if (S.lurePos) put(S.lurePos, '🎣 query', 'lure');
  for (let i = used; i < labelPool.length; i++) labelPool[i].style.display = 'none';
  for (const n of labelPool) if (!n.classList.contains('school')) n.style.color = '';
}

function drawLinks() {
  const pts = [];
  const hub = S.lurePos || (S.selected != null ? fishPos(S.selected) : null);
  if (hub) for (const h of [...S.hits, ...S.neighbors]) pts.push(hub, fishPos(h.id));
  if (S.selected != null && S.partner != null) pts.push(fishPos(S.selected), fishPos(S.partner));
  const attr = linkGeom.attributes.position, n = Math.min(pts.length, MAX_LINKS * 2);
  for (let i = 0; i < n; i++) attr.setXYZ(i, pts[i].x, pts[i].y, pts[i].z);
  attr.needsUpdate = true;
  linkGeom.setDrawRange(0, n);
  linkLines.visible = n > 0;
  // Matchmaking night: a pink thread between every couple.
  const cs = S.selected == null ? (S.couples || []) : [], ca = coupleGeom.attributes.position, m = Math.min(cs.length, MAX_COUPLES);
  for (let i = 0; i < m; i++) {
    const p = fishPos(cs[i].a), q = fishPos(cs[i].b);
    ca.setXYZ(2 * i, p.x, p.y, p.z); ca.setXYZ(2 * i + 1, q.x, q.y, q.z);
  }
  ca.needsUpdate = true;
  coupleGeom.setDrawRange(0, 2 * m);
  coupleLines.visible = m > 0;
}

let captionTimer;
function caption(title, sub = '', ms = 3000) {
  const c = $('#caption');
  c.innerHTML = `${esc(title)}${sub ? `<small>${sub}</small>` : ''}`;
  c.classList.remove('hidden'); c.style.opacity = 1;
  clearTimeout(captionTimer);
  captionTimer = setTimeout(() => { c.style.opacity = 0; }, ms);
}

// ---------------------------------------------------------------------------
// Wiring & main loop
// ---------------------------------------------------------------------------
for (const b of document.querySelectorAll('[data-close]')) b.onclick = () => {
  $('#' + b.dataset.close).classList.add('hidden');
  if (b.dataset.close === 'detail') { S.selected = null; S.partner = null; S.neighbors = []; }
  if (b.dataset.close === 'results') { S.hits = []; S.lurePos = null; lure.visible = false; S.couples = []; }
  setStates();
};
for (const b of document.querySelectorAll('.tabs button')) b.onclick = () => {
  document.querySelectorAll('.tabs button').forEach((x) => x.classList.toggle('active', x === b));
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('hidden', t.id !== 'tab-' + b.dataset.tab));
};
$('#tour').onclick = () => (S.tour ? stopTour() : startTour());
$('#color-by').onchange = (e) => applyColors(e.target.value);
$('#sea-select').onchange = (e) => loadSea(e.target.value);

function resize() {
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();

function frame() {
  const dt = Math.min(clock.getDelta(), 0.05), t = clock.elapsedTime;
  fishMaterial.uniforms.uTime.value = t;
  snow.uniforms.uTime.value = t;
  scene.children[0].material.uniforms.uTime.value = t;
  if (S.morph) {
    const u = Math.min(1, (t - S.morph.start) / S.morph.duration);
    fishMaterial.uniforms.uMorph.value = u * u * (3 - 2 * u);
    if (u >= 1) {
      S.attrs.aFrom.copy(S.attrs.aTo); S.attrs.aFrom.needsUpdate = true;
      S.attrs.aColor.copy(S.attrs.aColorTo); S.attrs.aColor.needsUpdate = true;
      fishMaterial.uniforms.uMorph.value = 0; S.morph = null;
    }
  }
  if (lure.visible) lure.userData.halo.scale.setScalar(1 + 0.25 * Math.sin(t * 3));
  updateTour(t);
  updateControls(dt, t);
  if (S.mesh) { drawLinks(); drawLabels(); }
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

async function init() {
  camera.position.copy(HOME.pos);
  Object.assign(ctl, anglesTo(HOME.pos, HOME.look));
  frame();
  const seas = await api('/api/seas');
  if (!seas.length) { $('#loading-text').textContent = 'No seas yet — run `uv run sea build` first.'; return; }
  const sel = $('#sea-select');
  for (const s of seas) sel.append(new Option(`${s.label} · ${s.count} ${s.split.split('_')[0]}`, s.name));
  const wanted = new URLSearchParams(location.search).get('sea');
  // Open the Fishstick sea by default: it is the model the demo is about.
  const fallback = (seas.find((s) => s.label.startsWith('Fishstick')) || seas[0]).name;
  const name = seas.some((s) => s.name === wanted) ? wanted : fallback;
  sel.value = name;
  await loadSea(name);
  $('#loading').classList.add('gone');
}
init().catch((err) => { $('#loading-text').textContent = 'Something went wrong: ' + err.message; console.error(err); });

// Expose for debugging in the console.
window.SEA = { S, camera, ctl, select, flyTo };
