import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { LINES } from './measure.js';

export const VIEWS = {
  front: { label: 'Ön', sub: '0°', dir: [0, 0, 1] },
  right45: { label: 'Sağ çapraz', sub: '+45°', dir: [-Math.SQRT1_2, 0, Math.SQRT1_2] },
  right90: { label: 'Sağ profil', sub: '+90°', dir: [-1, 0, 0] },
  left45: { label: 'Sol çapraz', sub: '−45°', dir: [Math.SQRT1_2, 0, Math.SQRT1_2] },
  left90: { label: 'Sol profil', sub: '−90°', dir: [1, 0, 0] },
  bottom: { label: 'Alt', sub: 'alttan', dir: [0, -0.94, 0.34] },
};
const VIEW_FAMILY = { front: 'front', right45: 'profile', right90: 'profile', left45: 'profile', left90: 'profile', bottom: 'bottom' };

function decode(b64, Type) {
  const bin = atob(b64), buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  return new Type(buf.buffer);
}

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor(0xeef1f4, 1);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(20, 1, 0.01, 10);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.minDistance = 0.18;
    this.controls.maxDistance = 1.6;
    // neutral tone mapping and white lights: the skin keeps the photo's colour (ACES and warm lights
    // made it redder and more saturated than the photo)
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    // studio rig that follows the camera: key upper-left, fill right, rim from behind (all white)
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a8a, 1.2));
    this.rig = new THREE.Group();
    const L = (c, i, x, y, z) => { const l = new THREE.DirectionalLight(c, i); l.position.set(x, y, z); this.rig.add(l); this.rig.add(l.target); l.target.position.set(0, 0, -0.6); return l; };
    L(0xffffff, 2.2, -0.35, 0.35, 0.25);   // key
    L(0xffffff, 1.0, 0.45, 0.05, 0.15);    // fill
    L(0xffffff, 1.2, 0.15, 0.3, -0.9);     // rim / hair light
    L(0xffffff, 0.35, 0, -0.5, 0.2);       // bounce from below
    this.scene.add(this.rig);
    // image-based lighting: a small studio (soft boxes in a grey room), prefiltered once. Gives the cornea a
    // window-like reflection and the skin soft, direction-dependent specular instead of one hard highlight.
    this.envMap = Viewer.studioEnvironment(this.renderer);
    this.mode = 'after';          // after | side | curtain
    this.split = 0.5;
    this.showLines = false;
    this.showHeat = false;
    this.ghost = true;            // mark added (orange) / removed (blue) volume on the "after" render
    this.closeUp = true;          // standard views frame the nose instead of the whole head
    this.changed = false;
    this.anim = null;
    this.currentView = 'front';
    this._loop = this._loop.bind(this);
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
    requestAnimationFrame(this._loop);
  }

  static studioEnvironment(renderer) {
    const env = new THREE.Scene();
    const box = new THREE.BoxGeometry(1, 1, 1);
    const room = new THREE.Mesh(box, new THREE.MeshBasicMaterial({ color: new THREE.Color(0.18, 0.18, 0.19), side: THREE.BackSide }));
    room.scale.set(12, 8, 12);
    env.add(room);
    const panel = (r, g, b, w, h, x, y, z) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(r, g, b), side: THREE.DoubleSide }));
      m.position.set(x, y, z);
      m.lookAt(0, 0, 0);
      env.add(m);
    };
    panel(6, 6, 6, 3, 2.2, -3.2, 2.2, 3.0);        // key soft box, upper left in front
    panel(2.5, 2.5, 2.6, 0.8, 3.5, 3.6, 0.6, 1.6);  // fill strip, right
    panel(3, 3, 3, 3, 3, 0, 3.9, 0);               // top
    panel(1.5, 1.5, 1.5, 4, 1.5, 0.5, 1.0, -4);    // behind (rim)
    const pm = new THREE.PMREMGenerator(renderer);
    const rt = pm.fromScene(env, 0.02);
    pm.dispose();
    return rt.texture;
  }

  async load(payload, textureUrl) {
    for (const m of [this.before, this.after]) if (m) this.scene.remove(m.mesh);
    if (this.bust) this.scene.remove(this.bust);
    if (this.lineObj) for (const k of ['before', 'after']) this.scene.remove(this.lineObj[k], this.pointObj[k]);
    const pos = decode(payload.positions, Float32Array);
    this.flameIndex = decode(payload.flameIndex, Uint32Array);
    this.basePos = pos;
    this.anatomy = payload.anatomy;
    // render mesh: Loop-subdivided, fine = S · coarse (CSR); older runs fall back to the coarse mesh
    const sub = payload.sub;
    if (sub) {
      this.S = { ptr: decode(sub.ptr, Uint32Array), col: decode(sub.col, Uint32Array), w: decode(sub.w, Float32Array) };
      this.rUv = decode(sub.uvs, Float32Array);
      this.rIdx = decode(sub.indices, Uint32Array);
      this.rFlame = decode(sub.flameIndex, Uint32Array);
      this.rN = sub.nVerts;
    } else {
      this.S = null;
      this.rUv = decode(payload.uvs, Float32Array);
      this.rIdx = decode(payload.indices, Uint32Array);
      this.rFlame = this.flameIndex;
      this.rN = pos.length / 3;
    }
    this.rFlameN = this.rFlame.reduce((m, v) => Math.max(m, v), 0) + 1;
    const tex = await new THREE.TextureLoader().loadAsync(textureUrl);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    const skin = {
      roughness: 0.58, metalness: 0, specularIntensity: 0.45,
      sheen: 0.12, sheenRoughness: 0.6, sheenColor: new THREE.Color(0xffffff),
      envMap: this.envMap, envMapIntensity: 0.35,     // low: the photos already carry their own shading
    };
    // per-region roughness from the backend (T-zone / lips oilier, hair matter); older runs have none
    let rough = null;
    try {
      rough = await new THREE.TextureLoader().loadAsync(textureUrl.replace(/texture\.(png|jpg)$/, 'roughness.png'));
      rough.colorSpace = THREE.NoColorSpace;
    } catch (e) { rough = null; }
    this.material = new THREE.MeshPhysicalMaterial({ map: tex, ...skin, ...(rough ? { roughnessMap: rough, roughness: 1.0 } : {}) });
    // eyes: own wet, glossy material (cornea highlight). Newer runs have an own eye texture (eye.png, sampled
    // from the photo at full resolution, own UV for the eyeball vertices); older ones use the main texture.
    let eyeTex = tex, eyeMat = null;
    if (sub && sub.eyeVerts && sub.eyeUvs) {
      try {
        eyeTex = await new THREE.TextureLoader().loadAsync(textureUrl.replace(/texture\.(png|jpg)$/, 'eye.png'));
        eyeTex.colorSpace = THREE.SRGBColorSpace;
        eyeTex.anisotropy = 8;
        const ev = decode(sub.eyeVerts, Uint32Array), euv = decode(sub.eyeUvs, Float32Array);
        this.rUv = this.rUv.slice();                    // eye vertices belong to eye triangles only
        for (let j = 0; j < ev.length; j++) { this.rUv[2 * ev[j]] = euv[2 * j]; this.rUv[2 * ev[j] + 1] = euv[2 * j + 1]; }
      } catch (e) { eyeTex = tex; }
      // G = roughness, R = wet: cornea gloss only where the photo shows eye, lid skin on the eyeball stays dry
      if (eyeTex !== tex) {
        try {
          eyeMat = await new THREE.TextureLoader().loadAsync(textureUrl.replace(/texture\.(png|jpg)$/, 'eye_mat.png'));
          eyeMat.colorSpace = THREE.NoColorSpace;
        } catch (e) { eyeMat = null; }
      }
    }
    this.eyeMaterial = new THREE.MeshPhysicalMaterial({
      map: eyeTex, roughness: 0.12, metalness: 0, specularIntensity: 1.0, ior: 1.376,
      envMap: this.envMap, envMapIntensity: 1.0,      // the studio's soft boxes reflected in the cornea
      clearcoat: 1.0, clearcoatRoughness: 0.04,
      ...(eyeMat ? { roughnessMap: eyeMat, roughness: 1.0, clearcoatMap: eyeMat } : {}),
    });
    this.materials = [this.material, this.eyeMaterial];
    // render index buffer: eye triangles moved to the end (one draw group per material); topology unchanged
    this.drawIdx = this.rIdx;
    this.eyeCount = 0;
    if (sub && sub.eyeTris) {
      const eye = decode(sub.eyeTris, Uint32Array), isEye = new Uint8Array(this.rIdx.length / 3);
      for (const t of eye) isEye[t] = 1;
      const out = new Uint32Array(this.rIdx.length);
      let k = 0;
      for (const pass of [0, 1]) for (let t = 0; t < isEye.length; t++) if (isEye[t] === pass) { out.set(this.rIdx.subarray(3 * t, 3 * t + 3), k); k += 3; }
      this.drawIdx = out;
      this.eyeCount = eye.length * 3;
    }
    this.heatMaterial = new THREE.MeshLambertMaterial({ vertexColors: true });
    const mk = () => {
      const n = this.rN * 3;
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n), 3));
      g.setAttribute('uv', new THREE.BufferAttribute(this.rUv, 2));
      g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(n), 3));
      g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n).fill(0.85), 3));
      g.setIndex(new THREE.BufferAttribute(this.drawIdx, 1));
      let mat = this.material;
      if (this.eyeCount) {
        const n0 = this.drawIdx.length - this.eyeCount;
        g.addGroup(0, n0, 0);
        g.addGroup(n0, this.eyeCount, 1);
        mat = this.materials;
      }
      const m = new THREE.Mesh(g, mat);
      this.scene.add(m);
      return m;
    };
    this.before = { mesh: mk(), pos: pos.slice() };
    this.after = { mesh: mk(), pos: pos.slice() };
    this._refine(this.before);
    this._refine(this.after);
    this.rBase = this.before.mesh.geometry.attributes.position.array;
    this._initOverlay();
    // neck + shoulders (static, not part of the editable head)
    this.bust = null;
    if (payload.bust) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(decode(payload.bust.positions, Float32Array), 3));
      g.setAttribute('color', new THREE.BufferAttribute(decode(payload.bust.colors, Float32Array), 3));
      g.setIndex(new THREE.BufferAttribute(decode(payload.bust.indices, Uint32Array), 1));
      g.computeVertexNormals();
      this.bust = new THREE.Mesh(g, new THREE.MeshPhysicalMaterial({ vertexColors: true, ...skin }));
      this.scene.add(this.bust);
    }
    this.lineGeo = { before: new THREE.BufferGeometry(), after: new THREE.BufferGeometry() };
    const lm = new THREE.LineBasicMaterial({ color: 0x0a8f6a, depthTest: false, transparent: true, opacity: 0.95 });
    this.lineObj = { before: new THREE.LineSegments(this.lineGeo.before, lm), after: new THREE.LineSegments(this.lineGeo.after, lm) };
    const pm = new THREE.PointsMaterial({ color: 0xd9480f, size: 6, sizeAttenuation: false, depthTest: false });
    this.pointObj = { before: new THREE.Points(this.lineGeo.before, pm), after: new THREE.Points(this.lineGeo.after, pm) };
    for (const k of ['before', 'after']) { this.lineObj[k].renderOrder = 10; this.pointObj[k].renderOrder = 11; this.scene.add(this.lineObj[k], this.pointObj[k]); }
    const a = (k) => [pos[3 * payload.anatomy[k]], pos[3 * payload.anatomy[k] + 1], pos[3 * payload.anatomy[k] + 2]];
    const N = a('nasion'), SN = a('subnasale'), T = a('pronasale');
    const x0 = (N[0] + SN[0]) / 2;
    this.targets = {
      face: new THREE.Vector3(x0, (N[1] + SN[1]) / 2 - 0.012, T[2] - 0.07),
      nose: new THREE.Vector3(x0, SN[1] + 0.003, T[2] - 0.010),
      noseClose: new THREE.Vector3(x0, (N[1] + SN[1]) / 2 - 0.004, T[2] - 0.040),
    };
    this.setView('front', false);
  }

  /** coarse positions (tools, measurements) -> smooth render mesh positions + normals */
  _refine(obj) {
    const g = obj.mesh.geometry, out = g.attributes.position.array, c = obj.pos;
    if (!this.S) out.set(c);
    else {
      const { ptr, col, w } = this.S;
      for (let i = 0; i < this.rN; i++) {
        let x = 0, y = 0, z = 0;
        for (let k = ptr[i]; k < ptr[i + 1]; k++) { const j = 3 * col[k], ww = w[k]; x += ww * c[j]; y += ww * c[j + 1]; z += ww * c[j + 2]; }
        out[3 * i] = x; out[3 * i + 1] = y; out[3 * i + 2] = z;
      }
    }
    g.attributes.position.needsUpdate = true;
    this._normals(g);
    g.computeBoundingSphere();
  }

  _normals(g) {
    // normals accumulated on the FLAME topology, so UV seams do not show as creases
    const p = g.attributes.position.array, idx = g.index.array, fi = this.rFlame;
    const acc = new Float32Array(this.rFlameN * 3);
    for (let t = 0; t < idx.length; t += 3) {
      const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const k of [idx[t], idx[t + 1], idx[t + 2]]) {
        const f = fi[k] * 3; acc[f] += nx; acc[f + 1] += ny; acc[f + 2] += nz;
      }
    }
    const n = g.attributes.normal.array;
    for (let i = 0; i < fi.length; i++) {
      const f = fi[i] * 3, l = Math.hypot(acc[f], acc[f + 1], acc[f + 2]) || 1;
      n[3 * i] = acc[f] / l; n[3 * i + 1] = acc[f + 1] / l; n[3 * i + 2] = acc[f + 2] / l;
    }
    g.attributes.normal.needsUpdate = true;
  }

  /** Update the "after" mesh with new positions (Float32Array). */
  setAfter(positions) {
    this.after.pos.set(positions);
    let ch = false;
    for (let i = 0; i < positions.length; i++) if (positions[i] !== this.basePos[i]) { ch = true; break; }
    this.changed = ch;
    this._refine(this.after);
    if (this.showHeat) this._heat();
    this._updateLines();
  }

  setHeat(on) {
    this.showHeat = on;
    this.after.mesh.material = on ? this.heatMaterial : (this.eyeCount ? this.materials : this.material);
    if (on) this._heat();
  }

  _heat() {
    // signed displacement along the original normal, mm -> colour (blue = inward, red = outward)
    const g = this.after.mesh.geometry, p = g.attributes.position.array, b = this.rBase;
    const n = this.before.mesh.geometry.attributes.normal.array, c = g.attributes.color.array;
    this.maxDiff = 0;
    for (let i = 0; i < p.length / 3; i++) {
      const dx = p[3 * i] - b[3 * i], dy = p[3 * i + 1] - b[3 * i + 1], dz = p[3 * i + 2] - b[3 * i + 2];
      const mag = Math.hypot(dx, dy, dz) * 1000;
      const sgn = Math.sign(dx * n[3 * i] + dy * n[3 * i + 1] + dz * n[3 * i + 2]) || 1;
      this.maxDiff = Math.max(this.maxDiff, mag);
      const t = Math.min(mag / 3, 1);          // full colour at 3 mm
      const base = [0.86, 0.86, 0.86];
      const hot = sgn > 0 ? [0.86, 0.2, 0.15] : [0.15, 0.35, 0.86];
      for (let k = 0; k < 3; k++) c[3 * i + k] = base[k] * (1 - t) + hot[k] * t;
    }
    g.attributes.color.needsUpdate = true;
  }

  setLines(on) { this.showLines = on; this._updateLines(); }

  _updateLines() {
    if (!this.lineGeo) return;
    const fam = VIEW_FAMILY[this.currentView] || 'profile';
    for (const which of ['before', 'after']) {
      const pts = this.measureFn ? this.measureFn(which).points : null;
      const arr = [];
      if (pts) for (const [a, b] of LINES[fam]) arr.push(...pts[a], ...pts[b]);
      this.lineGeo[which].setAttribute('position', new THREE.Float32BufferAttribute(arr, 3));
    }
  }

  positions(which) { return this[which].pos; }

  /** Difference overlay: where the edited surface lies in front of the original by more than a
   * threshold it is tinted orange (volume added); where the original sticks out of the edited one,
   * the original is drawn translucent blue (volume removed). Pure depth tests, no extra geometry. */
  _initOverlay() {
    const TH = 0.00035;                                   // 0.35 mm: smaller changes are not marked
    const tint = (c) => {
      const m = new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0.5, depthWrite: false });
      m.onBeforeCompile = (sh) => { sh.vertexShader = sh.vertexShader.replace('#include <begin_vertex>', `#include <begin_vertex>
  transformed -= normal * ${TH.toFixed(5)};`); };
      return m;
    };
    const depthOnly = new THREE.MeshBasicMaterial({ colorWrite: false });
    const gB = this.before.mesh.geometry, gA = this.after.mesh.geometry;
    const sc = (...ms) => { const s = new THREE.Scene(); ms.forEach((m, i) => { m.renderOrder = i; s.add(m); }); return s; };
    this.ov = {
      add: sc(new THREE.Mesh(gB, depthOnly), new THREE.Mesh(gA, tint(0xff7a1a))),
      rem: sc(new THREE.Mesh(gA, depthOnly), new THREE.Mesh(gB, tint(0x2f7dff))),
    };
  }

  _overlay(r, cam) {
    if (!this.ghost || !this.changed || this.showHeat || !this.ov) return;
    const ac = r.autoClear;
    r.autoClear = false;
    r.clearDepth(); r.render(this.ov.add, cam);
    r.clearDepth(); r.render(this.ov.rem, cam);
    r.autoClear = ac;
  }

  _viewPose(name) {
    const v = VIEWS[name];
    const close = this.closeUp && name !== 'bottom';
    const tgt = name === 'bottom' ? this.targets.nose : close ? this.targets.noseClose : this.targets.face;
    // distance so the face (≈0.26 m high, 0.22 m wide; nose region smaller for "alt") fits the viewport
    const aspect = ((this.w || 1) / (this.h || 1)) * (this.mode === 'side' ? 0.5 : 1);
    const th = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const [hh, hw] = name === 'bottom' ? [0.038, 0.038] : close ? [0.085, 0.075] : [0.15, 0.13];
    const d = Math.max(hh / th, hw / (th * aspect));
    const dir = new THREE.Vector3(...v.dir).normalize();
    return { pos: tgt.clone().addScaledVector(dir, d), tgt: tgt.clone() };
  }

  setView(name, animate = true) {
    this.currentView = name;
    const { pos, tgt } = this._viewPose(name);
    this._updateLines();
    if (!animate) {
      this.camera.position.copy(pos); this.controls.target.copy(tgt); this.camera.up.set(0, 1, 0); this.controls.update();
      return;
    }
    this.anim = { t0: performance.now(), dur: 450, p0: this.camera.position.clone(), q0: this.controls.target.clone(), p1: pos, q1: tgt };
  }

  resize() {
    const el = this.canvas.parentElement;
    const w = el.clientWidth, h = el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.w = w; this.h = h;
  }

  _show(which) {
    const showB = which === 'before';
    this.before.mesh.visible = showB;
    this.after.mesh.visible = !showB;
    for (const k of ['before', 'after']) {
      const vis = this.showLines && k === which;
      this.lineObj[k].visible = vis; this.pointObj[k].visible = vis;
    }
  }

  _placeRig(cam) {
    this.rig.position.copy(cam.position);
    this.rig.quaternion.copy(cam.quaternion);
    this.rig.updateMatrixWorld(true);
    // the shoulders would hide the nose in views from below ("Alt"): show them only from above
    if (this.bust && this.targets) {
      const d = cam.position.clone().sub(this.targets.face).normalize();
      this.bust.visible = d.y > -0.4;
    }
  }

  _render() {
    const r = this.renderer, w = this.w, h = this.h;
    if (!this.before || !w) return;
    this._placeRig(this.camera);
    r.setScissorTest(false);
    r.setViewport(0, 0, w, h);
    if (this.mode === 'after') {
      this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
      this._show('after'); r.render(this.scene, this.camera); this._overlay(r, this.camera);
    } else if (this.mode === 'side') {
      r.setScissorTest(true);
      this.camera.aspect = w / 2 / h; this.camera.updateProjectionMatrix();
      r.setViewport(0, 0, w / 2, h); r.setScissor(0, 0, w / 2, h);
      this._show('before'); r.render(this.scene, this.camera);
      r.setViewport(w / 2, 0, w / 2, h); r.setScissor(w / 2, 0, w / 2, h);
      this._show('after'); r.render(this.scene, this.camera); this._overlay(r, this.camera);
    } else {
      this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
      r.setScissorTest(true);
      const sx = Math.round(w * this.split);
      r.setScissor(0, 0, sx, h); this._show('before'); r.render(this.scene, this.camera);
      r.setScissor(sx, 0, w - sx, h); this._show('after'); r.render(this.scene, this.camera); this._overlay(r, this.camera);
    }
    r.setScissorTest(false);
  }

  _loop(t) {
    if (this.anim) {
      const a = this.anim, k = Math.min((t - a.t0) / a.dur, 1), e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2;
      // interpolate on the sphere around the target for a natural turn
      const tgt = a.q0.clone().lerp(a.q1, e);
      const d0 = a.p0.clone().sub(a.q0), d1 = a.p1.clone().sub(a.q1);
      const l = d0.length() * (1 - e) + d1.length() * e;
      const dir = d0.normalize().lerp(d1.normalize(), e).normalize();
      this.camera.position.copy(tgt).addScaledVector(dir, l);
      this.controls.target.copy(tgt);
      if (k >= 1) this.anim = null;
    }
    this.controls.update();
    this._render();
    requestAnimationFrame(this._loop);
  }

  /** Render one standard view of before/after into an offscreen canvas (for the sheet). */
  snapshot(view, which, size = 520) {
    if (!this._snap) {
      this._snapCanvas = document.createElement('canvas');
      this._snap = new THREE.WebGLRenderer({ canvas: this._snapCanvas, antialias: true, preserveDrawingBuffer: true });
      this._snap.outputColorSpace = THREE.SRGBColorSpace;
      this._snap.toneMapping = THREE.NeutralToneMapping;
      this._snap.toneMappingExposure = 1.0;
      this._snap.setClearColor(0xffffff, 1);
    }
    this._snap.setSize(size, size, false);
    const cam = new THREE.PerspectiveCamera(20, 1, 0.01, 10);
    const saved = [this.w, this.h, this.mode];
    this.w = this.h = size; this.mode = 'after';
    const { pos, tgt } = this._viewPose(view);
    [this.w, this.h, this.mode] = saved;
    cam.position.copy(pos); cam.lookAt(tgt);
    const prevView = this.currentView;
    this.currentView = view; this._updateLines();
    this._placeRig(cam);
    this._show(which);
    this._snap.render(this.scene, cam);
    if (which === 'after') this._overlay(this._snap, cam);
    this.currentView = prevView; this._updateLines();
    const c = document.createElement('canvas'); c.width = size; c.height = size;
    c.getContext('2d').drawImage(this._snapCanvas, 0, 0);
    return c;
  }
}
