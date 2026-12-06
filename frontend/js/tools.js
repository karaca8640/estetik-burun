// Nose editing tools. Each tool changes a predefined nose region with a smooth falloff.
// Units: model in metres (FLAME); slider values in mm / degrees / %.
// Frame: x = subject's left, y = up, z = forward (out of the face).

export const TOOLS = [
  // ---- 6 temel araç (zorunlu)
  { id: 'hump', name: 'Burun sırtı kemeri', unit: 'mm', min: -4, max: 2, step: 0.1, view: 'right90', basic: true,
    hint: 'Yandan bakınca görünen kemer. Eksi değer kemeri azaltır.' },
  { id: 'tipProj', name: 'Burun ucu çıkıklığı', unit: 'mm', min: -4, max: 4, step: 0.1, view: 'right90', basic: true,
    hint: 'Burun ucu yüzden öne çıkar (+) ya da geri gider (−).' },
  { id: 'tipRot', name: 'Burun ucu kalkıklığı', unit: '°', min: -15, max: 15, step: 0.5, view: 'right90', basic: true,
    hint: 'Uç yukarı kalkar (+) ya da aşağı iner (−); burun–dudak açısı değişir.' },
  { id: 'tipWidth', name: 'Burun ucu genişliği', unit: 'mm', min: -3, max: 1, step: 0.1, view: 'bottom', basic: true,
    hint: 'Yuvarlak, iri burun ucu incelir (−) ya da genişler (+).' },
  { id: 'alarBase', name: 'Kanat tabanı genişliği', unit: 'mm', min: -4, max: 2, step: 0.1, view: 'bottom', basic: true,
    hint: 'Burun kanatlarının yüze birleştiği genişlik.' },
  { id: 'dorsumWidth', name: 'Burun sırtı genişliği', unit: 'mm', min: -2, max: 2, step: 0.1, view: 'front', basic: true,
    hint: 'Önden bakışta sırt çizgisinin genişliği.' },
  // ---- 6 ek araç
  { id: 'radix', name: 'Burun kökü', unit: 'mm', min: -3, max: 3, step: 0.1, view: 'right90',
    hint: 'Gözler arasındaki başlangıç noktasının yüksekliği.' },
  { id: 'length', name: 'Burun uzunluğu', unit: 'mm', min: -5, max: 5, step: 0.1, view: 'right90',
    hint: 'Kökten uca uzunluk.' },
  { id: 'columella', name: 'Delikler arası köprü', unit: 'mm', min: -3, max: 3, step: 0.1, view: 'right90',
    hint: 'Burun delikleri arasındaki köprünün yandan görünürlüğü.' },
  { id: 'flare', name: 'Kanat açıklığı', unit: 'mm', min: -2, max: 2, step: 0.1, view: 'bottom',
    hint: 'Burun deliklerinin dışa açılması.' },
  { id: 'straighten', name: 'Eğrilik düzeltme', unit: '%', min: 0, max: 100, step: 1, view: 'front',
    hint: 'Eğri burnu yüzün orta çizgisine getirir.' },
  { id: 'supratip', name: 'Uç üstü çukurluğu', unit: 'mm', min: -2, max: 2, step: 0.1, view: 'right45',
    hint: 'Burun ucunun hemen üstündeki hafif çukurluk (+ derinleştirir).' },
];

const MM = 0.001;
const smooth = (t) => (t <= 0 ? 1 : t >= 1 ? 0 : 0.5 * (1 + Math.cos(Math.PI * t)));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

export class NoseDeformer {
  constructor(base, noseWeight, anatomy) {
    this.base = base;           // Float32Array N*3 (never modified)
    this.nw = noseWeight;       // Float32Array N
    this.n = noseWeight.length;
    this.idx = anatomy;
    const P = (k) => [base[3 * anatomy[k]], base[3 * anatomy[k] + 1], base[3 * anatomy[k] + 2]];
    this.P = {};
    for (const k of Object.keys(anatomy)) this.P[k] = P(k);
    const p = this.P;
    this.x0 = (p.nasion[0] + p.subnasale[0] + p.labraleSup[0]) / 3;           // facial midline
    const dir = sub(p.pronasale, p.nasion);
    this.len = norm(dir);
    this.dir = scale(dir, 1 / this.len);                                       // nasion -> tip
    // dorsal normal: perpendicular to the dorsal line in the sagittal plane, pointing forward
    let nd = [0, -this.dir[2], this.dir[1]];
    if (nd[2] < 0) nd = scale(nd, -1);
    this.nd = scale(nd, 1 / norm(nd));
    // lateral widening/narrowing pairs: each side moves exactly s/2 at its own control point
    const pair = (L, R, minHw) => {
      const hl = Math.max(L[0] - this.x0, minHw), hr = Math.max(this.x0 - R[0], minHw);
      const c = mid(L, R);
      return { hl, hr, c, r0: Math.hypot(L[1] - R[1], L[2] - R[2]) / 2 + 1.5 * MM };
    };
    this.lat = {
      tip: pair(p.tipL, p.tipR, 2.5 * MM),
      ab: pair(p.alarBaseL, p.alarBaseR, 6 * MM),
      dor: pair(p.dorsumL, p.dorsumR, 2.5 * MM),
      al: pair(p.alareL, p.alareR, 6 * MM),
    };
    this.hwD = (this.lat.dor.hl + this.lat.dor.hr) / 2;
    this.uD = clamp(dot(sub(this.lat.dor.c, p.nasion), this.dir) / this.len, 0.15, 0.85);
    this.uRh = clamp(dot(sub(p.rhinion, p.nasion), this.dir) / this.len, 0.38, 0.62);
    this.devTable = this._deviationTable();
    this.nwN = Math.max(noseWeight[anatomy.nasion], 0.2);   // radix: full effect at the nasion
    this.pivot = [this.x0, p.subnasale[1] + 1 * MM, p.subnasale[2] - 6 * MM];  // tip-rotation pivot
  }

  _deviationTable() {
    // nose midline offset per height: centre of the nose cross-section minus the facial midline
    const b = this.base, rows = new Map();
    for (let i = 0; i < this.n; i++) {
      if (this.nw[i] < 0.95) continue;
      const y = Math.round(b[3 * i + 1] / (2 * MM));
      const r = rows.get(y) || [Infinity, -Infinity];
      r[0] = Math.min(r[0], b[3 * i]); r[1] = Math.max(r[1], b[3 * i]);
      rows.set(y, r);
    }
    const t = new Map();
    for (const [y, r] of rows) t.set(y, (r[0] + r[1]) / 2 - this.x0);
    // smooth along the height (single 2 mm rows are noisy: a jump there shears thin triangles)
    const s = new Map(), W = [1, 2, 3, 2, 1];
    for (const y of t.keys()) {
      let acc = 0, ws = 0;
      for (let k = -2; k <= 2; k++) { const v = t.get(y + k); if (v !== undefined) { acc += v * W[k + 2]; ws += W[k + 2]; } }
      s.set(y, Math.max(-4 * MM, Math.min(4 * MM, acc / ws)));
    }
    return s;
  }

  /** Signed lateral weight: ±1 at the pair's control points, 0 on the midline, smooth falloff away. */
  _lateral(L, lx, y, z, fall) {
    const side = lx >= 0 ? L.hl : L.hr;
    const ramp = Math.sign(lx) * Math.min(Math.abs(lx) / side, 1);
    const latf = Math.abs(lx) <= side ? 1 : smooth((Math.abs(lx) - side) / (side * 1.2));
    const d = Math.hypot(y - L.c[1], z - L.c[2]);
    const rad = d <= L.r0 ? 1 : smooth((d - L.r0) / fall);
    return ramp * latf * rad;
  }

  deviationAt(y) {
    const k = y / (2 * MM), k0 = Math.floor(k), f = k - k0;
    const a = this.devTable.get(k0), c = this.devTable.get(k0 + 1);
    if (a === undefined && c === undefined) return 0;
    if (a === undefined) return c;
    if (c === undefined) return a;
    return a * (1 - f) + c * f;
  }

  /** Writes deformed positions into out (Float32Array N*3). values: {toolId: number}. */
  apply(values, out) {
    const b = this.base, p = this.P, v = values;
    const S = (k) => (v[k] || 0) * MM;
    const hump = S('hump'), tp = S('tipProj'), tw = S('tipWidth'), ab = S('alarBase'), dw = S('dorsumWidth');
    const rad = S('radix'), ln = S('length'), col = S('columella'), fl = S('flare'), st = S('supratip');
    const str = (v.straighten || 0) / 100, rot = ((v.tipRot || 0) * Math.PI) / 180;
    const T = p.pronasale, N = p.nasion;
    for (let i = 0; i < this.n; i++) {
      const x = b[3 * i], y = b[3 * i + 1], z = b[3 * i + 2];
      const w = this.nw[i];
      if (w <= 0) { out[3 * i] = x; out[3 * i + 1] = y; out[3 * i + 2] = z; continue; }
      let dx = 0, dy = 0, dz = 0;
      const lx = x - this.x0, alx = Math.abs(lx);
      const rel = [x - N[0], y - N[1], z - N[2]];
      const u = dot(rel, this.dir) / this.len;                                   // 0 nasion .. 1 tip
      const dT = Math.hypot(x - T[0], y - T[1], z - T[2]);
      const dTyz = Math.hypot(y - T[1], z - T[2]);
      // 1) dorsal hump: bell along the dorsum centred on the rhinion, along the dorsal normal
      if (hump) {
        const du = Math.max(0, Math.abs(u - this.uRh) - 0.04);
        const s = u < this.uRh ? du / Math.max(this.uRh - 0.06, 0.05) : du / Math.max(0.88 - this.uRh, 0.05);
        const wl = alx <= 2 * MM ? 1 : smooth((alx - 2 * MM) / (this.hwD * 2.4));
        const k = smooth(s) * wl * w * hump;
        dx += this.nd[0] * k; dy += this.nd[1] * k; dz += this.nd[2] * k;
      }
      // 2) tip projection: tip lobule forward
      if (tp) dz += tp * smooth(dT / (14 * MM)) * w;
      // 4) tip width: lateral scaling of the lobule, exact at the tip-defining points
      if (tw) dx += (tw / 2) * this._lateral(this.lat.tip, lx, y, z, 8 * MM) * w;
      // 5) alar base width
      if (ab) dx += (ab / 2) * this._lateral(this.lat.ab, lx, y, z, 9 * MM) * w;
      // 6) dorsal width: along the dorsum, plateau around the measured level
      if (dw) {
        const s = Math.max(0, Math.abs(u - this.uD) - 0.12) / 0.33;
        const L = this.lat.dor, side = lx >= 0 ? L.hl : L.hr;
        const ramp = Math.sign(lx) * Math.min(Math.abs(lx) / side, 1);
        const latf = Math.abs(lx) <= side ? 1 : smooth((Math.abs(lx) - side) / (side * 1.4));
        dx += (dw / 2) * ramp * latf * smooth(s) * w;
      }
      // 7) radix: nasion forward/back
      if (rad) {
        const d = Math.max(0, Math.hypot(x - N[0], y - N[1], z - N[2]) - 2 * MM);
        dz += rad * smooth(d / (11 * MM)) * Math.min(1, w / this.nwN);
      }
      // 8) length: tip along the nasion->tip direction, ramping in from the radix
      if (ln) {
        const k = Math.max(clamp((u - 0.15) / 0.85, 0, 1) ** 1.5 * smooth(alx / (14 * MM)), smooth(dT / (14 * MM))) * w * ln;
        dx += this.dir[0] * k; dy += this.dir[1] * k; dz += this.dir[2] * k;
      }
      // 9) columella show: columella down
      if (col) {
        const C = p.columella;
        const d = Math.max(0, Math.hypot(x - C[0], y - C[1], z - C[2]) - 2 * MM);
        dy -= col * smooth(d / (6 * MM)) * (alx <= 2 * MM ? 1 : smooth((alx - 2 * MM) / (4 * MM))) * w;
      }
      // 10) alar flare
      if (fl) dx += (fl / 2) * this._lateral(this.lat.al, lx, y, z, 7 * MM) * w;
      // 11) straighten: move the nose midline onto the facial midline
      if (str) dx -= str * this.deviationAt(y) * w;
      // 12) supratip depression
      if (st) {
        const S_ = p.supratip;
        const k = -st * smooth(Math.hypot(x - S_[0], y - S_[1], z - S_[2]) / (7 * MM)) * w;
        dx += this.nd[0] * k; dy += this.nd[1] * k; dz += this.nd[2] * k;
      }
      let X = x + dx, Y = y + dy, Z = z + dz;
      // 3) tip rotation: rigid rotation about a transverse axis behind the subnasale, weighted
      if (rot) {
        const wr = smooth(Math.max(0, dT - 2 * MM) / (15 * MM)) * w * clamp((z - this.pivot[2]) / (4 * MM), 0, 1);
        if (wr > 0) {
          const a = -rot * wr, ca = Math.cos(a), sa = Math.sin(a);
          const py = Y - this.pivot[1], pz = Z - this.pivot[2];
          Y = this.pivot[1] + py * ca - pz * sa;
          Z = this.pivot[2] + py * sa + pz * ca;
        }
      }
      out[3 * i] = X; out[3 * i + 1] = Y; out[3 * i + 2] = Z;
    }
    return out;
  }
}

export function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
export function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
export function norm(a) { return Math.hypot(a[0], a[1], a[2]); }
export function scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
export function mid(a, b) { return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]; }
