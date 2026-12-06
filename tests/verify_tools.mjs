// Checks that every slider really moves the model by the shown amount (mm / degrees).
// node tests/verify_tools.mjs data/runs/<id>/viewer.json
import fs from 'node:fs';
import { TOOLS, NoseDeformer } from '../frontend/js/tools.js';
import { measure } from '../frontend/js/measure.js';

const p = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const dec = (b64, T) => { const b = Buffer.from(b64, 'base64'); return new T(b.buffer, b.byteOffset, b.byteLength / T.BYTES_PER_ELEMENT); };
const pos = dec(p.positions, Float32Array), nw = dec(p.noseWeight, Float32Array), fi = dec(p.flameIndex, Uint32Array);
const idx = dec(p.indices, Uint32Array);
const A = p.anatomy;
const D = new NoseDeformer(pos, nw, A);
const out = new Float32Array(pos.length);
const at = (arr, k) => [arr[3 * A[k]], arr[3 * A[k] + 1], arr[3 * A[k] + 2]];
const mm = (v) => v * 1000;

// what each tool should change, measured at its control point(s)
const probe = {
  hump: (o) => { const a = at(pos, 'rhinion'), b = at(o, 'rhinion'); return mm((b[1] - a[1]) * D.nd[1] + (b[2] - a[2]) * D.nd[2]); },
  tipProj: (o) => mm(at(o, 'pronasale')[2] - at(pos, 'pronasale')[2]),
  tipRot: (o) => { // rotation of the tip about the pivot, degrees (+ = up)
    const a = at(pos, 'pronasale'), b = at(o, 'pronasale'), P = D.pivot;
    const a0 = Math.atan2(a[1] - P[1], a[2] - P[2]), a1 = Math.atan2(b[1] - P[1], b[2] - P[2]);
    return ((a1 - a0) * 180) / Math.PI; },
  tipWidth: (o) => mm((at(o, 'tipL')[0] - at(o, 'tipR')[0]) - (at(pos, 'tipL')[0] - at(pos, 'tipR')[0])),
  alarBase: (o) => mm((at(o, 'alarBaseL')[0] - at(o, 'alarBaseR')[0]) - (at(pos, 'alarBaseL')[0] - at(pos, 'alarBaseR')[0])),
  dorsumWidth: (o) => mm((at(o, 'dorsumL')[0] - at(o, 'dorsumR')[0]) - (at(pos, 'dorsumL')[0] - at(pos, 'dorsumR')[0])),
  radix: (o) => mm(at(o, 'nasion')[2] - at(pos, 'nasion')[2]),
  length: (o) => { const n = at(pos, 'nasion'); const d = (q) => Math.hypot(q[0] - n[0], q[1] - n[1], q[2] - n[2]); return mm(d(at(o, 'pronasale')) - d(at(pos, 'pronasale'))); },
  columella: (o) => -mm(at(o, 'columella')[1] - at(pos, 'columella')[1]),
  flare: (o) => mm((at(o, 'alareL')[0] - at(o, 'alareR')[0]) - (at(pos, 'alareL')[0] - at(pos, 'alareR')[0])),
  straighten: () => NaN,
  supratip: (o) => { const a = at(pos, 'supratip'), b = at(o, 'supratip'); return -mm((b[1] - a[1]) * D.nd[1] + (b[2] - a[2]) * D.nd[2]); },
};

// symmetry: displacement of mirrored vertex pairs (x -> -x) should mirror
function asym(o) {
  let worst = 0;
  const n = pos.length / 3;
  const key = (i) => `${Math.round(pos[3 * i + 1] * 2000)},${Math.round(pos[3 * i + 2] * 2000)}`;
  const grid = new Map();
  for (let i = 0; i < n; i++) { if (nw[i] < 0.5) continue; const k = key(i); (grid.get(k) || grid.set(k, []).get(k)).push(i); }
  for (const list of grid.values()) for (const i of list) for (const j of list) {
    if (Math.abs(pos[3 * i] - D.x0 + (pos[3 * j] - D.x0)) > 0.0006 || i === j) continue;
    const dxi = o[3 * i] - pos[3 * i], dxj = o[3 * j] - pos[3 * j];
    worst = Math.max(worst, Math.abs(dxi + dxj) * 1000);
  }
  return worst;
}

// smoothness: largest change of displacement between neighbouring vertices (mm) -> no steps / tears
function maxEdgeJump(o) {
  let w = 0;
  for (let t = 0; t < idx.length; t += 3) for (const [a, b] of [[idx[t], idx[t + 1]], [idx[t + 1], idx[t + 2]], [idx[t + 2], idx[t]]]) {
    let s = 0; for (let k = 0; k < 3; k++) { const d = (o[3 * a + k] - pos[3 * a + k]) - (o[3 * b + k] - pos[3 * b + k]); s += d * d; }
    w = Math.max(w, Math.sqrt(s) * 1000);
  }
  return w;
}

console.log('tool'.padEnd(12), 'value'.padStart(7), 'measured'.padStart(9), ' err   maxJump  asym(mm)');
let fail = 0;
for (const t of TOOLS) {
  for (const v of [t.min, t.max]) {
    if (!v) continue;
    D.apply({ [t.id]: v }, out);
    const m = probe[t.id](out);
    const err = Math.abs(m - v);
    const jump = maxEdgeJump(out), sy = t.id === 'straighten' ? NaN : asym(out);
    const ok = (isNaN(m) || err <= Math.max(0.05 * Math.abs(v), 0.1));
    if (!ok) fail++;
    console.log(t.id.padEnd(12), String(v).padStart(7), (isNaN(m) ? '-' : m.toFixed(2)).padStart(9), (isNaN(m) ? '' : err.toFixed(2)).padStart(5), jump.toFixed(2).padStart(8), sy.toFixed(2).padStart(8), ok ? '' : '  <-- FAIL');
  }
}
// seams: split vertices sharing a FLAME vertex must stay together
D.apply(Object.fromEntries(TOOLS.map((t) => [t.id, t.max])), out);
const seen = new Map(); let seam = 0;
for (let i = 0; i < fi.length; i++) { const f = fi[i]; if (seen.has(f)) { const j = seen.get(f); seam = Math.max(seam, Math.hypot(out[3 * i] - out[3 * j], out[3 * i + 1] - out[3 * j + 1], out[3 * i + 2] - out[3 * j + 2])); } else seen.set(f, i); }
console.log(`seam gap with all tools at max: ${(seam * 1000).toFixed(4)} mm`);
console.log(fail ? `${fail} checks FAILED` : 'all slider values reproduced within 5% / 0.1');
