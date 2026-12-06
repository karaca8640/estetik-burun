// Deformation integrity checks on the render (fine) mesh, as the browser computes it.
// node tests/verify_deform.mjs data/runs/<id>/viewer.json
//  1. outside the nose mask (noseWeight == 0) no vertex moves (tolerance 1e-9 m: float32 copy, exact)
//  2. reset (all sliders 0) reproduces the baseline bit for bit
//  3. moving sliders back and forth 200 times leaves no accumulated drift
//  4. vertex / UV / index counts unchanged (the deformer only writes positions)
//  5. extreme values: no flipped triangles and no degenerate ones on the fine mesh
import fs from 'node:fs';
import { TOOLS, NoseDeformer } from '../frontend/js/tools.js';

const p = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const dec = (b64, T) => { const b = Buffer.from(b64, 'base64'); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
const pos = dec(p.positions, Float32Array), nw = dec(p.noseWeight, Float32Array);
const S = { ptr: dec(p.sub.ptr, Uint32Array), col: dec(p.sub.col, Uint32Array), w: dec(p.sub.w, Float32Array) };
const fIdx = dec(p.sub.indices, Uint32Array), fUv = dec(p.sub.uvs, Float32Array);
const nF = p.sub.nVerts;
const D = new NoseDeformer(pos, nw, p.anatomy);
const refine = (c) => {
  const o = new Float32Array(nF * 3);
  for (let i = 0; i < nF; i++) {
    let x = 0, y = 0, z = 0;
    for (let k = S.ptr[i]; k < S.ptr[i + 1]; k++) { const j = 3 * S.col[k], w = S.w[k]; x += w * c[j]; y += w * c[j + 1]; z += w * c[j + 2]; }
    o[3 * i] = x; o[3 * i + 1] = y; o[3 * i + 2] = z;
  }
  return o;
};
const base = refine(pos);
// fine vertices that depend only on coarse vertices outside the mask
const fineOut = new Uint8Array(nF);
for (let i = 0; i < nF; i++) {
  let out = 1;
  for (let k = S.ptr[i]; k < S.ptr[i + 1]; k++) if (nw[S.col[k]] > 0) { out = 0; break; }
  fineOut[i] = out;
}
const maxVals = Object.fromEntries(TOOLS.map((t) => [t.id, t.max]));
const minVals = Object.fromEntries(TOOLS.map((t) => [t.id, t.min]));
let fail = 0;
const check = (name, ok, info) => { console.log(`${ok ? 'OK  ' : 'FAIL'} ${name}${info ? '  ' + info : ''}`); if (!ok) fail++; };

// 1. mask outside
const coarse = new Float32Array(pos.length);
let worstOut = 0, worstIn = 0;
for (const vals of [maxVals, minVals]) {
  D.apply(vals, coarse);
  const f = refine(coarse);
  for (let i = 0; i < nF; i++) {
    const d = Math.hypot(f[3 * i] - base[3 * i], f[3 * i + 1] - base[3 * i + 1], f[3 * i + 2] - base[3 * i + 2]);
    if (fineOut[i]) worstOut = Math.max(worstOut, d); else worstIn = Math.max(worstIn, d);
  }
}
const nOut = fineOut.reduce((a, b) => a + b, 0);
check('outside nose mask unchanged', worstOut <= 1e-9, `max ${(worstOut * 1000).toExponential(2)} mm over ${nOut} of ${nF} vertices (inside: max ${(worstIn * 1000).toFixed(2)} mm)`);

// 2. reset
D.apply({}, coarse);
let r = 0; for (let i = 0; i < pos.length; i++) r = Math.max(r, Math.abs(coarse[i] - pos[i]));
check('reset == baseline', r === 0, `max ${r}`);

// 3. no drift: random slider walk, then back to a fixed state
const target = { hump: -2, tipProj: 1.5, tipRot: 5 };
D.apply(target, coarse); const ref = coarse.slice();
let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
for (let k = 0; k < 200; k++) {
  const v = {}; for (const t of TOOLS) v[t.id] = t.min + (t.max - t.min) * rnd();
  D.apply(v, coarse);
}
D.apply(target, coarse);
let dr = 0; for (let i = 0; i < pos.length; i++) dr = Math.max(dr, Math.abs(coarse[i] - ref[i]));
check('no accumulated drift (200 random moves)', dr === 0, `max ${dr}`);

// 4. counts
check('vertex / UV / index counts unchanged', base.length === nF * 3 && fUv.length === nF * 2 && fIdx.length % 3 === 0 && coarse.length === pos.length,
  `${nF} verts, ${fIdx.length / 3} triangles`);

// 5. extremes: flipped / degenerate triangles relative to the baseline
const triStats = (f) => {
  let flipped = 0, degen = 0;
  for (let t = 0; t < fIdx.length; t += 3) {
    const n = (P, a, b, c) => {
      const ux = P[3 * b] - P[3 * a], uy = P[3 * b + 1] - P[3 * a + 1], uz = P[3 * b + 2] - P[3 * a + 2];
      const vx = P[3 * c] - P[3 * a], vy = P[3 * c + 1] - P[3 * a + 1], vz = P[3 * c + 2] - P[3 * a + 2];
      return [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    };
    const a = fIdx[t], b = fIdx[t + 1], c = fIdx[t + 2];
    const n0 = n(base, a, b, c), n1 = n(f, a, b, c);
    const l0 = Math.hypot(...n0), l1 = Math.hypot(...n1);
    if (l0 < 1e-14) continue;
    if (l1 < 0.05 * l0) degen++;
    else if ((n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]) / (l0 * l1) < 0) flipped++;
  }
  return { flipped, degen };
};
for (const [name, vals] of [['all max', maxVals], ['all min', minVals]]) {
  D.apply(vals, coarse);
  const s = triStats(refine(coarse));
  check(`extreme values (${name}): no flipped/degenerate triangles`, s.flipped === 0 && s.degen === 0, `flipped ${s.flipped}, degenerate ${s.degen}`);
}
for (const t of TOOLS) for (const v of [t.min, t.max]) {
  D.apply({ [t.id]: v }, coarse);
  const s = triStats(refine(coarse));
  if (s.flipped || s.degen) check(`${t.id}=${v}`, false, `flipped ${s.flipped}, degenerate ${s.degen}`);
}
// performance of one slider update (deform + refine), like the browser does
const t0 = performance.now();
for (let k = 0; k < 20; k++) { D.apply(maxVals, coarse); refine(coarse); }
console.log(`update time: ${((performance.now() - t0) / 20).toFixed(1)} ms (deform + subdivision, ${nF} verts)`);
console.log(fail ? `${fail} check(s) failed` : 'all deformation checks passed');
process.exit(fail ? 1 : 0);
