import * as THREE from 'three';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { TOOLS, NoseDeformer } from './tools.js';
import { Viewer, VIEWS } from './viewer.js';
import { measure } from './measure.js';

const $ = (s) => document.querySelector(s);
const fmt = (v, d = 1) => v.toLocaleString('tr-TR', { minimumFractionDigits: d, maximumFractionDigits: d });

// ------------------------------------------------------------------ pose drawings
const POSE = {
  front: '<svg viewBox="0 0 64 64"><ellipse cx="32" cy="32" rx="18" ry="24" fill="none" stroke="currentColor" stroke-width="2.5"/><path d="M24 26h5M35 26h5" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"/><path d="M32 28l-3 10h5" fill="none" stroke="#e8590c" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  right45: '<svg viewBox="0 0 64 64"><ellipse cx="32" cy="32" rx="16" ry="24" fill="none" stroke="currentColor" stroke-width="2.5"/><path d="M27 26h4M37 26h3" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"/><path d="M41 28l5 10h-5" fill="none" stroke="#e8590c" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  left45: '<svg viewBox="0 0 64 64"><ellipse cx="32" cy="32" rx="16" ry="24" fill="none" stroke="currentColor" stroke-width="2.5"/><path d="M24 26h3M33 26h4" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"/><path d="M23 28l-5 10h5" fill="none" stroke="#e8590c" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  right90: '<svg viewBox="0 0 64 64"><path d="M26 8c12 0 20 8 20 18l6 12-6 2c0 10-4 16-14 16-10 0-16-10-16-24S16 8 26 8z" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linejoin="round"/><path d="M46 26l6 12-6 1" fill="none" stroke="#e8590c" stroke-width="2.5" stroke-linejoin="round"/></svg>',
  left90: '<svg viewBox="0 0 64 64" style="transform:scaleX(-1)"><path d="M26 8c12 0 20 8 20 18l6 12-6 2c0 10-4 16-14 16-10 0-16-10-16-24S16 8 26 8z" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linejoin="round"/><path d="M46 26l6 12-6 1" fill="none" stroke="#e8590c" stroke-width="2.5" stroke-linejoin="round"/></svg>',
  video: '<svg viewBox="0 0 64 64"><rect x="8" y="18" width="34" height="28" rx="5" fill="none" stroke="currentColor" stroke-width="2.5"/><path d="M42 28l14-8v24l-14-8z" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linejoin="round"/><path d="M18 32a7 7 0 0 1 14 0" fill="none" stroke="#e8590c" stroke-width="2.5"/></svg>',
};
const SLOTS = [
  { id: 'front', title: 'Ön', req: true, desc: 'Yüz kameraya dönük, nötr ifade.' },
  { id: 'right45', title: 'Sağ çapraz (~45°)', req: true, desc: 'Baş sağa yaklaşık 45° dönük.' },
  { id: 'left45', title: 'Sol çapraz (~45°)', req: true, desc: 'Baş sola yaklaşık 45° dönük.' },
  { id: 'right90', title: 'Sağ profil (90°)', req: false, desc: 'İsteğe bağlı: kulağı ve yanağı netleştirir. Baş sağa tam dönük, kulak açıkta (saç kulağın arkasında).' },
  { id: 'left90', title: 'Sol profil (90°)', req: false, desc: 'İsteğe bağlı: kulağı ve yanağı netleştirir. Baş sola tam dönük, kulak açıkta (saç kulağın arkasında).' },
  { id: 'video', title: 'Kısa video (5–10 sn)', req: false, desc: 'Baş sağdan sola yavaşça döner.', video: true },
];

const state = { files: {}, checks: {}, model: null, values: {}, history: [], future: [], activeTool: null };

// ------------------------------------------------------------------ upload screen
function buildSlots() {
  for (const s of SLOTS) {
    const el = document.createElement('label');
    el.className = 'slot';
    el.dataset.slot = s.id;
    el.innerHTML = `
      <div class="slot-head"><span class="slot-title">${s.title}</span>
        <span class="badge ${s.req ? 'req' : 'opt'}">${s.req ? 'Zorunlu' : 'İsteğe bağlı'}</span></div>
      <div class="slot-body"><div class="pose">${POSE[s.id]}</div><div class="slot-desc">${s.desc}<br><span class="muted">Tıklayın ya da sürükleyip bırakın.</span></div></div>
      <div class="status" hidden></div>
      <input type="file" accept="${s.video ? 'video/*' : 'image/*'}" hidden />
      <button class="remove" type="button" title="Kaldır" aria-label="Kaldır">✕</button>`;
    const input = el.querySelector('input');
    input.addEventListener('change', () => input.files[0] && setFile(s, input.files[0]));
    el.addEventListener('dragover', (e) => { e.preventDefault(); el.classList.add('drag'); });
    el.addEventListener('dragleave', () => el.classList.remove('drag'));
    el.addEventListener('drop', (e) => { e.preventDefault(); el.classList.remove('drag'); if (e.dataTransfer.files[0]) setFile(s, e.dataTransfer.files[0]); });
    el.querySelector('.remove').addEventListener('click', (e) => { e.preventDefault(); clearFile(s); });
    (s.req ? $('#slotsRequired') : $('#slotsOptional')).appendChild(el);
  }
}

function slotEl(id) { return document.querySelector(`.slot[data-slot="${id}"]`); }

function setStatus(id, cls, lines) {
  const st = slotEl(id).querySelector('.status');
  st.hidden = !lines.length;
  st.className = `status ${cls}`;
  st.innerHTML = lines.map((l) => `<p>${l}</p>`).join('');
  const el = slotEl(id);
  el.classList.remove('state-ok', 'state-warn', 'state-err');
  if (cls === 'ok' || cls === 'warn' || cls === 'err') el.classList.add(`state-${cls}`);
}

async function setFile(slot, file) {
  const el = slotEl(slot.id);
  const isVideo = slot.video;
  if (isVideo ? !file.type.startsWith('video') : !file.type.startsWith('image')) {
    setStatus(slot.id, 'err', [isVideo ? 'Bu bir video dosyası değil.' : 'Bu bir fotoğraf dosyası değil. JPG ya da PNG yükleyin.']);
    return;
  }
  state.files[slot.id] = file;
  el.classList.add('filled');
  const pose = el.querySelector('.pose');
  if (!isVideo) pose.innerHTML = `<img alt="" src="${URL.createObjectURL(file)}">`;
  if (isVideo) {
    state.checks[slot.id] = { errors: [], warnings: [] };
    setStatus(slot.id, 'ok', [`Video eklendi (${(file.size / 1e6).toFixed(1)} MB). Model oluşturulurken kareleri kullanılacak.`]);
    updateBuild();
    return;
  }
  setStatus(slot.id, 'busy', ['Fotoğraf kontrol ediliyor…']);
  state.checks[slot.id] = { pending: true };
  updateBuild();
  const fd = new FormData();
  fd.append('slot', slot.id);
  fd.append('file', file);
  try {
    const r = await (await fetch('/api/check', { method: 'POST', body: fd })).json();
    if (state.files[slot.id] !== file) return;
    state.checks[slot.id] = r;
    if (r.errors.length) setStatus(slot.id, 'err', r.errors);
    else if (r.warnings.length) setStatus(slot.id, 'warn', r.warnings);
    else setStatus(slot.id, 'ok', ['Fotoğraf uygun.']);
  } catch (e) {
    state.checks[slot.id] = { errors: ['Sunucuya ulaşılamadı.'], warnings: [] };
    setStatus(slot.id, 'err', ['Sunucuya ulaşılamadı. Uygulamanın çalıştığından emin olun.']);
  }
  updateBuild();
}

function clearFile(slot) {
  delete state.files[slot.id];
  delete state.checks[slot.id];
  const el = slotEl(slot.id);
  el.classList.remove('filled', 'state-ok', 'state-warn', 'state-err');
  el.querySelector('.pose').innerHTML = POSE[slot.id];
  el.querySelector('input').value = '';
  setStatus(slot.id, '', []);
  updateBuild();
}

function updateBuild() {
  const req = SLOTS.filter((s) => s.req);
  const missing = req.filter((s) => !state.files[s.id]);
  const pending = Object.values(state.checks).some((c) => c.pending);
  const bad = req.filter((s) => state.checks[s.id]?.errors?.length);
  // obliques must face opposite ways
  const y1 = state.checks.right45?.yaw, y2 = state.checks.left45?.yaw;
  const sameSide = y1 != null && y2 != null && Math.sign(y1) === Math.sign(y2);
  let hint = '';
  if (!Object.keys(state.files).length) hint = 'Henüz fotoğraf yüklenmedi.';
  else if (missing.length) hint = `Eksik fotoğraf: ${missing.map((s) => s.title.replace(/ \(.*\)/, '')).join(', ')}.`;
  else if (pending) hint = 'Fotoğraflar kontrol ediliyor…';
  else if (bad.length) hint = 'İşaretli fotoğrafları yeniden çekip yükleyin.';
  else if (sameSide) hint = 'İki çapraz fotoğrafta da baş aynı yöne dönük. Biri sağa, biri sola dönük olmalı.';
  else hint = 'Hazır. Model birkaç saniyede oluşturulur.';
  $('#buildHint').textContent = hint;
  $('#btnBuild').disabled = !!(missing.length || pending || bad.length || sameSide);
}

async function build() {
  const fd = new FormData();
  for (const s of SLOTS) if (state.files[s.id]) fd.append(s.id, state.files[s.id]);
  const t0 = performance.now();
  showScreen('editor');
  $('#loading').hidden = false;
  const tick = setInterval(() => { $('#loadingElapsed').textContent = `${fmt((performance.now() - t0) / 1000)} sn`; }, 100);
  try {
    const { job } = await (await fetch('/api/reconstruct', { method: 'POST', body: fd })).json();
    let j;
    for (;;) {
      await new Promise((r) => setTimeout(r, 250));
      j = await (await fetch(`/api/jobs/${job}`)).json();
      $('#loadingStep').textContent = j.step;
      $('#loadingBar').style.width = `${Math.round(j.progress * 100)}%`;
      if (j.state !== 'running') break;
    }
    if (j.state === 'error') throw Object.assign(new Error(j.error), { details: j.details });
    await openModel(j.result.id);
    const secs = (performance.now() - t0) / 1000;
    $('#timerBadge').hidden = false;
    $('#timerValue').textContent = `${fmt(secs)} sn`;
    toast(`Model hazır: ${fmt(secs)} saniye.${j.result.usedVideo ? ' Video kareleri de kullanıldı.' : ''}`);
  } catch (e) {
    showScreen('upload');
    const det = e.details || {};
    for (const [slot, msgs] of Object.entries(det)) setStatus(slot, 'err', msgs);
    toast(e.message || 'Model üretilemedi.', true);
  } finally {
    clearInterval(tick);
    $('#loading').hidden = true;
  }
}

// ------------------------------------------------------------------ editor
let viewer, deformer, outPos, raf = 0;

async function openModel(id) {
  const payload = await (await fetch(`/api/models/${id}/viewer.json`)).json();
  state.model = payload;
  state.values = {}; state.history = []; state.future = [];
  showScreen('editor');
  if (!viewer) { viewer = new Viewer($('#canvas')); window.__viewer = viewer; }   // handle for debugging in the console
  viewer.resize();
  await viewer.load(payload, `/api/models/${id}/texture.png`);
  deformer = new NoseDeformer(viewer.basePos, decodeF32(payload.noseWeight), payload.anatomy);
  outPos = new Float32Array(viewer.basePos.length);
  viewer.measureFn = (which) => measure(viewer.positions(which), payload.anatomy);
  $('#dlGlb').href = `/api/models/${id}/model.glb`;
  $('#dlObj').href = `/api/models/${id}/model_obj.zip`;
  document.querySelector('.step[data-screen="editor"]').disabled = false;
  renderTools();
  applyValues();
  setMode('after');
  setActiveView('front');
}

function decodeF32(b64) {
  const bin = atob(b64), buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  return new Float32Array(buf.buffer);
}

function toolValText(t, v) {
  const d = t.unit === '%' ? 0 : t.step < 1 ? 1 : 0;
  return `${v > 0 ? '+' : v < 0 ? '−' : ''}${fmt(Math.abs(v), d)} ${t.unit}`;
}

function renderTools() {
  const make = (t) => {
    const el = document.createElement('div');
    el.className = 'tool';
    el.dataset.tool = t.id;
    const v = state.values[t.id] || 0;
    el.innerHTML = `
      <div class="tool-top"><span class="tool-name">${t.name}</span><span class="tool-val ${v ? '' : 'zero'}">${toolValText(t, v)}</span></div>
      <div class="tool-hint">${t.hint}</div>
      <input type="range" min="${t.min}" max="${t.max}" step="${t.step}" value="${v}" aria-label="${t.name} (${t.unit})" />
      <div class="tool-scale"><span>${t.min} ${t.unit}</span><span>${VIEWS[t.view].label}</span><span>${t.max > 0 ? '+' : ''}${t.max} ${t.unit}</span></div>`;
    const input = el.querySelector('input');
    let startVals = null;
    const select = () => selectTool(t);
    el.addEventListener('pointerdown', select);
    input.addEventListener('focus', select);
    input.addEventListener('pointerdown', () => { startVals = { ...state.values }; });
    input.addEventListener('keydown', () => { if (!startVals) startVals = { ...state.values }; });
    input.addEventListener('input', () => {
      if (!startVals) startVals = { ...state.values };
      state.values[t.id] = parseFloat(input.value);
      updateToolLabel(t);
      scheduleApply();
    });
    input.addEventListener('change', () => {
      if (startVals && JSON.stringify(startVals) !== JSON.stringify(state.values)) {
        state.history.push(startVals); state.future = [];
      }
      startVals = null;
      applyValues();
    });
    input.addEventListener('dblclick', () => { pushHistory(); state.values[t.id] = 0; syncSliders(); applyValues(); });
    return el;
  };
  $('#toolsBasic').replaceChildren(...TOOLS.filter((t) => t.basic).map(make));
  $('#toolsExtra').replaceChildren(...TOOLS.filter((t) => !t.basic).map(make));
}

function updateToolLabel(t) {
  const el = document.querySelector(`.tool[data-tool="${t.id}"] .tool-val`);
  const v = state.values[t.id] || 0;
  el.textContent = toolValText(t, v);
  el.classList.toggle('zero', !v);
}

function selectTool(t) {
  if (state.activeTool === t.id) return;
  state.activeTool = t.id;
  document.querySelectorAll('.tool').forEach((e) => e.classList.toggle('active', e.dataset.tool === t.id));
  setActiveView(t.view);               // the camera turns to the tool's reference view
}

function syncSliders() {
  for (const t of TOOLS) {
    const el = document.querySelector(`.tool[data-tool="${t.id}"] input`);
    if (el) el.value = state.values[t.id] || 0;
    updateToolLabel(t);
  }
}

function pushHistory() { state.history.push({ ...state.values }); state.future = []; }

function scheduleApply() {
  if (raf) return;
  raf = requestAnimationFrame(() => { raf = 0; applyValues(false); });
}

function applyValues(panels = true) {
  deformer.apply(state.values, outPos);
  viewer.setAfter(outPos);
  if (panels) refreshPanels();
  $('#btnUndo').disabled = !state.history.length;
  $('#btnRedo').disabled = !state.future.length;
}

function refreshPanels() {
  const b = measure(viewer.positions('before'), state.model.anatomy).values;
  const a = measure(viewer.positions('after'), state.model.anatomy).values;
  const rows = b.map((m, i) => {
    const d = a[i].v - m.v, dd = m.unit === '' ? 2 : 1;
    const cls = Math.abs(d) < 0.05 ? '' : d > 0 ? 'd-pos' : 'd-neg';
    return `<tr><td>${m.name}</td><td>${fmt(m.v, dd)}${m.unit}</td><td>${fmt(a[i].v, dd)}${m.unit}</td><td class="${cls}">${Math.abs(d) < 0.05 ? '–' : (d > 0 ? '+' : '−') + fmt(Math.abs(d), dd)}</td></tr>`;
  });
  $('#measures').innerHTML = `<tr><th></th><th>Öncesi</th><th>Sonrası</th><th>Fark</th></tr>${rows.join('')}`;
  const ch = TOOLS.filter((t) => state.values[t.id]);
  $('#changes').innerHTML = ch.length ? ch.map((t) => `<li><span>${t.name}</span><b>${toolValText(t, state.values[t.id])}</b></li>`).join('')
    : '<li class="empty">Henüz değişiklik yok.</li>';
  if (viewer.showHeat) $('#maxDiff').textContent = `En büyük fark: ${fmt(viewer.maxDiff || 0)} mm`;
  $('#btnUndo').disabled = !state.history.length;
  $('#btnRedo').disabled = !state.future.length;
}

function undo() {
  if (!state.history.length) return;
  state.future.push({ ...state.values });
  state.values = state.history.pop();
  syncSliders(); applyValues();
}
function redo() {
  if (!state.future.length) return;
  state.history.push({ ...state.values });
  state.values = state.future.pop();
  syncSliders(); applyValues();
}
function resetAll() {
  if (!Object.values(state.values).some((v) => v)) return;
  pushHistory();
  state.values = {};
  syncSliders(); applyValues();
}

function buildViewButtons() {
  $('#viewBtns').innerHTML = Object.entries(VIEWS).map(([k, v]) => `<button data-view="${k}">${v.label}<small>${v.sub}</small></button>`).join('');
  $('#viewBtns').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) setActiveView(b.dataset.view); });
}
function setActiveView(name) {
  viewer?.setView(name);
  document.querySelectorAll('#viewBtns button').forEach((b) => b.classList.toggle('on', b.dataset.view === name));
}
function setMode(mode) {
  viewer.mode = mode;
  setActiveView(viewer.currentView);
  document.querySelectorAll('#modeBtns button').forEach((b) => b.classList.toggle('on', b.dataset.mode === mode));
  $('#tagLeft').hidden = mode === 'after';
  $('#curtain').hidden = mode !== 'curtain';
  positionCurtain();
}
function positionCurtain() { $('#curtain').style.left = `${viewer.split * 100}%`; }

// ------------------------------------------------------------------ exports
function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

function changesJson() {
  const mb = measure(viewer.positions('before'), state.model.anatomy).values;
  const ma = measure(viewer.positions('after'), state.model.anatomy).values;
  return {
    modelId: state.model.id,
    createdAt: new Date().toISOString(),
    units: { length: 'mm', angle: 'degree', model: 'metre (glTF)' },
    changes: TOOLS.filter((t) => state.values[t.id]).map((t) => ({ tool: t.id, name: t.name, value: state.values[t.id], unit: t.unit === '°' ? 'degree' : t.unit, referenceView: t.view })),
    allTools: Object.fromEntries(TOOLS.map((t) => [t.id, state.values[t.id] || 0])),
    measurements: mb.map((m, i) => ({ id: m.id, name: m.name, unit: m.unit, before: +m.v.toFixed(2), after: +ma[i].v.toFixed(2) })),
    reconstructionSeconds: state.model.timings,
  };
}

async function exportEdited() {
  const mesh = viewer.after.mesh.clone();
  mesh.material = viewer.eyeCount ? viewer.materials : viewer.material;
  const res = await new GLTFExporter().parseAsync(mesh, { binary: true });
  download(new Blob([res], { type: 'model/gltf-binary' }), `burun_${state.model.id}_duzenlenmis.glb`);
}

async function exportSheet() {
  const names = Object.keys(VIEWS), S = 360, pad = 16, head = 96, rowLab = 34;
  const W = pad * 2 + names.length * S, H = head + 2 * (S + rowLab) + 150;
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d');
  g.fillStyle = '#fff'; g.fillRect(0, 0, W, H);
  g.fillStyle = '#0b5d66'; g.font = '600 28px Segoe UI, sans-serif';
  g.fillText('Burun Simülasyonu · Öncesi / Sonrası', pad, 44);
  g.fillStyle = '#4a5a64'; g.font = '16px Segoe UI, sans-serif';
  g.fillText(`Model ${state.model.id} · ${new Date().toLocaleString('tr-TR')} · Aynı kamera, 6 standart görünüm`, pad, 72);
  const wasLines = viewer.showLines;
  ['before', 'after'].forEach((which, r) => {
    const y = head + r * (S + rowLab);
    g.fillStyle = which === 'before' ? '#4a5a64' : '#0b5d66';
    g.font = '700 16px Segoe UI, sans-serif';
    g.fillText(which === 'before' ? 'ÖNCESİ' : 'SONRASI', pad, y + 22);
    names.forEach((v, i) => {
      const img = viewer.snapshot(v, which, S);
      g.drawImage(img, pad + i * S, y + rowLab, S, S);
      g.fillStyle = '#7b8a93'; g.font = '14px Segoe UI, sans-serif';
      if (r === 0) g.fillText(`${VIEWS[v].label} ${VIEWS[v].sub}`, pad + i * S + 8, y + 22);
    });
  });
  viewer.showLines = wasLines;
  const ch = TOOLS.filter((t) => state.values[t.id]);
  g.fillStyle = '#16232b'; g.font = '600 16px Segoe UI, sans-serif';
  const yb = head + 2 * (S + rowLab) + 34;
  g.fillText('Uygulanan değişiklikler:', pad, yb);
  g.font = '15px Segoe UI, sans-serif'; g.fillStyle = '#4a5a64';
  const txt = ch.length ? ch.map((t) => `${t.name} ${toolValText(t, state.values[t.id])}`).join('   ·   ') : 'Değişiklik yok';
  g.fillText(txt, pad, yb + 26);
  const mb = measure(viewer.positions('before'), state.model.anatomy).values, ma = measure(viewer.positions('after'), state.model.anatomy).values;
  g.fillText(mb.slice(0, 4).map((m, i) => `${m.name}: ${fmt(m.v)} → ${fmt(ma[i].v)}${m.unit}`).join('   ·   '), pad, yb + 52);
  g.fillStyle = '#7b8a93'; g.font = '13px Segoe UI, sans-serif';
  g.fillText('Görselleştirmedir; tıbbi tanı ya da ameliyat sonucu garantisi değildir.', pad, yb + 84);
  c.toBlob((b) => download(b, `burun_${state.model.id}_pafta.png`), 'image/png');
}

// ------------------------------------------------------------------ misc
function showScreen(name) {
  $('#screen-upload').hidden = name !== 'upload';
  $('#screen-editor').hidden = name !== 'editor';
  document.querySelectorAll('.step').forEach((b) => b.classList.toggle('active', b.dataset.screen === name));
  if (name === 'editor' && viewer) requestAnimationFrame(() => viewer.resize());
}

let toastT;
// demo nose template cards: preview only, the model is not changed
document.querySelectorAll('.tpl-card').forEach((card) => {
  card.addEventListener('click', () => {
    document.querySelectorAll('.tpl-card').forEach((c) => c.classList.toggle('picked', c === card));
    toast(`${card.querySelector('.tpl-name').textContent}: şablonlar şimdilik yalnızca önizleme, modelinize uygulanmaz.`);
  });
});

function toast(msg, err = false) {
  const t = $('#toast');
  t.textContent = msg; t.className = `toast${err ? ' err' : ''}`; t.hidden = false;
  clearTimeout(toastT); toastT = setTimeout(() => { t.hidden = true; }, err ? 7000 : 4000);
}

async function loadRecent() {
  try {
    const list = await (await fetch('/api/models')).json();
    if (!list.length) return;
    $('#recent').innerHTML = '<h3>Önceki modeller</h3>' + list.slice(0, 5).map((id) => `<button class="btn" data-id="${id}">${id}</button>`).join('');
    $('#recent').addEventListener('click', async (e) => {
      const b = e.target.closest('button[data-id]');
      if (!b) return;
      showScreen('editor'); $('#loading').hidden = false;
      try { await openModel(b.dataset.id); } finally { $('#loading').hidden = true; }
    });
  } catch { /* server offline */ }
}

function init() {
  buildSlots();
  buildViewButtons();
  $('#btnBuild').addEventListener('click', build);
  document.querySelectorAll('.step').forEach((b) => b.addEventListener('click', () => !b.disabled && showScreen(b.dataset.screen)));
  $('#modeBtns').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b && viewer) setMode(b.dataset.mode); });
  $('#btnUndo').addEventListener('click', undo);
  $('#btnRedo').addEventListener('click', redo);
  $('#btnReset').addEventListener('click', resetAll);
  $('#chkLines').addEventListener('change', (e) => viewer && viewer.setLines(e.target.checked));
  $('#chkHeat').addEventListener('change', (e) => { if (!viewer) return; viewer.setHeat(e.target.checked); $('#legend').hidden = !e.target.checked; refreshPanels(); });
  $('#chkGhost').addEventListener('change', (e) => { if (viewer) viewer.ghost = e.target.checked; });
  $('#chkClose').addEventListener('change', (e) => { if (!viewer) return; viewer.closeUp = e.target.checked; setActiveView(viewer.currentView); });
  $('#dlJson').addEventListener('click', () => download(new Blob([JSON.stringify(changesJson(), null, 2)], { type: 'application/json' }), `burun_${state.model.id}_degisiklikler.json`));
  $('#dlEdited').addEventListener('click', exportEdited);
  $('#dlSheet').addEventListener('click', exportSheet);
  window.addEventListener('keydown', (e) => {
    if (!(e.ctrlKey || e.metaKey)) return;
    if (e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); }
    if (e.key.toLowerCase() === 'y') { e.preventDefault(); redo(); }
  });
  // curtain drag
  const vp = $('#viewport');
  let dragging = false;
  const move = (e) => { if (!dragging) return; const r = vp.getBoundingClientRect(); viewer.split = Math.min(0.98, Math.max(0.02, (e.clientX - r.left) / r.width)); positionCurtain(); };
  $('#curtain').addEventListener('pointerdown', (e) => { dragging = true; e.target.setPointerCapture?.(e.pointerId); e.stopPropagation(); });
  window.addEventListener('pointermove', move);
  window.addEventListener('pointerup', () => { dragging = false; });
  updateBuild();
  loadRecent();
  const m = new URLSearchParams(location.search).get('model');
  if (m) openModel(m);
}
init();
