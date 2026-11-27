// 3-D viewer: a rotating C-alpha trace on a canvas (no WebGL, no library). Demo structures come from /api/structures;
// a PDB file can also be opened locally (parsed in the browser, never uploaded), so this page works on the static site.
import { $, $$, animate, api, app, esc, list, route, tip } from './core.js';

const PAL = ['#7aa8ff', '#ffcf3d', '#3dff8f', '#ff7da0', '#c6d4ee', '#ff8f6b'];
const KD = { A: 1.8, R: -4.5, N: -3.5, D: -3.5, C: 2.5, Q: -3.5, E: -3.5, G: -0.4, H: -3.2, I: 4.5, L: 3.8, K: -3.9,
  M: 1.9, F: 2.8, P: -1.6, S: -0.8, T: -0.7, W: -0.9, Y: -1.3, V: 4.2 };
const THREE = { ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C', GLN: 'Q', GLU: 'E', GLY: 'G', HIS: 'H', ILE: 'I',
  LEU: 'L', LYS: 'K', MET: 'M', PHE: 'F', PRO: 'P', SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V', MSE: 'M' };

const plddtCol = v => v > 90 ? '#0053d6' : v > 70 ? '#65cbf3' : v > 50 ? '#ffdb13' : '#ff7d45';
const mix = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
function rainbow(t) {
  const stops = [[80, 90, 255], [60, 220, 220], [80, 230, 90], [250, 220, 60], [255, 90, 70]];
  const x = Math.min(0.9999, Math.max(0, t)) * (stops.length - 1), k = Math.floor(x);
  return `rgb(${mix(stops[k], stops[k + 1], x - k).join(',')})`;
}

// Parse C-alpha atoms of the first MODEL from PDB text: [{id, segments:[{ca, b, aa}]}], breaking at CA gaps > 4.2 Å.
export function parsePdbCA(text) {
  const chains = new Map();
  let last = null;
  for (const line of text.split(/\r?\n/)) {
    if (line.startsWith('ENDMDL')) break;
    if (!(line.startsWith('ATOM') || line.startsWith('HETATM')) || line.slice(12, 16).trim() !== 'CA') continue;
    const alt = line[16];
    if (alt && alt !== ' ' && alt !== 'A') continue;
    const ch = line[21].trim() || 'A', aa = THREE[line.slice(17, 20).trim()];
    if (!aa) continue;
    const p = [+line.slice(30, 38), +line.slice(38, 46), +line.slice(46, 54)], b = +line.slice(60, 66) || 0;
    if (!chains.has(ch)) { chains.set(ch, { id: ch, segments: [] }); last = null; }
    const c = chains.get(ch);
    const prev = last && last.ch === ch ? last.p : null;
    if (!prev || Math.hypot(p[0] - prev[0], p[1] - prev[1], p[2] - prev[2]) > 4.2) c.segments.push({ ca: [], b: [], aa: '' });
    const s = c.segments[c.segments.length - 1];
    s.ca.push(p); s.b.push(b); s.aa += aa;
    last = { ch, p };
  }
  return [...chains.values()];
}

function colours(st, mode) {
  const n = st.chains.reduce((a, c) => a + c.segments.reduce((x, s) => x + s.ca.length, 0), 0);
  let k = 0;
  return st.chains.map((c, ci) => c.segments.map(s => s.ca.map((_, i) => {
    const t = k++ / Math.max(n - 1, 1);
    if (mode === 'plddt') return plddtCol(s.b[i]);
    if (mode === 'rainbow') return rainbow(t);
    if (mode === 'hydropathy') return rainbow((4.5 - (KD[s.aa[i]] ?? 0)) / 9);
    return PAL[ci % PAL.length];
  })));
}

function draw(cv, st, mode, rot) {
  const g = cv.getContext('2d'), W = cv.width, H = cv.height;
  g.clearRect(0, 0, W, H);
  const all = st.chains.flatMap(c => c.segments.flatMap(s => s.ca));
  if (!all.length) return;
  const cen = [0, 1, 2].map(d => all.reduce((a, p) => a + p[d], 0) / all.length);
  const ext = Math.max(...all.map(p => Math.hypot(p[0] - cen[0], p[1] - cen[1], p[2] - cen[2])), 1);
  const s = 0.46 * Math.min(W, H) / ext;
  const [cy, sy, cx, sx] = [Math.cos(rot.yaw), Math.sin(rot.yaw), Math.cos(rot.pitch), Math.sin(rot.pitch)];
  const P = p => { const x = p[0] - cen[0], y = p[1] - cen[1], z = p[2] - cen[2];
    const x1 = cy * x + sy * y, y1 = -sy * x + cy * y;
    return [W / 2 + x1 * s, H / 2 - (cx * z - sx * y1) * s, sx * z + cx * y1]; };
  const items = [], cols = colours(st, mode);
  st.chains.forEach((c, ci) => c.segments.forEach((seg, si) => seg.ca.forEach((p, i) => {
    if (i) items.push({ d: Math.max(P(p)[2], P(seg.ca[i - 1])[2]), k: 'l', a: P(seg.ca[i - 1]), b: P(p), c: cols[ci][si][i] });
  })));
  (st.spheres || []).forEach(q => items.push({ d: P(q)[2], k: 's', a: P(q), r: q[3] * s,
    c: q[3] < 1.15 ? '#ff5050' : q[3] < 2.3 ? '#3dff8f' : '#7aa8ff' }));
  (st.points || []).forEach(q => items.push({ d: P(q)[2], k: 'p', a: P(q), c: '#3dff8f' }));
  items.sort((u, v) => v.d - u.d);
  for (const it of items) {
    g.globalAlpha = Math.max(0.25, Math.min(1, 0.65 - it.d / ext * 0.35));
    g.strokeStyle = g.fillStyle = it.c;
    if (it.k === 'l') { g.lineWidth = 3.2; g.beginPath(); g.moveTo(it.a[0], it.a[1]); g.lineTo(it.b[0], it.b[1]); g.stroke(); }
    else if (it.k === 's') { g.lineWidth = 1.2; g.beginPath(); g.arc(it.a[0], it.a[1], Math.max(it.r, 1), 0, 6.283); g.stroke(); }
    else { g.beginPath(); g.arc(it.a[0], it.a[1], 2, 0, 6.283); g.fill(); }
  }
  g.globalAlpha = 1;
}

route('viewer', async () => {
  const demos = await api('/structures');
  app().innerHTML = `<p class="kicker">Interactive · C-alpha trace</p><h1>3-D viewer</h1>
    <p class="lead">Rotate the demo structures (drag, or let them spin) to see in 3-D what the tool pages show as
      projections. You can also open your own PDB file: it is read in this browser and never uploaded.</p>
    <div class="side viewer"><div class="panel">
      <h3>Structure</h3><div id="v-pick">${list(demos, (d, i) => `<button type="button" class="${i ? 'alt' : ''}" data-i="${i}">${esc(d.title)}</button>`)}</div>
      <label for="v-file">Or open a PDB file ${tip('First MODEL, C-alpha atoms only; altloc A. Nothing leaves your computer.')}</label>
      <input type="file" id="v-file" accept=".pdb,.ent,.txt">
      <label for="v-col">Colour ${tip('chain: one colour per chain; pLDDT: AlphaFold confidence from the B-factor column; rainbow: N- to C-terminus; hydropathy: Kyte-Doolittle, red = hydrophobic.')}</label>
      <select id="v-col"><option>chain</option><option>plddt</option><option>rainbow</option><option>hydropathy</option></select>
      <div class="ctl chk"><label><input type="checkbox" id="v-spin" checked> Auto-rotate</label></div>
      <p class="small mute" id="v-note"></p></div>
      <div><canvas id="v-cv" width="720" height="520" aria-label="Rotating C-alpha trace"></canvas>
      <p class="small mute">Drag to rotate. Far atoms are dimmer. Breaks in the line = missing residues or chain ends.</p></div></div>`;
  const cv = $('#v-cv'), rot = { yaw: 0.6, pitch: 0.35 };
  let st = demos[0], drag = null;
  const pick = d => { st = d; $('#v-col').value = d.colour || 'chain';
    $('#v-note').textContent = d.note || ''; };
  pick(st);
  $$('#v-pick button').forEach(b => b.addEventListener('click', () => {
    $$('#v-pick button').forEach(x => x.classList.add('alt')); b.classList.remove('alt'); pick(demos[+b.dataset.i]); }));
  $('#v-file').addEventListener('change', async e => {
    const f = e.target.files[0]; if (!f) return;
    const chains = parsePdbCA(await f.text());
    pick({ title: f.name, chains, colour: 'chain',
      note: `${f.name}: ${chains.length} chain(s), ${chains.reduce((a, c) => a + c.segments.reduce((x, s) => x + s.ca.length, 0), 0)} residues.` });
  });
  cv.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointerup', () => { drag = null; });
  cv.addEventListener('pointermove', e => { if (!drag) return;
    rot.yaw += (e.clientX - drag[0]) * 0.01; rot.pitch += (e.clientY - drag[1]) * 0.01; drag = [e.clientX, e.clientY]; });
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (still) $('#v-spin').checked = false;
  animate(() => {
    if ($('#v-spin') && $('#v-spin').checked && !drag && !document.hidden) rot.yaw += 0.006;
    draw(cv, st, $('#v-col') ? $('#v-col').value : 'chain', rot);
  });
});
