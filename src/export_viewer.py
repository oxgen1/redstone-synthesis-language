"""Standalone interactive HTML5 Canvas viewer + live block-level redstone simulator."""

from __future__ import annotations

import json
from pathlib import Path

from .layout import CompiledCircuit


def _serialize_circuit(circuit: CompiledCircuit) -> dict[str, object]:
    blocks: list[list[object]] = []
    for (x, y, z), b in circuit.world.blocks.items():
        if b.name == "minecraft:smooth_stone" and y == 0:
            continue  # Drawn implicitly as baseplate grid
        short = b.name.replace("minecraft:", "")
        props = dict(b.props)
        blocks.append([x, y, z, short, props])
    return {
        "name": circuit.name,
        "width": circuit.width,
        "height": circuit.height,
        "length": circuit.length,
        "hasDffs": circuit.has_dffs,
        "inputs": [
            {"name": p.name, "bit": p.bit, "width": p.width, "label": p.label, "x": p.x, "y": p.y, "z": p.z}
            for p in circuit.input_pins
        ],
        "outputs": [
            {"name": p.name, "bit": p.bit, "width": p.width, "label": p.label, "x": p.x, "y": p.y, "z": p.z}
            for p in circuit.output_pins
        ],
        "railLabels": [[z, lbl] for z, lbl in circuit.rail_labels],
        "signs": {
            f"{x},{y},{z}": [ln for ln in sd.lines if ln]
            for (x, y, z), sd in circuit.world.signs.items()
        },
        "blocks": blocks,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>RSL Redstone Viewer — __NAME__</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, sans-serif;
    background: #111318; color: #e5e7eb; display: flex; height: 100vh; overflow: hidden;
  }
  #sidebar {
    width: 290px; background: #181b22; border-right: 1px solid #2a2f3a;
    padding: 16px; display: flex; flex-direction: column; gap: 14px; overflow-y: auto;
  }
  h1 { font-size: 17px; margin: 0; color: #f87171; letter-spacing: 0.3px; }
  .meta { font-size: 12px; color: #9ca3af; }
  .section { border-top: 1px solid #2a2f3a; padding-top: 12px; }
  .section h2 { font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; color: #9ca3af; margin: 0 0 8px 0; }
  .pin-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 5px 8px; border-radius: 6px; background: #20242e; margin-bottom: 4px; font-size: 13px;
  }
  .pin-row code { color: #d1d5db; font-size: 12px; }
  .toggle {
    width: 40px; height: 22px; border-radius: 99px; border: none; cursor: pointer;
    background: #374151; position: relative; transition: background 0.12s;
  }
  .toggle::after {
    content: ""; position: absolute; width: 16px; height: 16px; border-radius: 50%;
    background: #e5e7eb; top: 3px; left: 3px; transition: transform 0.12s;
  }
  .toggle.on { background: #22c55e; }
  .toggle.on::after { transform: translateX(18px); }
  .lamp {
    width: 14px; height: 14px; border-radius: 50%; background: #3b2d1f;
    border: 1px solid #6b4f2e; box-shadow: none;
  }
  .lamp.on { background: #fde047; border-color: #fef08a; box-shadow: 0 0 10px #facc15; }
  .bus-val { font-family: ui-monospace, monospace; font-size: 12px; color: #93c5fd; margin-left: 6px; }
  button.btn {
    background: #2563eb; color: white; border: none; border-radius: 6px;
    padding: 7px 10px; font-size: 12px; cursor: pointer; font-weight: 600;
  }
  button.btn:hover { background: #1d4ed8; }
  button.btn.sec { background: #2d3340; }
  button.btn.sec:hover { background: #3b4252; }
  .row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  #main { flex: 1; position: relative; overflow: hidden; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  canvas:active { cursor: grabbing; }
  #tooltip {
    position: absolute; pointer-events: none; background: rgba(17,19,24,0.92);
    border: 1px solid #374151; border-radius: 6px; padding: 6px 9px; font-size: 12px;
    font-family: ui-monospace, monospace; display: none; white-space: pre;
  }
  #legend {
    position: absolute; bottom: 12px; right: 12px; background: rgba(24,27,34,0.9);
    border: 1px solid #2a2f3a; border-radius: 8px; padding: 8px 12px; font-size: 11px;
    display: flex; gap: 12px; color: #cbd5e1;
  }
  .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
</style>
</head>
<body>
<div id="sidebar">
  <div>
    <h1>__NAME__</h1>
    <div class="meta" id="meta"></div>
  </div>
  <div class="section">
    <h2>View</h2>
    <div class="row">
      <button class="btn" id="btnAll">All Layers</button>
      <button class="btn sec" id="btnFit">Fit</button>
      <span class="meta" id="layerLbl">All</span>
    </div>
    <input type="range" id="layerSlider" min="-1" max="5" value="-1" style="width:100%; margin-top:8px;" />
  </div>
  <div class="section">
    <h2>Simulation</h2>
    <div class="row">
      <button class="btn" id="btnRun">Pause</button>
      <button class="btn sec" id="btnStep">+1 rt</button>
      <button class="btn sec" id="btnSettle">Settle</button>
      <button class="btn sec" id="btnClk" style="display:none;">Pulse clk</button>
    </div>
    <div class="meta" id="tickInfo" style="margin-top:6px;">Tick: 0 rt</div>
  </div>
  <div class="section">
    <h2>Inputs (Levers)</h2>
    <div id="inputs"></div>
  </div>
  <div class="section">
    <h2>Outputs (Lamps)</h2>
    <div id="outputs"></div>
  </div>
</div>
<div id="main">
  <canvas id="cv"></canvas>
  <div id="tooltip"></div>
  <div id="legend">
    <span><i class="sw" style="background:#ef4444"></i>Dust (lit)</span>
    <span><i class="sw" style="background:#5c1d1d"></i>Dust (off)</span>
    <span><i class="sw" style="background:#22c55e"></i>Input</span>
    <span><i class="sw" style="background:#f97316"></i>DFF/Reg</span>
    <span><i class="sw" style="background:#facc15"></i>Lamp (lit)</span>
    <span><i class="sw" style="background:#64748b"></i>Repeater</span>
    <span><i class="sw" style="background:#0ea5e9"></i>Comparator (sub)</span>
  </div>
</div>
<script>
const CIRCUIT = __DATA__;
const DIRS = { east:[1,0,0], west:[-1,0,0], south:[0,0,1], north:[0,0,-1], up:[0,1,0], down:[0,-1,0] };
const OPP = { east:'west', west:'east', south:'north', north:'south', up:'down', down:'up' };
const HDIRS = ['north','south','east','west'];
const PERP = { north:['east','west'], south:['east','west'], east:['north','south'], west:['north','south'] };
const NON_OPAQUE = new Set(['air','redstone_wire','repeater','comparator','redstone_torch','redstone_wall_torch','lever','oak_wall_sign','oak_sign']);

const key = (x,y,z) => `${x},${y},${z}`;
const blockMap = new Map();
for (const [x,y,z,name,props] of CIRCUIT.blocks) {
  blockMap.set(key(x,y,z), {x,y,z,name,props});
}
const isOpaque = (x,y,z) => {
  if (y === 0 && x >= 0 && z >= 0 && x < CIRCUIT.width && z < CIRCUIT.length) return true;
  const b = blockMap.get(key(x,y,z));
  return b ? !NON_OPAQUE.has(b.name) : false;
};

const wires = new Map();      // k -> {x,y,z,nbrs,weak}
const repeaters = new Map();  // k -> {x,y,z,inDir,outDir,delay,powered,locked,sched}
const comparators = new Map();// k -> {x,y,z,inDir,outDir,mode,power,sched}
const torches = new Map();    // k -> {x,y,z,attachKey,lit,sched}
const levers = new Map();     // k -> {x,y,z,on}
const lamps = new Map();      // k -> {x,y,z,lit}

for (const [k, b] of blockMap) {
  if (b.name === 'redstone_wire') wires.set(k, {x:b.x,y:b.y,z:b.z,nbrs:[],weak:[],power:0});
  else if (b.name === 'repeater') {
    const inDir = b.props.facing || 'north';
    repeaters.set(k, {
      x:b.x,y:b.y,z:b.z,inDir,outDir:OPP[inDir],delay:+(b.props.delay||1),
      powered:b.props.powered==='true',locked:b.props.locked==='true',sched:null
    });
  } else if (b.name === 'comparator') {
    const inDir = b.props.facing || 'north';
    comparators.set(k, {x:b.x,y:b.y,z:b.z,inDir,outDir:OPP[inDir],mode:b.props.mode||'compare',power:0,sched:null});
  } else if (b.name === 'redstone_torch') {
    torches.set(k, {x:b.x,y:b.y,z:b.z,attachKey:key(b.x,b.y-1,b.z),lit:b.props.lit!=='false',sched:null});
  } else if (b.name === 'redstone_wall_torch') {
    const [dx,dy,dz] = DIRS[OPP[b.props.facing||'east']];
    torches.set(k, {x:b.x,y:b.y,z:b.z,attachKey:key(b.x+dx,b.y+dy,b.z+dz),lit:b.props.lit!=='false',sched:null});
  } else if (b.name === 'lever') {
    const face = b.props.face || 'floor';
    let attach = [b.x, b.y-1, b.z];
    if (face === 'ceiling') attach = [b.x, b.y+1, b.z];
    else if (face === 'wall') { const [dx,dy,dz] = DIRS[OPP[b.props.facing||'north']]; attach = [b.x+dx, b.y+dy, b.z+dz]; }
    levers.set(k, {x:b.x,y:b.y,z:b.z,attach,on:false});
  } else if (b.name === 'redstone_lamp') {
    lamps.set(k, {x:b.x,y:b.y,z:b.z,lit:false});
  }
}

for (const [k, w] of wires) {
  const {x,y,z} = w;
  const aboveOp = isOpaque(x,y+1,z);
  const conns = {};
  for (const d of HDIRS) {
    const [dx,,dz] = DIRS[d];
    const nx = x+dx, nz = z+dz;
    const nk = key(nx,y,nz);
    const nb = blockMap.get(nk);
    if (wires.has(nk)) { w.nbrs.push(nk); conns[d] = 'side'; }
    else if (nb && (nb.name==='redstone_torch'||nb.name==='redstone_wall_torch'||nb.name==='lever'||nb.name==='comparator')) conns[d]='side';
    else if (nb && nb.name==='repeater') { const f=nb.props.facing; conns[d]=(f===d||f===OPP[d])?'side':'none'; }
    else if (isOpaque(nx,y,nz)) {
      if (!aboveOp && wires.has(key(nx,y+1,nz))) { w.nbrs.push(key(nx,y+1,nz)); conns[d]='up'; }
      else conns[d]='none';
    } else {
      if (wires.has(key(nx,y-1,nz))) { w.nbrs.push(key(nx,y-1,nz)); conns[d]='side'; }
      else conns[d]='none';
    }
  }
  if (isOpaque(x,y-1,z)) w.weak.push(key(x,y-1,z));
  const ccount = HDIRS.filter(d => conns[d] !== 'none').length;
  for (const d of HDIRS) {
    const [dx,,dz] = DIRS[d];
    const np = key(x+dx,y,z+dz);
    if (!isOpaque(x+dx,y,z+dz)) continue;
    if (ccount === 0) w.weak.push(np);
    else {
      const [p1,p2] = PERP[d];
      if (conns[OPP[d]] !== 'none' && conns[p1] === 'none' && conns[p2] === 'none') w.weak.push(np);
    }
  }
}

let strong = new Map(), weak = new Set(), ticks = 0;

function recompute() {
  strong = new Map();
  const addStrong = (sk, x, y, z, lvl) => { if (lvl > 0 && isOpaque(x,y,z) && (strong.get(sk)||0) < lvl) strong.set(sk, lvl); };
  for (const lv of levers.values()) if (lv.on) addStrong(key(...lv.attach), lv.attach[0], lv.attach[1], lv.attach[2], 15);
  for (const t of torches.values()) if (t.lit) addStrong(key(t.x,t.y+1,t.z), t.x, t.y+1, t.z, 15);
  for (const r of repeaters.values()) if (r.powered) {
    const [dx,dy,dz] = DIRS[r.outDir];
    addStrong(key(r.x+dx,r.y+dy,r.z+dz), r.x+dx, r.y+dy, r.z+dz, 15);
  }
  for (const c of comparators.values()) if (c.power > 0) {
    const [dx,dy,dz] = DIRS[c.outDir];
    addStrong(key(c.x+dx,c.y+dy,c.z+dz), c.x+dx, c.y+dy, c.z+dz, c.power);
  }
  for (const w of wires.values()) w.power = 0;
  const q = [];
  const seed = (wk, lvl=15) => { const w = wires.get(wk); if (lvl > 0 && w && w.power < lvl) { w.power = lvl; q.push(wk); } };
  for (const lv of levers.values()) if (lv.on) for (const [dx,dy,dz] of Object.values(DIRS)) seed(key(lv.x+dx,lv.y+dy,lv.z+dz), 15);
  for (const t of torches.values()) if (t.lit) for (const [dx,dy,dz] of Object.values(DIRS)) { const nk=key(t.x+dx,t.y+dy,t.z+dz); if (nk!==t.attachKey) seed(nk, 15); }
  for (const r of repeaters.values()) if (r.powered) { const [dx,dy,dz]=DIRS[r.outDir]; seed(key(r.x+dx,r.y+dy,r.z+dz), 15); }
  for (const c of comparators.values()) if (c.power > 0) { const [dx,dy,dz]=DIRS[c.outDir]; seed(key(c.x+dx,c.y+dy,c.z+dz), c.power); }
  for (const [sk, lvl] of strong) { const [x,y,z]=sk.split(',').map(Number); for (const [dx,dy,dz] of Object.values(DIRS)) seed(key(x+dx,y+dy,z+dz), lvl); }
  for (let i=0; i<q.length; i++) {
    const w = wires.get(q[i]);
    if (w.power <= 1) continue;
    for (const nk of w.nbrs) { const nw = wires.get(nk); if (nw.power < w.power - 1) { nw.power = w.power - 1; q.push(nk); } }
  }
  weak = new Set();
  for (const w of wires.values()) if (w.power > 0) for (const tk of w.weak) weak.add(tk);
  for (const r of repeaters.values()) {
    r.locked = false;
    for (const sd of PERP[r.inDir]) {
      const [dx,dy,dz] = DIRS[sd];
      const sk = key(r.x+dx,r.y+dy,r.z+dz);
      const sr = repeaters.get(sk);
      if (sr && sr.powered && sr.outDir === OPP[sd]) { r.locked = true; break; }
      const sc = comparators.get(sk);
      if (sc && sc.power > 0 && sc.outDir === OPP[sd]) { r.locked = true; break; }
    }
  }
  for (const [lk, lm] of lamps) {
    let lit = strong.has(lk) || weak.has(lk);
    if (!lit) {
      for (const [d, [dx,dy,dz]] of Object.entries(DIRS)) {
        const nk = key(lm.x+dx,lm.y+dy,lm.z+dz);
        const lv = levers.get(nk); if (lv && lv.on) { lit=true; break; }
        const t = torches.get(nk); if (t && t.lit && t.attachKey!==lk) { lit=true; break; }
        const r = repeaters.get(nk); if (r && r.powered && r.outDir===OPP[d]) { lit=true; break; }
        const c = comparators.get(nk); if (c && c.power > 0 && c.outDir===OPP[d]) { lit=true; break; }
      }
    }
    lm.lit = lit;
  }
}

function repInput(r) {
  const [dx,dy,dz] = DIRS[r.inDir];
  const ik = key(r.x+dx,r.y+dy,r.z+dz);
  const w = wires.get(ik); if (w && w.power > 0) return true;
  if (strong.has(ik) || weak.has(ik)) return true;
  const lv = levers.get(ik); if (lv && lv.on) return true;
  const t = torches.get(ik); if (t && t.lit && t.attachKey !== key(r.x,r.y,r.z)) return true;
  const ir = repeaters.get(ik); if (ir && ir.powered && ir.outDir === OPP[r.inDir]) return true;
  const ic = comparators.get(ik); if (ic && ic.power > 0 && ic.outDir === OPP[r.inDir]) return true;
  return false;
}

function cmpTarget(c) {
  const [dx,dy,dz] = DIRS[c.inDir];
  const ik = key(c.x+dx,c.y+dy,c.z+dz);
  let rear = wires.get(ik)?.power || 0;
  if (strong.has(ik)) rear = Math.max(rear, strong.get(ik));
  else if (weak.has(ik)) rear = 15;
  if (levers.get(ik)?.on) rear = 15;
  const t = torches.get(ik); if (t && t.lit && t.attachKey !== key(c.x,c.y,c.z)) rear = 15;
  const ir = repeaters.get(ik); if (ir && ir.powered && ir.outDir === OPP[c.inDir]) rear = 15;
  const ic = comparators.get(ik); if (ic && ic.outDir === OPP[c.inDir]) rear = Math.max(rear, ic.power);
  let side = 0;
  for (const sd of PERP[c.inDir]) {
    const [sdx,sdy,sdz] = DIRS[sd];
    const sk = key(c.x+sdx,c.y+sdy,c.z+sdz);
    side = Math.max(side, wires.get(sk)?.power || 0);
    const sr = repeaters.get(sk); if (sr && sr.powered && sr.outDir === OPP[sd]) side = 15;
    const sc = comparators.get(sk); if (sc && sc.outDir === OPP[sd]) side = Math.max(side, sc.power);
  }
  return c.mode === 'compare' ? (rear >= side ? rear : 0) : Math.max(0, rear - side);
}

function step() {
  ticks++;
  let changed = false;
  for (const c of comparators.values()) {
    const want = cmpTarget(c);
    if (want !== c.power) c.sched = want;
  }
  for (const t of torches.values()) {
    const want = !(strong.has(t.attachKey) || weak.has(t.attachKey));
    if (want !== t.lit && t.sched === null) t.sched = want;
  }
  for (const r of repeaters.values()) {
    if (r.locked) { r.sched = null; continue; }
    const want = repInput(r);
    if (r.sched === null) { if (want !== r.powered) r.sched = [r.delay, want]; }
    else if (!r.sched[1] && want) r.sched = null;
  }
  for (const c of comparators.values()) {
    const want = cmpTarget(c);
    if (want !== c.power) c.sched = want;
  }
  for (const t of torches.values()) {
    if (t.sched !== null) { if (t.lit !== t.sched) { t.lit = t.sched; changed = true; } t.sched = null; }
  }
  for (const r of repeaters.values()) {
    if (r.sched !== null && !r.locked) {
      if (r.sched[0] <= 1) { if (r.powered !== r.sched[1]) { r.powered = r.sched[1]; changed = true; } r.sched = null; }
      else r.sched[0]--;
    } else r.sched = null;
  }
  for (const c of comparators.values()) {
    if (c.sched !== null) { if (c.power !== c.sched) { c.power = c.sched; changed = true; } c.sched = null; }
  }
  if (changed) recompute();
  return changed;
}

function settle(maxT=400) {
  for (let i=0; i<maxT; i++) {
    const ch = step();
    if (!ch) {
      let pend = false;
      for (const t of torches.values()) if (t.sched !== null || (!(strong.has(t.attachKey)||weak.has(t.attachKey))) !== t.lit) { pend=true; break; }
      if (!pend) for (const r of repeaters.values()) if (r.sched !== null || (!r.locked && repInput(r) !== r.powered)) { pend=true; break; }
      if (!pend) for (const c of comparators.values()) if (c.sched !== null || cmpTarget(c) !== c.power) { pend=true; break; }
      if (!pend) break;
    }
  }
}

recompute();
settle();

// ---- UI Setup ----
document.getElementById('meta').textContent =
  `${CIRCUIT.width} × ${CIRCUIT.height} × ${CIRCUIT.length} blocks • ${CIRCUIT.blocks.length} placed` +
  (comparators.size ? ` • ${comparators.size} cmp` : '');
const slider = document.getElementById('layerSlider');
slider.max = CIRCUIT.height - 1;
let viewLayer = -1;
slider.oninput = () => { viewLayer = +slider.value; document.getElementById('layerLbl').textContent = viewLayer < 0 ? 'All' : `y = ${viewLayer}`; };
document.getElementById('btnAll').onclick = () => { viewLayer = -1; slider.value = -1; document.getElementById('layerLbl').textContent = 'All'; };

const inDiv = document.getElementById('inputs');
const toggleBtns = new Map();
for (const p of CIRCUIT.inputs) {
  const row = document.createElement('div'); row.className = 'pin-row';
  const lbl = document.createElement('code'); lbl.textContent = p.label;
  const btn = document.createElement('button'); btn.className = 'toggle';
  const lk = key(p.x,p.y,p.z);
  btn.onclick = () => {
    const lv = levers.get(lk); lv.on = !lv.on;
    btn.classList.toggle('on', lv.on);
    recompute(); updateOutputs();
  };
  toggleBtns.set(p.label, btn);
  row.append(lbl, btn); inDiv.append(row);
}

const outDiv = document.getElementById('outputs');
const lampEls = new Map();
const outGroups = new Map();
for (const p of CIRCUIT.outputs) {
  if (!outGroups.has(p.name)) outGroups.set(p.name, []);
  outGroups.get(p.name).push(p);
}
const groupValEls = new Map();
for (const [gname, pins] of outGroups) {
  if (pins.length > 1) {
    const hdr = document.createElement('div'); hdr.className = 'pin-row'; hdr.style.background = '#14171f';
    const c = document.createElement('code'); c.innerHTML = `<b>${gname}[${pins.length}]</b>`;
    const v = document.createElement('span'); v.className = 'bus-val'; v.textContent = '0';
    hdr.append(c, v); outDiv.append(hdr); groupValEls.set(gname, {el:v, pins});
  }
  for (const p of pins) {
    const row = document.createElement('div'); row.className = 'pin-row';
    const lbl = document.createElement('code'); lbl.textContent = p.label;
    const lm = document.createElement('div'); lm.className = 'lamp';
    row.append(lbl, lm); outDiv.append(row);
    lampEls.set(p.label, {el:lm, k:key(p.x,p.y,p.z)});
  }
}

function updateOutputs() {
  for (const [,{el,k}] of lampEls) el.classList.toggle('on', !!lamps.get(k)?.lit);
  for (const [,{el,pins}] of groupValEls) {
    let val = 0;
    for (const p of pins) if (lamps.get(key(p.x,p.y,p.z))?.lit) val |= (1 << p.bit);
    el.textContent = `${val} (0b${val.toString(2).padStart(pins.length,'0')})`;
  }
  document.getElementById('tickInfo').textContent = `Tick: ${ticks} rt`;
}
updateOutputs();

let running = true;
document.getElementById('btnRun').onclick = (e) => { running = !running; e.target.textContent = running ? 'Pause' : 'Run'; };
document.getElementById('btnStep').onclick = () => { step(); updateOutputs(); };
document.getElementById('btnSettle').onclick = () => { settle(); updateOutputs(); };

const clkPin = CIRCUIT.inputs.find(p => p.name === 'clk' || p.name === 'clock');
if (clkPin) {
  const b = document.getElementById('btnClk'); b.style.display = '';
  b.onclick = () => {
    const lv = levers.get(key(clkPin.x,clkPin.y,clkPin.z));
    lv.on = true; toggleBtns.get(clkPin.label).classList.add('on'); recompute(); settle();
    lv.on = false; toggleBtns.get(clkPin.label).classList.remove('on'); recompute(); settle();
    updateOutputs();
  };
}

// ---- Canvas Renderer ----
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const tip = document.getElementById('tooltip');
let zoom = 16, offX = 40, offY = 40, drag = false, dx0 = 0, dy0 = 0;

function fit() {
  cv.width = cv.parentElement.clientWidth; cv.height = cv.parentElement.clientHeight;
  zoom = Math.max(4, Math.min(32, Math.min((cv.width - 120) / CIRCUIT.width, (cv.height - 80) / CIRCUIT.length)));
  offX = (cv.width - CIRCUIT.width * zoom) / 2;
  offY = (cv.height - CIRCUIT.length * zoom) / 2;
}
window.onresize = fit; fit();
document.getElementById('btnFit').onclick = fit;

cv.onwheel = (e) => {
  e.preventDefault();
  const f = e.deltaY < 0 ? 1.15 : 1/1.15;
  const mx = e.offsetX, my = e.offsetY;
  offX = mx - (mx - offX) * f; offY = my - (my - offY) * f;
  zoom = Math.max(2, Math.min(64, zoom * f));
};
cv.onmousedown = (e) => { drag = true; dx0 = e.clientX - offX; dy0 = e.clientY - offY; };
window.onmouseup = () => { drag = false; };
cv.onmousemove = (e) => {
  if (drag) { offX = e.clientX - dx0; offY = e.clientY - dy0; return; }
  const gx = Math.floor((e.offsetX - offX) / zoom);
  const gz = Math.floor((e.offsetY - offY) / zoom);
  if (gx < 0 || gz < 0 || gx >= CIRCUIT.width || gz >= CIRCUIT.length) { tip.style.display='none'; return; }
  const lines = [`(${gx}, ${gz})`];
  for (let y = CIRCUIT.height - 1; y >= 0; y--) {
    if (viewLayer >= 0 && y !== viewLayer) continue;
    const k = key(gx,y,gz);
    const b = blockMap.get(k);
    if (!b) continue;
    let extra = '';
    if (wires.has(k)) extra = ` power=${wires.get(k).power}`;
    else if (repeaters.has(k)) { const r=repeaters.get(k); extra = ` ->${r.outDir} d=${r.delay}${r.powered?' ON':''}${r.locked?' LOCKED':''}`; }
    else if (comparators.has(k)) { const c=comparators.get(k); extra = ` ->${c.outDir} ${c.mode==='subtract'?'sub':'cmp'} p=${c.power}`; }
    else if (torches.has(k)) extra = torches.get(k).lit ? ' LIT' : ' off';
    else if (lamps.has(k)) extra = lamps.get(k).lit ? ' LIT' : ' off';
    else if (levers.has(k)) extra = levers.get(k).on ? ' ON' : ' off';
    else if (CIRCUIT.signs && CIRCUIT.signs[k]) extra = ' "' + CIRCUIT.signs[k].join(' / ') + '"';
    lines.push(`y=${y}: ${b.name}${extra}`);
  }
  tip.textContent = lines.join('\n');
  tip.style.left = (e.offsetX + 14) + 'px'; tip.style.top = (e.offsetY + 14) + 'px';
  tip.style.display = lines.length > 1 ? 'block' : 'none';
};

const BLOCK_COLOR = {
  lime_wool:'#2e6f40', red_wool:'#7f2929', orange_wool:'#9a4d17',
  light_blue_wool:'#2b5b7a', cyan_wool:'#22606b', blue_wool:'#293d7a',
  purple_wool:'#542d73', magenta_wool:'#732d63', yellow_wool:'#7a6b22',
  pink_wool:'#7a3d57', light_gray_wool:'#525866', gray_concrete:'#303540',
  magenta_terracotta:'#6b314a', yellow_concrete:'#8a731c', white_concrete:'#9ca3af',
  polished_deepslate:'#334155', lime_concrete:'#15803d', red_concrete:'#991b1b',
    cyan_concrete:'#0e7490', purple_concrete:'#6b21a8', blue_concrete:'#1d4ed8', orange_concrete:'#c2410c',
    black_concrete:'#09090b', light_gray_concrete:'#64748b', lime_terracotta:'#4d7c0f',
    light_blue_concrete:'#0284c7', quartz_block:'#e2e8f0', copper_bulb:'#b45309',
};

function drawArrow(cx, cy, dir, size, color) {
  ctx.fillStyle = color; ctx.beginPath();
  const a = dir==='east'?0 : dir==='south'?Math.PI/2 : dir==='west'?Math.PI : -Math.PI/2;
  ctx.save(); ctx.translate(cx, cy); ctx.rotate(a);
  ctx.moveTo(size, 0); ctx.lineTo(-size*0.7, -size*0.65); ctx.lineTo(-size*0.7, size*0.65);
  ctx.closePath(); ctx.fill(); ctx.restore();
}

function render() {
  ctx.fillStyle = '#0d0f14'; ctx.fillRect(0, 0, cv.width, cv.height);
  // Baseplate
  ctx.fillStyle = '#171a21';
  ctx.fillRect(offX, offY, CIRCUIT.width * zoom, CIRCUIT.length * zoom);
  ctx.strokeStyle = '#242936'; ctx.lineWidth = 1;
  ctx.strokeRect(offX, offY, CIRCUIT.width * zoom, CIRCUIT.length * zoom);

  const yMin = viewLayer < 0 ? 1 : viewLayer;
  const yMax = viewLayer < 0 ? CIRCUIT.height - 1 : viewLayer;

  for (let y = yMin; y <= yMax; y++) {
    const isUpper = viewLayer < 0 && y >= 4;
    for (const [x, by, z, name] of CIRCUIT.blocks) {
      if (by !== y) continue;
      const px = offX + x * zoom, py = offY + z * zoom;
      if (px + zoom < 0 || py + zoom < 0 || px > cv.width || py > cv.height) continue;
      const k = key(x,y,z);
      if (BLOCK_COLOR[name]) {
        ctx.fillStyle = BLOCK_COLOR[name];
        ctx.globalAlpha = isUpper ? 0.5 : 0.85;
        ctx.fillRect(px + 0.5, py + 0.5, zoom - 1, zoom - 1);
        ctx.globalAlpha = 1;
      } else if (name === 'redstone_wire') {
        const p = wires.get(k)?.power || 0;
        ctx.fillStyle = p > 0 ? `rgb(${150 + p*7}, ${25 + p*3}, 25)` : '#4a1818';
        const pad = isUpper ? zoom * 0.28 : zoom * 0.22;
        ctx.fillRect(px + pad, py + pad, zoom - pad*2, zoom - pad*2);
      } else if (name === 'repeater') {
        const r = repeaters.get(k);
        ctx.fillStyle = r.locked ? '#1e293b' : (r.powered ? '#64748b' : '#3f4654');
        ctx.fillRect(px + 1, py + 1, zoom - 2, zoom - 2);
        drawArrow(px + zoom/2, py + zoom/2, r.outDir, zoom * 0.34, r.powered ? '#ff4d4d' : '#94a3b8');
      } else if (name === 'comparator') {
        const c = comparators.get(k);
        ctx.fillStyle = c.mode === 'subtract' ? '#0c4a6e' : '#334155';
        ctx.fillRect(px + 1, py + 1, zoom - 2, zoom - 2);
        drawArrow(px + zoom/2, py + zoom/2, c.outDir, zoom * 0.36, c.power > 0 ? '#38bdf8' : '#7dd3fc');
      } else if (name === 'redstone_torch' || name === 'redstone_wall_torch') {
        const lit = torches.get(k)?.lit;
        ctx.fillStyle = lit ? '#ff3b30' : '#451a1a';
        ctx.beginPath(); ctx.arc(px + zoom/2, py + zoom/2, zoom * 0.26, 0, Math.PI*2); ctx.fill();
      } else if (name === 'lever') {
        const on = levers.get(k)?.on;
        ctx.fillStyle = on ? '#4ade80' : '#9ca3af';
        ctx.fillRect(px + zoom*0.2, py + zoom*0.2, zoom*0.6, zoom*0.6);
      } else if (name === 'redstone_lamp') {
        const lit = lamps.get(k)?.lit;
        ctx.fillStyle = lit ? '#fde047' : '#4a3723';
        ctx.fillRect(px + 1, py + 1, zoom - 2, zoom - 2);
      } else if (name.endsWith('_wall_sign')) {
        ctx.fillStyle = '#a16207';
        ctx.fillRect(px + zoom*0.25, py + zoom*0.25, zoom*0.5, zoom*0.5);
      }
    }
  }

  // Rail labels on the left & right
  if (zoom >= 6) {
    ctx.font = `${Math.max(9, Math.min(12, zoom * 0.7))}px ui-monospace, monospace`;
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillStyle = '#9ca3af';
    for (const p of CIRCUIT.inputs) ctx.fillText(p.label, offX - 6, offY + (p.z + 0.5) * zoom);
    ctx.textAlign = 'left'; ctx.fillStyle = '#fde68a';
    for (const p of CIRCUIT.outputs) ctx.fillText(p.label, offX + CIRCUIT.width * zoom + 6, offY + (p.z + 0.5) * zoom);
  }
}

let frame = 0;
function loop() {
  frame++;
  if (running && frame % 3 === 0) { if (step()) updateOutputs(); }
  render();
  requestAnimationFrame(loop);
}
loop();
</script>
</body>
</html>
"""


def build_viewer_html(circuit: CompiledCircuit) -> str:
    data_json = json.dumps(_serialize_circuit(circuit), separators=(",", ":"))
    return HTML_TEMPLATE.replace("__NAME__", circuit.name).replace("__DATA__", data_json)


def write_viewer_html(circuit: CompiledCircuit, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_viewer_html(circuit), encoding="utf-8")
