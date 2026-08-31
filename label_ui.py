#!/usr/bin/env python3
"""Local web UI for dragging phase boundaries. Keyboard-first, auto-saving.

Writes the same manual file `manual_labels.py` reads, under the same one-way
rule, so the UI and the CLI are two doors into one artefact: fix a few episodes
here, then `tune` the thresholds against them and regenerate the rest.

The source clips are 4K 10-bit HEVC and no browser will play them, so each
episode is transcoded once to a small H.264 proxy. That decode is the whole
cost -- 69 s for a 16 s episode, and no faster with a lighter encoder -- so the
clips are built in parallel behind the server and cached: the UI answers
immediately, and each episode's picture appears as its proxy lands. Transcoding
keeps the frame count identical (`-vsync 0`), so a proxy frame IS the frame the
labels index, and the page maps time to frame through the proxy's own duration
rather than a nominal fps.

    python3 label_ui.py --root ~/Datasets/...260712... \
        --labels data/step_labels/260712_step_labels_v3.jsonl \
        --manual data/step_labels/260712_manual.json

    drag a boundary or an event pin, or:
    left/right  step a frame (shift: 10)      1-5  set that phase at the playhead
    q / w / e   set grasp_open / grasp_close / cut here, again to clear
    space       play/pause                    x    delete the nearest boundary
    j / k       previous / next episode       r    toggle reviewed
    d           exclude this episode          next-x  cycle the excluded ones
    g           next episode missing an event (they are also sorted to the front)

Every edit saves itself. Excluded episodes stay listed and stay editable, so a
rejection can be looked at again; only `manual_labels.py apply` drops them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_steps_v3                                                   # noqa: E402
from label_steps_v3 import speed_of                                     # noqa: E402
import manual_labels                                                    # noqa: E402
from manual_labels import (                                            # noqa: E402
    TAXONOMIES, dump_manual, events_of, labels_of, load_manual, load_rows,
    marks_of, validate,
)

# Rebound by `use_taxonomy` before the server starts. The default is 260712's
# five-phase labelling, so an existing command line keeps meaning what it did.
TAXONOMY = label_steps_v3
EVENTS, EVENT_BOUNDARY = label_steps_v3.EVENTS, label_steps_v3.EVENT_BOUNDARY
ORDER, COLORS = label_steps_v3.ORDER, label_steps_v3.COLORS
EVENT_COLORS = label_steps_v3.EVENT_COLORS
read_board = label_steps_v3.read_board
LEFT_KEY, RIGHT_KEY = label_steps_v3.LEFT_KEY, label_steps_v3.RIGHT_KEY


def use_taxonomy(name: str):
    """Review a different session's labelling in this same UI.

    Everything the page does -- dragging a boundary, the one-way check, the
    auto-save, the proxy queue -- is the same work whichever session is loaded.
    Only the phase list, the palette, the arm naming and where the clip lives
    differ, so those are the only things swapped.
    """
    global TAXONOMY, EVENTS, EVENT_BOUNDARY, ORDER, COLORS, EVENT_COLORS
    global read_board, LEFT_KEY, RIGHT_KEY
    mod = manual_labels.use_taxonomy(name)
    TAXONOMY = mod
    EVENTS, EVENT_BOUNDARY = mod.EVENTS, mod.EVENT_BOUNDARY
    ORDER, COLORS, EVENT_COLORS = mod.ORDER, mod.COLORS, mod.EVENT_COLORS
    read_board = mod.read_board
    LEFT_KEY, RIGHT_KEY = mod.LEFT_KEY, mod.RIGHT_KEY
    return mod
EPISODE_RE = re.compile(r"^\d{8}_\d{6}$")

PAGE = r"""<!doctype html>
<meta charset="utf-8"><title>phase labeller</title>
<style>
body{margin:0;background:#0b0f14;color:#e6edf5;font:13px/1.5 ui-sans-serif,system-ui,sans-serif}
header{display:flex;gap:14px;align-items:center;padding:8px 14px;border-bottom:1px solid #243040}
main{padding:14px;max-width:1200px;margin:0 auto}
video{width:100%;max-height:46vh;background:#000;border-radius:6px;display:block}
canvas{width:100%;display:block;margin-top:12px;border-radius:6px;background:#141b24;cursor:pointer}
select{background:#141b24;color:#e6edf5;border:1px solid #243040;border-radius:6px;padding:5px 9px;font:inherit}
.dim{color:#8b9bb0}.bad{color:#fca5a5}
kbd{background:#141b24;border:1px solid #243040;border-radius:4px;padding:1px 5px;font-size:11px}
b.chip{display:inline-block;width:9px;height:9px;border-radius:2px;margin:0 5px 0 12px}
button{background:#141b24;color:#e6edf5;border:1px solid #243040;border-radius:6px;padding:5px 10px;font:inherit;cursor:pointer}
button:hover{border-color:#3a4a5e}button.on{background:#1d4ed8;border-color:#1d4ed8}
#tuner{display:none;margin-top:12px;border:1px solid #243040;border-radius:8px;padding:12px 14px;background:#0f151d}
#tuner.open{display:block}
.knob{display:grid;grid-template-columns:150px 1fr 74px 58px;gap:10px;align-items:center;margin:5px 0}
.knob input[type=range]{width:100%}
.knob input[type=number]{background:#141b24;color:#e6edf5;border:1px solid #243040;border-radius:5px;padding:3px 6px;font:inherit;width:100%}
.knob .was{font-size:11px;color:#6b7f96;text-align:right}
.knob.moved input[type=number]{border-color:#f59e0b;color:#fbbf24}
.grp{margin:10px 0 4px;font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:#8b9bb0}
#tuneout{margin-top:10px;font-size:12px;white-space:pre-wrap;font-family:ui-monospace,monospace;color:#cbd5e1}
.row{display:flex;gap:8px;align-items:center;margin-top:10px;flex-wrap:wrap}
</style>
<header>
  <select id=episode></select>
  <span id=frame class=dim></span>
  <span style=flex:1></span>
  <span id=counts class=dim></span>
  <button id=nextGap title="next episode missing an event">next !</button>
  <button id=nextExcluded>next ✗</button>
  <button id=exclude>exclude episode</button>
  <button id=tuneToggle title="fit the constants against what you reviewed (t)">constants</button>
  <span id=status class=dim></span>
</header>
<main>
  <video id=video preload=auto></video>
  <canvas id=strip height=176></canvas>
  <div id=legend class=dim style="margin-top:10px"></div>
  <div id=tuner>
    <div class=dim>Drag a value and the derived boundary moves on the strip above,
      under your own mark. Nothing is written until you re-derive.</div>
    <div id=knobs></div>
    <div class=row>
      <button id=btnScore>score against reviewed</button>
      <button id=btnTune>fit (coordinate search)</button>
      <button id=btnReset>reset to defaults</button>
      <span style=flex:1></span>
      <button id=btnRederive title="rewrite the labels file; reviewed episodes are left alone">re-derive all</button>
    </div>
    <div id=tuneout class=dim></div>
  </div>
  <div class=dim style="margin-top:8px">
    drag a boundary or an event pin &nbsp;·&nbsp; <kbd>←</kbd><kbd>→</kbd> frame
    (<kbd>shift</kbd> ×10) &nbsp;·&nbsp; <kbd>1</kbd>–<kbd>5</kbd> set phase here
    &nbsp;·&nbsp; <kbd>q</kbd><kbd>w</kbd><kbd>e</kbd> set grasp_open / grasp_close / cut here
    (the boundary follows)
    &nbsp;·&nbsp; <kbd>x</kbd> delete nearest &nbsp;·&nbsp; <kbd>space</kbd> play
    &nbsp;·&nbsp; <kbd>j</kbd><kbd>k</kbd> episode &nbsp;·&nbsp; <kbd>r</kbd> reviewed
    &nbsp;·&nbsp; <kbd>d</kbd> exclude &nbsp;·&nbsp; <kbd>g</kbd> next missing
    &nbsp;·&nbsp; <kbd>t</kbd> constants
  </div>
</main>
<script>
const COLORS = __COLORS__, ORDER = __ORDER__;
const EVENTS = __EVENTS__, EVENT_COLORS = __EVENT_COLORS__;
// One key per event, so a taxonomy with no events binds no keys and every
// event code path below turns into a loop over nothing.
const EVENT_KEYS = ['q', 'w', 'e'].slice(0, EVENTS.length);
const LEFT = '#60a5fa', RIGHT = '#f472b6';       // gripper, cutter
const PHASE_LANE = 46, PIN_LANE = [58, 76];
const $ = s => document.querySelector(s);
const video = $('#video'), strip = $('#strip'), ctx = strip.getContext('2d');
let list = [], ep = null, S = null, drag = null, timer = 0;

const N = () => S.frames;
const at = () => video.duration ? Math.min(N() - 1,
    Math.round(video.currentTime / video.duration * N())) : 0;
const seek = f => { if (!video.duration) return;
    video.currentTime = (Math.max(0, Math.min(N() - 1, f)) + 0.5) / N() * video.duration; };

const tag = e => e.excluded ? '✗' : e.reviewed ? '✓'
               : (e.gaps && e.gaps.length) ? '!' : '·';
const optionText = e => `${tag(e)} ${e.episode} (${e.frames}f)`
  + ((e.gaps && e.gaps.length && !e.reviewed) ? '  missing ' + e.gaps.join(', ') : '');

// Excluded episodes stay in the list and stay editable -- rejecting one is a
// judgement to be looked at again, not a delete. Only `apply` drops them.
const isGap = e => e.gaps && e.gaps.length && !e.reviewed && !e.excluded;

function renderCounts(){
  const done = list.filter(e => e.reviewed && !e.excluded).length;
  const out = list.filter(e => e.excluded).length;
  const gap = list.filter(isGap).length;
  $('#counts').textContent = `${done} ✓   ${out} ✗   ${gap} !`;
  $('#nextExcluded').style.display = out ? '' : 'none';
  $('#nextGap').style.display = gap ? '' : 'none';
}

// A missing event is the one thing here that cannot be derived, so it gets its
// own walk: g steps to the next episode that is short one.
function gotoGap(){
  const pending = list.filter(isGap);
  if (!pending.length) return;
  const here = pending.findIndex(e => e.episode === ep);
  load(pending[(here + 1) % pending.length].episode);
}

function gotoExcluded(){
  const out = list.filter(e => e.excluded);
  if (!out.length) return;
  const here = out.findIndex(e => e.episode === ep);
  load(out[(here + 1) % out.length].episode);
}

async function boot(){
  list = await (await fetch('/api/episodes')).json();
  $('#episode').innerHTML = list.map(e =>
    `<option value="${e.episode}">${optionText(e)}</option>`).join('');
  $('#legend').innerHTML = ORDER.map((p, i) =>
    `<b class=chip style="background:${COLORS[p]}"></b>${i+1} ${p}`).join('')
    + EVENTS.map((n, i) =>
    `<b class=chip style="background:${EVENT_COLORS[n]}"></b>${EVENT_KEYS[i]} ${n}`).join('');
  renderCounts();
  await load(ep || list[0].episode);
  const tick = () => { if (S) draw(); requestAnimationFrame(tick); };
  tick();
}

async function load(name){
  ep = name; $('#episode').value = ep;
  S = await (await fetch('/api/episode/' + ep)).json();
  $('#exclude').textContent = S.excluded ? 'excluded — restore' : 'exclude episode';
  if (S.gaps && S.gaps.length && !S.reviewed)
    say('no ' + S.gaps.map(g => g + ' — place it and the boundary follows').join('; '), true);
  if (S.ready) { video.src = '/proxy/' + ep + '.mp4'; video.load(); say(''); }
  else { video.removeAttribute('src'); video.load();   // else the last frame stays up
         say('building this clip… (about a minute, once)'); waitForProxy(name); }
  previewTuned();               // the trial boundaries belong to this episode too
  draw();
}

async function waitForProxy(name){        // the marks are editable meanwhile
  if (ep !== name) return;
  const r = await (await fetch('/api/episode/' + name)).json();
  if (ep !== name) return;
  if (!r.ready) return setTimeout(() => waitForProxy(name), 3000);
  S.ready = true; video.src = '/proxy/' + name + '.mp4'; say('');
}

function say(text, bad){ $('#status').textContent = text;
  $('#status').className = bad ? 'bad' : 'dim'; }

function phaseAt(f){ let p = S.marks[0][1];
  for (const [g, q] of S.marks) if (f >= g) p = q; return p; }

function save(){
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const r = await (await fetch('/api/episode/' + ep, {method: 'POST',
      headers: {'content-type': 'application/json'},
      body: JSON.stringify({marks: S.marks, events: S.events,
                            reviewed: S.reviewed, excluded: S.excluded})})).json();
    if (!r.ok) return say(r.error, true);
    say(S.excluded ? 'excluded' : 'saved');
    const row = list.find(e => e.episode === ep);
    if (row){ row.reviewed = S.reviewed; row.excluded = S.excluded;
      const o = [...$('#episode').options].find(o => o.value === ep);
      if (o) o.textContent = optionText(row); }
    renderCounts();
  }, 250);
}

function edit(fn){ fn(); S.reviewed = true; sortMarks(); save(); draw(); }
function sortMarks(){ S.marks.sort((a, b) => a[0] - b[0]); }

// Each instant IS a phase boundary: the event and the mark that starts the
// named phase are one thing, so moving either moves the other.
const BOUNDARY = {grasp_open: 'grasp_approach', grasp_close: 'lift',
                  cut: 'post_cut_retract'};

function bindBoundary(name, frame){
  const step = BOUNDARY[name];
  if (!step) return;
  const i = S.marks.findIndex(m => m[1] === step);
  if (frame === null){ if (i > 0) S.marks.splice(i, 1); return; }
  if (i >= 0) S.marks[i][0] = frame; else S.marks.push([frame, step]);
}

function bindEvent(step, frame){
  const name = Object.keys(BOUNDARY).find(k => BOUNDARY[k] === step);
  if (name) S.events[name] = frame;
}

function setEvent(i, frame){
  const name = EVENTS[i];
  if (frame !== null){                            // instants run one way too
    for (let j = 0; j < i; j++){ const f = S.events[EVENTS[j]];
      if (f !== null && f > frame) return say(`${name} would land before ${EVENTS[j]}`, true); }
    for (let j = i + 1; j < EVENTS.length; j++){ const f = S.events[EVENTS[j]];
      if (f !== null && f < frame) return say(`${name} would land after ${EVENTS[j]}`, true); }
  }
  edit(() => { S.events[name] = frame; bindBoundary(name, frame); });
}


// ---- constants panel -------------------------------------------------------
// The CLI answers "which setting scores best". This answers "where does this
// setting actually put the boundary", which is the question a reviewer can act
// on: the trial boundary is drawn as a dashed line through the same strip that
// carries their own mark, so being 20 frames early is something you see rather
// than something you read off a table.
let KNOBS = null, TUNED = null, tuneTimer = 0;

async function loadKnobs(){
  KNOBS = await (await fetch('/api/knobs')).json();
  const byB = {};
  for (const k of Object.keys(KNOBS.grid))
    (byB[KNOBS.boundary[k] || 'other'] ||= []).push(k);
  const host = $('#knobs'); host.innerHTML = '';
  for (const b of Object.keys(byB)){
    const h = document.createElement('div');
    h.className = 'grp';
    h.innerHTML = `<b class=chip style="background:${COLORS[b] || '#888'}"></b>${b}`;
    host.appendChild(h);
    for (const k of byB[b]){
      const vals = KNOBS.grid[k], def = KNOBS.defaults[k];
      const cur = KNOBS.current[k] !== undefined ? KNOBS.current[k] : def;
      const row = document.createElement('div');
      row.className = 'knob'; row.dataset.knob = k;
      row.innerHTML =
        `<label for=k_${k}>${k}</label>`
        + `<input type=range id=r_${k} min=0 max=${vals.length - 1} step=1 list=l_${k}>`
        + `<input type=number id=k_${k} step=any value=${cur}>`
        + `<span class=was>was ${def}</span>`;
      host.appendChild(row);
      const num = row.querySelector('input[type=number]');
      const rng = row.querySelector('input[type=range]');
      // The slider steps through the grid the search itself uses, so a hand
      // sweep and a fitted result land on the same values and can be compared.
      const nearest = v => vals.reduce((a, _, i) =>
        Math.abs(vals[i] - v) < Math.abs(vals[a] - v) ? i : a, 0);
      rng.value = nearest(+cur);
      rng.oninput = () => { num.value = vals[+rng.value]; knobChanged(); };
      num.oninput = () => { rng.value = nearest(+num.value); knobChanged(); };
    }
  }
  markMoved(); previewTuned();
}

function knobParams(){
  const out = {};
  document.querySelectorAll('.knob').forEach(row => {
    const v = +row.querySelector('input[type=number]').value;
    if (isFinite(v)) out[row.dataset.knob] = v;
  });
  return out;
}

function markMoved(){
  document.querySelectorAll('.knob').forEach(row => {
    const k = row.dataset.knob;
    const v = +row.querySelector('input[type=number]').value;
    row.classList.toggle('moved', Math.abs(v - KNOBS.defaults[k]) > 1e-9);
  });
}

function knobChanged(){
  markMoved();
  clearTimeout(tuneTimer);
  tuneTimer = setTimeout(previewTuned, 90);   // one request per gesture, not per pixel
}

async function previewTuned(){
  if (!KNOBS || !$('#tuner').classList.contains('open') || !S) { TUNED = null; return draw(); }
  const r = await (await fetch('/api/preview', {method: 'POST',
      headers: {'content-type': 'application/json'},
      body: JSON.stringify({episode: ep, params: knobParams()})})).json();
  TUNED = r.marks || null;
  if (r.error) say(r.error, true);
  draw();
}

const pct = x => (100 * x).toFixed(1) + '%';
function scoreText(label, s){
  let out = `${label}  ${s.episodes} episode(s)   agreement ${pct(s.agreement)}\n`;
  for (const p of KNOBS.order){
    const v = s.onset[p]; if (!v) continue;
    out += `    ${p.padEnd(18)} `
      + (v.median === null ? 'never placed'
         : `median ${v.median > 0 ? '+' : ''}${v.median} f   |median| ${v.abs_median} f   p90 ${v.p90} f`)
      + (v.missing ? `   missing ${v.missing}` : '') + '\n';
  }
  return out;
}

async function doScore(){
  $('#tuneout').textContent = 'scoring…';
  const r = await (await fetch('/api/score', {method: 'POST',
      headers: {'content-type': 'application/json'},
      body: JSON.stringify({params: knobParams()})})).json();
  if (r.error) return $('#tuneout').textContent = r.error;
  // fit and held are reported apart because a setting fitted on every reviewed
  // episode and scored on the same ones cannot be wrong, and cannot be trusted.
  $('#tuneout').textContent = scoreText('all  ', r.all)
    + scoreText('fit  ', r.fit) + scoreText('held ', r.held);
}

async function doTune(){
  $('#tuneout').textContent = 'searching…';
  const r = await (await fetch('/api/tune', {method: 'POST',
      headers: {'content-type': 'application/json'},
      body: JSON.stringify({params: knobParams(), knobs: Object.keys(KNOBS.grid)})})).json();
  if (r.error) return $('#tuneout').textContent = r.error;
  for (const [k, v] of Object.entries(r.params)){
    const n = $('#k_' + k); if (!n) continue;
    n.value = v; n.dispatchEvent(new Event('input'));
  }
  let out = `fit on ${r.n_fit}, held out ${r.n_held}\n`
    + `  fit   ${pct(r.fit_before.agreement)} -> ${pct(r.fit.agreement)}\n`
    + `  held  ${pct(r.held_before.agreement)} -> ${pct(r.held.agreement)}\n`;
  out += r.history.length ? '\nwhat moved:\n' : '\nnothing improved on the fit half.\n';
  for (const h of r.history)
    out += `    ${h.knob.padEnd(18)} = ${String(h.value).padEnd(6)} -> ${pct(h.agreement)}\n`;
  out += '\n' + scoreText('held ', r.held);
  $('#tuneout').textContent = out;
}

async function doRederive(){
  const done = list.filter(e => e.reviewed || e.excluded).length;
  if (!confirm(`Rewrite the derived labels with these constants?\n`
      + `${done} reviewed/excluded episode(s) are left untouched.`)) return;
  $('#tuneout').textContent = 're-deriving…';
  const r = await (await fetch('/api/rederive', {method: 'POST',
      headers: {'content-type': 'application/json'},
      body: JSON.stringify({params: knobParams()})})).json();
  $('#tuneout').textContent = `rewrote ${r.rewritten} row(s); kept ${r.kept} reviewed.`;
  await boot();
}

function toggleTuner(){
  const open = $('#tuner').classList.toggle('open');
  $('#tuneToggle').classList.toggle('on', open);
  if (open && !KNOBS) loadKnobs(); else previewTuned();
}

function toggleExcluded(){
  S.excluded = !S.excluded;
  $('#exclude').textContent = S.excluded ? 'excluded — restore' : 'exclude episode';
  save(); draw();
}

function setPhase(rank){
  const f = at(), phase = ORDER[rank];
  const lo = Math.max(...S.marks.filter(m => m[0] < f).map(m => ORDER.indexOf(m[1])), 0);
  const hi = Math.min(...S.marks.filter(m => m[0] > f).map(m => ORDER.indexOf(m[1])), ORDER.length - 1);
  if (rank < lo || rank > hi) return say(`${phase} would run backwards here`, true);
  edit(() => { const i = S.marks.findIndex(m => m[0] === f);
    if (i >= 0) S.marks[i][1] = phase; else S.marks.push([f, phase]); });
}

function nearest(f){                       // boundary index closest to a frame, never 0
  let best = -1, d = Infinity;
  S.marks.forEach(([g], i) => { if (i && Math.abs(g - f) < d){ d = Math.abs(g - f); best = i; } });
  return best;
}

function draw(){
  const W = strip.getBoundingClientRect().width, dpr = devicePixelRatio, H = 176;
  strip.width = W * dpr; strip.height = H * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const X = f => f / N() * W;
  ctx.globalAlpha = S.excluded ? .3 : 1;
  ctx.font = '10px ui-sans-serif';

  S.marks.forEach(([f, p], i) => {
    const x1 = X(i + 1 < S.marks.length ? S.marks[i+1][0] : N());
    ctx.fillStyle = COLORS[p] || '#888';
    ctx.fillRect(X(f), 0, Math.max(1, x1 - X(f)), 38);
    if (!i) return;
    ctx.fillStyle = '#fff'; ctx.fillRect(X(f) - 1, 0, 2, 44);          // grab handle
    ctx.fillRect(X(f) - 4, 38, 9, 6);
  });
  S.derived.forEach(([f, p], i) => {
    const x1 = X(i + 1 < S.derived.length ? S.derived[i+1][0] : N());
    ctx.globalAlpha *= .4; ctx.fillStyle = COLORS[p] || '#888';
    ctx.fillRect(X(f), 48, Math.max(1, x1 - X(f)), 9);
    ctx.globalAlpha = S.excluded ? .3 : 1;
  });
  ctx.fillStyle = '#8b9bb0'; ctx.fillText('derived', 4, 57);

  // The trial boundaries, through the whole strip so the distance to the
  // reviewer's own handle above is the thing you read, not a second colour bar.
  if (TUNED) TUNED.forEach(([f, p], i) => {
    if (!i) return;
    const x = X(f);
    ctx.save();
    ctx.setLineDash([4, 3]); ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    ctx.restore();
    const w = ctx.measureText(p).width + 6;
    ctx.fillStyle = '#fbbf24'; ctx.fillRect(x, 0, w, 12);
    ctx.fillStyle = '#0b0f14'; ctx.fillText(p, x + 3, 9);
  });

  const line = (pts, top, h, max, color) => {
    if (!pts.length) return;
    ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    pts.forEach(([f, v], i) => { const x = X(f), y = top + h - Math.min(v / max, 1) * h;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
  };
  const panel = (label, top, h, max, l, r) => {
    line(l, top, h, max, LEFT); line(r, top, h, max, RIGHT);
    ctx.fillStyle = '#8b9bb0'; ctx.fillText(label, 4, top + 9);
    const w = ctx.measureText(label).width;
    ctx.fillStyle = LEFT;  ctx.fillText('left', 10 + w, top + 9);
    ctx.fillStyle = RIGHT; ctx.fillText('right', 12 + w + ctx.measureText('left').width,
                                        top + 9);
  };
  panel('grip 0–100', 84, 34, 100, S.grip_l, S.grip_r);
  panel('speed 0–60 mm/s', 126, 40, 60, S.speed_l, S.speed_r);

  EVENTS.forEach(name => {                          // instants, draggable pins
    const f = S.events[name];
    if (f === null || f === undefined) return;
    const c = EVENT_COLORS[name], x = X(f);
    ctx.strokeStyle = c; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    const w = ctx.measureText(name).width + 8;
    ctx.fillStyle = c; ctx.fillRect(x - w / 2, PIN_LANE[0], w, 14);
    ctx.fillStyle = '#0b0f14'; ctx.fillText(name, x - w / 2 + 4, PIN_LANE[0] + 10);
  });
  ctx.globalAlpha = 1;

  const x = X(at());
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.beginPath();
  ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
  $('#frame').textContent = `frame ${at()} / ${N() - 1}   ${phaseAt(at())}`
    + (S.excluded ? '   ✗ excluded' : S.reviewed ? '   ✓ reviewed' : '');
}

function pinAt(f, px){                              // nearest event pin, in frames
  let best = null, d = Infinity;
  EVENTS.forEach(name => { const g = S.events[name];
    if (g === null || g === undefined) return;
    if (Math.abs(g - f) < d){ d = Math.abs(g - f); best = name; } });
  return d / N() * px < 10 ? best : null;
}

const frameAtX = e => Math.round(e.offsetX / strip.getBoundingClientRect().width * N());

strip.onmousedown = e => {
  const px = strip.getBoundingClientRect().width, f = frameAtX(e), i = nearest(f);
  const pin = pinAt(f, px);
  if (e.offsetY >= PIN_LANE[0] && e.offsetY <= PIN_LANE[1] && pin) drag = {pin};
  else if (e.offsetY < PHASE_LANE && i > 0 &&
           Math.abs(S.marks[i][0] - f) / N() * px < 7) drag = {mark: i};
  else seek(f);
};
addEventListener('mousemove', e => {
  if (!drag) return;
  const b = strip.getBoundingClientRect();
  const f = Math.round((e.clientX - b.left) / b.width * N());
  if (drag.pin !== undefined){
    const i = EVENTS.indexOf(drag.pin);
    let lo = 0, hi = N() - 1;
    EVENTS.forEach((n, j) => { const g = S.events[n];
      if (g === null || g === undefined || j === i) return;
      if (j < i) lo = Math.max(lo, g); else hi = Math.min(hi, g); });
    edit(() => S.events[drag.pin] = Math.max(lo, Math.min(hi, f)));
    seek(S.events[drag.pin]);
  } else {
    const lo = S.marks[drag.mark - 1][0] + 1;
    const hi = drag.mark + 1 < S.marks.length ? S.marks[drag.mark + 1][0] - 1 : N() - 1;
    edit(() => { const g = Math.max(lo, Math.min(hi, f));
                 S.marks[drag.mark][0] = g; bindEvent(S.marks[drag.mark][1], g); });
    seek(S.marks[drag.mark][0]);
  }
});
addEventListener('mouseup', () => { drag = null; });
$('#exclude').onclick = toggleExcluded;
$('#nextExcluded').onclick = gotoExcluded;
$('#nextGap').onclick = gotoGap;

$('#episode').onchange = e => load(e.target.value);

addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT') return;
  const step = e.shiftKey ? 10 : 1;
  const i = list.findIndex(x => x.episode === ep);
  if (e.key === 'ArrowLeft') seek(at() - step);
  else if (e.key === 'ArrowRight') seek(at() + step);
  else if (e.key === ' ') video.paused ? video.play() : video.pause();
  else if (e.key === 'j') load(list[Math.max(0, i - 1)].episode);
  else if (e.key === 'k') load(list[Math.min(list.length - 1, i + 1)].episode);
  else if (e.key === 'r'){ S.reviewed = !S.reviewed; save(); draw(); }
  else if (e.key === 'd') toggleExcluded();
  else if (e.key === 'g') gotoGap();
  else if (e.key === 't') toggleTuner();
  else if (e.key === 'x'){ const n = nearest(at());
    if (n > 0) edit(() => { bindEvent(S.marks[n][1], null); S.marks.splice(n, 1); }); }
  else if (EVENT_KEYS.includes(e.key)){             // press again to clear it
    const i = EVENT_KEYS.indexOf(e.key), f = at();
    setEvent(i, S.events[EVENTS[i]] === f ? null : f);
  }
  else if (/^[1-9]$/.test(e.key) && +e.key <= ORDER.length) setPhase(+e.key - 1);
  else return;
  e.preventDefault();
});
video.addEventListener('error', () => {
  const c = video.error && video.error.code;
  say(`the browser could not load this clip (media error ${c})`, true);
});
$('#tuneToggle').onclick = toggleTuner;
$('#btnScore').onclick = doScore;
$('#btnTune').onclick = doTune;
$('#btnReset').onclick = () => {
  for (const [k, v] of Object.entries(KNOBS.defaults)){
    const n = $('#k_' + k); if (!n) continue;
    n.value = v; n.dispatchEvent(new Event('input'));
  }
  $('#tuneout').textContent = '';
};
$('#btnRederive').onclick = doRederive;
addEventListener('resize', () => S && draw());
boot();
</script>
"""


def render_page() -> str:
    return (PAGE.replace("__COLORS__", json.dumps(COLORS))
                .replace("__ORDER__", json.dumps(list(ORDER)))
                .replace("__EVENTS__", json.dumps(list(EVENTS)))
                .replace("__EVENT_COLORS__", json.dumps(EVENT_COLORS)))


def playable(path: Path) -> bool:
    """Does this file decode? A half-written proxy must never be promoted."""
    done = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                           "-show_entries", "format=duration", "-of",
                           "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return done.returncode == 0 and float(done.stdout.strip()) > 0
    except ValueError:
        return False


def build_proxy(root: Path, proxy_dir: Path, episode: str,
                row: dict | None = None) -> bool:
    out = proxy_dir / f"{episode}.mp4"
    if out.exists():
        return True
    source = TAXONOMY.clip_path(root, episode, row)
    if not source.exists():
        return False
    # A temp path unique to this attempt. Two builders once shared
    # <episode>.part.mp4 and raced: one renamed it away, the other wrote its
    # trailer into nothing, and a truncated file was left in place that no
    # browser would play.
    tmp = proxy_dir / f".{episode}.{os.getpid()}.{threading.get_ident()}.mp4"
    # -vsync 0 keeps the frame count identical to the source, which is what
    # makes a proxy frame index the same picture the labels do.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-an",
                    "-vf", "scale=960:-2", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "26", "-g", "15", "-vsync", "0", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(tmp)], check=False)
    if not tmp.exists():
        return False
    if not playable(tmp):
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(out)
    return True


class Store:
    def __init__(self, a: argparse.Namespace):
        self.root, self.manual_path, self.proxy_dir = a.root, a.manual, a.proxy_dir
        self.rows = load_rows(a.labels)
        self.access_log = bool(a.access_log)
        self.pending: set[str] = set()
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=max(1, a.jobs))
        self.labels_path = a.labels
        self.tuner = Tuner(self)
        self.tuner_params: dict = {}

    def rederive(self, params: dict, keep: set[str]) -> int:
        """Rewrite the labels file under `params`, leaving reviewed rows alone.

        The derived labels are a proposal and the reviewed ones are the answer,
        so a re-derivation must never walk over a mark somebody placed by eye.
        `keep` is those episodes; their rows are carried through untouched and
        counted separately, so the reviewer can see that fitting a constant did
        not quietly undo an afternoon's work.
        """
        rows, changed = [], 0
        for episode in sorted(self.rows):
            row = dict(self.rows[episode])
            if episode not in keep:
                try:
                    labels = self.tuner.derive(episode, params)
                except Exception:
                    rows.append(row)
                    continue
                src = self.tuner.inputs(episode)[0]
                times = np.asarray(src["times"], float) if "times" in src else (
                    np.linspace(row["steps"][0]["t0"], row["steps"][-1]["t1"],
                                int(row["frames"])))
                row["steps"] = TAXONOMY.runs(labels, times) if hasattr(
                    TAXONOMY, "runs") else label_steps_v3.runs(labels, times)
                changed += 1
            rows.append(row)
        self.labels_path.write_text(
            "".join(json.dumps(r, default=float) + "\n" for r in rows))
        self.rows = {r["episode"]: r for r in rows}
        print(f"[rederive] {changed} row(s) rewritten, {len(keep)} reviewed kept",
              flush=True)
        return changed

    def want_proxy(self, episode: str, ahead: bool = False) -> bool:
        """True if the clip is ready; otherwise start building it.

        Opening an episode is the request to transcode it. Without this only
        the episodes named in the manual file were ever built, and every other
        one sat polling a proxy that nobody had queued.

        A session whose clips a browser can already play needs none of it: the
        source is served directly and every episode is ready the moment the
        server is. That is the whole reason the transcode exists, so where it
        buys nothing it is skipped rather than run to produce a copy.
        """
        if not TAXONOMY.NEEDS_PROXY:
            return TAXONOMY.clip_path(self.root, episode,
                                      self.rows.get(episode)).exists()
        if ahead:
            threading.Thread(target=self.look_ahead, args=(episode,),
                             daemon=True).start()
        if (self.proxy_dir / f"{episode}.mp4").exists():
            return True
        with self.lock:
            if episode in self.pending:
                return False
            self.pending.add(episode)
        self.pool.submit(self._build, episode)
        return False

    def look_ahead(self, episode: str, n: int = 6) -> None:
        """Queue the next few episodes: that is where the reviewer is going."""
        order = self.order()
        if episode not in order:
            return
        i = order.index(episode)
        for nxt in order[i + 1:i + 1 + n]:
            self.want_proxy(nxt)

    def _build(self, episode: str) -> None:
        try:
            ok = build_proxy(self.root, self.proxy_dir, episode,
                             self.rows.get(episode))
            print(f"[proxy] {episode} {'ok' if ok else 'FAILED'}", flush=True)
        finally:
            with self.lock:
                self.pending.discard(episode)

    def gaps(self, episode: str) -> list[str]:
        """What the derivation could not place and a person still can.

        This is what sorts the queue, so it has to name work a reviewer can
        actually do. Where the taxonomy has events, a gap is an event the rules
        did not find -- but only where the board was recorded at all, because an
        episode with no MCU file has no channel to read and no gap to close.

        Where there are no events, a gap is a PHASE that never starts. That is
        the case a dead jaw channel produces: the clip shows the jaw perfectly
        well, so the boundary is there to be marked even though the sensor
        reports a flat line. 153 of the 882 episodes are in exactly that state.
        """
        row = self.rows[episode]
        if EVENTS:
            boards = row.get("boards") or {}
            if not (boards.get("left") and boards.get("right")):
                return []
            return [e for e in EVENTS if row.get("events", {}).get(e) is None]
        present = {s["step"] for s in row["steps"]}
        return [p for p in ORDER[1:] if p not in present]

    def entries(self) -> list[dict]:
        return load_manual(self.manual_path) if self.manual_path.exists() else []

    def order(self) -> list[str]:
        """Manual-file episodes, then the ones with a gap, then the rest.

        A missing event is the one thing in this dataset that needs a person, so
        it goes where a person will reach it rather than 400 episodes down.
        """
        listed = [e["episode"] for e in self.entries() if e["episode"] in self.rows]
        done = {e["episode"] for e in self.entries()
                if e.get("reviewed") or e.get("excluded")}
        # Within the manual file too, not only after it. Seeding writes every
        # episode, which used to leave the whole listed block in file order and
        # bury the ones actually needing a person 400 rows down.
        listed.sort(key=lambda k: (k in done, not self.gaps(k)))
        seen = set(listed)
        gapped = [k for k in sorted(self.rows) if k not in seen and self.gaps(k)]
        rest = [k for k in sorted(self.rows) if k not in seen and k not in set(gapped)]
        return listed + gapped + rest

    def entry(self, episode: str) -> dict:
        for e in self.entries():
            if e["episode"] == episode:
                return e
        row = self.rows[episode]
        return dict(episode=episode, reviewed=False, excluded=False,
                    frames=int(row["frames"]), note="",
                    events=events_of(row), marks=marks_of(row))

    def write(self, entry: dict) -> None:
        entries = self.entries()
        for i, e in enumerate(entries):
            if e["episode"] == entry["episode"]:
                entry["note"] = e.get("note", "")
                entries[i] = entry
                break
        else:
            entries.append(entry)
        dump_manual(entries, self.manual_path)

    def state(self, episode: str) -> dict:
        row, entry = self.rows[episode], self.entry(episode)
        n = int(row["frames"])
        keep = np.linspace(0, n - 1, min(n, 900)).astype(int)
        times = np.linspace(row["steps"][0]["t0"], row["steps"][-1]["t1"], n)
        traces = {}
        for side, name in (("l", LEFT_KEY), ("r", RIGHT_KEY)):
            board = read_board(self.root, name, episode)
            if board is None or len(board["t"]) < 5:
                traces[f"grip_{side}"] = traces[f"speed_{side}"] = []
                continue
            at = lambda v: [[int(f), round(float(x), 1)] for f, x in
                            zip(keep, np.interp(times[keep], board["t"], v))]
            traces[f"grip_{side}"] = at(board["grip"])
            traces[f"speed_{side}"] = at(speed_of(board["pos"], board["t"], 0.25))
        return dict(episode=episode, frames=n, marks=entry["marks"], **traces,
                    events={k: entry.get("events", {}).get(k) for k in EVENTS},
                    reviewed=bool(entry.get("reviewed")),
                    excluded=bool(entry.get("excluded")),
                    derived=marks_of(row), derived_events=events_of(row),
                    gaps=self.gaps(episode),
                    ready=self.want_proxy(episode, ahead=True))


class Tuner:
    """Re-derive labels under trial constants, and score them against the review.

    The CLI `tune` searches blind: it prints an agreement percentage and leaves
    the reviewer to guess which boundary moved and why. Everything here exists
    to answer that instead -- one episode re-derived live while a number is
    dragged, and the boundary redrawn under the reviewer's own mark.

    Channels are read once per episode and kept. That is what makes a search
    usable at all: a coordinate descent over eight knobs re-derives an episode
    a few hundred times, and re-opening two HDF5 files each time is the whole
    cost.
    """

    def __init__(self, store: Store):
        self.store = store
        self.cache: dict[str, tuple] = {}
        self.lock = threading.Lock()

    def inputs(self, episode: str):
        with self.lock:
            hit = self.cache.get(episode)
        if hit is None:
            row = TAXONOMY.derive_row(self.store.root, self.store.rows[episode])
            hit = (row,
                   read_board(self.store.root, LEFT_KEY, episode),
                   read_board(self.store.root, RIGHT_KEY, episode))
            with self.lock:
                self.cache[episode] = hit
        return hit

    def derive(self, episode: str, params: dict) -> np.ndarray:
        row, left, right = self.inputs(episode)
        a = SimpleNamespace(**{**manual_labels.DEFAULTS, **params})
        labels, _ = TAXONOMY.label_episode(row, left, right, a)
        return labels

    def marks(self, episode: str, params: dict) -> list[list]:
        labels = self.derive(episode, params)
        edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1]
        return [[int(i), str(labels[i])] for i in edges]

    def reviewed(self) -> list[dict]:
        return [e for e in self.store.entries()
                if e.get("reviewed") and not e.get("excluded")
                and e["episode"] in self.store.rows]

    def score(self, params: dict, entries: list[dict]) -> dict:
        """Per-frame agreement, and where each boundary lands against the mark.

        Onset error is reported in FRAMES and signed, because "18 frames late on
        appendix_lift" tells a reviewer which constant to reach for and "84 %
        agreement" does not. A boundary the rules never place is counted as
        missing rather than folded into the average, which would reward a
        setting for placing fewer boundaries.
        """
        agree = total = 0
        onset: dict[str, list] = {}
        for e in entries:
            n = int(self.store.rows[e["episode"]]["frames"])
            truth = labels_of(e["marks"], n)
            got = self.derive(e["episode"], params)
            agree += int(np.count_nonzero(truth == got))
            total += n
            for step in ORDER:
                t = np.flatnonzero(truth == step)
                g = np.flatnonzero(got == step)
                onset.setdefault(step, []).append(
                    int(g[0] - t[0]) if len(t) and len(g) else None)
        out = {}
        for step, vals in onset.items():
            ok = [v for v in vals if v is not None]
            out[step] = dict(
                n=len(ok), missing=sum(v is None for v in vals),
                median=float(np.median(ok)) if ok else None,
                abs_median=float(np.median(np.abs(ok))) if ok else None,
                p90=float(np.percentile(np.abs(ok), 90)) if ok else None)
        return dict(agreement=agree / max(total, 1), frames=total,
                    episodes=len(entries), onset=out)

    def split(self, entries: list[dict]) -> tuple[list, list]:
        """Fit on half, score on the other half.

        Alternating the episode list rather than taking a prefix: the review
        queue is ordered by what needed a person, so a prefix would fit on the
        hard half and score on the easy one.
        """
        ordered = sorted(entries, key=lambda e: e["episode"])
        return ordered[0::2], ordered[1::2]

    def search(self, knobs: list[str], params: dict, passes: int = 2) -> dict:
        """Coordinate descent over `knobs`, fitted on half the review.

        Not a full product. Eight knobs over this grid is 129,600 settings and
        the old CLI took the product regardless, which is why it was only ever
        run with `--knob`. Descent visits the sum instead of the product -- 39
        settings a pass here -- and reports the path it took so a reviewer can
        see which knob actually moved the score rather than trusting a winner.
        """
        entries = self.reviewed()
        if not entries:
            return dict(error="no reviewed episode to fit against")
        fit, held = self.split(entries)
        best = dict(params)
        history = []
        score = self.score(best, fit)["agreement"]
        for _ in range(passes):
            improved = False
            for knob in knobs:
                trials = TAXONOMY.TUNE_GRID.get(knob, [])
                for value in trials:
                    if value == best.get(knob, manual_labels.DEFAULTS.get(knob)):
                        continue
                    cand = dict(best, **{knob: value})
                    s = self.score(cand, fit)["agreement"]
                    if s > score + 1e-9:
                        best, score, improved = cand, s, True
                        history.append(dict(knob=knob, value=value,
                                            agreement=round(s, 4)))
            if not improved:
                break
        return dict(params={k: best.get(k, manual_labels.DEFAULTS.get(k))
                            for k in TAXONOMY.TUNE_GRID},
                    history=history,
                    fit=self.score(best, fit), held=self.score(best, held),
                    fit_before=self.score(params, fit),
                    held_before=self.score(params, held),
                    n_fit=len(fit), n_held=len(held))


def handler(store: Store):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if store.access_log:
                print(f"[req] {self.address_string()} {fmt % args}", flush=True)

        def handle_one_request(self):
            # A video element aborts requests constantly -- it seeks, it
            # cancels. Those are not faults and their tracebacks buried the
            # lines that matter.
            try:
                super().handle_one_request()
            except (ConnectionResetError, BrokenPipeError):
                self.close_connection = True

        def reply(self, body: bytes, kind: str, code: int = 200, extra=()):
            self.send_response(code)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(body)))
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def json(self, payload, code=200):
            self.reply(json.dumps(payload).encode(), "application/json", code)

        def known(self, episode: str) -> bool:
            if EPISODE_RE.fullmatch(episode) and episode in store.rows:
                return True
            self.json(dict(error="unknown episode"), 404)
            return False

        def video(self, path: Path):
            size = path.stat().st_size
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
                start = int(m.group(1)) if m.group(1) else max(0, size - int(m.group(2)))
                if m.group(1) and m.group(2):
                    end = min(int(m.group(2)), end)
            if start >= size:
                return self.reply(b"", "video/mp4", 416,
                                  [("content-range", f"bytes */{size}")])
            length = end - start + 1
            self.send_response(206 if rng else 200)
            self.send_header("content-type", "video/mp4")
            self.send_header("accept-ranges", "bytes")
            self.send_header("content-length", str(length))
            if rng:
                self.send_header("content-range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                while length > 0:
                    chunk = f.read(min(262144, length))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    length -= len(chunk)

        def do_GET(self):
            path = unquote(self.path.split("?")[0])
            if path == "/":
                self.reply(render_page().encode(), "text/html; charset=utf-8")
            elif path == "/api/episodes":
                entries = {e["episode"]: e for e in store.entries()}
                self.json([dict(episode=k, frames=int(store.rows[k]["frames"]),
                                reviewed=bool(entries.get(k, {}).get("reviewed")),
                                excluded=bool(entries.get(k, {}).get("excluded")),
                                gaps=store.gaps(k))
                           for k in store.order()])
            elif (m := re.fullmatch(r"/api/episode/(\S+)", path)) and self.known(m.group(1)):
                self.json(store.state(m.group(1)))
            elif (m := re.fullmatch(r"/proxy/(\S+)\.mp4", path)) and self.known(m.group(1)):
                clip = (store.proxy_dir / f"{m.group(1)}.mp4" if TAXONOMY.NEEDS_PROXY
                        else TAXONOMY.clip_path(store.root, m.group(1),
                                                store.rows.get(m.group(1))))
                self.video(clip) if clip.exists() else self.json(dict(error="no proxy"), 404)
            elif path == "/api/knobs":
                self.json(dict(
                    defaults={k: manual_labels.DEFAULTS.get(k)
                              for k in TAXONOMY.TUNE_GRID},
                    current=dict(store.tuner_params),
                    grid=TAXONOMY.TUNE_GRID,
                    boundary=getattr(TAXONOMY, "KNOB_BOUNDARY", {}),
                    order=list(ORDER),
                    reviewed=len(store.tuner.reviewed())))
            elif not path.startswith(("/api/", "/proxy/")):
                self.json(dict(error="not found"), 404)

        def body(self) -> dict:
            n = int(self.headers.get("content-length") or 0)
            return json.loads(self.rfile.read(n)) if n else {}

        def do_POST(self):
            path = unquote(self.path.split("?")[0])
            if path in ("/api/preview", "/api/score", "/api/tune",
                        "/api/rederive", "/api/knobs"):
                return self.tuning(path)
            m = re.fullmatch(r"/api/episode/(\S+)", unquote(self.path))
            if not m or not self.known(m.group(1)):
                return
            episode = m.group(1)
            payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
            events = payload.get("events") or {}
            entry = dict(episode=episode, reviewed=bool(payload.get("reviewed")),
                         excluded=bool(payload.get("excluded")),
                         frames=int(store.rows[episode]["frames"]), note="",
                         events={k: None if events.get(k) is None else int(events[k])
                                 for k in EVENTS},
                         marks=[[int(f), str(s)] for f, s in payload["marks"]])
            if problems := validate(entry):
                return self.json(dict(ok=False, error=problems[0]), 400)
            store.write(entry)
            print(f"[save] {episode}  {len(entry['marks'])} marks"
                  f"{'  excluded' if entry['excluded'] else ''}"
                  f"{'  reviewed' if entry['reviewed'] else ''}", flush=True)
            self.json(dict(ok=True))

        def tuning(self, path: str):
            """Fit the constants without leaving the page.

            Every route here is read-only on the dataset except `/api/rederive`,
            which is the one action that rewrites the labels file -- and it
            leaves reviewed episodes alone, because a hand mark outranks any
            setting that reproduces it.
            """
            p = self.body()
            params = {k: float(v) for k, v in (p.get("params") or {}).items()
                      if k in TAXONOMY.TUNE_GRID and v is not None}
            if path == "/api/knobs":
                store.tuner_params = params
                return self.json(dict(ok=True))
            if path == "/api/preview":
                episode = p.get("episode")
                if episode not in store.rows:
                    return self.json(dict(error="unknown episode"), 404)
                try:
                    return self.json(dict(marks=store.tuner.marks(episode, params)))
                except Exception as exc:                     # a bad constant is
                    return self.json(dict(error=str(exc)), 400)   # not a crash
            if path == "/api/score":
                entries = store.tuner.reviewed()
                if not entries:
                    return self.json(dict(error="no reviewed episode yet — "
                                                "review a few, then score"), 400)
                fit, held = store.tuner.split(entries)
                return self.json(dict(all=store.tuner.score(params, entries),
                                      fit=store.tuner.score(params, fit),
                                      held=store.tuner.score(params, held)))
            if path == "/api/tune":
                knobs = [k for k in (p.get("knobs") or list(TAXONOMY.TUNE_GRID))
                         if k in TAXONOMY.TUNE_GRID]
                out = store.tuner.search(knobs, params)
                if "error" in out:
                    return self.json(out, 400)
                store.tuner_params = out["params"]
                return self.json(out)
            if path == "/api/rederive":
                keep = {e["episode"] for e in store.entries()
                        if e.get("reviewed") or e.get("excluded")}
                n = store.rederive(params, keep)
                store.tuner_params = params
                return self.json(dict(ok=True, rewritten=n, kept=len(keep)))

    return Handler


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--manual", type=Path, required=True)
    p.add_argument("--proxy-dir", type=Path, default=Path("results/proxy"))
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--jobs", type=int, default=24,
                   help="concurrent transcodes; decode is the whole cost")
    p.add_argument("--access-log", action="store_true",
                   help="print every request, to see what the browser asks for")
    p.add_argument("--all", action="store_true",
                   help="build proxies for every episode, not just the manual file's")
    p.add_argument("--taxonomy", choices=sorted(TAXONOMIES), default="v3",
                   help="which session's phase list to review (default: 260712's)")
    a = p.parse_args()

    use_taxonomy(a.taxonomy)
    a.proxy_dir.mkdir(parents=True, exist_ok=True)
    store = Store(a)
    episodes = store.order() if a.all else [e["episode"] for e in store.entries()]
    # Serve first, transcode behind it: the marks are editable before the
    # picture is, and the page picks each clip up as it lands. Everything goes
    # through one queue -- warm-up and on-demand alike -- so no episode is ever
    # built twice at once.
    waiting = [e for e in episodes if e in store.rows and not store.want_proxy(e)]
    if waiting:
        print(f"building {len(waiting)} proxy clip(s) behind the server "
              f"(cached in {a.proxy_dir})")

    print(f"{len(store.rows)} episodes, {len(store.entries())} in {a.manual}")
    print(f"-> http://{a.host}:{a.port}    every edit saves itself")
    try:
        ThreadingHTTPServer((a.host, a.port), handler(store)).serve_forever()
    except KeyboardInterrupt:
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
