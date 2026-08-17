"""Exercise the labeller page's editing logic without a browser.

The page is a string inside `label_ui.py`, so nothing else would catch a typo
in it. Node runs the same source against a stub DOM; the checks are the
interactions that decide a label: where the playhead is, what phase covers it,
and whether an edit is allowed to run backwards along ORDER.
"""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys

import pytest


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import label_ui  # noqa: E402


HARNESS = """
const noop = () => {};
const ctx2d = () => new Proxy({}, {get:(t,k)=>
  k === 'measureText' ? () => ({width: 10}) : noop, set:()=>true});
const el = () => new Proxy({style:{}, options:[], classList:{}}, {
  get:(t,k)=> k in t ? t[k] : (k==='getContext' ? ctx2d :
    k==='getBoundingClientRect' ? ()=>({width:1000,left:0}) : noop),
  set:(t,k,v)=>{t[k]=v;return true}});
global.document = {querySelector: el, addEventListener: noop};
global.devicePixelRatio = 1; global.addEventListener = noop;
global.requestAnimationFrame = noop; global.clearTimeout = noop; global.setTimeout = noop;
global.fetch = async () => ({json: async () => ({})});
const fs = require('fs');
const page = fs.readFileSync(process.argv[2], 'utf8').replace(/^boot\\(\\);$/m, '');
(0, eval)(page + '\\n' + fs.readFileSync(process.argv[3], 'utf8'));
"""

CHECKS = """
let fails = 0;
const ok = (c, name) => { console.log((c?'PASS ':'FAIL ')+name); if(!c) fails++; };
const marks = () => [[0,'preparing'],[100,'grasp_approach'],[500,'lift'],
                     [700,'cut_approach']];
const events = () => ({grasp_open: 100, grasp_close: 500, cut: null});
const reset = () => { S = {frames:1000, marks:marks(), events:events(), derived:[],
                           derived_events:{}, reviewed:false, excluded:false,
                           grip_l:[], grip_r:[], speed_l:[], speed_r:[]}; };

reset();
video.duration = 10; video.currentTime = 6.0;      // frame 600, inside lift

ok(at() === 600, 'time maps to frame');
ok(phaseAt(600) === 'lift', 'phase lookup at the playhead');
ok(nearest(600) === 2, 'nearest boundary is the lift start');
ok(nearest(0) === 1, 'frame 0 is never the nearest boundary');

setPhase(ORDER.indexOf('cut_approach'));           // legal: may start inside lift
ok(S.marks.some(m => m[0] === 600 && m[1] === 'cut_approach'), 'legal phase inserted');
ok(S.reviewed === true, 'editing marks the episode reviewed');

reset();
setPhase(ORDER.indexOf('preparing'));              // illegal: preparing after lift
ok(!S.marks.some(m => m[0] === 600), 'backwards phase refused');
ok(S.marks.length === 4, 'refusal left the marks alone');

reset();
const clamp = (i, want) => {                       // the drag handler's clamp
  const lo = S.marks[i-1][0] + 1;
  const hi = i + 1 < S.marks.length ? S.marks[i+1][0] - 1 : S.frames - 1;
  return Math.max(lo, Math.min(hi, want));
};
ok(clamp(2, 9999) === 699, 'drag clamps to the next boundary');
ok(clamp(2, -50) === 101, 'drag clamps to the previous boundary');
ok(clamp(3, 9999) === 999, 'the last boundary clamps to the final frame');

// events are instants and run one way too
reset();
setEvent(EVENTS.indexOf('cut'), 800);
ok(S.events.cut === 800, 'event set after the ones before it');
reset();
setEvent(EVENTS.indexOf('grasp_open'), 900);         // would overtake grasp_close at 500
ok(S.events.grasp_open === 100, 'event refused when it would overtake a later one');
reset();
setEvent(EVENTS.indexOf('grasp_open'), null);
ok(S.events.grasp_open === null, 'event can be cleared');

reset();
ok(pinAt(105, 1000) === 'grasp_open', 'pin found near its frame');
ok(pinAt(300, 1000) === null, 'no pin claimed far from any event');

// an event and its phase boundary are one thing
reset();
setEvent(EVENTS.indexOf('cut'), 800);
ok(S.marks.some(m => m[0] === 800 && m[1] === 'post_cut_retract'),
   'setting cut creates the boundary it is');
reset();
setEvent(EVENTS.indexOf('grasp_close'), 480);
ok(S.marks.find(m => m[1] === 'lift')[0] === 480, 'moving an event moves its boundary');
reset();
bindEvent('lift', 470);
ok(S.events.grasp_close === 470, 'moving a boundary moves its event');

// a missing event is what the gap walk looks for
list = [{episode:'a', reviewed:false, excluded:false, gaps:['cut'], frames:100},
        {episode:'b', reviewed:true,  excluded:false, gaps:['cut'], frames:100},
        {episode:'c', reviewed:false, excluded:true,  gaps:['cut'], frames:100},
        {episode:'d', reviewed:false, excluded:false, gaps:[],      frames:100}];
ok(list.filter(isGap).length === 1, 'only unreviewed, unexcluded gaps count');
ok(isGap(list[0]) && !isGap(list[1]) && !isGap(list[2]) && !isGap(list[3]),
   'reviewed, excluded and complete episodes are not gaps');
ok(tag(list[0]) === '!' && tag(list[1]) === '✓' && tag(list[2]) === '✗'
   && tag(list[3]) === '·', 'the list marks each state distinctly');
ok(optionText(list[0]).includes('missing cut'), 'the option says what is missing');
ok(!optionText(list[1]).includes('missing'), 'a reviewed episode is not nagged about');

reset();
toggleExcluded();
ok(S.excluded === true, 'exclude toggles on');
toggleExcluded();
ok(S.excluded === false, 'exclude toggles back off');

process.exit(fails);
"""


def page_script() -> str:
    return re.search(r"<script>(.*)</script>", label_ui.render_page(), re.S).group(1)


def test_every_phase_and_event_has_a_colour():
    assert set(label_ui.COLORS) == set(label_ui.ORDER)
    assert set(label_ui.EVENT_COLORS) == set(label_ui.EVENTS)


def test_page_substitutions_are_all_filled():
    assert not re.search(r"__[A-Z_]+__", label_ui.render_page())


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_page_editing_logic(tmp_path):
    (tmp_path / "page.js").write_text(page_script())
    (tmp_path / "harness.js").write_text(HARNESS)
    (tmp_path / "checks.js").write_text(CHECKS)

    done = subprocess.run(["node", str(tmp_path / "harness.js"),
                           str(tmp_path / "page.js"), str(tmp_path / "checks.js")],
                          capture_output=True, text=True)

    assert done.returncode == 0, done.stdout + done.stderr
