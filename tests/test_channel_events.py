"""The detector, on signals whose answer is known by construction.

These do not touch /home/rosota/MCU. Agreement with the reviewed labels is a
separate question, measured by scripts/fit_channel_events.py against episodes
the fit never saw; what is pinned here is that the detector finds what it claims
to find and declines when there is nothing to find.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from rosota_preprocess.channel_events import Channels, Params, detect  # noqa: E402
from rosota_preprocess.manual_labels import Reviewed, load_reviewed, split  # noqa: E402

HZ = 60.0


def channels(grip=None, dist=None, n=600):
    t = np.arange(n) / HZ + 1_700_000_000.0
    g = np.full(n, 20.0) if grip is None else grip
    d = np.full(n, 100.0) if dist is None else dist
    return Channels(t=t, grip=np.asarray(g, float), dist=np.asarray(d, float))


def ramp(n, start, stop, lo, hi, base):
    x = np.full(n, base, float)
    x[start:stop] = np.linspace(lo, hi, stop - start)
    x[stop:] = hi
    return x


class TestGrasp:
    def test_it_finds_an_open_and_the_close_that_follows(self):
        n = 600
        g = np.full(n, 10.0)
        g[120:150] = np.linspace(10, 80, 30)      # opens at t=2.0 s
        g[150:300] = 80.0
        g[300:330] = np.linspace(80, 5, 30)       # closes at t=5.0 s
        g[330:] = 5.0
        d = detect(channels(grip=g), None, Params())
        t0 = channels().t[0]
        assert d.grasp_open is not None and d.grasp_close is not None
        assert abs((d.grasp_open - t0) - 2.0) < 0.25
        assert abs((d.grasp_close - t0) - 5.0) < 0.25

    def test_a_jaw_that_never_opens_produces_nothing(self):
        assert detect(channels(), None, Params()).grasp_open is None

    def test_a_twitch_too_small_to_be_a_grasp_is_ignored(self):
        n = 600
        g = np.full(n, 10.0)
        g[120:126] = np.linspace(10, 14, 6)       # 4 units, under the amplitude floor
        g[126:] = 14.0
        assert detect(channels(grip=g), None, Params(open_amplitude=12.0)).grasp_open is None


class TestCut:
    def _grasped(self):
        n = 900
        g = np.full(n, 10.0)
        g[60:90] = np.linspace(10, 80, 30)
        g[90:200] = 80.0
        g[200:230] = np.linspace(80, 5, 30)
        g[230:] = 5.0
        return g

    def test_the_cut_is_the_deepest_advance_not_a_jaw_event(self):
        n = 900
        d = np.full(n, 100.0)
        d[400:600] = np.linspace(100, 130, 200)   # advances, deepest at t=10.0 s
        d[600:] = np.linspace(130, 110, n - 600)
        got = detect(channels(grip=self._grasped(), n=n),
                     channels(dist=d, n=n), Params())
        t0 = channels(n=n).t[0]
        assert got.cut is not None
        assert abs((got.cut - t0) - 600 / HZ) < 0.2

    def test_without_a_close_there_is_no_cut_to_look_for(self):
        n = 900
        d = np.full(n, 100.0)
        d[400:600] = np.linspace(100, 130, 200)
        got = detect(channels(n=n), channels(dist=d, n=n), Params())
        assert got.cut is None

    def test_the_bias_is_subtracted(self):
        n = 900
        d = np.full(n, 100.0)
        d[400:600] = np.linspace(100, 130, 200)
        d[600:] = np.linspace(130, 110, n - 600)
        a = detect(channels(grip=self._grasped(), n=n), channels(dist=d, n=n), Params(cut_bias_s=0.0))
        b = detect(channels(grip=self._grasped(), n=n), channels(dist=d, n=n), Params(cut_bias_s=0.3))
        assert a.cut - b.cut == pytest.approx(0.3, abs=1e-6)


class TestManualClock:
    def _fixture(self, tmp_path, t0=1_700_000_000.0, fps=60.0):
        manual = [{"episode": "e1", "reviewed": True, "excluded": False, "frames": 600,
                   "note": "", "events": {"grasp_open": 60, "grasp_close": 300, "cut": 540},
                   "marks": [[0, "preparing"], [60, "grasp_approach"], [300, "lift"],
                             [420, "cut_approach"], [540, "post_cut_retract"]]},
                  {"episode": "e2", "reviewed": False, "excluded": False, "frames": 10,
                   "note": "", "events": {}, "marks": []}]
        steps = [{"episode": "e1", "fps": fps, "steps": [{"f0": 0, "f1": 600, "t0": t0,
                                                          "t1": t0 + 10, "step": "reposition"}]}]
        m = tmp_path / "manual.json"; m.write_text(json.dumps(manual))
        s = tmp_path / "steps.jsonl"; s.write_text("\n".join(json.dumps(r) for r in steps))
        return m, s

    def test_unreviewed_episodes_are_not_returned(self, tmp_path):
        rows = load_reviewed(*self._fixture(tmp_path))
        assert [r.episode for r in rows] == ["e1"]

    def test_a_frame_becomes_the_instant_the_video_showed_it(self, tmp_path):
        r = load_reviewed(*self._fixture(tmp_path))[0]
        assert r.event_time("grasp_close") == pytest.approx(1_700_000_000.0 + 300 / 60.0)
        assert r.mark_time("cut_approach") == pytest.approx(1_700_000_000.0 + 420 / 60.0)

    def test_an_episode_with_no_video_clock_is_dropped_not_guessed(self, tmp_path):
        m, s = self._fixture(tmp_path)
        s.write_text("")                                   # no step rows at all
        assert load_reviewed(m, s) == []


class TestSplit:
    def _rows(self, n):
        return [Reviewed(episode=f"ep{i:03d}", frames=10, fps=60.0, t0=0.0,
                         events={}, marks=[], excluded=False) for i in range(n)]

    def test_the_same_episode_always_lands_on_the_same_side(self):
        a_fit, a_test = split(self._rows(60))
        b_fit, b_test = split(self._rows(120))            # more reviews arrive
        moved = {r.episode for r in a_test} & {r.episode for r in b_fit}
        assert not moved, f"{len(moved)} scored episodes moved into fitting"

    def test_both_sides_are_populated(self):
        fit, test = split(self._rows(60), holdout=0.4)
        assert len(fit) > 5 and len(test) > 5
