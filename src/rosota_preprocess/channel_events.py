"""Find the reviewed events in the instrument channels.

What each event is, measured on the 55 reviewed episodes of session 260712:

    grasp_open    the left jaw begins to open.  Slope at the marked frame:
                  median +25.9 units/s, but p10 -1.4 -- the reviewer marks the
                  START of the rise, where the signal has not moved yet, so a
                  detector that triggers ON the slope lands late and has to walk
                  back to the foot of the rise.
    grasp_close   it begins to close from its open peak.  Median -76.0 units/s,
                  p10 -134, p90 -28.  The clearest event in the data.
    cut           the cutter is at its DEEPEST ADVANCE.  Not a jaw event at all:
                  at the marked frame the right jaw's own slope is -0.70/s
                  against +1.45/s three seconds earlier, which is why a detector
                  built on the cutter's grip channel finds 4 of 33.  The right
                  rod's insertion, on the other hand, is moving at 1.88 mm/s
                  there and at exactly 0.00 three seconds before.

The consequence is that ``cut`` is an extremum, not a threshold crossing, and
extrema do not need thresholds: the argmax of the right rod's insertion after
the grasp closes lands within 1 s of the reviewer on 31 of 31 episodes.
"""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np

LEFT_BOARD = "4_left_gripper"
RIGHT_BOARD = "5_right_cutter"


@dataclasses.dataclass(frozen=True)
class Channels:
    t: np.ndarray
    grip: np.ndarray
    dist: np.ndarray

    @property
    def dt(self) -> float:
        return float(np.median(np.diff(self.t))) if len(self.t) > 1 else 1 / 60.0

    def smooth(self, x: np.ndarray, win_s: float) -> np.ndarray:
        if win_s <= 0:
            return x
        n = max(1, int(round(win_s / self.dt)))
        if n <= 1:
            return x
        pad = n // 2
        padded = np.concatenate([np.full(pad, x[0]), x, np.full(n - 1 - pad, x[-1])])
        return np.convolve(padded, np.ones(n) / n, mode="valid")

    def rate(self, x: np.ndarray) -> np.ndarray:
        return np.gradient(x) / max(self.dt, 1e-9)


def load_channels(root, episode: str, board: str) -> Channels | None:
    import h5py

    path = pathlib.Path(root) / board / f"episode_{episode}.h5"
    if not path.is_file():
        return None
    with h5py.File(path, "r") as h:
        return Channels(t=h["timestamp"][:].astype(float),
                        grip=h["grip"][:].astype(float),
                        dist=h["dist"][:].astype(float))


@dataclasses.dataclass(frozen=True)
class Params:
    """Everything the detector is free to choose, in one object.

    Defaults are the values fitted on the reviewed episodes; see
    scripts/fit_channel_events.py, which searches them and scores the result on
    episodes it never saw.
    """

    smooth_s: float = 0.25
    open_amplitude: float = 12.0     # a real grasp opens the jaw by at least this
    open_rate: float = 20.0          # units/s that count as opening
    close_rate: float = 25.0         # units/s that count as closing
    hold_s: float = 0.15             # a rate has to persist this long to count
    cut_advance_mm: float = 0.5      # the rod is advancing at all
    cut_bias_s: float = 0.0          # systematic offset of the argmax, subtracted
    approach_rate_mm_s: float = 0.5
    approach_hold_s: float = 0.4


@dataclasses.dataclass(frozen=True)
class Detected:
    grasp_open: float | None = None
    grasp_close: float | None = None
    cut: float | None = None
    cut_approach: float | None = None

    def as_dict(self) -> dict[str, float | None]:
        return dataclasses.asdict(self)


def _sustained(flag: np.ndarray, n: int) -> np.ndarray:
    """True where ``flag`` has been true for n samples ending here."""
    if n <= 1:
        return flag
    c = np.convolve(flag.astype(np.int32), np.ones(n, dtype=np.int32), mode="full")[:len(flag)]
    return c >= n


def detect(left: Channels, right: Channels | None, p: Params = Params()) -> Detected:
    """The three reviewed events, and the one boundary that is not an event."""
    g = left.smooth(left.grip, p.smooth_s)
    v = left.rate(g)
    n_hold = max(1, int(round(p.hold_s / left.dt)))

    opening = _sustained(v >= p.open_rate, n_hold)
    if not opening.any():
        return Detected()

    # The peak of the excursion the opening leads to, then the close after it.
    i_open_seen = int(np.flatnonzero(opening)[0])
    i_peak = i_open_seen + int(np.argmax(g[i_open_seen:]))
    if g[i_peak] - g[:i_open_seen + 1].min() < p.open_amplitude:
        return Detected()

    # The reviewer marks the foot of the rise, not the point where it is
    # steepest, so walk back to where the jaw was still still.
    i_open = i_open_seen
    while i_open > 0 and v[i_open - 1] > 0.2 * p.open_rate:
        i_open -= 1

    closing = _sustained(v <= -p.close_rate, n_hold)
    after = np.flatnonzero(closing[i_peak:])
    i_close = None
    if len(after):
        i_close = i_peak + int(after[0])
        while i_close > i_peak and v[i_close - 1] < -0.2 * p.close_rate:
            i_close -= 1

    t_open = float(left.t[i_open])
    t_close = None if i_close is None else float(left.t[i_close])

    cut = cut_approach = None
    if right is not None and t_close is not None:
        d = right.smooth(right.dist, p.smooth_s)
        m = right.t >= t_close
        if m.any() and np.ptp(d[m]) > 0:
            idx = np.flatnonzero(m)
            i_max = idx[int(np.argmax(d[m]))]
            cut = float(right.t[i_max]) - p.cut_bias_s

            # cut_approach: walk back from the deepest point to where that
            # advance began. It is the one boundary the reviewer places without
            # an event under it, and it is the weakest part of this detector.
            vr = right.rate(d)
            n_app = max(1, int(round(p.approach_hold_s / right.dt)))
            i = i_max
            lo = int(idx[0])
            while i - n_app > lo and np.mean(vr[i - n_app:i] >= p.approach_rate_mm_s) >= 0.5:
                i -= 1
            cut_approach = float(right.t[i])

    return Detected(grasp_open=t_open, grasp_close=t_close, cut=cut, cut_approach=cut_approach)
