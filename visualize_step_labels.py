#!/usr/bin/env python3
"""Render step labels together with the raw SurgiTag signals.

The output combines the Blackmagic frame, a run-length phase bar, and raw
board-4/board-5 grip and insertion traces on their shared unix clock.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont


COLORS = {
    "idle": "#6b7280",
    "reposition": "#8b5cf6",
    "grasp_approach": "#3b82f6",
    "grasp_close": "#ef4444",
    "lift": "#f59e0b",
    "hold": "#10b981",
    "cut_approach": "#06b6d4",
    "cut_close": "#ec4899",
    "withdraw": "#64748b",
}


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--episode", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=30.0)
    return p.parse_args()


def load_row(path: Path, episode: str) -> dict:
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["episode"] == episode:
            return row
    raise ValueError(f"episode {episode} not found in {path}")


def load_signal(path: Path):
    with h5py.File(path) as f:
        t = np.asarray(f["timestamp"][:], dtype=np.float64)
        grip = np.asarray(f["grip"][:], dtype=np.float64)
        dist = np.asarray(f["dist"][:], dtype=np.float64)
        pos = np.asarray(f["rcm_position"][:], dtype=np.float64)
        quat = np.asarray(f["rcm_quat_rel"][:], dtype=np.float64)
    order = np.argsort(t)
    return t[order], grip[order], dist[order], pos[order], quat[order]


def load_force(path: Path):
    with h5py.File(path) as f:
        t = np.asarray(f["timestamp"][:], dtype=np.float64)
        force = np.asarray(f["forces"][:], dtype=np.float64)
    order = np.argsort(t)
    return t[order], force[order]


def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def line_points(t, values, t0, t1, box, lo, hi):
    x0, y0, x1, y1 = box
    keep = (t >= t0) & (t <= t1)
    tt, vv = t[keep], values[keep]
    if len(tt) < 2:
        return []
    x = x0 + (tt - t0) / (t1 - t0) * (x1 - x0)
    y = y1 - np.clip((vv - lo) / max(hi - lo, 1e-9), 0, 1) * (y1 - y0)
    return list(zip(x.astype(int), y.astype(int)))


def interp_rows(now, t, values):
    return np.array([np.interp(now, t, values[:, j]) for j in range(values.shape[1])])


def trajectory_points(values, axes, box, limits):
    x0, y0, x1, y1 = box
    ax, ay = axes
    (xmin, xmax), (ymin, ymax) = limits
    x = x0 + (values[:, ax] - xmin) / max(xmax - xmin, 1e-9) * (x1 - x0)
    y = y1 - (values[:, ay] - ymin) / max(ymax - ymin, 1e-9) * (y1 - y0)
    return list(zip(x.astype(int), y.astype(int)))


def main() -> int:
    a = args()
    row = load_row(a.labels, a.episode)
    video = a.root / "Blackmagic" / f"episode_hyperdeck_{a.episode}.mp4"
    left_h5 = a.root / "MCU/4_left_gripper" / f"episode_{a.episode}.h5"
    right_h5 = a.root / "MCU/5_right_cutter" / f"episode_{a.episode}.h5"
    for path in (video, left_h5, right_h5):
        if not path.exists():
            raise FileNotFoundError(path)

    force_h5 = a.root / "NI6009" / f"episode_{a.episode}.h5"
    lt, lg, ld, lp, lq = load_signal(left_h5)
    rt, rg, rd, rp, rq = load_signal(right_h5)
    ft, forces = load_force(force_h5)
    t0, t1 = row["steps"][0]["t0"], row["steps"][-1]["t1"]
    n = int(np.ceil((t1 - t0) * a.fps))
    video_h = int(a.height * 0.68)
    frame_bytes = a.width * video_h * 3
    a.out.parent.mkdir(parents=True, exist_ok=True)

    decode = subprocess.Popen([
        "ffmpeg", "-loglevel", "error", "-i", str(video), "-an",
        "-vf", f"fps={a.fps},scale={a.width}:{video_h}:force_original_aspect_ratio=decrease,"
               f"pad={a.width}:{video_h}:(ow-iw)/2:(oh-ih)/2:black",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], stdout=subprocess.PIPE)
    encode = subprocess.Popen([
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{a.width}x{a.height}", "-r", str(a.fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(a.out),
    ], stdin=subprocess.PIPE)

    title_f, phase_f, small_f = font(20, True), font(28, True), font(14)
    panel_y, bar_y = video_h, video_h + 48
    graph_top, graph_bottom = bar_y + 52, a.height - 18
    graph_h = (graph_bottom - graph_top) // 3
    graph_x0, graph_x1 = 72, int(a.width * 0.68)
    traj_x0, traj_x1 = graph_x1 + 32, a.width - 18

    lg_pts = line_points(lt, lg, t0, t1, (graph_x0, graph_top, graph_x1, graph_top + graph_h - 5), 0, 100)
    rg_pts = line_points(rt, rg, t0, t1, (graph_x0, graph_top, graph_x1, graph_top + graph_h - 5), 0, 100)
    dmin = float(min(ld.min(), rd.min()))
    dmax = float(max(ld.max(), rd.max()))
    ld_pts = line_points(lt, ld, t0, t1, (graph_x0, graph_top + graph_h, graph_x1, graph_top + 2 * graph_h - 5), dmin, dmax)
    rd_pts = line_points(rt, rd, t0, t1, (graph_x0, graph_top + graph_h, graph_x1, graph_top + 2 * graph_h - 5), dmin, dmax)
    force_norm = np.linalg.norm(forces[:, :3], axis=1)
    fmax = max(float(np.percentile(force_norm, 99)), 1e-6)
    force_pts = line_points(ft, force_norm, t0, t1, (graph_x0, graph_top + 2 * graph_h, graph_x1, graph_bottom), 0, fmax)
    allp = np.concatenate([lp, rp])
    limits = [(float(allp[:, k].min()), float(allp[:, k].max())) for k in range(3)]
    xy_box = (traj_x0, graph_top + 16, traj_x1, graph_top + graph_h + 10)
    xz_box = (traj_x0, graph_top + graph_h + 32, traj_x1, graph_bottom)
    lxy, rxy = trajectory_points(lp, (0, 1), xy_box, (limits[0], limits[1])), trajectory_points(rp, (0, 1), xy_box, (limits[0], limits[1]))
    lxz, rxz = trajectory_points(lp, (0, 2), xz_box, (limits[0], limits[2])), trajectory_points(rp, (0, 2), xz_box, (limits[0], limits[2]))

    try:
        for i in range(n):
            raw = decode.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                break
            image = Image.frombytes("RGB", (a.width, video_h), raw)
            canvas = Image.new("RGB", (a.width, a.height), "#0b0f14")
            canvas.paste(image, (0, 0))
            d = ImageDraw.Draw(canvas)
            now = t0 + i / a.fps
            step = next((s for s in row["steps"] if s["t0"] <= now <= s["t1"]), row["steps"][-1])
            color = COLORS[step["step"]]

            d.rounded_rectangle((18, 18, 430, 70), 10, fill="#0b0f14cc", outline=color, width=3)
            d.text((34, 28), f"PHASE  {step['step'].upper()}", font=phase_f, fill=color)
            d.text((a.width - 330, 24), f"260712 / {a.episode}", font=title_f, fill="white")
            frame_no = min(int(round((now - t0) * row["fps"])), row["frames"] - 1)
            d.text((a.width - 330, 52), f"frame {frame_no}/{row['frames']-1}  source {row['fps']:.3f} fps", font=small_f, fill="#d1d5db")
            d.text((20, 78), f"segment f[{step['f0']}, {step['f1']}]  t[{step['t0']:.3f}, {step['t1']:.3f}]", font=small_f, fill="white", stroke_width=2, stroke_fill="black")
            d.text((20, 98), f"boards left={row['boards']['left']} right={row['boards']['right']}", font=small_f, fill="white", stroke_width=2, stroke_fill="black")
            if step["step"] == "cut_close":
                d.text((24, video_h - 34), "CAUTION: sparse/suspect cut_close label", font=small_f, fill="#fecaca")

            d.text((20, panel_y + 12), "Phase timeline + raw signal points", font=title_f, fill="white")
            for s in row["steps"]:
                x0 = int((s["t0"] - t0) / (t1 - t0) * a.width)
                x1 = int((s["t1"] - t0) / (t1 - t0) * a.width)
                d.rectangle((x0, bar_y, max(x0 + 1, x1), bar_y + 28), fill=COLORS[s["step"]])
                d.line((x0, bar_y - 4, x0, bar_y + 32), fill="white", width=1)
            for event, label, event_color in ((row.get("grasp_event_t"), "G", "#fde047"), (row.get("cut_event_t"), "C", "#fb7185")):
                if event is not None:
                    ex = int((event - t0) / (t1 - t0) * a.width)
                    d.line((ex, bar_y - 13, ex, bar_y + 34), fill=event_color, width=3)
                    d.text((ex + 3, bar_y - 18), label, font=small_f, fill=event_color)
            cx = int((now - t0) / (t1 - t0) * a.width)
            d.line((cx, bar_y - 8, cx, graph_bottom), fill="white", width=2)
            d.ellipse((cx - 5, bar_y + 9, cx + 5, bar_y + 19), fill="white")

            d.text((8, graph_top), "grip", font=small_f, fill="#d1d5db")
            d.text((8, graph_top + graph_h), "dist", font=small_f, fill="#d1d5db")
            d.text((8, graph_top + 2 * graph_h), "force", font=small_f, fill="#d1d5db")
            d.line((graph_x0, graph_top + graph_h - 2, graph_x1, graph_top + graph_h - 2), fill="#374151", width=1)
            d.line((graph_x0, graph_top + 2 * graph_h - 2, graph_x1, graph_top + 2 * graph_h - 2), fill="#374151", width=1)
            if len(lg_pts) > 1: d.line(lg_pts, fill="#60a5fa", width=2)
            if len(rg_pts) > 1: d.line(rg_pts, fill="#f472b6", width=2)
            if len(ld_pts) > 1: d.line(ld_pts, fill="#60a5fa", width=2)
            if len(rd_pts) > 1: d.line(rd_pts, fill="#f472b6", width=2)
            if len(force_pts) > 1: d.line(force_pts, fill="#facc15", width=2)
            lgv, rgv = np.interp(now, lt, lg), np.interp(now, rt, rg)
            ldv, rdv = np.interp(now, lt, ld), np.interp(now, rt, rd)
            for value, lo, hi, top, bottom, c in (
                (lgv, 0, 100, graph_top, graph_top + graph_h - 5, "#60a5fa"),
                (rgv, 0, 100, graph_top, graph_top + graph_h - 5, "#f472b6"),
                (ldv, dmin, dmax, graph_top + graph_h, graph_top + 2 * graph_h - 5, "#60a5fa"),
                (rdv, dmin, dmax, graph_top + graph_h, graph_top + 2 * graph_h - 5, "#f472b6"),
            ):
                yy = int(bottom - (value - lo) / max(hi - lo, 1e-9) * (bottom - top))
                d.ellipse((cx - 5, yy - 5, cx + 5, yy + 5), fill=c, outline="white")
            fv = interp_rows(now, ft, forces)
            lpv, rpv = interp_rows(now, lt, lp), interp_rows(now, rt, rp)
            lqv, rqv = interp_rows(now, lt, lq), interp_rows(now, rt, rq)
            fn = float(np.linalg.norm(fv[:3]))
            fy = int(graph_bottom - min(fn / fmax, 1) * (graph_bottom - (graph_top + 2 * graph_h)))
            d.ellipse((cx - 5, fy - 5, cx + 5, fy + 5), fill="#facc15", outline="white")
            d.text((graph_x0 + 4, graph_top + 2 * graph_h), f"|Fxyz| {fn:.2f}  F={np.array2string(fv, precision=1)}", font=small_f, fill="#facc15")
            d.text((traj_x0, graph_top), "RCM trajectory XY", font=small_f, fill="white")
            d.text((traj_x0, graph_top + graph_h + 16), "RCM trajectory XZ", font=small_f, fill="white")
            for pts, c in ((lxy, "#60a5fa"), (rxy, "#f472b6"), (lxz, "#60a5fa"), (rxz, "#f472b6")):
                if len(pts) > 1: d.line(pts, fill=c, width=2)
            for pos, axes, box, c in ((lpv, (0,1), xy_box, "#60a5fa"), (rpv, (0,1), xy_box, "#f472b6"), (lpv, (0,2), xz_box, "#60a5fa"), (rpv, (0,2), xz_box, "#f472b6")):
                pts = trajectory_points(pos[None], axes, box, (limits[axes[0]], limits[axes[1]]))
                px, py = pts[0]; d.ellipse((px-6, py-6, px+6, py+6), fill=c, outline="white", width=2)
            d.text((450, panel_y + 14), f"L xyz={np.array2string(lpv, precision=1)} q={np.array2string(lqv, precision=2)}", font=small_f, fill="#60a5fa")
            d.text((450, panel_y + 31), f"R xyz={np.array2string(rpv, precision=1)} q={np.array2string(rqv, precision=2)}", font=small_f, fill="#f472b6")
            encode.stdin.write(canvas.tobytes())
    finally:
        if encode.stdin:
            encode.stdin.close()
        decode.wait()
        result = encode.wait()
    if result:
        raise RuntimeError(f"ffmpeg encoder exited with {result}")
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
