#!/usr/bin/env python3
"""Find on-court deaths: predicted tracks that vanish while on the court.

An "on-court death" is reported when all of these hold:

  * the track is observed for at least --min-track-seconds (default 1 s),
  * the track is last seen on the court, at least --court-margin metres
    (default 1.0) INSIDE the court lines, and
  * it is then missing for longer than --min-gap-seconds (default 0.07 s).

The margin runs inwards from the lines: the 1 m strip along the inside of the
boundary, and everything outside the lines, does not count.

Both durations are converted to frames with the clip's frame rate: --fps, or
else the `--fps N` recorded in the eval's inputs.json next to the preds dir.

Two kinds of disappearance are reported:

  gap    the same track id comes back after the missing stretch
  ended  the track id never comes back and the clip runs on for longer than
         --min-gap-seconds (disable with --no-trailing)

An "on-court birth" is reported when a track at least --min-track-seconds long
is first seen at least --court-margin metres inside the court lines, and at
least --min-birth-seconds (default 1 s) after the start of the clip. Only a
track id's first appearance counts; coming back after a gap is not a birth.

The script also reports the graded joint jerk ("jitter") of the clip,
`joint_jerk_body_p95_30hz(m/s^3)`, copied from RTMocap2-eval-pipeline
(src/utils/eval/metrics/self_consistency.py): the 95th percentile of body-joint
jerk on a 30 Hz grid, pooled over every track whose median position is at least
--court-margin metres inside the court lines (the same inward margin as above). See `joint_jerk`.

Input is an RTMocap2 npz export: <preds>/keypoints3d/NNNNNN.npz, each with
`keypoints3d` (N, J, 4 = x, y, z, conf) and `ids` (N,), plus an optional
<preds>/world_frame.json. Pass either the preds directory or an eval30 slice
name, which resolves to <--eval-root>/<slice>/preds.

    python find_court_track_drops.py 2026-07-11-003_170538_s46-48
    python find_court_track_drops.py /path/to/preds --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

COURTS = {"nba": (28.6512, 15.24), "ballmatics": (28.35, 14.56), "fiba": (28.0, 15.0), "ncaa": (28.6512, 15.24)}
DEFAULT_EVAL_ROOT = "/home/coder/eval30/all"


def resolve_preds(arg: str, eval_root: str) -> str:
    """A preds dir, a dir holding one, or a slice name under *eval_root*."""
    for cand in (arg, os.path.join(arg, "preds"), os.path.join(eval_root, arg, "preds")):
        if os.path.isdir(os.path.join(cand, "keypoints3d")):
            return cand
    sys.exit(f"no keypoints3d/ found for {arg!r} (also tried {eval_root}/{arg}/preds)")


def world_frame_of(preds: str, override: str | None) -> str:
    if override:
        return override
    path = os.path.join(preds, "world_frame.json")
    if os.path.exists(path):
        with open(path) as f:
            return str(json.load(f).get("world_frame", "")).lower()
    sys.exit(f"{path} missing: pass --world-frame corner_yup|center_zup")


def fps_of(preds: str, override: float | None) -> float:
    """--fps, else the `--fps N` in the eval command recorded beside the preds dir."""
    if override:
        return override
    path = os.path.join(os.path.dirname(os.path.abspath(preds)), "inputs.json")
    if os.path.exists(path):
        with open(path) as f:
            m = re.search(r"--fps[ =]([0-9.]+)", str(json.load(f).get("cmd", "")))
        if m:
            return float(m.group(1))
    sys.exit(f"frame rate unknown (no --fps in {path}): pass --fps")


def floor_xy(pts: np.ndarray, frame: str, length: float, width: float) -> np.ndarray:
    """(…, 3) world points -> (…, 2) court-centred (along length, along width)."""
    if frame == "corner_yup":      # origin at a court corner, +Y up
        return np.stack([pts[..., 0] - length / 2, pts[..., 2] - width / 2], -1)
    if frame in ("center_zup", "center_court_zup"):   # origin at centre court, +Z up
        return pts[..., :2]
    sys.exit(f"unsupported world frame {frame!r}")


def load_tracks(preds: str, frame: str, length: float, width: float):
    """-> (sorted frame numbers, {track id: (frames array, (n, 2) floor positions)},
    {track id: (file-index array, (n, J, 4) keypoints)})."""
    kdir = os.path.join(preds, "keypoints3d")
    files = sorted(f for f in os.listdir(kdir) if f.endswith(".npz"))
    if not files:
        sys.exit(f"no npz files in {kdir}")
    frames, per = [], defaultdict(lambda: ([], [], [], []))
    for fi, fn in enumerate(files):
        fr = int(os.path.splitext(fn)[0])
        frames.append(fr)
        with np.load(os.path.join(kdir, fn)) as d:
            kp, ids = d["keypoints3d"], d["ids"]
        if len(ids) == 0:
            continue
        valid = (kp[..., 3] > 0) & np.isfinite(kp[..., :3]).all(-1)
        xyz = np.where(valid[..., None], kp[..., :3], np.nan)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            pos = floor_xy(np.nanmedian(xyz, axis=1), frame, length, width)
        for tid, p, ok, k in zip(ids.tolist(), pos, valid.any(1), kp):
            if ok:                     # a row with no usable joint is not an observation
                per[tid][0].append(fr)
                per[tid][1].append(p)
                per[tid][2].append(fi)
                per[tid][3].append(k)
    return (frames, {t: (np.array(v[0]), np.array(v[1])) for t, v in per.items()},
            {t: (np.array(v[2]), np.stack(v[3])) for t, v in per.items()})


def inside(p, half_l: float, half_w: float, margin: float) -> bool:
    return bool(abs(p[0]) <= half_l + margin and abs(p[1]) <= half_w + margin)


def line_dist(p, half_l: float, half_w: float) -> float:
    """Signed distance to the boundary lines: negative inside, positive outside."""
    dx, dy = abs(p[0]) - half_l, abs(p[1]) - half_w
    if dx <= 0 and dy <= 0:
        return float(max(dx, dy))
    return float(np.hypot(max(dx, 0), max(dy, 0)))


def find_drops(frames, tracks, length, width, min_track, min_gap, margin, trailing, fps):
    half_l, half_w = length / 2, width / 2
    clip_end = frames[-1]
    drops, stats = [], {"tracks": len(tracks), "long": 0}
    for tid, (fr, pos) in sorted(tracks.items()):
        if len(fr) < min_track:           # must be AT LEAST the minimum
            continue
        stats["long"] += 1
        # (index of last frame before the hole, first frame after it or None)
        holes = [(i, int(fr[i + 1])) for i in np.flatnonzero(np.diff(fr) - 1 > min_gap)]
        if trailing and clip_end - fr[-1] > min_gap:
            holes.append((len(fr) - 1, None))
        for i, back in holes:
            last, p = int(fr[i]), pos[i]
            if not inside(p, half_l, half_w, -margin):    # at least `margin` inside the lines
                continue
            missing = (back - last - 1) if back is not None else int(clip_end - last)
            rec = {
                "track_id": int(tid),
                "kind": "gap" if back is not None else "ended",
                "last_seen_frame": last,
                "reappears_frame": back,
                "missing_frames": int(missing),
                "missing_seconds": round(missing / fps, 2),
                "track_frames": int(len(fr)),
                "last_xy_centred_m": [round(float(v), 2) for v in p],
                "last_dist_to_lines_m": round(line_dist(p, half_l, half_w), 2),
                }
            if back is not None:
                q = pos[i + 1]
                rec["reappears_xy_centred_m"] = [round(float(v), 2) for v in q]
                rec["jump_m"] = round(float(np.linalg.norm(q - p)), 2)
            drops.append(rec)
    drops.sort(key=lambda r: (r["last_seen_frame"], r["track_id"]))
    return drops, stats


def find_births(frames, tracks, length, width, min_track, min_delay, margin, fps):
    """On-court births: qualifying tracks first seen >= *min_delay* frames into the clip."""
    half_l, half_w = length / 2, width / 2
    births = []
    for tid, (fr, pos) in sorted(tracks.items()):
        if len(fr) < min_track:
            continue
        delay, p = int(fr[0] - frames[0]), pos[0]
        if delay < min_delay or not inside(p, half_l, half_w, -margin):
            continue
        births.append({
            "track_id": int(tid),
            "first_seen_frame": int(fr[0]),
            "seconds_into_clip": round(delay / fps, 2),
            "track_frames": int(len(fr)),
            "first_xy_centred_m": [round(float(v), 2) for v in p],
            "first_dist_to_lines_m": round(line_dist(p, half_l, half_w), 2),
        })
    births.sort(key=lambda r: (r["first_seen_frame"], r["track_id"]))
    return births


# --- Joint jerk, copied from RTMocap2-eval-pipeline ---------------------------
# src/utils/eval/metrics/self_consistency.py: the constants, body_jerk_30hz
# (verbatim) and the flicker / suspected-switch gating of SelfConsistency.update.

TORSO_JOINTS = [5, 6, 11, 12]
BODY_LIMB_PAIRS = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]
ANKLE_JOINTS = [15, 16]
HEAD_JOINT = 0
# Graded joint jerk: COCO-17 body + the 6 COCO-WholeBody foot joints (17-22),
# third-differenced on a fixed 30 Hz grid.
JERK_BODY_JOINTS = list(range(23))
JERK_RATE_HZ = 30.0
# Any joint that moves more than this between consecutive frames is flicker.
FLICKER_DISP_THRESH_M = 0.25


def body_jerk_30hz(kpts, joint_present, valid_mask, bad_trans, fps):
    """Jerk magnitudes (m/s^3) of the JERK_BODY_JOINTS, resampled to 30 Hz.

    With stride ``s = fps / 30`` source frames, every source frame ``t`` starts
    one sample: ``|x(t+3s) - 3x(t+2s) + 3x(t+s) - x(t)| * 30**3``. At an integer
    multiple (30, 60, 120 Hz) ``x`` is read straight off frames ``t, t+k, t+2k,
    t+3k`` -- plain decimation, pooled over all k phases. Otherwise ``x`` is
    linearly interpolated between the two bracketing frames. A sample counts
    only when its joint is present and its frame valid on every source frame
    of the window ``[t, t + ceil(3s)]`` and no flagged identity transition
    falls inside it. Returns the finite samples as a flat array.
    """
    joints = [j for j in JERK_BODY_JOINTS if j < kpts.shape[1]]
    s = fps / JERK_RATE_HZ
    L = int(np.ceil(3 * s - 1e-9))          # window covers frames t..t+L
    n = len(kpts) - L
    if n <= 0 or not joints:
        return np.empty(0)
    pts = kpts[:, joints]                    # (span, B, 3)
    t = np.arange(n)

    def at(m):
        p = t + m * s
        i0 = np.floor(p + 1e-9).astype(int)
        w = p - i0
        exact = w < 1e-9
        i1 = np.where(exact, i0, i0 + 1)
        w = np.where(exact, 0.0, w)[:, None, None]
        return (1 - w) * pts[i0] + w * pts[i1]

    jerk = np.linalg.norm(at(3) - 3 * at(2) + 3 * at(1) - at(0), axis=2) * JERK_RATE_HZ ** 3
    bad = ~(valid_mask[:, None] & joint_present[:, joints])
    cbad = np.concatenate([np.zeros((1, len(joints)), dtype=int), np.cumsum(bad, axis=0)])
    ctrans = np.concatenate([[0], np.cumsum(bad_trans)])
    ok = ((cbad[t + L + 1] - cbad[t]) == 0) & ((ctrans[t + L] - ctrans[t]) == 0)[:, None]
    jerk = jerk[ok]
    return jerk[np.isfinite(jerk)]


def bad_transitions(kpts, joint_present, valid_mask):
    """Frame transitions the pipeline keeps out of the jerk: flicker (any joint
    moving > 0.25 m in one frame) and suspected identity switches (torso
    centroid jump > 2 m, height change > 20 %, or a body limb length change
    > 30 %). ``kpts`` must already be NaN where a joint is absent."""
    if len(valid_mask) < 2:
        return np.zeros(0, dtype=bool)
    consecutive = valid_mask[:-1] & valid_mask[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        centroid = np.mean(kpts[:, TORSO_JOINTS, :], axis=1)
        centroid[~valid_mask] = np.nan
        centroid_disp = np.linalg.norm(np.diff(centroid, axis=0), axis=1)
        centroid_disp[~consecutive] = np.nan
        hits = np.isfinite(centroid_disp) & (centroid_disp > 2.0)

        height = np.linalg.norm(kpts[:, HEAD_JOINT, :] - np.mean(kpts[:, ANKLE_JOINTS, :], axis=1), axis=1)
        height[~valid_mask] = np.nan
        height_change = np.abs(np.diff(height))
        height_change[~consecutive] = np.nan
        ratio = height_change / height[:-1]
        hits |= np.isfinite(ratio) & (ratio > 0.2)

        for j1, j2 in BODY_LIMB_PAIRS:
            ll = np.linalg.norm(kpts[:, j1] - kpts[:, j2], axis=1)
            ll[~valid_mask] = np.nan
            ll_change = np.abs(np.diff(ll))
            ll_change[~consecutive] = np.nan
            ratio = ll_change / ll[:-1]
            hits |= np.isfinite(ratio) & (ratio > 0.3)

        disp = np.linalg.norm(np.diff(kpts, axis=0), axis=2)     # (span-1, J)
    jc = joint_present[:-1] & joint_present[1:]                  # present in both
    flicker = consecutive & jc.any(axis=1) & (jc & (disp > FLICKER_DISP_THRESH_M)).any(axis=1)
    return flicker | hits


def joint_jerk(keypoints, fps, track_ids=None):
    """The pipeline's graded jitter number for a set of tracks.

    ``keypoints`` is ``{track id: (file-index array, (n, J, 4) x, y, z, conf)}``
    from :func:`load_tracks`; ``track_ids`` limits which tracks are pooled.
    Returns ``joint_jerk_body_mean_30hz`` / ``joint_jerk_body_p95_30hz`` (m/s^3)
    over the samples pooled across those tracks (so a long track weighs more),
    plus the same two numbers per track.
    """
    pooled, per_track = [], {}
    for tid in sorted(keypoints if track_ids is None else track_ids):
        idx, kp = keypoints[tid]
        span = int(idx[-1] - idx[0]) + 1
        rows = idx - idx[0]
        present = np.zeros((span, kp.shape[1]), dtype=bool)   # dense over the track's span,
        xyz = np.full((span, kp.shape[1], 3), np.nan)         # absent frames stay invalid
        present[rows] = kp[..., 3] > 0                        # the npz loader's rule: conf > 0
        xyz[rows] = kp[..., :3]
        xyz = np.where(present[:, :, None], xyz, np.nan)
        valid = present.any(axis=1)
        samples = body_jerk_30hz(xyz, present, valid, bad_transitions(xyz, present, valid), fps)
        if samples.size:
            pooled.append(samples.astype(np.float32))
            per_track[int(tid)] = {"mean": round(float(samples.mean()), 2),
                                   "p95": round(float(np.percentile(samples, 95)), 2),
                                   "n_samples": int(samples.size)}
    if not pooled:
        return {"mean": float("nan"), "p95": float("nan"), "n_samples": 0, "n_tracks": 0, "per_track": {}}
    allv = np.concatenate(pooled)
    return {"mean": float(allv.mean()), "p95": float(np.percentile(allv, 95)),
            "n_samples": int(allv.size), "n_tracks": len(per_track), "per_track": per_track}


def fp_guard(frames, tracks, keypoints, length, width, margin, min_track, dup_dist):
    """Prediction-only false-positive counts (no ground truth):

      median_on_court   median over frames of tracks at least *margin* m inside the lines
      duplicate_frames  frames where two tracks' shoulders and hips are on average
                        closer than *dup_dist* m (duplicate_pair_frames counts each such pair)
      short_tracks      tracks observed for fewer than *min_track* frames whose median
                        position is at least *margin* m inside the lines
    """
    half_l, half_w = length / 2, width / 2
    idx = {f: i for i, f in enumerate(frames)}
    count = np.zeros(len(frames), int)
    for fr, pos in tracks.values():
        ok = (np.abs(pos[:, 0]) <= half_l - margin) & (np.abs(pos[:, 1]) <= half_w - margin)
        np.add.at(count, [idx[f] for f in fr[ok]], 1)
    torso = [5, 6, 11, 12]                       # shoulders and hips (COCO-WholeBody order)
    per_file = defaultdict(list)
    for fi_arr, kp in keypoints.values():
        if kp.shape[1] <= max(torso):
            continue
        for fi, k in zip(fi_arr.tolist(), kp[:, torso]):
            per_file[fi].append(k)
    dup_frames = dup_pairs = 0
    for rows in per_file.values():
        if len(rows) < 2:
            continue
        k = np.stack(rows)                        # (n, 4, 4)
        ok = (k[..., 3] > 0) & np.isfinite(k[..., :3]).all(-1)
        d = np.linalg.norm(k[:, None, :, :3] - k[None, :, :, :3], axis=-1)   # (n, n, 4)
        both = ok[:, None] & ok[None]
        n = both.sum(-1)
        with np.errstate(all="ignore"):
            mean = np.where(n >= 2, np.where(both, d, 0).sum(-1) / np.maximum(n, 1), np.inf)
        close = np.triu(mean < dup_dist, 1)
        if close.any():
            dup_frames += 1
            dup_pairs += int(close.sum())
    short = sum(1 for fr, pos in tracks.values()
                if len(fr) < min_track and inside(np.median(pos, axis=0), half_l, half_w, -margin))
    return {"median_on_court_tracks_per_frame": float(np.median(count)),
            "mean_on_court_tracks_per_frame": float(count.mean()),
            "duplicate_frames": dup_frames, "duplicate_pair_frames": dup_pairs,
            "duplicate_dist_m": dup_dist, "short_on_court_tracks": short}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", help="preds dir (holding keypoints3d/) or an eval30 slice name")
    ap.add_argument("--eval-root", default=DEFAULT_EVAL_ROOT)
    ap.add_argument("--fps", type=float, help="clip frame rate (default: read from the eval's inputs.json)")
    ap.add_argument("--min-track-seconds", type=float, default=1.0, help="track must be observed for AT LEAST this long")
    ap.add_argument("--min-gap-seconds", type=float, default=0.07, help="missing for LONGER than this")
    ap.add_argument("--court-margin", type=float, default=1.0,
                    help="metres INSIDE the court lines a death or birth must be to count")
    ap.add_argument("--min-birth-seconds", type=float, default=1.0,
                    help="a birth is a first appearance AT LEAST this long after the clip starts")
    ap.add_argument("--court", choices=sorted(COURTS), default="nba")
    ap.add_argument("--world-frame", choices=["corner_yup", "center_zup"], help="override preds/world_frame.json")
    ap.add_argument("--no-trailing", action="store_true", help="only count gaps where the same id comes back")
    ap.add_argument("--dup-dist", type=float, default=0.15,
                    help="two tracks whose shoulders and hips are on average closer than this (m) are a duplicate")
    ap.add_argument("--json", help="write the full result here")
    a = ap.parse_args()

    preds = resolve_preds(a.preds, a.eval_root)
    frame = world_frame_of(preds, a.world_frame)
    length, width = COURTS[a.court]
    fps = fps_of(preds, a.fps)
    min_track, min_gap = a.min_track_seconds * fps, a.min_gap_seconds * fps
    frames, tracks, keypoints = load_tracks(preds, frame, length, width)
    drops, stats = find_drops(frames, tracks, length, width, min_track,
                              min_gap, a.court_margin, not a.no_trailing, fps)
    births = find_births(frames, tracks, length, width, min_track, a.min_birth_seconds * fps,
                         a.court_margin, fps)
    on_court = [t for t, (_, pos) in tracks.items()
                if inside(np.median(pos, axis=0), length / 2, width / 2, -a.court_margin)]
    jerk = joint_jerk(keypoints, fps, on_court)
    jerk_all = joint_jerk(keypoints, fps)
    guard = fp_guard(frames, tracks, keypoints, length, width, a.court_margin, min_track, a.dup_dist)
    missing_files = (frames[-1] - frames[0] + 1) - len(frames)
    print(f"preds        : {preds}")
    print(f"world frame  : {frame}   court: {a.court} {length} x {width} m, counted from {a.court_margin:g} m inside the lines")
    print(f"frames       : {frames[0]}..{frames[-1]} ({len(frames)} files, {missing_files} missing) at {fps:g} fps")
    print(f"thresholds   : track >= {a.min_track_seconds:g} s ({min_track:g} frames), dropout > {a.min_gap_seconds:g} s ({min_gap:g} frames)")
    print(f"tracks       : {stats['tracks']} total, {stats['long']} at least {a.min_track_seconds:g} s long")
    gaps = [r for r in drops if r["kind"] == "gap"]
    gap_frames = sum(r["missing_frames"] for r in gaps)
    print(f"on-court deaths: {len(drops)}  ("
          f"{len(gaps)} gap, {len(drops) - len(gaps)} ended; "
          f"{len({r['track_id'] for r in drops})} tracks; {sum(r['missing_frames'] for r in drops)} frames missing)")
    print(f"same-id gaps   : {len(gaps)} gaps, {gap_frames} frames in gaps "
          f"({gap_frames / fps:.2f} s; longest {max((r['missing_frames'] for r in gaps), default=0)})")
    if drops:
        print(f"\n{'track_id':>11} {'kind':>5} {'last_seen':>9} {'reappears':>9} {'missing':>7} {'sec':>6} "
              f"{'trk_len':>7} {'last x,y (centred m)':>21} {'to_lines':>8}")
        for r in drops:
            back = r["reappears_frame"] if r["reappears_frame"] is not None else "-"
            x, y = r["last_xy_centred_m"]
            print(f"{r['track_id']:>11} {r['kind']:>5} {r['last_seen_frame']:>9} {back:>9} {r['missing_frames']:>7} {r['missing_seconds']:>6.2f} "
                  f"{r['track_frames']:>7} {x:>10.2f},{y:>10.2f} {r['last_dist_to_lines_m']:>8.2f}")
        print("\nto_lines: metres to the nearest boundary line (negative = inside the lines)")
    print(f"\non-court births: {len(births)}  (first seen >= {a.min_birth_seconds:g} s into the clip)")
    if births:
        print(f"\n{'track_id':>11} {'first_seen':>10} {'into_clip':>9} {'trk_len':>7} {'first x,y (centred m)':>21} {'to_lines':>8}")
        for r in births:
            x, y = r["first_xy_centred_m"]
            print(f"{r['track_id']:>11} {r['first_seen_frame']:>10} {r['seconds_into_clip']:>8.2f}s {r['track_frames']:>7} "
                  f"{x:>10.2f},{y:>10.2f} {r['first_dist_to_lines_m']:>8.2f}")
    print(f"\njoint jerk   : joint_jerk_body_p95_30hz = {jerk['p95']:.1f} m/s^3 (mean {jerk['mean']:.1f}) "
          f"over {jerk['n_tracks']} tracks >= {a.court_margin:g} m inside the lines, {jerk['n_samples']} samples")
    print(f"               all {jerk_all['n_tracks']} tracks: p95 {jerk_all['p95']:.1f} m/s^3 (mean {jerk_all['mean']:.1f})")
    print(f"fp guard     : median {guard['median_on_court_tracks_per_frame']:g} on-court tracks per frame "
          f"(mean {guard['mean_on_court_tracks_per_frame']:.2f}); {guard['duplicate_frames']} frames with two tracks "
          f"within {a.dup_dist:g} m; {guard['short_on_court_tracks']} on-court tracks shorter than {a.min_track_seconds:g} s")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"preds": preds, "params": vars(a), "fps": fps, "stats": stats,
                       "n_on_court_deaths": len(drops),
                       "n_same_id_gaps": len(gaps), "same_id_gap_frames": gap_frames,
                       "deaths": drops,
                       "n_on_court_births": len(births), "births": births,
                       "fp_guard": guard,
                       "joint_jerk_body_30hz(m/s^3)": {"on_court_tracks": jerk, "all_tracks": jerk_all}}, f, indent=1)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
