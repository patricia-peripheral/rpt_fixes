#!/bin/bash
#
# render_viz_all.sh -- camera-overlay videos (postprocess/viz/render_clip.py) for
# the mocap runs under ~/mocap-local.
#
# For each <venue>/<take> that has a mocap output it writes
#   ~/mocap-local/<venue>/<take>/viz_overlay/{3d,smoothed,compare}.mp4
# a grid of the chosen cameras with the skeletons, ball and court reprojected:
#   3d       raw tracks          smoothed  smoothed tracks
#   compare  raw (green) vs smoothed (red) on the same frames
#
# Why this exists instead of the DVC `viz` stage: that stage's decoder
# (PyNvVideoCodec) rejects the capture's fragmented MP4s ("INVALID INDEX 0") and
# writes empty videos. Here the chosen cameras are first rewritten as plain MP4
# (stream copy, no re-encode) and the renderer reads those.
#
# usage: render_viz_all.sh [-n] [FILTER...]
#   -n      dry run: list the takes and cameras, render nothing
#   FILTER  only takes whose <venue>/<take> contains one of these strings
# env: VIZ=3d,smoothed,compare   TILE_WIDTH=960   MAX_FRAMES=0 (0 = whole clip)
#
# Cameras: VIEWS_DEFAULT per venue below; a take listed in VIEWS_TAKE overrides it.
# All takes render in ONE container start. Run from a real terminal, or it wraps
# itself in `script` to give `docker run -it` a tty.
set -uo pipefail

CLIPS_ROOT="${CLIPS_ROOT:-$HOME/rpt-eval-clips}"
OUT_ROOT="${OUT_ROOT:-$HOME/mocap-local}"
ISAAC_ROS_WS="${ISAAC_ROS_WS:-$HOME/workspaces/isaac_ros-dev}"
VIZ="${VIZ:-3d,smoothed,compare}"
TILE_WIDTH="${TILE_WIDTH:-960}"
MAX_FRAMES="${MAX_FRAMES:-0}"

declare -A VIEWS_DEFAULT=(
    [lvsl]="62,64,66,70"
    [ballmatics]="3,6,7,8"
    [grva]="2,4,8,10"
)
declare -A VIEWS_TAKE=(
)

DRY=false
FILTERS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -n) DRY=true; shift ;;
        -h|--help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) FILTERS+=("$1"); shift ;;
    esac
done

CONTAINER="isaac_ros_dev-x86_64-container-${USER}"
if ! $DRY && docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "render_viz_all: container $CONTAINER is already running (a mocap run?); wait for it" >&2
    exit 1
fi

# ── pick takes, rewrite their chosen cameras as plain MP4 ────────────────────
JOBS="$(mktemp /tmp/viz_jobs_XXXXXX.txt)"
shopt -s nullglob
n=0
for d in "$OUT_ROOT"/*/*/; do
    d="${d%/}"
    rel="${d#"$OUT_ROOT"/}"
    venue="${rel%%/*}"
    keep=false
    [[ ${#FILTERS[@]} -eq 0 ]] && keep=true
    for f in "${FILTERS[@]}"; do [[ "$rel" == *"$f"* ]] && keep=true; done
    $keep || continue
    # The most recently run config (a take can hold several, e.g. -n11 and -n18).
    latest="$(ls -t "$d"/dataset/clip/*/bags/raw/current.json 2>/dev/null | head -1)"
    if [[ -z "$latest" ]]; then
        echo "SKIP $rel: no mocap output" >&2
        continue
    fi
    run_dirs=("${latest%bags/raw/current.json}")
    views="${VIEWS_TAKE[$rel]:-${VIEWS_DEFAULT[$venue]:-}}"
    [[ -n "$views" ]] || { echo "SKIP $rel: no cameras configured for venue '$venue'" >&2; continue; }
    name="$(basename "${run_dirs[0]}")"
    echo "$rel  run=$name  cameras=$views"
    n=$((n + 1))
    $DRY && continue

    vdir="$d/viz_overlay/.videos"
    mkdir -p "$vdir"
    ok=true
    for cam in ${views//,/ }; do
        src="$CLIPS_ROOT/$rel/videos/$cam.mp4"
        [[ -f "$src" ]] || { echo "  SKIP: missing $src" >&2; ok=false; break; }
        ffmpeg -hide_banner -loglevel error -y -i "$src" -c copy -movflags +faststart \
            "$vdir/$cam.mp4" || { ok=false; break; }
    done
    $ok && echo "$rel|$name|$views" >>"$JOBS"
done
if $DRY; then rm -f "$JOBS"; exit 0; fi
[[ -s "$JOBS" ]] || { echo "render_viz_all: nothing to render" >&2; rm -f "$JOBS"; exit 1; }

# ── inner script: runs inside the container, one render per job line ─────────
INNER="$(mktemp /tmp/viz_inner_XXXXXX.sh)"
cat >"$INNER" <<'INNEREOF'
set -uo pipefail
cd "${ISAAC_ROS_WS:-/workspaces/isaac_ros-dev}"
set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
source install/setup.bash
set -u
cd src/RTMocap2
fail=0
while IFS='|' read -r rel name views; do
    echo
    echo "================ $rel ================"
    data="/clips/$rel"
    run="/mocap-out/$rel/dataset/clip/$name"
    out="/mocap-out/$rel/viz_overlay"
    spec="/tmp/viz_params_$$.yaml"
    # The run-spec is regenerated into a private file (never the shared
    # params.yaml): it carries the frame-identity fields and the venue.
    python3 run_mocap/dvc/dvc_generate_params.py --data-dir "$data" \
        --dataset dataset --clip clip --max-views 11 --eval-lane fast --out "$spec" \
        >/dev/null || { echo "  run-spec generation failed" >&2; fail=1; continue; }
    venue="$(python3 -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['runs'][0].get('venue') or '')" "$spec")"
    bag="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['bag'])" "$run/bags/raw/current.json")"
    # render_clip refuses --viz compare together with smoothed (they read
    # --smoothed differently), so compare gets its own pass.
    rest="$(echo "$VIZ_PRESETS" | tr ',' '\n' | grep -vx compare | paste -sd, -)"
    groups=()
    [[ -n "$rest" ]] && groups+=("$rest")
    [[ ",$VIZ_PRESETS," == *",compare,"* ]] && groups+=(compare)
    : >"$out/render.log"
    for group in "${groups[@]}"; do
        CMD=(python3 postprocess/viz/render_clip.py
            --bag "$run/bags/raw/$bag"
            --viz "$group"
            --smoothed "$run/bags/keypoints3d_smoothed"
            --smoothed-ball "$run/bags/ball_3d_smoothed"
            --out-dir "$out"
            --run-spec "$spec" --run-name "$name"
            --source local --video-folder "$out/.videos" --video-ext .mp4
            --views "$views"
            --calib-dir "$data"
            --tile-width "$VIZ_TILE_WIDTH"
            --max-frames "$VIZ_MAX_FRAMES")
        [[ -n "$venue" ]] && CMD+=(--venue "$venue")
        echo "+ ${CMD[*]}"
        "${CMD[@]}" 2>&1 | tee -a "$out/render.log"
        rc=${PIPESTATUS[0]}
        [[ $rc -eq 0 ]] || { echo "  render_clip ($group) exited $rc" >&2; fail=1; }
    done
    rm -f "$spec"
done </tmp/viz_jobs.txt
exit $fail
INNEREOF
chmod a+rx "$INNER" "$JOBS"

RUN_DEV=(bash "$ISAAC_ROS_WS/src/isaac_ros_common/scripts/run_dev.sh" -a
    "-e VIZ_PRESETS=$VIZ -e VIZ_TILE_WIDTH=$TILE_WIDTH -e VIZ_MAX_FRAMES=$MAX_FRAMES \
     -v $CLIPS_ROOT:/clips:ro \
     -v $OUT_ROOT:/mocap-out \
     -v $JOBS:/tmp/viz_jobs.txt:ro \
     -v $INNER:/tmp/viz_inner.sh"
    /tmp/viz_inner.sh)
cd "$ISAAC_ROS_WS" || exit 1
if [[ -t 0 ]]; then
    "${RUN_DEV[@]}"
else
    # No terminal (run from a tool or cron): give `docker run -it` a pty.
    script -qec "$(printf '%q ' "${RUN_DEV[@]}")" /dev/null
fi
rc=$?

# ── tidy up + report ─────────────────────────────────────────────────────────
echo
echo "================ outputs ================"
while IFS='|' read -r rel name views; do
    rm -rf "$OUT_ROOT/$rel/viz_overlay/.videos"
    for f in "$OUT_ROOT/$rel"/viz_overlay/*.mp4; do
        printf '%10s bytes  %s\n' "$(stat -c %s "$f")" "$f"
    done
done <"$JOBS"
rm -f "$JOBS" "$INNER"
exit $rc
