#!/bin/bash
#
# run_mocap_all.sh -- run the offline mocap pipeline (run_dvc.sh) on every take
# under ~/rpt-eval, one after another.
#
# For each <venue>/<take> in ~/rpt-eval it runs:
#
#   bash src/RTMocap2/run_mocap/dvc/run_dvc.sh \
#       --data-dir   ~/rpt-eval-clips/<venue>/<take> \
#       --output-dir ~/mocap-local/<venue>/<take> \
#       --eval-pipeline-ref ~/workspaces/isaac_ros-dev/src/RTMocap2-eval-pipeline
#
# The clip dirs (~/rpt-eval-clips) are refreshed first with make_clips.sh, since
# run_dvc.sh cannot read the take layout of ~/rpt-eval directly.
#
# CAMERAS: each venue runs on the fixed camera list in VENUE_VIEWS below.
# run_dvc.sh has no flag for picking cameras (it takes the first --max-views by
# id), so for a venue with a list the script builds a per-take "view clip" at
# ~/rpt-eval-clips/.views/<venue>/<take> holding ONLY those cameras' videos
# (hard links) plus the calibration and metadata, and passes that as --data-dir
# with --max-views set to the list length. A venue with no list, or -a, uses the
# full clip dir and run_dvc.sh's own default (first 11 cameras by id).
# Runs with a different camera count land in their own output folder
# (.../dataset/clip/<config>-n<count>), so earlier runs are not overwritten.
#
# usage: run_mocap_all.sh [-n] [-a] [FILTER...] [-- EXTRA_RUN_DVC_ARGS...]
#   -n       dry run: print the commands, run nothing
#   -a       ignore VENUE_VIEWS: full clip dir, run_dvc.sh's default cameras
#   FILTER   only takes whose <venue>/<take> contains one of these strings,
#            e.g. "lvsl" or "grva ballmatics"; none = every take
#   after -- anything is passed to every run_dvc.sh call, e.g. -- --max-views 15
#
# Run it from a real terminal: run_dvc.sh starts the container with `docker run -it`.
# A failed clip does not stop the batch; the summary at the end lists, per clip,
# the stages that exited non-zero. Each clip's console goes to
# <output-dir>/run_dvc.log.
set -uo pipefail

SRC_ROOT="${SRC_ROOT:-$HOME/rpt-eval}"
CLIPS_ROOT="${CLIPS_ROOT:-$HOME/rpt-eval-clips}"
OUT_ROOT="${OUT_ROOT:-$HOME/mocap-local}"
ISAAC_ROS_WS="${ISAAC_ROS_WS:-$HOME/workspaces/isaac_ros-dev}"
EVAL_REF="${EVAL_REF:-$ISAAC_ROS_WS/src/RTMocap2-eval-pipeline}"
RUN_DVC="$ISAAC_ROS_WS/src/RTMocap2/run_mocap/dvc/run_dvc.sh"
MAKE_CLIPS="$CLIPS_ROOT/make_clips.sh"

# Cameras per venue (comma-separated camera ids). Edit here to change a venue.
declare -A VENUE_VIEWS=(
    [ballmatics]="1,2,3,4,6,8,9,10,11,12,41,44,46,47,49,53,57,60"
    # grva: M4 (10) 2,4,5,8,10,15,17,20,21,23 + M4G (8) 92-99
    [grva]="2,4,5,8,10,15,17,20,21,23,92,93,94,95,96,97,98,99"
    [lvsl]="63,64,65,66,67,68,69,70,71,73,77,78,80,81,82,84,86,88"
)

DRY=false
USE_VIEWS=true
FILTERS=()
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -n) DRY=true; shift ;;
        -a) USE_VIEWS=false; shift ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) sed -n '2,37p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) FILTERS+=("$1"); shift ;;
    esac
done

[[ -f "$RUN_DVC" ]] || { echo "run_mocap_all: $RUN_DVC not found" >&2; exit 1; }

# run_dev.sh ATTACHES to an already-running container and cannot change its
# mounts, so every clip would silently be processed against whatever /data that
# container has. Refuse rather than produce mislabelled results.
CONTAINER="isaac_ros_dev-x86_64-container-${USER}"
if ! $DRY && docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "run_mocap_all: container $CONTAINER is already running; stop it first" >&2
    echo "  (docker stop $CONTAINER) -- its /data mount cannot be changed per clip." >&2
    exit 1
fi

if [[ -x "$MAKE_CLIPS" || -f "$MAKE_CLIPS" ]]; then
    if $DRY; then
        echo "+ bash $MAKE_CLIPS $SRC_ROOT $CLIPS_ROOT"
    else
        bash "$MAKE_CLIPS" "$SRC_ROOT" "$CLIPS_ROOT" || exit 1
    fi
fi

# A take is a <venue>/<take> dir holding raw/ (this skips e.g. <venue>/court).
shopt -s nullglob
TAKES=()
for d in "$SRC_ROOT"/*/*/; do
    d="${d%/}"
    [[ -d "$d/raw" ]] || continue
    rel="${d#"$SRC_ROOT"/}"
    keep=false
    [[ ${#FILTERS[@]} -eq 0 ]] && keep=true
    for f in "${FILTERS[@]}"; do [[ "$rel" == *"$f"* ]] && keep=true; done
    $keep && TAKES+=("$rel")
done
[[ ${#TAKES[@]} -gt 0 ]] || { echo "run_mocap_all: no takes matched under $SRC_ROOT" >&2; exit 1; }
echo "run_mocap_all: ${#TAKES[@]} take(s)"

# Build <CLIPS_ROOT>/.views/<rel>: the clip restricted to the given cameras.
# Prints the dir. Videos are hard links (run_dvc.sh mounts only this dir, so
# symlinks would dangle in the container); calibration + metadata are copied.
make_view_clip() {
    local rel="$1" views="$2" src="$CLIPS_ROOT/$1" dst="$CLIPS_ROOT/.views/$1" cam
    rm -rf "$dst"
    mkdir -p "$dst/videos" "$dst/calibration"
    cp -p "$src"/calibration/*.txt "$dst/calibration/" || return 1
    for f in game_metadata.yaml scene_meta.json; do
        [[ -f "$src/$f" ]] && cp -p "$src/$f" "$dst/"
    done
    for cam in ${views//,/ }; do
        if [[ ! -f "$src/videos/$cam.mp4" ]]; then
            echo "  camera $cam: no video in $src/videos" >&2
            return 1
        fi
        if ! grep -v '^#' "$src/calibration/cameras.txt" | awk '{print $1}' | grep -qx "$cam"; then
            echo "  camera $cam: not in $src/calibration/cameras.txt" >&2
            return 1
        fi
        ln -f "$src/videos/$cam.mp4" "$dst/videos/$cam.mp4" || return 1
    done
    echo "$dst"
}

# Stages of the latest run that exited non-zero, from the per-stage timing files.
failed_stages() {
    python3 - "$1" <<'PY'
import glob, json, os, sys
bad = []
runs = glob.glob(sys.argv[1] + "/dataset/clip/*/timing")
latest = max(runs, key=os.path.getmtime) if runs else ""
for f in sorted(glob.glob(latest + "/*.json")):
    try:
        d = json.load(open(f))
    except ValueError:
        continue
    if isinstance(d, dict) and d.get("exit_code", 0) != 0:
        bad.append(d.get("stage", f))
print(",".join(bad))
PY
}

SUMMARY=()
cd "$ISAAC_ROS_WS" || exit 1
for rel in "${TAKES[@]}"; do
    data="$CLIPS_ROOT/$rel"
    out="$OUT_ROOT/$rel"
    venue="${rel%%/*}"
    views=""
    $USE_VIEWS && views="${VENUE_VIEWS[$venue]:-}"
    VIEW_ARGS=()
    echo
    echo "================ $rel ================"
    if [[ -n "$views" ]]; then
        nviews="$(echo "$views" | tr ',' '\n' | grep -c .)"
        echo "cameras ($nviews): $views"
        VIEW_ARGS=(--max-views "$nviews")
        if $DRY; then
            data="$CLIPS_ROOT/.views/$rel"
        elif ! data="$(make_view_clip "$rel" "$views")"; then
            echo "  SKIP: could not build the camera subset" >&2
            SUMMARY+=("$rel|SKIPPED|camera subset failed")
            continue
        fi
    else
        echo "cameras: run_dvc.sh default (first 11 by id)"
    fi
    CMD=(bash "$RUN_DVC" --data-dir "$data" --output-dir "$out"
         --eval-pipeline-ref "$EVAL_REF" "${VIEW_ARGS[@]}" "${EXTRA[@]}")
    echo "+ ${CMD[*]}"
    $DRY && continue

    if [[ ! -d "$data/videos" || ! -f "$data/calibration/cameras.txt" ]]; then
        echo "  SKIP: $data has no videos/ + calibration/" >&2
        SUMMARY+=("$rel|SKIPPED|no clip dir")
        continue
    fi
    for meta in game_metadata.yaml scene_meta.json; do
        [[ -f "$data/$meta" ]] || echo "  WARN: no $meta -- export_jsonl will fail" >&2
    done

    mkdir -p "$out"
    start=$(date +%s)
    "${CMD[@]}" 2>&1 | tee "$out/run_dvc.log"
    rc=${PIPESTATUS[0]}
    mins=$(( ($(date +%s) - start) / 60 ))
    bad="$(failed_stages "$out")"
    if [[ $rc -eq 0 && -z "$bad" ]]; then
        SUMMARY+=("$rel|OK|${mins} min")
    else
        SUMMARY+=("$rel|FAILED|exit $rc; failed stages: ${bad:-none recorded}; ${mins} min")
    fi
done

$DRY && exit 0
echo
echo "================ summary ================"
status=0
for line in "${SUMMARY[@]}"; do
    IFS='|' read -r rel state detail <<<"$line"
    printf '%-8s %-45s %s\n' "$state" "$rel" "$detail"
    [[ "$state" == OK ]] || status=1
done
exit $status
