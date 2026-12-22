#!/usr/bin/env bash
# Checks that when detect_hybrid fails, every rank stops: exit code 1, one message
# and no temporary folder left behind. Needs no model.
# Usage: tests/stops_cleanly.sh BUILD_DIR
set -euo pipefail

hybrid="$1/detect_hybrid"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export TMPDIR=$tmp  # where the programs put the frames of a video

ffmpeg -nostdin -loglevel error -loop 1 -i docs/demo.jpg -frames:v 8 -vf scale=320:-2 \
    -c:v mjpeg "$tmp/clip.avi"
mkdir "$tmp/junk"
echo "junk" > "$tmp/junk/deploy.prototxt"
echo "junk" > "$tmp/junk/mobilenet_iter_73000.caffemodel"

status=0
# stops NAME MPIRUN_ARGUMENTS...
stops() {
    local name=$1 code=0 errors left
    shift
    # Some versions of mpirun now and then hang after every rank has ended with an error.
    # So a run that reaches the time limit gets one more try; a real deadlock hangs twice.
    for try in 1 2; do
        code=0
        timeout -k 2 15 mpirun --bind-to none --oversubscribe "$@" \
            < /dev/null > "$tmp/log" 2>&1 || code=$?
        [[ $code == 124 || $code == 137 ]] || break
        echo "time limit reached: $name (try $try)"
    done
    errors=$(grep -c '^error' "$tmp/log") || true
    left=$(find "$tmp" -name 'detect_frames_*' -prune | wc -l)
    if [[ $code == 1 && $errors == 1 && $left == 0 ]]; then
        echo "ok    $name"
    else
        echo "FAIL  $name: exit code $code, $errors error line(s), $left folder(s) left"
        head -20 "$tmp/log"
        rm -rf "$tmp"/detect_frames_*
        status=1
    fi
}

video=(--input "$tmp/clip.avi")
# Runs the program on two ranks, with the words in EXTRA added on rank 1 only.
# (Some versions of mpirun crash on the usual "A : B" way of saying this.)
one_rank_differs=(-np 2 bash -c
    '[[ $OMPI_COMM_WORLD_RANK == 0 ]] && exec "$0" "$@"; exec "$0" "$@" $EXTRA' "$hybrid")

stops "wrong option" -np 3 "$hybrid" --bogus
EXTRA="--bogus" stops "different options" -x EXTRA "${one_rank_differs[@]}" "${video[@]}"
stops "missing input" -np 2 "$hybrid" --input "$tmp/missing"
# Only rank 1 fails to load the model, while rank 0 holds the frames of the video.
EXTRA="--model-dir $tmp/missing" stops "no model on one rank" -x EXTRA \
    "${one_rank_differs[@]}" "${video[@]}" --model-dir "$tmp/junk"
# What goes wrong between ranks does not show every time, so these run several times.
for i in {1..6}; do
    stops "no model ($i)" -np 4 "$hybrid" "${video[@]}" --model-dir "$tmp/missing"
done
for i in {1..3}; do
    stops "junk model ($i)" -np 4 "$hybrid" "${video[@]}" --model-dir "$tmp/junk"
done
exit $status
