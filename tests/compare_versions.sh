#!/usr/bin/env bash
# Checks that every version finds exactly the same objects.
# Usage: tests/compare_versions.sh BUILD_DIR   (extra options go to each program)
# Uses data/frames if it is there, otherwise frames cut out of docs/demo.jpg.
set -euo pipefail

build=$1
shift
if [[ ! -f models/deploy.prototxt || ! -f models/mobilenet_iter_73000.caffemodel ]]; then
    echo "skipped: no model in models/, run scripts/prepare_data.py first"
    exit 77
fi

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

if [[ ! -d data/frames ]]; then
    "$build/tests/make_frames" docs/demo.jpg "$out/frames"
    set -- --input "$out/frames" "$@"
fi

sequential="$build/detect_sequential"
openmp="$build/detect_openmp"
hybrid=(mpirun --bind-to none --oversubscribe -np)

# Saves every detection of one run, and what it prints about them (not the time).
# Every program must have limited OpenCV to one thread.
run() {
    local name=$1
    shift
    "$@" --csv "$out/$name.csv" --json "$out/$name.json" > "$out/$name.log" || return 1
    grep -q '"opencv_threads": 1,' "$out/$name.json" ||
        { echo "FAIL  $name let OpenCV use more than one thread"; status=1; }
    tail -n +3 "$out/$name.log" > "$out/$name.summary"
}

# The sequential run that the next checks are compared with.
baseline() {
    ref=$1
    shift
    run "$ref" "$sequential" "$@"
    [[ $(wc -l < "$out/$ref.csv") -gt 1 ]] || { echo "FAIL: $ref found nothing"; exit 1; }
}

status=0
check() {
    local name=$1
    shift
    if ! run "$name" "$@"; then
        echo "FAIL  $name did not run"
        status=1
    elif cmp -s "$out/$ref.csv" "$out/$name.csv" &&
         cmp -s "$out/$ref.summary" "$out/$name.summary"; then
        echo "ok    $name"
    else
        echo "FAIL  $name differs from $ref"
        diff "$out/$ref.csv" "$out/$name.csv" | head -5 || true
        diff "$out/$ref.summary" "$out/$name.summary" || true
        status=1
    fi
}

baseline sequential "$@"
check openmp-1 "$openmp" --threads 1 "$@"
check openmp-4 "$openmp" --threads 4 "$@"
check hybrid-2x2 "${hybrid[@]}" 2 "$build/detect_hybrid" --threads 2 "$@"
check hybrid-3x1 "${hybrid[@]}" 3 "$build/detect_hybrid" --threads 1 "$@"

# More ranks than frames: the third rank has nothing to do.
baseline first-two "$@" --max-frames 2
if ! awk -F, 'NR == 1 || $1 < 2' "$out/sequential.csv" | cmp -s - "$out/first-two.csv"; then
    echo "FAIL  --max-frames 2 is not the first two frames"
    status=1
fi
check openmp-4-two "$openmp" --threads 4 "$@" --max-frames 2
check hybrid-3x1-two "${hybrid[@]}" 3 "$build/detect_hybrid" --threads 1 "$@" --max-frames 2

# A higher --threshold finds fewer objects, the same ones in every version.
baseline first-twenty "$@" --max-frames 20
baseline strict "$@" --max-frames 20 --threshold 0.9
if [[ $(wc -l < "$out/strict.csv") -ge $(wc -l < "$out/first-twenty.csv") ]]; then
    echo "FAIL  --threshold 0.9 did not find fewer objects"
    status=1
fi
check openmp-2-strict "$openmp" --threads 2 "$@" --max-frames 20 --threshold 0.9
check hybrid-2x1-strict "${hybrid[@]}" 2 "$build/detect_hybrid" --threads 1 "$@" \
    --max-frames 20 --threshold 0.9

# A file that is not an image is counted and skipped. With two ranks, each gets one.
mkdir "$out/broken"
cp docs/demo.jpg "$out/broken/b.jpg"
echo "not an image" > "$out/broken/a.jpg"
echo "not an image" > "$out/broken/c.jpg"
baseline two-broken "$@" --input "$out/broken"
grep -q "2 unreadable" "$out/two-broken.summary" ||
    { echo "FAIL  the unreadable frames were not counted"; status=1; }
check openmp-2-broken "$openmp" --threads 2 "$@" --input "$out/broken"
check hybrid-2x1-broken "${hybrid[@]}" 2 "$build/detect_hybrid" --threads 1 "$@" --input "$out/broken"
exit $status
