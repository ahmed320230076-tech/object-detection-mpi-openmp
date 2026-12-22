#!/usr/bin/env python3
"""Check that every version finds exactly the expected objects in docs/demo.jpg.

    python3 tests/known_objects.py BUILD_DIR
"""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# What the present program prints (OpenCV 4.10): class, colour, confidence, box.
EXPECTED = [
    ("bus", "white", 0.937, (0.003, 0.047, 0.263, 0.557)),
    ("car", "red", 0.923, (0.588, 0.276, 0.995, 0.621)),
    ("person", "black", 0.937, (0.458, 0.000, 0.626, 0.866)),
]
# Room for the small differences between OpenCV versions, not for a real mistake: with red
# and blue swapped, the car's confidence drops by 0.1 and the person's box moves by 0.3.
CONFIDENCE_TOLERANCE = 0.05
BOX_TOLERANCE = 0.03


def matches(row, expected):
    name, colour, confidence, box = expected
    return (
        row["class"] == name
        and row["colour"] == colour
        and abs(float(row["confidence"]) - confidence) <= CONFIDENCE_TOLERANCE
        and all(abs(float(row[key]) - value) <= BOX_TOLERANCE
                for key, value in zip(("x1", "y1", "x2", "y2"), box))
    )


def main():
    build = Path(sys.argv[1]).resolve()
    models = ROOT / "models"
    if not all((models / name).is_file()
               for name in ("deploy.prototxt", "mobilenet_iter_73000.caffemodel")):
        print("skipped: no model in models/, run scripts/prepare_data.py first")
        return 77

    versions = {
        "sequential": [build / "detect_sequential"],
        "openmp": [build / "detect_openmp", "--threads", "2"],
        "hybrid": ["mpirun", "--bind-to", "none", "--oversubscribe", "-np", "2",
                   build / "detect_hybrid", "--threads", "1"],
    }
    status = 0
    with tempfile.TemporaryDirectory() as tmp:
        frames = Path(tmp) / "frames"
        frames.mkdir()
        (frames / "demo.jpg").write_bytes((ROOT / "docs" / "demo.jpg").read_bytes())
        for name, command in versions.items():
            found = Path(tmp) / f"{name}.csv"
            done = subprocess.run(
                [*command, "--input", frames, "--model-dir", models, "--csv", found],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=60)
            if done.returncode != 0:
                print(f"FAIL  {name} did not run")
                status = 1
                continue
            with found.open(newline="") as file:
                rows = sorted(csv.DictReader(file), key=lambda row: row["class"])
            if len(rows) == len(EXPECTED) and all(map(matches, rows, EXPECTED)):
                print(f"ok    {name}")
            else:
                print(f"FAIL  {name} found", *(",".join(row.values()) for row in rows), sep="\n  ")
                status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
