#!/usr/bin/env python3
"""Check the numbers in README.md and the chart against results/benchmark.csv."""

import contextlib
import csv
import io
import re
import shutil
import statistics
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True

import plot_results  # noqa: E402

# Name in the README table -> name in the CSV file.
TABLE = {
    "Sequential": "Sequential",
    "OpenCV's own threads only (8)": "OpenCV threads only (8)",
    "OpenMP, 2 threads": "OpenMP 2",
    "OpenMP, 4 threads": "OpenMP 4",
    "OpenMP, 8 threads": "OpenMP 8",
    "Hybrid, 2 ranks x 2 threads": "Hybrid 2x2",
    "Hybrid, 2 ranks x 4 threads": "Hybrid 2x4",
    "Hybrid, 4 ranks x 2 threads": "Hybrid 4x2",
}


def section(title):
    """The text under one heading of the README, with line breaks turned into spaces."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    found = re.search(rf"^#+ {title}\n(.*?)(?=^#|\Z)", text, re.MULTILINE | re.DOTALL)
    return " ".join(found.group(1).split())


class ReadmeNumbers(unittest.TestCase):
    def setUp(self):
        self.times = defaultdict(list)
        frames = set()
        with (ROOT / "results" / "benchmark.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                self.times[row["setup"]].append(float(row["seconds"]))
                frames.add(int(row["frames"]))
        self.assertEqual(len(frames), 1)
        self.frames = frames.pop()
        self.median = {name: statistics.median(times) for name, times in self.times.items()}

    def test_table(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        rows = [
            [cell.strip().strip("*") for cell in line.strip("|").split("|")]
            for line in text.splitlines()
            if re.match(r"\|.*\d s \|", line)
        ]
        self.assertEqual([row[0] for row in rows], list(TABLE))
        for name, median, spread, speedup in rows:
            times = self.times[TABLE[name]]
            self.assertEqual(median, f"{self.median[TABLE[name]]:.2f} s", name)
            self.assertEqual(spread, f"{min(times):.2f}–{max(times):.2f} s", name)
            ratio = self.median["Sequential"] / self.median[TABLE[name]]
            self.assertEqual(speedup, f"{ratio:.2f}x", name)

    def test_setup(self):
        repeats = {len(times) for times in self.times.values()}
        self.assertEqual(len(repeats), 1)
        results = section("Results")
        self.assertIn(f"{self.frames} Full HD frames", results)
        self.assertIn(f"Each setup ran {repeats.pop()} times", results)

    def test_what_i_learned(self):
        cores, threads = map(int, re.search(r"(\d+)-core, (\d+)-thread", section("Results")).groups())
        sequential = self.median["Sequential"]
        openmp = self.median[f"OpenMP {threads}"]
        opencv = self.median[f"OpenCV threads only ({threads})"]
        runs = self.times[f"OpenMP {threads}"]
        best = min(self.times[f"OpenCV threads only ({threads})"])
        faster = sum(time < best for time in runs)
        slow = [time for time in runs if time >= best]
        self.assertEqual(len(slow), 1)
        sentences = [
            f"With {threads} threads, giving each thread whole frames took {openmp:.2f} s.",
            f"within each frame took {opencv:.2f} s.",
            f"{WORDS[faster].capitalize()} of the {WORDS[len(runs)]} OpenMP runs were faster than "
            f"the best OpenCV run ({best:.2f} s); {WORDS[len(slow)]} slow run ({slow[0]:.2f} s) "
            "was not.",
            f"With {threads} threads the video is done {sequential / openmp:.1f} times faster",
            # The time of one frame uses the median as the table prints it.
            f"{threads} x {openmp:.2f} s / {self.frames} = about "
            f"{threads * round(openmp, 2) / self.frames * 1000:.0f} ms instead of "
            f"{sequential / self.frames * 1000:.0f} ms",
            # And with one thread for each core.
            f"with {cores} threads on {cores} cores it is already about "
            f"{cores * round(self.median[f'OpenMP {cores}'], 2) / self.frames * 1000:.0f} ms",
        ]
        learned = section("What I learned")
        for sentence in sentences:
            self.assertIn(sentence, learned)
            learned = learned.replace(sentence, "")
        self.assertEqual(re.findall(r"\d[\d.]*", learned), [], "a number that is not checked")

    def test_chart(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            results.mkdir()
            shutil.copy(ROOT / "results" / "benchmark.csv", results)
            plot_results.ROOT = Path(tmp)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    plot_results.main()
            finally:
                plot_results.ROOT = ROOT
            drawn = (results / "speedup.svg").read_text(encoding="utf-8")
        saved = (ROOT / "results" / "speedup.svg").read_text(encoding="utf-8")
        self.assertTrue(saved == drawn, "results/speedup.svg is not what plot_results.py draws")


if __name__ == "__main__":
    unittest.main()
