#pragma once

#include <functional>
#include <string>
#include <vector>

#include "detector.hpp"
#include "options.hpp"

struct WorkerResult {
    std::vector<Detection> detections;  // in frame order
    int unreadable = 0;
};

// Appends the objects found in one frame. Returns false if the frame cannot be read.
using DetectFrame = std::function<bool(int frame, std::vector<Detection>& found)>;

// Processes frames [begin, end) with a team of OpenMP threads. Each thread calls
// make_worker() once and uses only its own worker.
WorkerResult run_frames(int begin, int end, int threads,
                        const std::function<DetectFrame()>& make_worker);

// run_frames with one Detector per thread.
WorkerResult detect_with_openmp(const std::vector<std::string>& frames, int begin, int end,
                                int threads, const ModelFiles& model, const Options& options);
