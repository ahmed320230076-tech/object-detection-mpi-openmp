#pragma once

#include <string>
#include <vector>

#include "detector.hpp"

// What the ranks of the hybrid version send each other. Every rank must call these.

// Gives every rank rank 0's list of paths. The other ranks pass an empty list.
void broadcast_paths(std::vector<std::string>& paths, int rank);

// Returns the detections of all ranks, in rank order, on rank 0 and nothing elsewhere.
std::vector<Detection> gather_detections(const std::vector<Detection>& local, int rank, int ranks);
