#pragma once

#include <algorithm>

// Frames [begin, end).
struct Block {
    int begin, end;
};

// The frames of one MPI rank. Blocks are even and consecutive; the first
// `frames % ranks` ranks take one more.
inline Block block_of(int frames, int rank, int ranks) {
    const int share = frames / ranks;
    const int extra = frames % ranks;
    const int begin = rank * share + std::min(rank, extra);
    return {begin, begin + share + (rank < extra ? 1 : 0)};
}
