// Tests of the MPI messages. Run with mpirun, on any number of ranks.

#include <cstring>
#include <string>
#include <vector>

#include <mpi.h>

#include "check.hpp"
#include "exchange.hpp"

namespace {

void test_broadcast(int rank) {
    const std::vector<std::string> expected = {
        "a", "frames/frame_00001.jpg", "", std::string(5000, 'x'), "with a space.png"};
    std::vector<std::string> paths;
    if (rank == 0) paths = expected;
    broadcast_paths(paths, rank);
    CHECK(paths == expected);
}

// Detections that differ from rank to rank and from one to the next.
std::vector<Detection> detections_of(int rank, int count) {
    std::vector<Detection> detections;
    for (int i = 0; i < count; ++i) {
        const float x = rank + i / 1000.0f;
        detections.push_back({1000 * rank + i, i % 20, i % 11, x, x + 1, x + 2, x + 3, x + 4});
    }
    return detections;
}

void test_gather(int rank, int ranks) {
    // Ranks send very different amounts; each round moves the amounts to other ranks.
    const int counts[] = {0, 1, 500, 7};
    for (int round = 0; round < 4; ++round) {
        std::vector<Detection> expected;
        for (int r = 0; rank == 0 && r < ranks; ++r) {
            const std::vector<Detection> part = detections_of(r, counts[(r + round) % 4]);
            expected.insert(expected.end(), part.begin(), part.end());
        }

        const std::vector<Detection> all =
            gather_detections(detections_of(rank, counts[(rank + round) % 4]), rank, ranks);

        CHECK(all.size() == expected.size());
        CHECK(all.size() == expected.size() &&
              (all.empty() ||
               std::memcmp(all.data(), expected.data(), all.size() * sizeof(Detection)) == 0));
    }
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    test_broadcast(rank);
    test_gather(rank, ranks);

    int total = 0;
    MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) std::printf("%d rank(s), %d check(s) failed\n", ranks, total);
    MPI_Finalize();
    return total == 0 ? 0 : 1;
}
