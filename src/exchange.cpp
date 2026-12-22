#include "exchange.hpp"

#include <type_traits>

#include <mpi.h>

// Sends rank 0's list of paths to every rank as one block of '\0'-terminated strings.
void broadcast_paths(std::vector<std::string>& paths, int rank) {
    std::string packed;
    if (rank == 0) {
        for (const std::string& path : paths) packed.append(path).push_back('\0');
    }
    int size = static_cast<int>(packed.size());
    MPI_Bcast(&size, 1, MPI_INT, 0, MPI_COMM_WORLD);
    packed.resize(size);
    MPI_Bcast(packed.data(), size, MPI_CHAR, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        for (std::size_t at = 0; at < packed.size(); at += paths.back().size() + 1) {
            paths.emplace_back(packed.c_str() + at);
        }
    }
}

// Collects every rank's detections on rank 0. Ranks own consecutive blocks of
// frames, so joining them in rank order keeps the frame order.
std::vector<Detection> gather_detections(const std::vector<Detection>& local, int rank, int ranks) {
    static_assert(std::is_trivially_copyable_v<Detection>);
    const int bytes = static_cast<int>(local.size() * sizeof(Detection));
    std::vector<int> sizes(ranks), offsets(ranks);
    MPI_Gather(&bytes, 1, MPI_INT, sizes.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<Detection> all;
    if (rank == 0) {
        int total = 0;
        for (int r = 0; r < ranks; ++r) {
            offsets[r] = total;
            total += sizes[r];
        }
        all.resize(total / sizeof(Detection));
    }
    MPI_Gatherv(local.data(), bytes, MPI_BYTE, all.data(), sizes.data(), offsets.data(), MPI_BYTE,
                0, MPI_COMM_WORLD);
    return all;
}
