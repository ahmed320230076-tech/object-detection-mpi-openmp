// Distributed + shared memory: MPI splits the frames between processes, and each
// process splits its share between OpenMP threads.

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include <mpi.h>
#include <omp.h>

#include "blocks.hpp"
#include "exchange.hpp"
#include "frames.hpp"
#include "openmp_worker.hpp"
#include "options.hpp"
#include "report.hpp"

namespace {

// Thrown on every rank when a step failed on any of them.
struct RankFailed {
    std::string message;  // what went wrong on this rank, empty if nothing did
    int rank;             // the first rank that failed
};

// Runs a step that every rank takes together. If it throws on one rank, all of them
// throw, so they leave at the same point and their destructors run.
template <class Step>
void run_together(Step step, int rank, int ranks) {
    std::string message;
    int failed = ranks;  // stays like this if the step works
    try {
        step();
    } catch (const std::exception& e) {
        message = e.what();
        failed = rank;
    }
    int first = ranks;
    MPI_Allreduce(&failed, &first, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (first < ranks) throw RankFailed{message, first};
}

void run(const Options& options, int rank, int ranks) {
    cv::setNumThreads(options.opencv_threads);

    // Only rank 0 looks at the input, so every rank is sure to use the same list.
    std::unique_ptr<FrameSource> source;
    std::vector<std::string> frames;
    run_together([&] {
        if (rank == 0) {
            source = std::make_unique<FrameSource>(options.input, options.max_frames);
            frames = source->paths();
        }
    }, rank, ranks);
    broadcast_paths(frames, rank);
    ModelFiles model;
    run_together([&] { model = ModelFiles::load(options.model_dir); }, rank, ranks);

    RunResult result;
    result.version = "hybrid";
    result.ranks = ranks;
    result.threads = options.threads > 0 ? options.threads : omp_get_max_threads();
    result.frames = static_cast<int>(frames.size());

    const Block block = block_of(result.frames, rank, ranks);

    // The time covers the slowest rank: the barrier starts them together, and no rank
    // leaves run_together before all have arrived, because it ends in an Allreduce.
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    WorkerResult work;
    run_together([&] {
        work = detect_with_openmp(frames, block.begin, block.end, result.threads, model, options);
    }, rank, ranks);
    result.seconds = MPI_Wtime() - start;

    MPI_Reduce(&work.unreadable, &result.unreadable, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    result.detections = gather_detections(work.detections, rank, ranks);
    run_together([&] {
        if (rank == 0) report(result, frames, options);
    }, rank, ranks);
}

}  // namespace

int main(int argc, char** argv) {
    // Only the main thread of each process calls MPI.
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    int status = 0;
    try {
        Options options;
        run_together([&] {
            if (provided < MPI_THREAD_FUNNELED) {
                throw std::runtime_error("this MPI library does not allow threads");
            }
            options = parse_options(argc, argv, true);
        }, rank, ranks);
        if (options.help) {
            if (rank == 0) std::cout << usage("mpirun -np N detect_hybrid", true);
        } else {
            run(options, rank, ranks);
        }
    } catch (const RankFailed& failure) {
        if (rank == failure.rank) {
            std::cerr << "error (rank " << rank << "): " << failure.message << std::endl;
        }
        status = 1;
    } catch (const std::exception& e) {
        // Only this rank knows, and the others may be waiting for it.
        std::cerr << "error (rank " << rank << "): " << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return status;
}
