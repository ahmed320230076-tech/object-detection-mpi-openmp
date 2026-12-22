// Tests of everything that needs neither the model nor MPI.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <stdlib.h>

#include <omp.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include "blocks.hpp"
#include "check.hpp"
#include "frames.hpp"
#include "openmp_worker.hpp"
#include "options.hpp"
#include "report.hpp"

namespace fs = std::filesystem;

namespace {

template <class Error = std::exception, class Call>
bool throws(Call call) {
    try {
        call();
    } catch (const Error&) {
        return true;
    }
    return false;
}

// --- blocks -----------------------------------------------------------------

void test_blocks() {
    for (int frames = 0; frames <= 40; ++frames) {
        for (int ranks = 1; ranks <= 9; ++ranks) {
            int next = 0, smallest = frames, largest = 0;
            for (int rank = 0; rank < ranks; ++rank) {
                const Block block = block_of(frames, rank, ranks);
                CHECK(block.begin == next);  // no frame missed or done twice
                next = block.end;
                smallest = std::min(smallest, block.end - block.begin);
                largest = std::max(largest, block.end - block.begin);
            }
            CHECK(next == frames);
            CHECK(smallest >= 0 && largest - smallest <= 1);
        }
    }
}

// --- options ----------------------------------------------------------------

Options parse(std::vector<std::string> words, bool has_openmp = true) {
    words.insert(words.begin(), "program");
    std::vector<char*> argv;
    for (std::string& word : words) argv.push_back(word.data());
    return parse_options(static_cast<int>(argv.size()), argv.data(), has_openmp);
}

bool rejected(std::initializer_list<std::string> words, bool has_openmp = true) {
    return throws<std::invalid_argument>([&] { parse(words, has_openmp); });
}

void test_options() {
    const Options defaults = parse({});
    CHECK(defaults.input == "data/frames");
    CHECK(defaults.model_dir == "models");
    CHECK(defaults.threshold == 0.55f);
    CHECK(defaults.threads == 0);
    CHECK(defaults.opencv_threads == 1);
    CHECK(defaults.max_frames == 0);
    CHECK(defaults.fps == 25.0);
    CHECK(!defaults.help);
    CHECK(defaults.csv.empty() && defaults.json.empty() && defaults.annotate.empty());

    const Options o = parse({"--input", "in", "--model-dir", "dir", "--threshold", "1",
                             "--threads", "4", "--opencv-threads", "2", "--max-frames", "7",
                             "--csv", "a.csv", "--json", "a.json", "--annotate", "a.mp4",
                             "--fps", "29.97"});
    CHECK(o.input == "in");
    CHECK(o.model_dir == "dir");
    CHECK(o.threshold == 1.0f);
    CHECK(o.threads == 4);
    CHECK(o.opencv_threads == 2);
    CHECK(o.max_frames == 7);
    CHECK(o.csv == "a.csv" && o.json == "a.json" && o.annotate == "a.mp4");
    CHECK(o.fps == 29.97);
    CHECK(parse({"-h"}).help);
    CHECK(parse({"--help"}).help);

    for (const char* flag : {"--input", "--model-dir", "--threshold", "--threads",
                             "--opencv-threads", "--max-frames", "--csv", "--json", "--annotate",
                             "--fps"}) {
        CHECK(rejected({flag}));  // missing value
    }
    CHECK(rejected({"--threads", "4x"}));
    CHECK(rejected({"--threads", "0"}));
    CHECK(rejected({"--threads", "2.5"}));
    CHECK(rejected({"--opencv-threads", "0"}));
    CHECK(rejected({"--max-frames", "0"}));
    CHECK(rejected({"--threshold", "0"}));
    CHECK(rejected({"--threshold", "1.1"}));
    CHECK(rejected({"--threshold", "nan"}));
    CHECK(rejected({"--fps", "0"}));
    CHECK(rejected({"--unknown"}));
    CHECK(rejected({"--threads", "2"}, false));  // the sequential program has no threads
}

// --- run_frames -------------------------------------------------------------

Detection detection(int frame, int class_id) {
    Detection d{};
    d.frame = frame;
    d.class_id = class_id;
    return d;
}

// Waits for another thread, but not for ever: a wrong schedule must fail, not hang.
bool wait_for(const std::atomic<bool>& flag) {
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!flag && std::chrono::steady_clock::now() < give_up) std::this_thread::yield();
    return flag;
}

void test_order_and_workers() {
    // Frames finish in the order 1, 0, 3, 2, with frames 0 and 3 on one thread and
    // 1 and 2 on the other, so joining the two threads' results is never in order.
    std::atomic<bool> started_2{false}, done_3{false};
    std::atomic<bool> in_time{true}, own_worker{true};
    std::atomic<int> workers{0};
    constexpr int per_frame = 20;

    const WorkerResult result = run_frames(0, 4, 2, [&]() -> DetectFrame {
        ++workers;
        const std::thread::id owner = std::this_thread::get_id();
        return [&, owner](int frame, std::vector<Detection>& found) {
            if (std::this_thread::get_id() != owner) own_worker = false;
            if (frame == 0 && !wait_for(started_2)) in_time = false;
            if (frame == 2) {
                started_2 = true;
                if (!wait_for(done_3)) in_time = false;
            }
            for (int i = 0; i < per_frame; ++i) found.push_back(detection(frame, i));
            if (frame == 3) done_3 = true;
            return true;
        };
    });

    CHECK(in_time);
    CHECK(workers == 2);
    CHECK(own_worker);
    CHECK(result.unreadable == 0);
    CHECK(result.detections.size() == 4 * per_frame);
    for (std::size_t i = 0; i < result.detections.size(); ++i) {
        CHECK(result.detections[i].frame == static_cast<int>(i) / per_frame);
        CHECK(result.detections[i].class_id == static_cast<int>(i) % per_frame);
    }
}

// Runs a simple worker and reports how many workers were made.
WorkerResult run_simple(int begin, int end, int threads, int& workers) {
    std::atomic<int> made{0};
    const WorkerResult result = run_frames(begin, end, threads, [&]() -> DetectFrame {
        ++made;
        return [](int frame, std::vector<Detection>& found) {
            if (frame % 3 == 0) return false;  // unreadable
            found.push_back(detection(frame, 1));
            return true;
        };
    });
    workers = made;
    return result;
}

void test_ranges() {
    int workers = 0;
    // More threads than frames.
    WorkerResult result = run_simple(1, 3, 8, workers);
    CHECK(workers == 8);
    CHECK(result.detections.size() == 2 && result.unreadable == 0);

    // A range that does not start at 0; frames 12, 15 and 18 are unreadable.
    result = run_simple(10, 20, 4, workers);
    CHECK(workers == 4);
    CHECK(result.unreadable == 3);
    CHECK(result.detections.size() == 7);
    CHECK(result.detections.front().frame == 10 && result.detections.back().frame == 19);

    // Nothing to do.
    result = run_simple(5, 5, 4, workers);
    CHECK(workers == 0);
    CHECK(result.detections.empty() && result.unreadable == 0);
}

void test_errors() {
    CHECK(throws<std::out_of_range>([] {
        run_frames(0, 100, 4, []() -> DetectFrame {
            return [](int frame, std::vector<Detection>&) {
                if (frame == 37) throw std::out_of_range("frame 37");
                return true;
            };
        });
    }));

    // Only one of the threads fails to make its worker.
    std::atomic<int> made{0};
    CHECK(throws<std::length_error>([&] {
        run_frames(0, 100, 4, [&]() -> DetectFrame {
            if (made++ == 1) throw std::length_error("no worker");
            return [](int, std::vector<Detection>&) { return true; };
        });
    }));
}

// --- FrameSource ------------------------------------------------------------

void write_file(const fs::path& path, const std::string& text) {
    std::ofstream(path, std::ios::binary) << text;
}

std::string read_text(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void write_video(const fs::path& path, int frames) {
    const char* codec = path.extension() == ".avi" ? "MJPG" : "mp4v";
    cv::VideoWriter writer(path.string(),
                           cv::VideoWriter::fourcc(codec[0], codec[1], codec[2], codec[3]), 25,
                           cv::Size(64, 48));
    CHECK(writer.isOpened());
    for (int i = 0; i < frames; ++i) writer.write(cv::Mat(48, 64, CV_8UC3, cv::Scalar::all(40 * i)));
}

void test_frame_source(const fs::path& temp) {
    const fs::path folder = temp / "images";
    fs::create_directories(folder / "folder.jpg");  // a folder is not a frame
    for (const char* name : {"c.jpeg", "a.jpg", "d.bmp", "b.PNG", "notes.txt", "clip.avi"}) {
        write_file(folder / name, "x");  // the list is made without opening the files
    }
    const auto in_folder = [&](const char* name) { return (folder / name).string(); };
    const std::vector<std::string> all = {in_folder("a.jpg"), in_folder("b.PNG"),
                                          in_folder("c.jpeg"), in_folder("d.bmp")};
    CHECK(FrameSource(folder.string(), 0).paths() == all);
    CHECK(FrameSource(folder.string(), 9).paths() == all);
    CHECK(FrameSource(folder.string(), 2).paths() ==
          std::vector<std::string>(all.begin(), all.begin() + 2));

    CHECK(throws([&] { FrameSource((temp / "missing").string(), 0); }));
    fs::create_directory(temp / "empty");
    CHECK(throws([&] { FrameSource((temp / "empty").string(), 0); }));

    write_video(temp / "clip.avi", 5);
    fs::path unpacked;
    {
        const FrameSource video((temp / "clip.avi").string(), 0);
        CHECK(video.paths().size() == 5);
        unpacked = fs::path(video.paths().front()).parent_path();
        for (const std::string& path : video.paths()) CHECK(!cv::imread(path).empty());
        CHECK(FrameSource((temp / "clip.avi").string(), 3).paths().size() == 3);
    }
    CHECK(!fs::exists(unpacked));
}

// A video that opens but has no readable frame must not leave its folder behind.
void test_unreadable_video(const fs::path& temp) {
    const fs::path video = temp / "damaged.avi";
    write_video(video, 5);
    std::string bytes = read_text(video);
    // In an AVI file the frames are between the words "movi" and "idx1".
    const std::size_t begin = bytes.find("movi"), end = bytes.rfind("idx1");
    CHECK(begin != std::string::npos && end != std::string::npos && begin + 4 < end);
    std::fill(bytes.begin() + begin + 4, bytes.begin() + end, '\0');
    write_file(video, bytes);
    CHECK(cv::VideoCapture(video.string()).isOpened());

    // The program puts its folder in TMPDIR, so point that at an empty one.
    const fs::path scratch = temp / "scratch";
    fs::create_directory(scratch);
    const char* old = getenv("TMPDIR");
    const std::string saved = old ? old : "";
    setenv("TMPDIR", scratch.c_str(), 1);
    std::string error;
    try {
        FrameSource(video.string(), 0);
    } catch (const std::exception& e) {
        error = e.what();
    }
    if (old) setenv("TMPDIR", saved.c_str(), 1);
    else unsetenv("TMPDIR");

    CHECK(error.find("no frames found") == 0);
    CHECK(fs::is_empty(scratch));
}

// --- report -----------------------------------------------------------------

std::vector<cv::Mat> read_video(const fs::path& video) {
    cv::VideoCapture capture(video.string());
    cv::Mat frame;
    std::vector<cv::Mat> frames;
    while (capture.read(frame)) frames.push_back(frame.clone());
    return frames;
}

// The frames are gray, so a green pixel near this point belongs to a box. Lossy
// coding smears a thin line, hence the small neighbourhood and the low limit.
bool is_green(const cv::Mat& image, cv::Point point) {
    for (int y = point.y - 2; y <= point.y + 2; ++y) {
        for (int x = point.x - 2; x <= point.x + 2; ++x) {
            const cv::Vec3b pixel = image.at<cv::Vec3b>(y, x);
            if (pixel[1] - pixel[2] > 40) return true;
        }
    }
    return false;
}

void test_report(const fs::path& temp) {
    RunResult result;
    result.version = "openmp";
    result.ranks = 2;
    result.threads = 4;
    result.frames = 4;
    result.seconds = 1.5;
    result.detections = {{0, 7, 5, 0.5f, 0.125f, 0.25f, 0.5f, 0.75f},
                         {1, 6, 3, 0.98766f, 0.0f, 0.0f, 1.0f, 1.0f},
                         {3, 7, 10, 0.75f, 0.25f, 0.5f, 0.75f, 1.0f}};

    // Frame 1 cannot be read and frame 2 has another size than the first one.
    const std::vector<std::string> frames = {
        (temp / "0.png").string(), (temp / "1.png").string(),
        (temp / "2.png").string(), (temp / "3.png").string()};
    cv::imwrite(frames[0], cv::Mat(240, 320, CV_8UC3, cv::Scalar::all(90)));
    write_file(frames[1], "not an image");
    // Smaller than the first one: a box drawn on it gets thicker when resized, not fainter.
    cv::imwrite(frames[2], cv::Mat(120, 160, CV_8UC3, cv::Scalar::all(120)));
    cv::imwrite(frames[3], cv::Mat(240, 320, CV_8UC3, cv::Scalar::all(150)));

    // Points on the box of frame 0, 1 and 3 that no other box or label touches.
    const std::vector<std::vector<cv::Point>> boxes = {
        {{40, 100}, {100, 60}}, {{2, 150}, {200, 2}}, {{240, 200}, {200, 120}}};
    // For each frame of the video, which of those boxes it shows (-1: none).
    const int shown[] = {0, -1, 2};

    Options options;
    options.csv = (temp / "out.csv").string();
    options.json = (temp / "out.json").string();
    cv::setNumThreads(3);  // the JSON file has what OpenCV uses, not options.opencv_threads
    for (const char* name : {"out.avi", "out.mp4"}) {
        options.annotate = (temp / name).string();
        report(result, frames, options);
        const std::vector<cv::Mat> video = read_video(options.annotate);
        CHECK(video.size() == 3);
        for (int i = 0; i < 3 && i < static_cast<int>(video.size()); ++i) {
            for (int box = 0; box < 3; ++box) {
                for (const cv::Point& point : boxes[box]) {
                    CHECK(is_green(video[i], point) == (shown[i] == box));
                }
            }
        }
    }

    CHECK(read_text(options.csv) ==
          "frame,class,confidence,colour,x1,y1,x2,y2\n"
          "0,car,0.5000,red,0.1250,0.2500,0.5000,0.7500\n"
          "1,bus,0.9877,white,0.0000,0.0000,1.0000,1.0000\n"
          "3,car,0.7500,blue,0.2500,0.5000,0.7500,1.0000\n");
    CHECK(read_text(options.json) ==
          "{\n"
          "  \"version\": \"openmp\",\n"
          "  \"ranks\": 2,\n"
          "  \"threads\": 4,\n"
          "  \"opencv_threads\": 3,\n"
          "  \"frames\": 4,\n"
          "  \"seconds\": 1.5,\n"
          "  \"counts\": {\"bus\": 1, \"car\": 2}\n"
          "}\n");
}

}  // namespace

int main() {
    omp_set_dynamic(0);  // the tests count on getting the number of threads they ask for

    std::string temp = (fs::temp_directory_path() / "detect_test_XXXXXX").string();
    if (mkdtemp(temp.data()) == nullptr) return 1;

    try {
        test_blocks();
        test_options();
        test_order_and_workers();
        test_ranges();
        test_errors();
        test_frame_source(temp);
        test_unreadable_video(temp);
        test_report(temp);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "a test stopped with: %s\n", e.what());
        ++failures;
    }
    fs::remove_all(temp);

    std::printf("%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}
