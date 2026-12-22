#include "frames.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <stdexcept>
#include <system_error>

#include <unistd.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

namespace fs = std::filesystem;

namespace {

bool is_image(const fs::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

}  // namespace

TempFolder::~TempFolder() {
    if (path_.empty()) return;
    std::error_code ignored;
    fs::remove_all(path_, ignored);
}

void TempFolder::create() {
    std::string name = (fs::temp_directory_path() / "detect_frames_XXXXXX").string();
    if (mkdtemp(name.data()) == nullptr) throw std::runtime_error("cannot create a temp folder");
    path_ = name;
}

FrameSource::FrameSource(const std::string& input, int max_frames) {
    if (fs::is_directory(input)) {
        for (const auto& entry : fs::directory_iterator(input)) {
            if (entry.is_regular_file() && is_image(entry.path())) {
                paths_.push_back(entry.path().string());
            }
        }
        std::sort(paths_.begin(), paths_.end());
        if (max_frames > 0 && paths_.size() > static_cast<std::size_t>(max_frames)) {
            paths_.resize(max_frames);
        }
    } else if (fs::is_regular_file(input)) {
        unpack_video(input, max_frames);
    } else {
        throw std::runtime_error("input not found: " + input);
    }
    if (paths_.empty()) throw std::runtime_error("no frames found in " + input);
}

void FrameSource::unpack_video(const std::string& video, int max_frames) {
    cv::VideoCapture capture(video);
    if (!capture.isOpened()) throw std::runtime_error("cannot open video: " + video);

    temp_dir_.create();

    cv::Mat frame;
    for (int i = 0; (max_frames == 0 || i < max_frames) && capture.read(frame); ++i) {
        char file[32];
        std::snprintf(file, sizeof file, "frame_%06d.jpg", i);
        const std::string path = (temp_dir_.path() / file).string();
        if (!cv::imwrite(path, frame)) throw std::runtime_error("cannot write " + path);
        paths_.push_back(path);
    }
}
