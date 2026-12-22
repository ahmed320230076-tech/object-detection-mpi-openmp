// Cuts 12 different windows out of one picture, as if a camera moved over it, so
// the versions can be compared without a video of your own.
//
//     make_frames docs/demo.jpg FOLDER

#include <cstdio>
#include <filesystem>
#include <string>

#include <opencv2/imgcodecs.hpp>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: make_frames IMAGE FOLDER\n");
        return 1;
    }
    const cv::Mat image = cv::imread(argv[1]);
    if (image.empty()) {
        std::fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    std::filesystem::create_directories(argv[2]);

    // Three quarters of the picture: large enough to keep most objects in view.
    const int width = image.cols * 3 / 4, height = image.rows * 3 / 4;
    for (int i = 0; i < 12; ++i) {
        const cv::Rect window((image.cols - width) * i / 11, (image.rows - height) * (i % 4) / 3,
                              width, height);
        char name[32];
        std::snprintf(name, sizeof name, "/frame_%02d.png", i);
        const std::string path = argv[2] + std::string(name);
        if (!cv::imwrite(path, image(window))) {
            std::fprintf(stderr, "cannot write %s\n", path.c_str());
            return 1;
        }
    }
    return 0;
}
