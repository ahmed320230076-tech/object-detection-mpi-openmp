#pragma once

#include <filesystem>
#include <string>
#include <vector>

// A new temporary folder, deleted with everything in it when this object goes away.
class TempFolder {
public:
    TempFolder() = default;  // no folder until create()
    ~TempFolder();
    TempFolder(const TempFolder&) = delete;
    TempFolder& operator=(const TempFolder&) = delete;

    void create();
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

// The sorted list of images to process. A video is first unpacked into a
// temporary folder of JPEGs, which is deleted when this object goes away.
class FrameSource {
public:
    // max_frames = 0 means no limit.
    FrameSource(const std::string& input, int max_frames);

    const std::vector<std::string>& paths() const { return paths_; }

private:
    void unpack_video(const std::string& video, int max_frames);

    std::vector<std::string> paths_;
    TempFolder temp_dir_;  // removed even if the constructor throws
};
