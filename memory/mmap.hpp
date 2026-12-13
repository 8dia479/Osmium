#pragma once
#include <cstddef>
#include <string>

namespace osmium {

class MMapFile {
public:
    MMapFile() = default;
    ~MMapFile();
    MMapFile(const MMapFile&) = delete;
    MMapFile& operator=(const MMapFile&) = delete;
    MMapFile(MMapFile&& o) noexcept;
    MMapFile& operator=(MMapFile&& o) noexcept;

    bool open_read(const std::string& path);
    void close();
    bool valid() const { return data_ != nullptr; }
    const unsigned char* data() const { return data_; }
    std::size_t size() const { return size_; }

private:
    unsigned char* data_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace osmium
