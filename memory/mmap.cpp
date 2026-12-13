#include "mmap.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace osmium {

MMapFile::~MMapFile() { close(); }

MMapFile::MMapFile(MMapFile&& o) noexcept : data_(o.data_), size_(o.size_) {
    o.data_ = nullptr; o.size_ = 0;
}
MMapFile& MMapFile::operator=(MMapFile&& o) noexcept {
    if (this != &o) { close(); data_ = o.data_; size_ = o.size_; o.data_ = nullptr; o.size_ = 0; }
    return *this;
}

bool MMapFile::open_read(const std::string& path) {
    close();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0) { ::close(fd); return false; }
    if (st.st_size < 0) { ::close(fd); return false; }
    size_ = static_cast<std::size_t>(st.st_size);
    if (size_ == 0) { ::close(fd); data_ = nullptr; return true; }
    void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) { data_ = nullptr; size_ = 0; return false; }
    data_ = static_cast<unsigned char*>(p);
    return true;
}

void MMapFile::close() {
    if (data_ && size_ > 0) {
        ::munmap(data_, size_);
    }
    data_ = nullptr;
    size_ = 0;
}

} // namespace osmium
